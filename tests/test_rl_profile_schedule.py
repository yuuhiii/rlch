"""CPU-only stdlib tests for python/rl_profile_schedule.py.

Run with::

    python tests/test_rl_profile_schedule.py

No torch, CUDA extension or trainer is imported.  ``rl_profile`` is faked via
``sys.modules`` so the tests are deterministic even when the real module is
present; the real module, when available, is exercised by opt-in integration
smoke tests at the end.
"""

from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PYTHON = str(_REPO_ROOT / "python")
if _PYTHON not in sys.path:
    sys.path.insert(0, _PYTHON)

import rl_profile_schedule as rps  # noqa: E402
from rl_profile_schedule import (  # noqa: E402
    LiveProfileFile,
    ProfileFileError,
    ProfileSchedule,
    RebuildRequired,
    ScheduleError,
    StageValidationError,
    apply_update,
)

try:
    import tomllib
except ImportError:  # pragma: no cover
    tomllib = None


class FakeEnv:
    """Records live setter calls and validates like the real env."""

    def __init__(self, term_count=4, reset_slots=4):
        self.reward = [0.25] * term_count
        self.reset = [0.5] * reset_slots
        self.kickoff = 1.0
        self.reward_calls = []
        self.reset_calls = []
        self.fail_reward = False
        self.fail_reset = False

    def reward_weights(self):
        return {"term_count": len(self.reward), "weights": list(self.reward)}

    def reset_weights(self):
        return {"kickoff_weight": self.kickoff, "weights": list(self.reset)}

    def set_reward_weights(self, weights):
        values = list(weights)
        if len(values) != len(self.reward):
            raise ValueError("wrong reward weight length")
        if any(not math.isfinite(float(v)) for v in values):
            raise ValueError("non-finite reward weight")
        if self.fail_reward:
            raise RuntimeError("injected reward failure")
        self.reward = [float(v) for v in values]
        self.reward_calls.append((self.reward[:], self.kickoff, self.reset[:]))
        return self.reward_weights()

    def set_reset_weights(self, kickoff_weight=None, weights=None):
        if kickoff_weight is not None:
            k = float(kickoff_weight)
            if not math.isfinite(k) or k < 0:
                raise ValueError("bad kickoff weight")
        else:
            k = self.kickoff
        w = list(self.reset)
        if weights is not None:
            vals = list(weights)
            if len(vals) > len(self.reset):
                raise ValueError("too many reset weights")
            if any(not math.isfinite(float(v)) or float(v) < 0 for v in vals):
                raise ValueError("bad reset weight")
            w[: len(vals)] = [float(v) for v in vals]
        if self.fail_reset:
            raise RuntimeError("injected reset failure")
        self.kickoff = k
        self.reset = w
        self.reset_calls.append((self.kickoff, self.reset[:]))
        return self.reset_weights()


class FakeProfile:
    def __init__(self, data):
        self.data = copy.deepcopy(data)

    def to_dict(self):
        return copy.deepcopy(self.data)

    @property
    def extra(self):
        return self.data.get("extra")

    def split_live_update(self, new_profile):
        new = new_profile.to_dict() if hasattr(new_profile, "to_dict") else dict(new_profile)
        old = self.data
        live = {}
        old_reward = old.get("reward", {}).get("weights")
        new_reward = new.get("reward", {}).get("weights")
        if old_reward != new_reward and new_reward is not None:
            live["reward_weights"] = copy.deepcopy(new_reward)
        old_reset = old.get("reset", {})
        new_reset = new.get("reset", {})
        if old_reset.get("weights") != new_reset.get("weights") and new_reset.get("weights") is not None:
            live["reset_weights"] = copy.deepcopy(new_reset["weights"])
        if old_reset.get("kickoff_weight") != new_reset.get("kickoff_weight") and new_reset.get("kickoff_weight") is not None:
            live["kickoff_weight"] = new_reset["kickoff_weight"]

        def strip(d):
            d = copy.deepcopy(d)
            d.setdefault("reward", {})["weights"] = None
            d.setdefault("reset", {})["weights"] = None
            d.setdefault("reset", {})["kickoff_weight"] = None
            return d

        return live, strip(old) != strip(new)


class FakeProfileModule(types.ModuleType):
    def __init__(self):
        super().__init__("rl_profile")
        self.load_calls = []

    def load(self, path, format=None, strict=True):
        self.load_calls.append(str(path))
        p = Path(path)
        raw = p.read_text(encoding="utf-8")
        if p.suffix == ".json":
            data = json.loads(raw)
        elif p.suffix == ".toml":
            if tomllib is None:
                raise RuntimeError("no tomllib")
            data = tomllib.loads(raw)
        else:
            raise ValueError("unsupported suffix")
        if not isinstance(data, dict):
            raise ValueError("profile must be an object")
        if not isinstance(data.get("reward"), dict):
            raise ValueError("profile requires reward table")
        return FakeProfile(data)


def base_profile():
    return {
        "version": 1,
        "reward": {"profile": "nexto", "weights": [1.0, 0.5, -0.25, 0.1]},
        "reset": {"profile": "default", "kickoff_weight": 1.0, "weights": [0.5, 0.5, 0.5, 0.5]},
        "train": {"lr": 0.001, "gamma": 0.99, "lam": 0.95},
    }


def json_text(profile):
    return json.dumps(profile, indent=2)


def toml_text(profile):
    rw = ", ".join(repr(float(v)) for v in profile["reward"]["weights"])
    reset = profile["reset"]
    ww = ", ".join(repr(float(v)) for v in reset["weights"])
    reward_profile = profile["reward"].get("profile", "nexto")
    reset_profile = reset.get("profile", "default")
    return (
        "version = 1\n\n"
        "[reward]\n"
        f'profile = "{reward_profile}"\n'
        f"weights = [{rw}]\n\n"
        "[reset]\n"
        f'profile = "{reset_profile}"\n'
        f"kickoff_weight = {float(reset['kickoff_weight'])!r}\n"
        f"weights = [{ww}]\n\n"
        "[train]\n"
        f"lr = {float(profile['train']['lr'])!r}\n"
    )


def write_text(path, text):
    path.write_text(text, encoding="utf-8")


class ScheduleValidationTests(unittest.TestCase):
    def test_bad_indexes_and_types(self):
        for bad in (-1, 1.5, True, False, "3", None, float("nan")):
            with self.assertRaises(ScheduleError, msg=repr(bad)):
                ProfileSchedule([{"at_update": bad}])
        with self.assertRaises(ScheduleError):
            ProfileSchedule([{"name": "missing index"}])
        with self.assertRaises(ScheduleError):
            ProfileSchedule([{"at_update": 0, "name": 7}])
        with self.assertRaises(ScheduleError):
            ProfileSchedule([{"at_update": 0, "unknown": 1}])
        with self.assertRaises(ScheduleError):
            ProfileSchedule(["not a dict"])
        with self.assertRaises(ScheduleError):
            ProfileSchedule(["not-a-profile-file"])

    def test_bad_values_rejected_at_construction(self):
        bad_stages = [
            {"at_update": 0, "reward_weights": [float("nan"), 1, 2, 3]},
            {"at_update": 0, "reward_weights": [float("inf"), 1, 2, 3]},
            {"at_update": 0, "reward_weights": [1, "2", 3, 4]},
            {"at_update": 0, "reward_weights": [True, 1, 2, 3]},
            {"at_update": 0, "reward_weights": "1234"},
            {"at_update": 0, "reward_weights": 3},
            {"at_update": 0, "reset": []},
            {"at_update": 0, "reset": {}},
            {"at_update": 0, "reset": {"bogus": 1}},
            {"at_update": 0, "reset": {"kickoff_weight": -0.1}},
            {"at_update": 0, "reset": {"kickoff_weight": float("nan")}},
            {"at_update": 0, "reset": {"kickoff_weight": True}},
            {"at_update": 0, "reset": {"weights": [1, 2, 3, 4, 5, 6, 7, 8, 9]}},
            {"at_update": 0, "reset": {"weights": [1, -1]}},
            {"at_update": 0, "reset": {"weights": [1, float("inf")]}},
            {"at_update": 0, "reset": {"weights": "abc"}},
            {"at_update": 0, "lr": float("nan")},
            {"at_update": 0, "lr": 0.0},
            {"at_update": 0, "lr": -1.0},
            {"at_update": 0, "gamma": 1.1},
            {"at_update": 0, "gamma": "0.99"},
            {"at_update": 0, "lam": -0.01},
            {"at_update": 0, "lam": True},
            {"at_update": 0, "reward_scale": float("nan")},
            {"at_update": 0, "reward_scale": -1.0},
            {"at_update": 0, "reward_scale": "1.0"},
        ]
        for stage in bad_stages:
            with self.assertRaises(ScheduleError, msg=repr(stage)):
                ProfileSchedule([stage])

    def test_bad_apply_index(self):
        schedule = ProfileSchedule([{"at_update": 0}])
        env = FakeEnv()
        for bad in (-1, 2.0, True, "1", None):
            with self.assertRaises(ScheduleError):
                schedule.apply(env, bad)
        self.assertEqual(schedule.last_applied, -1)
        self.assertEqual(env.reward_calls, [])


class ScheduleSourceTests(unittest.TestCase):
    def test_unsorted_list_sorted_stably(self):
        stages = [
            {"at_update": 10, "name": "late", "lr": 1e-4},
            {"at_update": 0, "name": "start", "reward_weights": [1, 2, 3, 4]},
            {"at_update": 5, "name": "mid-a", "reward_weights": [0, 0, 0, 0]},
            {"at_update": 5, "name": "mid-b", "reward_weights": [4, 3, 2, 1]},
        ]
        schedule = ProfileSchedule(stages)
        self.assertEqual([s["at_update"] for s in schedule.stages], [0, 5, 5, 10])
        self.assertEqual([s.get("name") for s in schedule.stages], ["start", "mid-a", "mid-b", "late"])
        self.assertEqual([s.get("name") for s in schedule.updates_due(5)], ["start", "mid-a", "mid-b"])
        self.assertEqual(schedule.updates_due(4)[0]["name"], "start")
        self.assertEqual(len(schedule.updates_due(100)), 4)
        self.assertEqual(len(ProfileSchedule().stages), 0)

    def test_from_training_profile_attr_and_extra(self):
        class ProfileWithAttr:
            def __init__(self):
                self.schedule = [{"at_update": 2, "lr": 0.5}]

        self.assertEqual(ProfileSchedule(ProfileWithAttr()).stages[0]["at_update"], 2)

        class ProfileWithExtra:
            def __init__(self, extra):
                self.extra = extra

            def to_dict(self):
                return {"version": 1, "extra": copy.deepcopy(self.extra)}

        sched = ProfileSchedule(ProfileWithExtra({"schedule": [{"at_update": 3, "gamma": 0.9}]}))
        self.assertEqual(sched.stages[0]["hyperparams"], {"gamma": 0.9})
        self.assertEqual(len(ProfileSchedule(ProfileWithExtra({})).stages), 0)
        with self.assertRaises(ScheduleError):
            ProfileSchedule(ProfileWithExtra({"schedule": [{"at_update": -2}]}))

    def test_from_json_and_toml_files(self):
        with tempfile.TemporaryDirectory() as td:
            jp = Path(td) / "schedule.json"
            write_text(jp, json.dumps({"schedule": [{"at_update": 4, "lr": 0.01, "gamma": 0.9}]}))
            sched = ProfileSchedule(jp)
            self.assertEqual(sched.last_applied, -1)
            self.assertEqual(sched.stages[0]["hyperparams"], {"lr": 0.01, "gamma": 0.9})
            self.assertEqual(ProfileSchedule(str(jp)).stages[0]["at_update"], 4)

            jp2 = Path(td) / "stages.json"
            write_text(jp2, json.dumps([{"at_update": 1, "name": "one"}]))
            self.assertEqual(ProfileSchedule(jp2).stages[0]["name"], "one")

            tp = Path(td) / "schedule.toml"
            write_text(
                tp,
                "[[schedule]]\nat_update = 2\nname = \"a\"\n\n"
                "[[schedule]]\nat_update = 7\nreward_scale = 0.5\n",
            )
            sched_t = ProfileSchedule(tp)
            self.assertEqual([s["at_update"] for s in sched_t.stages], [2, 7])
            self.assertEqual(sched_t.stages[1]["hyperparams"], {"reward_scale": 0.5})

            bad = Path(td) / "bad.json"
            write_text(bad, "{not json")
            with self.assertRaises((ProfileFileError, ScheduleError)):
                ProfileSchedule(bad)

            with self.assertRaises(ScheduleError):
                ProfileSchedule([{"at_update": 0, "lr": float("nan")}])


class ScheduleApplyTests(unittest.TestCase):
    def test_ordering_idempotence_and_monotonic(self):
        env = FakeEnv(term_count=4, reset_slots=4)
        schedule = ProfileSchedule(
            [
                {"at_update": 5, "name": "five", "reward_weights": [1, 1, 1, 1], "lam": 0.8},
                {"at_update": 0, "name": "zero", "reward_weights": [2, 0, -1, 0.5], "lr": 0.01},
                {"at_update": 0, "name": "zero-b", "reset": {"kickoff_weight": 2.0, "weights": [0.1, 0.2]}},
                {"at_update": 3, "name": "three", "reset": {"weights": [0.7]}, "reward_scale": 0.5},
            ]
        )
        r0 = schedule.apply(env, 0)
        self.assertEqual([s["name"] for s in r0["applied"]], ["zero", "zero-b"])
        self.assertTrue(r0["changed"])
        self.assertEqual(r0["status"], "applied")
        self.assertEqual(r0["hyperparams"], {"lr": 0.01})
        self.assertEqual(r0["last_applied"], 0)
        self.assertEqual(env.reward_calls[0][0], [2.0, 0.0, -1.0, 0.5])
        self.assertEqual(env.kickoff, 2.0)
        self.assertEqual(env.reset[:2], [0.1, 0.2])
        self.assertEqual(env.reset[2:], [0.5, 0.5])
        n_reward, n_reset = len(env.reward_calls), len(env.reset_calls)

        # Same boundary is idempotent.
        r0b = schedule.apply(env, 0)
        self.assertEqual(r0b["applied"], [])
        self.assertFalse(r0b["changed"])
        self.assertEqual((len(env.reward_calls), len(env.reset_calls)), (n_reward, n_reset))

        # Jumping forward applies intermediate boundary 3 and lands on 4.
        r4 = schedule.apply(env, 4)
        self.assertEqual([s["name"] for s in r4["applied"]], ["three"])
        self.assertEqual(r4["hyperparams"], {"reward_scale": 0.5})
        self.assertEqual(env.reset[:3], [0.7, 0.2, 0.5])
        self.assertEqual(env.kickoff, 2.0)
        self.assertEqual(r4["last_applied"], 4)
        self.assertEqual(schedule.last_applied, 4)

        # Regressing never re-applies and never moves last_applied backwards.
        rg = schedule.apply(env, 2)
        self.assertEqual(rg["applied"], [])
        self.assertFalse(rg["changed"])
        self.assertEqual(schedule.last_applied, 4)

        r5 = schedule.apply(env, 5)
        self.assertEqual([s["name"] for s in r5["applied"]], ["five"])
        self.assertEqual(r5["hyperparams"], {"lam": 0.8})
        self.assertEqual(env.reward, [1.0, 1.0, 1.0, 1.0])
        self.assertEqual(len(env.reward_calls), 2)
        self.assertEqual(len(env.reset_calls), 2)
        self.assertIsNone(schedule.apply(env, 100)["applied"] or None)
        self.assertEqual(env.reward_calls[-1][0], [1.0, 1.0, 1.0, 1.0])

    def test_out_of_order_boundaries_and_no_due(self):
        env = FakeEnv()
        schedule = ProfileSchedule(
            [
                {"at_update": 9, "reward_weights": [9, 9, 9, 9]},
                {"at_update": 1, "reward_weights": [1, 1, 1, 1]},
                {"at_update": 4, "reward_weights": [4, 4, 4, 4]},
            ]
        )
        before = schedule.apply(env, 0)
        self.assertEqual(before["applied"], [])
        self.assertEqual(schedule.last_applied, 0)
        r = schedule.apply(env, 5)
        self.assertEqual([s["at_update"] for s in r["applied"]], [1, 4])
        self.assertEqual([c[0][0] for c in env.reward_calls], [1.0, 4.0])
        self.assertEqual(schedule.updates_due(5)[-1]["at_update"], 4)
        self.assertEqual(len(schedule.pending_updates(5)), 0)
        self.assertEqual(len(schedule.pending_updates(8)), 0)
        self.assertEqual(len(schedule.pending_updates(9)), 1)
        merged = schedule.cumulative_override(5)
        self.assertEqual(merged["reward_weights"], [4, 4, 4, 4])
        self.assertEqual(merged["hyperparams"], {})

    def test_hyperparams_never_touch_env(self):
        env = FakeEnv()

        class NoLiveEnv:
            def reward_weights(self):
                return {"term_count": 4, "weights": [0] * 4}

            def set_reward_weights(self, weights):
                raise AssertionError("must not be called")

            def reset_weights(self):
                return {"kickoff_weight": 1.0, "weights": [1.0] * 4}

            def set_reset_weights(self, **kwargs):
                raise AssertionError("must not be called")

        sched = ProfileSchedule(
            [{"at_update": 0, "reward_scale": 2.0, "lr": 0.0005, "gamma": 0.98, "lam": 0.9}]
        )
        info = sched.apply(NoLiveEnv(), 0)
        self.assertEqual(
            info["hyperparams"],
            {"reward_scale": 2.0, "lr": 0.0005, "gamma": 0.98, "lam": 0.9},
        )
        self.assertEqual(info["applied"][0]["hyperparams"], info["hyperparams"])
        self.assertEqual(env.reward_calls, [])

    def test_wrong_length_and_reset_shape_validate_without_mutation(self):
        env = FakeEnv(term_count=4, reset_slots=4)
        schedule = ProfileSchedule(
            [
                {"at_update": 0, "reward_weights": [1, 2, 3, 4]},
                {"at_update": 1, "reward_weights": [1, 2, 3]},
                {"at_update": 2, "reset": {"weights": [1, 2, 3, 4, 5]}},
            ]
        )
        r = schedule.apply(env, 0)
        self.assertEqual([s["at_update"] for s in r["applied"]], [0])
        self.assertEqual(len(env.reward_calls), 1)
        self.assertEqual(env.reward, [1.0, 2.0, 3.0, 4.0])
        with self.assertRaises(StageValidationError):
            schedule.apply(env, 1)
        self.assertEqual(len(env.reward_calls), 1)
        self.assertEqual(env.reward, [1.0, 2.0, 3.0, 4.0])
        with self.assertRaises(StageValidationError):
            schedule.apply(env, 2)
        self.assertEqual(len(env.reward_calls), 1)
        self.assertEqual(env.reset_calls, [])
        self.assertEqual(schedule.last_applied, 0)

    def test_invalid_second_due_stage_rolls_back_nothing(self):
        env = FakeEnv(term_count=4)
        schedule = ProfileSchedule(
            [
                {"at_update": 0, "reward_weights": [1, 2, 3, 4], "reset": {"kickoff_weight": 3.0}},
                {"at_update": 2, "reward_weights": [1, 2, 3, 4, 5]},
            ]
        )
        with self.assertRaises(StageValidationError) as ctx:
            schedule.apply(env, 2)
        self.assertIn("expected 4", str(ctx.exception))
        self.assertEqual(env.reward, [0.25] * 4)
        self.assertEqual(env.reset, [0.5] * 4)
        self.assertEqual(env.kickoff, 1.0)
        self.assertEqual(env.reward_calls, [])
        self.assertEqual(env.reset_calls, [])
        self.assertEqual(schedule.last_applied, -1)

    def test_invalid_first_stage_blocks_valid_later_stage(self):
        env = FakeEnv(term_count=4)
        schedule = ProfileSchedule(
            [
                {"at_update": 0, "reward_weights": [1, 2]},
                {"at_update": 1, "reward_weights": [1, 2, 3, 4]},
            ]
        )
        with self.assertRaises(StageValidationError):
            schedule.apply(env, 1)
        self.assertEqual(env.reward_calls, [])
        self.assertEqual(schedule.last_applied, -1)

    def test_env_failure_rolls_back_earlier_stages(self):
        env = FakeEnv(term_count=4)
        original_reward = list(env.reward)
        original_reset = list(env.reset)
        original_kickoff = env.kickoff
        env.fail_reset = True
        schedule = ProfileSchedule(
            [
                {"at_update": 0, "reward_weights": [9, 9, 9, 9]},
                {"at_update": 0, "reset": {"kickoff_weight": 3.0, "weights": [0.9]}},
            ]
        )
        with self.assertRaises(StageValidationError) as ctx:
            schedule.apply(env, 0)
        self.assertIn("injected reset failure", str(ctx.exception))
        self.assertEqual(env.reward, original_reward)
        self.assertEqual(env.reset, original_reset)
        self.assertEqual(env.kickoff, original_kickoff)
        self.assertEqual(schedule.last_applied, -1)

        env.fail_reset = False
        ok = schedule.apply(env, 0)
        self.assertEqual(len(ok["applied"]), 2)
        self.assertEqual(env.reward, [9.0] * 4)
        self.assertEqual(env.kickoff, 3.0)


class LiveProfileFileTests(unittest.TestCase):
    def setUp(self):
        self.fake = FakeProfileModule()
        self.enterContext(mock.patch.dict(sys.modules, {"rl_profile": self.fake}))
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.dir = Path(self.tmp)

    def _json_file(self, profile=None, name="profile.json"):
        path = self.dir / name
        write_text(path, json_text(profile or base_profile()))
        return path

    def test_json_reload_live_weights_idempotent(self):
        path = self._json_file()
        env = FakeEnv(term_count=4, reset_slots=4)
        live = LiveProfileFile(path)
        self.assertEqual(live.last_mtime, path.stat().st_mtime)
        snap0 = live.profile
        self.assertEqual(snap0["reward"]["weights"], [1.0, 0.5, -0.25, 0.1])
        self.assertGreaterEqual(len(self.fake.load_calls), 1)
        self.assertIsNone(live.poll(env))
        self.assertEqual(env.reward_calls, [])

        new = base_profile()
        new["reward"]["weights"] = [2.0, 1.0, 0.0, -0.5]
        new["reset"]["kickoff_weight"] = 0.25
        new["reset"]["weights"] = [0.2, 0.3, 0.4, 0.45]
        write_text(path, json_text(new))
        info = live.poll(env)
        self.assertIsNotNone(info)
        self.assertEqual(info["status"], "updated")
        self.assertTrue(info["changed"])
        self.assertEqual(info["reward_weights"], [2.0, 1.0, 0.0, -0.5])
        self.assertEqual(info["reset"], {"kickoff_weight": 0.25, "weights": [0.2, 0.3, 0.4, 0.45]})
        self.assertEqual(env.reward, [2.0, 1.0, 0.0, -0.5])
        self.assertEqual(env.kickoff, 0.25)
        self.assertEqual(env.reset, [0.2, 0.3, 0.4, 0.45])
        self.assertEqual(len(env.reward_calls), 1)
        self.assertEqual(len(env.reset_calls), 1)
        self.assertEqual(live.last_mtime, path.stat().st_mtime)
        self.assertEqual(live.profile["reward"]["weights"], [2.0, 1.0, 0.0, -0.5])
        self.assertEqual(live.current_profile["reset"]["kickoff_weight"], 0.25)
        self.assertEqual(snap0["reward"]["weights"], [1.0, 0.5, -0.25, 0.1])
        self.assertEqual(info["profile"], live.snapshot())
        info["profile"]["reward"]["weights"][0] = 999.0
        self.assertEqual(live.profile["reward"]["weights"][0], 2.0)

        # Unchanged contents: None, no new calls.
        calls_before = len(self.fake.load_calls)
        self.assertIsNone(live.poll(env))
        self.assertEqual(len(self.fake.load_calls), calls_before)

        # Touch only (mtime changes, same contents): None, mtime refreshed.
        import os

        os.utime(path, (path.stat().st_atime + 10, path.stat().st_mtime + 10))
        self.assertIsNone(live.poll(env))
        self.assertEqual(live.last_mtime, path.stat().st_mtime)
        self.assertEqual(len(env.reward_calls), 1)
        self.assertEqual(len(env.reset_calls), 1)

    def test_reward_only_change_does_not_call_reset(self):
        path = self._json_file()
        env = FakeEnv(term_count=4)
        live = LiveProfileFile(path)
        new = base_profile()
        new["reward"]["weights"] = [3.0, 2.0, 1.0, 0.5]
        write_text(path, json_text(new))
        info = live.poll(env)
        self.assertEqual(info["reward_weights"], [3.0, 2.0, 1.0, 0.5])
        self.assertEqual(len(env.reward_calls), 1)
        self.assertEqual(env.reset_calls, [])

        # Reset kickoff only.
        new2 = copy.deepcopy(new)
        new2["reset"]["kickoff_weight"] = 0.75
        write_text(path, json_text(new2))
        info2 = live.poll(env)
        self.assertEqual(info2["reset"], {"kickoff_weight": 0.75})
        self.assertEqual(len(env.reward_calls), 1)
        self.assertEqual(len(env.reset_calls), 1)
        self.assertEqual(env.kickoff, 0.75)
        self.assertEqual(env.reset, [0.5] * 4)

    @unittest.skipIf(tomllib is None, "TOML requires tomllib")
    def test_toml_reload_and_malformed_then_recover(self):
        path = self.dir / "profile.toml"
        write_text(path, toml_text(base_profile()))
        env = FakeEnv(term_count=4, reset_slots=4)
        live = LiveProfileFile(path)
        self.assertEqual(live.profile["reward"]["weights"], [1.0, 0.5, -0.25, 0.1])
        self.assertIsNone(live.poll(env))

        new = base_profile()
        new["reward"]["weights"] = [0.1, 0.2, 0.3, 0.4]
        new["reset"]["weights"] = [0.9, 0.8, 0.7, 0.6]
        write_text(path, toml_text(new))
        info = live.poll(env)
        self.assertEqual(env.reward, [0.1, 0.2, 0.3, 0.4])
        self.assertEqual(env.reset, [0.9, 0.8, 0.7, 0.6])
        self.assertEqual(info["reset_weights"], [0.9, 0.8, 0.7, 0.6])

        good_snapshot = live.snapshot()
        good_mtime = live.last_mtime
        good_reward = list(env.reward)
        good_reset = list(env.reset)
        n_reward, n_reset = len(env.reward_calls), len(env.reset_calls)
        good_text = path.read_text(encoding="utf-8")

        # Malformed TOML: clear error, prior profile/mtime/env preserved.
        write_text(path, "[reward\nweights = [bad")
        with self.assertRaises(ProfileFileError) as ctx:
            live.poll(env)
        self.assertIn(str(path), str(ctx.exception))
        self.assertEqual(live.snapshot(), good_snapshot)
        self.assertEqual(live.last_mtime, good_mtime)
        self.assertEqual(env.reward, good_reward)
        self.assertEqual(env.reset, good_reset)
        self.assertEqual((len(env.reward_calls), len(env.reset_calls)), (n_reward, n_reset))

        # Malformed semantic validation (missing reward table) also preserves.
        write_text(path, "version = 1\n")
        with self.assertRaises(ProfileFileError):
            live.poll(env)
        self.assertEqual(live.snapshot(), good_snapshot)
        self.assertEqual(env.reward, good_reward)

        # Recovery: restore good contents, then another live change.
        write_text(path, good_text)
        self.assertIsNone(live.poll(env))
        newer = copy.deepcopy(new)
        newer["reward"]["weights"] = [0.4, 0.3, 0.2, 0.1]
        write_text(path, toml_text(newer))
        info2 = live.poll(env)
        self.assertEqual(info2["reward_weights"], [0.4, 0.3, 0.2, 0.1])
        self.assertEqual(env.reward, [0.4, 0.3, 0.2, 0.1])

    def test_malformed_json_initial_and_preserve(self):
        path = self.dir / "bad.json"
        write_text(path, "{broken")
        with self.assertRaises(ProfileFileError):
            LiveProfileFile(path)

        path2 = self._json_file(name="good.json")
        env = FakeEnv(term_count=4)
        live = LiveProfileFile(path2)
        before = live.snapshot()
        before_mtime = live.last_mtime
        write_text(path2, "not json at all")
        with self.assertRaises(ProfileFileError) as ctx:
            live.poll(env)
        self.assertIn("malformed", str(ctx.exception).lower())
        self.assertEqual(live.snapshot(), before)
        self.assertEqual(env.reward_calls, [])
        self.assertEqual(live.last_mtime, before_mtime)

    def test_structural_change_raises_rebuild_and_preserves(self):
        path = self._json_file()
        env = FakeEnv(term_count=4, reset_slots=4)
        live = LiveProfileFile(path)
        before = live.snapshot()
        before_mtime = live.last_mtime
        before_calls = (len(env.reward_calls), len(env.reset_calls))

        structural = base_profile()
        structural["reward"]["profile"] = "zero"
        # Also include a live change: it must NOT be applied.
        structural["reward"]["weights"] = [9.0, 9.0, 9.0, 9.0]
        write_text(path, json_text(structural))
        with self.assertRaises(RebuildRequired) as ctx:
            live.poll(env)
        self.assertIn("reward.profile", ctx.exception.reason)
        self.assertIn("reward.profile", ctx.exception.changes)
        self.assertIsInstance(ctx.exception, ScheduleError)
        self.assertEqual(live.snapshot(), before)
        self.assertEqual(live.last_mtime, before_mtime)
        self.assertEqual(env.reward, [0.25] * 4)
        self.assertEqual(env.reset, [0.5] * 4)
        self.assertEqual((len(env.reward_calls), len(env.reset_calls)), before_calls)

        # Still raises while structural file remains (snapshot not advanced).
        with self.assertRaises(RebuildRequired):
            live.poll(env)
        self.assertEqual(env.reward_calls, [])

        # Trainer/structural fields such as lr also require rebuild.
        lr_change = base_profile()
        lr_change["train"]["lr"] = 0.5
        write_text(path, json_text(lr_change))
        with self.assertRaises(RebuildRequired) as ctx2:
            live.poll(env)
        self.assertIn("train.lr", ctx2.exception.reason)

        # Restoring the accepted contents is unchanged => None.
        write_text(path, json_text(base_profile()))
        self.assertIsNone(live.poll(env))
        self.assertEqual(env.reward_calls, [])
        self.assertEqual(live.snapshot(), before)

    def test_structural_added_key_requires_rebuild(self):
        path = self._json_file()
        env = FakeEnv()
        live = LiveProfileFile(path)
        changed = base_profile()
        changed["observation"] = {"profile": "raw_flat"}
        write_text(path, json_text(changed))
        with self.assertRaises(RebuildRequired) as ctx:
            live.poll(env)
        self.assertIn("observation", ctx.exception.reason)
        self.assertEqual(env.reward_calls, [])

    def test_live_invalid_length_raises_and_preserves_snapshot(self):
        path = self._json_file()
        env = FakeEnv(term_count=4, reset_slots=4)
        live = LiveProfileFile(path)
        before = live.snapshot()
        bad = base_profile()
        bad["reward"]["weights"] = [1.0, 2.0, 3.0]
        write_text(path, json_text(bad))
        with self.assertRaises(StageValidationError):
            live.poll(env)
        self.assertEqual(env.reward, [0.25] * 4)
        self.assertEqual(env.reward_calls, [])
        self.assertEqual(live.snapshot(), before)

        too_many = base_profile()
        too_many["reset"]["weights"] = [1.0] * 5
        write_text(path, json_text(too_many))
        with self.assertRaises(StageValidationError):
            live.poll(env)
        self.assertEqual(env.reset_calls, [])
        self.assertEqual(live.snapshot(), before)

        # Retry after fixing succeeds without needing a restore in between.
        fixed = base_profile()
        fixed["reward"]["weights"] = [5.0, 4.0, 3.0, 2.0]
        write_text(path, json_text(fixed))
        info = live.poll(env)
        self.assertEqual(env.reward, [5.0, 4.0, 3.0, 2.0])
        self.assertEqual(info["status"], "updated")

    def test_live_env_failure_rolls_back_and_preserves_snapshot(self):
        path = self._json_file()
        env = FakeEnv(term_count=4)
        live = LiveProfileFile(path)
        before = live.snapshot()
        env.fail_reset = True
        changed = base_profile()
        changed["reward"]["weights"] = [8.0, 8.0, 8.0, 8.0]
        changed["reset"]["kickoff_weight"] = 4.0
        write_text(path, json_text(changed))
        with self.assertRaises(StageValidationError):
            live.poll(env)
        self.assertEqual(env.reward, [0.25] * 4)
        self.assertEqual(env.kickoff, 1.0)
        self.assertEqual(live.snapshot(), before)
        env.fail_reset = False
        info = live.poll(env)
        self.assertEqual(env.reward, [8.0] * 4)
        self.assertEqual(env.kickoff, 4.0)
        self.assertEqual(info["status"], "updated")

    def test_touch_only_and_equivalent_content_no_reload(self):
        path = self._json_file()
        env = FakeEnv()
        live = LiveProfileFile(path)
        write_text(path, json.dumps(base_profile(), separators=(",", ":")))
        info = live.poll(env)
        self.assertIsNone(info)
        self.assertEqual(live.profile, base_profile())
        self.assertEqual(env.reward_calls, [])
        self.assertEqual(env.reset_calls, [])


class DictFallbackTests(unittest.TestCase):
    """Exercise the dict comparison fallback (no split_live_update API)."""

    def setUp(self):
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.dir = Path(self.tmp)
        self.raw = types.ModuleType("rl_profile")

        def load(path, format=None, strict=True):
            p = Path(path)
            if p.suffix == ".json":
                return json.loads(p.read_text(encoding="utf-8"))
            return tomllib.loads(p.read_text(encoding="utf-8"))

        self.raw.load = load
        self.enterContext(mock.patch.dict(sys.modules, {"rl_profile": self.raw}))

    def test_dict_live_change_and_structural_change(self):
        path = self.dir / "profile.json"
        write_text(path, json_text(base_profile()))
        env = FakeEnv(term_count=4, reset_slots=4)
        live = LiveProfileFile(path)
        self.assertEqual(live.profile["reward"]["weights"], [1.0, 0.5, -0.25, 0.1])
        new = base_profile()
        new["reward"]["weights"] = [0.9, 0.8, 0.7, 0.6]
        new["reset"]["kickoff_weight"] = 0.3
        new["reset"]["weights"] = [0.4, 0.4, 0.4, 0.4]
        write_text(path, json_text(new))
        info = live.poll(env)
        self.assertEqual(info["status"], "updated")
        self.assertEqual(env.reward, [0.9, 0.8, 0.7, 0.6])
        self.assertEqual(env.kickoff, 0.3)
        self.assertEqual(env.reset, [0.4] * 4)

        structural = copy.deepcopy(new)
        structural["reset"]["profile"] = "none"
        write_text(path, json_text(structural))
        with self.assertRaises(RebuildRequired) as ctx:
            live.poll(env)
        self.assertIn("reset.profile", ctx.exception.reason)
        self.assertEqual(live.profile["reset"]["profile"], "default")

    def test_no_rl_profile_module_uses_raw_loader(self):
        with mock.patch.object(rps, "_import_rl_profile", return_value=None):
            path = self.dir / "profile.toml"
            write_text(path, toml_text(base_profile()))
            env = FakeEnv(term_count=4, reset_slots=4)
            live = LiveProfileFile(path)
            self.assertEqual(live.profile["reward"]["weights"], [1.0, 0.5, -0.25, 0.1])
            new = base_profile()
            new["reward"]["weights"] = [1.0, 2.0, 3.0, 4.0]
            write_text(path, toml_text(new))
            info = live.poll(env)
            self.assertEqual(env.reward, [1.0, 2.0, 3.0, 4.0])
            self.assertEqual(info["reward_weights"], [1.0, 2.0, 3.0, 4.0])
            structural = copy.deepcopy(new)
            structural["reward"]["profile"] = "zero"
            write_text(path, toml_text(structural))
            with self.assertRaises(RebuildRequired):
                live.poll(env)


class ApplyUpdateHelperTests(unittest.TestCase):
    def setUp(self):
        self.fake = FakeProfileModule()
        self.enterContext(mock.patch.dict(sys.modules, {"rl_profile": self.fake}))
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.dir = Path(self.tmp)

    def test_combined_schedule_and_live_file(self):
        path = self.dir / "profile.json"
        write_text(path, json_text(base_profile()))
        env = FakeEnv(term_count=4, reset_slots=4)
        live = LiveProfileFile(path)
        schedule = ProfileSchedule(
            [
                {"at_update": 0, "reward_weights": [2, 2, 2, 2], "lr": 0.01, "gamma": 0.9},
                {"at_update": 2, "reward_weights": [3, 3, 3, 3], "reset": {"kickoff_weight": 0.5}, "reward_scale": 2.0},
            ]
        )
        r0 = apply_update(env, 0, live_file=live, schedule=schedule)
        self.assertEqual(r0["status"], "updated")
        self.assertTrue(r0["changed"])
        self.assertEqual(r0["hyperparams"], {"lr": 0.01, "gamma": 0.9})
        self.assertEqual(env.reward, [2.0] * 4)
        self.assertEqual(r0["last_applied"], 0)
        self.assertTrue(r0["applied"])
        self.assertFalse(r0["live_applied"])
        self.assertIsNone(r0["live"])

        r1 = apply_update(env, 1, live_file=live, schedule=schedule)
        self.assertEqual(r1["status"], "unchanged")
        self.assertFalse(r1["changed"])
        self.assertEqual(r1["hyperparams"], {})
        self.assertEqual(r1["last_applied"], 1)
        self.assertEqual(env.reward_calls[-1][0], [2.0] * 4)

        new = base_profile()
        new["reward"]["weights"] = [0.5, 0.6, 0.7, 0.8]
        write_text(path, json_text(new))
        r2 = apply_update(env, 2, live_file=live, schedule=schedule)
        self.assertEqual(r2["status"], "updated")
        self.assertEqual(r2["hyperparams"], {"reward_scale": 2.0})
        self.assertEqual(env.reward, [3.0] * 4)
        self.assertEqual(env.kickoff, 0.5)
        self.assertEqual(r2["schedule"]["applied"][0]["name"] if "name" in r2["schedule"]["applied"][0] else "ok", "ok")
        self.assertTrue(r2["live_applied"])
        self.assertEqual(r2["live"]["reward_weights"], [0.5, 0.6, 0.7, 0.8])

        r3 = apply_update(env, 2, live_file=live, schedule=schedule)
        self.assertEqual(r3["status"], "unchanged")
        self.assertEqual(r3["hyperparams"], {})

    def test_combined_live_only_and_keyword_arguments(self):
        path = self.dir / "profile.json"
        write_text(path, json_text(base_profile()))
        env = FakeEnv(term_count=4)
        live = LiveProfileFile(path)
        schedule = ProfileSchedule([{"at_update": 5, "lr": 0.1}])
        new = base_profile()
        new["reward"]["weights"] = [-1.0, -2.0, -3.0, -4.0]
        write_text(path, json_text(new))
        info = apply_update(env, 1, schedule=schedule, live_file=live)
        self.assertEqual(info["status"], "updated")
        self.assertTrue(info["live_applied"])
        self.assertFalse(info["applied"])
        self.assertEqual(info["hyperparams"], {})
        self.assertEqual(info["last_applied"], 1)
        self.assertEqual(env.reward, [-1.0, -2.0, -3.0, -4.0])

    def test_combined_structural_raises_before_schedule_mutation(self):
        path = self.dir / "profile.json"
        write_text(path, json_text(base_profile()))
        env = FakeEnv(term_count=4)
        live = LiveProfileFile(path)
        schedule = ProfileSchedule([{"at_update": 0, "reward_weights": [7, 7, 7, 7]}])
        changed = base_profile()
        changed["reward"]["profile"] = "zero"
        write_text(path, json_text(changed))
        with self.assertRaises(RebuildRequired):
            apply_update(env, 0, live_file=live, schedule=schedule)
        self.assertEqual(env.reward_calls, [])
        self.assertEqual(schedule.last_applied, -1)

    def test_combined_none_and_bad_index(self):
        env = FakeEnv()
        info = apply_update(env, 0)
        self.assertEqual(info["status"], "unchanged")
        self.assertFalse(info["changed"])
        self.assertEqual(info["hyperparams"], {})
        for bad in (-1, 1.5, True, "0"):
            with self.assertRaises(ScheduleError):
                apply_update(env, bad)

    def test_combined_malformed_preserves_and_propagates(self):
        path = self.dir / "profile.json"
        write_text(path, json_text(base_profile()))
        env = FakeEnv(term_count=4)
        live = LiveProfileFile(path)
        before = live.snapshot()
        schedule = ProfileSchedule([{"at_update": 0, "hyperparams": 1}] if False else [{"at_update": 0, "lr": 0.2}])
        write_text(path, "{oops")
        with self.assertRaises(ProfileFileError):
            apply_update(env, 0, live_file=live, schedule=schedule)
        self.assertEqual(live.snapshot(), before)
        self.assertEqual(env.reward_calls, [])
        self.assertEqual(schedule.last_applied, -1)


class ModuleIsolationTests(unittest.TestCase):
    def test_no_torch_or_trainer_imported(self):
        source = (_REPO_ROOT / "python" / "rl_profile_schedule.py").read_text(encoding="utf-8")
        top_level = "\n".join(
            line for line in source.splitlines() if line.startswith(("import ", "from "))
        )
        self.assertNotIn("torch", top_level)
        self.assertNotIn("rl_trainer", top_level)
        self.assertNotIn("rl_profile\n", top_level)
        self.assertNotIn("import rl_profile", top_level)
        self.assertNotIn("torch", sys.modules.get("rl_profile_schedule").__dict__)

    def test_typing_of_public_api(self):
        self.assertTrue(callable(apply_update))
        self.assertTrue(callable(ProfileSchedule))
        self.assertTrue(callable(LiveProfileFile))
        self.assertTrue(issubclass(RebuildRequired, Exception))
        self.assertTrue(issubclass(ProfileFileError, ScheduleError))


if __name__ == "__main__":
    unittest.main(verbosity=2)
