"""CPU-only tests for python/rl_profile.py (no compiled extension needed)."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_PYTHON = str(_ROOT / "python")
if _PYTHON not in sys.path:
    sys.path.insert(0, _PYTHON)

import rl_profile as rp
import rl_schema as rs


class FakeEnv:
    def __init__(self):
        self.reward_calls = []
        self.reset_calls = []

    def set_reward_weights(self, weights):
        self.reward_calls.append(list(weights))
        return {"term_count": len(weights), "weights": list(weights)}

    def set_reset_weights(self, kickoff_weight=None, weights=None):
        self.reset_calls.append((kickoff_weight, None if weights is None
                                 else list(weights)))
        return {"kickoff_weight": kickoff_weight, "weights": weights}


def affine_activation(value):
    return value * 2.0


class TinyPolicy:
    def __init__(self, obs_shapes=None, action_shape=None, hidden=32,
                 activation=None):
        self.obs_shapes = obs_shapes
        self.action_shape = action_shape
        self.hidden = hidden
        self.activation = activation


class StandalonePolicy:
    def __init__(self, width=8):
        self.width = width


REGISTERED_POLICY = TinyPolicy(hidden=77)


def make_policy(obs_shapes, action_shape, width=64, activation=None):
    return {
        "obs_shapes": obs_shapes,
        "action_shape": action_shape,
        "width": width,
        "activation": activation,
    }


class TrainingProfileTests(unittest.TestCase):
    def custom_obs(self):
        return rs.ObsSpec(
            outputs=[rs.OutputSpec(
                name="raw_flat", layout="scalar_flat",
                shape=rs.OutputDimension(rank=2, sizes=[2, 81]),
            )],
            sections=[rs.ScalarBlockSection(
                output_id=0, start_offset=0, scope="per_player",
                frame="world", anchor="ball",
                fields=[rs.ObsField(source="ball", property="ball_pos_x")],
            )],
        )

    def test_defaults_and_version(self):
        p = rp.TrainingProfile()
        p.validate()
        c = p.to_dict()
        self.assertEqual(c["version"], 1)
        self.assertEqual(c["observation"]["profile"], "nexto")
        self.assertEqual(c["reward"]["profile"], "nexto")
        self.assertEqual(c["reset"]["profile"], "default")
        self.assertEqual(c["action"]["profile"], "continuous")
        self.assertEqual(rp.TrainingProfile.from_dict(c).to_dict(), c)
        with self.assertRaises(rp.ProfileValidationError):
            rp.TrainingProfile(version=2).validate()
        with self.assertRaises(TypeError):
            rp.TrainingProfile(version=True).validate()

    def test_json_roundtrip_and_partial_dict(self):
        p = rp.from_existing_profiles(
            "nexto", "nexto", "default", "discrete",
            soccar_dir="E:/meshes/soccar", count=8, ticks=4,
            collect_final_obs=True, seed=7,
        )
        p = p.merge({
            "action": {"table": [[0.25 * c for c in range(8)],
                                 [0.0] * 8]},
            "reward": {"weights": [10.0, 1.0, 0.5]},
            "reset": {"weights": [1.0, 0.5], "kickoff_weight": 0.25},
            "train": {"lr": 1e-4, "updates": 3},
        })
        text = p.to_json()
        loaded = rp.TrainingProfile.from_json(text)
        self.assertEqual(loaded.to_dict(), p.to_dict())
        self.assertEqual(loaded.to_dict(), json.loads(text))
        self.assertEqual(loaded.action["table_rows"], 2)
        self.assertEqual(loaded.train["lr"], 1e-4)
        partial = rp.TrainingProfile.from_dict({
            "env": {"count": 5, "ticks": 2},
            "train": {"hidden": 64},
        })
        self.assertEqual(partial.env["count"], 5)
        self.assertEqual(partial.env["max_episode_steps"], 900)
        self.assertEqual(partial.train["hidden"], 64)
        self.assertEqual(partial.train["epochs"], 2)

    def test_toml_roundtrip_and_file_io(self):
        p = rp.TrainingProfile.from_dict({
            "env": {"count": 4, "soccar_dir": "E:/mesh dir/soccar",
                    "collect_final_obs": False},
            "action": {"profile": "discrete", "table_rows": 3,
                       "tolerances": [0.01] * 8},
            "reward": {"profile": "custom",
                       "reward_spec": rs.make_reward_profile("nexto"),
                       "weights": [10.0, -0.5]},
            "reset": {"profile": "custom",
                      "reset_spec": rs.make_reset_profile("default"),
                      "weights": [0.5, 0.25, 0.25],
                      "kickoff_weight": 2.0},
            "train": {"lr": 1e-4, "lam": 0.9, "gamma": 0.995},
            "extra": {"nested": {"flag": True, "items": [1, "two", 3.5]}},
            "schedule": {"stages": [{"name": "warmup", "lr": 1e-4}]},
            "data": {"notes": "line\nquoted \"text\""},
        })
        text = p.to_toml()
        loaded = rp.TrainingProfile.from_toml(text)
        self.assertEqual(loaded.to_dict(), p.to_dict())
        self.assertIn("[reward.reward_spec]", text)
        self.assertNotIn("None", text)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "nested"
            json_path = p.save(root / "profile.json")
            toml_path = p.save(root / "profile.toml")
            self.assertEqual(rp.TrainingProfile.load(json_path).to_dict(),
                             p.to_dict())
            self.assertEqual(rp.TrainingProfile.from_file(toml_path).to_dict(),
                             p.to_dict())
            self.assertTrue(toml_path.exists())
            (root / "profile.txt").write_text(p.to_json(), encoding="utf-8")
            self.assertEqual(
                rp.TrainingProfile.from_file(root / "profile.txt",
                                             format="json").to_dict(),
                p.to_dict(),
            )
            with self.assertRaises(rp.ProfileFormatError):
                rp.TrainingProfile.from_file(root / "profile.txt")
            json_path.write_text("{not valid", encoding="utf-8")
            with self.assertRaises(rp.ProfileFormatError):
                rp.TrainingProfile.from_file(json_path)
            bad_toml = pathlib_bad(root / "bad.toml")
            with self.assertRaises(rp.ProfileFormatError):
                rp.TrainingProfile.from_file(bad_toml)
            with self.assertRaises(rp.ProfileFormatError):
                p.save(root / "profile.xyz")

    def test_toml_null_policy(self):
        p = rp.TrainingProfile()
        self.assertEqual(rp.TrainingProfile.from_toml(p.to_toml()).to_dict(),
                         p.to_dict())
        p.extra["bad"] = None
        with self.assertRaises(rp.ProfileFormatError):
            p.to_toml()
        p = rp.TrainingProfile()
        p.schedule["bad"] = [None]
        with self.assertRaises(rp.ProfileFormatError):
            p.to_toml()

    def test_yaml_roundtrip_or_clear_import_error(self):
        if importlib.util.find_spec("yaml") is None:
            with self.assertRaises(ImportError):
                rp.TrainingProfile().to_yaml()
            return
        p = rp.from_existing_profiles("raw_flat", "zero", "none", "discrete",
                                      count=3)
        text = p.to_yaml()
        self.assertEqual(rp.TrainingProfile.from_yaml(text).to_dict(),
                         p.to_dict())
        with tempfile.TemporaryDirectory() as tmp:
            path = p.save(Path(tmp) / "profile.yml")
            self.assertEqual(rp.TrainingProfile.load(path).to_dict(),
                             p.to_dict())

    def test_merge_is_deep_and_non_mutating(self):
        base = rp.from_existing_profiles(count=4, ticks=8)
        before = base.to_dict()
        merged = base.merge({
            "env": {"count": 12},
            "train": {"lr": 2e-4, "epochs": 5},
            "extra": {"team": {"name": "blue"}},
        })
        self.assertEqual(base.to_dict(), before)
        self.assertEqual(merged.env["count"], 12)
        self.assertEqual(merged.env["ticks"], 8)
        self.assertEqual(merged.train["lr"], 2e-4)
        self.assertEqual(merged.train["updates"], 4)
        self.assertEqual(merged.train["epochs"], 5)
        again = merged.merge({"extra": {"team": {"seed": 3}}})
        self.assertEqual(again.extra["team"], {"name": "blue", "seed": 3})
        self.assertEqual(merged.extra["team"], {"name": "blue"})
        merged.extra["team"]["name"] = "changed"
        self.assertEqual(base.extra, {})
        with self.assertRaises(TypeError):
            base.merge(["not", "a", "dict"])
        # Lists replace, not concatenate.
        w = rp.TrainingProfile(reward={"weights": [1.0, 2.0]}).merge(
            {"reward": {"weights": [3.0]}}
        )
        self.assertEqual(w.reward["weights"], [3.0])
        # Switching named profiles clears stale custom specs only when supplied.
        disc = rp.from_existing_profiles(action_profile="discrete").merge(
            {"action": {"profile": "continuous"}}
        )
        self.assertEqual(rp.TrainingProfile.from_dict(
            disc.to_dict() | {"action": {"profile": "continuous"}}
        ).action["table_rows"], 0)

    def test_dataclass_and_plain_dict_io(self):
        p = rp.from_existing_profiles(count=7)
        plain = p.to_dict()
        self.assertEqual(rp.TrainingProfile.from_dict(plain).to_dict(), plain)
        copy_dc = p.to_dataclass()
        self.assertIsInstance(copy_dc, rp.TrainingProfile)
        self.assertIsNot(copy_dc.env, p.env)
        self.assertEqual(rp.TrainingProfile.from_dataclass(copy_dc).to_dict(),
                         plain)
        other = dataclasses.make_dataclass("Other", ["env", "train"])(
            {"count": 2}, {"lr": 0.001}
        )
        self.assertEqual(rp.TrainingProfile.from_dataclass(other).env["count"],
                         2)
        with self.assertRaises(TypeError):
            rp.TrainingProfile.from_dict([])
        with self.assertRaises(TypeError):
            rp.TrainingProfile.from_dataclass({"env": {}})

    def test_validation_errors_are_clear(self):
        cases = [
            ({"env": {"count": 0}}, "env.count"),
            ({"env": {"ticks": 256}}, "env.ticks"),
            ({"env": {"ticks": True}}, "env.ticks"),
            ({"env": {"max_steps_since_touch": -1}},
             "env.max_steps_since_touch"),
            ({"env": {"soccar_dir": ""}}, "env.soccar_dir"),
            ({"action": {"profile": "fuzzy"}}, "action.profile"),
            ({"action": {"profile": "continuous", "table_rows": 1}},
             "action.table_rows"),
            ({"action": {"profile": "discrete", "table_rows": 0}},
             "action.table_rows"),
            ({"action": {"profile": "discrete", "table_rows": 513}},
             "action.table_rows"),
            ({"action": {"profile": "discrete", "table": [[0.0] * 7]}},
             "action.table[0]"),
            ({"action": {"profile": "discrete",
                         "table": [[float("nan")] * 8]}}, "action.table"),
            ({"reward": {"profile": "zero", "reward_spec": {}}},
             "reward.reward_spec"),
            ({"reward": {"profile": "custom"}}, "reward.reward_spec"),
            ({"reward": {"weights": [float("inf")]}},
             "reward.weights[0]"),
            ({"reset": {"weights": [1.0] * 9}}, "reset.weights"),
            ({"reset": {"kickoff_weight": -0.1}},
             "reset.kickoff_weight"),
            ({"reset": {"weights": [1000001.0]}},
             "reset.weights[0]"),
            ({"observation": {"profile": "custom"}},
             "observation.obs_spec"),
            ({"train": {"lr": 0.0}}, "train.lr"),
            ({"train": {"gamma": 1.1}}, "train.gamma"),
            ({"train": {"lam": -0.1}}, "train.lam"),
            ({"train": {"clip_eps": -1}}, "train.clip_eps"),
            ({"train": {"vf_coef": -1}}, "train.vf_coef"),
            ({"train": {"ent_coef": -1}}, "train.ent_coef"),
            ({"train": {"grad_clip": -1}}, "train.grad_clip"),
            ({"train": {"rollout_steps": 0}}, "train.rollout_steps"),
            ({"train": {"minibatch_size": 0}}, "train.minibatch_size"),
            ({"train": {"hidden": 0}}, "train.hidden"),
            ({"train": {"device_index": -1}}, "train.device_index"),
            ({"logging": {"interval": 0}}, "logging.interval"),
            ({"checkpoint": {"keep_last": 0}}, "checkpoint.keep_last"),
            ({"checkpoint": {"save_optimizer": 1}},
             "checkpoint.save_optimizer"),
            ({"extra": {"bad": object()}}, "extra.bad"),
            ({"extra": {"nan": float("nan")}}, "extra.nan"),
            ({"schedule": {"lr": float("inf")}}, "schedule.lr"),
        ]
        for data, needle in cases:
            with self.subTest(data=data):
                with self.assertRaises((ValueError, TypeError)) as ctx:
                    rp.TrainingProfile.from_dict(data)
                self.assertIn(needle, str(ctx.exception))

    def test_strict_unknown_sections_and_extra_escape(self):
        plain = rp.TrainingProfile().to_dict()
        with self.assertRaises(rp.ProfileValidationError) as ctx:
            rp.TrainingProfile.from_dict(plain | {"mystery": {"x": 1}})
        self.assertIn("mystery", str(ctx.exception))
        self.assertIn("extra", str(ctx.exception))
        for section in ("env", "train", "logging", "checkpoint"):
            bad = rp.TrainingProfile().to_dict()
            bad[section]["bogus_field"] = 1
            with self.assertRaises(rp.ProfileValidationError) as ctx:
                rp.TrainingProfile.from_dict(bad)
            self.assertIn("bogus_field", str(ctx.exception))
            self.assertIn(section, str(ctx.exception))
        ext = rp.TrainingProfile.from_dict(
            plain | {"mystery": {"x": 1}}, strict=False
        )
        self.assertEqual(ext.extra["mystery"], {"x": 1})
        self.assertIn("mystery", ext.to_dict()["extra"])
        lenient = rp.TrainingProfile.from_dict(
            {"train": {"lr": 0.1, "experimental": True}},
            strict=False,
        )
        self.assertEqual(lenient.train["lr"], 0.1)
        self.assertEqual(lenient.extra["train"], {"experimental": True})
        self.assertEqual(rp.TrainingProfile.from_dict(
            lenient.to_dict()).extra["train"], {"experimental": True})
        with self.assertRaises(rp.ProfileValidationError):
            rp.TrainingProfile.from_dict(
                plain | {"mystery": 1, "extra": {"mystery": 2}},
                strict=False,
            )
        bad_extra = rp.TrainingProfile().to_dict()
        bad_extra["extra"] = {"x": (1, 2, {"y": (3,)})}
        self.assertEqual(rp.TrainingProfile.from_dict(bad_extra).extra,
                         {"x": [1, 2, {"y": [3]}]})

    def test_existing_profile_builders_and_aliases(self):
        p = rp.from_existing_profiles(
            obs_profile="raw_flat", reward_profile="zero",
            reset_profile="none", action_profile="continuous",
            soccar="E:/custom/soccar", count=32, device_index=1, seed=99,
            ticks=16, max_episode_steps=500, max_steps_since_touch=0,
            collect_final_obs=False,
        )
        self.assertEqual(p.observation["profile"], "raw_flat")
        self.assertEqual(p.reward["profile"], "zero")
        self.assertEqual(p.reset["profile"], "none")
        self.assertEqual(p.env["soccar_dir"], "E:/custom/soccar")
        self.assertEqual(p.env["count"], 32)
        self.assertEqual(p.env["max_steps_since_touch"], 0)
        self.assertEqual(rp.TrainingProfile.from_existing_profiles(
            action_profile="discrete").action["table_rows"], 27)
        with self.assertRaises(rp.ProfileValidationError):
            rp.from_existing_profiles(obs_profile="unknown")
        with self.assertRaises(rp.ProfileValidationError):
            rp.from_existing_profiles(bogus=1)
        with self.assertRaises(rp.ProfileValidationError):
            rp.from_existing_profiles(action_profile="bogus")
        self.assertEqual(rp.from_existing_profiles().to_dict(),
                         rp.TrainingProfile.from_existing_profiles().to_dict())
        self.assertEqual(rp.TrainingProfile.from_dict({
            "action": {"kind": "discrete", "rows": 4,
                       "table_data": [[0.0] * 8 for _ in range(4)]},
        }).action["table_rows"], 4)
        self.assertEqual(rp.TrainingProfile.from_dict({
            "env": {"soccar": "x"},
        }).env["soccar_dir"], "x")

    def test_train_stepper_kwargs_and_trainer_kwargs(self):
        p = rp.from_existing_profiles(count=8, ticks=4, seed=11)
        kw = rp.train_stepper_kwargs(p)
        self.assertEqual(set(kw), {
            "soccar_dir", "count", "device_index", "seed", "obs_profile",
            "reward_profile", "reset_profile", "action_profile",
            "action_table", "ticks", "max_episode_steps",
            "max_steps_since_touch", "collect_final_obs", "obs_spec",
            "reward_spec", "reset_spec", "action_spec",
        })
        self.assertEqual(kw["soccar_dir"], p.env["soccar_dir"])
        self.assertEqual(kw["count"], 8)
        self.assertEqual(kw["ticks"], 4)
        self.assertEqual(kw["seed"], 11)
        self.assertEqual(kw["obs_profile"], "nexto")
        self.assertEqual(kw["reward_profile"], "nexto")
        self.assertEqual(kw["reset_profile"], "default")
        self.assertEqual(kw["action_profile"], "continuous")
        self.assertIsNone(kw["action_table"])
        self.assertEqual(kw["action_spec"], {"kind": "continuous8", "rows": 0})
        self.assertIsNone(kw["obs_spec"])
        self.assertIsNone(kw["reward_spec"])
        self.assertIsNone(kw["reset_spec"])
        self.assertEqual(kw["collect_final_obs"],
                         p.env["collect_final_obs"])
        self.assertTrue(kw["collect_final_obs"])
        self.assertEqual(p.train_stepper_kwargs(), kw)
        self.assertEqual(rp.trainer_kwargs(p), kw)
        self.assertEqual(p.trainer_kwargs(), kw)
        with self.assertRaises(rp.ProfileValidationError):
            rp.train_stepper_kwargs(p, action_table=object())
        with self.assertRaises(rp.ProfileValidationError):
            rp.train_stepper_kwargs(p, action_table=object())
        # Custom specs become canonical dicts and built-in profiles are ignored.
        custom = p.merge({
            "observation": {"profile": "custom",
                            "obs_spec": self.custom_obs()},
            "reward": {"profile": "custom",
                       "reward_spec": rs.RewardSpec(terms=[
                           rs.RewardTerm(kind="goal_event",
                                         target="zero_sum", weight=10.0)
                       ])},
            "reset": {"profile": "custom",
                      "reset_spec": rs.make_reset_profile("default")},
        })
        ckw = rp.train_stepper_kwargs(custom)
        self.assertEqual(ckw["obs_spec"], self.custom_obs().to_dict())
        self.assertIsInstance(ckw["obs_spec"], dict)
        self.assertEqual(ckw["reward_spec"].keys(), {"terms"})
        self.assertEqual(ckw["reset_spec"], rs.make_reset_profile("default"))
        # Raw dict specs and dict profiles work too.
        dkw = rp.train_stepper_kwargs(custom.to_dict())
        self.assertEqual(dkw, ckw)
        raw_custom = p.merge({
            "observation": {"profile": "custom",
                            "obs_spec": self.custom_obs().to_dict()},
        })
        self.assertEqual(rp.train_stepper_kwargs(raw_custom)["obs_spec"],
                         self.custom_obs().to_dict())
        # Discrete: explicit action_table is passed through; missing table is
        # materialized when torch is available.
        disc = rp.from_existing_profiles(action_profile="discrete",
                                         count=2)
        token = object()
        dkw = rp.train_stepper_kwargs(disc, action_table=token)
        self.assertIs(dkw["action_table"], token)
        self.assertEqual(dkw["action_profile"], "discrete")
        self.assertEqual(dkw["action_spec"],
                         {"kind": "discrete_lookup", "rows": 27})
        if importlib.util.find_spec("torch") is not None:
            materialized = rp.train_stepper_kwargs(disc)["action_table"]
            self.assertEqual(tuple(materialized.shape), (27, 8))
            self.assertEqual(str(materialized.device), "cpu")

    def test_train_args_mapping(self):
        p = rp.from_existing_profiles(
            "raw_flat", "zero", "none", count=6, ticks=2, seed=5,
            soccar_dir="E:/soccar",
        ).merge({
            "train": {"rollout_steps": 3, "updates": 7, "epochs": 4,
                      "minibatch_size": 33, "hidden": 48, "lr": 0.001,
                      "gamma": 0.9, "lam": 0.8, "clip_eps": 0.15,
                      "vf_coef": 0.4, "ent_coef": 0.02, "grad_clip": 0.3,
                      "device_index": 1},
            "logging": {"log_dir": "runs/default"},
        })
        args = rp.train_args(p)
        self.assertIsInstance(args, rp.TrainArgs)
        self.assertEqual(args.soccar, "E:/soccar")
        self.assertEqual(args.obs_profile, "raw_flat")
        self.assertEqual(args.reward_profile, "zero")
        self.assertEqual(args.reset_profile, "none")
        self.assertEqual(args.count, 6)
        self.assertEqual(args.rollout_steps, 3)
        self.assertEqual(args.updates, 7)
        self.assertEqual(args.epochs, 4)
        self.assertEqual(args.minibatch_size, 33)
        self.assertEqual(args.hidden, 48)
        self.assertEqual(args.lr, 0.001)
        self.assertEqual(args.gamma, 0.9)
        self.assertEqual(args.lam, 0.8)
        self.assertEqual(args.clip_eps, 0.15)
        self.assertEqual(args.vf_coef, 0.4)
        self.assertEqual(args.ent_coef, 0.02)
        self.assertEqual(args.grad_clip, 0.3)
        self.assertEqual(args.ticks, 2)
        self.assertEqual(args.max_episode_steps, 900)
        self.assertEqual(args.max_steps_since_touch, 225)
        self.assertTrue(args.collect_final_obs)
        self.assertEqual(args.seed, 5)
        self.assertEqual(args.device_index, 1)
        self.assertFalse(args.smoke)
        self.assertEqual(args["lr"], 0.001)
        self.assertIn("lr", args)
        self.assertEqual(args.get("missing", 9), 9)
        self.assertEqual(args.out_dir, str(Path("runs/default")))
        custom_out = rp.train_args(p, out_dir="E:/out")
        self.assertEqual(custom_out.out_dir, str(Path("E:/out")))
        self.assertEqual(p.train_args().lr, 0.001)
        custom = p.merge({"observation": {"profile": "custom",
                                          "obs_spec": self.custom_obs()}})
        with self.assertRaises(rp.ProfileValidationError):
            rp.train_args(custom)

    def test_apply_runtime_reward_and_reset_live(self):
        p = rp.from_existing_profiles(count=2)
        self.assertEqual(p.runtime_overrides, {
            "reward_weights": None,
            "reset_weights": None,
            "kickoff_weight": None,
        })
        env = FakeEnv()
        returned = p.apply_runtime(
            env, reward_weights=[10.0, -1.0, 0.0, 2.5],
            reset_weights=[0.5, 0.25], kickoff_weight=1.5,
        )
        self.assertIs(returned, p)
        self.assertEqual(env.reward_calls, [[10.0, -1.0, 0.0, 2.5]])
        self.assertEqual(env.reset_calls, [(1.5, [0.5, 0.25])])
        self.assertEqual(p.runtime_overrides, {
            "reward_weights": [10.0, -1.0, 0.0, 2.5],
            "reset_weights": [0.5, 0.25],
            "kickoff_weight": 1.5,
        })
        # Returned copies cannot mutate profile state.
        ro = p.runtime_overrides
        ro["reward_weights"][0] = 99.0
        ro["reset_weights"].append(9.0)
        self.assertEqual(p.reward["weights"][0], 10.0)
        self.assertEqual(p.reset["weights"], [0.5, 0.25])
        # Only provided values are forwarded.
        p.apply_runtime(env, reward_weights=(1.0, 2.0))
        self.assertEqual(env.reward_calls[-1], [1.0, 2.0])
        self.assertEqual(len(env.reset_calls), 1)
        p.apply_runtime(env, kickoff_weight=0.0)
        self.assertEqual(env.reset_calls[-1], (0.0, None))
        self.assertEqual(env.reward_calls[-1], [1.0, 2.0])
        p.apply_runtime(env, reset_weights=[0.0] * 8)
        self.assertEqual(env.reset_calls[-1], (None, [0.0] * 8))
        calls_before = (len(env.reward_calls), len(env.reset_calls))
        p.apply_runtime(env)
        self.assertEqual((len(env.reward_calls), len(env.reset_calls)),
                         calls_before)
        # Invalid values are rejected before either setter is called.
        snapshot = p.to_dict()
        with self.assertRaises(rp.ProfileValidationError):
            p.apply_runtime(env, reward_weights=[float("nan")])
        with self.assertRaises(rp.ProfileValidationError):
            p.apply_runtime(env, reward_weights=[1.0], reset_weights=[-1.0])
        with self.assertRaises(rp.ProfileValidationError):
            p.apply_runtime(env, kickoff_weight=1e7)
        with self.assertRaises(TypeError):
            p.apply_runtime(env, reward_weights=1.0)
        self.assertEqual(p.to_dict(), snapshot)

    def test_apply_runtime_fake_env_without_methods_and_error(self):
        p = rp.TrainingProfile()
        with self.assertRaises(TypeError):
            p.apply_runtime(object(), reward_weights=[1.0])
        env = FakeEnv()

        class FailingEnv(FakeEnv):
            def set_reset_weights(self, kickoff_weight=None, weights=None):
                raise ValueError("reset rejected")

        fail = FailingEnv()
        with self.assertRaises(ValueError):
            p.apply_runtime(fail, reward_weights=[1.0],
                            reset_weights=[1.0])
        # Reward setter ran, but the profile is only updated after all succeed.
        self.assertEqual(fail.reward_calls, [[1.0]])
        self.assertIsNone(p.reward["weights"])
        self.assertIsNone(p.reset["weights"])

    def test_split_live_update_structural_vs_live(self):
        base = rp.from_existing_profiles(count=2).merge({
            "reward": {"weights": [1.0, 2.0]},
            "reset": {"weights": [1.0, 1.0], "kickoff_weight": 1.0},
        })
        # Identical profile is neither live nor structural.
        self.assertEqual(base.split_live_update(base), ({}, False))
        # Reward weight-only update is live-only.
        live_new = base.merge({"reward": {"weights": [3.0, 2.0]}})
        self.assertEqual(base.split_live_update(live_new),
                         ({"reward_weights": [3.0, 2.0]}, False))
        self.assertFalse(live_new.rebuild_required(base))
        self.assertFalse(base.rebuild_required(live_new))
        # Reset live fields are also live-only.
        reset_new = base.merge({
            "reset": {"weights": [2.0, 0.5], "kickoff_weight": 4.0},
        })
        split, rebuild = base.split_live_update(reset_new)
        self.assertFalse(rebuild)
        self.assertEqual(split, {"reset_weights": [2.0, 0.5],
                                 "kickoff_weight": 4.0})
        calls = {}
        env = FakeEnv()
        self.assertIs(base.apply_runtime(env, **split), base)
        self.assertEqual(base.reward["weights"], [1.0, 2.0])
        self.assertEqual(base.reset["weights"], [2.0, 0.5])
        self.assertEqual(base.reset["kickoff_weight"], 4.0)
        self.assertFalse(base.rebuild_required(reset_new))
        # Partial dict is merged over self.
        self.assertEqual(
            base.split_live_update({"reward": {"weights": [4.0, 5.0]}}),
            ({"reward_weights": [4.0, 5.0]}, False),
        )
        # Structural changes all request a rebuild.
        structural_patches = [
            {"env": {"ticks": 9}},
            {"env": {"count": 3}},
            {"action": {"table_rows": 4, "profile": "discrete"}},
            {"observation": {"profile": "raw_flat"}},
            {"reward": {"profile": "zero"}},
            {"reset": {"profile": "none"}},
            {"train": {"lr": 1e-4}},
            {"train": {"gamma": 0.9}},
            {"train": {"lam": 0.8}},
            {"logging": {"interval": 2}},
            {"checkpoint": {"enabled": True}},
            {"extra": {"feature": True}},
            {"schedule": {"milestones": [10]}},
            {"data": {"note": "changed"}},
            {"version": 2},
        ]
        for patch in structural_patches:
            with self.subTest(patch=patch):
                if patch.get("version") == 2:
                    candidate = base.to_dict()
                    candidate["version"] = 2
                    with self.assertRaises(rp.ProfileValidationError):
                        base.split_live_update(candidate)
                    continue
                proposed = base.merge(patch)
                self.assertEqual(base.split_live_update(proposed), ({}, True))
                self.assertTrue(proposed.rebuild_required(base))
        # Both live and structural in one update.
        both = base.merge({"train": {"lr": 5e-4},
                           "reward": {"weights": [7.0, 8.0]},
                           "reset": {"kickoff_weight": 3.0}})
        self.assertEqual(base.split_live_update(both), (
            {"reward_weights": [7.0, 8.0], "kickoff_weight": 3.0}, True))
        # split does not mutate either profile.
        self.assertEqual(base.reward["weights"], [1.0, 2.0])
        self.assertEqual(both.reward["weights"], [7.0, 8.0])
        # A non-live profile with zero-weight override stays rebuild-free.
        zero = rp.from_existing_profiles().merge(
            {"reward": {"weights": [0.0, 0.0]}})
        self.assertEqual(base.split_live_update(zero),
                         ({"reward_weights": [0.0, 0.0]}, True))
        with self.assertRaises(TypeError):
            base.split_live_update(123)
        # Type-validate current profile too.
        with self.assertRaises(TypeError):
            base.rebuild_required(["not", "a", "profile"])
        # Custom spec change is structural.
        custom = base.merge({
            "reward": {"profile": "custom",
                       "reward_spec": rs.RewardSpec(terms=[
                           rs.RewardTerm(kind="constant", weight=1.0)
                       ])},
        })
        self.assertTrue(base.rebuild_required(custom))
        self.assertEqual(custom.split_live_update(base), ({}, True))

    def test_materialize_action_table_continuous_and_explicit(self):
        p = rp.TrainingProfile()
        self.assertIsNone(rp.materialize_action_table(p))
        table = [[float(row) * 0.1 for _ in range(8)]
                 for row in range(3)]
        p = rp.TrainingProfile.from_dict({
            "action": {"profile": "discrete", "table": table},
        })
        self.assertEqual(p.action["table_rows"], 3)
        if importlib.util.find_spec("torch") is None:
            with self.assertRaises(ImportError):
                rp.materialize_action_table(p)
            return
        torch = __import__("torch")
        t = rp.materialize_action_table(p, device="cpu")
        self.assertEqual(tuple(t.shape), (3, 8))
        self.assertEqual(t.dtype, torch.float32)
        self.assertTrue(t.is_contiguous())
        self.assertEqual(t.device.type, "cpu")
        for got, expected in zip(t[2].tolist(), table[2]):
            self.assertAlmostEqual(got, expected, places=6)

    def test_materialize_generated_table_and_fake_torch(self):
        rows = [{"shape": (7, 8)}]

        class FakeTensor:
            def contiguous(self):
                rows[0]["contiguous"] = True
                return self

        class FakeTorch:
            float32 = "float32-dtype"

            def tensor(self, data, **kwargs):
                rows[0]["data"] = data
                rows[0]["kwargs"] = kwargs
                return FakeTensor()

        p = rp.from_existing_profiles(action_profile="discrete").merge({
            "action": {"table_rows": 7},
        })
        result = rp.materialize_action_table(p, device="cuda:3",
                                             torch_module=FakeTorch())
        self.assertIsInstance(result, FakeTensor)
        self.assertTrue(rows[0]["contiguous"])
        self.assertEqual(rows[0]["kwargs"],
                         {"dtype": "float32-dtype", "device": "cuda:3"})
        self.assertEqual(len(rows[0]["data"]), 7)
        self.assertTrue(all(len(row) == 8 for row in rows[0]["data"]))
        self.assertEqual(rows[0]["data"][0],
                         [-1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        generated = rp.materialize_action_table(
            p, torch_module=FakeTorch()
        )
        self.assertNotIn("device", rows[0]["kwargs"])
        self.assertIsNotNone(generated)
        if importlib.util.find_spec("torch") is None:
            with self.assertRaises(ImportError):
                rp.materialize_action_table(p)
        else:
            import torch
            t = rp.materialize_action_table(p)
            self.assertEqual(tuple(t.shape), (7, 8))
            self.assertEqual(t.dtype, torch.float32)
            self.assertTrue(t.is_contiguous())
            self.assertEqual(t.device.type, "cpu")
            # Deterministic button pulses and bounded controls.
            self.assertEqual(t[6, 5].item(), 1.0)
            self.assertEqual(t[4, 5].item(), 0.0)
            self.assertTrue(float(t.abs().max()) <= 1.0)
            big = p.merge({"action": {"table_rows": 60}})
            tb = rp.materialize_action_table(big)
            self.assertEqual(tuple(tb.shape), (60, 8))
            self.assertEqual(tb[27, 3].item(), 0.0)
            self.assertEqual(tb[54, 3].item(), 1.0)
            self.assertEqual(tb[13, 5].item(), 1.0)

    def test_custom_policy_import_path_and_factory(self):
        policy_path = f"{__name__}:TinyPolicy"
        p = rp.TrainingProfile(policy={
            "type": policy_path,
            "kwargs": {"hidden": 96, "activation": affine_activation},
            "factory": True,
        })
        canonical = p.to_dict()
        self.assertEqual(canonical["policy"]["type"], policy_path)
        self.assertEqual(canonical["policy"]["kwargs"]["hidden"], 96)
        self.assertIs(canonical["policy"]["kwargs"]["activation"],
                      affine_activation)
        obs_shapes = {"raw_flat": (2, 81)}
        action_shape = (8,)
        model = rp.build_policy(p, obs_shapes, action_shape=action_shape)
        self.assertIsInstance(model, TinyPolicy)
        self.assertEqual(model.hidden, 96)
        self.assertEqual(model.obs_shapes, obs_shapes)
        self.assertEqual(model.action_shape, action_shape)
        self.assertIs(model.activation, affine_activation)
        self.assertIs(rp.build_policy(p, obs_shapes, action_shape).__class__,
                      TinyPolicy)
        # Module attribute lookup and direct callable specifications.
        self.assertIs(rp.resolve_object(policy_path), TinyPolicy)
        self.assertIs(rp.resolve_object(TinyPolicy), TinyPolicy)
        self.assertIs(rp.resolve_object({"type": policy_path}), TinyPolicy)
        self.assertIs(rp.resolve_object(f"{__name__}.TinyPolicy"), TinyPolicy)
        direct = rp.TrainingProfile(policy=TinyPolicy)
        direct_model = rp.build_policy(direct, obs_shapes)
        self.assertIsInstance(direct_model, TinyPolicy)
        self.assertEqual(direct_model.hidden, 32)
        self.assertIsNone(direct_model.action_shape)
        # kwargs override injected shape names.
        override = p.merge({"policy": {"kwargs": {
            "obs_shapes": {"custom": (3,)}, "action_shape": (4,)
        }}})
        ov = rp.build_policy(override, obs_shapes, action_shape)
        self.assertEqual(ov.obs_shapes, {"custom": [3]})
        self.assertEqual(ov.action_shape, [4])
        # Function factory, string shorthand, and alias "target".
        fn = rp.TrainingProfile(architecture={
            "target": f"{__name__}:make_policy",
            "kwargs": {"width": 12, "activation": affine_activation},
        })
        built = rp.build_policy(fn, obs_shapes, action_shape=action_shape)
        self.assertEqual(built, {
            "obs_shapes": obs_shapes, "action_shape": action_shape,
            "width": 12, "activation": affine_activation,
        })
        shorthand = rp.TrainingProfile(policy=f"{__name__}:make_policy")
        self.assertEqual(
            rp.build_policy(shorthand, obs_shapes, action_shape)["width"], 64
        )
        # Signature without shape parameters receives only its own kwargs.
        simple = rp.TrainingProfile(
            architecture={"type": f"{__name__}:StandalonePolicy",
                          "kwargs": {"width": 5}},
        )
        self.assertEqual(rp.build_policy(simple, obs_shapes).width, 5)
        # factory=False returns a registered module object without calling it.
        registered = rp.TrainingProfile(policy={
            "type": f"{__name__}:REGISTERED_POLICY", "factory": False,
        })
        obj = rp.build_policy(registered, obs_shapes)
        self.assertIsInstance(obj, TinyPolicy)
        self.assertEqual(obj.hidden, 77)
        with self.assertRaises(rp.ProfileValidationError):
            rp.build_policy(registered.merge(
                {"policy": {"kwargs": {"hidden": 1}}}), obs_shapes)
        # Missing/ambiguous specs and bad imports fail clearly.
        with self.assertRaises(rp.ProfileValidationError):
            rp.build_policy(rp.TrainingProfile(), obs_shapes)
        both = p.merge({"architecture": {
            "type": f"{__name__}:StandalonePolicy",
        }})
        with self.assertRaises(rp.ProfileValidationError):
            rp.build_policy(both, obs_shapes)
        with self.assertRaises(rp.ProfileResolutionError) as ctx:
            rp.resolve_object("no_such_module_xyz:Thing")
        self.assertIsInstance(ctx.exception, ImportError)
        self.assertIsInstance(ctx.exception, ValueError)
        with self.assertRaises(rp.ProfileResolutionError):
            rp.resolve_object(f"{__name__}:MissingThing")
        with self.assertRaises(rp.ProfileValidationError):
            rp.resolve_object("not_an_import_path")
        with self.assertRaises(rp.ProfileValidationError):
            rp.resolve_object({"kwargs": {"x": 1}})
        with self.assertRaises(TypeError):
            rp.resolve_object(42)
        with self.assertRaises(rp.ProfileValidationError):
            rp.build_policy(rp.TrainingProfile(policy={
                "type": f"{__name__}:make_policy",
                "kwargs": {"missing_required": 1},
            }), obs_shapes)
        with self.assertRaises(TypeError):
            rp.TrainingProfile.from_dict({"policy": {
                "type": policy_path, "factory": 1}})
        with self.assertRaises(rp.ProfileValidationError):
            rp.TrainingProfile.from_dict({"policy": {
                "type": policy_path, "bogus": 1}})

    def test_policy_callables_runtime_and_serialization_policy(self):
        p = rp.TrainingProfile(policy={
            "type": TinyPolicy,
            "kwargs": {"hidden": 21, "activation": affine_activation},
        })
        runtime = p.to_dict()
        self.assertIs(runtime["policy"]["type"], TinyPolicy)
        self.assertIs(runtime["policy"]["kwargs"]["activation"],
                      affine_activation)
        self.assertIsInstance(
            rp.build_policy(p, {"raw": (1,)}, (8,)), TinyPolicy
        )
        for method in (p.to_json, p.to_toml, p.to_yaml):
            with self.subTest(method=method.__name__):
                with self.assertRaises(rp.ProfileFormatError) as ctx:
                    method()
                self.assertIn("import path", str(ctx.exception))
                self.assertIn("TinyPolicy", str(ctx.exception))
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("p.json", "p.toml", "p.yaml"):
                with self.assertRaises(rp.ProfileFormatError):
                    p.save(Path(tmp) / name)
                self.assertFalse((Path(tmp) / name).exists())
        custom_callable = rp.TrainingProfile(custom={"hook": affine_activation})
        self.assertIs(custom_callable.to_dict()["custom"]["hook"],
                      affine_activation)
        with self.assertRaises(rp.ProfileFormatError):
            custom_callable.to_json()
        # Import-path forms serialize in JSON and TOML and rebuild equal config.
        serializable = rp.TrainingProfile(policy={
            "type": f"{__name__}:TinyPolicy",
            "kwargs": {"hidden": 48},
            "factory": True,
        })
        for loaded in (
            rp.TrainingProfile.from_json(serializable.to_json()),
            rp.TrainingProfile.from_toml(serializable.to_toml()),
        ):
            self.assertEqual(loaded.to_dict(), serializable.to_dict())
            self.assertEqual(
                rp.build_policy(loaded, {"raw": (1,)}, (8,)).hidden, 48
            )

    def test_data_types_custom_declarations_preserved(self):
        declarations = {
            "packed_obs_v2": {
                "dtype": "uint8",
                "bit_width": 8,
                "byte_order": "little",
                "fields": [
                    {"name": "ball", "offset_bits": 0, "width_bits": 96},
                    {"name": "self_car", "offset_bits": 96,
                     "width_bits": 512},
                ],
                "shape": ["count", 2, 76],
            },
            "tiny_mask": {"format": "bitfield", "bits": 5,
                          "fields": {"jump": 0, "boost": 1}},
        }
        custom = {
            "registered_types": {"packed": "my_pkg.dtypes:PackedObs"},
            "notes": ["preserved", 3, 1.5, True],
        }
        p = rp.TrainingProfile.from_dict({
            "data_types": declarations, "custom": custom,
        })
        self.assertEqual(rp.data_type_specs(p), declarations)
        self.assertEqual(p.to_dict()["data_types"], declarations)
        self.assertEqual(p.to_dict()["custom"], custom)
        for loaded in (
            rp.TrainingProfile.from_json(p.to_json()),
            rp.TrainingProfile.from_toml(p.to_toml()),
        ):
            self.assertEqual(rp.data_type_specs(loaded), declarations)
            self.assertEqual(loaded.custom, custom)
        exposed = rp.data_type_specs(p)
        exposed["packed_obs_v2"]["bit_width"] = 999
        exposed["new"] = {}
        self.assertEqual(rp.data_type_specs(p), declarations)
        listed = [{"name": "state", "dtype": "float32", "bit_width": 32,
                   "layout": [{"field": "pos", "bits": 96}]}]
        listed_profile = rp.TrainingProfile(data_types=listed)
        self.assertEqual(rp.data_type_specs(listed_profile), listed)
        self.assertEqual(
            rp.data_type_specs(rp.TrainingProfile.from_toml(
                listed_profile.to_toml())), listed
        )
        # A data_types alias inside custom is exposed when the main section is
        # empty; custom data is otherwise retained opaquely.
        alias_profile = rp.TrainingProfile(custom={
            "data_types": {"x": {"bits": 1}}
        })
        self.assertEqual(rp.data_type_specs(alias_profile),
                         {"x": {"bits": 1}})
        with self.assertRaises(rp.ProfileValidationError):
            rp.TrainingProfile.from_dict({"data_types": {"x": {"bad": float("nan")}}})
        with self.assertRaises(TypeError):
            rp.TrainingProfile.from_dict({"data_types": "not-a-declaration"})


def pathlib_bad(path: Path) -> Path:
    path.write_text("[env\ncount = 1\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    unittest.main(verbosity=2)
