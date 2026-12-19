"""CPU-only tests for tools/bench_engine_squeeze.py (no CUDA or extension)."""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import types
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_TOOL = _ROOT / "tools" / "bench_engine_squeeze.py"
_SPEC = importlib.util.spec_from_file_location(
    "bench_engine_squeeze_under_test", _TOOL
)
assert _SPEC is not None and _SPEC.loader is not None
bench = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bench)

try:
    import torch
except ImportError:  # pragma: no cover - torch is present in CI
    torch = None


def _args(**overrides):
    values = {
        "count": 1024,
        "device": 0,
        "device_index": 0,
        "seed": 42,
        "reward_profile": "nexto",
        "reset_profile": "default",
        "ticks": 8,
        "max_episode_steps": 900,
        "max_steps_since_touch": 225,
    }
    values.update(overrides)
    return types.SimpleNamespace(**values)


class ArgsTests(unittest.TestCase):
    def test_defaults_are_realistic_colab_config(self):
        args = bench.parse_args([])
        self.assertEqual(args.count, 32768)
        self.assertEqual(args.ticks, 8)
        self.assertEqual(args.iters, 100)
        self.assertEqual(args.warmup, 20)
        self.assertEqual(args.rollout_steps, 32)
        self.assertEqual(args.obs_profiles, ["nexto_packed", "nexto"])
        self.assertEqual(args.reward_profile, "nexto")
        self.assertEqual(args.reset_profile, "default")
        self.assertEqual(args.actions, "soft")
        self.assertEqual(args.seed, 42)
        self.assertEqual(args.soccar_dir, "collision_meshes/soccar")
        self.assertFalse(args.skip_wrapper)
        self.assertFalse(args.no_python_pack)

    def test_custom_flags_and_profile_alias(self):
        args = bench.parse_args(
            [
                "--obs-profile",
                "raw_flat,nexto,nexto,raw_flat",
                "--count",
                "4096",
                "--ticks",
                "4",
                "--iters",
                "7",
                "--warmup",
                "3",
                "--rollout-steps",
                "16",
                "--reward-profile",
                "zero",
                "--reset-profile",
                "none",
                "--actions",
                "zero",
                "--seed",
                "7",
                "--device",
                "1",
                "--skip-wrapper",
                "--no-python-pack",
                "--out-json",
                "report.json",
            ]
        )
        self.assertEqual(args.obs_profiles, ["raw_flat", "nexto"])
        self.assertEqual(args.count, 4096)
        self.assertEqual(args.ticks, 4)
        self.assertEqual(args.iters, 7)
        self.assertEqual(args.warmup, 3)
        self.assertEqual(args.rollout_steps, 16)
        self.assertEqual(args.reward_profile, "zero")
        self.assertEqual(args.reset_profile, "none")
        self.assertEqual(args.actions, "zero")
        self.assertEqual(args.seed, 7)
        self.assertEqual(args.device, 1)
        self.assertTrue(args.skip_wrapper)
        self.assertTrue(args.no_python_pack)
        self.assertEqual(args.out_json, "report.json")

    def test_profile_parser_rejects_bad_entries(self):
        self.assertEqual(
            bench.parse_obs_profiles("nexto_packed,nexto"),
            ["nexto_packed", "nexto"],
        )
        for text in ("", "nexto,", "nexto,,raw_flat", "nexto,BOGUS"):
            with self.subTest(text=text):
                with self.assertRaises(argparse.ArgumentTypeError):
                    bench.parse_obs_profiles(text)

    def test_help_runs_without_importing_cuda_extension(self):
        completed = subprocess.run(
            [sys.executable, str(_TOOL), "--help"],
            cwd=str(_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        for text in ("nexto_packed", "--obs-profiles", "--out-json"):
            self.assertIn(text, completed.stdout)


class MetricsTests(unittest.TestCase):
    def test_update_estimate_t32(self):
        estimate = bench.update_estimate(10.0, 32768, 32)
        self.assertAlmostEqual(estimate["update_ms"], 320.0)
        self.assertAlmostEqual(estimate["updates_per_s"], 3.125)
        self.assertEqual(estimate["env_steps_per_update"], 32768 * 32)
        self.assertEqual(
            estimate["agent_steps_per_update"], 32768 * 32 * 2
        )
        self.assertAlmostEqual(
            estimate["agent_steps_per_s"], 6_553_600.0
        )
        self.assertAlmostEqual(
            estimate["env_steps_per_s"], 3_276_800.0
        )

    def test_timing_metrics_event_and_wall(self):
        metrics = bench.timing_metrics(
            count=32768,
            iters=100,
            ticks=8,
            rollout_steps=32,
            event_ms=1000.0,
            wall_s=1.2,
        )
        self.assertAlmostEqual(metrics["event_ms_per_step"], 10.0)
        self.assertAlmostEqual(metrics["wall_ms_per_step"], 12.0)
        self.assertAlmostEqual(metrics["event_env_steps_per_s"], 3_276_800.0)
        self.assertAlmostEqual(
            metrics["event_agent_steps_per_s"], 6_553_600.0
        )
        self.assertAlmostEqual(
            metrics["wall_env_steps_per_s"], 32768 * 100 / 1.2
        )
        self.assertAlmostEqual(
            metrics["wall_agent_steps_per_s"], 2 * 32768 * 100 / 1.2
        )
        self.assertAlmostEqual(
            metrics["event_ticks_per_s"], 8 * 3_276_800.0
        )
        self.assertAlmostEqual(metrics["event_ms_per_update"], 320.0)
        self.assertAlmostEqual(metrics["wall_ms_per_update"], 384.0)
        self.assertEqual(metrics["env_steps_per_update"], 32768 * 32)
        self.assertEqual(metrics["agent_steps_per_update"], 32768 * 32 * 2)
        self.assertAlmostEqual(
            metrics["event_update_agent_steps_per_s"], 6_553_600.0
        )
        self.assertAlmostEqual(
            metrics["wall_update_agent_steps_per_s"], 2 * 32768 * 32 / 0.384
        )

    def test_metrics_reject_invalid_inputs(self):
        with self.assertRaises(ValueError):
            bench.update_estimate(0.0, 32768, 32)
        with self.assertRaises(ValueError):
            bench.update_estimate(1.0, 0, 32)
        with self.assertRaises(ValueError):
            bench.timing_metrics(
                count=1,
                iters=1,
                ticks=1,
                rollout_steps=1,
                event_ms=0.0,
                wall_s=1.0,
            )
        with self.assertRaises(ValueError):
            bench.timing_metrics(
                count=1,
                iters=1,
                ticks=1,
                rollout_steps=1,
                event_ms=1.0,
                wall_s=-1.0,
            )

    def test_obs_write_bytes_matches_nexto_and_packed_sizes(self):
        n = 32768
        legacy = bench.obs_write_bytes(
            {"q": [n, 2, 32], "kv": [n, 2, 37, 24]}
        )
        packed = bench.obs_write_bytes({"q": [n, 2, 32], "kvp": [n, 2, 242]})
        self.assertEqual(legacy, 241_172_480)
        self.assertEqual(packed, 71_827_456)
        self.assertEqual(legacy - packed, 169_345_024)

    def test_comparisons_only_when_both_profiles_exist(self):
        legacy_timing = bench.timing_metrics(
            count=100,
            iters=10,
            ticks=8,
            rollout_steps=32,
            event_ms=20.0,
            wall_s=0.22,
        )
        packed_timing = bench.timing_metrics(
            count=100,
            iters=10,
            ticks=8,
            rollout_steps=32,
            event_ms=10.0,
            wall_s=0.11,
        )
        results = [
            {
                "profile": "nexto",
                "obs_write_bytes_per_step": 200,
                "paths": {"pure_step": {"timing": legacy_timing}},
            },
            {
                "profile": "nexto_packed",
                "obs_write_bytes_per_step": 100,
                "paths": {"pure_step": {"timing": packed_timing}},
            },
        ]
        comparisons = bench.compute_comparisons(results)
        self.assertEqual(len(comparisons), 1)
        item = comparisons[0]
        self.assertEqual(item["path"], "pure_step")
        self.assertAlmostEqual(item["event_speedup"], 2.0)
        self.assertAlmostEqual(item["wall_speedup"], 2.0)
        self.assertAlmostEqual(item["event_agent_steps_gain_percent"], 100.0)
        self.assertEqual(item["obs_write_saved_bytes_per_step"], 100)
        self.assertAlmostEqual(item["obs_write_reduction_percent"], 50.0)
        self.assertIsNone(item["legacy_pack_kv_emulated"])
        self.assertEqual(bench.compute_comparisons(results[:1]), [])

    def test_format_table_aligns_columns(self):
        table = bench.format_table(
            ["profile", "evt ms/step"],
            [["nexto", "10.000"], ["nexto_packed", "5.000"]],
        )
        lines = table.splitlines()
        self.assertEqual(len(lines), 4)
        self.assertTrue(lines[0].startswith("profile"))
        self.assertIn("nexto_packed", lines[3])


class PackKvTests(unittest.TestCase):
    @unittest.skipIf(torch is None, "torch is not installed")
    def test_pack_kv_layout_is_3_tokens_plus_34_pads_x_5(self):
        values = torch.arange(2 * 2 * 37 * 24, dtype=torch.float32)
        kv = values.reshape(2, 2, 37, 24)
        packed = bench.pack_kv(kv, torch)
        self.assertEqual(tuple(packed.shape), (2, 2, 242))
        self.assertTrue(
            torch.equal(packed[..., :72], kv[..., :3, :].reshape(2, 2, 72))
        )
        pad_fields = kv[..., 3:, :][..., [5, 6, 7, 20, 21]]
        self.assertEqual(tuple(pad_fields.shape), (2, 2, 34, 5))
        self.assertTrue(
            torch.equal(
                packed[..., 72:], pad_fields.reshape(2, 2, 170)
            )
        )
        self.assertEqual(bench.NEXTO_PACKED_KV_FEATURES, 242)

    @unittest.skipIf(torch is None, "torch is not installed")
    def test_pack_kv_rejects_wrong_shape(self):
        with self.assertRaises(ValueError):
            bench.pack_kv(torch.zeros(2, 2, 37, 23), torch)
        with self.assertRaises(ValueError):
            bench.pack_kv(torch.zeros(2, 2, 36, 24), torch)


class WrapperTests(unittest.TestCase):
    @unittest.skipIf(torch is None, "torch is not installed")
    def _fake_stepper(self, profile):
        count = 4
        q = torch.randn(count, 2, 32)
        rewards = torch.randn(count, 2)
        terminated = torch.zeros(count, dtype=torch.uint8)
        truncated = torch.ones(count, dtype=torch.uint8)
        if profile == "nexto":
            kv = torch.randn(count, 2, 37, 24)
            obs = {"q": q, "kv": kv}
        elif profile == "nexto_packed":
            kvp = torch.randn(count, 2, 242)
            obs = {"q": q, "kvp": kvp}
        else:
            raw = torch.randn(count, 2, 81)
            obs = {"raw_flat": raw}

        class FakeStepper:
            def step(self, actions):
                return {
                    "obs": obs,
                    "rewards": rewards,
                    "terminated": terminated,
                    "truncated": truncated,
                    "done": terminated | truncated,
                }

        return FakeStepper(), obs

    @unittest.skipIf(torch is None, "torch is not installed")
    def test_legacy_wrapper_pack_emulation_and_no_python_pack(self):
        stepper, obs = self._fake_stepper("nexto")
        actions = torch.zeros(4, 2, 8)
        buffers = bench.make_rollout_buffers(
            torch, "nexto", 4, 3, torch.device("cpu"), False
        )
        rollout_step, emulated = bench.make_rollout_step(
            torch, stepper, actions, buffers, "nexto", 3, False
        )
        self.assertTrue(emulated)
        rollout_step(4)
        self.assertTrue(
            torch.equal(
                buffers["kvp"][1],
                bench.pack_kv(obs["kv"], torch).half(),
            )
        )
        self.assertTrue(torch.equal(buffers["q"][1], obs["q"].half()))
        self.assertTrue(
            torch.equal(
                buffers["truncated"][1], torch.ones(4, dtype=torch.uint8)
            )
        )

        full_buffers = bench.make_rollout_buffers(
            torch, "nexto", 4, 3, torch.device("cpu"), True
        )
        full_step, full_emulated = bench.make_rollout_step(
            torch, stepper, actions, full_buffers, "nexto", 3, True
        )
        self.assertFalse(full_emulated)
        self.assertNotIn("kvp", full_buffers)
        full_step(2)
        self.assertTrue(
            torch.equal(full_buffers["kv_full"][2], obs["kv"].half())
        )

    @unittest.skipIf(torch is None, "torch is not installed")
    def test_packed_wrapper_copies_kvp_directly(self):
        stepper, obs = self._fake_stepper("nexto_packed")
        actions = torch.zeros(4, 2, 8)
        buffers = bench.make_rollout_buffers(
            torch, "nexto_packed", 4, 3, torch.device("cpu"), False
        )
        rollout_step, emulated = bench.make_rollout_step(
            torch, stepper, actions, buffers, "nexto_packed", 3, False
        )
        self.assertFalse(emulated)
        rollout_step(0)
        self.assertTrue(torch.equal(buffers["kvp"][0], obs["kvp"].half()))
        self.assertTrue(torch.equal(buffers["q"][0], obs["q"].half()))


class ProfileFallbackTests(unittest.TestCase):
    def test_missing_nexto_packed_is_profile_unavailable(self):
        class FakeExt:
            @staticmethod
            def TrainStepper(**_kwargs):
                raise RuntimeError(
                    "unknown obs_profile 'nexto_packed' "
                    "(expected raw_flat or nexto)"
                )

        with self.assertRaises(bench.ProfileUnavailable) as caught:
            bench.build_stepper(FakeExt, _args(), "soccar", "nexto_packed")
        self.assertIn("unknown obs_profile", str(caught.exception))
        with self.assertRaises(bench.BenchError):
            bench.build_stepper(FakeExt, _args(), "soccar", "nexto")

    def test_unrelated_nexto_packed_error_is_not_skipped(self):
        class FakeExt:
            @staticmethod
            def TrainStepper(**_kwargs):
                raise RuntimeError("CUDA out of memory")

        with self.assertRaises(bench.BenchError):
            bench.build_stepper(FakeExt, _args(), "soccar", "nexto_packed")

    def test_output_validation(self):
        bench.validate_profile_outputs("nexto_packed", ["q", "kvp"])
        bench.validate_profile_outputs("nexto", ["q", "kv"])
        with self.assertRaises(bench.ProfileUnavailable):
            bench.validate_profile_outputs("nexto_packed", ["q", "kv"])
        with self.assertRaises(bench.BenchError):
            bench.validate_profile_outputs("raw_flat", ["q", "kv"])

    def test_missing_profile_error_markers(self):
        self.assertTrue(
            bench.is_missing_profile_error(
                "RuntimeError: unknown obs_profile 'nexto_packed' "
                "(expected raw_flat or nexto)"
            )
        )
        self.assertFalse(bench.is_missing_profile_error("CUDA out of memory"))


if __name__ == "__main__":
    unittest.main()
