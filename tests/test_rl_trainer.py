"""CPU-only unit tests for python/rl_trainer.py and the example trainer helpers.

No CUDA device and no ``rocketsim_cuda_ext`` build are required: the wrapper
is exercised against a mock extension module, and all math helpers run on CPU
PyTorch tensors.

Run directly with::

    python tests/test_rl_trainer.py

(pytest also collects these unittest cases if available.)
"""

from __future__ import annotations

import importlib.util
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_REPO = str(_REPO_ROOT)
if _REPO in sys.path:
    sys.path.remove(_REPO)
sys.path.insert(0, _REPO)

from python import rl_trainer as rt  # noqa: E402
from python.rl_trainer import (  # noqa: E402
    RLTrainEnv,
    StepResult,
    TrainStepperWrapper,
    bootstrap_mask,
    compute_gae,
    flatten_obs,
    loss_mask,
    team_reward,
)


def gae_reference(rewards, values, terminated, truncated, next_values, gamma, lam):
    """Explicit per-step loop reference used to validate compute_gae."""
    dtype = torch.promote_types(
        torch.promote_types(rewards.dtype, values.dtype), next_values.dtype
    )
    rewards = rewards.to(dtype)
    values = values.to(dtype)
    next_values = next_values.to(dtype)
    term = terminated.to(dtype)
    trunc = truncated.to(dtype)
    if term.shape != rewards.shape and term.shape == rewards.shape[:-1]:
        term = term.unsqueeze(-1)
        trunc = trunc.unsqueeze(-1)
    t_steps = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[0])
    for t in reversed(range(t_steps)):
        not_term = 1.0 - term[t]
        live = 1.0 - torch.maximum(term[t], trunc[t])
        delta = rewards[t] + gamma * next_values[t] * not_term - values[t]
        running = delta + gamma * lam * live * running
        adv[t] = running
    return adv, adv + values


def _flag_mix(t_steps, n_envs, seed=0):
    """Random mutually-exclusive-ish terminated/truncated uint8 flags [T, N]."""
    gen = torch.Generator().manual_seed(seed)
    term = torch.zeros((t_steps, n_envs), dtype=torch.uint8)
    trunc = torch.zeros((t_steps, n_envs), dtype=torch.uint8)
    for t in range(t_steps):
        for n in range(n_envs):
            roll = int(torch.randint(0, 5, (1,), generator=gen).item())
            if roll == 0:
                term[t, n] = 1
            elif roll == 1:
                trunc[t, n] = 1
    return term, trunc


class LazyImportTests(unittest.TestCase):
    def test_helpers_import_without_extension(self):
        # Importing the module must not import rocketsim_cuda_ext (if it did on
        # a CPU-only box without the build, collection would already fail).
        self.assertFalse(hasattr(rt, "rocketsim_cuda_ext"))
        # On a machine where the extension happens to be importable, this
        # module still must not have imported it during import.
        source = Path(rt.__file__).read_text(encoding="utf-8")
        self.assertIn("def _load_extension", source)
        self.assertNotIn("import rocketsim_cuda_ext", source)

    def test_missing_extension_gives_helpful_import_error(self):
        with mock.patch.dict(sys.modules, {"rocketsim_cuda_ext": None}):
            with self.assertRaises(ImportError) as ctx:
                RLTrainEnv("some/dir", 2)
        self.assertIn("rocketsim_cuda_ext", str(ctx.exception))


class ComputeGaeTests(unittest.TestCase):
    def test_matches_loop_reference_with_mixed_done_flags(self):
        torch.manual_seed(1)
        t_steps, n_envs = 7, 4
        rewards = torch.randn(t_steps, n_envs, dtype=torch.float64)
        values = torch.randn(t_steps, n_envs, dtype=torch.float64)
        next_values = torch.randn(t_steps, n_envs, dtype=torch.float64)
        terminated, truncated = _flag_mix(t_steps, n_envs, seed=123)
        self.assertGreater(int(terminated.sum()), 0)
        self.assertGreater(int(truncated.sum()), 0)
        for gamma, lam in ((0.99, 0.95), (0.995, 0.9), (0.9, 0.8)):
            adv, ret = compute_gae(
                rewards, values, terminated, truncated, next_values, gamma, lam
            )
            ref_adv, ref_ret = gae_reference(
                rewards, values, terminated, truncated, next_values, gamma, lam
            )
            torch.testing.assert_close(adv, ref_adv, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(ret, ref_ret, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(ret, adv + values, rtol=0, atol=0)

    def test_two_events_per_env_per_step_matches_flat_reference(self):
        # [T, N, 2] team rewards with [T, N] uint8 flags: flags broadcast over
        # the trailing seat dimension (the shape layout used by the trainer).
        torch.manual_seed(2)
        t_steps, n_envs = 5, 3
        rewards = torch.randn(t_steps, n_envs, 2)
        values = torch.randn(t_steps, n_envs, 2)
        next_values = torch.randn(t_steps, n_envs, 2)
        terminated, truncated = _flag_mix(t_steps, n_envs, seed=7)
        adv, ret = compute_gae(
            rewards, values, terminated, truncated, next_values, 0.99, 0.95
        )
        self.assertEqual(adv.shape, (t_steps, n_envs, 2))
        self.assertEqual(ret.shape, (t_steps, n_envs, 2))
        ref_adv, ref_ret = gae_reference(
            rewards, values, terminated, truncated, next_values, 0.99, 0.95
        )
        torch.testing.assert_close(adv, ref_adv, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(ret, ref_ret, rtol=1e-6, atol=1e-6)
        # Expanding flags to [T, N, 2] explicitly gives the same result.
        adv2, ret2 = compute_gae(
            rewards,
            values,
            terminated.unsqueeze(-1).expand_as(rewards).contiguous(),
            truncated.unsqueeze(-1).expand_as(rewards).contiguous(),
            next_values,
            0.99,
            0.95,
        )
        torch.testing.assert_close(adv, adv2, rtol=0, atol=0)
        torch.testing.assert_close(ret, ret2, rtol=0, atol=0)

    def test_terminated_never_bootstraps_and_ignores_next_values(self):
        rewards = torch.tensor([[2.0]])
        values = torch.tensor([[0.5]])
        next_values = torch.tensor([[100.0]])
        terminated = torch.tensor([[1]], dtype=torch.uint8)
        truncated = torch.tensor([[0]], dtype=torch.uint8)
        adv, ret = compute_gae(rewards, values, terminated, truncated, next_values, 0.99, 0.95)
        torch.testing.assert_close(adv, torch.tensor([[1.5]]))  # 2.0 - 0.5, no bootstrap
        torch.testing.assert_close(ret, torch.tensor([[2.0]]))
        # Changing/zeroing next_values on a terminated row changes nothing.
        adv_zero, _ = compute_gae(
            rewards, values, terminated, truncated, torch.zeros_like(next_values), 0.99, 0.95
        )
        torch.testing.assert_close(adv, adv_zero)
        # Multi-step: a huge next_values at a terminated step must not leak
        # into that step or any earlier step in the same rollout.
        torch.manual_seed(3)
        t_steps, n_envs = 5, 2
        r = torch.randn(t_steps, n_envs)
        v = torch.randn(t_steps, n_envs)
        nv = torch.randn(t_steps, n_envs)
        term = torch.zeros(t_steps, n_envs, dtype=torch.uint8)
        term[2, 0] = 1
        trunc = torch.zeros_like(term)
        base_adv, _ = compute_gae(r, v, term, trunc, nv, 0.99, 0.95)
        nv_mod = nv.clone()
        nv_mod[2, 0] = 1e6
        mod_adv, _ = compute_gae(r, v, term, trunc, nv_mod, 0.99, 0.95)
        torch.testing.assert_close(base_adv, mod_adv, rtol=0, atol=0)

    def test_truncated_still_bootstraps(self):
        rewards = torch.tensor([[2.0]])
        values = torch.tensor([[0.5]])
        next_values = torch.tensor([[10.0]])
        terminated = torch.tensor([[0]], dtype=torch.uint8)
        truncated = torch.tensor([[1]], dtype=torch.uint8)
        gamma, lam = 0.99, 0.95
        adv, ret = compute_gae(rewards, values, terminated, truncated, next_values, gamma, lam)
        expected_adv = 2.0 + gamma * 10.0 - 0.5
        torch.testing.assert_close(adv, torch.tensor([[expected_adv]]))
        torch.testing.assert_close(ret, torch.tensor([[expected_adv + 0.5]]))
        # A timeout is not absorbing: withdrawing the bootstrap (0) loses
        # exactly gamma * next_value.
        adv_no_boot, _ = compute_gae(
            rewards, values, terminated, truncated, torch.zeros_like(next_values), gamma, lam
        )
        torch.testing.assert_close(adv - adv_no_boot, torch.tensor([[gamma * 10.0]]))

    def test_done_flags_cut_trace_across_episode_boundary(self):
        # T=3, rewards [1, 2, 3], zero values and zero next_values, gamma=.9 lam=.8.
        rewards = torch.tensor([1.0, 2.0, 3.0])
        values = torch.zeros(3)
        next_values = torch.zeros(3)
        gamma, lam = 0.9, 0.8
        none = torch.zeros(3, dtype=torch.uint8)

        # No done flags: adv2=3, adv1=2+.72*3=4.16, adv0=1+.72*4.16=3.9952
        adv, _ = compute_gae(rewards, values, none, none, next_values, gamma, lam)
        torch.testing.assert_close(adv, torch.tensor([3.9952, 4.16, 3.0]))

        # Truncated at t=0 cuts propagation from steps 1..2 into step 0:
        # adv2=3, adv1=4.16, adv0=1.0 (no contribution from later episode steps).
        trunc0 = torch.tensor([1, 0, 0], dtype=torch.uint8)
        adv, _ = compute_gae(rewards, values, none, trunc0, next_values, gamma, lam)
        torch.testing.assert_close(adv, torch.tensor([1.0, 4.16, 3.0]))

        # Terminated at t=1 cuts propagation into t=1, so adv1=2, adv0=1+.72*2=2.44,
        # and adv2=3 (new episode after t=1) is unaffected.
        term1 = torch.tensor([0, 1, 0], dtype=torch.uint8)
        adv, _ = compute_gae(rewards, values, term1, none, next_values, gamma, lam)
        torch.testing.assert_close(adv, torch.tensor([2.44, 2.0, 3.0]))
        # Truncated at t=1 behaves identically for the trace cutoff when no bootstrap.
        trunc1 = torch.tensor([0, 1, 0], dtype=torch.uint8)
        adv, _ = compute_gae(rewards, values, none, trunc1, next_values, gamma, lam)
        torch.testing.assert_close(adv, torch.tensor([2.44, 2.0, 3.0]))
        # ...but with nonzero next_values at t=1, only truncation bootstraps:
        nv = torch.tensor([0.0, 1.0, 0.0])
        adv_trunc, _ = compute_gae(rewards, values, none, trunc1, nv, gamma, lam)
        adv_term, _ = compute_gae(rewards, values, term1, none, nv, gamma, lam)
        torch.testing.assert_close(adv_term, torch.tensor([2.44, 2.0, 3.0]))
        # adv1 = 2 + gamma*1 = 2.9; adv0 = 1 + gamma*lam*adv1 = 1 + .72*2.9
        torch.testing.assert_close(adv_trunc, torch.tensor([1.0 + 0.72 * 2.9, 2.9, 3.0]))

    def test_multi_step_no_done_bootstrap_recursion(self):
        t_steps = 3
        rewards = torch.zeros(t_steps)
        values = torch.zeros(t_steps)
        next_values = torch.ones(t_steps)
        none = torch.zeros(t_steps, dtype=torch.uint8)
        gamma, lam = 0.9, 0.8
        adv, ret = compute_gae(rewards, values, none, none, next_values, gamma, lam)
        # adv2 = gamma
        # adv1 = gamma + gamma*lam*adv2
        # adv0 = gamma + gamma*lam*adv1
        a2 = gamma
        a1 = gamma + gamma * lam * a2
        a0 = gamma + gamma * lam * a1
        torch.testing.assert_close(adv, torch.tensor([a0, a1, a2]), rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(ret, adv)

    def test_bool_and_float_flags_and_dtypes(self):
        torch.manual_seed(4)
        t_steps, n_envs = 4, 3
        r = torch.randn(t_steps, n_envs, dtype=torch.float64)
        v = torch.randn(t_steps, n_envs, dtype=torch.float64)
        nv = torch.randn(t_steps, n_envs, dtype=torch.float64)
        term, trunc = _flag_mix(t_steps, n_envs, seed=9)
        adv_ref, ret_ref = compute_gae(r, v, term, trunc, nv, 0.99, 0.95)
        self.assertEqual(adv_ref.dtype, torch.float64)
        for term_in, trunc_in in (
            (term.bool(), trunc.bool()),
            (term.float(), trunc.float()),
            (term.double(), trunc.double()),
        ):
            adv, ret = compute_gae(r, v, term_in, trunc_in, nv, 0.99, 0.95)
            torch.testing.assert_close(adv, adv_ref, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(ret, ret_ref, rtol=1e-12, atol=1e-12)

    def test_float32_inputs_with_uint8_flags(self):
        torch.manual_seed(5)
        t_steps, n = 6, 2
        r = torch.randn(t_steps, n)
        v = torch.randn(t_steps, n)
        nv = torch.randn(t_steps, n)
        term, trunc = _flag_mix(t_steps, n, seed=10)
        adv, ret = compute_gae(r, v, term, trunc, nv)
        self.assertEqual(adv.dtype, torch.float32)
        self.assertEqual(ret.dtype, torch.float32)
        ref_adv, ref_ret = gae_reference(r, v, term, trunc, nv, 0.99, 0.95)
        torch.testing.assert_close(adv, ref_adv, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(ret, ref_ret, rtol=1e-6, atol=1e-6)

    def test_gradients_flow_through_returns_and_advantages(self):
        torch.manual_seed(6)
        t_steps, n = 4, 2
        rewards = torch.randn(t_steps, n, requires_grad=True)
        values = torch.randn(t_steps, n, requires_grad=True)
        next_values = torch.randn(t_steps, n, requires_grad=True)
        terminated, truncated = _flag_mix(t_steps, n, seed=11)
        # Make sure there is at least one truncated row and one terminated row.
        terminated[0, 0] = 1
        truncated[0, 1] = 1
        adv, ret = compute_gae(rewards, values, terminated, truncated, next_values)
        loss = adv.square().mean() + ret.mean()
        loss.backward()
        for grad in (rewards.grad, values.grad, next_values.grad):
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all())
        # next_values on terminated rows must have zero gradient.
        self.assertEqual(float(next_values.grad[0, 0]), 0.0)
        # next_values on truncated rows must have nonzero gradient (bootstrap).
        self.assertNotEqual(float(next_values.grad[0, 1]), 0.0)

    def test_empty_time_dimension_and_validation_errors(self):
        rewards = torch.empty((0, 3))
        values = torch.empty((0, 3))
        next_values = torch.empty((0, 3))
        flags = torch.empty((0, 3), dtype=torch.uint8)
        adv, ret = compute_gae(rewards, values, flags, flags, next_values)
        self.assertEqual(tuple(adv.shape), (0, 3))
        self.assertEqual(tuple(ret.shape), (0, 3))
        with self.assertRaises(ValueError):
            compute_gae(torch.zeros(2, 3), torch.zeros(2, 2), flags, flags, torch.zeros(2, 3))
        with self.assertRaises(ValueError):
            compute_gae(torch.zeros(2, 3), torch.zeros(2, 3), torch.zeros(5, 3), flags, torch.zeros(2, 3))
        with self.assertRaises(TypeError):
            compute_gae(torch.zeros(2, 3, dtype=torch.int64), torch.zeros(2, 3), flags, flags, torch.zeros(2, 3))
        with self.assertRaises(ValueError):
            compute_gae(torch.tensor(1.0), torch.tensor(1.0), torch.tensor(0), torch.tensor(0), torch.tensor(1.0))


class MaskAndRewardTests(unittest.TestCase):
    def test_loss_mask_and_bootstrap_mask(self):
        terminated = torch.tensor([0, 1, 0, 0], dtype=torch.uint8)
        truncated = torch.tensor([0, 0, 1, 0], dtype=torch.uint8)
        live = loss_mask(terminated, truncated)
        torch.testing.assert_close(live, torch.tensor([1.0, 0.0, 0.0, 1.0]))
        self.assertEqual(live.dtype, torch.float32)
        # Without truncated, only terminated rows are masked.
        torch.testing.assert_close(loss_mask(terminated), torch.tensor([1.0, 0.0, 1.0, 1.0]))
        self.assertEqual(loss_mask(terminated, dtype=torch.float64).dtype, torch.float64)
        # Bootstrap only blocks on terminated; truncated rows still bootstrap.
        torch.testing.assert_close(
            bootstrap_mask(terminated), torch.tensor([1.0, 0.0, 1.0, 1.0])
        )
        # Bool and float inputs work.
        torch.testing.assert_close(
            loss_mask(terminated.bool(), truncated.bool()),
            torch.tensor([1.0, 0.0, 0.0, 1.0]),
        )
        # [T, N] shapes stay [T, N].
        t_live = loss_mask(
            torch.tensor([[0, 1], [0, 0]], dtype=torch.uint8),
            torch.tensor([[0, 0], [1, 0]], dtype=torch.uint8),
        )
        torch.testing.assert_close(t_live, torch.tensor([[1.0, 0.0], [0.0, 1.0]]))

    def test_team_reward_selects_seat_and_preserves_zero_sum_opposition(self):
        rewards = torch.tensor([[1.5, -1.5], [2.0, 5.0], [-3.0, 3.0]])
        blue = team_reward(rewards, player=0)
        orange = team_reward(rewards, player=1)
        torch.testing.assert_close(blue, rewards[:, 0])
        torch.testing.assert_close(orange, rewards[:, 1])
        # Zero-sum rows are exact negatives; do NOT negate non-zero-sum rows.
        torch.testing.assert_close(blue[[0, 2]], -orange[[0, 2]])
        self.assertNotEqual(float(blue[1]), -float(orange[1]))
        # Default player is blue.
        torch.testing.assert_close(team_reward(rewards), blue)
        # Rollout layout [T, N, 2] -> [T, N].
        seq = torch.randn(4, 3, 2)
        self.assertEqual(tuple(team_reward(seq, player=0).shape), (4, 3))
        torch.testing.assert_close(team_reward(seq, player=1), seq[..., 1])
        # Tensor seat selection gathers per element.
        seats = torch.tensor([[0, 1], [1, 0]])
        mixed = torch.randn(2, 2, 2)
        picked = team_reward(mixed, player=seats)
        self.assertEqual(tuple(picked.shape), (2, 2))
        torch.testing.assert_close(picked[0, 0], mixed[0, 0, 0])
        torch.testing.assert_close(picked[0, 1], mixed[0, 1, 1])
        torch.testing.assert_close(picked[1, 0], mixed[1, 0, 1])
        torch.testing.assert_close(picked[1, 1], mixed[1, 1, 0])

    def test_team_reward_validation(self):
        rewards = torch.zeros(3, 2)
        with self.assertRaises(ValueError):
            team_reward(rewards, player=2)
        with self.assertRaises(ValueError):
            team_reward(rewards, player=-1)
        with self.assertRaises(ValueError):
            team_reward(rewards, player=True)
        with self.assertRaises(ValueError):
            team_reward(torch.zeros(3, 3))
        with self.assertRaises(ValueError):
            team_reward(torch.zeros(3))
        with self.assertRaises(ValueError):
            team_reward(rewards, player=torch.zeros(3, 2, dtype=torch.long))
        with self.assertRaises(ValueError):
            team_reward(rewards, player=torch.zeros(3, dtype=torch.float32))


_NEXTO_PAD_FIELDS = (5, 6, 7, 20, 21)  # overlay rl_arch.py::PAD_FIELDS


def _pack_nexto_kv(kv):
    """Test-side reference for ``rl_arch.py::pack_kv`` (``[..., 37, 24]``)."""
    tokens = kv[..., :3, :].flatten(-2)
    pads = kv[..., 3:37, _NEXTO_PAD_FIELDS].flatten(-2)
    return torch.cat((tokens, pads), dim=-1)


class FlattenObsTests(unittest.TestCase):
    def test_raw_flat_is_zero_copy_reshape_view(self):
        raw = torch.arange(3 * 2 * 81, dtype=torch.float32).reshape(3, 2, 81)
        out = flatten_obs({"raw_flat": raw}, mode="raw_flat")
        self.assertEqual(tuple(out.shape), (3, 2, 81))
        self.assertTrue(torch.equal(out, raw))
        self.assertEqual(out.data_ptr(), raw.data_ptr())
        self.assertEqual(out.untyped_storage().data_ptr(), raw.untyped_storage().data_ptr())
        # View aliases the source storage.
        out[1, 0, 7] = -123.0
        self.assertEqual(float(raw[1, 0, 7]), -123.0)
        # Player selection is a zero-copy [N, F] slice.
        blue = flatten_obs({"raw_flat": raw}, mode="raw_flat", player=0)
        orange = flatten_obs({"raw_flat": raw}, mode="raw_flat", player=1)
        self.assertEqual(tuple(blue.shape), (3, 81))
        self.assertEqual(tuple(orange.shape), (3, 81))
        self.assertEqual(blue.untyped_storage().data_ptr(), raw.untyped_storage().data_ptr())
        self.assertTrue(torch.equal(blue, raw[:, 0]))
        self.assertTrue(torch.equal(orange, raw[:, 1]))

    def test_nexto_concatenates_q_then_flattened_kv(self):
        torch.manual_seed(7)
        n = 4
        q = torch.randn(n, 2, 32)
        kv = torch.randn(n, 2, 37, 24)
        kv_before = kv.clone()
        out = flatten_obs({"q": q, "kv": kv}, mode="nexto")
        self.assertEqual(tuple(out.shape), (n, 2, 920))
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.equal(out[..., :32], q))
        self.assertTrue(torch.equal(out[..., 32:], kv.reshape(n, 2, 37 * 24)))
        self.assertEqual(out[..., 32:].shape[-1], 888)
        # Result is a new buffer; inputs are untouched.
        self.assertNotEqual(out.data_ptr(), q.data_ptr())
        self.assertNotEqual(out.data_ptr(), kv.data_ptr())
        self.assertTrue(torch.equal(kv, kv_before))
        # Reshape both seats into one MLP batch is a zero-copy view.
        both = out.reshape(n * 2, 920)
        self.assertEqual(both.data_ptr(), out.data_ptr())
        # Player slice is a zero-copy view into a full [N, 2, 920] cat buffer.
        orange = flatten_obs({"q": q, "kv": kv}, mode="nexto", player=1)
        self.assertEqual(tuple(orange.shape), (n, 920))
        self.assertTrue(torch.equal(orange, out[:, 1]))
        self.assertEqual(orange.untyped_storage().nbytes(), out.untyped_storage().nbytes())
        self.assertEqual(orange.storage_offset(), 920)
        self.assertIsNotNone(orange._base)
        # Default mode is "nexto".
        self.assertTrue(torch.equal(flatten_obs({"q": q, "kv": kv}), out))

    def test_flatten_obs_validation(self):
        q = torch.zeros(2, 2, 32)
        kv = torch.zeros(2, 2, 37, 24)
        with self.assertRaises(ValueError):
            flatten_obs({"q": q, "kv": kv}, mode="bogus")
        with self.assertRaises(KeyError):
            flatten_obs({"kv": kv}, mode="nexto")
        with self.assertRaises(KeyError):
            flatten_obs({"q": q}, mode="nexto")
        with self.assertRaises(KeyError):
            flatten_obs({"q": q, "kv": kv}, mode="raw_flat")
        with self.assertRaises(ValueError):
            flatten_obs({"raw_flat": torch.zeros(2, 2, 80)}, mode="raw_flat")
        with self.assertRaises(ValueError):
            flatten_obs({"raw_flat": torch.zeros(2, 81)}, mode="raw_flat")
        with self.assertRaises(ValueError):
            flatten_obs({"q": torch.zeros(2, 2, 31), "kv": kv}, mode="nexto")
        with self.assertRaises(ValueError):
            flatten_obs({"q": q, "kv": torch.zeros(2, 2, 37, 23)}, mode="nexto")
        with self.assertRaises(ValueError):
            flatten_obs({"q": q, "kv": torch.zeros(3, 2, 37, 24)}, mode="nexto")
        with self.assertRaises(ValueError):
            flatten_obs({"raw_flat": torch.zeros(2, 2, 81)}, mode="raw_flat", player=2)
        with self.assertRaises(ValueError):
            flatten_obs({"raw_flat": torch.zeros(2, 2, 81)}, mode="raw_flat", player=True)

    def test_nexto_packed_cat_matches_nexto_q_plus_packed_kv(self):
        torch.manual_seed(11)
        n = 5
        q = torch.randn(n, 2, 32)
        kv = torch.randn(n, 2, 37, 24)
        kvp = _pack_nexto_kv(kv)
        self.assertEqual(tuple(kvp.shape), (n, 2, 242))
        kvp_before = kvp.clone()
        q_before = q.clone()
        out = flatten_obs({"q": q, "kvp": kvp}, mode="nexto_packed")
        self.assertEqual(tuple(out.shape), (n, 2, 274))
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.equal(out[..., :32], q))
        self.assertTrue(torch.equal(out[..., 32:], kvp))
        # q is a prefix; everything after it is the packed KV in bit-exact
        # token-major layout (cat copies raw bits, including -0.0/NaN).
        self.assertTrue(torch.equal(out[..., :32].view(torch.int32), q_before.view(torch.int32)))
        self.assertTrue(
            torch.equal(out[..., 32:].contiguous().view(torch.int32), kvp_before.view(torch.int32))
        )
        # Result is a fresh buffer; inputs are untouched; both seats reshape
        # into one MLP batch without copying.
        self.assertNotEqual(out.data_ptr(), q.data_ptr())
        self.assertNotEqual(out.data_ptr(), kvp.data_ptr())
        self.assertTrue(torch.equal(q, q_before))
        self.assertTrue(torch.equal(kvp, kvp_before))
        both = out.reshape(n * 2, 274)
        self.assertEqual(both.data_ptr(), out.data_ptr())
        # Parity with old nexto (q + [37,24] kv flattened to 920): packing
        # the old kv tail by hand gives exactly the packed profile's 274.
        old = flatten_obs({"q": q, "kv": kv}, mode="nexto")
        self.assertEqual(tuple(old.shape), (n, 2, 920))
        old_as_packed = torch.cat(
            [old[..., :32], _pack_nexto_kv(old[..., 32:].reshape(n, 2, 37, 24))],
            dim=-1,
        )
        self.assertEqual(tuple(old_as_packed.shape), (n, 2, 274))
        self.assertTrue(
            torch.equal(old_as_packed.view(torch.int32), out.view(torch.int32))
        )
        # Default mode stays "nexto": it still requires the full kv.
        with self.assertRaises(KeyError):
            flatten_obs({"q": q, "kvp": kvp})
        with self.assertRaises(KeyError):
            flatten_obs({"q": q, "kv": kv}, mode="nexto_packed")

    def test_nexto_packed_player_slices_are_views_into_cat_buffer(self):
        torch.manual_seed(13)
        n = 4
        q = torch.randn(n, 2, 32)
        kvp = torch.randn(n, 2, 242)
        out = flatten_obs({"q": q, "kvp": kvp}, mode="nexto_packed")
        blue = flatten_obs({"q": q, "kvp": kvp}, mode="nexto_packed", player=0)
        orange = flatten_obs({"q": q, "kvp": kvp}, mode="nexto_packed", player=1)
        self.assertEqual(tuple(blue.shape), (n, 274))
        self.assertEqual(tuple(orange.shape), (n, 274))
        self.assertTrue(torch.equal(blue, out[:, 0]))
        self.assertTrue(torch.equal(orange, out[:, 1]))
        self.assertEqual(orange.untyped_storage().nbytes(), out.untyped_storage().nbytes())
        self.assertEqual(orange.storage_offset(), 274)
        self.assertEqual(blue.storage_offset(), 0)
        self.assertIsNotNone(orange._base)
        self.assertEqual(orange._base.shape, out.shape)
        self.assertTrue(torch.equal(orange._base, out))
        self.assertEqual(
            orange.untyped_storage().data_ptr(),
            orange._base.untyped_storage().data_ptr(),
        )
        self.assertEqual(blue.untyped_storage().nbytes(), out.untyped_storage().nbytes())
        # Each seat's first 32 features are q, the rest are kvp.
        self.assertTrue(torch.equal(blue[:, :32], q[:, 0]))
        self.assertTrue(torch.equal(blue[:, 32:], kvp[:, 0]))
        self.assertTrue(torch.equal(orange[:, :32], q[:, 1]))
        self.assertTrue(torch.equal(orange[:, 32:], kvp[:, 1]))
        # N = 1 also validates dynamically.
        one = flatten_obs(
            {"q": q[:1], "kvp": kvp[:1]}, mode="nexto_packed", player=1
        )
        self.assertEqual(tuple(one.shape), (1, 274))
        self.assertTrue(torch.equal(one, orange[:1]))

    def test_nexto_packed_validation_errors_are_clear(self):
        q = torch.zeros(2, 2, 32, dtype=torch.float32)
        kvp = torch.zeros(2, 2, 242, dtype=torch.float32)
        self.assertEqual(rt._NEXTO_PACKED_KV_FEATURES, 242)
        self.assertEqual(rt._NEXTO_PACKED_FLAT_FEATURES, 274)
        self.assertIn("nexto_packed", rt._OBS_PROFILES)
        with self.assertRaises(ValueError) as ctx:
            flatten_obs({"q": q, "kvp": kvp}, mode="bogus")
        for name in ("raw_flat", "nexto", "nexto_packed"):
            self.assertIn(name, str(ctx.exception))
        with self.assertRaises(KeyError) as ctx:
            flatten_obs({"q": q}, mode="nexto_packed")
        self.assertIn("kvp", str(ctx.exception))
        with self.assertRaises(KeyError) as ctx:
            flatten_obs({"kvp": kvp}, mode="nexto_packed")
        self.assertIn("q", str(ctx.exception))
        with self.assertRaises(KeyError):
            flatten_obs({"q": q, "kv": torch.zeros(2, 2, 37, 24)}, mode="nexto_packed")
        with self.assertRaises(KeyError):
            flatten_obs({"q": q, "kvp": kvp}, mode="raw_flat")
        with self.assertRaises(KeyError):
            flatten_obs({"q": q, "kvp": kvp}, mode="nexto")
        bad_q = (
            torch.zeros(2, 2, 31),  # wrong feature count
            torch.zeros(2, 2, 1, 32),  # wrong rank
            torch.zeros(2, 32),  # missing seats
            torch.zeros(2, 1, 32),  # one seat
        )
        for value in bad_q:
            with self.assertRaises(ValueError) as ctx:
                flatten_obs({"q": value, "kvp": kvp}, mode="nexto_packed")
            self.assertIn("[N, 2, 32]", str(ctx.exception))
            self.assertIn("q", str(ctx.exception))
        bad_kvp = (
            torch.zeros(2, 2, 241),  # 888 unpacked features instead of 242
            torch.zeros(2, 2, 888),  # flattened old kv, not packed
            torch.zeros(2, 2, 34, 5),  # pads only / wrong rank
            torch.zeros(2, 242),  # missing seats
            torch.zeros(2, 1, 242),  # one seat
        )
        for value in bad_kvp:
            with self.assertRaises(ValueError) as ctx:
                flatten_obs({"q": q, "kvp": value}, mode="nexto_packed")
            self.assertIn("[N, 2, 242]", str(ctx.exception))
            self.assertIn("kvp", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            flatten_obs({"q": q, "kvp": torch.zeros(3, 2, 242)}, mode="nexto_packed")
        self.assertIn("batch sizes differ", str(ctx.exception))
        self.assertIn("2 vs 3", str(ctx.exception))
        for bad_dtype in (torch.float64, torch.float16, torch.bfloat16):
            with self.assertRaises(ValueError) as ctx:
                flatten_obs(
                    {"q": q.to(bad_dtype), "kvp": kvp}, mode="nexto_packed"
                )
            self.assertIn("q obs", str(ctx.exception))
            self.assertIn("float32", str(ctx.exception))
            with self.assertRaises(ValueError) as ctx:
                flatten_obs(
                    {"q": q, "kvp": kvp.to(bad_dtype)}, mode="nexto_packed"
                )
            self.assertIn("kvp obs", str(ctx.exception))
            self.assertIn("float32", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            flatten_obs(
                {"q": torch.zeros(2, 2, 32, dtype=torch.int32), "kvp": kvp},
                mode="nexto_packed",
            )
        self.assertIn("q obs", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            flatten_obs(
                {"q": q.to("meta"), "kvp": kvp}, mode="nexto_packed"
            )
        self.assertIn("same device", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            flatten_obs(
                {"q": q, "kvp": kvp.to("meta")}, mode="nexto_packed"
            )
        self.assertIn("same device", str(ctx.exception))
        for bad_player in (2, -1, True, 0.0, "0"):
            with self.assertRaises(ValueError):
                flatten_obs(
                    {"q": q, "kvp": kvp}, mode="nexto_packed", player=bad_player
                )

    def test_nexto_packed_flatten_does_no_host_sync_or_copy(self):
        torch.manual_seed(17)
        n = 3
        q = torch.randn(n, 2, 32)
        kvp = torch.randn(n, 2, 242)
        fail = AssertionError("flatten_obs must not synchronize with the host")
        with mock.patch.object(torch.Tensor, "item", side_effect=fail), \
                mock.patch.object(torch.Tensor, "tolist", side_effect=fail), \
                mock.patch.object(torch.Tensor, "cpu", side_effect=fail), \
                mock.patch.object(torch.Tensor, "numpy", side_effect=fail), \
                mock.patch.object(torch.cuda, "synchronize", side_effect=fail), \
                mock.patch.object(torch.Tensor, "to", side_effect=fail):
            out = flatten_obs({"q": q, "kvp": kvp}, mode="nexto_packed")
            orange = flatten_obs(
                {"q": q, "kvp": kvp}, mode="nexto_packed", player=1
            )
            again = flatten_obs({"q": q, "kvp": kvp}, mode="nexto_packed")
        self.assertEqual(tuple(out.shape), (n, 2, 274))
        self.assertEqual(tuple(orange.shape), (n, 274))
        self.assertTrue(out.is_contiguous())
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.equal(orange, out[:, 1]))
        # The allocation size is exactly q + kvp per seat.
        self.assertEqual(out.untyped_storage().nbytes(), n * 2 * 274 * 4)
        self.assertNotEqual(again.data_ptr(), out.data_ptr())
        self.assertEqual(q.dtype, torch.float32)
        self.assertEqual(kvp.dtype, torch.float32)


class _FakeStepper:
    """Mock of rocketsim_cuda_ext.TrainStepper (CPU tensors, no GPU)."""

    init_calls: list = []

    def __init__(self, soccar_dir, count, **kwargs):
        type(self).init_calls.append((soccar_dir, count, dict(kwargs)))
        self.init_kwargs = kwargs
        self.count = count
        self.ticks = kwargs.get("ticks", 8)
        self.collect_final_obs = kwargs.get("collect_final_obs", False)
        n = count
        self._obs = {
            "raw_flat": torch.zeros((n, 2, 81), dtype=torch.float32),
        }
        self._terminal_obs = {
            "raw_flat": torch.zeros((n, 2, 81), dtype=torch.float32),
        }
        self._rewards = torch.zeros((n, 2), dtype=torch.float32)
        self._terminated = torch.zeros((n,), dtype=torch.uint8)
        self._truncated = torch.zeros((n,), dtype=torch.uint8)
        self._done = torch.zeros((n,), dtype=torch.uint8)
        self._reset_mask = torch.zeros((n,), dtype=torch.uint8)
        self.obs_names = ["raw_flat"]
        self.obs_shapes = {"raw_flat": [n, 2, 81]}
        self.obs_shape_list = [[n, 2, 81]]
        self.numel = n * 2 * 81
        self.obs_numel = 2 * 81
        self.calls = []
        self.stats = {"steps": 10, "terminated": 1, "truncated": 2, "resets": 3, "ticks": 40}
        self._reset_weights = {
            "kickoff_weight": 0.25,
            "weights": [0.25, 0.25, 0.20, 0.15, 0.15, 0.0, 0.0, 0.0],
        }
        self._reward_weights = {
            "term_count": 3,
            "weights": [10.0, 0.08, -0.35],
        }

    def reset(self, mask=None, seed=None):
        self.calls.append(("reset", {"mask": mask, "seed": seed}))
        # Simulate the binding's immediate post-reset obs refresh.
        for tensor in self._obs.values():
            tensor.fill_(7.0)
        for tensor in self._terminal_obs.values():
            tensor.zero_()
        self._reset_mask.zero_()

    def set_state(self, ball, cars, car_flags=None, pads=None, mask=None):
        self.calls.append(
            (
                "set_state",
                {
                    "ball": ball,
                    "cars": cars,
                    "car_flags": car_flags,
                    "pads": pads,
                    "mask": mask,
                },
            )
        )
        # Simulate the binding's immediate post-set_state obs refresh.
        for tensor in self._obs.values():
            tensor.fill_(3.0)
        for tensor in self._terminal_obs.values():
            tensor.zero_()
        self._reset_mask.zero_()

    def step(self, actions, ticks=None):
        self.calls.append(("step", actions, ticks))
        return {
            "obs": self._obs,
            "rewards": self._rewards,
            "terminated": self._terminated,
            "truncated": self._truncated,
            "done": self._done,
        }

    def pop_stats(self):
        return dict(self.stats)

    def reset_weights(self):
        self.calls.append(("reset_weights", None))
        return {
            "kickoff_weight": self._reset_weights["kickoff_weight"],
            "weights": list(self._reset_weights["weights"]),
        }

    def set_reset_weights(self, kickoff_weight=None, weights=None):
        self.calls.append(
            (
                "set_reset_weights",
                {"kickoff_weight": kickoff_weight, "weights": weights},
            )
        )
        if kickoff_weight is not None:
            self._reset_weights["kickoff_weight"] = float(kickoff_weight)
        if weights is not None:
            values = list(weights)
            for i, value in enumerate(values):
                self._reset_weights["weights"][i] = float(value)
        return self.reset_weights()

    def reward_weights(self):
        self.calls.append(("reward_weights", None))
        return {
            "term_count": self._reward_weights["term_count"],
            "weights": list(self._reward_weights["weights"]),
        }

    def set_reward_weights(self, weights):
        self.calls.append(("set_reward_weights", weights))
        try:
            values = list(weights)
        except TypeError as exc:
            raise TypeError("weights must be an iterable") from exc
        expected = self._reward_weights["term_count"]
        if len(values) != expected:
            raise ValueError(
                f"weights length must equal term_count ({expected}), got {len(values)}"
            )
        floats = [float(value) for value in values]
        if not all(math.isfinite(value) for value in floats):
            raise ValueError("reward weights must be finite")
        self._reward_weights["weights"] = floats
        return {"term_count": expected, "weights": list(floats)}

    @property
    def obs(self):
        return self._obs

    @property
    def terminal_obs(self):
        return self._terminal_obs

    @property
    def rewards(self):
        return self._rewards

    @property
    def terminated(self):
        return self._terminated

    @property
    def truncated(self):
        return self._truncated

    @property
    def done(self):
        return self._done

    @property
    def reset_mask(self):
        return self._reset_mask


class _FakePackedStepper(_FakeStepper):
    """Mock ``TrainStepper`` for ``obs_profile="nexto_packed"`` (CPU tensors).

    Returns ``q [N,2,32]`` and ``kvp [N,2,242]``; when the forwarded
    ``obs_spec`` declares a ``state`` output, appends ``state [N,2,6]`` just
    like the binding's packed profile with an appended custom output.
    """

    def __init__(self, soccar_dir, count, **kwargs):
        super().__init__(soccar_dir, count, **kwargs)
        n = count
        self._obs = {
            "q": torch.zeros((n, 2, 32), dtype=torch.float32),
            "kvp": torch.zeros((n, 2, 242), dtype=torch.float32),
        }
        spec = kwargs.get("obs_spec")
        outputs = spec.get("outputs") if isinstance(spec, dict) else None
        if any(
            isinstance(output, dict) and output.get("name") == "state"
            for output in (outputs or [])
        ):
            self._obs["state"] = torch.zeros(
                (n, 2, 6), dtype=torch.float32
            )
        self._terminal_obs = {
            name: tensor.clone() for name, tensor in self._obs.items()
        }
        self.obs_names = list(self._obs)
        self.obs_shapes = {
            name: list(tensor.shape) for name, tensor in self._obs.items()
        }
        self.obs_shape_list = [list(tensor.shape) for tensor in self._obs.values()]
        self.obs_numel = sum(tensor[0].numel() for tensor in self._obs.values())
        self.numel = n * self.obs_numel


class WrapperTests(unittest.TestCase):
    def setUp(self):
        _FakeStepper.init_calls = []
        self.fake_module = types.ModuleType("rocketsim_cuda_ext")
        self.fake_module.TrainStepper = _FakeStepper
        self.patcher = mock.patch.dict(sys.modules, {"rocketsim_cuda_ext": self.fake_module})
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_constructor_forwards_all_arguments(self):
        table = torch.zeros((4, 8), dtype=torch.float32)
        env = RLTrainEnv(
            "some/soccar",
            3,
            device_index=1,
            seed=7,
            obs_profile="nexto",
            reward_profile="zero",
            reset_profile="none",
            action_profile="discrete",
            action_table=table,
            ticks=4,
            max_episode_steps=123,
            max_steps_since_touch=45,
            collect_final_obs=True,
        )
        self.assertIsInstance(env, TrainStepperWrapper)
        self.assertIsInstance(env.stepper, _FakeStepper)
        soccar, count, kwargs = _FakeStepper.init_calls[0]
        self.assertEqual(soccar, "some/soccar")
        self.assertEqual(count, 3)
        self.assertEqual(
            kwargs,
            {
                "device_index": 1,
                "seed": 7,
                "obs_profile": "nexto",
                "reward_profile": "zero",
                "reset_profile": "none",
                "action_profile": "discrete",
                "action_table": table,
                "ticks": 4,
                "max_episode_steps": 123,
                "max_steps_since_touch": 45,
                "collect_final_obs": True,
                "obs_spec": None,
                "reward_spec": None,
                "reset_spec": None,
                "action_spec": None,
                "physics": "rocketsim",
            },
        )
        # Wrapper config properties reflect constructor arguments.
        self.assertEqual(env.obs_profile, "nexto")
        self.assertEqual(env.reward_profile, "zero")
        self.assertEqual(env.reset_profile, "none")
        self.assertEqual(env.action_profile, "discrete")
        self.assertEqual(env.max_episode_steps, 123)
        self.assertEqual(env.max_steps_since_touch, 45)
        self.assertEqual(env.soccar_dir, "some/soccar")
        self.assertEqual(env.device_index, 1)

    def test_defaults_match_extension_binding(self):
        RLTrainEnv("d", 2)
        _, _, kwargs = _FakeStepper.init_calls[-1]
        self.assertEqual(
            kwargs,
            {
                "device_index": 0,
                "seed": 0,
                "obs_profile": "raw_flat",
                "reward_profile": "nexto",
                "reset_profile": "default",
                "action_profile": "continuous",
                "action_table": None,
                "ticks": 8,
                "max_episode_steps": 900,
                "max_steps_since_touch": 225,
                "collect_final_obs": False,
                "obs_spec": None,
                "reward_spec": None,
                "reset_spec": None,
                "action_spec": None,
                "physics": "rocketsim",
            },
        )

    def test_physics_choice_reaches_the_extension(self):
        RLTrainEnv("d", 2, physics="real_game")
        self.assertEqual(_FakeStepper.init_calls[-1][2]["physics"], "real_game")
        RLTrainEnv.from_profile({"soccar_dir": "d", "count": 2}, physics="real_game")
        self.assertEqual(_FakeStepper.init_calls[-1][2]["physics"], "real_game")

    def test_constructor_forwards_custom_specs_positionally_and_by_keyword(self):
        class _Schema:
            def __init__(self, payload):
                self.payload = payload

            def to_dict(self):
                return dict(self.payload)

        obs_spec = {"outputs": [], "sections": [], "general_history_words": 0}
        reward_spec = _Schema({"terms": []})
        reset_spec = {"scenarios": []}
        action_spec = {"kind": "continuous8", "rows": 0}
        # Full positional call in binding order (new specs after collect_final_obs).
        env = RLTrainEnv(
            "d",
            4,
            1,
            9,
            "raw_flat",
            "nexto",
            "default",
            "continuous",
            None,
            8,
            900,
            225,
            False,
            obs_spec,
            reward_spec,
            reset_spec,
            action_spec,
        )
        soccar, count, kwargs = _FakeStepper.init_calls[-1]
        self.assertEqual((soccar, count), ("d", 4))
        self.assertIs(kwargs["obs_spec"], obs_spec)
        self.assertIs(kwargs["reward_spec"], reward_spec)
        self.assertIs(kwargs["reset_spec"], reset_spec)
        self.assertIs(kwargs["action_spec"], action_spec)
        self.assertEqual(kwargs["device_index"], 1)
        self.assertEqual(kwargs["seed"], 9)
        self.assertIs(env.obs_spec, obs_spec)
        self.assertIs(env.reward_spec, reward_spec)
        self.assertIs(env.reset_spec, reset_spec)
        self.assertIs(env.action_spec, action_spec)

        # Old positional order (through collect_final_obs) remains compatible.
        table = torch.zeros((4, 8), dtype=torch.float32)
        env_old = RLTrainEnv(
            "d", 2, 0, 5, "nexto", "zero", "none", "discrete", table, 4, 100, 50, True
        )
        _, _, old_kwargs = _FakeStepper.init_calls[-1]
        self.assertEqual(old_kwargs["seed"], 5)
        self.assertEqual(old_kwargs["obs_profile"], "nexto")
        self.assertEqual(old_kwargs["reward_profile"], "zero")
        self.assertEqual(old_kwargs["reset_profile"], "none")
        self.assertEqual(old_kwargs["action_profile"], "discrete")
        self.assertIs(old_kwargs["action_table"], table)
        self.assertEqual(old_kwargs["ticks"], 4)
        self.assertEqual(old_kwargs["max_episode_steps"], 100)
        self.assertEqual(old_kwargs["max_steps_since_touch"], 50)
        self.assertTrue(old_kwargs["collect_final_obs"])
        for name in ("obs_spec", "reward_spec", "reset_spec", "action_spec"):
            self.assertIsNone(old_kwargs[name])
            self.assertIsNone(getattr(env_old, name))

        # Keyword selection of only one custom spec leaves the others None.
        env_kw = RLTrainEnv("d", 2, reward_spec=reward_spec)
        _, _, kw_kwargs = _FakeStepper.init_calls[-1]
        self.assertIs(kw_kwargs["reward_spec"], reward_spec)
        self.assertIsNone(kw_kwargs["obs_spec"])
        self.assertIsNone(kw_kwargs["reset_spec"])
        self.assertIsNone(kw_kwargs["action_spec"])
        # Profile arguments are still stored/forwarded unchanged (the binding
        # ignores the matching profile when a custom spec is non-None).
        self.assertEqual(env_kw.obs_profile, "raw_flat")
        self.assertEqual(env_kw.reward_profile, "nexto")

    def test_step_returns_typed_persistent_views_without_casting(self):
        env = RLTrainEnv("d", 2)
        stepper = env.stepper
        actions = torch.zeros((2, 2, 8), dtype=torch.float32)
        result = env.step(actions)
        self.assertIsInstance(result, StepResult)
        # No copy, no cast: exact extension views and uint8 flag dtype.
        self.assertIs(result.obs, stepper._obs)
        self.assertIs(result.rewards, stepper._rewards)
        self.assertIs(result.terminated, stepper._terminated)
        self.assertIs(result.truncated, stepper._truncated)
        self.assertIs(result.done, stepper._done)
        for field in (result.terminated, result.truncated, result.done):
            self.assertEqual(field.dtype, torch.uint8)
        self.assertEqual(result.rewards.dtype, torch.float32)
        self.assertEqual(stepper.calls[-1], ("step", actions, None))
        # Optional ticks override is forwarded; None uses stepper default.
        result2 = env.step(actions, ticks=3)
        self.assertEqual(stepper.calls[-1], ("step", actions, 3))
        self.assertIs(result2.rewards, stepper._rewards)
        # StepResult helper uses the uint8 flags directly.
        stepper._terminated.copy_(torch.tensor([0, 1], dtype=torch.uint8))
        stepper._truncated.copy_(torch.tensor([1, 0], dtype=torch.uint8))
        torch.testing.assert_close(result.loss_mask(), torch.tensor([0.0, 0.0]))

    def test_reset_set_state_and_pop_stats_forwarding(self):
        env = RLTrainEnv("d", 2)
        stepper = env.stepper
        mask = torch.tensor([1, 0], dtype=torch.uint8)
        env.reset()
        self.assertEqual(stepper.calls[-1], ("reset", {"mask": None, "seed": None}))
        env.reset(mask=mask, seed=11)
        self.assertEqual(stepper.calls[-1], ("reset", {"mask": mask, "seed": 11}))
        ball = torch.zeros((2, 9))
        cars = torch.zeros((2, 2, 20))
        flags = torch.zeros((2, 2), dtype=torch.int32)
        pads = torch.zeros((2, 34))
        env.set_state(ball, cars, car_flags=flags, pads=pads, mask=mask)
        self.assertEqual(
            stepper.calls[-1],
            (
                "set_state",
                {
                    "ball": ball,
                    "cars": cars,
                    "car_flags": flags,
                    "pads": pads,
                    "mask": mask,
                },
            ),
        )
        stats = env.pop_stats()
        self.assertEqual(stats, stepper.stats)
        self.assertIsNot(stats, stepper.stats)  # wrapper returns the ext dict copy

    def test_reset_and_set_state_expose_refreshed_obs_immediately(self):
        env = RLTrainEnv("d", 2, collect_final_obs=True)
        stepper = env.stepper
        stepper._obs["raw_flat"].zero_()
        stepper._terminal_obs["raw_flat"].fill_(5.0)
        stepper._reset_mask.fill_(1)
        env.reset()
        self.assertIs(env.obs, stepper._obs)
        self.assertTrue(torch.all(env.obs["raw_flat"] == 7.0))
        self.assertTrue(torch.all(env.terminal_obs["raw_flat"] == 0.0))
        self.assertTrue(torch.all(env.reset_mask == 0))
        stepper._obs["raw_flat"].zero_()
        stepper._terminal_obs["raw_flat"].fill_(5.0)
        stepper._reset_mask.fill_(1)
        ball = torch.zeros((2, 9))
        cars = torch.zeros((2, 2, 20))
        env.set_state(ball, cars)
        self.assertIs(env.obs, stepper._obs)
        self.assertTrue(torch.all(env.obs["raw_flat"] == 3.0))
        self.assertTrue(torch.all(env.terminal_obs["raw_flat"] == 0.0))
        self.assertTrue(torch.all(env.reset_mask == 0))

    def test_reset_weights_live_update_forwarding(self):
        env = RLTrainEnv("d", 2)
        stepper = env.stepper
        initial = env.reset_weights()
        self.assertEqual(stepper.calls[-1], ("reset_weights", None))
        self.assertEqual(set(initial), {"kickoff_weight", "weights"})
        self.assertEqual(initial["kickoff_weight"], 0.25)
        self.assertEqual(len(initial["weights"]), 8)
        updated = env.set_reset_weights(kickoff_weight=0.4, weights=[0.1, 0.2, 0.3])
        self.assertEqual(
            stepper.calls[-2],
            (
                "set_reset_weights",
                {"kickoff_weight": 0.4, "weights": [0.1, 0.2, 0.3]},
            ),
        )
        # The binding's set_reset_weights returns the same dict shape as
        # reset_weights; the wrapper returns it unchanged.
        self.assertEqual(stepper.calls[-1], ("reset_weights", None))
        self.assertEqual(updated["kickoff_weight"], 0.4)
        self.assertEqual(updated["weights"][:3], [0.1, 0.2, 0.3])
        # Trailing weights beyond len(weights) are left untouched.
        self.assertEqual(updated["weights"][3:], [0.15, 0.15, 0.0, 0.0, 0.0])
        # No-argument call forwards None/None and returns current values.
        same = env.set_reset_weights()
        self.assertEqual(
            stepper.calls[-2],
            ("set_reset_weights", {"kickoff_weight": None, "weights": None}),
        )
        self.assertEqual(same["kickoff_weight"], 0.4)
        # Keyword-only kickoff update leaves weights unchanged.
        kick = env.set_reset_weights(kickoff_weight=0.7)
        self.assertEqual(kick["kickoff_weight"], 0.7)
        self.assertEqual(kick["weights"][:3], [0.1, 0.2, 0.3])
        final = env.reset_weights()
        self.assertEqual(final["kickoff_weight"], 0.7)
        self.assertEqual(final["weights"], same["weights"])

    def test_reward_weights_live_update_forwarding(self):
        env = RLTrainEnv("d", 2)
        stepper = env.stepper
        initial = env.reward_weights()
        self.assertEqual(stepper.calls[-1], ("reward_weights", None))
        self.assertEqual(initial, {"term_count": 3, "weights": [10.0, 0.08, -0.35]})
        updated_weights = [5.0, -0.5, 0.0]
        updated = env.set_reward_weights(updated_weights)
        self.assertEqual(stepper.calls[-1], ("set_reward_weights", updated_weights))
        # Forwards the iterable unchanged (no copy/cast in the wrapper).
        self.assertIs(stepper.calls[-1][1], updated_weights)
        self.assertEqual(updated, {"term_count": 3, "weights": [5.0, -0.5, 0.0]})
        # Any iterable is forwarded; negative and zero weights are allowed.
        weights_tuple = (1.5, 0.0, -2.0)
        updated_tuple = env.set_reward_weights(weights_tuple)
        self.assertIs(stepper.calls[-1][1], weights_tuple)
        self.assertEqual(updated_tuple["weights"], [1.5, 0.0, -2.0])
        # Binding validation errors propagate and leave the host copy intact.
        with self.assertRaises(ValueError):
            env.set_reward_weights([1.0, 2.0])
        self.assertEqual(stepper.calls[-1], ("set_reward_weights", [1.0, 2.0]))
        self.assertEqual(
            env.reward_weights(),
            {"term_count": 3, "weights": [1.5, 0.0, -2.0]},
        )
        with self.assertRaises(ValueError):
            env.set_reward_weights([1.0, float("nan"), 2.0])
        self.assertEqual(
            env.reward_weights(),
            {"term_count": 3, "weights": [1.5, 0.0, -2.0]},
        )

    def test_step_forwards_discrete_int32_and_int64_actions_without_cast(self):
        table = torch.zeros((4, 8), dtype=torch.float32)
        env = RLTrainEnv("d", 2, action_profile="discrete", action_table=table)
        stepper = env.stepper
        actions_i32 = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
        actions_i64 = torch.tensor([[3, 2], [1, 0]], dtype=torch.int64)
        env.step(actions_i32)
        self.assertIs(stepper.calls[-1][1], actions_i32)
        self.assertEqual(stepper.calls[-1][1].dtype, torch.int32)
        env.step(actions_i64, ticks=2)
        self.assertIs(stepper.calls[-1][1], actions_i64)
        self.assertEqual(stepper.calls[-1][1].dtype, torch.int64)
        self.assertEqual(stepper.calls[-1][2], 2)
        # The wrapper never casts or clones the action tensor.
        self.assertEqual(stepper.calls[-1][1].data_ptr(), actions_i64.data_ptr())

    def test_properties_forward_to_extension(self):
        env = RLTrainEnv("d", 2, collect_final_obs=True)
        stepper = env.stepper
        self.assertIs(env.obs, stepper._obs)
        self.assertIs(env.terminal_obs, stepper._terminal_obs)
        self.assertIs(env.rewards, stepper._rewards)
        self.assertIs(env.terminated, stepper._terminated)
        self.assertIs(env.truncated, stepper._truncated)
        self.assertIs(env.done, stepper._done)
        self.assertIs(env.reset_mask, stepper._reset_mask)
        self.assertEqual(env.numel, stepper.numel)
        self.assertEqual(env.obs_numel, stepper.obs_numel)
        self.assertEqual(env.count, 2)
        self.assertIs(env.obs_names, stepper.obs_names)
        self.assertIs(env.obs_shapes, stepper.obs_shapes)
        self.assertIs(env.obs_shape_list, stepper.obs_shape_list)
        self.assertEqual(env.obs_shape_list, [[2, 2, 81]])
        self.assertEqual(env.ticks, 8)
        self.assertTrue(env.collect_final_obs)
        self.assertIsNone(env.obs_spec)
        self.assertIsNone(env.reward_spec)
        self.assertIsNone(env.reset_spec)
        self.assertIsNone(env.action_spec)

    def test_flatten_obs_method_uses_profile_and_current_obs(self):
        env = RLTrainEnv("d", 2, obs_profile="raw_flat")
        flat = env.flatten_obs()
        self.assertEqual(tuple(flat.shape), (2, 2, 81))
        self.assertEqual(flat.data_ptr(), env.obs["raw_flat"].data_ptr())
        # Explicit obs dict and explicit mode also work.
        obs = {"q": torch.zeros(2, 2, 32), "kv": torch.zeros(2, 2, 37, 24)}
        nxt = env.flatten_obs(obs, mode="nexto")
        self.assertEqual(tuple(nxt.shape), (2, 2, 920))
        seat = env.flatten_obs(obs, mode="nexto", player=0)
        self.assertEqual(tuple(seat.shape), (2, 920))
        # Packed mode works through the wrapper method for explicit obs dicts
        # even when the env itself is not packed.
        packed = {"q": obs["q"], "kvp": torch.zeros(2, 2, 242)}
        packed_out = env.flatten_obs(packed, mode="nexto_packed")
        self.assertEqual(tuple(packed_out.shape), (2, 2, 274))
        packed_seat = env.flatten_obs(packed, mode="nexto_packed", player=1)
        self.assertEqual(tuple(packed_seat.shape), (2, 274))
        self.assertTrue(torch.equal(packed_seat, packed_out[:, 1]))
        with self.assertRaises(ValueError):
            env.flatten_obs(packed, mode="nexto_packed", player=2)


class PackedWrapperTests(unittest.TestCase):
    """CPU-only wrapper tests for ``obs_profile="nexto_packed"``."""

    def setUp(self):
        _FakePackedStepper.init_calls = []
        self.fake_module = types.ModuleType("rocketsim_cuda_ext")
        self.fake_module.TrainStepper = _FakePackedStepper
        patcher = mock.patch.dict(
            sys.modules, {"rocketsim_cuda_ext": self.fake_module}
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_constructor_forwards_nexto_packed_and_exposes_metadata(self):
        torch.manual_seed(19)
        env = RLTrainEnv(
            "some/soccar", 3, seed=7, ticks=4, obs_profile="nexto_packed"
        )
        soccar, count, kwargs = _FakePackedStepper.init_calls[-1]
        self.assertEqual((soccar, count), ("some/soccar", 3))
        self.assertEqual(kwargs["obs_profile"], "nexto_packed")
        self.assertEqual(kwargs["seed"], 7)
        self.assertEqual(kwargs["ticks"], 4)
        self.assertIsNone(kwargs["obs_spec"])
        self.assertIsInstance(env.stepper, _FakePackedStepper)
        self.assertEqual(env.obs_profile, "nexto_packed")
        self.assertEqual(env.obs_names, ["q", "kvp"])
        self.assertEqual(
            env.obs_shapes, {"q": [3, 2, 32], "kvp": [3, 2, 242]}
        )
        self.assertEqual(env.obs_shape_list, [[3, 2, 32], [3, 2, 242]])
        self.assertEqual(env.obs_numel, 2 * 274)
        self.assertEqual(env.numel, 3 * 2 * 274)
        self.assertEqual(env.obs_scopes, {"q": rt.PER_PLAYER, "kvp": rt.PER_PLAYER})
        self.assertEqual(env.obs["q"].dtype, torch.float32)
        self.assertEqual(env.obs["kvp"].dtype, torch.float32)
        self.assertEqual(tuple(env.obs["q"].shape), (3, 2, 32))
        self.assertEqual(tuple(env.obs["kvp"].shape), (3, 2, 242))
        self.assertIs(env.obs, env.stepper._obs)

    def test_nexto_packed_env_step_reset_and_flatten_default_mode(self):
        n = 3
        env = RLTrainEnv("d", n, obs_profile="nexto_packed")
        stepper = env.stepper
        mask = torch.tensor([1, 0, 1], dtype=torch.uint8)
        env.reset(mask=mask, seed=5)
        self.assertEqual(stepper.calls[-1], ("reset", {"mask": mask, "seed": 5}))
        self.assertTrue(torch.all(env.obs["q"] == 7.0))
        self.assertTrue(torch.all(env.obs["kvp"] == 7.0))
        # Put distinctive values in the persistent views and step: the
        # wrapper returns the exact extension dict and views.
        q = torch.randn(n, 2, 32)
        kvp = torch.randn(n, 2, 242)
        stepper._obs["q"].copy_(q)
        stepper._obs["kvp"].copy_(kvp)
        actions = torch.zeros((n, 2, 8), dtype=torch.float32)
        result = env.step(actions)
        self.assertIsInstance(result, StepResult)
        self.assertIs(result.obs, stepper._obs)
        self.assertEqual(stepper.calls[-1], ("step", actions, None))
        flat = env.flatten_obs()
        self.assertEqual(tuple(flat.shape), (n, 2, 274))
        self.assertEqual(flat.dtype, torch.float32)
        self.assertTrue(torch.equal(flat[..., :32], q))
        self.assertTrue(torch.equal(flat[..., 32:], kvp))
        expected = flatten_obs(result.obs, mode="nexto_packed")
        self.assertTrue(torch.equal(flat, expected))
        blue = env.flatten_obs(player=0)
        orange = env.flatten_obs(mode="nexto_packed", player=1)
        self.assertEqual(tuple(blue.shape), (n, 274))
        self.assertEqual(tuple(orange.shape), (n, 274))
        self.assertTrue(torch.equal(blue, flat[:, 0]))
        self.assertTrue(torch.equal(orange, flat[:, 1]))
        self.assertEqual(orange.untyped_storage().nbytes(), flat.untyped_storage().nbytes())
        self.assertEqual(orange.storage_offset(), 274)
        self.assertIsNotNone(orange._base)
        self.assertEqual(orange._base.shape, flat.shape)
        self.assertTrue(torch.equal(orange._base, flat))
        self.assertEqual(blue.storage_offset(), 0)
        self.assertTrue(torch.equal(blue._base, flat))
        with self.assertRaises(ValueError):
            env.flatten_obs(player=2)
        env.set_state(
            torch.zeros((n, 9)),
            torch.zeros((n, 2, 20)),
            car_flags=torch.zeros((n, 2), dtype=torch.int32),
            pads=torch.zeros((n, 34)),
        )
        self.assertTrue(torch.all(env.obs["q"] == 3.0))
        self.assertTrue(torch.all(env.obs["kvp"] == 3.0))
        self.assertTrue(torch.all(env.terminal_obs["q"] == 0.0))
        stepped = env.flatten_obs()
        self.assertEqual(tuple(stepped.shape), (n, 2, 274))
        self.assertTrue(torch.all(stepped == 3.0))

    def test_nexto_packed_with_appended_state_obs_spec(self):
        n = 4
        obs_spec = {
            "outputs": [
                {"name": "q", "shape": {"rank": 2, "sizes": [2, 32]}},
                {"name": "kvp", "shape": {"rank": 2, "sizes": [2, 242]}},
                {"name": "state", "shape": {"rank": 2, "sizes": [2, 6]}},
            ],
            "sections": [
                {"kind": "scalar", "output_id": 2, "scope": "per_player"},
            ],
        }
        env = RLTrainEnv(
            "d",
            n,
            obs_profile="nexto_packed",
            obs_spec=obs_spec,
            collect_final_obs=True,
        )
        _, _, kwargs = _FakePackedStepper.init_calls[-1]
        self.assertEqual(kwargs["obs_profile"], "nexto_packed")
        self.assertIs(kwargs["obs_spec"], obs_spec)
        self.assertTrue(kwargs["collect_final_obs"])
        self.assertIs(env.obs_spec, obs_spec)
        self.assertEqual(env.obs_profile, "nexto_packed")
        self.assertEqual(env.obs_names, ["q", "kvp", "state"])
        self.assertEqual(
            env.obs_shapes,
            {
                "q": [n, 2, 32],
                "kvp": [n, 2, 242],
                "state": [n, 2, 6],
            },
        )
        self.assertEqual(env.obs_numel, 2 * 280)
        self.assertEqual(env.numel, n * 2 * 280)
        self.assertEqual(
            env.obs_scopes,
            {
                "q": rt.PER_PLAYER,
                "kvp": rt.PER_PLAYER,
                "state": rt.PER_PLAYER,
            },
        )
        # An appended spec gives distinct values per output.
        q = torch.arange(n * 2 * 32, dtype=torch.float32).reshape(n, 2, 32)
        kvp = torch.arange(n * 2 * 242, dtype=torch.float32).reshape(n, 2, 242) * 0.5
        state = torch.arange(n * 2 * 6, dtype=torch.float32).reshape(n, 2, 6) + 0.25
        stepper = env.stepper
        stepper._obs["q"].copy_(q)
        stepper._obs["kvp"].copy_(kvp)
        stepper._obs["state"].copy_(state)
        result = env.step(torch.zeros((n, 2, 8), dtype=torch.float32))
        self.assertEqual(tuple(result.obs["state"].shape), (n, 2, 6))
        # obs_spec -> default mode is "custom": q, kvp, then state in
        # obs_names order, bit-exact.
        flat = env.flatten_obs()
        expected = torch.cat([q, kvp, state], dim=-1)
        self.assertEqual(tuple(flat.shape), (n, 2, 280))
        self.assertTrue(torch.equal(flat.view(torch.int32), expected.view(torch.int32)))
        self.assertTrue(
            torch.equal(flat[..., :274], flatten_obs(result.obs, mode="nexto_packed"))
        )
        self.assertTrue(
            torch.equal(
                flat,
                rt.flatten_obs_generic(result.obs, env.obs_scopes, env.obs_names),
            )
        )
        orange = env.flatten_obs(player=1)
        self.assertTrue(torch.equal(orange, flat[:, 1]))
        self.assertEqual(tuple(orange.shape), (n, 280))
        self.assertEqual(orange.untyped_storage().nbytes(), flat.untyped_storage().nbytes())
        self.assertEqual(orange.storage_offset(), 280)
        self.assertIsNotNone(orange._base)
        self.assertEqual(orange._base.shape, flat.shape)
        self.assertTrue(torch.equal(orange._base, flat))
        # Explicit built-in mode still ignores the appended output.
        builtin_only = env.flatten_obs(result.obs, mode="nexto_packed")
        self.assertEqual(tuple(builtin_only.shape), (n, 2, 274))
        with self.assertRaises(ValueError):
            env.flatten_obs(player=2)

    def test_nexto_packed_append_state_shared_scope(self):
        n = 2
        obs_spec = {
            "outputs": [
                {"name": "q", "shape": {"rank": 2, "sizes": [2, 32]}},
                {"name": "kvp", "shape": {"rank": 2, "sizes": [2, 242]}},
                {"name": "state", "shape": {"rank": 2, "sizes": [2, 6]}},
            ],
            "sections": [
                {"kind": "scalar", "output_id": 0, "scope": "per_player"},
                {"kind": "scalar", "output_id": 1, "scope": "per_player"},
                {"kind": "scalar", "output_id": 2, "scope": "shared"},
            ],
        }
        env = RLTrainEnv("d", n, obs_profile="nexto_packed", obs_spec=obs_spec)
        # Metadata says shared via the spec section even though the fake's
        # state tensor still carries a seat axis.
        self.assertEqual(
            env.obs_scopes,
            {
                "q": rt.PER_PLAYER,
                "kvp": rt.PER_PLAYER,
                "state": rt.SHARED,
            },
        )
        self.assertEqual(env.obs_names, ["q", "kvp", "state"])


class _DuckProfile:
    """Duck-typed profile independent of python/rl_profile.py availability."""

    def __init__(self, table=None, rebuild=False, runtime=None):
        self.soccar_dir = "profile/soccar"
        self.count = 5
        self.ticks = 3
        self.obs_profile = "nexto"
        self.reward_profile = "zero"
        self.reset_profile = "none"
        self.action_profile = "discrete" if table is not None else "continuous"
        self.action_table = table
        self.collect_final_obs = True
        self.obs_spec = {"outputs": [], "sections": [], "general_history_words": 0}
        self.reward_spec = {"terms": [{"weight": 2.0}]}
        self.rollout_steps = 6
        self.updates = 3
        self.lr = 0.002
        self.gamma = 0.9
        self.rebuild_required = rebuild
        self._runtime = runtime or {}
        self.data_types = {"obs": "custom_obs_type"}

    def trainer_kwargs(self):
        return {
            "device_index": 2,
            "seed": 11,
            "obs_profile": self.obs_profile,
            "reward_profile": self.reward_profile,
            "reset_profile": self.reset_profile,
            "action_profile": self.action_profile,
            "action_table": self.action_table,
            "ticks": self.ticks,
            "collect_final_obs": self.collect_final_obs,
            "obs_spec": self.obs_spec,
            "reward_spec": self.reward_spec,
        }

    def train_stepper_kwargs(self, action_table=None):
        out = self.trainer_kwargs()
        if action_table is not None:
            out["action_table"] = action_table
        return out

    def runtime_kwargs(self):
        return dict(self._runtime)


class ProfileIntegrationTests(unittest.TestCase):
    def setUp(self):
        _FakeStepper.init_calls = []
        self.fake_module = types.ModuleType("rocketsim_cuda_ext")
        self.fake_module.TrainStepper = _FakeStepper
        patcher = mock.patch.dict(sys.modules, {"rocketsim_cuda_ext": self.fake_module})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.trainer = _load_trainer_module()

    def test_init_profile_with_explicit_overrides(self):
        profile = _DuckProfile()
        env = RLTrainEnv("override/dir", 2, seed=99, ticks=7, profile=profile)
        soccar, count, kwargs = _FakeStepper.init_calls[-1]
        self.assertEqual((soccar, count), ("override/dir", 2))
        self.assertEqual(kwargs["seed"], 99)
        self.assertEqual(kwargs["ticks"], 7)
        self.assertEqual(kwargs["device_index"], 2)
        self.assertEqual(kwargs["collect_final_obs"], True)
        self.assertEqual(kwargs["obs_profile"], "nexto")
        self.assertIs(kwargs["obs_spec"], profile.obs_spec)
        self.assertIs(kwargs["reward_spec"], profile.reward_spec)
        # profile-only call resolves required args from the profile
        env2 = RLTrainEnv.from_profile(profile)
        soccar2, count2, kwargs2 = _FakeStepper.init_calls[-1]
        self.assertEqual((soccar2, count2), ("profile/soccar", 5))
        self.assertEqual(kwargs2["seed"], 11)
        self.assertEqual(kwargs2["action_profile"], "continuous")
        self.assertIs(env2.obs_spec, profile.obs_spec)

    def test_from_profile_mapping_and_action_table_materialization(self):
        table = torch.zeros((4, 8), dtype=torch.float32)
        mapping = {
            "soccar_dir": "map/dir",
            "count": 3,
            "obs_profile": "nexto",
            "reward_profile": "zero",
            "reset_profile": "none",
            "action_profile": "discrete",
            "action_table": [[0.0] * 8 for _ in range(2)],
            "reward_spec": {"terms": []},
            "ticks": 2,
        }
        RLTrainEnv.from_profile(mapping)
        soccar, count, kwargs = _FakeStepper.init_calls[-1]
        self.assertEqual((soccar, count), ("map/dir", 3))
        self.assertEqual(kwargs["obs_profile"], "nexto")
        self.assertEqual(kwargs["reward_profile"], "zero")
        self.assertEqual(kwargs["action_profile"], "discrete")
        self.assertIsInstance(kwargs["action_table"], torch.Tensor)
        self.assertEqual(tuple(kwargs["action_table"].shape), (2, 8))
        self.assertEqual(kwargs["action_table"].dtype, torch.float32)
        self.assertEqual(kwargs["reward_spec"], {"terms": []})
        # CUDA/torch tensor tables are forwarded unchanged (identity).
        mapping2 = dict(mapping, action_table=table)
        RLTrainEnv.from_profile(mapping2)
        _, _, kwargs2 = _FakeStepper.init_calls[-1]
        self.assertIs(kwargs2["action_table"], table)
        # Other defaults still match the binding.
        self.assertEqual(kwargs2["ticks"], 2)
        self.assertEqual(kwargs2["max_episode_steps"], 900)

    def test_place_action_table_device_dtype_contiguity(self):
        place = rt._place_action_table
        cpu = torch.device("cpu")
        self.assertIsNone(place(None, cpu))
        listed = [[1.0] * 8, [0.0] * 8]
        self.assertIs(place(listed, None), listed)
        out = place(torch.zeros((8, 3), dtype=torch.float64).t(), cpu)
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(out.is_contiguous())
        ready = torch.zeros((2, 8), dtype=torch.float32)
        self.assertIs(place(ready, cpu), ready)

    def test_profile_action_table_goes_to_env_cuda_device(self):
        seen = []

        def fake_place(value, device):
            seen.append(device)
            return value

        mapping = {
            "soccar_dir": "map/dir", "count": 3, "device_index": 1,
            "action_profile": "discrete",
            "action_table": [[0.0] * 8 for _ in range(2)],
        }
        with mock.patch.object(rt, "_place_action_table", fake_place), \
                mock.patch.object(torch.cuda, "is_available", return_value=True):
            RLTrainEnv.from_profile(mapping)
        self.assertEqual(seen, [torch.device("cuda", 1)])

    def test_apply_profile_runtime_live_and_structural_rebuild(self):
        env = RLTrainEnv("d", 2)
        stepper = env.stepper
        profile = _DuckProfile(
            runtime={
                "reward_weights": [1.0, 2.0, 3.0],
                "reset_weights": [0.1, 0.2],
                "kickoff_weight": 0.8,
            }
        )
        info = env.apply_profile_runtime(profile)
        self.assertEqual(info["updated"], ["reward_weights", "reset_weights"])
        self.assertFalse(info["rebuilt"])
        self.assertEqual(info["reward_weights"]["weights"], [1.0, 2.0, 3.0])
        self.assertEqual(info["reset_weights"]["kickoff_weight"], 0.8)
        self.assertEqual(info["reset_weights"]["weights"][:2], [0.1, 0.2])
        # Explicit args override extracted runtime values.
        info2 = env.apply_profile_runtime(
            {"reward_weights": [9.0, 9.0, 9.0]}, reward_weights=[4.0, 5.0, 6.0]
        )
        self.assertEqual(info2["reward_weights"]["weights"], [4.0, 5.0, 6.0])
        self.assertEqual(info2["updated"], ["reward_weights"])
        # Structural change: raise clearly and make no stepper call.
        calls_before = len(stepper.calls)
        with self.assertRaises(ValueError) as ctx:
            env.apply_profile_runtime(
                {"reward_weights": [1.0, 1.0, 1.0], "rebuild_required": True}
            )
        self.assertIn("rebuild", str(ctx.exception).lower())
        self.assertEqual(len(stepper.calls), calls_before)
        struct_profile = _DuckProfile(rebuild=True)
        with self.assertRaises(ValueError):
            env.apply_profile_runtime(struct_profile)

    def test_cli_profile_defaults_overrides_dump_and_factory(self):
        saved = []
        fake_rl_profile = types.ModuleType("python.rl_profile")
        fake_rl_profile.load_profile = lambda path: _DuckProfile()
        fake_rl_profile.save_profile_json = lambda profile, path: saved.append((profile, path))
        with mock.patch.dict(sys.modules, {"python.rl_profile": fake_rl_profile}):
            with tempfile.TemporaryDirectory() as tmp:
                dump = str(Path(tmp) / "effective.json")
                args = self.trainer.parse_args(
                    ["--profile", "p.json", "--count", "7", "--lr", "0.5",
                     "--profile-dump-json", dump]
                )
                self.assertEqual(args.count, 7)  # explicit CLI wins
                self.assertEqual(args.lr, 0.5)
                self.assertEqual(args.rollout_steps, 6)  # profile default
                self.assertEqual(args.updates, 3)
                self.assertEqual(args.gamma, 0.9)
                self.assertEqual(args.obs_profile, "nexto")
                self.assertEqual(len(saved), 1)
                self.assertEqual(saved[0][1], dump)
        defaults = self.trainer.profile_to_cli_defaults(_DuckProfile())
        self.assertEqual(defaults["rollout_steps"], 6)
        # Policy factory: direct callable architecture and import path spec.
        args.hidden = 8
        calls = []
        def make_policy(obs_dim, hidden, data_types=None, **kwargs):
            calls.append((obs_dim, hidden, data_types, kwargs))
            return self.trainer.ActorCritic(obs_dim, hidden=hidden)
        profile = _DuckProfile()
        profile.architecture = {"factory": make_policy, "kwargs": {"hidden": 8}}
        model = self.trainer.build_policy(profile, args, 81, torch.device("cpu"))
        self.assertIsInstance(model, self.trainer.ActorCritic)
        self.assertEqual(calls[0][0], 81)
        self.assertEqual(calls[0][1], 8)
        self.assertEqual(calls[0][2], {"obs": "custom_obs_type"})
        spec_profile = types.SimpleNamespace(
            architecture={"type": "tools.train_nexto_rl.ActorCritic",
                          "kwargs": {"hidden": 8}}
        )
        model2 = self.trainer.build_policy(spec_profile, args, 81, torch.device("cpu"))
        self.assertEqual(type(model2).__name__, "ActorCritic")
        self.assertEqual(model2.hidden_dim() if hasattr(model2, "hidden_dim") else model2.actor[0].out_features, 8)
        # Absent architecture keeps default MLP.
        default_model = self.trainer.build_policy(None, args, 81, torch.device("cpu"))
        self.assertIsInstance(default_model, self.trainer.ActorCritic)
        # Hooks resolve callable/string specs.
        profile.obs_adapter = lambda x: x
        hooks = self.trainer.resolve_profile_hooks(profile)
        self.assertIs(hooks["obs_adapter"], profile.obs_adapter)

    def test_train_builds_env_from_profile_and_applies_runtime(self):
        built = {}
        class MockEnv(_FakeCpuEnv):
            def __init__(self, *args, **kwargs):
                super().__init__(n_envs=2, collect_final_obs=True)
                built["env_args"] = (args, kwargs)
                built["runtime"] = []
                self.ticks = 8
                self.obs_shapes = {"raw_flat": [2, 2, 81]}
                self.rewards = self._rewards
            def pop_stats(self):
                return {"steps": 1}
            def apply_profile_runtime(self, profile):
                built["runtime"].append(profile)
                return {"updated": ["reward_weights"]}
        profile = _DuckProfile(runtime={"reward_weights": [1.0, 2.0, 3.0]})
        args = self.trainer.parse_args(["--count", "2", "--updates", "1", "--rollout-steps", "1",
                                        "--minibatch-size", "2", "--epochs", "1",
                                        "--hidden", "8"])
        args._profile_obj = profile
        with mock.patch.object(self.trainer.RLTrainEnv, "from_profile",
                               side_effect=lambda prof, **kw: MockEnv(**kw)) as fp, \
             mock.patch.object(self.trainer.torch.cuda, "is_available", return_value=True), \
             mock.patch.object(self.trainer.torch.cuda, "synchronize"), \
             mock.patch.object(self.trainer.torch.cuda, "manual_seed_all"), \
             mock.patch.object(self.trainer, "build_policy",
                               side_effect=lambda prof, a, obs_dim, dev, **kw: self.trainer.ActorCritic(obs_dim, hidden=8)), \
             mock.patch.object(self.trainer.torch, "optim",
                               new=types.SimpleNamespace(Adam=lambda *a, **k: object())), \
             mock.patch.object(self.trainer, "collect_rollout"), \
             mock.patch.object(self.trainer, "ppo_update", return_value=(0.0, 0.0, 0.0)), \
             mock.patch.object(self.trainer, "allocate_buffers",
                               side_effect=lambda n, rs, od, dev, **kw: self.trainer.RolloutBuffers(
                                   obs=torch.zeros(rs, n, 2, od), raw_actions=torch.zeros(rs, n, 2, 8),
                                   logp=torch.zeros(rs, n, 2), values=torch.zeros(rs, n, 2),
                                   rewards=torch.zeros(rs, n, 2), next_values=torch.zeros(rs, n, 2),
                                   terminated=torch.zeros(rs, n, dtype=torch.uint8),
                                   truncated=torch.zeros(rs, n, dtype=torch.uint8))):
            self.trainer.train(args)
        self.assertEqual(len(fp.call_args_list), 1)
        self.assertIs(fp.call_args_list[0].args[0], profile)
        self.assertEqual(fp.call_args_list[0].kwargs["count"], 2)
        self.assertEqual(built["runtime"], [profile])


class _FakeCpuEnv:
    """Duck-typed CPU env for exercising the example trainer's rollout/update."""

    def __init__(self, n_envs=2, collect_final_obs=True):
        self.count = n_envs
        self.collect_final_obs = collect_final_obs
        self.obs_profile = "raw_flat"
        self._obs = {"raw_flat": torch.zeros((n_envs, 2, 81), dtype=torch.float32)}
        self._terminal_obs = {"raw_flat": torch.zeros((n_envs, 2, 81), dtype=torch.float32)}
        self._rewards = torch.zeros((n_envs, 2), dtype=torch.float32)
        self._terminated = torch.zeros((n_envs,), dtype=torch.uint8)
        self._truncated = torch.zeros((n_envs,), dtype=torch.uint8)
        self._done = torch.zeros((n_envs,), dtype=torch.uint8)
        self.steps = 0

    @property
    def obs(self):
        return self._obs

    @property
    def terminal_obs(self):
        return self._terminal_obs

    def flatten_obs(self, obs=None, mode=None, player=None):
        if obs is None:
            obs = self._obs
        return flatten_obs(obs, mode="raw_flat", player=player)

    def step(self, actions):
        self.steps += 1
        n = self.count
        assert tuple(actions.shape) == (n, 2, 8)
        assert actions.dtype == torch.float32
        assert actions.is_contiguous()
        assert torch.isfinite(actions).all()
        assert float(actions.abs().max()) <= 1.0 + 1e-6
        with torch.no_grad():
            self._terminal_obs["raw_flat"].copy_(self._obs["raw_flat"])
            # Deterministic fake dynamics driven by the action.
            delta = actions.mean(dim=-1, keepdim=True) * 0.01  # [N, 2, 1]
            self._obs["raw_flat"].add_(delta)
            # Per-seat team reward: shared shaping plus zero-sum goal signal.
            a_seat = actions.square().mean(dim=-1)  # [N, 2]
            self._rewards[:, 0] = -a_seat[:, 0] + 1.0
            self._rewards[:, 1] = -a_seat[:, 1] - 1.0
            term = torch.zeros(n, dtype=torch.uint8)
            trunc = torch.zeros(n, dtype=torch.uint8)
            if self.steps % 2 == 0:
                trunc[0] = 1
            if self.steps % 3 == 0:
                term[min(1, n - 1)] = 1
            both = (term == 1) & (trunc == 1)
            trunc[both] = 0
            self._terminated.copy_(term)
            self._truncated.copy_(trunc)
            self._done.copy_(torch.maximum(term, trunc))
        return StepResult(
            obs=self._obs,
            rewards=self._rewards,
            terminated=self._terminated,
            truncated=self._truncated,
            done=self._done,
        )


def _load_trainer_module():
    path = _REPO_ROOT / "tools" / "train_nexto_rl.py"
    spec = importlib.util.spec_from_file_location("train_nexto_rl_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TrainerCpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trainer = _load_trainer_module()

    def test_parse_args_smoke_shrinks_defaults(self):
        args = self.trainer.parse_args(["--smoke"])
        self.assertTrue(args.smoke)
        self.assertLessEqual(args.updates, 2)
        self.assertLessEqual(args.count, 8)
        self.assertLessEqual(args.rollout_steps, 8)
        self.assertLessEqual(args.max_episode_steps, 4)
        self.assertLessEqual(args.max_steps_since_touch, 3)
        self.assertTrue(args.collect_final_obs)
        self.assertEqual(args.obs_profile, "raw_flat")
        self.assertEqual(args.reward_profile, "nexto")
        args2 = self.trainer.parse_args(["--smoke", "--no-collect-final-obs", "--obs-profile", "nexto"])
        self.assertFalse(args2.collect_final_obs)
        self.assertEqual(args2.obs_profile, "nexto")

    def test_squashed_log_prob_matches_tanh_change_of_variables(self):
        torch.manual_seed(0)
        dist = torch.distributions.Normal(torch.zeros(4, 8), torch.ones(4, 8))
        raw = torch.randn(4, 8)
        got = self.trainer.squashed_log_prob(dist, raw)
        self.assertEqual(tuple(got.shape), (4,))
        u = torch.tanh(raw)
        expected = (dist.log_prob(raw) - torch.log(1.0 - u * u + 1e-6)).sum(dim=-1)
        torch.testing.assert_close(got, expected)
        # u = tanh(raw) with raw ~ N(0, 1) has density
        # p_U(u) = N(atanh(u); 0, 1) / (1 - u^2), which integrates to 1.
        torch.manual_seed(1)
        u = torch.linspace(-0.999, 0.999, 20001, dtype=torch.float64).unsqueeze(-1)
        raw = torch.atanh(u)
        unit = torch.distributions.Normal(torch.zeros_like(raw), torch.ones_like(raw))
        # squashed_log_prob is log p_U(u) = log p_raw(atanh(u)) - log(1 - u^2).
        density = torch.exp(self.trainer.squashed_log_prob(unit, raw))
        integral = torch.trapz(density, u.squeeze(-1))
        self.assertAlmostEqual(float(integral), 1.0, delta=0.01)

    def test_collect_rollout_and_ppo_update_on_cpu_with_fake_env(self):
        mod = self.trainer
        for collect_final_obs in (True, False):
            torch.manual_seed(0)
            env = _FakeCpuEnv(n_envs=2, collect_final_obs=collect_final_obs)
            model = mod.ActorCritic(obs_dim=81, hidden=16)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
            buf = mod.allocate_buffers(env.count, 3, 81, torch.device("cpu"))
            args = types.SimpleNamespace(
                rollout_steps=3,
                epochs=2,
                minibatch_size=4,
                gamma=0.99,
                lam=0.95,
                clip_eps=0.2,
                vf_coef=0.5,
                ent_coef=0.01,
                grad_clip=0.5,
                collect_final_obs=collect_final_obs,
            )
            mod.collect_rollout(env, model, buf, args)
            self.assertEqual(tuple(buf.obs.shape), (3, 2, 2, 81))
            self.assertEqual(tuple(buf.raw_actions.shape), (3, 2, 2, 8))
            self.assertEqual(tuple(buf.values.shape), (3, 2, 2))
            self.assertEqual(tuple(buf.rewards.shape), (3, 2, 2))
            self.assertEqual(tuple(buf.next_values.shape), (3, 2, 2))
            self.assertEqual(tuple(buf.terminated.shape), (3, 2))
            self.assertEqual(buf.terminated.dtype, torch.uint8)
            self.assertEqual(buf.truncated.dtype, torch.uint8)
            # The fake env ends episodes of both kinds inside the rollout.
            self.assertGreater(int(buf.terminated.sum()), 0)
            self.assertGreater(int(buf.truncated.sum()), 0)
            self.assertEqual(int(buf.terminated[1, 0]) + int(buf.truncated[1, 0]), 1)
            # With terminal obs disabled, bootstrap for truncated rows falls
            # back to V(post-reset obs); with it enabled it differs where the
            # fake terminal obs differs from the post-reset obs.
            if collect_final_obs:
                self.assertTrue(torch.isfinite(buf.next_values).all())
            before = [p.detach().clone() for p in model.parameters()]
            pg, vf, ent = mod.ppo_update(model, optimizer, buf, args)
            for value in (pg, vf, ent):
                self.assertTrue(math.isfinite(value))
            changed = any(
                not torch.equal(a, b.detach()) for a, b in zip(before, model.parameters())
            )
            self.assertTrue(changed)

    def test_collect_rollout_uses_terminal_obs_bootstrap_for_truncated(self):
        mod = self.trainer
        args = types.SimpleNamespace(
            rollout_steps=3,
            epochs=1,
            minibatch_size=4,
            gamma=0.99,
            lam=0.95,
            clip_eps=0.2,
            vf_coef=0.5,
            ent_coef=0.01,
            grad_clip=0.5,
            collect_final_obs=True,
        )

        class ProbeModel(mod.ActorCritic):
            def value(self, obs_flat):
                # V(obs) = 10 * first feature, so pre-reset terminal obs and
                # post-reset obs give distinguishable bootstrap values.
                return obs_flat[:, 0] * 10.0

        def run(collect_final_obs):
            torch.manual_seed(3)
            env = _FakeCpuEnv(n_envs=2, collect_final_obs=collect_final_obs)
            pre, post = [], []
            orig_step = env.step

            def recording_step(actions):
                pre.append(env._obs["raw_flat"][:, :, 0].clone())
                out = orig_step(actions)
                post.append(env._obs["raw_flat"][:, :, 0].clone())
                return out

            env.step = recording_step
            model = ProbeModel(obs_dim=81, hidden=8).eval()
            buf = mod.allocate_buffers(env.count, 3, 81, torch.device("cpu"))
            run_args = types.SimpleNamespace(**vars(args))
            run_args.collect_final_obs = collect_final_obs
            mod.collect_rollout(env, model, buf, run_args)
            return buf, torch.stack(pre), torch.stack(post)

        buf_true, pre, post = run(True)
        buf_false, _, _ = run(False)
        trunc = buf_true.truncated.bool()
        term = buf_true.terminated.bool()
        self.assertGreater(int(trunc.sum()), 0)
        self.assertGreater(int(term.sum()), 0)
        expected_pre = pre * 10.0
        expected_post = post * 10.0
        # With collect_final_obs, truncated rows bootstrap from V(terminal_obs)
        # == 10 * pre-step obs, NOT from the post-reset observation.
        torch.testing.assert_close(buf_true.next_values[trunc], expected_pre[trunc])
        self.assertFalse(torch.allclose(buf_true.next_values[trunc], expected_post[trunc]))
        # Without collect_final_obs, truncated rows fall back to V(post-reset obs).
        torch.testing.assert_close(buf_false.next_values[trunc], expected_post[trunc])
        # Terminated rows are never replaced in either run (V(post-step obs)),
        # and compute_gae ignores them anyway.
        torch.testing.assert_close(buf_true.next_values[term], expected_post[term])
        torch.testing.assert_close(buf_false.next_values[term], expected_post[term])
        # Non-done rows use V(post-step obs) in both runs.
        live = ~(trunc | term)
        self.assertGreater(int(live.sum()), 0)
        torch.testing.assert_close(buf_true.next_values[live], expected_post[live])
        torch.testing.assert_close(buf_false.next_values[live], expected_post[live])

    def test_parse_args_validation(self):
        with self.assertRaises(SystemExit):
            self.trainer.validate_args(
                self.trainer.parse_args(["--count", "0"])
            )



class _StructuredCpuEnv:
    """CPU env with a shared ``ball [N, 6]`` and per-player ``tokens [N, 2, 3, 4]``."""

    def __init__(self, n_envs=2, discrete_rows=None, collect_final_obs=True):
        self.count = n_envs
        self.collect_final_obs = collect_final_obs
        self.obs_profile = "raw_flat"
        self.obs_names = ["ball", "tokens"]
        self.obs_shapes = {"ball": [n_envs, 6], "tokens": [n_envs, 2, 3, 4]}
        self.obs_scopes = {"ball": rt.SHARED, "tokens": rt.PER_PLAYER}
        self.num_players = 2
        self.rows = discrete_rows
        self.action_profile = "discrete" if discrete_rows else "continuous"
        self.action_shape = (discrete_rows,) if discrete_rows else (8,)
        self._obs = {"ball": torch.zeros(n_envs, 6),
                     "tokens": torch.zeros(n_envs, 2, 3, 4)}
        self._terminal_obs = {k: v.clone() for k, v in self._obs.items()}
        self._rewards = torch.zeros(n_envs, 2)
        self._terminated = torch.zeros(n_envs, dtype=torch.uint8)
        self._truncated = torch.zeros(n_envs, dtype=torch.uint8)
        self._done = torch.zeros(n_envs, dtype=torch.uint8)
        self.steps = 0
        self.actions = []

    @property
    def obs(self):
        return self._obs

    @property
    def terminal_obs(self):
        return self._terminal_obs

    def flatten_obs(self, obs=None, mode=None, player=None):
        obs = self._obs if obs is None else obs
        return rt.flatten_obs_generic(obs, self.obs_scopes, self.obs_names)

    def step(self, actions):
        n = self.count
        self.steps += 1
        self.actions.append(actions.clone())
        assert actions.is_contiguous()
        if self.rows:
            assert actions.dtype == torch.int64 and tuple(actions.shape) == (n, 2)
            assert int(actions.min()) >= 0 and int(actions.max()) < self.rows
            seat = actions.float() / self.rows
        else:
            assert actions.dtype == torch.float32 and tuple(actions.shape) == (n, 2, 8)
            seat = actions.mean(dim=-1)
        for key, value in self._obs.items():
            self._terminal_obs[key].copy_(value)
        self._obs["tokens"].add_(seat[:, :, None, None] * 0.01)
        self._obs["ball"].add_(seat.mean(dim=1, keepdim=True) * 0.02)
        self._rewards[:, 0] = 1.0 - seat[:, 0]
        self._rewards[:, 1] = -1.0 - seat[:, 1]
        term = torch.zeros(n, dtype=torch.uint8)
        trunc = torch.zeros(n, dtype=torch.uint8)
        if self.steps % 2 == 0:
            trunc[0] = 1
        if self.steps % 3 == 0:
            term[min(1, n - 1)] = 1
        trunc[(term == 1) & (trunc == 1)] = 0
        self._terminated.copy_(term)
        self._truncated.copy_(trunc)
        self._done.copy_(torch.maximum(term, trunc))
        return StepResult(obs=self._obs, rewards=self._rewards,
                          terminated=self._terminated, truncated=self._truncated,
                          done=self._done)


class _DictPolicy(torch.nn.Module):
    accepts_dict_obs = True

    def __init__(self, obs_shapes, action_shape, discrete=False):
        super().__init__()
        self.obs_shapes = obs_shapes
        self.discrete = discrete
        self.rows_seen = []
        self.body = torch.nn.Linear(6 + 12, 16)
        self.pi = torch.nn.Linear(16, action_shape[0])
        self.v = torch.nn.Linear(16, 1)
        if not discrete:
            self.log_std = torch.nn.Parameter(torch.zeros(action_shape[0]))

    def _hidden(self, obs):
        assert isinstance(obs, dict)
        self.rows_seen.append({k: tuple(v.shape) for k, v in obs.items()})
        tokens = obs["tokens"].reshape(obs["tokens"].shape[0], -1)
        return torch.tanh(self.body(torch.cat([obs["ball"], tokens], dim=-1)))

    def distribution(self, obs):
        out = self.pi(self._hidden(obs))
        if self.discrete:
            return torch.distributions.Categorical(logits=out)
        return torch.distributions.Normal(out, self.log_std.exp().expand_as(out))

    def value(self, obs):
        return self.v(self._hidden(obs)).squeeze(-1)


def _ppo_args(steps=3):
    return types.SimpleNamespace(rollout_steps=steps, epochs=2, minibatch_size=4,
                                 gamma=0.99, lam=0.95, clip_eps=0.2, vf_coef=0.5,
                                 ent_coef=0.01, grad_clip=0.5, collect_final_obs=True)


class StructuredObsTests(unittest.TestCase):
    def test_generic_flatten_matches_nexto_and_repeats_shared(self):
        q = torch.randn(3, 2, 32)
        kv = torch.randn(3, 2, 37, 24)
        scopes = {"q": rt.PER_PLAYER, "kv": rt.PER_PLAYER}
        generic = rt.flatten_obs_generic({"q": q, "kv": kv}, scopes, ["q", "kv"])
        torch.testing.assert_close(generic, flatten_obs({"q": q, "kv": kv}, mode="nexto"))
        ball = torch.randn(3, 6)
        tokens = torch.randn(3, 2, 3, 4)
        mixed = {"ball": ball, "tokens": tokens}
        mixed_scopes = {"ball": rt.SHARED, "tokens": rt.PER_PLAYER}
        flat = rt.flatten_obs_generic(mixed, mixed_scopes, ["ball", "tokens"])
        self.assertEqual(tuple(flat.shape), (3, 2, 18))
        torch.testing.assert_close(flat[:, 0, :6], ball)
        torch.testing.assert_close(flat[:, 1, :6], ball)
        rows = rt.seat_batch_obs(mixed, mixed_scopes)
        self.assertEqual(tuple(rows["ball"].shape), (6, 6))
        self.assertEqual(tuple(rows["tokens"].shape), (6, 3, 4))
        torch.testing.assert_close(rows["tokens"][3], tokens[1, 1])
        torch.testing.assert_close(rows["ball"][3], ball[1])
        with self.assertRaises(ValueError):
            rt.seat_major(torch.zeros(3, 5), rt.PER_PLAYER)

    def test_generic_helpers_handle_packed_dict_and_appended_state(self):
        torch.manual_seed(23)
        n = 3
        q = torch.randn(n, 2, 32)
        kvp = torch.randn(n, 2, 242)
        state = torch.randn(n, 2, 7)
        per_player = {"q": rt.PER_PLAYER, "kvp": rt.PER_PLAYER, "state": rt.PER_PLAYER}
        obs = {"q": q, "kvp": kvp, "state": state}
        builtin = flatten_obs({"q": q, "kvp": kvp}, mode="nexto_packed")
        # Generic flatten over the packed outputs alone equals flatten_obs.
        generic = rt.flatten_obs_generic(
            {"q": q, "kvp": kvp},
            {"q": rt.PER_PLAYER, "kvp": rt.PER_PLAYER},
            ["q", "kvp"],
        )
        self.assertEqual(tuple(generic.shape), (n, 2, 274))
        self.assertTrue(torch.equal(generic, builtin))
        # Appended per-player state is concatenated after q + kvp in order.
        with_state = rt.flatten_obs_generic(obs, per_player, ["q", "kvp", "state"])
        self.assertEqual(tuple(with_state.shape), (n, 2, 281))
        self.assertTrue(
            torch.equal(with_state, torch.cat([q, kvp, state], dim=-1))
        )
        self.assertTrue(torch.equal(with_state[..., :274], builtin))
        self.assertTrue(torch.equal(with_state[..., 274:], state))
        # obs_names order controls the layout, not dict insertion order.
        reordered = rt.flatten_obs_generic(
            obs, per_player, ["state", "kvp", "q"]
        )
        self.assertTrue(
            torch.equal(reordered, torch.cat([state, kvp, q], dim=-1))
        )
        # seat_batch_obs folds each packed output independently to [N*P, ...].
        rows = rt.seat_batch_obs(obs, per_player)
        self.assertEqual(tuple(rows["q"].shape), (n * 2, 32))
        self.assertEqual(tuple(rows["kvp"].shape), (n * 2, 242))
        self.assertEqual(tuple(rows["state"].shape), (n * 2, 7))
        self.assertTrue(torch.equal(rows["q"][3], q[1, 1]))
        self.assertTrue(torch.equal(rows["kvp"][3], kvp[1, 1]))
        self.assertTrue(torch.equal(rows["state"][3], state[1, 1]))
        self.assertTrue(
            torch.equal(
                torch.cat([rows["q"], rows["kvp"]], dim=-1),
                builtin.reshape(n * 2, 274),
            )
        )
        # Shared appended output is repeated per seat by both helpers.
        shared_state = torch.randn(n, 5)
        shared_scopes = {
            "q": rt.PER_PLAYER,
            "kvp": rt.PER_PLAYER,
            "state": rt.SHARED,
        }
        shared_obs = {"q": q, "kvp": kvp, "state": shared_state}
        shared_flat = rt.flatten_obs_generic(
            shared_obs, shared_scopes, ["q", "kvp", "state"]
        )
        self.assertEqual(tuple(shared_flat.shape), (n, 2, 279))
        self.assertTrue(torch.equal(shared_flat[:, 0, :274], builtin[:, 0]))
        self.assertTrue(torch.equal(shared_flat[:, 1, :274], builtin[:, 1]))
        self.assertTrue(torch.equal(shared_flat[:, 0, 274:], shared_state))
        self.assertTrue(torch.equal(shared_flat[:, 1, 274:], shared_state))
        shared_rows = rt.seat_batch_obs(shared_obs, shared_scopes)
        self.assertEqual(tuple(shared_rows["state"].shape), (n * 2, 5))
        self.assertTrue(torch.equal(shared_rows["state"][3], shared_state[1]))
        self.assertTrue(torch.equal(shared_rows["q"][3], q[1, 1]))
        self.assertTrue(torch.equal(shared_rows["kvp"][3], kvp[1, 1]))
        # Built-in packed outputs are all per-player from shape metadata.
        scopes = rt.obs_output_scopes(
            ["q", "kvp", "state"],
            {
                "q": [n, 2, 32],
                "kvp": [n, 2, 242],
                "state": [n, 2, 7],
            },
        )
        self.assertEqual(
            scopes,
            {"q": rt.PER_PLAYER, "kvp": rt.PER_PLAYER, "state": rt.PER_PLAYER},
        )

    def test_scopes_come_from_spec_sections_not_shapes(self):
        spec = {
            "outputs": [{"name": "pair", "shape": {"rank": 1, "sizes": [2]}},
                        {"name": "seat", "shape": {"rank": 2, "sizes": [2, 5]}}],
            "sections": [{"kind": "scalar", "output_id": 0, "scope": "shared"},
                         {"kind": "scalar", "output_id": 1, "scope": "per_player"}],
        }
        shapes = {"pair": [4, 2], "seat": [4, 2, 5]}
        scopes = rt.obs_output_scopes(["pair", "seat"], shapes, spec)
        self.assertEqual(scopes, {"pair": rt.SHARED, "seat": rt.PER_PLAYER})
        builtin = rt.obs_output_scopes(["raw_flat"], {"raw_flat": [4, 2, 81]})
        self.assertEqual(builtin, {"raw_flat": rt.PER_PLAYER})

    def test_dict_native_policy_rollout_and_update(self):
        mod = _load_trainer_module()
        for rows in (None, 5):
            torch.manual_seed(1)
            env = _StructuredCpuEnv(discrete_rows=rows)
            space = mod.env_action_space(env)
            shapes = {k: tuple(v) for k, v in env.obs_shapes.items()}
            model = _DictPolicy(shapes, space.shape, discrete=space.discrete)
            buf = mod.allocate_buffers(env.count, 3, shapes, torch.device("cpu"),
                                       seats=2, action_space=space,
                                       obs_scopes=env.obs_scopes)
            self.assertEqual(tuple(buf.obs["ball"].shape), (3, 2, 6))
            self.assertEqual(tuple(buf.obs["tokens"].shape), (3, 2, 2, 3, 4))
            args = _ppo_args()
            mod.collect_rollout(env, model, buf, args)
            self.assertEqual(model.rows_seen[0], {"ball": (4, 6), "tokens": (4, 3, 4)})
            if rows:
                self.assertEqual(buf.raw_actions.dtype, torch.int64)
                self.assertEqual(tuple(buf.raw_actions.shape), (3, 2, 2))
            else:
                self.assertEqual(tuple(buf.raw_actions.shape), (3, 2, 2, 8))
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
            before = [p.detach().clone() for p in model.parameters()]
            losses = mod.ppo_update(model, optimizer, buf, args)
            self.assertTrue(all(math.isfinite(v) for v in losses))
            self.assertTrue(any(not torch.equal(a, b.detach())
                                for a, b in zip(before, model.parameters())))
            self.assertIn({"ball": (4, 6), "tokens": (4, 3, 4)}, model.rows_seen)

    def test_discrete_flat_policy_and_action_sampler_hook(self):
        mod = _load_trainer_module()
        env = _StructuredCpuEnv(discrete_rows=7)
        space = mod.env_action_space(env)
        self.assertEqual(space, mod.ActionSpace(True, (7,)))
        model = mod.ActorCritic(18, action_dim=7, hidden=8, discrete=True)
        buf = mod.allocate_buffers(env.count, 3, 18, torch.device("cpu"),
                                   action_space=space, obs_scopes=env.obs_scopes)
        args = _ppo_args()
        args.action_sampler = lambda dist: torch.full(dist.logits.shape[:-1], 6,
                                                      dtype=torch.int64)
        mod.collect_rollout(env, model, buf, args)
        self.assertTrue(all(bool((a == 6).all()) for a in env.actions))
        self.assertTrue(bool((buf.raw_actions == 6).all()))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
        self.assertTrue(all(math.isfinite(v)
                            for v in mod.ppo_update(model, optimizer, buf, args)))

    def test_build_policy_uses_canonical_profile_contract(self):
        mod = _load_trainer_module()
        rp = importlib.import_module("python.rl_profile")
        seen = {}

        def factory(obs_shapes, action_shape, obs_dim, action_spec, discrete):
            seen.update(obs_shapes=obs_shapes, action_shape=action_shape,
                        obs_dim=obs_dim, action_spec=action_spec)
            return mod.ActorCritic(obs_dim, action_dim=action_shape[0],
                                   hidden=8, discrete=discrete)

        args = types.SimpleNamespace(hidden=8)
        space = mod.ActionSpace(True, (5,))
        shapes = {"q": (2, 2, 32)}
        profile = rp.TrainingProfile(architecture={"type": factory})
        model = mod.build_policy(profile, args, 32, torch.device("cpu"),
                                 obs_shapes=shapes, action_space=space)
        self.assertTrue(model.discrete)
        self.assertEqual(seen["obs_shapes"], shapes)
        self.assertEqual(seen["action_shape"], (5,))
        self.assertEqual(seen["obs_dim"], 32)
        self.assertEqual(seen["action_spec"]["kind"], "discrete")
        fixed = rp.TrainingProfile(architecture={
            "type": "tools.train_nexto_rl:CONTROL_CHANNELS", "factory": False})
        self.assertEqual(mod.build_policy(fixed, args, 4, torch.device("cpu")),
                         mod.CONTROL_CHANNELS)
        clash = rp.TrainingProfile(architecture={"type": factory},
                                   policy={"type": mod.ActorCritic})
        with self.assertRaises(rp.ProfileValidationError):
            mod.build_policy(clash, args, 4, torch.device("cpu"))
        plain = mod.build_policy(rp.TrainingProfile(), args, 4, torch.device("cpu"),
                                 action_space=space)
        self.assertIsInstance(plain, mod.ActorCritic)
        self.assertTrue(plain.discrete)

if __name__ == "__main__":
    unittest.main(verbosity=2)
