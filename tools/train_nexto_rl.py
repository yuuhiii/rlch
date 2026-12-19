"""Example PPO trainer skeleton built on the TrainStepper Python wrapper.

This is a minimal, runnable integration example (not a tuned Nexto training
recipe). It demonstrates:

* :class:`python.rl_trainer.RLTrainEnv` with ``rocketsim_cuda_ext`` imported
  lazily and constructor arguments forwarded to ``TrainStepper``.
* Wrapper extras: optional custom ``obs_spec``/``reward_spec``/``reset_spec``/
  ``action_spec`` dicts or ``to_dict()`` objects are forwarded at construction;
  ``reset()``/``set_state()`` refresh ``obs`` immediately; live reset sampling
  weights are changed via ``env.set_reset_weights(...)`` and read via
  ``env.reset_weights()``; discrete action inputs may be contiguous int32 or
  int64 CUDA ``[N, 2]`` (this example uses continuous float32 ``[N, 2, 8]``).
* Observation shapes: ``raw_flat`` is ``[N, 2, 81]``; ``nexto`` is
  ``q [N, 2, 32]`` + ``kv [N, 2, 37, 24]``. ``env.flatten_obs`` turns them into
  ``[N, 2, F]`` (``F = 81`` or ``920``; the nexto cat allocates one buffer on
  GPU, raw_flat is a view). Both seats are flattened to ``[2N, F]`` for one
  MLP; seat 0 is blue, seat 1 is orange.
* Continuous action decoding: the policy emits a tanh-squashed diagonal
  Gaussian sample, so controls are contiguous float32 CUDA ``[N, 2, 8]`` in
  ``[-1, 1]`` with channel order ``[throttle, steer, pitch, yaw, roll, jump,
  boost, handbrake]``. Inside ``env.decode_controls``, channels 5..7 (jump,
  boost, handbrake) are boolean thresholds ``> 0.5``; no sigmoid is applied
  here. With ``tanh(raw)``, a button is pressed iff ``raw > atanh(0.5)``;
  use an explicit sigmoid/Bernoulli head if you need a 50% duty cycle.
* Auto-reset terminal handling with no absorbing timeouts: ``terminated``
  (goal) has zero bootstrap; ``truncated`` (time limit without goal) still
  bootstraps from ``next_values``; ``done`` cuts GAE propagation across the
  reset boundary. With ``collect_final_obs=True`` the truncated bootstrap uses
  ``V(env.terminal_obs)`` (pre-reset terminal observation). For ``nexto`` the
  history features in ``terminal_obs`` (e.g. ``prev_action``) reflect the
  pre-finalize state and lag the terminal step; ``raw_flat`` is exact.
* PPO clipped surrogate over D=8 continuous actions with a learned diagonal
  Gaussian standard deviation (tanh-squash log-prob correction) and an MSE
  value loss.

Run a tiny two-update smoke (needs a CUDA GPU and the built extension)::

    python tools/train_nexto_rl.py --soccar collision_meshes/soccar --smoke
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

_REPO_ROOT = Path(__file__).resolve().parents[1]
_REPO = str(_REPO_ROOT)
if _REPO in sys.path:
    sys.path.remove(_REPO)
sys.path.insert(0, _REPO)

from python.rl_trainer import (  # noqa: E402
    RLTrainEnv,
    StepResult,
    compute_gae,
    loss_mask,
    team_reward,
)

ACTION_WIDTH = 8
CONTROL_CHANNELS = ("throttle", "steer", "pitch", "yaw", "roll", "jump", "boost", "handbrake")
BUTTON_CHANNELS = ("jump", "boost", "handbrake")
BUTTON_THRESHOLD = 0.5


# ---------------------------------------------------------------------------
# Policy / value network
# ---------------------------------------------------------------------------


class ActorCritic(nn.Module):
    """Small MLP actor-critic for flat ``[B, F]`` observations.

    The actor outputs a Gaussian mean over the 8 pre-tanh action components;
    samples are squashed with ``tanh`` into continuous controls in ``[-1, 1]``.
    The critic outputs one scalar value per observation row.
    """

    def __init__(self, obs_dim: int, action_dim: int = ACTION_WIDTH, hidden: int = 128):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, action_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.5))

    def distribution(self, obs_flat: torch.Tensor) -> Normal:
        mean = self.actor(obs_flat)
        std = self.log_std.clamp(-5.0, 2.0).exp().expand_as(mean)
        return Normal(mean, std)

    def value(self, obs_flat: torch.Tensor) -> torch.Tensor:
        return self.critic(obs_flat).squeeze(-1)


def squashed_log_prob(dist: Normal, raw_action: torch.Tensor) -> torch.Tensor:
    """Log N(raw) minus the tanh-squash Jacobian, summed over action dims.

    With ``u = tanh(raw)``, ``log p(u) = log p(raw) - sum log(1 - tanh(raw)^2)``.
    Returns shape ``raw_action.shape[:-1]``.
    """
    u = torch.tanh(raw_action)
    jacobian = torch.log(1.0 - u * u + 1e-6)
    return (dist.log_prob(raw_action) - jacobian).sum(dim=-1)


# ---------------------------------------------------------------------------
# Rollout buffers and collect/update functions
# ---------------------------------------------------------------------------


@dataclass
class RolloutBuffers:
    """Dense ``[T, N, ...]`` rollout storage; flags stay uint8 until GAE."""

    obs: torch.Tensor           # [T, N, 2, F] float32
    raw_actions: torch.Tensor   # [T, N, 2, 8] float32 pre-tanh samples
    logp: torch.Tensor          # [T, N, 2] float32 squashed log-prob
    values: torch.Tensor        # [T, N, 2] float32 V(s_t)
    rewards: torch.Tensor       # [T, N, 2] float32 per-seat team reward
    next_values: torch.Tensor   # [T, N, 2] float32 bootstrap V for step t
    terminated: torch.Tensor    # [T, N] uint8
    truncated: torch.Tensor     # [T, N] uint8


def allocate_buffers(
    n_envs: int, rollout_steps: int, obs_dim: int, device: torch.device
) -> RolloutBuffers:
    f32 = {"dtype": torch.float32, "device": device}
    u8 = {"dtype": torch.uint8, "device": device}
    return RolloutBuffers(
        obs=torch.empty((rollout_steps, n_envs, 2, obs_dim), **f32),
        raw_actions=torch.empty((rollout_steps, n_envs, 2, ACTION_WIDTH), **f32),
        logp=torch.empty((rollout_steps, n_envs, 2), **f32),
        values=torch.empty((rollout_steps, n_envs, 2), **f32),
        rewards=torch.empty((rollout_steps, n_envs, 2), **f32),
        next_values=torch.empty((rollout_steps, n_envs, 2), **f32),
        terminated=torch.empty((rollout_steps, n_envs), **u8),
        truncated=torch.empty((rollout_steps, n_envs), **u8),
    )


@torch.no_grad()
def collect_rollout(
    env: RLTrainEnv,
    model: ActorCritic,
    buf: RolloutBuffers,
    args: argparse.Namespace,
) -> None:
    """Collect ``rollout_steps`` transitions from every env and both seats.

    Buffers are copied from the extension's persistent views each step. Does
    not synchronize the host (no ``.item()``/``.cpu()``/``.nonzero()``).
    """
    n = env.count
    seats = 2 * n
    obs_dim = buf.obs.shape[-1]
    feat = env.flatten_obs(env.obs)  # [N, 2, F] current observation
    cur_values = model.value(feat.reshape(seats, obs_dim)).reshape(n, 2)

    for t in range(args.rollout_steps):
        buf.obs[t].copy_(feat)
        buf.values[t].copy_(cur_values)

        dist = model.distribution(feat.reshape(seats, obs_dim))
        raw = dist.sample().reshape(n, 2, ACTION_WIDTH)  # pre-tanh sample
        logp = squashed_log_prob(dist, raw.reshape(seats, ACTION_WIDTH)).reshape(n, 2)

        # Continuous controls: tanh bounds channels 0..4 to [-1, 1]; channels
        # 5..7 (jump/boost/handbrake) are pressed when raw value > 0.5 inside
        # the extension. Shape/dtype/layout required by TrainStepper.step:
        # contiguous float32 CUDA [N, 2, 8].
        controls = torch.tanh(raw).contiguous()
        out: StepResult = env.step(controls)

        # Persistent ext views are overwritten by the next step: copy now.
        buf.raw_actions[t].copy_(raw)
        buf.logp[t].copy_(logp)
        buf.rewards[t].copy_(out.rewards)
        buf.terminated[t].copy_(out.terminated)
        buf.truncated[t].copy_(out.truncated)

        # out.obs is post-reset for done rows; it is the next state for live rows.
        feat = env.flatten_obs(out.obs)
        v_next = model.value(feat.reshape(seats, obs_dim)).reshape(n, 2)

        # Bootstrap value for GAE at step t. Terminated rows ignore next_values,
        # so only truncated rows need replacing with V(pre-reset terminal_obs).
        # Full-batch where keeps this async (no boolean indexing / host sync).
        bootstrap = v_next
        if env.collect_final_obs:
            term_feat = env.flatten_obs(env.terminal_obs)
            v_term = model.value(term_feat.reshape(seats, obs_dim)).reshape(n, 2)
            bootstrap = torch.where(
                out.truncated.bool().unsqueeze(-1), v_term, v_next
            )
        buf.next_values[t].copy_(bootstrap)
        # values[t+1] = V(s_{t+1}) from the returned (post-reset for done) obs.
        cur_values = v_next


def ppo_update(
    model: ActorCritic,
    optimizer: torch.optim.Optimizer,
    buf: RolloutBuffers,
    args: argparse.Namespace,
) -> tuple[float, float, float]:
    """Run PPO epochs over minibatches of one rollout; return mean losses."""
    time_steps, n = buf.terminated.shape
    seats = 2 * n
    batch = time_steps * seats
    obs_dim = buf.obs.shape[-1]

    # rewards/values/next_values are [T, N, 2]; uint8 flags are [T, N] and are
    # broadcast over the trailing seat dimension inside compute_gae.
    advantages, returns = compute_gae(
        buf.rewards,
        buf.values,
        buf.terminated,
        buf.truncated,
        buf.next_values,
        gamma=args.gamma,
        lam=args.lam,
    )

    b_obs = buf.obs.reshape(batch, obs_dim)
    b_raw = buf.raw_actions.reshape(batch, ACTION_WIDTH)
    b_logp = buf.logp.reshape(batch)
    b_adv = advantages.reshape(batch)
    b_ret = returns.reshape(batch)
    b_adv = (b_adv - b_adv.mean()) / (b_adv.std(unbiased=False) + 1e-8)

    model.train()
    pg_values: list[torch.Tensor] = []
    vf_values: list[torch.Tensor] = []
    ent_values: list[torch.Tensor] = []
    for _ in range(args.epochs):
        perm = torch.randperm(batch, device=b_obs.device)
        for start in range(0, batch, args.minibatch_size):
            idx = perm[start : start + args.minibatch_size]
            mb_obs = b_obs[idx]
            dist = model.distribution(mb_obs)
            new_logp = squashed_log_prob(dist, b_raw[idx])
            ratio = torch.exp(new_logp - b_logp[idx])
            mb_adv = b_adv[idx]
            surr1 = ratio * mb_adv
            surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * mb_adv
            pg_loss = -torch.min(surr1, surr2).mean()
            vf_loss = F.mse_loss(model.value(mb_obs), b_ret[idx])
            entropy = dist.entropy().sum(dim=-1).mean()
            loss = pg_loss + args.vf_coef * vf_loss - args.ent_coef * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            pg_values.append(pg_loss.detach())
            vf_values.append(vf_loss.detach())
            ent_values.append(entropy.detach())
    return (
        torch.stack(pg_values).mean().item(),
        torch.stack(vf_values).mean().item(),
        torch.stack(ent_values).mean().item(),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Minimal PPO example over rocketsim_cuda_ext.TrainStepper.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--soccar",
        default="collision_meshes/soccar",
        help="directory containing arena meshes (passed as soccar_dir)",
    )
    parser.add_argument("--obs-profile", choices=["raw_flat", "nexto"], default="raw_flat")
    parser.add_argument("--reward-profile", choices=["nexto", "zero"], default="nexto")
    parser.add_argument("--reset-profile", choices=["default", "none"], default="default")
    parser.add_argument("--count", type=int, default=16, help="parallel arenas N")
    parser.add_argument("--rollout-steps", type=int, default=16, help="steps T per update")
    parser.add_argument("--updates", type=int, default=4, help="PPO updates to run")
    parser.add_argument("--epochs", type=int, default=2, help="PPO epochs per update")
    parser.add_argument("--minibatch-size", type=int, default=128, help="agent transitions")
    parser.add_argument("--hidden", type=int, default=128, help="MLP hidden width")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=0.5)
    parser.add_argument("--ticks", type=int, default=8, help="physics ticks per env step")
    parser.add_argument("--max-episode-steps", type=int, default=900)
    parser.add_argument("--max-steps-since-touch", type=int, default=225)
    parser.add_argument(
        "--collect-final-obs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="collect pre-reset terminal_obs for exact truncated bootstrap",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="tiny 2-update run (<=8 envs, <=8 rollout steps, short truncation limits)",
    )
    args = parser.parse_args(argv)
    if args.smoke:
        args.updates = min(args.updates, 2)
        args.count = min(args.count, 8)
        args.rollout_steps = min(args.rollout_steps, 8)
        args.epochs = min(args.epochs, 2)
        args.hidden = min(args.hidden, 64)
        args.max_episode_steps = min(args.max_episode_steps, 4)
        args.max_steps_since_touch = min(args.max_steps_since_touch, 3)
    return args


def validate_args(args: argparse.Namespace) -> None:
    positive = {
        "count": args.count,
        "rollout_steps": args.rollout_steps,
        "updates": args.updates,
        "epochs": args.epochs,
        "minibatch_size": args.minibatch_size,
        "hidden": args.hidden,
    }
    for name, value in positive.items():
        if value < 1:
            raise SystemExit(f"--{name.replace('_', '-')} must be >= 1, got {value}")


def train(args: argparse.Namespace) -> None:
    validate_args(args)
    if not torch.cuda.is_available():
        raise SystemExit(
            "tools/train_nexto_rl.py requires a CUDA GPU and the built "
            "rocketsim_cuda_ext. Pure-Python helpers are tested on CPU via "
            "`python tests/test_rl_trainer.py`."
        )
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(f"cuda:{args.device_index}")

    env = RLTrainEnv(
        args.soccar,
        args.count,
        device_index=args.device_index,
        seed=args.seed,
        obs_profile=args.obs_profile,
        reward_profile=args.reward_profile,
        reset_profile=args.reset_profile,
        action_profile="continuous",
        action_table=None,
        ticks=args.ticks,
        max_episode_steps=args.max_episode_steps,
        max_steps_since_touch=args.max_steps_since_touch,
        collect_final_obs=args.collect_final_obs,
    )
    n = env.count
    seats = 2 * n
    flat = env.flatten_obs(env.obs)
    obs_dim = flat.shape[-1]
    print(
        f"[env] N={n} seats={seats} ticks={env.ticks} obs_profile={env.obs_profile} "
        f"obs_shapes={env.obs_shapes} -> flatten_obs {tuple(flat.shape)} (F={obs_dim})"
    )
    print(
        f"[env] rewards {tuple(env.rewards.shape)} per-seat team reward; "
        "terminated/truncated/done are uint8 [N] views; "
        f"collect_final_obs={env.collect_final_obs}"
    )
    print(
        "[action] controls float32 CUDA [N,2,8] = tanh(raw) in [-1,1]; channels "
        f"{CONTROL_CHANNELS}; {BUTTON_CHANNELS} pressed iff raw > {BUTTON_THRESHOLD} "
        "(no sigmoid applied)"
    )
    if env.collect_final_obs and env.obs_profile == "nexto":
        print(
            "[note] nexto terminal_obs history fields (e.g. prev_action) reflect the "
            "pre-finalize state and lag the terminal step; raw_flat terminal_obs is exact"
        )

    model = ActorCritic(obs_dim, hidden=args.hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    buf = allocate_buffers(n, args.rollout_steps, obs_dim, device)

    total_agent_steps = 0
    for update in range(1, args.updates + 1):
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        collect_rollout(env, model, buf, args)
        pg, vf, ent = ppo_update(model, optimizer, buf, args)

        # Logging boundary: these synchronize with the host once per update.
        stats = env.pop_stats()
        torch.cuda.synchronize()
        elapsed = max(time.perf_counter() - t0, 1e-9)
        batch = args.rollout_steps * seats
        total_agent_steps += batch
        blue = team_reward(buf.rewards, player=0).mean().item()
        orange = team_reward(buf.rewards, player=1).mean().item()
        live = loss_mask(buf.terminated, buf.truncated).mean().item()
        print(
            f"[update {update}/{args.updates}] agent_steps={batch} ({batch / elapsed:,.0f}/s) "
            f"total={total_agent_steps:,} pg={pg:+.4f} vf={vf:.4f} ent={ent:+.3f} "
            f"reward/seat blue={blue:+.4f} orange={orange:+.4f} live={live:.3f} "
            f"ext_stats={stats}"
        )


def main(argv: list[str] | None = None) -> None:
    train(parse_args(argv))


if __name__ == "__main__":
    main()
