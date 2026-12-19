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
  ``q [N, 2, 32]`` + ``kv [N, 2, 37, 24]``; custom ``obs_spec`` outputs are
  per-player ``[N, P, ...]`` or shared ``[N, ...]``. ``env.flatten_obs``
  turns any of them into ``[N, P, F]`` (shared outputs repeated per seat) and
  all seats run as ``[N*P, F]`` rows through one model; seat 0 is blue,
  seat 1 is orange. Models with ``accepts_dict_obs = True`` get a dict of
  ``[N*P, ...]`` rows instead and the rollout buffers keep native shapes.
* Actions: continuous (below) or a discrete lookup table, where the policy
  returns a ``Categorical`` over the table rows and controls are int64
  ``[N, P]``. ``action_sampler(dist)`` replaces ``dist.sample()`` when set.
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
import importlib
import inspect
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Distribution, Normal

_REPO_ROOT = Path(__file__).resolve().parents[1]
_REPO = str(_REPO_ROOT)
if _REPO in sys.path:
    sys.path.remove(_REPO)
sys.path.insert(0, _REPO)

from python.rl_trainer import (  # noqa: E402
    PER_PLAYER,
    RLTrainEnv,
    StepResult,
    compute_gae,
    loss_mask,
    resolve_profile_object,
    seat_batch_obs,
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

    Continuous (default): the actor outputs a Gaussian mean over the 8
    pre-tanh action components; samples are squashed with ``tanh`` into
    controls in ``[-1, 1]``. Discrete (``discrete=True``): the actor outputs
    ``action_dim`` logits over the lookup-table rows. The critic outputs one
    scalar value per observation row.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int = ACTION_WIDTH,
        hidden: int = 128,
        discrete: bool = False,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.discrete = discrete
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
        if not discrete:
            self.log_std = nn.Parameter(torch.full((action_dim,), -0.5))

    def distribution(self, obs_flat: torch.Tensor) -> Distribution:
        out = self.actor(obs_flat)
        if self.discrete:
            return Categorical(logits=out)
        std = self.log_std.clamp(-5.0, 2.0).exp().expand_as(out)
        return Normal(out, std)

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
# Action space and the uniform policy contract
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ActionSpace:
    """``discrete=False``: shape ``(8,)`` controls; ``True``: ``(rows,)`` logits."""

    discrete: bool = False
    shape: tuple[int, ...] = (ACTION_WIDTH,)

    def spec(self) -> dict:
        return {
            "kind": "discrete" if self.discrete else "continuous",
            "shape": self.shape,
            "num_actions": self.shape[0] if self.discrete else None,
        }


def env_action_space(env) -> ActionSpace:
    if getattr(env, "action_profile", "continuous") != "discrete":
        return ActionSpace()
    return ActionSpace(True, tuple(env.action_shape))


def action_log_prob(dist: Distribution, stored: torch.Tensor, discrete: bool) -> torch.Tensor:
    if discrete:
        return dist.log_prob(stored)
    return squashed_log_prob(dist, stored)


def policy_act(model, obs, discrete: bool, sampler=None):
    """Sample one action per seat row; return ``(stored, env_action, logp)``.

    ``stored`` is what PPO re-evaluates: pre-tanh raw ``[B, 8]`` (continuous)
    or int64 row indices ``[B]`` (discrete). Models may override sampling with
    ``act(obs) -> (stored, logp)``; otherwise ``model.distribution(obs)`` is
    sampled, through ``sampler(dist)`` when an ``action_sampler`` hook is set.
    """
    act = getattr(model, "act", None)
    if callable(act):
        stored, logp = act(obs)
    else:
        dist = model.distribution(obs)
        stored = sampler(dist) if callable(sampler) else dist.sample()
        logp = action_log_prob(dist, stored, discrete)
    if discrete:
        return stored, stored.to(torch.int64), logp
    return stored, torch.tanh(stored), logp


def policy_evaluate(model, obs, stored: torch.Tensor, discrete: bool):
    """Return ``(logp, entropy)`` per row; models may define ``evaluate_actions``."""
    evaluate = getattr(model, "evaluate_actions", None)
    if callable(evaluate):
        return evaluate(obs, stored)
    dist = model.distribution(obs)
    entropy = dist.entropy()
    if not discrete:
        entropy = entropy.sum(dim=-1)
    return action_log_prob(dist, stored, discrete), entropy


# ---------------------------------------------------------------------------
# Observation layout: flat [N, P, F] or dict-native per-output tensors
# ---------------------------------------------------------------------------


def env_seats(env) -> int:
    seats = getattr(env, "num_players", 2)
    return seats if isinstance(seats, int) and seats > 0 else 2


def env_obs_scopes(env, names) -> dict:
    scopes = getattr(env, "obs_scopes", None)
    if isinstance(scopes, Mapping):
        return dict(scopes)
    return {name: PER_PLAYER for name in names}


def observe(env, obs, buf: "RolloutBuffers", obs_adapter=None):
    """Env obs for one step in buffer layout, after the optional adapter.

    Flat buffers get ``env.flatten_obs(obs)`` ``[N, P, F]``; dict buffers get
    the raw outputs (shared ``[N, ...]``, per-player ``[N, P, ...]``). A dict
    adapter must keep the output names and shapes.
    """
    if isinstance(buf.obs, Mapping):
        feat = {name: obs[name] for name in buf.obs}
    else:
        feat = env.flatten_obs(obs)
    if callable(obs_adapter):
        feat = obs_adapter(feat)
    return feat


def seat_rows(feat, buf: "RolloutBuffers"):
    """One model input row per agent: ``[N * P, F]`` or a dict of ``[N * P, ...]``."""
    if isinstance(feat, Mapping):
        return seat_batch_obs(feat, buf.obs_scopes, buf.seats)
    return feat.reshape(feat.shape[0] * buf.seats, feat.shape[-1])


def store_obs(buf: "RolloutBuffers", t: int, feat) -> None:
    if isinstance(buf.obs, Mapping):
        for name, dst in buf.obs.items():
            dst[t].copy_(feat[name])
    else:
        buf.obs[t].copy_(feat)


def batch_obs(buf: "RolloutBuffers"):
    """All stored obs as ``[T * N * P, ...]`` rows in seat order."""
    if not isinstance(buf.obs, Mapping):
        return buf.obs.reshape(-1, buf.obs.shape[-1])
    folded = {
        name: t.reshape(t.shape[0] * t.shape[1], *t.shape[2:])
        for name, t in buf.obs.items()
    }
    return seat_batch_obs(folded, buf.obs_scopes, buf.seats)


def index_obs(obs, idx: torch.Tensor):
    if isinstance(obs, Mapping):
        return {name: t[idx] for name, t in obs.items()}
    return obs[idx]


# ---------------------------------------------------------------------------
# Rollout buffers and collect/update functions
# ---------------------------------------------------------------------------


@dataclass
class RolloutBuffers:
    """Dense ``[T, N, ...]`` rollout storage; flags stay uint8 until GAE.

    ``obs`` is ``[T, N, P, F]`` for flat models or ``name -> [T, *shape]`` for
    dict-native models (``accepts_dict_obs = True``). ``raw_actions`` is
    float32 ``[T, N, P, 8]`` pre-tanh samples (continuous) or int64
    ``[T, N, P]`` table rows (discrete).
    """

    obs: torch.Tensor | dict
    raw_actions: torch.Tensor
    logp: torch.Tensor          # [T, N, P] float32 action log-prob
    values: torch.Tensor        # [T, N, P] float32 V(s_t)
    rewards: torch.Tensor       # [T, N, P] float32 per-seat team reward
    next_values: torch.Tensor   # [T, N, P] float32 bootstrap V for step t
    terminated: torch.Tensor    # [T, N] uint8
    truncated: torch.Tensor     # [T, N] uint8
    obs_scopes: dict | None = None
    seats: int = 2

    @property
    def discrete(self) -> bool:
        return not self.raw_actions.is_floating_point()


def allocate_buffers(
    n_envs: int,
    rollout_steps: int,
    obs,
    device: torch.device,
    *,
    seats: int = 2,
    action_space: ActionSpace | None = None,
    obs_scopes: Mapping | None = None,
) -> RolloutBuffers:
    """``obs`` is the flat width ``F`` or a ``name -> full shape`` mapping."""
    space = action_space or ActionSpace()
    f32 = {"dtype": torch.float32, "device": device}
    u8 = {"dtype": torch.uint8, "device": device}
    steps = (rollout_steps, n_envs, seats)
    if isinstance(obs, Mapping):
        obs_buf = {name: torch.empty((rollout_steps, *shape), **f32)
                   for name, shape in obs.items()}
        scopes = dict(obs_scopes) if obs_scopes else {name: PER_PLAYER for name in obs}
    else:
        obs_buf = torch.empty((*steps, obs), **f32)
        scopes = dict(obs_scopes) if obs_scopes else None
    if space.discrete:
        actions = torch.empty(steps, dtype=torch.int64, device=device)
    else:
        actions = torch.empty((*steps, ACTION_WIDTH), **f32)
    return RolloutBuffers(
        obs=obs_buf,
        raw_actions=actions,
        logp=torch.empty(steps, **f32),
        values=torch.empty(steps, **f32),
        rewards=torch.empty(steps, **f32),
        next_values=torch.empty(steps, **f32),
        terminated=torch.empty((rollout_steps, n_envs), **u8),
        truncated=torch.empty((rollout_steps, n_envs), **u8),
        obs_scopes=scopes,
        seats=seats,
    )


@torch.no_grad()
def collect_rollout(
    env: RLTrainEnv,
    model: nn.Module,
    buf: RolloutBuffers,
    args: argparse.Namespace,
) -> None:
    """Collect ``rollout_steps`` transitions from every env and every seat.

    Buffers are copied from the extension's persistent views each step. Does
    not synchronize the host (no ``.item()``/``.cpu()``/``.nonzero()``).
    """
    n = env.count
    seats = buf.seats
    discrete = buf.discrete
    obs_adapter = getattr(args, "obs_adapter", None)
    action_adapter = getattr(args, "action_adapter", None)
    sampler = getattr(args, "action_sampler", None)
    feat = observe(env, env.obs, buf, obs_adapter)
    cur_values = model.value(seat_rows(feat, buf)).reshape(n, seats)

    for t in range(args.rollout_steps):
        store_obs(buf, t, feat)
        buf.values[t].copy_(cur_values)

        stored, action, logp = policy_act(model, seat_rows(feat, buf), discrete, sampler)
        # Continuous: contiguous float32 [N, P, 8] = tanh(raw); channels 5..7
        # (jump/boost/handbrake) are pressed when > 0.5 inside the extension.
        # Discrete: contiguous int64 [N, P] lookup-table rows.
        if discrete:
            controls = action.reshape(n, seats).contiguous()
        else:
            controls = action.reshape(n, seats, ACTION_WIDTH).contiguous()
        if callable(action_adapter):
            controls = action_adapter(controls)
        out: StepResult = env.step(controls)

        # Persistent ext views are overwritten by the next step: copy now.
        buf.raw_actions[t].copy_(stored.reshape(buf.raw_actions[t].shape))
        buf.logp[t].copy_(logp.reshape(n, seats))
        buf.rewards[t].copy_(out.rewards)
        buf.terminated[t].copy_(out.terminated)
        buf.truncated[t].copy_(out.truncated)

        # out.obs is post-reset for done rows; it is the next state for live rows.
        feat = observe(env, out.obs, buf, obs_adapter)
        v_next = model.value(seat_rows(feat, buf)).reshape(n, seats)

        # Bootstrap value for GAE at step t. Terminated rows ignore next_values,
        # so only truncated rows need replacing with V(pre-reset terminal_obs).
        # Full-batch where keeps this async (no boolean indexing / host sync).
        bootstrap = v_next
        if env.collect_final_obs:
            term_feat = observe(env, env.terminal_obs, buf, obs_adapter)
            v_term = model.value(seat_rows(term_feat, buf)).reshape(n, seats)
            bootstrap = torch.where(
                out.truncated.bool().unsqueeze(-1), v_term, v_next
            )
        buf.next_values[t].copy_(bootstrap)
        # values[t+1] = V(s_{t+1}) from the returned (post-reset for done) obs.
        cur_values = v_next


def ppo_update(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    buf: RolloutBuffers,
    args: argparse.Namespace,
) -> tuple[float, float, float]:
    """Run PPO epochs over minibatches of one rollout; return mean losses."""
    time_steps, n = buf.terminated.shape
    batch = time_steps * n * buf.seats

    # rewards/values/next_values are [T, N, P]; uint8 flags are [T, N] and are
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

    b_obs = batch_obs(buf)
    b_act = buf.raw_actions.reshape(batch, *buf.raw_actions.shape[3:])
    b_logp = buf.logp.reshape(batch)
    b_adv = advantages.reshape(batch)
    b_ret = returns.reshape(batch)
    b_adv = (b_adv - b_adv.mean()) / (b_adv.std(unbiased=False) + 1e-8)

    model.train()
    pg_values: list[torch.Tensor] = []
    vf_values: list[torch.Tensor] = []
    ent_values: list[torch.Tensor] = []
    for _ in range(args.epochs):
        perm = torch.randperm(batch, device=b_logp.device)
        for start in range(0, batch, args.minibatch_size):
            idx = perm[start : start + args.minibatch_size]
            mb_obs = index_obs(b_obs, idx)
            new_logp, entropy = policy_evaluate(model, mb_obs, b_act[idx], buf.discrete)
            ratio = torch.exp(new_logp - b_logp[idx])
            mb_adv = b_adv[idx]
            surr1 = ratio * mb_adv
            surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * mb_adv
            pg_loss = -torch.min(surr1, surr2).mean()
            vf_loss = F.mse_loss(model.value(mb_obs), b_ret[idx])
            entropy = entropy.mean()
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
# Profile integration: CLI defaults/load/dump and policy/adapters
# ---------------------------------------------------------------------------

_CLI_DEFAULTS = {
    "soccar": "collision_meshes/soccar",
    "obs_profile": "raw_flat",
    "reward_profile": "nexto",
    "reset_profile": "default",
    "count": 16,
    "rollout_steps": 16,
    "updates": 4,
    "epochs": 2,
    "minibatch_size": 128,
    "hidden": 128,
    "lr": 3e-4,
    "gamma": 0.99,
    "lam": 0.95,
    "clip_eps": 0.2,
    "vf_coef": 0.5,
    "ent_coef": 0.01,
    "grad_clip": 0.5,
    "ticks": 8,
    "max_episode_steps": 900,
    "max_steps_since_touch": 225,
    "collect_final_obs": True,
    "seed": 0,
    "device_index": 0,
    "smoke": False,
    "profile": None,
    "profile_dump_json": None,
}
_PROFILE_CLI_ALIASES = {
    "soccar_dir": "soccar",
    "learning_rate": "lr",
    "minibatch": "minibatch_size",
    "rollout_length": "rollout_steps",
    "rollout_horizon": "rollout_steps",
    "num_envs": "count",
    "n_envs": "count",
    "n_env": "count",
}
_CLI_INT_KEYS = {
    "count", "rollout_steps", "updates", "epochs", "minibatch_size", "hidden",
    "ticks", "max_episode_steps", "max_steps_since_touch", "seed", "device_index",
}
_CLI_FLOAT_KEYS = {
    "lr", "gamma", "lam", "clip_eps", "vf_coef", "ent_coef", "grad_clip",
}
_CLI_STR_KEYS = {"soccar", "obs_profile", "reward_profile", "reset_profile"}
_PROFILE_NESTED_KEYS = (
    "env", "env_config", "stepper", "trainer_env", "trainer", "training",
    "train", "ppo", "cli", "defaults", "hyperparams", "trainer_defaults",
    "train_config",
)
_PROFILE_EXTRA_ATTRS = (
    "policy", "architecture", "policy_factory", "get_policy_factory", "build_policy",
    "data_types", "dtypes", "metadata", "obs_adapter", "action_adapter",
    "adapt_obs", "adapt_action", "obs_hook", "action_hook", "hooks",
    "action_profile", "action_table", "obs_spec", "reward_spec", "reset_spec",
    "action_spec", "resolve_object",
)


def _try_mapping_call(attr, attempts):
    for call_args, call_kwargs in attempts:
        try:
            result = attr(*call_args, **call_kwargs)
        except TypeError:
            continue
        if isinstance(result, Mapping):
            return dict(result)
        if isinstance(result, argparse.Namespace):
            return vars(result)
        return None
    return None


def _profile_flat_mapping(profile) -> dict:
    """Best-effort extraction of all profile fields as a flat mapping."""
    if profile is None:
        return {}
    if isinstance(profile, Mapping):
        raw = dict(profile)
    else:
        raw = {}
        for name, attempts in (
            ("train_args", (((), {}), ((), {"out_dir": None}))),
            ("cli_defaults", (((), {}),)),
            ("trainer_defaults", (((), {}),)),
            ("training_kwargs", (((), {}),)),
            ("train_config", (((), {}),)),
            ("trainer_kwargs", (((), {}),)),
            ("train_stepper_kwargs", (((), {}), ((), {"action_table": None}))),
            ("to_cli_dict", (((), {}),)),
        ):
            attr = getattr(profile, name, None)
            if isinstance(attr, Mapping):
                for key, value in attr.items():
                    raw.setdefault(key, value)
            elif callable(attr):
                result = _try_mapping_call(attr, attempts)
                if result:
                    for key, value in result.items():
                        raw.setdefault(key, value)
        for key in (
            *_CLI_DEFAULTS,
            *_PROFILE_CLI_ALIASES,
            *_PROFILE_EXTRA_ATTRS,
            "soccar_dir", "n_envs", "num_envs", "n_env",
        ):
            if key in raw:
                continue
            try:
                value = getattr(profile, key)
            except AttributeError:
                continue
            if not callable(value):
                raw[key] = value
        if not raw:
            to_dict = getattr(profile, "to_dict", None)
            if callable(to_dict):
                try:
                    value = to_dict()
                except TypeError:
                    value = None
                if isinstance(value, Mapping):
                    raw = dict(value)
    flat: dict = {}
    for key in _PROFILE_NESTED_KEYS:
        sub = raw.get(key)
        if isinstance(sub, Mapping):
            for k, v in sub.items():
                flat.setdefault(k, v)
    for key, value in raw.items():
        if key not in _PROFILE_NESTED_KEYS:
            flat[key] = value
    return flat


def _coerce_profile_value(dest: str, value):
    if dest in _CLI_INT_KEYS:
        if isinstance(value, bool):
            raise ValueError(f"profile value for {dest} must be an integer, got bool")
        return int(value)
    if dest in _CLI_FLOAT_KEYS:
        return float(value)
    if dest == "collect_final_obs":
        if isinstance(value, str):
            return value.strip().lower() not in ("0", "false", "no", "off", "")
        return bool(value)
    if dest in _CLI_STR_KEYS:
        return str(value)
    return value


def profile_to_cli_defaults(profile) -> dict:
    """Map profile fields to argparse destination names for flags not passed."""
    if profile is None:
        return {}
    raw = _profile_flat_mapping(profile)
    for alias, dest in _PROFILE_CLI_ALIASES.items():
        if alias in raw and dest not in raw:
            raw[dest] = raw[alias]
    defaults = {}
    for dest in _CLI_DEFAULTS:
        if dest in ("smoke", "profile", "profile_dump_json"):
            continue
        if dest in raw and raw[dest] is not None:
            defaults[dest] = _coerce_profile_value(dest, raw[dest])
    return defaults


def _load_rl_profile_module(required: bool = True):
    try:
        return importlib.import_module("python.rl_profile")
    except ModuleNotFoundError as exc:
        if exc.name not in ("python.rl_profile", "rl_profile"):
            raise
        if required:
            raise RuntimeError(
                "python/rl_profile.py is not available; --profile and "
                "--profile-dump-json require it"
            ) from exc
        return None


def _read_profile_file(path: str) -> dict:
    suffix = Path(path).suffix.lower()
    if suffix == ".toml":
        import tomllib
        with open(path, "rb") as handle:
            return tomllib.load(handle)
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"profile file {path!r} must contain a JSON object")
    return data


def load_profile_file(path: str):
    """Load a JSON/TOML training profile through python.rl_profile lazily."""
    module = _load_rl_profile_module(required=True)
    suffix = Path(path).suffix.lower()
    suffix_names = {
        ".json": ("load_profile_json", "load_json", "profile_from_json", "read_json"),
        ".toml": ("load_profile_toml", "load_toml", "profile_from_toml", "read_toml"),
    }.get(suffix, ())
    for name in (
        "load_profile", "load", "load_training_profile", "read_profile",
        "load_profile_file", "profile_from_path", *suffix_names,
    ):
        fn = getattr(module, name, None)
        if callable(fn):
            return fn(str(path))
    cls = getattr(module, "TrainingProfile", None)
    if cls is not None:
        for name in ("from_path", "load", "from_file"):
            fn = getattr(cls, name, None)
            if callable(fn):
                return fn(str(path))
        if suffix == ".json" and callable(getattr(cls, "from_json", None)):
            return cls.from_json(Path(path).read_text(encoding="utf-8"))
        if suffix == ".toml" and callable(getattr(cls, "from_toml", None)):
            return cls.from_toml(Path(path).read_text(encoding="utf-8"))
    data = _read_profile_file(path)
    for name in ("profile_from_dict", "from_dict", "training_profile_from_dict",
                 "parse_profile", "validate_profile"):
        fn = getattr(module, name, None)
        if callable(fn):
            try:
                return fn(data)
            except (TypeError, ValueError):
                continue
    if cls is not None and callable(getattr(cls, "from_dict", None)):
        return cls.from_dict(data)
    return dict(data)


def _args_profile_overrides(args) -> dict:
    out = {}
    for dest in _CLI_DEFAULTS:
        if dest in ("smoke", "profile", "profile_dump_json"):
            continue
        if not hasattr(args, dest):
            continue
        value = getattr(args, dest)
        out["soccar_dir" if dest == "soccar" else dest] = value
    return out


def _write_json_file(path: str, data) -> None:
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def dump_effective_profile(args, path: str) -> None:
    """Write the effective profile (profile + CLI overrides) as JSON."""
    profile = getattr(args, "_profile_obj", None)
    overrides = _args_profile_overrides(args)
    merged = _profile_flat_mapping(profile)
    merged.update(overrides)
    module = _load_rl_profile_module(required=False)
    obj = profile
    if obj is not None:
        for name in ("with_overrides", "updated", "replace", "override", "merge"):
            fn = getattr(obj, name, None)
            if not callable(fn):
                continue
            try:
                candidate = fn(**overrides)
            except (TypeError, ValueError, KeyError):
                continue
            if candidate is not None:
                obj = candidate
                break
    if module is not None:
        for name in (
            "dump_profile_json", "save_profile_json", "write_profile_json",
            "save_training_profile", "write_training_profile", "dump_training_profile",
            "save_profile", "dump_profile", "write_profile",
        ):
            fn = getattr(module, name, None)
            if not callable(fn):
                continue
            try:
                sig = inspect.signature(fn)
                sig.bind(obj if obj is not None else merged, str(path))
            except (TypeError, ValueError):
                continue
            fn(obj if obj is not None else merged, str(path))
            return
        for name in ("profile_to_json", "training_profile_to_json", "dumps_profile"):
            fn = getattr(module, name, None)
            if callable(fn):
                try:
                    sig = inspect.signature(fn)
                    sig.bind(obj if obj is not None else merged)
                except (TypeError, ValueError):
                    continue
                result = fn(obj if obj is not None else merged)
                if isinstance(result, bytes):
                    result = result.decode("utf-8")
                if isinstance(result, str):
                    Path(path).write_text(result, encoding="utf-8")
                    return
    if obj is not None:
        for name in ("save_json", "dump_json"):
            fn = getattr(obj, name, None)
            if not callable(fn):
                continue
            try:
                sig = inspect.signature(fn)
            except (TypeError, ValueError):
                continue
            try:
                if len(sig.parameters) >= 1:
                    result = fn(str(path))
                    if result is None or isinstance(result, (bool, int)):
                        if Path(path).exists() or result is None:
                            return
            except TypeError:
                continue
        for name in ("save", "dump"):
            fn = getattr(obj, name, None)
            if callable(fn):
                try:
                    fn(str(path))
                except TypeError:
                    continue
                return
        to_json = getattr(obj, "to_json", None)
        if callable(to_json):
            try:
                result = to_json()
            except TypeError:
                result = None
            if isinstance(result, str):
                Path(path).write_text(result, encoding="utf-8")
                return
        to_dict = getattr(obj, "to_dict", None)
        if callable(to_dict):
            data = to_dict()
            if isinstance(data, Mapping):
                merged.update(data)
    _write_json_file(path, merged)


def _metadata_from_profile(profile, spec_mapping=None) -> dict:
    if profile is None:
        return {}
    raw = _profile_flat_mapping(profile)
    metadata = {}
    for key in ("data_types", "dtypes", "dtype", "metadata", "policy_metadata"):
        value = raw.get(key)
        if value is not None:
            metadata[key] = value
    if isinstance(spec_mapping, Mapping):
        for key in ("data_types", "dtypes", "dtype", "metadata"):
            if key in spec_mapping and spec_mapping[key] is not None:
                metadata[key] = spec_mapping[key]
    return metadata


def resolve_profile_hooks(profile) -> dict:
    """Resolve optional obs/action adapter hooks exposed by a profile."""
    hooks = {}
    if profile is None:
        return hooks
    raw = _profile_flat_mapping(profile)
    nested = raw.get("hooks") if isinstance(raw.get("hooks"), Mapping) else {}
    groups = {
        "obs_adapter": ("obs_adapter", "adapt_obs", "obs_hook", "obs_transform", "prepare_obs"),
        "action_adapter": (
            "action_adapter", "adapt_action", "action_hook", "action_transform",
            "postprocess_action", "decode_action",
        ),
        "action_sampler": ("action_sampler", "sample_actions", "action_sampler_hook"),
    }
    for dest, names in groups.items():
        for name in names:
            spec = nested.get(name) if isinstance(nested, Mapping) and name in nested else raw.get(name)
            if spec is None:
                spec = getattr(profile, name, None)
            if spec is None:
                continue
            resolved = resolve_profile_object(profile, spec)
            if callable(resolved):
                hooks[dest] = resolved
                break
    return hooks


_POLICY_SPEC_KEYS = ("architecture", "policy")


def _legacy_policy_spec(profile):
    raw = _profile_flat_mapping(profile)
    specs = [raw.get(key) for key in _POLICY_SPEC_KEYS if raw.get(key) is not None]
    if len(specs) == 2 and specs[0] != specs[1]:
        raise SystemExit("profile sets both architecture and policy; specify only one")
    return specs[0] if specs else None


def _policy_factory_and_kwargs(profile):
    """Resolve ``(target, kwargs, factory)`` for duck-typed (non-canonical) profiles.

    Reads only ``architecture``/``policy`` (the keys TrainingProfile accepts)
    or a ``get_policy_factory``/``policy_factory``/``build_policy`` attribute.
    ``factory`` is False when the spec asks for the resolved object as-is.
    """
    if profile is None:
        return None, {}, True
    for name in ("get_policy_factory", "policy_factory"):
        attr = getattr(profile, name, None)
        if callable(attr):
            try:
                result = attr()
            except TypeError:
                result = attr
            if isinstance(result, tuple) and len(result) == 2 and callable(result[0]):
                return result[0], dict(result[1] or {}), True
            if callable(result):
                return result, {}, True
    spec = _legacy_policy_spec(profile)
    if isinstance(spec, Mapping):
        kwargs = dict(spec.get("kwargs") or {})
        factory_flag = spec.get("factory", True)
        target = spec.get("type")
        if callable(factory_flag) and not isinstance(factory_flag, bool):
            target, factory_flag = factory_flag, True
        if target is None and "module" in spec and "attr" in spec:
            target = f"{spec['module']}:{spec['attr']}"
        if target is not None:
            return resolve_profile_object(profile, target), kwargs, bool(factory_flag)
        return None, {}, True
    if spec is not None:
        return resolve_profile_object(profile, spec), {}, True
    build = getattr(profile, "build_policy", None)
    if callable(build) and not isinstance(build, type):
        return build, {}, True
    return None, {}, True


def _policy_extra_kwargs(profile, args, obs_dim, device, space: ActionSpace) -> dict:
    metadata = _metadata_from_profile(profile)
    extra = {
        "obs_dim": obs_dim,
        "action_dim": space.shape[0],
        "action_width": ACTION_WIDTH,
        "action_spec": space.spec(),
        "discrete": space.discrete,
        "hidden": getattr(args, "hidden", 128),
        "device": device,
        "args": args,
        "profile": profile,
        **metadata,
        **resolve_profile_hooks(profile),
    }
    if "data_types" in metadata and "dtypes" not in metadata:
        extra["dtypes"] = metadata["data_types"]
    return extra


def _is_canonical_profile(profile, rp) -> bool:
    if rp is None or not callable(getattr(rp, "build_policy", None)):
        return False
    cls = getattr(rp, "TrainingProfile", None)
    return isinstance(profile, Mapping) or (cls is not None and isinstance(profile, cls))


def build_policy(profile, args, obs_dim: int, device, *, obs_shapes=None,
                 action_space: ActionSpace | None = None):
    """Construct the policy/critic through the canonical profile contract.

    TrainingProfile/mapping profiles go through
    ``python.rl_profile.build_policy(profile, obs_shapes, action_shape,
    extra=...)``, so ``factory=False`` and the architecture/policy conflict
    check behave exactly as documented. Duck-typed profiles resolve their
    factory locally but are invoked through the same
    ``rl_profile.construct_policy``. Factories receive ``obs_shapes`` and
    ``action_shape`` when accepted, plus ``obs_dim``, ``action_dim``,
    ``action_spec``, ``discrete``, ``hidden``, ``device``, ``args``,
    ``profile``, data-type metadata and resolved hooks when they name them.
    Without a policy spec the built-in :class:`ActorCritic` is used.
    """
    space = action_space or ActionSpace()
    default = ActorCritic(obs_dim, action_dim=space.shape[0],
                          hidden=getattr(args, "hidden", 128),
                          discrete=space.discrete)
    if profile is None:
        return default.to(device)
    rp = _load_rl_profile_module(required=False)
    extra = _policy_extra_kwargs(profile, args, obs_dim, device, space)
    if _is_canonical_profile(profile, rp):
        if not rp.has_policy_spec(profile):
            return default.to(device)
        model = rp.build_policy(profile, obs_shapes, space.shape, extra=extra)
    else:
        target, kwargs, factory = _policy_factory_and_kwargs(profile)
        if target is None:
            return default.to(device)
        construct = getattr(rp, "construct_policy", None)
        if not factory:
            model = target
        elif callable(construct):
            model = construct(target, (), kwargs, obs_shapes=obs_shapes,
                              action_shape=space.shape, extra=extra)
        else:
            model = _invoke_policy_factory(target, {**extra, **kwargs})
    if isinstance(model, nn.Module):
        return model.to(device)
    return model


def _invoke_policy_factory(factory, available: dict):
    try:
        sig = inspect.signature(factory)
    except (TypeError, ValueError):
        sig = None
    kwargs = available
    if sig is not None:
        params = sig.parameters
        if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            kwargs = {}
            for name, p in params.items():
                if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY) and name in available:
                    kwargs[name] = available[name]
    return factory(**kwargs)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _add_cli_argument(parser, *flags, **kwargs):
    kwargs["default"] = argparse.SUPPRESS
    parser.add_argument(*flags, **kwargs)


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Minimal PPO example over rocketsim_cuda_ext.TrainStepper.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add = _add_cli_argument
    add(parser, "--soccar", help="directory containing arena meshes (passed as soccar_dir)")
    add(parser, "--obs-profile", choices=["raw_flat", "nexto", "custom"],
        help="custom takes the obs_spec from --profile")
    add(parser, "--reward-profile", choices=["nexto", "zero", "custom"],
        help="custom takes the reward_spec from --profile")
    add(parser, "--reset-profile", choices=["default", "none", "custom"],
        help="custom takes the reset_spec from --profile")
    add(parser, "--count", type=int, help="parallel arenas N")
    add(parser, "--rollout-steps", type=int, help="steps T per update")
    add(parser, "--updates", type=int, help="PPO updates to run")
    add(parser, "--epochs", type=int, help="PPO epochs per update")
    add(parser, "--minibatch-size", type=int, help="agent transitions")
    add(parser, "--hidden", type=int, help="MLP hidden width")
    add(parser, "--lr", type=float)
    add(parser, "--gamma", type=float)
    add(parser, "--lam", type=float)
    add(parser, "--clip-eps", type=float)
    add(parser, "--vf-coef", type=float)
    add(parser, "--ent-coef", type=float)
    add(parser, "--grad-clip", type=float)
    add(parser, "--ticks", type=int, help="physics ticks per env step")
    add(parser, "--max-episode-steps", type=int)
    add(parser, "--max-steps-since-touch", type=int)
    add(
        parser, "--collect-final-obs", action=argparse.BooleanOptionalAction,
        help="collect pre-reset terminal_obs for exact truncated bootstrap",
    )
    add(parser, "--seed", type=int)
    add(parser, "--device-index", type=int)
    add(
        parser, "--smoke", action="store_true",
        help="tiny 2-update run (<=8 envs, <=8 rollout steps, short truncation limits)",
    )
    add(parser, "--profile", metavar="PATH",
        help="training profile JSON/TOML; supplies defaults for unset flags")
    add(parser, "--profile-dump-json", metavar="PATH",
        help="write the effective profile (after CLI overrides) as JSON")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    explicit = vars(_build_cli_parser().parse_args(raw_argv))
    profile_obj = None
    profile_defaults = {}
    profile_path = explicit.get("profile")
    if profile_path:
        profile_obj = load_profile_file(profile_path)
        profile_defaults = profile_to_cli_defaults(profile_obj)
    merged = dict(_CLI_DEFAULTS)
    merged.update(profile_defaults)
    merged.update(explicit)
    args = argparse.Namespace(**merged)
    args._profile_obj = profile_obj
    args._explicit_args = sorted(explicit)
    args._profile_defaults = dict(profile_defaults)
    if args.smoke:
        args.updates = min(args.updates, 2)
        args.count = min(args.count, 8)
        args.rollout_steps = min(args.rollout_steps, 8)
        args.epochs = min(args.epochs, 2)
        args.hidden = min(args.hidden, 64)
        args.max_episode_steps = min(args.max_episode_steps, 4)
        args.max_steps_since_touch = min(args.max_steps_since_touch, 3)
    dump_path = getattr(args, "profile_dump_json", None)
    if dump_path:
        dump_effective_profile(args, dump_path)
    return args


_SECTION_PROFILE_KEYS = ("obs_profile", "reward_profile", "reset_profile")


def _profile_env_overrides(args) -> dict:
    overrides = {
        "soccar_dir": args.soccar,
        "count": args.count,
        "device_index": args.device_index,
        "seed": args.seed,
        "ticks": args.ticks,
        "max_episode_steps": args.max_episode_steps,
        "max_steps_since_touch": args.max_steps_since_touch,
        "collect_final_obs": args.collect_final_obs,
    }
    for name in _SECTION_PROFILE_KEYS:
        value = getattr(args, name, None)
        if value is not None and value != "custom":
            overrides[name] = value
    return overrides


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
    if getattr(args, "_profile_obj", None) is None:
        for name in _SECTION_PROFILE_KEYS:
            if getattr(args, name, None) == "custom":
                raise SystemExit(
                    f"--{name.replace('_', '-')} custom needs --profile to supply the spec"
                )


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

    profile_obj = getattr(args, "_profile_obj", None)
    if profile_obj is not None:
        env = RLTrainEnv.from_profile(profile_obj, **_profile_env_overrides(args))
    else:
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
    if profile_obj is not None:
        apply_runtime = getattr(env, "apply_profile_runtime", None)
        if callable(apply_runtime):
            info = apply_runtime(profile_obj)
            if info.get("updated"):
                print(f"[profile] applied live runtime updates: {info['updated']}")
    n = env.count
    players = env_seats(env)
    seats = players * n
    space = env_action_space(env)
    flat = env.flatten_obs(env.obs)
    obs_dim = flat.shape[-1]
    obs_shapes = {name: tuple(shape) for name, shape in env.obs_shapes.items()}
    obs_scopes = env_obs_scopes(env, list(obs_shapes))
    print(
        f"[env] N={n} P={players} seats={seats} ticks={env.ticks} "
        f"obs_profile={env.obs_profile} obs_shapes={env.obs_shapes} "
        f"scopes={obs_scopes} -> flatten_obs {tuple(flat.shape)} (F={obs_dim})"
    )
    print(
        f"[env] rewards {tuple(env.rewards.shape)} per-seat team reward; "
        "terminated/truncated/done are uint8 [N] views; "
        f"collect_final_obs={env.collect_final_obs}"
    )
    if space.discrete:
        print(f"[action] discrete int64 CUDA [N,P] rows into a {space.shape[0]}-row table")
    else:
        print(
            "[action] controls float32 CUDA [N,P,8] = tanh(raw) in [-1,1]; channels "
            f"{CONTROL_CHANNELS}; {BUTTON_CHANNELS} pressed iff raw > {BUTTON_THRESHOLD} "
            "(no sigmoid applied)"
        )
    if env.collect_final_obs and env.obs_profile == "nexto":
        print(
            "[note] nexto terminal_obs history fields (e.g. prev_action) reflect the "
            "pre-finalize state and lag the terminal step; raw_flat terminal_obs is exact"
        )

    hooks = resolve_profile_hooks(profile_obj)
    args.obs_adapter = hooks.get("obs_adapter")
    args.action_adapter = hooks.get("action_adapter")
    args.action_sampler = hooks.get("action_sampler")
    args.profile_metadata = _metadata_from_profile(profile_obj)
    model = build_policy(profile_obj, args, obs_dim, device,
                         obs_shapes=obs_shapes, action_space=space)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    dict_obs = bool(getattr(model, "accepts_dict_obs", False))
    buf = allocate_buffers(n, args.rollout_steps, obs_shapes if dict_obs else obs_dim,
                           device, seats=players, action_space=space,
                           obs_scopes=obs_scopes)
    print(f"[policy] {type(model).__name__} obs={'dict' if dict_obs else 'flat'}")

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
