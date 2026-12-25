"""Thin Python wrapper and PPO utilities for rocketsim_cuda_ext.TrainStepper.

The CUDA extension is imported lazily when :class:`RLTrainEnv` is constructed,
so the pure-PyTorch helpers in this module (``compute_gae``, ``team_reward``,
``flatten_obs``, ``loss_mask``, ``bootstrap_mask``) can be imported and unit
tested on CPU-only machines.

Extension step semantics (see cuda/rl_binding.{h,cpp}, cuda/rl_kernel.cu and
include/rsc/rl_reward.h):

* Auto-reset is always enabled and ``terminate_on_goal`` is always true.
* ``terminated`` (uint8 ``[N]``): 1 iff a goal was scored in this step.
* ``truncated`` (uint8 ``[N]``): 1 iff the step hit a time limit without a
  goal: ``max_steps_since_touch`` steps since the last touch (0 disables that
  limit) or ``max_episode_steps``. On a goal, truncation checks are skipped,
  so ``terminated`` and ``truncated`` are mutually exclusive.
* ``done`` (uint8 ``[N]``): ``terminated | truncated``.
* On a done row the arena and RL history are reset in the same step, so the
  main ``obs`` returned by ``step`` is the POST-reset observation for that row.
  With ``collect_final_obs=True``, ``terminal_obs`` holds the pre-reset
  observation for done rows only (non-done rows are stale). For the ``nexto``
  and ``nexto_packed`` profiles the history fields in ``terminal_obs`` (e.g.
  ``prev_action``) reflect the pre-finalize state and lag the terminal step;
  ``raw_flat`` is unaffected.
* All tensors returned by ``step`` and the read-only properties are persistent
  extension views: they are overwritten by the next ``step``/``reset`` /
  ``set_state``. Copy them if you need to retain values across steps.
* ``reset()`` and ``set_state()`` launch the RL observation kernel right after
  updating physics/history, so ``obs`` is refreshed immediately from the new
  (or post-reset) state; masked-out rows recompute their unchanged state. With
  ``collect_final_obs=True`` both zero ``terminal_obs`` and ``reset_mask`` for
  all rows (populated again only by the next step's done rows).
* Action inputs to ``step``: continuous policy expects contiguous float32 CUDA
  ``[N, 2, 8]``; discrete policy expects contiguous CUDA ``[N, 2]`` row
  indices in either ``int32`` or ``int64`` (the binding stages each dtype
  separately and caches CUDA graphs per ``(ticks, actions dtype)``).

Reward profile ``nexto`` computes per-player team rewards with the goal term
zero-sum (+10 scoring side, -10 other side) and shared ``Both`` shaping terms
(ball velocity toward goal, touches, boost pickup, boost burn, zone position,
slow-ball whiff) evaluated for each player's own team. ``rewards`` is float32
``[N, 2]`` (seat 0 blue, seat 1 orange); use :func:`team_reward` to pick the
controlled seat's reward. Reward profile ``zero`` emits zeros but still
terminates/truncates.

Custom schemas: ``obs_spec``, ``reward_spec``, ``reset_spec`` and
``action_spec`` are accepted as Python dicts or objects with ``to_dict()``
(see cuda/rl_binding.h and python/rl_schema.py). A non-None spec replaces its
corresponding ``*_profile`` (which is then ignored); ``None`` keeps the
profile behavior. Specs are parsed at construction only; the step path is
unchanged. For a discrete ``action_spec`` the ``action_table`` argument is
still required and its rows must equal ``action_spec``'s rows.
Reward-term ``modifier_mask`` fields accept an int bitmask or a list of flag
names (canonical snake_case or C++ enum names); in addition to the earlier
flags, the schema aliases ``action_absolute``, ``team_orient``,
``invert_condition`` and ``touch_snapshot`` are accepted.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch

__all__ = [
    "RLTrainEnv",
    "TrainStepperWrapper",
    "StepResult",
    "compute_gae",
    "team_reward",
    "flatten_obs",
    "flatten_obs_generic",
    "obs_output_scopes",
    "seat_batch_obs",
    "seat_major",
    "PER_PLAYER",
    "SHARED",
    "loss_mask",
    "bootstrap_mask",
]

_OBS_PROFILES = ("raw_flat", "nexto", "nexto_packed")
_REWARD_PROFILES = ("nexto", "zero")
_RESET_PROFILES = ("default", "none")
_ACTION_PROFILES = ("continuous", "discrete")
_SEATS = 2
_RAW_FLAT_FEATURES = 81
_NEXTO_Q_FEATURES = 32
_NEXTO_KV_TOKENS = 37
_NEXTO_KV_FEATURES = 24
_NEXTO_KV_FLAT = _NEXTO_KV_TOKENS * _NEXTO_KV_FEATURES  # 888
_NEXTO_FLAT_FEATURES = _NEXTO_Q_FEATURES + _NEXTO_KV_FLAT  # 920
# Nexto's packed KV: 3 entity tokens x 24 features + 34 boost-pad tokens x 5
# fields (yaw-local pos xyz, size, active).
_NEXTO_PACKED_KV_FEATURES = 3 * _NEXTO_KV_FEATURES + 34 * 5  # 242
_NEXTO_PACKED_FLAT_FEATURES = _NEXTO_Q_FEATURES + _NEXTO_PACKED_KV_FEATURES  # 274
_ACTION_WIDTH = 8
_UNSET = object()
_MISSING = object()

# Constructor defaults mirror cuda/rl_binding.h exactly.
_TRAINER_DEFAULTS: dict[str, Any] = {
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
}
_TRAINER_ARG_NAMES = tuple(_TRAINER_DEFAULTS)
_NULLABLE_TRAINER_ARGS = frozenset(
    {"action_table", "obs_spec", "reward_spec", "reset_spec", "action_spec"}
)
_ENV_ALIASES = {
    "soccar": "soccar_dir",
    "soccar_path": "soccar_dir",
    "n_envs": "count",
    "num_envs": "count",
    "n_env": "count",
}
_PROFILE_KWARG_METHODS = (
    "train_stepper_kwargs",
    "trainer_kwargs",
    "to_trainer_kwargs",
    "env_kwargs",
    "stepper_kwargs",
    "trainer_env_kwargs",
)
_RUNTIME_KWARG_METHODS = (
    "runtime_kwargs",
    "runtime_updates",
    "live_kwargs",
    "live_updates",
    "runtime_overrides",
    "get_runtime_kwargs",
    "get_runtime_updates",
    "runtime_trainer_kwargs",
)
_RUNTIME_MAPPING_KEYS = (
    "reward_weights",
    "reward_term_weights",
    "term_weights",
    "reset_weights",
    "reset_sampling_weights",
    "kickoff_weight",
    "reset_kickoff_weight",
    "rebuild_required",
    "requires_rebuild",
    "needs_rebuild",
    "structural_change",
    "structural_changes",
    "rebuild_reasons",
)
_PROFILE_NESTED_KEYS = (
    "env",
    "env_config",
    "stepper",
    "stepper_config",
    "trainer_env",
    "trainer",
    "training",
    "train",
    "ppo",
    "cli",
    "defaults",
    "hyperparams",
    "trainer_defaults",
    "train_config",
)


def _load_rl_profile_module():
    """Lazily import ``python.rl_profile``; return None when it does not exist."""
    try:
        return importlib.import_module("python.rl_profile")
    except ModuleNotFoundError as exc:
        if exc.name in ("python.rl_profile", "rl_profile"):
            return None
        raise


def _attr_or_call(obj: Any, name: str, default: Any = _MISSING) -> Any:
    try:
        value = getattr(obj, name)
    except AttributeError:
        return default
    if callable(value):
        try:
            value = value()
        except TypeError:
            return default
    return value


def _call_profile_mapping_method(obj: Any, name: str) -> Any:
    try:
        attr = getattr(obj, name)
    except AttributeError:
        return None
    if not callable(attr):
        return dict(attr) if isinstance(attr, Mapping) else None
    for args, kwargs in (((), {"action_table": None}), ((), {})):
        try:
            result = attr(*args, **kwargs)
        except TypeError:
            continue
        if isinstance(result, Mapping):
            return dict(result)
    return None


def _profile_raw_mapping(profile: Any) -> dict[str, Any]:
    if profile is None:
        return {}
    if isinstance(profile, Mapping):
        raw = dict(profile)
    else:
        raw = {}
        for name in ("cli_defaults", "trainer_defaults", "training_kwargs",
                     "train_defaults", "train_args"):
            value = _attr_or_call(profile, name)
            if isinstance(value, Mapping):
                raw.update(value)
        for name in _PROFILE_KWARG_METHODS:
            value = _call_profile_mapping_method(profile, name)
            if value:
                for key, item in value.items():
                    raw.setdefault(key, item)
                break
        if not raw:
            module = _load_rl_profile_module()
            if module is not None:
                for name in ("trainer_kwargs", "train_stepper_kwargs",
                             "profile_trainer_kwargs", "env_kwargs"):
                    fn = getattr(module, name, None)
                    if not callable(fn):
                        continue
                    try:
                        value = fn(profile, action_table=None) if name == "train_stepper_kwargs" else fn(profile)
                    except TypeError:
                        continue
                    if isinstance(value, Mapping):
                        raw = dict(value)
                        break
        attr_keys = list(_TRAINER_DEFAULTS) + [
            "soccar_dir", "soccar", "count", "n_envs", "num_envs", "n_env",
            "action_table", *_RUNTIME_MAPPING_KEYS,
        ]
        for key in attr_keys:
            if key not in raw:
                value = _attr_or_call(profile, key)
                if value is not _MISSING:
                    raw[key] = value
        if not raw:
            value = _attr_or_call(profile, "to_dict")
            if isinstance(value, Mapping):
                raw = dict(value)
    merged: dict[str, Any] = {}
    for key in _PROFILE_NESTED_KEYS:
        sub = raw.get(key)
        if isinstance(sub, Mapping):
            for k, v in sub.items():
                merged.setdefault(k, v)
    for key, value in raw.items():
        if key not in _PROFILE_NESTED_KEYS:
            merged[key] = value
    return merged


def _materialize_action_table(value: Any) -> Any:
    if value is None or isinstance(value, torch.Tensor):
        return value
    if isinstance(value, Mapping):
        for key in ("rows", "table", "data", "values", "action_table"):
            if key in value:
                value = value[key]
                break
        if isinstance(value, torch.Tensor):
            return value
    return torch.as_tensor(value, dtype=torch.float32)


def _place_action_table(value: Any, device: torch.device | None) -> Any:
    if value is None or device is None:
        return value
    return torch.as_tensor(value).to(device=device, dtype=torch.float32).contiguous()


def _normalize_env_profile_raw(raw: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(raw)
    for alias, target in _ENV_ALIASES.items():
        if alias in out and out.get(target) is None:
            out[target] = out[alias]
    specs = out.get("specs")
    if isinstance(specs, Mapping):
        for prefix in ("obs", "reward", "reset", "action"):
            if prefix in specs:
                out.setdefault(f"{prefix}_spec", specs[prefix])
    for prefix in ("obs", "reward", "reset", "action"):
        value = out.get(prefix)
        if isinstance(value, str):
            out.setdefault(f"{prefix}_profile", value)
        elif isinstance(value, Mapping):
            prof = value.get("profile", value.get("name"))
            if isinstance(prof, str):
                out.setdefault(f"{prefix}_profile", prof)
            spec = value.get("spec")
            if spec is not None:
                out.setdefault(f"{prefix}_spec", spec)
            if prefix == "action":
                table = value.get("action_table", value.get("table"))
                if table is not None:
                    out.setdefault("action_table", table)
                if spec is None and prof is None and "table" not in value \
                        and "action_table" not in value and "kind" in value:
                    out.setdefault("action_spec", value)
            elif spec is None and prof is None and any(
                k in value for k in ("outputs", "terms", "scenarios")
            ):
                out.setdefault(f"{prefix}_spec", value)
        elif value is not None and prefix != "action" and (
            hasattr(value, "to_dict") or hasattr(value, "__dataclass_fields__")
        ):
            out.setdefault(f"{prefix}_spec", value)
    return out


def _env_config_from_profile(profile: Any) -> dict[str, Any]:
    raw = _normalize_env_profile_raw(_profile_raw_mapping(profile))
    cfg: dict[str, Any] = {}
    for name in ("soccar_dir", "count"):
        if raw.get(name) is not None:
            cfg[name] = raw[name]
    for name in _TRAINER_ARG_NAMES:
        if name not in raw:
            continue
        value = raw[name]
        if value is None and name not in _NULLABLE_TRAINER_ARGS:
            continue
        cfg[name] = value
    if "action_table" in cfg:
        cfg["action_table"] = _materialize_action_table(cfg["action_table"])
    return cfg


def resolve_profile_object(profile: Any, spec: Any) -> Any:
    """Resolve a callable or ``module:attr`` / ``module.attr`` spec.

    String specs are first offered to ``profile.resolve_object`` when
    available, then imported lazily. Callables (including classes) are
    returned unchanged; mappings may carry ``type``/``target``/``factory``
    and optional ``kwargs``.
    """
    if spec is None:
        return None
    if isinstance(spec, str):
        resolver = getattr(profile, "resolve_object", None)
        if callable(resolver):
            resolved = resolver(spec)
            if resolved is not None:
                return resolved
        module_name, _, attr_path = spec.partition(":")
        if not attr_path:
            module_name, _, attr_path = spec.rpartition(".")
        if not module_name or not attr_path:
            raise ValueError(f"cannot resolve object spec {spec!r}")
        target: Any = importlib.import_module(module_name)
        for part in attr_path.split("."):
            target = getattr(target, part)
        return target
    return spec


_RUNTIME_REBUILD_KEYS = (
    "rebuild_required",
    "requires_rebuild",
    "needs_rebuild",
    "structural_change",
    "requires_env_rebuild",
)
_RUNTIME_REBUILD_DETAIL_KEYS = (
    "structural_changes",
    "rebuild_reasons",
    "structural_fields",
    "rebuild_reason",
    "changed_fields",
)


def _truthy_flag(value: Any) -> bool:
    if callable(value):
        try:
            value = value()
        except TypeError:
            return False
    return bool(value)


def _rebuild_indication(source: Any) -> str | None:
    if source is None:
        return None
    if isinstance(source, Mapping):
        for key in _RUNTIME_REBUILD_KEYS:
            if key in source and _truthy_flag(source[key]):
                return f"{key}={source[key]!r}"
        for key in _RUNTIME_REBUILD_DETAIL_KEYS:
            value = source.get(key)
            if _truthy_flag(value):
                return f"{key}={value!r}"
        return None
    for key in _RUNTIME_REBUILD_KEYS:
        value = _attr_or_call(source, key)
        if value is not _MISSING and _truthy_flag(value):
            return f"{key}={value!r}"
    for key in _RUNTIME_REBUILD_DETAIL_KEYS:
        value = _attr_or_call(source, key)
        if value is not _MISSING and _truthy_flag(value):
            return f"{key}={value!r}"
    return None


def _runtime_live_mapping(profile: Any) -> tuple[dict[str, Any], str | None]:
    """Extract live-update kwargs and any structural rebuild indication."""
    if profile is None:
        return {}, None
    rebuild = _rebuild_indication(profile)
    raw: dict[str, Any] = {}
    if isinstance(profile, Mapping):
        raw = dict(profile)
    else:
        split = getattr(profile, "split_live_update", None)
        if callable(split):
            try:
                result = split()
            except TypeError:
                result = _MISSING
            if isinstance(result, Mapping):
                raw = dict(result)
            elif isinstance(result, (tuple, list)):
                for index, item in enumerate(result):
                    if index == 0 and isinstance(item, Mapping):
                        raw = dict(item)
                    elif index > 0 and item is not None and item is not False:
                        if isinstance(item, bool):
                            rebuild = rebuild or f"split_live_update[{index}]={item!r}"
                        elif isinstance(item, Mapping):
                            rebuild = rebuild or _rebuild_indication(item)
                            if _truthy_flag(item):
                                rebuild = rebuild or f"split_live_update[{index}]={item!r}"
                        elif isinstance(item, (list, tuple)) and item:
                            rebuild = rebuild or f"split_live_update[{index}]={item!r}"
                        elif isinstance(item, str) and item:
                            rebuild = rebuild or f"split_live_update[{index}]={item!r}"
        if not raw:
            for name in _RUNTIME_KWARG_METHODS:
                value = _attr_or_call(profile, name)
                if isinstance(value, Mapping):
                    raw = dict(value)
                    break
        if not raw:
            module = _load_rl_profile_module()
            if module is not None:
                for name in ("runtime_kwargs", "profile_runtime_kwargs",
                             "runtime_updates", "live_kwargs"):
                    fn = getattr(module, name, None)
                    if callable(fn):
                        try:
                            value = fn(profile)
                        except TypeError:
                            continue
                        if isinstance(value, Mapping):
                            raw = dict(value)
                            break
    merged: dict[str, Any] = {}
    for key in ("runtime", "live", "overrides", "runtime_overrides", "updates"):
        sub = raw.get(key)
        if isinstance(sub, Mapping):
            merged.update(sub)
    for key, value in raw.items():
        if key not in ("runtime", "live", "overrides", "runtime_overrides", "updates"):
            merged[key] = value
    if not isinstance(profile, Mapping):
        for key in _RUNTIME_MAPPING_KEYS:
            if key not in merged:
                value = _attr_or_call(profile, key)
                if value is not _MISSING and value is not None:
                    merged[key] = value
    rebuild = rebuild or _rebuild_indication(merged)

    def _first(*keys: str) -> Any:
        for key in keys:
            value = merged.get(key)
            if value is not None:
                return value
        return None

    reward = _first("reward_weights", "reward_term_weights", "term_weights")
    reset = _first("reset_weights", "reset_sampling_weights")
    kickoff = _first("kickoff_weight", "reset_kickoff_weight")
    reward_group = merged.get("reward")
    if isinstance(reward_group, Mapping):
        if reward is None:
            reward = reward_group.get("weights", reward_group.get("reward_weights"))
    reset_group = merged.get("reset")
    if isinstance(reset_group, Mapping):
        if reset is None:
            reset = reset_group.get("weights", reset_group.get("reset_weights"))
        if kickoff is None:
            kickoff = reset_group.get("kickoff_weight")
    if isinstance(reward, Mapping):
        reward = reward.get("weights", reward.get("reward_weights"))
    if isinstance(reset, Mapping):
        if kickoff is None:
            kickoff = reset.get("kickoff_weight", reset.get("reset_kickoff_weight"))
        reset = reset.get("weights", reset.get("reset_weights"))
    return {"reward_weights": reward, "reset_weights": reset, "kickoff_weight": kickoff}, rebuild


def _load_extension():
    """Import ``rocketsim_cuda_ext`` lazily with a helpful error message."""
    try:
        return importlib.import_module("rocketsim_cuda_ext")
    except ImportError as exc:
        raise ImportError(
            "rocketsim_cuda_ext is required to construct RLTrainEnv; build and "
            "install the CUDA extension on a CUDA machine (for example "
            "`pip install -e . --no-build-isolation`). The pure helpers "
            "(compute_gae, team_reward, flatten_obs, loss_mask, "
            "bootstrap_mask) work without it."
        ) from exc


def _require_tensor(value: Any, name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
    return value


def _flag_as_float(flags: Any, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return flags (uint8/bool/float) as a floating tensor of ``dtype``.

    ``.to`` is a no-op when the tensor already has the requested dtype, so
    passing float tensors costs nothing; uint8 CUDA flags become a single cast
    kernel on device (no host synchronization).
    """
    if not isinstance(flags, torch.Tensor):
        flags = torch.as_tensor(flags)
    return flags.to(dtype=dtype)


def _mask_like(flags: Any, like: torch.Tensor, name: str) -> torch.Tensor:
    """Cast/broadcast a flag tensor to the shape and dtype of ``like``."""
    if not isinstance(flags, torch.Tensor):
        flags = torch.as_tensor(flags, device=like.device)
    if flags.device != like.device or flags.dtype != like.dtype:
        flags = flags.to(device=like.device, dtype=like.dtype)
    if flags.shape != like.shape and flags.shape == like.shape[:-1]:
        # Common case: rewards [T, N, 2] with flags [T, N] (one flag per env).
        flags = flags.unsqueeze(-1)
    if flags.shape != like.shape:
        try:
            flags = torch.broadcast_to(flags, like.shape)
        except RuntimeError as exc:
            raise ValueError(
                f"{name} with shape {tuple(flags.shape)} is not broadcastable to "
                f"the shape of rewards {tuple(like.shape)}"
            ) from exc
    return flags


# ---------------------------------------------------------------------------
# Pure-PyTorch RL helpers
# ---------------------------------------------------------------------------


def bootstrap_mask(
    terminated: torch.Tensor, *, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Return 1.0 where bootstrapping is allowed and 0.0 on goal-terminated steps.

    Uses ``1 - terminated`` (NOT ``1 - done``): truncated (time-limit) steps
    still bootstrap from ``next_values``. This is a device tensor op that
    allocates a new tensor; no host synchronization occurs. Feed uint8 CUDA
    flags directly when possible to avoid extra casts.
    """
    return 1.0 - _flag_as_float(terminated, dtype)


def loss_mask(
    terminated: torch.Tensor,
    truncated: torch.Tensor | None = None,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return 1.0 for live transitions and 0.0 for episode-ending steps.

    ``done = max(terminated, truncated)``; the result is ``1 - done`` cast to
    ``dtype``. For GAE, :func:`compute_gae` applies both the live mask (cutting
    advantage propagation at done steps) and the bootstrap mask (no bootstrap
    on terminated steps) internally; this helper is for PPO/value loss masking
    or logging. It allocates on the flags' device and never synchronizes with
    the host. Dense rollouts with auto-reset need no masking of their policy
    loss for episode-ending steps (those transitions are still valid actions);
    masking matters for padded/batched-episode rollouts.
    """
    term = _flag_as_float(terminated, dtype)
    if truncated is None:
        return 1.0 - term
    trunc = _flag_as_float(truncated, dtype=dtype).to(device=term.device)
    return 1.0 - torch.maximum(term, trunc)


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    next_values: torch.Tensor,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalized advantage estimation with terminated/truncated handling.

    Parameters
    ----------
    rewards, values, next_values:
        Floating tensors of identical shape ``[T, ...]``. The leading
        dimension is time. Examples: ``[T]`` (single stream), ``[T, N]``,
        or ``[T, N, 2]`` (both seats of ``N`` envs, as produced by the example
        trainer). ``values[t]`` is ``V(s_t)``; ``next_values[t]`` is the
        bootstrap value ``V(s_{t+1})`` for transition ``t``.
    terminated, truncated:
        uint8/bool/float flag tensors (1/True means the flag fired), typically
        ``[T, N]`` from ``StepResult.terminated/truncated``. They are cast to
        the reward dtype/device on device and broadcast to the reward shape;
        a flags tensor shaped ``rewards.shape[:-1]`` (e.g. ``[T, N]`` with
        rewards ``[T, N, 2]``) is expanded with a trailing singleton.
    gamma, lam:
        Discount factor and GAE lambda.

    Returns
    -------
    (advantages, returns):
        Both shaped like ``rewards``; ``returns = advantages + values``.

    Recurrence (per trailing element)::

        not_term_t = 1 - terminated_t
        live_t     = 1 - max(terminated_t, truncated_t)
        delta_t    = r_t + gamma * next_values_t * not_term_t - values_t
        adv_t      = delta_t + gamma * lam * live_t * adv_{t+1},  adv_T = 0
        returns_t  = adv_t + values_t

    * Terminated (goal) transitions never bootstrap: ``not_term = 0`` so
      ``next_values_t`` is ignored, and ``live = 0`` stops GAE propagation from
      later steps into this one.
    * Truncated (time-limit) transitions bootstrap from ``next_values_t``
      (``not_term = 1``), because running out of time is not a terminal state.
      ``live = 0`` still cuts the trace so no advantage leaks across the
      auto-reset episode boundary. Callers should pass ``next_values_t =
      V(terminal_obs_t)`` for truncated rows when available (the extension's
      ``collect_final_obs=True``); otherwise ``V(post-reset obs_t)`` from the
      returned observation is the common approximation. Terminated rows never
      use it.
    * Non-done transitions use ``gamma * next_values_t`` and carry GAE across
      steps. For a rollout collected forward, ``next_values[t]`` equals the
      next step's ``values[t+1]`` (or the final bootstrap value at ``T-1``).
    * Both flags firing on the same row is treated as terminated (no
      bootstrap, trace cut); the extension never emits that combination.

    The function is pure PyTorch and differentiable w.r.t. floating inputs.
    Flags are moved/cast once per call; the backward loop runs ``T`` tensor
    ops on the reward device with no host synchronization.
    """
    rewards = _require_tensor(rewards, "rewards")
    values = _require_tensor(values, "values")
    next_values = _require_tensor(next_values, "next_values")
    if not rewards.is_floating_point():
        raise TypeError(
            f"rewards must be a floating tensor, got dtype {rewards.dtype}"
        )
    if values.shape != rewards.shape or next_values.shape != rewards.shape:
        raise ValueError(
            "rewards, values, and next_values must have identical shapes; got "
            f"{tuple(rewards.shape)}, {tuple(values.shape)}, "
            f"{tuple(next_values.shape)}"
        )
    if rewards.ndim < 1:
        raise ValueError("rewards must have a leading time dimension T")
    if values.device != rewards.device or next_values.device != rewards.device:
        raise ValueError(
            "rewards, values, and next_values must be on the same device"
        )
    if not values.is_floating_point() or not next_values.is_floating_point():
        raise TypeError("values and next_values must be floating tensors")

    dtype = torch.promote_types(
        torch.promote_types(rewards.dtype, values.dtype), next_values.dtype
    )
    if rewards.dtype != dtype:
        rewards = rewards.to(dtype)
    if values.dtype != dtype:
        values = values.to(dtype)
    if next_values.dtype != dtype:
        next_values = next_values.to(dtype)

    if rewards.shape[0] == 0:
        return rewards.clone(), rewards + values

    term = _mask_like(terminated, rewards, "terminated")
    trunc = _mask_like(truncated, rewards, "truncated")
    not_term = 1.0 - term
    live = 1.0 - torch.maximum(term, trunc)

    advantages = torch.empty_like(rewards)
    gae = torch.zeros_like(rewards[0])
    gamma_lam = gamma * lam
    time_steps = rewards.shape[0]
    for t in range(time_steps - 1, -1, -1):
        delta = rewards[t] + gamma * next_values[t] * not_term[t] - values[t]
        gae = delta + gamma_lam * live[t] * gae
        advantages[t] = gae
    returns = advantages + values
    return advantages, returns


def team_reward(rewards: torch.Tensor, player: int | torch.Tensor = 0) -> torch.Tensor:
    """Select the per-seat team reward owned by the policy-controlled player.

    ``rewards`` is the extension's float32 ``[N, 2]`` per-player team reward
    tensor (seat 0 blue, seat 1 orange), or any layout ``[..., 2]`` such as a
    rollout buffer ``[T, N, 2]``. Returns ``rewards[..., player]``: shape
    ``[N]`` for the direct ``[N, 2]`` case, ``[T, N]`` for ``[T, N, 2]``.

    Do not sum or average seats. The ``nexto`` reward profile mixes:

    * zero-sum terms (goal event: +10 for the scoring side, -10 for the other),
      which must stay opposite for the two policies; and
    * shared ``Both`` shaping terms (ball velocity toward goal, touches,
      pickups, boost burn, zone position, slow-ball whiff), which each seat
      receives evaluated for its own team and are generally NOT negatives of
      each other.

    So ``rewards[:, 0] == -rewards[:, 1]`` holds only for purely zero-sum terms
    (e.g. the goal term with `--reward-profile zero` or a single zero-sum term
    spec). Train each seat on its own reward: ``team_reward(r, 0)`` for blue,
    ``team_reward(r, 1)`` for orange. In self-play where one shared policy
    controls both seats, flatten both seats (``rewards.reshape(-1)``) so each
    seat gets its own team reward.

    ``player`` may be ``0``/``1`` or an integer tensor of shape
    ``rewards.shape[:-1]`` selecting the seat per element (for mixed
    opponent/self-play batches); the tensor path uses ``gather`` on device.
    """
    if not isinstance(rewards, torch.Tensor):
        raise TypeError(
            f"rewards must be a torch.Tensor, got {type(rewards).__name__}"
        )
    if rewards.ndim < 1 or rewards.shape[-1] != _SEATS:
        raise ValueError(
            "rewards must have a trailing dimension of 2 (seat 0 blue, seat 1 "
            f"orange); got shape {tuple(rewards.shape)}"
        )
    if isinstance(player, bool):
        raise ValueError("player must be 0, 1, or an integer seat-index tensor")
    if isinstance(player, int):
        if player not in (0, 1):
            raise ValueError(f"player must be 0 or 1, got {player}")
        return rewards[..., player]
    if not isinstance(player, torch.Tensor):
        raise TypeError(
            f"player must be an int or integer tensor, got {type(player).__name__}"
        )
    if player.is_floating_point() or player.is_complex() or player.dtype == torch.bool:
        raise ValueError("player tensor must have an integer dtype")
    if player.shape != rewards.shape[:-1]:
        raise ValueError(
            f"player tensor shape {tuple(player.shape)} must equal "
            f"rewards.shape[:-1] = {tuple(rewards.shape[:-1])}"
        )
    seats = player.to(device=rewards.device, dtype=torch.long)
    return rewards.gather(-1, seats.unsqueeze(-1)).squeeze(-1)


def flatten_obs(
    obs_dict: Mapping[str, torch.Tensor],
    mode: str = "nexto",
    player: int | None = None,
) -> torch.Tensor:
    """Flatten structured observation dicts for a flat MLP policy.

    Pure PyTorch reshape/concatenate on the observation device; no host sync
    (no ``.cpu()``/``.item()``/``.tolist()``). Returns a float tensor
    ``[N, 2, F]`` (both seats) or ``[N, F]`` when ``player`` selects a seat.
    Seat 0 is blue, seat 1 is orange; ``N = count`` parallel arenas.

    ``mode="raw_flat"``
        ``obs_dict["raw_flat"]`` has shape ``[N, 2, 81]`` (per player: ball
        pos/vel/ang_vel 9, self car 19, opponent car 19, 34 boost-pad
        cooldowns). Returns a zero-copy reshape view ``[N, 2, 81]``.

    ``mode="nexto"``
        ``obs_dict["q"]`` has shape ``[N, 2, 32]`` (24 self features +
        8 previous-action features) and ``obs_dict["kv"]`` has shape
        ``[N, 2, 37, 24]`` (37 entity tokens x 24 features; token 0/1 cars,
        token 2 ball, tokens 3..36 boost pads). Returns
        ``torch.cat([q, kv.reshape(N, 2, 888)], dim=-1)`` of shape
        ``[N, 2, 920]``: per seat features are ``q[0:32]`` followed by the
        token-major flattened ``kv``. This allocates one new cat buffer on the
        obs device (one GPU kernel, no sync).

    ``mode="nexto_packed"``
        The layout of the built-in ``obs_profile="nexto_packed"``:
        ``obs_dict["q"]`` is float32 ``[N, 2, 32]`` and ``obs_dict["kvp"]`` is
        float32 ``[N, 2, 242]``. ``kvp`` is Nexto's packed KV: the three
        entity tokens (car, car, ball) x 24 features followed by 34 boost-pad
        tokens x 5 fields (indices ``[5, 6, 7, 20, 21]`` of the old 24-feature
        pad token: yaw-local position xyz, size, active). Returns
        ``torch.cat([q, kvp], dim=-1)`` of shape ``[N, 2, 274]``. For the same
        values this is bit-exact equal to the ``nexto`` ``[N, 2, 920]``
        result with its last 888 features passed through the overlay's
        ``rl_arch.py::pack_kv``. Inputs must both be float32 on the same
        device with the same batch size ``N``. Allocates one new cat buffer on
        the obs device (one GPU kernel, no sync).

    Built-in modes return only the profile's own outputs. When an ``obs_spec``
    appends custom outputs (for example ``"state"`` next to ``q``/``kvp``),
    use :func:`flatten_obs_generic` or ``RLTrainEnv.flatten_obs`` in its
    default ``"custom"`` mode to include them.

    Reshape ``[N, 2, F]`` to ``[N*2, F]`` (a view) to run one MLP over both
    seats of all envs, or select ``player=0`` / ``player=1`` (a zero-copy
    slice ``[N, F]``) for a single-seat-per-env setup. The returned view for
    ``raw_flat`` aliases the extension's persistent obs storage; clone/copy it
    before calling ``step`` again if you need to keep it. The ``nexto`` and
    ``nexto_packed`` outputs are freshly allocated cat buffers; their player
    slices are zero-copy views into that new buffer.
    """
    if mode not in _OBS_PROFILES:
        raise ValueError(
            f"unknown obs mode {mode!r} (expected 'raw_flat', 'nexto', or "
            "'nexto_packed')"
        )
    if not isinstance(obs_dict, Mapping):
        raise TypeError("obs_dict must be a mapping of output name -> tensor")
    if mode == "raw_flat":
        if "raw_flat" not in obs_dict:
            raise KeyError(
                "obs dict has no 'raw_flat' output; available outputs: "
                f"{sorted(obs_dict.keys())}"
            )
        raw = _require_tensor(obs_dict["raw_flat"], "obs['raw_flat']")
        if raw.ndim != 3 or raw.shape[1] != _SEATS or raw.shape[2] != _RAW_FLAT_FEATURES:
            raise ValueError(
                "raw_flat obs must have shape [N, 2, 81]; got "
                f"{tuple(raw.shape)}"
            )
        flat = raw.reshape(raw.shape[0], _SEATS, _RAW_FLAT_FEATURES)
    elif mode == "nexto":
        missing = [k for k in ("q", "kv") if k not in obs_dict]
        if missing:
            raise KeyError(
                f"obs dict is missing {missing}; available outputs: "
                f"{sorted(obs_dict.keys())}"
            )
        q = _require_tensor(obs_dict["q"], "obs['q']")
        kv = _require_tensor(obs_dict["kv"], "obs['kv']")
        if q.ndim != 3 or q.shape[1] != _SEATS or q.shape[2] != _NEXTO_Q_FEATURES:
            raise ValueError(
                f"q obs must have shape [N, 2, 32]; got {tuple(q.shape)}"
            )
        if (
            kv.ndim != 4
            or kv.shape[1] != _SEATS
            or kv.shape[2] != _NEXTO_KV_TOKENS
            or kv.shape[3] != _NEXTO_KV_FEATURES
        ):
            raise ValueError(
                f"kv obs must have shape [N, 2, 37, 24]; got {tuple(kv.shape)}"
            )
        if q.shape[0] != kv.shape[0]:
            raise ValueError(
                f"q and kv batch sizes differ: {q.shape[0]} vs {kv.shape[0]}"
            )
        if q.device != kv.device:
            raise ValueError(
                f"q and kv must be on the same device: {q.device} vs {kv.device}"
            )
        n = q.shape[0]
        flat = torch.cat([q, kv.reshape(n, _SEATS, _NEXTO_KV_FLAT)], dim=-1)
    elif mode == "nexto_packed":
        missing = [k for k in ("q", "kvp") if k not in obs_dict]
        if missing:
            raise KeyError(
                "obs dict for mode 'nexto_packed' is missing "
                f"{missing}; available outputs: {sorted(obs_dict.keys())}"
            )
        q = _require_tensor(obs_dict["q"], "obs['q']")
        kvp = _require_tensor(obs_dict["kvp"], "obs['kvp']")
        if q.dtype != torch.float32:
            raise ValueError(
                f"q obs for nexto_packed must be float32; got {q.dtype}"
            )
        if kvp.dtype != torch.float32:
            raise ValueError(
                f"kvp obs for nexto_packed must be float32; got {kvp.dtype}"
            )
        if q.ndim != 3 or q.shape[1] != _SEATS or q.shape[2] != _NEXTO_Q_FEATURES:
            raise ValueError(
                f"q obs must have shape [N, 2, 32]; got {tuple(q.shape)}"
            )
        if (
            kvp.ndim != 3
            or kvp.shape[1] != _SEATS
            or kvp.shape[2] != _NEXTO_PACKED_KV_FEATURES
        ):
            raise ValueError(
                "kvp obs must have shape [N, 2, 242]; got "
                f"{tuple(kvp.shape)}"
            )
        if q.shape[0] != kvp.shape[0]:
            raise ValueError(
                f"q and kvp batch sizes differ: {q.shape[0]} vs {kvp.shape[0]}"
            )
        if q.device != kvp.device:
            raise ValueError(
                f"q and kvp must be on the same device: {q.device} vs {kvp.device}"
            )
        flat = torch.cat([q, kvp], dim=-1)
    if player is None:
        return flat
    if isinstance(player, bool) or not isinstance(player, int) or player not in (0, 1):
        raise ValueError("player must be None, 0 (blue), or 1 (orange)")
    return flat[:, player]


PER_PLAYER = "per_player"
SHARED = "shared"


def _scope_name(value: Any) -> str | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return {0: SHARED, 1: PER_PLAYER}.get(value)
    if isinstance(value, str):
        key = value.strip().lower()
        if key in ("per_player", "kperplayer"):
            return PER_PLAYER
        if key in ("shared", "kshared"):
            return SHARED
    return None


def _spec_mapping(spec: Any) -> Mapping[str, Any] | None:
    if spec is None:
        return None
    if isinstance(spec, Mapping):
        return spec
    to_dict = getattr(spec, "to_dict", None)
    if callable(to_dict):
        data = to_dict()
        if isinstance(data, Mapping):
            return data
    return None


def _spec_scopes(spec: Mapping[str, Any]) -> dict[str, str]:
    outputs = spec.get("outputs") or []
    names = [o.get("name") if isinstance(o, Mapping) else None for o in outputs]
    scopes: dict[str, str] = {}
    for section in spec.get("sections") or []:
        if not isinstance(section, Mapping):
            continue
        oid = section.get("output_id")
        scope = _scope_name(section.get("scope"))
        if isinstance(oid, bool) or not isinstance(oid, int) or scope is None:
            continue
        if 0 <= oid < len(names) and names[oid] is not None:
            if scopes.get(names[oid]) != PER_PLAYER:
                scopes[names[oid]] = scope
    return scopes


def obs_output_scopes(
    names: Sequence[str],
    shapes: Mapping[str, Sequence[int]],
    obs_spec: Any = None,
    seats: int = _SEATS,
) -> dict[str, str]:
    """Return ``name -> "per_player" | "shared"`` for every obs output.

    Built-in profiles are all per-player (``[N, P, ...]``). For a custom
    ``obs_spec`` the scope comes from the sections writing each output; an
    output with no scoped section falls back to its shape (seat axis ``P`` at
    dim 1 means per-player). Shared outputs have no seat axis (``[N, ...]``).
    """
    spec = _spec_mapping(obs_spec)
    scopes = _spec_scopes(spec) if spec is not None else {}
    for name in names:
        if name in scopes:
            continue
        shape = tuple(shapes[name])
        per_player = spec is None or (len(shape) >= 2 and shape[1] == seats)
        scopes[name] = PER_PLAYER if per_player else SHARED
    return {name: scopes[name] for name in names}


def seat_major(tensor: torch.Tensor, scope: str, seats: int = _SEATS) -> torch.Tensor:
    """View an output as ``[N, P, ...]``; shared outputs are broadcast to every seat."""
    if scope == PER_PLAYER:
        if tensor.ndim < 2 or tensor.shape[1] != seats:
            raise ValueError(
                f"per-player obs output must be [N, {seats}, ...]; got "
                f"{tuple(tensor.shape)}"
            )
        return tensor
    if scope != SHARED:
        raise ValueError(f"unknown obs scope {scope!r}")
    return tensor.unsqueeze(1).expand(tensor.shape[0], seats, *tensor.shape[1:])


def flatten_obs_generic(
    obs_dict: Mapping[str, torch.Tensor],
    scopes: Mapping[str, str],
    names: Sequence[str] | None = None,
    seats: int = _SEATS,
) -> torch.Tensor:
    """Flatten any obs dict to ``[N, P, F]`` in ``names`` order.

    Each output is flattened per seat after ``seat_major``; shared outputs are
    repeated for every seat. A single per-player output is a zero-copy view;
    otherwise one concatenated buffer is allocated. For ``raw_flat``,
    ``nexto`` and ``nexto_packed`` this matches :func:`flatten_obs` when given
    that profile's outputs in order (``q``, ``kvp`` for ``nexto_packed``).
    Unlike :func:`flatten_obs`, it also accepts custom appended outputs such
    as ``state`` from an ``obs_spec`` and concatenates them after the packed
    features in ``names`` order, repeating shared outputs per seat. No host
    sync.
    """
    if not isinstance(obs_dict, Mapping):
        raise TypeError("obs_dict must be a mapping of output name -> tensor")
    names = list(obs_dict.keys()) if names is None else list(names)
    if not names:
        raise ValueError("obs dict has no outputs to flatten")
    parts = []
    for name in names:
        tensor = _require_tensor(obs_dict[name], f"obs[{name!r}]")
        major = seat_major(tensor, scopes[name], seats)
        parts.append(major.reshape(major.shape[0], seats, -1))
    if len(parts) == 1:
        return parts[0]
    return torch.cat(parts, dim=-1)


def seat_batch_obs(
    obs_dict: Mapping[str, torch.Tensor],
    scopes: Mapping[str, str],
    seats: int = _SEATS,
) -> dict[str, torch.Tensor]:
    """Fold every output to ``[N * P, ...]`` (env-major, seat-minor rows).

    Rows line up with ``flatten_obs(...).reshape(N * P, F)``; shared outputs
    are repeated for each seat so dict-native models see one row per agent.
    Every output is folded independently, so ``nexto_packed`` gives ``q`` as
    ``[N * P, 32]`` and ``kvp`` as ``[N * P, 242]`` (plus any appended
    ``obs_spec`` outputs such as ``state`` as ``[N * P, S]``); the packed
    layout itself is not concatenated here.
    """
    out = {}
    for name, tensor in obs_dict.items():
        major = seat_major(tensor, scopes[name], seats)
        out[name] = major.reshape(major.shape[0] * seats, *major.shape[2:])
    return out


# ---------------------------------------------------------------------------
# Environment wrapper
# ---------------------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class StepResult:
    """Typed result of :meth:`RLTrainEnv.step`.

    All fields are the extension's persistent CUDA views; no copy or cast is
    performed by the wrapper:

    * ``obs``: dict mapping output name to float32 CUDA tensor. Shapes per
      profile: ``raw_flat`` -> ``{"raw_flat": [N, 2, 81]}``; ``nexto`` ->
      ``{"q": [N, 2, 32], "kv": [N, 2, 37, 24]}``; ``nexto_packed`` ->
      ``{"q": [N, 2, 32], "kvp": [N, 2, 242]}`` where ``kvp`` is Nexto's
      packed KV (bit-exact with the old ``kv`` through ``pack_kv``; 3 entity
      tokens x 24 + 34 pads x 5 fields). An ``obs_spec`` may append custom
      outputs (for example a ``state`` tensor) after the profile's outputs.
      For done rows (auto-reset) this is the POST-reset observation.
    * ``rewards``: float32 CUDA ``[N, 2]`` per-player team rewards (seat 0
      blue, seat 1 orange); use :func:`team_reward` to select a seat.
    * ``terminated``: uint8 CUDA ``[N]``, 1 on a goal (no bootstrap).
    * ``truncated``: uint8 CUDA ``[N]``, 1 on a time limit without a goal
      (bootstrap from ``next_values``, no GAE carry into the next episode).
    * ``done``: uint8 CUDA ``[N]``, ``terminated | truncated``.

    The uint8 flags are kept as-is (no per-step cast). Calling ``.bool()``,
    ``.float()``, :meth:`loss_mask`, :func:`bootstrap_mask`, or
    :func:`loss_mask` allocates one new CUDA tensor via a device kernel and
    never synchronizes the host; cache the result if it is reused. For GAE,
    pass the uint8 flags straight to :func:`compute_gae`, which performs the
    cast once per rollout.
    """

    obs: dict[str, torch.Tensor]
    rewards: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    done: torch.Tensor

    def loss_mask(self, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Convenience: ``loss_mask(self.terminated, self.truncated)``."""
        return loss_mask(self.terminated, self.truncated, dtype=dtype)


class RLTrainEnv:
    """Thin wrapper around ``rocketsim_cuda_ext.TrainStepper``.

    The extension is imported lazily on construction. The constructor forwards
    every argument verbatim to ``TrainStepper`` with the same names and
    defaults as the C++ binding (see cuda/rl_binding.h)::

        TrainStepper(soccar_dir, count, device_index=0, seed=0,
                     obs_profile="raw_flat", reward_profile="nexto",
                     reset_profile="default", action_profile="continuous",
                     action_table=None, ticks=8, max_episode_steps=900,
                     max_steps_since_touch=225, collect_final_obs=False,
                     obs_spec=None, reward_spec=None, reset_spec=None,
                     action_spec=None, physics="rocketsim")

    Profiles:
      * ``obs_profile``: ``"raw_flat"`` (``[N,2,81]``), ``"nexto"``
        (``q [N,2,32]``, ``kv [N,2,37,24]``; flattened ``[N,2,920]``) or
        ``"nexto_packed"`` (``q [N,2,32]``, ``kvp [N,2,242]``; flattened
        ``[N,2,274]``). ``nexto_packed`` is Nexto's KV pre-packed in the
        engine (3 entity tokens x 24 features + 34 boost pads x 5 fields);
        for the same values ``q`` and ``kvp`` are bit-exact with ``q`` and
        the overlay's ``pack_kv(kv)``. It supports appended ``obs_spec``
        outputs such as ``state`` exactly like ``nexto``.
      * ``reward_profile``: ``"nexto"`` or ``"zero"`` (still terminates and
        truncates).
      * ``reset_profile``: ``"default"`` or ``"none"``.
      * ``action_profile``: ``"continuous"`` (actions float32 ``[N,2,8]`` in
        ``[-1,1]``; channels ``[throttle, steer, pitch, yaw, roll, jump,
        boost, handbrake]``; jump/boost/handbrake are pressed iff raw > 0.5)
        or ``"discrete"`` (contiguous CUDA ``[N,2]`` row indices, ``int32`` or
        ``int64``, into ``action_table``, a contiguous float32 CUDA
        ``[rows, 8]`` tensor).
      * ``collect_final_obs``: allocate ``terminal_obs`` holding the exact
        pre-reset terminal state for done rows. Use it to bootstrap truncated
        transitions from ``V(terminal_obs)``; see :func:`compute_gae`.
      * ``obs_spec``, ``reward_spec``, ``reset_spec``, ``action_spec``:
        optional custom schemas as dicts or objects with ``to_dict()``. A
        non-None spec replaces the matching ``*_profile`` (which is then
        ignored); ``None`` preserves profile behavior. Parsing happens once in
        the constructor using the binding's strict schema parser; the step
        path is unchanged. Discrete ``action_spec`` still requires
        ``action_table`` with rows matching the spec. The wrapper stores and
forwards the original objects unchanged.
      * ``physics``: ``"rocketsim"`` matches the original simulator;
        ``"real_game"`` uses the jump, flip, boost and wheel timing measured
        in the live game.

    ``reset()``/``set_state()`` refresh ``obs`` immediately from the updated
    state on the current stream. With ``collect_final_obs=True`` they zero
    ``terminal_obs`` and ``reset_mask`` for all rows, as does construction.
    Live reset sampling weights can be read with :meth:`reset_weights` and
    changed without graph recapture with :meth:`set_reset_weights`.
    Live reward-term weights can be read with :meth:`reward_weights` and
    changed without graph recapture with :meth:`set_reward_weights`.

    Termination/truncation and auto-reset semantics are documented in the
    module docstring and on :class:`StepResult`. Returned tensors are
    persistent extension views; do not retain them across steps without
    copying.

    Example::

        env = RLTrainEnv(soccar_dir, count=64, obs_profile="nexto")
        result = env.step(controls)          # controls float32 CUDA [64, 2, 8]
        flat = env.flatten_obs(result.obs)   # [64, 2, 920], no host sync
        blue_rewards = team_reward(result.rewards, player=0)  # [64]
        stats = env.pop_stats()              # syncs: copies device stats

        packed = RLTrainEnv(soccar_dir, count=64, obs_profile="nexto_packed")
        result = packed.step(controls)
        # result.obs: {"q": [64, 2, 32], "kvp": [64, 2, 242]}
        flat = packed.flatten_obs()          # [64, 2, 274], no host sync
        seat0 = packed.flatten_obs(player=0) # [64, 274] view, no host sync
    """

    def __init__(
        self,
        soccar_dir: Any = _UNSET,
        count: Any = _UNSET,
        device_index: Any = _UNSET,
        seed: Any = _UNSET,
        obs_profile: Any = _UNSET,
        reward_profile: Any = _UNSET,
        reset_profile: Any = _UNSET,
        action_profile: Any = _UNSET,
        action_table: Any = _UNSET,
        ticks: Any = _UNSET,
        max_episode_steps: Any = _UNSET,
        max_steps_since_touch: Any = _UNSET,
        collect_final_obs: Any = _UNSET,
        obs_spec: Any = _UNSET,
        reward_spec: Any = _UNSET,
        reset_spec: Any = _UNSET,
        action_spec: Any = _UNSET,
        physics: Any = _UNSET,
        profile: Any = None,
    ) -> None:
        cfg: dict[str, Any] = dict(_TRAINER_DEFAULTS)
        if profile is not None:
            cfg.update(_env_config_from_profile(profile))
        explicit = {
            "soccar_dir": soccar_dir,
            "count": count,
            "device_index": device_index,
            "seed": seed,
            "obs_profile": obs_profile,
            "reward_profile": reward_profile,
            "reset_profile": reset_profile,
            "action_profile": action_profile,
            "action_table": action_table,
            "ticks": ticks,
            "max_episode_steps": max_episode_steps,
            "max_steps_since_touch": max_steps_since_touch,
            "collect_final_obs": collect_final_obs,
            "obs_spec": obs_spec,
            "reward_spec": reward_spec,
            "reset_spec": reset_spec,
            "action_spec": action_spec,
            "physics": physics,
        }
        for name, value in explicit.items():
            if value is not _UNSET:
                cfg[name] = value
        if cfg.get("soccar_dir") is None:
            raise TypeError(
                "RLTrainEnv() missing required argument: 'soccar_dir' "
                "(pass it directly or supply it via profile)"
            )
        if cfg.get("count") is None:
            raise TypeError(
                "RLTrainEnv() missing required argument: 'count' "
                "(pass it directly or supply it via profile)"
            )
        soccar_dir = cfg["soccar_dir"]
        count = cfg["count"]
        device_index = cfg["device_index"]
        seed = cfg["seed"]
        obs_profile = cfg["obs_profile"]
        reward_profile = cfg["reward_profile"]
        reset_profile = cfg["reset_profile"]
        action_profile = cfg["action_profile"]
        action_table = _place_action_table(
            cfg["action_table"],
            torch.device("cuda", int(device_index))
            if torch.cuda.is_available() else None,
        )
        ticks = cfg["ticks"]
        max_episode_steps = cfg["max_episode_steps"]
        max_steps_since_touch = cfg["max_steps_since_touch"]
        collect_final_obs = cfg["collect_final_obs"]
        obs_spec = cfg["obs_spec"]
        reward_spec = cfg["reward_spec"]
        reset_spec = cfg["reset_spec"]
        action_spec = cfg["action_spec"]
        ext = _load_extension()
        self._ext = ext
        self._soccar_dir = soccar_dir
        self._device_index = device_index
        self._seed = seed
        self._action_table = action_table
        self._ticks = ticks
        self._max_episode_steps = max_episode_steps
        self._max_steps_since_touch = max_steps_since_touch
        self._collect_final_obs = collect_final_obs
        self._obs_profile = obs_profile
        self._reward_profile = reward_profile
        self._reset_profile = reset_profile
        self._action_profile = action_profile
        self._obs_spec = obs_spec
        self._reward_spec = reward_spec
        self._reset_spec = reset_spec
        self._action_spec = action_spec
        self._stepper = ext.TrainStepper(
            soccar_dir,
            count,
            device_index=device_index,
            seed=seed,
            obs_profile=obs_profile,
            reward_profile=reward_profile,
            reset_profile=reset_profile,
            action_profile=action_profile,
            action_table=action_table,
            ticks=ticks,
            max_episode_steps=max_episode_steps,
            max_steps_since_touch=max_steps_since_touch,
            collect_final_obs=collect_final_obs,
            obs_spec=obs_spec,
            reward_spec=reward_spec,
            reset_spec=reset_spec,
            action_spec=action_spec,
            physics=cfg["physics"],
        )

    @classmethod
    def from_profile(cls, profile: Any, **overrides: Any) -> "RLTrainEnv":
        """Build an env from a TrainingProfile/dict/duck-typed profile.

        The profile supplies ``soccar_dir``/``count`` and constructor kwargs
        (specs and profiles are forwarded unchanged; an ``action_table`` given
        as a tensor is forwarded as-is, nested lists are materialized as a
        float32 tensor). Extra keyword ``overrides`` follow the constructor
        names and take precedence over the profile.
        """
        return cls(profile=profile, **overrides)

    # -- lifecycle / stepping ------------------------------------------------

    def reset(self, mask: torch.Tensor | None = None, seed: int | None = None) -> None:
        """Reset all envs (``mask=None``) or envs where ``mask`` is non-zero.

        ``mask`` is an optional CUDA tensor with ``count`` elements (cast to
        uint8; zero keeps an env unchanged). ``seed`` is an optional Python
        int; default increments the stepper's internal seed starting from the
        constructor seed.

        The binding runs the reset kernel followed by the RL observation kernel
        on the current stream, so ``env.obs`` is refreshed immediately from the
        post-reset state (masked-out rows recompute their unchanged state).
        With ``collect_final_obs=True``, ``terminal_obs`` and ``reset_mask``
        are zeroed for all rows on that stream and repopulated only by the
        next step's done rows.
        """
        self._stepper.reset(mask=mask, seed=seed)

    def set_state(
        self,
        ball: torch.Tensor,
        cars: torch.Tensor,
        car_flags: torch.Tensor | None = None,
        pads: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> None:
        """Overwrite env state from exported tensors and reinitialize RL history.

        ``ball`` float32 CUDA ``[N, 9]``; ``cars`` float32 CUDA ``[N, 2, 20]``;
        optional ``car_flags`` int32 CUDA ``[N, 2]``; optional ``pads`` float32
        CUDA ``[N, 34]``; optional ``mask`` CUDA tensor with ``N`` elements
        (zero keeps an env's physics unchanged). RL history is reinitialized
        for every env (the launcher has no mask variant, so masked-out envs
        also get history reinitialized). The RL observation kernel then runs on
        the current stream, so ``env.obs`` immediately reflects the new state.
        With ``collect_final_obs=True``, ``terminal_obs`` and ``reset_mask``
        are zeroed for all rows.
        """
        self._stepper.set_state(
            ball=ball,
            cars=cars,
            car_flags=car_flags,
            pads=pads,
            mask=mask,
        )

    def step(self, actions: torch.Tensor, ticks: int | None = None) -> StepResult:
        """Advance every env by one step and return typed persistent views.

        ``actions`` for continuous profile: contiguous float32 CUDA
        ``[N, 2, 8]``. For discrete profile: contiguous CUDA ``[N, 2]`` row
        indices into the constructor ``action_table`` with dtype ``int32`` or
        ``int64`` (both accepted; the binding stages each dtype into its own
        persistent buffer and caches graphs per ``(ticks, actions dtype)``).
        The wrapper forwards ``actions`` unchanged with no dtype conversion.
        ``ticks`` defaults to the constructor ticks (must be in ``[1, 255]``).

        No casts or copies are performed: flags stay uint8 CUDA tensors and
        observations stay the extension's float32 CUDA views. The returned
        views are overwritten by the next call.
        """
        raw = self._stepper.step(actions, ticks=ticks)
        return StepResult(
            obs=raw["obs"],
            rewards=raw["rewards"],
            terminated=raw["terminated"],
            truncated=raw["truncated"],
            done=raw["done"],
        )

    def set_action_delay(self, delay: int) -> None:
        """Hold the previous action for the first ``delay`` ticks of a step.

        ``delay`` must be in ``[0, ticks)``; 0 (the default) applies every
        action at once. The first action after a reset always applies at once.
        Changing the delay recaptures the CUDA graph on the next step.
        """
        self._stepper.set_action_delay(int(delay))

    def pop_stats(self) -> dict[str, int]:
        """Copy and zero the device stats buffer (this synchronizes the host).

        Returns a dict with keys ``steps``, ``terminated``, ``truncated``,
        ``resets`` and ``ticks`` (Python ints).
        """
        return self._stepper.pop_stats()

    def reset_weights(self) -> dict[str, Any]:
        """Return current live reset sampling weights from the host copy.

        Returns ``{"kickoff_weight": float, "weights": [8 floats]}`` copied
        from the binding's host shadow of the mutable ``DeviceResetParams``
        (no CUDA sync). ``kickoff_weight`` is the effective weight for every
        Kickoff-kind scenario slot; ``weights[i]`` is the weight for scenario
        slot ``i`` (non-kickoff kinds).
        """
        return self._stepper.reset_weights()

    def set_reset_weights(
        self,
        kickoff_weight: float | None = None,
        weights: Any = None,
    ) -> dict[str, Any]:
        """Update live reset sampling weights without recapturing CUDA graphs.

        Forwards to ``TrainStepper.set_reset_weights(kickoff_weight, weights)``
        which validates everything before modifying anything, updates the host
        ``DeviceResetParams`` POD, and copies it asynchronously to the
        persistent device buffer on the current stream; subsequent launches
        (including already captured graphs) read the new weights through the
        unchanged device pointer. Returns the same dict as
        :meth:`reset_weights`.

        * ``kickoff_weight``: optional finite nonnegative float (at most
          ``1e6``) setting ``params.kickoff_weight``, the effective weight of
          every Kickoff-kind scenario slot (slot 0 in the default profile).
        * ``weights``: optional iterable of 0..8 finite nonnegative floats
          (each at most ``1e6``); updates ``params.weights[0..len-1]`` in place
          and leaves trailing entries untouched. A Kickoff-kind slot ignores
          its ``params.weights`` entry and uses ``kickoff_weight`` instead.

        Do not call inside an active CUDA stream capture.
        """
        return self._stepper.set_reset_weights(
            kickoff_weight=kickoff_weight, weights=weights
        )

    def reward_weights(self) -> dict[str, Any]:
        """Return current live reward-term weights from the host copy.

        Returns ``{"term_count": int, "weights": [float, ...]}`` copied from
        the binding's host shadow of the mutable lowered ``RewardConfig``
        (length of ``weights`` equals ``term_count``; no CUDA sync).
        """
        return self._stepper.reward_weights()

    def set_reward_weights(self, weights: Any) -> dict[str, Any]:
        """Update live reward-term weights without recapturing CUDA graphs.

        Forwards to ``TrainStepper.set_reward_weights(weights)``. ``weights``
        must be an iterable of exactly ``reward_weights()["term_count"]``
        finite numbers (stored as float32; negative and zero weights are
        allowed, e.g. shaping or penalty terms). All values and the updated
        ``validate_reward_config`` result are checked before modifying the
        host copy; on validation or async upload failure the previous config
        is preserved/restored. The updated POD is copied to the persistent
        device reward config with ``cudaMemcpyAsync`` on the current stream, so
        subsequent launches (including already captured graphs) read the new
        weights through the unchanged device pointer. Returns the same dict as
        :meth:`reward_weights`.

        Do not call inside an active CUDA stream capture.
        """
        return self._stepper.set_reward_weights(weights)

    def apply_profile_runtime(
        self,
        updates_or_profile: Any = None,
        reward_weights: Any = None,
        reset_weights: Any = None,
        kickoff_weight: float | None = None,
    ) -> dict[str, Any]:
        """Apply live reward/reset sampling overrides from a profile or mapping.

        Live values are extracted from ``updates_or_profile`` (a mapping, a
        TrainingProfile/duck object with ``runtime_kwargs()`` /
        ``split_live_update()`` or runtime attributes). Explicit keyword
        arguments override extracted values. Only live weights are applied,
        through ``stepper.set_reward_weights`` and
        ``stepper.set_reset_weights``; if the profile indicates a structural
        change (``rebuild_required`` and friends), a ``ValueError`` is raised
        before any stepper call because the caller must rebuild the env (e.g.
        ``RLTrainEnv.from_profile(profile)``).

        Returns an info dict with ``updated`` (list of applied field names),
        ``rebuild_required`` (always False on success), ``rebuilt`` (False),
        ``reward_weights`` / ``reset_weights`` (binding result dict or None when
        that family was not updated), ``kickoff_weight`` and ``weights`` (the
        reset values sent, or None).
        """
        live, rebuild = _runtime_live_mapping(updates_or_profile)
        if rebuild:
            raise ValueError(
                "profile indicates structural changes that require rebuilding "
                f"RLTrainEnv ({rebuild}); live reward/reset weight updates cannot "
                "apply them. Rebuild the env from the profile (for example "
                "RLTrainEnv.from_profile(profile)) and then call "
                "apply_profile_runtime(profile)."
            )
        if reward_weights is not None:
            reward = reward_weights
        else:
            reward = live.get("reward_weights")
        if reset_weights is not None:
            reset = reset_weights
        else:
            reset = live.get("reset_weights")
        kickoff = kickoff_weight if kickoff_weight is not None else live.get("kickoff_weight")
        if isinstance(reward, Mapping):
            if "weights" not in reward and "reward_weights" not in reward:
                raise ValueError("reward_weights mapping must contain 'weights'")
            reward = reward.get("weights", reward.get("reward_weights"))
        if isinstance(reset, Mapping):
            if kickoff is None:
                kickoff = reset.get("kickoff_weight", reset.get("reset_kickoff_weight"))
            if "weights" not in reset and "reset_weights" not in reset:
                raise ValueError("reset_weights mapping must contain 'weights'")
            reset = reset.get("weights", reset.get("reset_weights"))
        info: dict[str, Any] = {
            "updated": [],
            "rebuild_required": False,
            "rebuilt": False,
            "reward_weights": None,
            "reset_weights": None,
            "kickoff_weight": kickoff,
            "weights": reset,
        }
        if reward is not None:
            info["reward_weights"] = self.set_reward_weights(reward)
            info["updated"].append("reward_weights")
        if reset is not None or kickoff is not None:
            info["reset_weights"] = self.set_reset_weights(
                kickoff_weight=kickoff, weights=reset
            )
            info["updated"].append("reset_weights")
        return info

    def flatten_obs(
        self,
        obs: Mapping[str, torch.Tensor] | None = None,
        mode: str | None = None,
        player: int | None = None,
    ) -> torch.Tensor:
        """Flatten ``obs`` (default: current ``self.obs``) for a flat MLP.

        ``mode`` defaults to the constructor ``obs_profile``, or ``"custom"``
        when an ``obs_spec`` was given. ``raw_flat``/``nexto``/``nexto_packed``
        use the module function :func:`flatten_obs` (``[N,2,81]`` view,
        ``[N,2,920]`` cat, ``[N,2,274]`` cat). ``"custom"``/``"auto"`` use
        :func:`flatten_obs_generic` over every output in ``obs_names`` order
        with shared outputs repeated per seat; this is also how a
        ``nexto_packed`` env with appended ``obs_spec`` outputs such as
        ``state`` is flattened by default (``q``, ``kvp``, then ``state``).
        No host sync. ``player`` selects a zero-copy ``[N, F]`` seat slice.
        """
        if obs is None:
            obs = self._stepper.obs
        if mode is None:
            mode = "custom" if self._obs_spec is not None else self._obs_profile
        if mode not in ("custom", "auto"):
            return flatten_obs(obs, mode=mode, player=player)
        names = [name for name in self.obs_names if name in obs]
        flat = flatten_obs_generic(obs, self.obs_scopes, names, self.num_players)
        if player is None:
            return flat
        if isinstance(player, bool) or not isinstance(player, int) or not (
            0 <= player < self.num_players
        ):
            raise ValueError(f"player must be None or a seat in [0, {self.num_players})")
        return flat[:, player]

    # -- forwarded read-only properties -------------------------------------

    @property
    def stepper(self):
        """Underlying ``rocketsim_cuda_ext.TrainStepper`` (escape hatch)."""
        return self._stepper

    @property
    def obs(self) -> dict[str, torch.Tensor]:
        """Current observation views; shapes per ``obs_profile``.

        ``raw_flat`` -> ``raw_flat [N, 2, 81]``; ``nexto`` -> ``q [N, 2, 32]``
        and ``kv [N, 2, 37, 24]``; ``nexto_packed`` -> ``q [N, 2, 32]`` and
        ``kvp [N, 2, 242]``. Custom ``obs_spec`` outputs append after these.
        """
        return self._stepper.obs

    @property
    def terminal_obs(self) -> dict[str, torch.Tensor]:
        """Pre-reset terminal observation views for done rows.

        Empty dict unless ``collect_final_obs=True``. Non-done rows are zero
        initially and after explicit ``reset()``/``set_state()``; after a step
        they keep stale values from an earlier done step, so only read rows
        whose ``done`` flag is set.
        """
        return self._stepper.terminal_obs

    @property
    def rewards(self) -> torch.Tensor:
        """Last step's float32 CUDA ``[N, 2]`` per-player team rewards."""
        return self._stepper.rewards

    @property
    def terminated(self) -> torch.Tensor:
        """Last step's uint8 CUDA ``[N]`` goal-termination flags."""
        return self._stepper.terminated

    @property
    def truncated(self) -> torch.Tensor:
        """Last step's uint8 CUDA ``[N]`` time-limit truncation flags."""
        return self._stepper.truncated

    @property
    def done(self) -> torch.Tensor:
        """Last step's uint8 CUDA ``[N]`` done flags (terminated | truncated)."""
        return self._stepper.done

    @property
    def reset_mask(self) -> torch.Tensor:
        """uint8 CUDA ``[N]`` done mask of the last step.

        Only allocated when ``collect_final_obs=True``; all zero after
        construction, explicit ``reset()`` and ``set_state()``.
        """
        return self._stepper.reset_mask

    @property
    def numel(self) -> int:
        """Total float elements across all outputs and envs in obs storage."""
        return self._stepper.numel

    @property
    def obs_numel(self) -> int:
        """Float elements per env across all observation outputs."""
        return self._stepper.obs_numel

    @property
    def count(self) -> int:
        """Number of parallel envs ``N``."""
        return self._stepper.count

    @property
    def obs_names(self) -> list[str]:
        """Output names in output id order.

        Built-ins are ``["raw_flat"]``, ``["q", "kv"]`` (``nexto``) or
        ``["q", "kvp"]`` (``nexto_packed``); custom ``obs_spec`` outputs such
        as ``state`` appear after them.
        """
        return self._stepper.obs_names

    @property
    def obs_shapes(self) -> dict[str, tuple[int, ...]]:
        """Output name -> full shape including ``N`` (metadata only, no sync)."""
        return self._stepper.obs_shapes

    @property
    def obs_shape_list(self) -> list[list[int]]:
        """Full observation output shapes in output id order (no sync)."""
        return self._stepper.obs_shape_list

    @property
    def ticks(self) -> int:
        """Default physics ticks per step."""
        return self._stepper.ticks

    @property
    def collect_final_obs(self) -> bool:
        """Whether ``terminal_obs`` is collected."""
        return self._stepper.collect_final_obs

    # -- constructor configuration (for policy/obs dispatch) -----------------

    @property
    def soccar_dir(self) -> str:
        return self._soccar_dir

    @property
    def device_index(self) -> int:
        return self._device_index

    @property
    def obs_profile(self) -> str:
        """Constructor ``obs_profile``: raw_flat, nexto, or nexto_packed."""
        return self._obs_profile

    @property
    def reward_profile(self) -> str:
        return self._reward_profile

    @property
    def reset_profile(self) -> str:
        return self._reset_profile

    @property
    def action_profile(self) -> str:
        return self._action_profile

    @property
    def num_players(self) -> int:
        """Agent seats per env ``P`` (seat axis of per-player outputs)."""
        value = getattr(self._stepper, "num_players", None)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
        return _SEATS

    @property
    def obs_scopes(self) -> dict[str, str]:
        """Output name -> ``"per_player"`` or ``"shared"`` (no sync).

        Built-in ``nexto_packed`` outputs ``q`` and ``kvp`` (like ``nexto``'s
        ``q``/``kv`` and ``raw_flat``) are per-player; appended ``obs_spec``
        outputs take their scope from the spec sections, falling back to the
        shape. Thus an appended per-player ``state [N, 2, S]`` is included
        in the default ``flatten_obs`` generic path as a per-seat block.
        """
        return obs_output_scopes(
            self.obs_names, self.obs_shapes, self._obs_spec, self.num_players
        )

    @property
    def num_actions(self) -> int | None:
        """Discrete lookup table rows, or ``None`` for continuous actions."""
        if self._action_profile != "discrete":
            return None
        table = self._action_table
        if isinstance(table, torch.Tensor) and table.ndim >= 1:
            return int(table.shape[0])
        spec = _spec_mapping(self._action_spec)
        rows = spec.get("rows") if spec is not None else None
        if isinstance(rows, int) and not isinstance(rows, bool) and rows > 0:
            return rows
        if isinstance(table, Sequence):
            return len(table)
        return None

    @property
    def action_shape(self) -> tuple[int, ...]:
        """``(8,)`` continuous controls, or ``(rows,)`` discrete logits."""
        if self._action_profile == "discrete":
            rows = self.num_actions
            if rows is None:
                raise ValueError("discrete action profile has no table rows")
            return (rows,)
        return (_ACTION_WIDTH,)

    @property
    def max_episode_steps(self) -> int:
        return self._max_episode_steps

    @property
    def max_steps_since_touch(self) -> int:
        return self._max_steps_since_touch

    @property
    def obs_spec(self) -> Any:
        """Original ``obs_spec`` argument forwarded to the binding (or None)."""
        return self._obs_spec

    @property
    def reward_spec(self) -> Any:
        """Original ``reward_spec`` argument forwarded to the binding (or None)."""
        return self._reward_spec

    @property
    def reset_spec(self) -> Any:
        """Original ``reset_spec`` argument forwarded to the binding (or None)."""
        return self._reset_spec

    @property
    def action_spec(self) -> Any:
        """Original ``action_spec`` argument forwarded to the binding (or None)."""
        return self._action_spec


# The task refers to the wrapper by either name; keep both pointing to the class.
TrainStepperWrapper = RLTrainEnv
