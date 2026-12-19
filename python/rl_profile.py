"""Universal, serializable training profiles for the RL stack.

The module is stdlib-only at import time.  PyTorch is loaded lazily only when
a discrete action table must be materialized, and PyYAML is loaded lazily only
for YAML files.  All sections are plain dictionaries so profiles remain easy
to inspect, edit, merge and extend (use the ``extra`` escape hatch, or the
free-form ``schedule``/``data`` sections, for extension data).

Canonical profile shape (version 1)::

    {
      "version": 1,
      "env": {soccar_dir, count, device_index, seed, ticks,
              max_episode_steps, max_steps_since_touch, collect_final_obs},
      "action": {profile, table_rows, table, tolerances},
      "observation": {profile, obs_spec},
      "reward": {profile, reward_spec, weights},
      "reset": {profile, reset_spec, kickoff_weight, weights},
      "train": {rollout_steps, updates, epochs, minibatch_size, hidden, lr,
                gamma, lam, clip_eps, vf_coef, ent_coef, grad_clip,
                device_index},
      "logging": {enabled, log_dir, interval, tensorboard, wandb},
      "checkpoint": {enabled, checkpoint_dir, interval, keep_last,
                     save_optimizer},
      "extra": {},
      "schedule": {},
      "data": {}
    }

Unknown sections and keys are rejected by default.  ``strict=False`` (or
``profile.extra``) stores extension data for round-tripping.  Live-only values
are ``reward.weights``, ``reset.kickoff_weight`` and ``reset.weights``; they
can be changed through :meth:`TrainingProfile.apply_runtime` without rebuilding
the extension.  Everything else is structural and requires a rebuild.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import importlib
import inspect
import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = [
    "TrainingProfile",
    "ProfileValidationError",
    "ProfileFormatError",
    "ProfileResolutionError",
    "TrainArgs",
    "from_existing_profiles",
    "train_stepper_kwargs",
    "trainer_kwargs",
    "train_args",
    "materialize_action_table",
    "resolve_object",
    "build_policy",
    "construct_policy",
    "has_policy_spec",
    "data_type_specs",
    "ACTION_WIDTH",
]

ACTION_WIDTH = 8
MAX_ACTION_TABLE_ROWS = 1024  # rsc::rl::kMaxActionTableRows
_MAX_FLOAT32 = 3.4028234663852886e38
_RESET_WEIGHT_MAX = 1.0e6
_MISSING = object()


class ProfileValidationError(ValueError):
    """A profile value or key failed validation."""


class ProfileFormatError(ValueError):
    """A profile could not be encoded or decoded in the requested format."""


class ProfileResolutionError(ProfileValidationError, ImportError):
    """An import path or callable policy specification could not be resolved."""


class TrainArgs(argparse.Namespace):
    """Namespace compatible with ``tools/train_nexto_rl.py:train``.

    Attributes are also available by string key (``args["lr"]``) and the object
    exposes the usual read-only mapping helpers for convenience.
    """

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and hasattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def keys(self):
        return vars(self).keys()

    def items(self):
        return vars(self).items()


# ---------------------------------------------------------------------------
# Small validation helpers
# ---------------------------------------------------------------------------


def _type_error(path: str, expected: str, value: Any) -> TypeError:
    return TypeError(f"{path}: expected {expected}, got {type(value).__name__}")


def _fail(path: str, message: str) -> None:
    raise ProfileValidationError(f"{path}: {message}")


def _mapping(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise _type_error(path, "dict", value)
    out: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise _type_error(f"{path} key", "str", key)
        out[key] = item
    return out


def _bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise _type_error(path, "bool", value)
    return value


def _str(value: Any, path: str, *, nonempty: bool = False) -> str:
    if not isinstance(value, str):
        raise _type_error(path, "str", value)
    if nonempty and not value:
        _fail(path, "must not be empty")
    return value


def _int(value: Any, path: str, minimum: int | None = None,
         maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _type_error(path, "int", value)
    if minimum is not None and value < minimum:
        _fail(path, f"must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        _fail(path, f"must be <= {maximum}, got {value}")
    return value


def _float(value: Any, path: str, minimum: float | None = None,
           maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _type_error(path, "number", value)
    number = float(value)
    if not math.isfinite(number):
        _fail(path, f"must be finite, got {value!r}")
    if minimum is not None and number < minimum:
        _fail(path, f"must be >= {minimum}, got {value!r}")
    if maximum is not None and number > maximum:
        _fail(path, f"must be <= {maximum}, got {value!r}")
    return number


def _choice(value: Any, path: str, allowed: tuple[str, ...]) -> str:
    text = _str(value, path)
    if text not in allowed:
        _fail(path, f"unknown value {text!r} (expected one of: "
                    f"{', '.join(allowed)})")
    return text


def _freeform(value: Any, path: str) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            _fail(path, f"must be finite, got {value!r}")
        return value
    if isinstance(value, (list, tuple)):
        return [_freeform(item, f"{path}[{i}]") for i, item in enumerate(value)]
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise _type_error(f"{path} key", "str", key)
            out[key] = _freeform(item, f"{path}.{key}")
        return out
    raise _type_error(path, "JSON-compatible value", value)


def _freeform_dict(value: Any, path: str) -> dict[str, Any]:
    if value is None:
        return {}
    return _freeform(_mapping(value, path), path)


def _section(raw: Any, path: str, defaults: Mapping[str, Any], *,
             strict: bool, extensions: dict[str, Any] | None = None,
             aliases: Mapping[str, str] | None = None) -> dict[str, Any]:
    table = _mapping({} if raw is None else raw, path)
    aliases = aliases or {}
    known = set(defaults)
    out: dict[str, Any] = {}
    unknown: dict[str, Any] = {}
    for key, value in table.items():
        canonical = aliases.get(key, key)
        if canonical in known:
            if canonical in out:
                _fail(f"{path}.{key}", f"duplicates key {canonical!r}")
            out[canonical] = value
        else:
            unknown[key] = value
    if unknown:
        if strict:
            names = ", ".join(sorted(str(k) for k in unknown))
            _fail(path, f"unknown key(s) {names} (allowed: "
                        f"{', '.join(defaults)}; use 'extra' for extensions)")
        if extensions is not None:
            extensions.update(unknown)
    return out


def _defaults(mapping: Mapping[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(dict(mapping))


_ENV_DEFAULTS: dict[str, Any] = {
    "soccar_dir": "collision_meshes/soccar",
    "count": 16,
    "device_index": 0,
    "seed": 0,
    "ticks": 8,
    "max_episode_steps": 900,
    "max_steps_since_touch": 225,
    "collect_final_obs": True,
}
_ENV_ALIASES = {"soccar": "soccar_dir"}

_ACTION_DEFAULTS: dict[str, Any] = {
    "profile": "continuous",
    "table_rows": 0,
    "table": None,
    "tolerances": None,
}
_ACTION_ALIASES = {
    "kind": "profile",
    "rows": "table_rows",
    "table_data": "table",
    "action_table": "table",
}

_OBS_DEFAULTS: dict[str, Any] = {"profile": "nexto", "obs_spec": None}
_REWARD_DEFAULTS: dict[str, Any] = {
    "profile": "nexto",
    "reward_spec": None,
    "weights": None,
}
_RESET_DEFAULTS: dict[str, Any] = {
    "profile": "default",
    "reset_spec": None,
    "kickoff_weight": None,
    "weights": None,
}
_TRAIN_DEFAULTS: dict[str, Any] = {
    "rollout_steps": 16,
    "updates": 4,
    "epochs": 2,
    "minibatch_size": 128,
    "hidden": 128,
    "lr": 3.0e-4,
    "gamma": 0.99,
    "lam": 0.95,
    "clip_eps": 0.2,
    "vf_coef": 0.5,
    "ent_coef": 0.01,
    "grad_clip": 0.5,
    "device_index": 0,
}
_LOGGING_DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "log_dir": None,
    "interval": 1,
    "tensorboard": False,
    "wandb": False,
}
_LOGGING_ALIASES = {
    "path": "log_dir",
    "every": "interval",
    "save_every": "interval",
    "log_interval": "interval",
}
_CHECKPOINT_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "checkpoint_dir": None,
    "interval": 0,
    "keep_last": 1,
    "save_optimizer": True,
}
_CHECKPOINT_ALIASES = {
    "dir": "checkpoint_dir",
    "path": "checkpoint_dir",
    "every": "interval",
    "save_every": "interval",
}

_TOP_LEVEL_KEYS = (
    "version",
    "env",
    "action",
    "observation",
    "reward",
    "reset",
    "train",
    "logging",
    "checkpoint",
    "extra",
    "schedule",
    "data",
    "architecture",
    "policy",
    "data_types",
    "custom",
)


# ---------------------------------------------------------------------------
# Section canonicalization
# ---------------------------------------------------------------------------


def _canonical_env(raw: dict[str, Any]) -> dict[str, Any]:
    out = _defaults(_ENV_DEFAULTS)
    path = "env"
    if "soccar_dir" in raw:
        out["soccar_dir"] = _str(
            raw["soccar_dir"], f"{path}.soccar_dir", nonempty=True
        )
    if "count" in raw:
        out["count"] = _int(
            raw["count"], f"{path}.count", 1, 2**31 - 1
        )
    if "device_index" in raw:
        out["device_index"] = _int(
            raw["device_index"], f"{path}.device_index", 0, 2**31 - 1
        )
    if "seed" in raw:
        out["seed"] = _int(raw["seed"], f"{path}.seed", 0, 2**32 - 1)
    if "ticks" in raw:
        out["ticks"] = _int(raw["ticks"], f"{path}.ticks", 1, 255)
    if "max_episode_steps" in raw:
        out["max_episode_steps"] = _int(
            raw["max_episode_steps"], f"{path}.max_episode_steps",
            1, 2**31 - 1
        )
    if "max_steps_since_touch" in raw:
        out["max_steps_since_touch"] = _int(
            raw["max_steps_since_touch"], f"{path}.max_steps_since_touch",
            0, 2**31 - 1
        )
    if "collect_final_obs" in raw:
        out["collect_final_obs"] = _bool(
            raw["collect_final_obs"], f"{path}.collect_final_obs"
        )
    return out


def _canonical_table(value: Any, path: str) -> list[list[float]]:
    if not isinstance(value, (list, tuple)):
        raise _type_error(path, "list of action rows", value)
    if not 1 <= len(value) <= MAX_ACTION_TABLE_ROWS:
        _fail(path, f"expected 1..{MAX_ACTION_TABLE_ROWS} rows, got {len(value)}")
    rows: list[list[float]] = []
    for r, row in enumerate(value):
        rpath = f"{path}[{r}]"
        if not isinstance(row, (list, tuple)):
            raise _type_error(rpath, "list of 8 numbers", row)
        if len(row) != ACTION_WIDTH:
            _fail(rpath, f"expected {ACTION_WIDTH} values, got {len(row)}")
        rows.append([
            _float(item, f"{rpath}[{c}]") for c, item in enumerate(row)
        ])
    return rows


def _canonical_tolerances(value: Any, path: str) -> list[float] | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise _type_error(path, "list of 8 nonnegative numbers", value)
    if isinstance(value, (int, float)):
        number = _float(value, path, 0.0)
        return [number] * ACTION_WIDTH
    if not isinstance(value, (list, tuple)):
        raise _type_error(path, "list of 8 nonnegative numbers", value)
    if len(value) != ACTION_WIDTH:
        _fail(path, f"expected {ACTION_WIDTH} values, got {len(value)}")
    return [
        _float(item, f"{path}[{i}]", 0.0) for i, item in enumerate(value)
    ]


def _canonical_action(raw: dict[str, Any]) -> dict[str, Any]:
    path = "action"
    out = _defaults(_ACTION_DEFAULTS)
    profile = _choice(
        raw.get("profile", "continuous"), f"{path}.profile",
        ("continuous", "discrete")
    )
    out["profile"] = profile
    table_raw = raw.get("table", _MISSING)
    table = None if table_raw is _MISSING or table_raw is None else \
        _canonical_table(table_raw, f"{path}.table")
    rows_raw = raw.get("table_rows", _MISSING)
    if profile == "continuous":
        if table is not None:
            _fail(f"{path}.table",
                  "not allowed for continuous actions (use profile='discrete')")
        if rows_raw is _MISSING or rows_raw is None:
            rows = 0
        else:
            rows = _int(rows_raw, f"{path}.table_rows")
            if rows != 0:
                _fail(f"{path}.table_rows",
                      f"must be 0 for continuous actions, got {rows}")
        table = None
    else:
        if table is not None:
            count = len(table)
            if rows_raw is _MISSING or rows_raw is None:
                rows = count
            else:
                rows = _int(rows_raw, f"{path}.table_rows")
                if rows != count:
                    _fail(f"{path}.table_rows",
                          f"{rows} does not match table row count {count}")
        else:
            if rows_raw is _MISSING or rows_raw is None:
                rows = 27
            else:
                rows = _int(rows_raw, f"{path}.table_rows")
            if not 1 <= rows <= MAX_ACTION_TABLE_ROWS:
                _fail(f"{path}.table_rows",
                      f"must be in [1, {MAX_ACTION_TABLE_ROWS}], got {rows}")
    out["table_rows"] = rows
    out["table"] = table
    out["tolerances"] = _canonical_tolerances(
        raw.get("tolerances", _MISSING)
        if "tolerances" in raw else None,
        f"{path}.tolerances",
    )
    return out


def _rl_schema():
    try:
        from . import rl_schema
    except ImportError:
        import rl_schema
    return rl_schema


def _canonical_spec(kind: str, value: Any, path: str) -> dict[str, Any]:
    if hasattr(value, "to_dict") and callable(value.to_dict):
        try:
            value = value.to_dict()
        except (TypeError, ValueError) as exc:
            raise ProfileValidationError(f"{path}: {exc}") from exc
    if not isinstance(value, Mapping):
        raise _type_error(path, "spec dict or builder with to_dict()", value)
    schema = _rl_schema()
    classes = {
        "obs": schema.ObsSpec,
        "reward": schema.RewardSpec,
        "reset": schema.ResetSpec,
        "action": schema.ActionSpec,
    }
    try:
        return classes[kind].from_dict(dict(value), path).to_dict()
    except (TypeError, ValueError) as exc:
        raise ProfileValidationError(f"{path}: {exc}") from exc


def _live_weights(value: Any, path: str, *, max_len: int | None = None,
                  minimum: float | None = None,
                  maximum: float | None = None) -> list[float] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise _type_error(path, "list of numbers", value)
    if max_len is not None and len(value) > max_len:
        _fail(path, f"expected at most {max_len} weights, got {len(value)}")
    return [
        _float(item, f"{path}[{i}]", minimum, maximum)
        for i, item in enumerate(value)
    ]


def _canonical_observation(raw: dict[str, Any]) -> dict[str, Any]:
    path = "observation"
    spec = raw.get("obs_spec", None)
    if "profile" not in raw and spec is not None:
        profile = "custom"
    else:
        profile = _choice(
            raw.get("profile", "nexto"), f"{path}.profile",
            ("raw_flat", "nexto", "custom")
        )
    if profile == "custom":
        if spec is None:
            _fail(f"{path}.obs_spec",
                  "required when observation.profile is 'custom'")
        canonical = _canonical_spec("obs", spec, f"{path}.obs_spec")
    else:
        if spec is not None:
            _fail(f"{path}.obs_spec",
                  "must be null unless observation.profile is 'custom'")
        canonical = None
    return {"profile": profile, "obs_spec": canonical}


def _canonical_reward(raw: dict[str, Any]) -> dict[str, Any]:
    path = "reward"
    spec = raw.get("reward_spec", None)
    if "profile" not in raw and spec is not None:
        profile = "custom"
    else:
        profile = _choice(
            raw.get("profile", "nexto"), f"{path}.profile",
            ("nexto", "zero", "custom")
        )
    if profile == "custom":
        if spec is None:
            _fail(f"{path}.reward_spec",
                  "required when reward.profile is 'custom'")
        canonical = _canonical_spec("reward", spec, f"{path}.reward_spec")
    else:
        if spec is not None:
            _fail(f"{path}.reward_spec",
                  "must be null unless reward.profile is 'custom'")
        canonical = None
    weights = _live_weights(
        raw.get("weights", None), f"{path}.weights",
        minimum=-_MAX_FLOAT32, maximum=_MAX_FLOAT32
    )
    return {
        "profile": profile,
        "reward_spec": canonical,
        "weights": weights,
    }


def _canonical_reset(raw: dict[str, Any]) -> dict[str, Any]:
    path = "reset"
    spec = raw.get("reset_spec", None)
    if "profile" not in raw and spec is not None:
        profile = "custom"
    else:
        profile = _choice(
            raw.get("profile", "default"), f"{path}.profile",
            ("default", "none", "custom")
        )
    if profile == "custom":
        if spec is None:
            _fail(f"{path}.reset_spec",
                  "required when reset.profile is 'custom'")
        canonical = _canonical_spec("reset", spec, f"{path}.reset_spec")
    else:
        if spec is not None:
            _fail(f"{path}.reset_spec",
                  "must be null unless reset.profile is 'custom'")
        canonical = None
    kickoff_raw = raw.get("kickoff_weight", None)
    kickoff = None if kickoff_raw is None else _float(
        kickoff_raw, f"{path}.kickoff_weight", 0.0, _RESET_WEIGHT_MAX
    )
    weights = _live_weights(
        raw.get("weights", None), f"{path}.weights",
        max_len=8, minimum=0.0, maximum=_RESET_WEIGHT_MAX
    )
    return {
        "profile": profile,
        "reset_spec": canonical,
        "kickoff_weight": kickoff,
        "weights": weights,
    }


def _canonical_train(raw: dict[str, Any]) -> dict[str, Any]:
    path = "train"
    out = _defaults(_TRAIN_DEFAULTS)
    positive_ints = (
        "rollout_steps", "updates", "epochs", "minibatch_size", "hidden"
    )
    for key in positive_ints:
        if key in raw:
            out[key] = _int(raw[key], f"{path}.{key}", 1, 2**31 - 1)
    if "lr" in raw:
        out["lr"] = _float(raw["lr"], f"{path}.lr", 0.0)
        if out["lr"] <= 0.0:
            _fail(f"{path}.lr", f"must be > 0, got {raw['lr']!r}")
    for key in ("gamma", "lam"):
        if key in raw:
            out[key] = _float(raw[key], f"{path}.{key}", 0.0, 1.0)
    for key in ("clip_eps", "vf_coef", "ent_coef", "grad_clip"):
        if key in raw:
            out[key] = _float(raw[key], f"{path}.{key}", 0.0)
    if "device_index" in raw:
        out["device_index"] = _int(
            raw["device_index"], f"{path}.device_index", 0, 2**31 - 1
        )
    return out


def _dir_value(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _str(value, path)


def _canonical_logging(raw: dict[str, Any]) -> dict[str, Any]:
    path = "logging"
    out = _defaults(_LOGGING_DEFAULTS)
    if "enabled" in raw:
        out["enabled"] = _bool(raw["enabled"], f"{path}.enabled")
    if "log_dir" in raw:
        out["log_dir"] = _dir_value(raw["log_dir"], f"{path}.log_dir")
    if "interval" in raw:
        out["interval"] = _int(raw["interval"], f"{path}.interval", 1)
    for key in ("tensorboard", "wandb"):
        if key in raw:
            out[key] = _bool(raw[key], f"{path}.{key}")
    return out


def _canonical_checkpoint(raw: dict[str, Any]) -> dict[str, Any]:
    path = "checkpoint"
    out = _defaults(_CHECKPOINT_DEFAULTS)
    if "enabled" in raw:
        out["enabled"] = _bool(raw["enabled"], f"{path}.enabled")
    if "checkpoint_dir" in raw:
        out["checkpoint_dir"] = _dir_value(
            raw["checkpoint_dir"], f"{path}.checkpoint_dir"
        )
    if "interval" in raw:
        out["interval"] = _int(raw["interval"], f"{path}.interval", 0)
    if "keep_last" in raw:
        out["keep_last"] = _int(raw["keep_last"], f"{path}.keep_last", 1)
    if "save_optimizer" in raw:
        out["save_optimizer"] = _bool(
            raw["save_optimizer"], f"{path}.save_optimizer"
        )
    return out


_CODE_ALIASES = {
    "target": "type",
    "path": "type",
    "import": "type",
    "class": "type",
    "cls": "type",
    "object": "type",
    "entrypoint": "type",
    "parameters": "kwargs",
    "options": "kwargs",
}


def _runtime_freeform(value: Any, path: str) -> Any:
    if callable(value):
        return value
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            _fail(path, f"must be finite, got {value!r}")
        return value
    if isinstance(value, (list, tuple)):
        return [
            _runtime_freeform(item, f"{path}[{i}]")
            for i, item in enumerate(value)
        ]
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise _type_error(f"{path} key", "str", key)
            out[key] = _runtime_freeform(item, f"{path}.{key}")
        return out
    raise _type_error(path, "JSON-compatible value or callable", value)


def _canonical_code_spec(value: Any, path: str) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, str):
        text = _str(value, path, nonempty=True)
        return {"type": text, "args": [], "kwargs": {}, "factory": True}
    if callable(value):
        return {"type": value, "args": [], "kwargs": {}, "factory": True}
    if not isinstance(value, Mapping):
        raise _type_error(
            path, "import path string, callable, or spec dict", value
        )
    raw = _mapping(value, path)
    if not raw:
        return {}
    out: dict[str, Any] = {
        "type": None, "args": [], "kwargs": {}, "factory": True
    }
    seen: set[str] = set()
    allowed = {"type", "args", "kwargs", "factory", *_CODE_ALIASES}
    for key, item in raw.items():
        canonical = _CODE_ALIASES.get(key, key)
        if canonical not in allowed - set(_CODE_ALIASES):
            _fail(f"{path}.{key}", f"unknown key (allowed: type, args, "
                                    "kwargs, factory)")
        if canonical in seen:
            _fail(f"{path}.{key}", f"duplicates {canonical!r}")
        seen.add(canonical)
        if canonical == "type":
            if callable(item) or isinstance(item, str):
                if isinstance(item, str):
                    item = _str(item, f"{path}.type", nonempty=True)
                out["type"] = item
            else:
                raise _type_error(
                    f"{path}.type", "import path string or callable", item
                )
        elif canonical == "args":
            if not isinstance(item, (list, tuple)):
                raise _type_error(f"{path}.args", "list", item)
            out["args"] = [
                _runtime_freeform(arg, f"{path}.args[{i}]")
                for i, arg in enumerate(item)
            ]
        elif canonical == "kwargs":
            if not isinstance(item, Mapping):
                raise _type_error(f"{path}.kwargs", "dict", item)
            out["kwargs"] = _runtime_freeform(
                _mapping(item, f"{path}.kwargs"), f"{path}.kwargs"
            )
        else:
            out["factory"] = _bool(item, f"{path}.factory")
    if out["type"] is None:
        _fail(f"{path}.type",
              "required for a policy/architecture spec (for example "
              "{'type': 'my_pkg.module:MyNet', 'kwargs': {}})")
    return out


def _ensure_serializable(value: Any, path: str = "profile") -> None:
    if callable(value):
        name = getattr(value, "__qualname__", None) or getattr(
            value, "__name__", type(value).__name__
        )
        raise ProfileFormatError(
            f"{path}: Python callable {name!r} cannot be serialized; use an "
            "import path string such as 'my_pkg.module:MyNet' instead"
        )
    if isinstance(value, Mapping):
        for key, item in value.items():
            _ensure_serializable(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _ensure_serializable(item, f"{path}[{i}]")


# ---------------------------------------------------------------------------
# Profile dataclass
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class TrainingProfile:
    """User-specified universal RL training profile (version 1)."""

    version: int = 1
    env: dict[str, Any] = dataclasses.field(
        default_factory=lambda: _defaults(_ENV_DEFAULTS)
    )
    action: dict[str, Any] = dataclasses.field(
        default_factory=lambda: _defaults(_ACTION_DEFAULTS)
    )
    observation: dict[str, Any] = dataclasses.field(
        default_factory=lambda: _defaults(_OBS_DEFAULTS)
    )
    reward: dict[str, Any] = dataclasses.field(
        default_factory=lambda: _defaults(_REWARD_DEFAULTS)
    )
    reset: dict[str, Any] = dataclasses.field(
        default_factory=lambda: _defaults(_RESET_DEFAULTS)
    )
    train: dict[str, Any] = dataclasses.field(
        default_factory=lambda: _defaults(_TRAIN_DEFAULTS)
    )
    logging: dict[str, Any] = dataclasses.field(
        default_factory=lambda: _defaults(_LOGGING_DEFAULTS)
    )
    checkpoint: dict[str, Any] = dataclasses.field(
        default_factory=lambda: _defaults(_CHECKPOINT_DEFAULTS)
    )
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)
    schedule: dict[str, Any] = dataclasses.field(default_factory=dict)
    data: dict[str, Any] = dataclasses.field(default_factory=dict)
    architecture: dict[str, Any] | str = dataclasses.field(default_factory=dict)
    policy: dict[str, Any] | str = dataclasses.field(default_factory=dict)
    data_types: Any = dataclasses.field(default_factory=dict)
    custom: Any = dataclasses.field(default_factory=dict)

    # -- validation / canonical dict --------------------------------------

    def _canonical_dict(self, strict: bool = True) -> dict[str, Any]:
        raw = {
            "version": self.version,
            "env": self.env,
            "action": self.action,
            "observation": self.observation,
            "reward": self.reward,
            "reset": self.reset,
            "train": self.train,
            "logging": self.logging,
            "checkpoint": self.checkpoint,
            "extra": self.extra,
            "schedule": self.schedule,
            "data": self.data,
            "architecture": self.architecture,
            "policy": self.policy,
            "data_types": self.data_types,
            "custom": self.custom,
        }
        if isinstance(raw["version"], bool) or not isinstance(
            raw["version"], int
        ):
            raise _type_error("version", "int", raw["version"])
        if raw["version"] != 1:
            _fail("version", f"unsupported profile version {raw['version']!r} "
                            "(supported: 1)")
        extensions: dict[str, Any] = {}

        def section(name: str, defaults: Mapping[str, Any],
                    aliases: Mapping[str, str] | None = None) -> dict[str, Any]:
            inner: dict[str, Any] = {}
            part = _section(
                raw[name], name, defaults, strict=strict,
                extensions=inner if not strict else None, aliases=aliases
            )
            if inner:
                if name in extensions:
                    _fail(name, "duplicate extension namespace")
                extensions[name] = inner
            return part

        env = _canonical_env(section("env", _ENV_DEFAULTS, _ENV_ALIASES))
        action = _canonical_action(
            section("action", _ACTION_DEFAULTS, _ACTION_ALIASES)
        )
        observation = _canonical_observation(
            section("observation", _OBS_DEFAULTS, {"spec": "obs_spec"})
        )
        reward = _canonical_reward(
            section("reward", _REWARD_DEFAULTS, {"spec": "reward_spec"})
        )
        reset = _canonical_reset(
            section("reset", _RESET_DEFAULTS, {"spec": "reset_spec"})
        )
        train = _canonical_train(section("train", _TRAIN_DEFAULTS))
        logging = _canonical_logging(
            section("logging", _LOGGING_DEFAULTS, _LOGGING_ALIASES)
        )
        checkpoint = _canonical_checkpoint(
            section("checkpoint", _CHECKPOINT_DEFAULTS, _CHECKPOINT_ALIASES)
        )
        extra = _freeform_dict(raw["extra"], "extra")
        if not strict:
            for key, value in extensions.items():
                if key in extra:
                    _fail("extra", f"duplicate extension namespace {key!r} "
                                   "from unknown section/key")
                extra[key] = _freeform(value, f"extra.{key}")
        schedule = _freeform_dict(raw["schedule"], "schedule")
        data = _freeform_dict(raw["data"], "data")
        architecture = _canonical_code_spec(
            raw["architecture"], "architecture"
        )
        policy = _canonical_code_spec(raw["policy"], "policy")
        data_types = _freeform(
            {} if raw["data_types"] is None else raw["data_types"],
            "data_types",
        )
        if not isinstance(data_types, (dict, list)):
            raise _type_error("data_types", "dict or list", data_types)
        custom = _runtime_freeform(
            {} if raw["custom"] is None else raw["custom"], "custom"
        )
        return {
            "version": raw["version"],
            "env": env,
            "action": action,
            "observation": observation,
            "reward": reward,
            "reset": reset,
            "train": train,
            "logging": logging,
            "checkpoint": checkpoint,
            "extra": extra,
            "schedule": schedule,
            "data": data,
            "architecture": architecture,
            "policy": policy,
            "data_types": data_types,
            "custom": custom,
        }

    def validate(self, strict: bool = True) -> None:
        """Validate the profile, raising ProfileValidationError/TypeError."""

        self._canonical_dict(strict=strict)

    def to_dict(self, strict: bool = True) -> dict[str, Any]:
        """Return a fresh canonical plain-dict representation."""

        return copy.deepcopy(self._canonical_dict(strict=strict))

    @classmethod
    def from_dict(
        cls, data: Any, strict: bool = True
    ) -> "TrainingProfile":
        """Build and validate a profile from a plain dict (partials allowed)."""

        if isinstance(data, cls):
            return cls.from_dict(data.to_dict(), strict=strict)
        if dataclasses.is_dataclass(data) and not isinstance(data, type):
            data = dataclasses.asdict(data)
        if not isinstance(data, Mapping):
            raise _type_error("profile", "dict", data)
        raw: dict[str, Any] = {}
        unknown: dict[str, Any] = {}
        recognized = set(_TOP_LEVEL_KEYS)
        for key, value in data.items():
            if not isinstance(key, str):
                raise _type_error("profile key", "str", key)
            if key in recognized:
                raw[key] = value
            elif strict:
                _fail("profile", f"unknown section {key!r} (allowed: "
                                 f"{', '.join(_TOP_LEVEL_KEYS)}; put extension "
                                 "data under 'extra')")
            else:
                unknown[key] = value
        if "extra" in data:
            extra_raw = _freeform_dict(data["extra"], "extra")
            for key, value in unknown.items():
                if key in extra_raw:
                    _fail("extra", f"duplicate extension namespace {key!r}")
                extra_raw[key] = _freeform(value, f"extra.{key}")
        else:
            extra_raw = _freeform_dict(unknown, "extra")
        defaults = cls()
        for key in _TOP_LEVEL_KEYS:
            if key == "extra":
                continue
            raw.setdefault(key, getattr(defaults, key))
        raw["extra"] = extra_raw
        candidate = cls(**raw)
        canonical = candidate._canonical_dict(strict=strict)
        return cls(**canonical)

    @classmethod
    def from_dataclass(cls, profile: Any) -> "TrainingProfile":
        """Accept a TrainingProfile or any dataclass with profile fields."""

        if isinstance(profile, cls):
            return cls.from_dict(profile.to_dict())
        if not dataclasses.is_dataclass(profile) or isinstance(profile, type):
            raise _type_error("profile", "dataclass instance", profile)
        return cls.from_dict(dataclasses.asdict(profile))

    def to_dataclass(self) -> "TrainingProfile":
        """Return a validated, independent dataclass copy."""

        return type(self).from_dict(self.to_dict())

    def merge(self, overrides: Any, strict: bool = True) -> "TrainingProfile":
        """Deep-merge overrides into a fresh validated profile.

        Nested dicts merge recursively; scalars and lists replace the old
        value.  ``overrides`` may be a TrainingProfile or a partial dict.
        """

        if isinstance(overrides, TrainingProfile):
            patch = overrides.to_dict(strict=strict)
        elif isinstance(overrides, Mapping):
            patch = dict(overrides)
        else:
            raise _type_error("overrides", "dict or TrainingProfile", overrides)
        base = self.to_dict(strict=strict)

        def deep_merge(target: dict[str, Any],
                       extra: Mapping[str, Any]) -> dict[str, Any]:
            for key, value in extra.items():
                if (key in target and isinstance(target[key], Mapping)
                        and isinstance(value, Mapping)):
                    target[key] = deep_merge(dict(target[key]), value)
                else:
                    target[key] = copy.deepcopy(value)
            return target

        merged = deep_merge(base, patch)
        if isinstance(patch.get("action"), Mapping):
            action_patch = patch["action"]
            effective = merged["action"].get("profile")
            has_rows = any(k in action_patch for k in ("table_rows", "rows"))
            has_table = any(k in action_patch for k in (
                "table", "table_data", "action_table"
            ))
            if effective == "discrete":
                if not has_rows and has_table:
                    table = action_patch.get(
                        "table", action_patch.get(
                            "table_data", action_patch.get("action_table")
                        )
                    )
                    if isinstance(table, (list, tuple)):
                        merged["action"]["table_rows"] = len(table)
                elif (not has_rows and not has_table
                      and base["action"]["table_rows"] == 0):
                    merged["action"]["table_rows"] = 27
            elif effective == "continuous":
                if not has_rows and not has_table:
                    merged["action"]["table_rows"] = 0
                    merged["action"]["table"] = None
        return type(self).from_dict(merged, strict=strict)

    # -- formats ------------------------------------------------------------

    def to_json(self, indent: int | None = 2) -> str:
        data = self.to_dict()
        _ensure_serializable(data)
        return json.dumps(
            data, indent=indent, ensure_ascii=False,
            allow_nan=False
        )

    @classmethod
    def from_json(
        cls, text: str | bytes, strict: bool = True
    ) -> "TrainingProfile":
        try:
            data = json.loads(text)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ProfileFormatError(f"invalid JSON profile: {exc}") from exc
        return cls.from_dict(data, strict=strict)

    def to_toml(self) -> str:
        data = self.to_dict()
        _ensure_serializable(data)
        return _toml_dump(data)

    @classmethod
    def from_toml(cls, text: str, strict: bool = True) -> "TrainingProfile":
        try:
            import tomllib
        except ImportError as exc:
            raise ImportError(
                "TOML profile loading requires Python 3.11+ (tomllib)"
            ) from exc
        try:
            data = tomllib.loads(text)
        except (tomllib.TOMLDecodeError, ValueError) as exc:
            raise ProfileFormatError(f"invalid TOML profile: {exc}") from exc
        return cls.from_dict(data, strict=strict)

    def to_yaml(self) -> str:
        yaml = _require_yaml()
        data = self.to_dict()
        _ensure_serializable(data)
        return yaml.safe_dump(
            data, sort_keys=False, allow_unicode=True
        )

    @classmethod
    def from_yaml(cls, text: str, strict: bool = True) -> "TrainingProfile":
        yaml = _require_yaml()
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ProfileFormatError(f"invalid YAML profile: {exc}") from exc
        if data is None:
            raise ProfileFormatError("invalid YAML profile: empty document")
        return cls.from_dict(data, strict=strict)

    def save(self, path: str | Path, format: str | None = None) -> Path:
        """Save in the format inferred from the suffix (unless given)."""

        destination = Path(path)
        fmt = _infer_format(destination, format)
        if fmt == "json":
            text = self.to_json() + "\n"
        elif fmt == "toml":
            text = self.to_toml()
        else:
            text = self.to_yaml()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(text, encoding="utf-8", newline="\n")
        return destination

    @classmethod
    def from_file(
        cls, path: str | Path, format: str | None = None,
        strict: bool = True
    ) -> "TrainingProfile":
        """Load a JSON, TOML or YAML profile from disk."""

        source = Path(path)
        fmt = _infer_format(source, format)
        text = source.read_text(encoding="utf-8")
        if fmt == "json":
            return cls.from_json(text, strict=strict)
        if fmt == "toml":
            return cls.from_toml(text, strict=strict)
        return cls.from_yaml(text, strict=strict)

    load = from_file

    # -- live runtime customization ---------------------------------------

    @property
    def runtime_overrides(self) -> dict[str, Any]:
        """Current live-updatable values (copies; None means not specified)."""

        canonical = self._canonical_dict(strict=True)
        return {
            "reward_weights": canonical["reward"]["weights"],
            "reset_weights": canonical["reset"]["weights"],
            "kickoff_weight": canonical["reset"]["kickoff_weight"],
        }

    def _structural_dict(self) -> dict[str, Any]:
        canonical = self._canonical_dict(strict=True)
        canonical["reward"]["weights"] = None
        canonical["reset"]["weights"] = None
        canonical["reset"]["kickoff_weight"] = None
        return canonical

    def apply_runtime(
        self, env: Any, reward_weights: Any = None,
        reset_weights: Any = None, kickoff_weight: Any = None
    ) -> "TrainingProfile":
        """Apply live weight changes to env, then update this profile.

        Only non-None arguments are sent.  Everything is validated before the
        first env call; env setter errors leave the profile unchanged.
        """

        reward = None if reward_weights is None else _live_weights(
            reward_weights, "reward_weights",
            minimum=-_MAX_FLOAT32, maximum=_MAX_FLOAT32
        )
        reset = None if reset_weights is None else _live_weights(
            reset_weights, "reset_weights", max_len=8,
            minimum=0.0, maximum=_RESET_WEIGHT_MAX
        )
        kickoff = None if kickoff_weight is None else _float(
            kickoff_weight, "kickoff_weight", 0.0, _RESET_WEIGHT_MAX
        )
        if reward is not None and not callable(
            getattr(env, "set_reward_weights", None)
        ):
            raise TypeError("env must provide set_reward_weights(weights)")
        if (reset is not None or kickoff is not None) and not callable(
            getattr(env, "set_reset_weights", None)
        ):
            raise TypeError(
                "env must provide set_reset_weights(kickoff_weight, weights)"
            )
        candidate = type(self).from_dict(self.to_dict())
        if reward is not None:
            candidate.reward["weights"] = list(reward)
        if reset is not None:
            candidate.reset["weights"] = list(reset)
        if kickoff is not None:
            candidate.reset["kickoff_weight"] = kickoff
        candidate.validate()
        if reward is not None:
            env.set_reward_weights(list(reward))
        if reset is not None or kickoff is not None:
            env.set_reset_weights(
                kickoff_weight=kickoff,
                weights=None if reset is None else list(reset),
            )
        for field in dataclasses.fields(self):
            setattr(self, field.name, getattr(candidate, field.name))
        return self

    def rebuild_required(self, current_profile: Any) -> bool:
        """True iff self differs structurally from current_profile."""

        current = _as_profile(current_profile)
        return self._structural_dict() != current._structural_dict()

    def split_live_update(
        self, new_profile: Any
    ) -> tuple[dict[str, Any], bool]:
        """Split a proposed update relative to self into live changes/rebuild.

        ``new_profile`` may be a TrainingProfile or a (possibly partial) dict
        merged over self.  Returns ``(live_kwargs, needs_rebuild)`` and never
        mutates either profile.  Live kwargs only contain changed, non-None
        values and are suitable for ``apply_runtime(env, **live_kwargs)``.
        """

        if isinstance(new_profile, TrainingProfile):
            proposed = type(self).from_dict(new_profile.to_dict())
        elif isinstance(new_profile, Mapping):
            proposed = self.merge(new_profile)
        else:
            raise _type_error(
                "new_profile", "dict or TrainingProfile", new_profile
            )
        old_live = self.runtime_overrides
        new_live = proposed.runtime_overrides
        live: dict[str, Any] = {}
        for key in ("reward_weights", "reset_weights", "kickoff_weight"):
            value = new_live[key]
            if value is not None and value != old_live[key]:
                live[key] = copy.deepcopy(value)
        needs_rebuild = (
            proposed._structural_dict() != self._structural_dict()
        )
        return live, needs_rebuild

    # -- convenience bound helpers -----------------------------------------

    def train_stepper_kwargs(self, action_table: Any = None) -> dict[str, Any]:
        return train_stepper_kwargs(self, action_table=action_table)

    def trainer_kwargs(self) -> dict[str, Any]:
        return trainer_kwargs(self)

    def train_args(self, out_dir: str | Path | None = None) -> TrainArgs:
        return train_args(self, out_dir=out_dir)

    @classmethod
    def from_existing_profiles(
        cls, obs_profile: str = "nexto", reward_profile: str = "nexto",
        reset_profile: str = "default", action_profile: str = "continuous",
        **env_overrides: Any
    ) -> "TrainingProfile":
        return _from_existing(
            cls, obs_profile, reward_profile, reset_profile, action_profile,
            env_overrides
        )


# ---------------------------------------------------------------------------
# TOML emitter (stdlib tomllib is read-only, so this writes simple TOML)
# ---------------------------------------------------------------------------

_BARE_KEY = re.compile(r"^[A-Za-z0-9_-]+$")
_TOML_NULL_FORBIDDEN = {"extra", "schedule", "data"}


def _toml_key(key: str) -> str:
    return key if _BARE_KEY.match(key) else json.dumps(
        key, ensure_ascii=False
    )


def _toml_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _toml_inline(value: Any, path: str) -> str:
    if value is None:
        raise ProfileFormatError(
            f"{path}: TOML cannot represent null; use JSON or YAML"
        )
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        if not -(2**63) <= value <= 2**63 - 1:
            raise ProfileFormatError(
                f"{path}: TOML integers must fit in signed 64-bit"
            )
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ProfileFormatError(f"{path}: TOML float must be finite")
        return repr(value)
    if isinstance(value, str):
        return _toml_string(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(
            _toml_inline(item, f"{path}[{i}]")
            for i, item in enumerate(value)
        ) + "]"
    if isinstance(value, Mapping):
        return "{ " + ", ".join(
            f"{_toml_key(str(k))} = {_toml_inline(v, f'{path}.{k}')}"
            for k, v in value.items()
        ) + " }"
    raise ProfileFormatError(
        f"{path}: cannot serialize {type(value).__name__} to TOML"
    )


def _toml_emit_table(table: Mapping[str, Any], path: tuple[str, ...],
                     lines: list[str]) -> None:
    for key, value in table.items():
        if isinstance(value, Mapping):
            continue
        child = path + (key,)
        if value is None:
            if path and path[0] in _TOML_NULL_FORBIDDEN:
                raise ProfileFormatError(
                    f"{'.'.join(child)}: TOML cannot represent null; "
                    "use JSON or YAML"
                )
            continue
        lines.append(
            f"{_toml_key(key)} = {_toml_inline(value, '.'.join(child))}"
        )
    for key, value in table.items():
        if not isinstance(value, Mapping):
            continue
        child = path + (key,)
        lines.append("")
        lines.append("[" + ".".join(_toml_key(part) for part in child) + "]")
        _toml_emit_table(value, child, lines)


def _toml_dump(data: Mapping[str, Any]) -> str:
    lines: list[str] = []
    _toml_emit_table(data, (), lines)
    return "\n".join(lines).lstrip("\n") + "\n"


# ---------------------------------------------------------------------------
# Format helpers
# ---------------------------------------------------------------------------


def _require_yaml():
    try:
        return importlib.import_module("yaml")
    except ImportError as exc:
        raise ImportError(
            "YAML profile support requires the optional PyYAML package "
            "(`pip install pyyaml`); JSON and TOML are built in"
        ) from exc


def _infer_format(path: Path, format: str | None) -> str:
    if format is None:
        suffix = path.suffix.lower().lstrip(".")
        if not suffix:
            raise ProfileFormatError(
                f"cannot infer profile format for {str(path)!r}: specify "
                "format='json', 'toml' or 'yaml'"
            )
        fmt = suffix
    else:
        fmt = str(format).lower().lstrip(".")
    aliases = {"yml": "yaml"}
    fmt = aliases.get(fmt, fmt)
    if fmt not in ("json", "toml", "yaml"):
        raise ProfileFormatError(
            f"unsupported profile format {format!r} (expected json, toml, yaml)"
        )
    return fmt


def _as_profile(profile: Any) -> TrainingProfile:
    if isinstance(profile, TrainingProfile):
        return TrainingProfile.from_dict(profile.to_dict())
    if isinstance(profile, Mapping):
        return TrainingProfile.from_dict(profile)
    if dataclasses.is_dataclass(profile) and not isinstance(profile, type):
        return TrainingProfile.from_dataclass(profile)
    raise _type_error("profile", "TrainingProfile, profile dict or dataclass",
                      profile)


# ---------------------------------------------------------------------------
# Existing-profile helper and runtime/build mappings
# ---------------------------------------------------------------------------


def _from_existing(
    cls: type[TrainingProfile], obs_profile: str, reward_profile: str,
    reset_profile: str, action_profile: str,
    env_overrides: Mapping[str, Any]
) -> TrainingProfile:
    env_alias = _ENV_ALIASES
    overrides: dict[str, Any] = {}
    for key, value in env_overrides.items():
        if key not in env_alias and key not in _ENV_DEFAULTS:
            _fail("env_overrides",
                  f"unknown env field {key!r} (allowed: "
                  f"{', '.join(_ENV_DEFAULTS)})")
        canonical = env_alias.get(key, key)
        if canonical in overrides:
            _fail("env_overrides", f"duplicate field {canonical!r}")
        overrides[canonical] = value
    env = _defaults(_ENV_DEFAULTS)
    env.update(overrides)
    action = _defaults(_ACTION_DEFAULTS)
    action["profile"] = action_profile
    if action_profile == "discrete":
        action["table_rows"] = 27
    raw = {
        "version": 1,
        "env": env,
        "action": action,
        "observation": {"profile": obs_profile},
        "reward": {"profile": reward_profile},
        "reset": {"profile": reset_profile},
        "train": _defaults(_TRAIN_DEFAULTS),
        "logging": _defaults(_LOGGING_DEFAULTS),
        "checkpoint": _defaults(_CHECKPOINT_DEFAULTS),
        "extra": {},
        "schedule": {},
        "data": {},
        "architecture": {},
        "policy": {},
        "data_types": {},
        "custom": {},
    }
    return cls.from_dict(raw)


def from_existing_profiles(
    obs_profile: str = "nexto", reward_profile: str = "nexto",
    reset_profile: str = "default", action_profile: str = "continuous",
    **env_overrides: Any
) -> TrainingProfile:
    """Create a universal profile from the four built-in profile names."""

    return TrainingProfile.from_existing_profiles(
        obs_profile=obs_profile, reward_profile=reward_profile,
        reset_profile=reset_profile, action_profile=action_profile,
        **env_overrides
    )


def _generated_action_rows(rows: int) -> list[list[float]]:
    table: list[list[float]] = []
    for row in range(rows):
        table.append([
            float((row % 3) - 1),
            float(((row // 3) % 3) - 1),
            float(((row // 9) % 3) - 1) if rows > 9 else 0.0,
            float(((row // 27) % 3) - 1) if rows > 27 else 0.0,
            0.0,
            1.0 if row % 7 == 6 else 0.0,
            1.0 if (row // 9) % 2 == 1 else 0.0,
            1.0 if row % 11 == 10 else 0.0,
        ])
    return table


def materialize_action_table(
    profile: TrainingProfile | Mapping[str, Any], device: Any = None,
    torch_module: Any = None
) -> Any:
    """Return a float32 contiguous torch tensor [rows, 8], or None.

    Continuous profiles return None.  Discrete profiles use explicit
    ``action.table`` rows when present; a row count alone materializes the
    deterministic finite table used by ``tools/bench_rl_colab.py``.  PyTorch
    is imported lazily and the default device is CPU.
    """

    canonical = _as_profile(profile)
    action = canonical.action
    if action["profile"] == "continuous":
        return None
    rows = action["table_rows"]
    data = action["table"]
    if data is None:
        data = _generated_action_rows(rows)
    if torch_module is None:
        try:
            torch_module = importlib.import_module("torch")
        except ImportError as exc:
            raise ImportError(
                "materialize_action_table requires PyTorch for discrete "
                "action tables; install torch or pass torch_module"
            ) from exc
    try:
        dtype = torch_module.float32
    except AttributeError as exc:
        raise TypeError(
            "torch_module must expose float32 and tensor()"
        ) from exc
    kwargs: dict[str, Any] = {"dtype": dtype}
    if device is not None:
        kwargs["device"] = device
    try:
        tensor = torch_module.tensor(data, **kwargs)
        tensor = tensor.contiguous()
    except (RuntimeError, AttributeError, TypeError) as exc:
        raise ProfileFormatError(
            f"could not materialize action table: {exc}"
        ) from exc
    return tensor


def resolve_object(spec: Any) -> Any:
    """Resolve an import path (``module:attr``), callable, or spec dict.

    Callables are returned unchanged.  A spec dict resolves its ``type``
    (aliases: target/path/import/class/cls/object/entrypoint); constructor
    ``kwargs``/``args``/``factory`` are handled by :func:`build_policy`.
    """

    if callable(spec):
        return spec
    if isinstance(spec, Mapping):
        canonical = _canonical_code_spec(spec, "spec")
        if not canonical:
            _fail("spec", "empty object specification")
        target = canonical["type"]
        if callable(target):
            return target
        if isinstance(target, str):
            spec = target
        else:  # pragma: no cover - canonicalization rejects this
            raise _type_error("spec.type", "str or callable", target)
    if not isinstance(spec, str):
        raise _type_error("spec", "import path string or callable", spec)
    text = spec.strip()
    if not text:
        _fail("spec", "import path must not be empty")
    if ":" in text:
        module_name, attr_path = text.split(":", 1)
        if not module_name or not attr_path:
            _fail("spec", f"invalid import path {spec!r}; expected "
                          "'package.module:Attribute'")
        try:
            obj: Any = importlib.import_module(module_name)
        except Exception as exc:
            raise ProfileResolutionError(
                f"cannot import module {module_name!r} from {spec!r}: {exc}"
            ) from exc
        for part in attr_path.split("."):
            if not part or not hasattr(obj, part):
                raise ProfileResolutionError(
                    f"cannot resolve attribute {attr_path!r} in module "
                    f"{module_name!r} from {spec!r}"
                )
            obj = getattr(obj, part)
        return obj
    # Allow "package.module.Attribute" as a convenience when it has a dot.
    if "." not in text:
        _fail("spec", f"invalid import path {spec!r}; expected "
                      "'package.module:Attribute'")
    module_name, attr = text.rsplit(".", 1)
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        raise ProfileResolutionError(
            f"cannot import object {spec!r}; expected import path "
            f"'package.module:Attribute' ({exc})"
        ) from exc
    if not attr or not hasattr(module, attr):
        raise ProfileResolutionError(
            f"cannot resolve attribute {attr!r} in module {module_name!r} "
            f"from {spec!r}"
        )
    return getattr(module, attr)


def _accepts_keyword(func: Any, name: str) -> bool:
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return True
    for parameter in signature.parameters.values():
        if parameter.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if parameter.name == name and parameter.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _names_keyword(func: Any, name: str) -> bool:
    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError):
        return False
    parameter = signature.parameters.get(name)
    return parameter is not None and parameter.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def construct_policy(
    target: Any, args: Sequence[Any] = (), kwargs: Mapping[str, Any] | None = None,
    obs_shapes: Any = None, action_shape: Any = None,
    extra: Mapping[str, Any] | None = None, label: str = "policy"
) -> Any:
    """Invoke a resolved policy factory with the canonical keyword contract.

    ``obs_shapes`` and ``action_shape`` are injected when the callable accepts
    them (by name or ``**kwargs``). Each ``extra`` entry (for example
    ``obs_dim``, ``action_spec``, ``device``) is injected only when the
    callable names that parameter explicitly. Explicit ``kwargs`` always win.
    """

    if not callable(target):
        _fail("architecture.type", f"resolved object {target!r} is not callable")
    call_kwargs = dict(kwargs or {})
    if "obs_shapes" not in call_kwargs and _accepts_keyword(target, "obs_shapes"):
        call_kwargs["obs_shapes"] = obs_shapes
    if "action_shape" not in call_kwargs and _accepts_keyword(
        target, "action_shape"
    ):
        call_kwargs["action_shape"] = action_shape
    for name, value in (extra or {}).items():
        if name not in call_kwargs and _names_keyword(target, name):
            call_kwargs[name] = value
    try:
        return target(*args, **call_kwargs)
    except ProfileValidationError:
        raise
    except Exception as exc:
        raise ProfileResolutionError(
            f"failed to construct policy from {label!r}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def build_policy(
    profile: TrainingProfile | Mapping[str, Any], obs_shapes: Any,
    action_shape: Any = None, extra: Mapping[str, Any] | None = None
) -> Any:
    """Resolve and construct a user-supplied policy/network factory.

    The architecture is read from ``profile.architecture`` or
    ``profile.policy``.  With ``factory=True`` (the default) the resolved
    callable is invoked through :func:`construct_policy`: ``obs_shapes`` and
    ``action_shape`` are injected when accepted, ``extra`` entries only when
    named explicitly, and explicit kwargs take precedence.  With
    ``factory=False`` the resolved object (for example a registered singleton)
    is returned unchanged and must not carry args/kwargs.
    """

    canonical = _as_profile(profile)
    architecture = canonical._canonical_dict()["architecture"]
    policy = canonical._canonical_dict()["policy"]
    if architecture and policy and architecture != policy:
        _fail("architecture/policy",
              "specify either architecture or policy, not two different specs")
    spec = architecture or policy
    if not spec:
        _fail("architecture", "no policy hierarchy/architecture is specified; "
                              "set architecture or policy to an import path, "
                              "callable, or spec dict")
    spec = _canonical_code_spec(spec, "architecture")
    target = resolve_object(spec["type"])
    args = copy.deepcopy(spec["args"])
    kwargs = copy.deepcopy(spec["kwargs"])
    if not spec["factory"]:
        if args or kwargs:
            _fail("architecture",
                  "factory=False uses the resolved object directly and "
                  "cannot accept args/kwargs")
        return target
    return construct_policy(target, args, kwargs, obs_shapes=obs_shapes,
                            action_shape=action_shape, extra=extra,
                            label=str(spec["type"]))


def has_policy_spec(profile: TrainingProfile | Mapping[str, Any]) -> bool:
    """Whether ``profile`` declares an ``architecture`` or ``policy`` spec."""

    canonical = _as_profile(profile)
    data = canonical._canonical_dict()
    return bool(data["architecture"] or data["policy"])


def data_type_specs(
    profile: TrainingProfile | Mapping[str, Any]
) -> Any:
    """Return fresh arbitrary custom dtype/format declarations.

    The declarations live in ``profile.data_types`` (dict or list) and are
    preserved as JSON-compatible data, including names, bit widths, strides,
    shapes and field layouts.  No interpretation or coercion is applied.
    """

    canonical = _as_profile(profile)
    specs = canonical._canonical_dict()["data_types"]
    if isinstance(specs, dict) and not specs:
        custom = canonical._canonical_dict()["custom"]
        if isinstance(custom, dict) and "data_types" in custom:
            return copy.deepcopy(custom["data_types"])
    return copy.deepcopy(specs)


def train_stepper_kwargs(
    profile: TrainingProfile | Mapping[str, Any],
    action_table: Any = None
) -> dict[str, Any]:
    """Map a profile to exact TrainStepper/RLTrainEnv constructor kwargs."""

    canonical = _as_profile(profile)
    c = canonical.to_dict()
    env = c["env"]
    observation = c["observation"]
    reward = c["reward"]
    reset = c["reset"]
    action = c["action"]
    if observation["profile"] == "custom":
        obs_profile = "raw_flat"
        obs_spec = copy.deepcopy(observation["obs_spec"])
    else:
        obs_profile = observation["profile"]
        obs_spec = None
    if reward["profile"] == "custom":
        reward_profile = "nexto"
        reward_spec = copy.deepcopy(reward["reward_spec"])
    else:
        reward_profile = reward["profile"]
        reward_spec = None
    if reset["profile"] == "custom":
        reset_profile = "default"
        reset_spec = copy.deepcopy(reset["reset_spec"])
    else:
        reset_profile = reset["profile"]
        reset_spec = None
    if action["profile"] == "continuous":
        if action_table is not None:
            _fail("action_table",
                  "must be None for continuous action profiles")
        action_spec = {"kind": "continuous8", "rows": 0}
    else:
        if action_table is None:
            action_table = materialize_action_table(canonical)
        action_spec = {
            "kind": "discrete_lookup",
            "rows": action["table_rows"],
        }
    return {
        "soccar_dir": env["soccar_dir"],
        "count": env["count"],
        "device_index": env["device_index"],
        "seed": env["seed"],
        "obs_profile": obs_profile,
        "reward_profile": reward_profile,
        "reset_profile": reset_profile,
        "action_profile": action["profile"],
        "action_table": action_table,
        "ticks": env["ticks"],
        "max_episode_steps": env["max_episode_steps"],
        "max_steps_since_touch": env["max_steps_since_touch"],
        "collect_final_obs": env["collect_final_obs"],
        "obs_spec": obs_spec,
        "reward_spec": reward_spec,
        "reset_spec": reset_spec,
        "action_spec": action_spec,
    }


def trainer_kwargs(
    profile: TrainingProfile | Mapping[str, Any]
) -> dict[str, Any]:
    """Map a profile to RLTrainEnv constructor kwargs."""

    return train_stepper_kwargs(profile)


def train_args(
    profile: TrainingProfile | Mapping[str, Any],
    out_dir: str | Path | None = None
) -> TrainArgs:
    """Map a profile to ``tools/train_nexto_rl.py`` argument attributes.

    Custom observation/reward/reset sections map to ``"custom"``; the trainer
    then needs the profile itself (``--profile``) to receive the specs.
    """

    canonical = _as_profile(profile)
    c = canonical.to_dict()
    env = c["env"]
    train = c["train"]
    logging = c["logging"]
    resolved_out = out_dir if out_dir is not None else logging["log_dir"]
    if resolved_out is not None:
        resolved_out = str(Path(resolved_out))
    return TrainArgs(
        soccar=env["soccar_dir"],
        obs_profile=c["observation"]["profile"],
        reward_profile=c["reward"]["profile"],
        reset_profile=c["reset"]["profile"],
        count=env["count"],
        rollout_steps=train["rollout_steps"],
        updates=train["updates"],
        epochs=train["epochs"],
        minibatch_size=train["minibatch_size"],
        hidden=train["hidden"],
        lr=train["lr"],
        gamma=train["gamma"],
        lam=train["lam"],
        clip_eps=train["clip_eps"],
        vf_coef=train["vf_coef"],
        ent_coef=train["ent_coef"],
        grad_clip=train["grad_clip"],
        ticks=env["ticks"],
        max_episode_steps=env["max_episode_steps"],
        max_steps_since_touch=env["max_steps_since_touch"],
        collect_final_obs=env["collect_final_obs"],
        seed=env["seed"],
        device_index=train["device_index"],
        smoke=False,
        out_dir=resolved_out,
    )
