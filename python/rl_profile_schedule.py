"""Live training-profile schedules and hot-reload helpers for RL training.

Stdlib only.  ``rl_profile`` (and torch / the trainer / extension) are loaded
lazily so importing this module never pulls in CUDA or torch.

* :class:`ProfileSchedule` validates an ordered list of scheduled overrides.
  Environment-live reward / reset weight changes are applied atomically via
  ``env.set_reward_weights`` and ``env.set_reset_weights``.  Trainer
  hyper-parameters (``reward_scale``, ``lr``, ``gamma``, ``lam``) are returned
  as suggestions for the caller, never applied to the environment.
* :class:`LiveProfileFile` watches a JSON / TOML profile for changed contents
  or mtime.  Only live weights are applied in place; any structural change
  raises :class:`RebuildRequired` without mutating the environment or the
  accepted snapshot.  Malformed files raise :class:`ProfileFileError` and
  preserve the previous snapshot.
* :func:`apply_update` combines both at a training update boundary.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math
import numbers
import os
from collections.abc import Iterable, Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import Any

try:
    import tomllib
except ImportError:  # pragma: no cover - Python < 3.11
    tomllib = None

__all__ = [
    "ProfileSchedule",
    "LiveProfileFile",
    "RebuildRequired",
    "ScheduleError",
    "StageValidationError",
    "ProfileFileError",
    "apply_update",
    "LIVE_PROFILE_KEYS",
]

# Canonical profile fields that can be changed without rebuilding the runtime.
LIVE_PROFILE_KEYS = ("reward.weights", "reset.weights", "reset.kickoff_weight")
_STAGE_KEYS = frozenset(
    {"at_update", "name", "reward_weights", "reset", "reward_scale", "lr", "gamma", "lam"}
)
_HYPERPARAM_KEYS = ("reward_scale", "lr", "gamma", "lam")
_MAX_RESET_WEIGHT = 1e6


class ScheduleError(ValueError):
    """Base error for schedule / live-profile failures."""


class StageValidationError(ScheduleError):
    """A stage or live update failed validation (nothing was mutated)."""


class ProfileFileError(ScheduleError):
    """A live profile file could not be read, parsed or validated."""


class RebuildRequired(ScheduleError):
    """The live profile changed in a way that needs a new env/trainer build."""

    def __init__(self, reason: str, changes: Any = None) -> None:
        self.reason = str(reason)
        self.changes = list(changes) if changes is not None else []
        super().__init__("profile structural change requires rebuild: " + self.reason)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _as_finite_float(
    value: Any,
    what: str,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise StageValidationError(f"{what} must be a finite number, got {value!r}")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise StageValidationError(f"{what} must be a finite number: {exc}") from exc
    if not math.isfinite(result):
        raise StageValidationError(f"{what} must be finite, got {value!r}")
    if minimum is not None and result < minimum:
        raise StageValidationError(f"{what} must be >= {minimum}, got {value!r}")
    if maximum is not None and result > maximum:
        raise StageValidationError(f"{what} must be <= {maximum}, got {value!r}")
    return result


def _as_sequence(value: Any, what: str) -> list[Any]:
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(
        value, Iterable
    ):
        raise StageValidationError(f"{what} must be a list of numbers, got {value!r}")
    return list(value)


def _validate_reward_weights(value: Any, what: str = "reward_weights") -> list[float]:
    items = _as_sequence(value, what)
    return [_as_finite_float(item, f"{what}[{i}]") for i, item in enumerate(items)]


def _validate_reset(value: Any, what: str = "reset") -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise StageValidationError(f"{what} must be a mapping, got {value!r}")
    unknown = sorted(set(value) - {"kickoff_weight", "weights"})
    if unknown:
        raise StageValidationError(f"{what} has unknown keys: {unknown}")
    if not value:
        raise StageValidationError(f"{what} must set kickoff_weight and/or weights")
    result: dict[str, Any] = {}
    if "kickoff_weight" in value and value["kickoff_weight"] is not None:
        result["kickoff_weight"] = _as_finite_float(
            value["kickoff_weight"],
            f"{what}.kickoff_weight",
            minimum=0.0,
            maximum=_MAX_RESET_WEIGHT,
        )
    if "weights" in value and value["weights"] is not None:
        items = _as_sequence(value["weights"], f"{what}.weights")
        if len(items) > 8:
            raise StageValidationError(
                f"{what}.weights accepts at most 8 entries, got {len(items)}"
            )
        result["weights"] = [
            _as_finite_float(
                item,
                f"{what}.weights[{i}]",
                minimum=0.0,
                maximum=_MAX_RESET_WEIGHT,
            )
            for i, item in enumerate(items)
        ]
    if not result:
        raise StageValidationError(f"{what} must set kickoff_weight and/or weights")
    return result


def _normalize_stage(stage: Any, index: int = 0) -> dict[str, Any]:
    if not isinstance(stage, Mapping):
        raise StageValidationError(
            f"schedule stage {index} must be a mapping, got {type(stage).__name__}"
        )
    unknown = sorted(set(stage) - _STAGE_KEYS)
    if unknown:
        raise StageValidationError(f"schedule stage {index} has unknown keys: {unknown}")
    if "at_update" not in stage:
        raise StageValidationError(f"schedule stage {index} is missing at_update")
    at_update = stage["at_update"]
    if not _is_int(at_update) or at_update < 0:
        raise StageValidationError(
            f"schedule stage {index} at_update must be an int >= 0, got {at_update!r}"
        )
    info: dict[str, Any] = {"at_update": int(at_update)}
    if "name" in stage and stage["name"] is not None:
        if not isinstance(stage["name"], str):
            raise StageValidationError(
                f"schedule stage {index} name must be a string, got {stage['name']!r}"
            )
        info["name"] = stage["name"]
    if "reward_weights" in stage and stage["reward_weights"] is not None:
        info["reward_weights"] = _validate_reward_weights(
            stage["reward_weights"], f"stage {index} reward_weights"
        )
    if "reset" in stage and stage["reset"] is not None:
        info["reset"] = _validate_reset(stage["reset"], f"stage {index} reset")
    hyperparams: dict[str, float] = {}
    if "reward_scale" in stage and stage["reward_scale"] is not None:
        hyperparams["reward_scale"] = _as_finite_float(
            stage["reward_scale"],
            f"stage {index} reward_scale",
            minimum=0.0,
        )
    if "lr" in stage and stage["lr"] is not None:
        hyperparams["lr"] = _as_finite_float(
            stage["lr"], f"stage {index} lr", minimum=0.0
        )
        if hyperparams["lr"] == 0.0:
            raise StageValidationError(f"stage {index} lr must be > 0")
    if "gamma" in stage and stage["gamma"] is not None:
        hyperparams["gamma"] = _as_finite_float(
            stage["gamma"], f"stage {index} gamma", minimum=0.0, maximum=1.0
        )
    if "lam" in stage and stage["lam"] is not None:
        hyperparams["lam"] = _as_finite_float(
            stage["lam"], f"stage {index} lam", minimum=0.0, maximum=1.0
        )
    if hyperparams:
        info["hyperparams"] = hyperparams
    return info


def _import_rl_profile() -> Any:
    for name in ("rl_profile", "python.rl_profile"):
        try:
            module = importlib.import_module(name)
        except ModuleNotFoundError as exc:
            missing = exc.name or ""
            if missing == name or name.endswith(missing) or missing == "rl_profile":
                continue
            raise
        if module is not None:
            return module
    return None


def _raw_load(path: Path) -> Any:
    suffix = path.suffix.lower()
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ProfileFileError(f"cannot read profile file {path}: {exc}") from exc
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ProfileFileError(f"profile file {path} is not UTF-8: {exc}") from exc
    try:
        if suffix == ".json":
            return json.loads(text)
        if suffix in (".toml", ".tml"):
            if tomllib is None:  # pragma: no cover
                raise ProfileFileError("TOML support requires Python 3.11+ tomllib")
            return tomllib.loads(text)
    except ProfileFileError:
        raise
    except Exception as exc:
        raise ProfileFileError(f"cannot parse profile file {path}: {exc}") from exc
    raise ProfileFileError(f"unsupported profile file extension {suffix!r} for {path}")


def _load_profile(path: Path) -> Any:
    module = _import_rl_profile()
    if module is not None:
        loader = getattr(module, "load", None)
        if not callable(loader):
            loader = getattr(module, "load_profile", None)
        if callable(loader):
            return loader(str(path))
        profile_cls = getattr(module, "TrainingProfile", None)
        for method_name in ("from_file", "load"):
            method = getattr(profile_cls, method_name, None)
            if callable(method):
                return method(str(path))
    return _raw_load(path)


def _profile_to_dict(profile: Any) -> dict[str, Any]:
    if isinstance(profile, Mapping):
        return copy.deepcopy(dict(profile))
    for method_name in ("to_dict", "as_dict"):
        method = getattr(profile, method_name, None)
        if callable(method):
            result = method()
            if isinstance(result, Mapping):
                return copy.deepcopy(dict(result))
    try:
        import dataclasses

        if dataclasses.is_dataclass(profile):
            return copy.deepcopy(dataclasses.asdict(profile))
    except Exception:
        pass
    if hasattr(profile, "__dict__"):
        return copy.deepcopy(
            {key: value for key, value in vars(profile).items() if not key.startswith("_")}
        )
    raise ProfileFileError(
        f"profile loader returned unsupported object {type(profile).__name__}"
    )


def _extract_stages(source: Any) -> list[Any]:
    if source is None:
        return []
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        raw = _raw_load(path)
        if isinstance(raw, list):
            return _extract_stages(raw)
        if isinstance(raw, Mapping) and (
            "schedule" in raw
            or "stages" in raw
            or "at_update" in raw
            or (
                isinstance(raw.get("extra"), Mapping)
                and ("schedule" in raw["extra"] or "stages" in raw["extra"])
            )
        ):
            return _extract_stages(raw)
        loaded = _load_profile(path)
        return _extract_stages(loaded)
    if isinstance(source, Mapping):
        if not source:
            return []
        for key in ("schedule", "stages"):
            if key in source:
                value = source[key]
                if value is None:
                    return []
                if isinstance(value, Mapping):
                    if not value:
                        return []
                    if "stages" in value:
                        return _extract_stages(value["stages"])
                    if "schedule" in value:
                        return _extract_stages(value["schedule"])
                return _extract_stages(value)
        extra = source.get("extra")
        if isinstance(extra, Mapping):
            for key in ("schedule", "stages"):
                if key in extra and extra[key] is not None:
                    return _extract_stages(extra[key])
        if "at_update" in source:
            return [source]
        raise ScheduleError("profile has no schedule/stages to build ProfileSchedule")
    if isinstance(source, (list, tuple)):
        return list(source)
    fallback: Any = None
    seen_nonempty = False
    for attr in ("schedule", "stages"):
        if hasattr(source, attr):
            value = getattr(source, attr)
            if value is not None and value != {} and value != []:
                seen_nonempty = True
                if attr == "schedule":
                    fallback = value
                else:
                    return _extract_stages(value)
            elif value is not None and fallback is None:
                fallback = value
    if seen_nonempty and fallback is not None:
        return _extract_stages(fallback)
    extra = getattr(source, "extra", None)
    if isinstance(extra, Mapping):
        for key in ("schedule", "stages"):
            if key in extra and extra[key] is not None:
                return _extract_stages(extra[key])
    if fallback is not None:
        return _extract_stages(fallback)
    if callable(getattr(source, "to_dict", None)) or hasattr(source, "__dict__"):
        data = _profile_to_dict(source)
        extra = data.get("extra") if isinstance(data, Mapping) else None
        if isinstance(extra, Mapping) and extra.get("schedule") is not None:
            return _extract_stages(extra["schedule"])
        if isinstance(data, Mapping):
            for key in ("schedule", "stages"):
                if key in data and data[key] is not None:
                    return _extract_stages(data[key])
        return []
    raise ScheduleError(
        f"cannot build ProfileSchedule from {type(source).__name__}"
    )


def _env_reward_term_count(env: Any) -> int | None:
    getter = getattr(env, "reward_weights", None)
    if not callable(getter):
        return None
    info = getter()
    if isinstance(info, Mapping):
        if info.get("term_count") is not None:
            return int(info["term_count"])
        if info.get("weights") is not None:
            return len(info["weights"])
        return None
    if isinstance(info, Sequence) and not isinstance(info, (str, bytes)):
        return len(info)
    return None


def _env_reset_state(env: Any) -> dict[str, Any] | None:
    getter = getattr(env, "reset_weights", None)
    if not callable(getter):
        return None
    info = getter()
    if isinstance(info, Mapping):
        return copy.deepcopy(dict(info))
    if isinstance(info, Sequence) and not isinstance(info, (str, bytes)):
        return {"weights": list(info)}
    return None


def _validate_against_env(env: Any, stages: list[dict[str, Any]]) -> None:
    term_count: int | None = None
    term_count_loaded = False
    reset_state: dict[str, Any] | None = None
    reset_loaded = False
    for stage in stages:
        label = f"stage at_update={stage['at_update']}"
        if "reward_weights" in stage:
            if not term_count_loaded:
                term_count = _env_reward_term_count(env)
                term_count_loaded = True
            weights = stage["reward_weights"]
            if term_count is not None and len(weights) != term_count:
                raise StageValidationError(
                    f"{label} reward_weights has length {len(weights)}, "
                    f"expected {term_count}"
                )
        if "reset" in stage:
            if not reset_loaded:
                reset_state = _env_reset_state(env)
                reset_loaded = True
            reset = stage["reset"]
            if "weights" in reset and reset_state is not None:
                current = reset_state.get("weights")
                if isinstance(current, Sequence) and not isinstance(
                    current, (str, bytes)
                ):
                    if len(reset["weights"]) > len(current):
                        raise StageValidationError(
                            f"{label} reset.weights has length "
                            f"{len(reset['weights'])}, expected at most {len(current)}"
                        )


def _env_snapshot(env: Any) -> dict[str, Any]:
    snap: dict[str, Any] = {}
    rw = getattr(env, "reward_weights", None)
    if callable(rw):
        try:
            info = rw()
            if isinstance(info, Mapping) and "weights" in info:
                snap["reward_weights"] = list(info["weights"])
        except Exception:
            pass
    if getattr(env, "reset_weights", None) is not None:
        try:
            info = _env_reset_state(env)
            if info is not None and "weights" in info:
                snap["reset"] = {
                    key: copy.deepcopy(info[key])
                    for key in ("kickoff_weight", "weights")
                    if key in info
                }
        except Exception:
            pass
    return snap


def _env_restore(env: Any, snap: dict[str, Any]) -> None:
    try:
        if "reward_weights" in snap and callable(getattr(env, "set_reward_weights", None)):
            env.set_reward_weights(list(snap["reward_weights"]))
    except Exception:
        pass
    try:
        if "reset" in snap and callable(getattr(env, "set_reset_weights", None)):
            kwargs: dict[str, Any] = {}
            if "kickoff_weight" in snap["reset"]:
                kwargs["kickoff_weight"] = snap["reset"]["kickoff_weight"]
            if "weights" in snap["reset"]:
                kwargs["weights"] = list(snap["reset"]["weights"])
            if kwargs:
                env.set_reset_weights(**kwargs)
    except Exception:
        pass


def _apply_stage_to_env(env: Any, stage: Mapping[str, Any]) -> None:
    if "reward_weights" in stage:
        env.set_reward_weights(list(stage["reward_weights"]))
    reset = stage.get("reset")
    if reset:
        kwargs: dict[str, Any] = {}
        if "kickoff_weight" in reset:
            kwargs["kickoff_weight"] = reset["kickoff_weight"]
        if "weights" in reset:
            kwargs["weights"] = list(reset["weights"])
        env.set_reset_weights(**kwargs)


class ProfileSchedule:
    """Ordered, monotonic set of timed environment-live and trainer overrides."""

    def __init__(self, source: Any = None) -> None:
        raw_stages = _extract_stages(source)
        normalized = [_normalize_stage(stage, index) for index, stage in enumerate(raw_stages)]
        # Stable sort: stages with equal at_update keep their input order.
        normalized = [
            stage
            for _, stage in sorted(
                enumerate(normalized), key=lambda pair: (pair[1]["at_update"], pair[0])
            )
        ]
        self._stages: list[dict[str, Any]] = normalized
        self._last_applied: int = -1

    @classmethod
    def from_profile(cls, profile: Any) -> "ProfileSchedule":
        return cls(profile)

    def __len__(self) -> int:
        return len(self._stages)

    def __iter__(self):
        return iter(self.stages)

    def __repr__(self) -> str:
        return (
            f"ProfileSchedule(stages={len(self._stages)}, "
            f"last_applied={self._last_applied})"
        )

    @property
    def stages(self) -> list[dict[str, Any]]:
        """Deep copy of the normalized stages in ascending at_update order."""
        return copy.deepcopy(self._stages)

    @property
    def last_applied(self) -> int:
        return self._last_applied

    # Backwards-friendly alias.
    @property
    def last_update(self) -> int:
        return self._last_applied

    def reset(self) -> None:
        """Forget which boundaries were applied (does not touch any env)."""
        self._last_applied = -1

    @staticmethod
    def _check_update(current_update: Any) -> int:
        if not _is_int(current_update) or current_update < 0:
            raise ScheduleError(
                f"current_update must be an int >= 0, got {current_update!r}"
            )
        return int(current_update)

    def updates_due(self, current_update: int) -> list[dict[str, Any]]:
        """All stages with at_update <= current_update, in apply order."""
        current = self._check_update(current_update)
        return [copy.deepcopy(stage) for stage in self._stages if stage["at_update"] <= current]

    def pending_updates(self, current_update: int) -> list[dict[str, Any]]:
        """Stages that would be applied now (last_applied < at_update <= current)."""
        current = self._check_update(current_update)
        return [
            copy.deepcopy(stage)
            for stage in self._stages
            if self._last_applied < stage["at_update"] <= current
        ]

    def cumulative_override(self, current_update: int) -> dict[str, Any]:
        """Merge of every stage up to current_update (later stages win)."""
        current = self._check_update(current_update)
        result: dict[str, Any] = {"hyperparams": {}}
        for stage in self._stages:
            if stage["at_update"] > current:
                break
            if "reward_weights" in stage:
                result["reward_weights"] = list(stage["reward_weights"])
            if "reset" in stage:
                merged_reset = copy.deepcopy(result.get("reset", {}))
                merged_reset.update(copy.deepcopy(stage["reset"]))
                result["reset"] = merged_reset
            if stage.get("hyperparams"):
                result["hyperparams"].update(stage["hyperparams"])
        return result

    def apply(self, env: Any, current_update: int) -> dict[str, Any]:
        """Atomically apply pending stages up to the current update boundary.

        Stages with ``at_update <= current_update`` and
        ``at_update > last_applied`` are validated first against the
        environment's live shapes and then applied in order.  Regressing or
        repeating an update index is a harmless no-op (monotonic/idempotent).
        """
        current = self._check_update(current_update)
        if current <= self._last_applied:
            return {
                "applied": [],
                "stages": [],
                "hyperparams": {},
                "last_applied": self._last_applied,
                "changed": False,
                "status": "unchanged",
            }
        due = [
            stage
            for stage in self._stages
            if self._last_applied < stage["at_update"] <= current
        ]
        if due:
            _validate_against_env(env, due)
        snapshot = _env_snapshot(env) if due else {}
        entries: list[dict[str, Any]] = []
        hyperparams: dict[str, float] = {}
        try:
            for stage in due:
                _apply_stage_to_env(env, stage)
                entry = {
                    key: copy.deepcopy(value)
                    for key, value in stage.items()
                    if key != "hyperparams"
                }
                if stage.get("hyperparams"):
                    entry["hyperparams"] = copy.deepcopy(stage["hyperparams"])
                    hyperparams.update(stage["hyperparams"])
                entries.append(entry)
        except Exception as exc:
            if due:
                _env_restore(env, snapshot)
            raise StageValidationError(
                f"schedule stage application failed at update {current}: {exc}"
            ) from exc
        self._last_applied = current
        return {
            "applied": entries,
            "stages": entries,
            "hyperparams": hyperparams,
            "last_applied": self._last_applied,
            "changed": bool(entries),
            "status": "applied" if entries else "unchanged",
        }


def _dig(mapping: Any, dotted: str) -> Any:
    if not isinstance(mapping, Mapping):
        return None
    current: Any = mapping
    for part in dotted.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return None
        current = current[part]
    return current


def _collect_diff_paths(old: Any, new: Any, prefix: str = "") -> list[str]:
    if isinstance(old, Mapping) and isinstance(new, Mapping):
        paths: list[str] = []
        keys = sorted(set(old) | set(new), key=str)
        for key in keys:
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in old or key not in new:
                paths.append(path)
            else:
                paths.extend(_collect_diff_paths(old[key], new[key], path))
        return paths
    if old != new:
        return [prefix or "<root>"]
    return []


def _strip_live(profile_dict: dict[str, Any]) -> dict[str, Any]:
    stripped = copy.deepcopy(profile_dict)
    reward = stripped.get("reward")
    if isinstance(reward, MutableMapping) and "weights" in reward:
        reward["weights"] = None
    reset = stripped.get("reset")
    if isinstance(reset, MutableMapping):
        if "weights" in reset:
            reset["weights"] = None
        if "kickoff_weight" in reset:
            reset["kickoff_weight"] = None
    return stripped


def _structural_changes(old_dict: Mapping[str, Any], new_dict: Mapping[str, Any]) -> list[str]:
    return [path for path in _collect_diff_paths(old_dict, new_dict) if path not in LIVE_PROFILE_KEYS]


def _fallback_split(
    old_dict: Mapping[str, Any], new_dict: Mapping[str, Any]
) -> tuple[dict[str, Any], bool]:
    live: dict[str, Any] = {}
    old_rw = _dig(old_dict, "reward.weights")
    new_rw = _dig(new_dict, "reward.weights")
    if old_rw != new_rw and new_rw is not None:
        live["reward_weights"] = copy.deepcopy(new_rw)
    old_reset_weights = _dig(old_dict, "reset.weights")
    new_reset_weights = _dig(new_dict, "reset.weights")
    if old_reset_weights != new_reset_weights and new_reset_weights is not None:
        live["reset_weights"] = copy.deepcopy(new_reset_weights)
    old_kick = _dig(old_dict, "reset.kickoff_weight")
    new_kick = _dig(new_dict, "reset.kickoff_weight")
    if old_kick != new_kick and new_kick is not None:
        live["kickoff_weight"] = new_kick
    needs_rebuild = _strip_live(dict(old_dict)) != _strip_live(dict(new_dict))
    return live, needs_rebuild


def _call_split_live_update(
    module: Any, old_obj: Any, new_obj: Any, old_dict: Any, new_dict: Any
) -> tuple[dict[str, Any], bool]:
    """Adapt the rl_profile split_live_update API (instance or module level)."""
    method = getattr(old_obj, "split_live_update", None)
    if callable(method):
        try:
            result = method(new_obj)
        except TypeError:
            result = method(new_dict)
        return _normalize_split_result(result)
    if module is not None:
        func = getattr(module, "split_live_update", None)
        if callable(func):
            result = func(old_obj, new_obj)
            return _normalize_split_result(result)
    return _fallback_split(old_dict, new_dict)


def _normalize_split_result(result: Any) -> tuple[dict[str, Any], bool]:
    if isinstance(result, tuple) and len(result) == 2:
        first, second = result
        if isinstance(first, Mapping):
            return dict(first), bool(second)
        if isinstance(second, Mapping):
            return dict(second), bool(first)
    if isinstance(result, Mapping):
        live = result.get("live")
        if live is None:
            live = result.get("live_kwargs")
        if live is None:
            live = result.get("live_changes")
        if live is None:
            live = {
                key: value
                for key, value in result.items()
                if key in ("reward_weights", "reset_weights", "kickoff_weight")
            }
        rebuild = result.get("needs_rebuild", result.get("rebuild_required", False))
        if rebuild is None:
            rebuild = False
        return dict(live), bool(rebuild)
    raise ProfileFileError(f"unsupported split_live_update result: {result!r}")


def _live_targets(live: Mapping[str, Any]) -> dict[str, Any]:
    """Validate live kwargs before touching env; returns normalized copy."""
    allowed = {"reward_weights", "reset_weights", "kickoff_weight", "reset"}
    unknown = sorted(set(live) - allowed)
    if unknown:
        raise StageValidationError(f"unsupported live update keys: {unknown}")
    out: dict[str, Any] = {}
    if live.get("reward_weights") is not None:
        out["reward_weights"] = _validate_reward_weights(
            live["reward_weights"], "live reward_weights"
        )
    reset = live.get("reset")
    if isinstance(reset, Mapping):
        normalized_reset = _validate_reset(reset, "live reset")
        if "kickoff_weight" in normalized_reset:
            out["kickoff_weight"] = normalized_reset["kickoff_weight"]
        if "weights" in normalized_reset:
            out["reset_weights"] = normalized_reset["weights"]
    elif reset is not None:
        raise StageValidationError("live reset must be a mapping")
    if live.get("kickoff_weight") is not None:
        out["kickoff_weight"] = _as_finite_float(
            live["kickoff_weight"],
            "live kickoff_weight",
            minimum=0.0,
            maximum=_MAX_RESET_WEIGHT,
        )
    if live.get("reset_weights") is not None:
        items = _as_sequence(live["reset_weights"], "live reset_weights")
        if len(items) > 8:
            raise StageValidationError(
                f"live reset_weights accepts at most 8 entries, got {len(items)}"
            )
        out["reset_weights"] = [
            _as_finite_float(
                item, f"live reset_weights[{i}]", minimum=0.0, maximum=_MAX_RESET_WEIGHT
            )
            for i, item in enumerate(items)
        ]
    return out


def _validate_live_against_env(env: Any, target: Mapping[str, Any]) -> None:
    if "reward_weights" in target:
        count = _env_reward_term_count(env)
        if count is not None and len(target["reward_weights"]) != count:
            raise StageValidationError(
                f"live reward_weights has length {len(target['reward_weights'])}, "
                f"expected {count}"
            )
    if "reset_weights" in target:
        state = _env_reset_state(env)
        if state is not None:
            current = state.get("weights")
            if isinstance(current, Sequence) and not isinstance(current, (str, bytes)):
                if len(target["reset_weights"]) > len(current):
                    raise StageValidationError(
                        f"live reset_weights has length {len(target['reset_weights'])}, "
                        f"expected at most {len(current)}"
                    )


def _apply_live_to_env(env: Any, target: Mapping[str, Any]) -> list[str]:
    changed: list[str] = []
    if "reward_weights" in target:
        env.set_reward_weights(list(target["reward_weights"]))
        changed.append("reward_weights")
    reset_keys = [k for k in ("kickoff_weight", "reset_weights") if k in target]
    if reset_keys:
        kwargs: dict[str, Any] = {}
        if "kickoff_weight" in target:
            kwargs["kickoff_weight"] = target["kickoff_weight"]
            changed.append("kickoff_weight")
        if "reset_weights" in target:
            kwargs["weights"] = list(target["reset_weights"])
            changed.append("reset_weights")
        env.set_reset_weights(**kwargs)
    return changed


class LiveProfileFile:
    """Watch a JSON/TOML profile file and apply only live weight changes."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        data = self._read_bytes()
        stat = self._stat()
        obj = self._parse()
        snapshot = _profile_to_dict(obj)
        self._profile_obj = obj
        self._snapshot = snapshot
        self._last_mtime_ns = stat.st_mtime_ns
        self.last_mtime = stat.st_mtime
        self._digest = hashlib.sha256(data).hexdigest()

    def _read_bytes(self) -> bytes:
        try:
            return self.path.read_bytes()
        except OSError as exc:
            raise ProfileFileError(
                f"cannot read live profile file {self.path}: {exc}"
            ) from exc

    def _stat(self) -> os.stat_result:
        try:
            return self.path.stat()
        except OSError as exc:
            raise ProfileFileError(
                f"cannot stat live profile file {self.path}: {exc}"
            ) from exc

    def _parse(self) -> Any:
        module = _import_rl_profile()
        try:
            if module is not None:
                loader = getattr(module, "load", None)
                if not callable(loader):
                    loader = getattr(module, "load_profile", None)
                if callable(loader):
                    obj = loader(str(self.path))
                else:
                    profile_cls = getattr(module, "TrainingProfile", None)
                    obj = None
                    for name in ("from_file", "load"):
                        method = getattr(profile_cls, name, None)
                        if callable(method):
                            obj = method(str(self.path))
                            break
                    if obj is None:
                        return _raw_load(self.path)
            else:
                # Fallback with no rl_profile: canonical dict from raw file.
                raw = _raw_load(self.path)
                if not isinstance(raw, Mapping):
                    raise ProfileFileError(
                        f"profile file {self.path} must contain a mapping/table"
                    )
                return copy.deepcopy(dict(raw))
            if obj is None:
                raise ProfileFileError(f"rl_profile could not load {self.path}")
            return obj
        except (ProfileFileError, RebuildRequired):
            raise
        except Exception as exc:
            raise ProfileFileError(
                f"malformed or invalid live profile file {self.path}: {exc}"
            ) from exc

    @property
    def last_mtime_ns(self) -> int:
        return self._last_mtime_ns

    @property
    def profile_obj(self) -> Any:
        return self._profile_obj

    @property
    def profile(self) -> dict[str, Any]:
        """Deep-copied snapshot of the last successfully accepted profile."""
        return copy.deepcopy(self._snapshot)

    @property
    def current_profile(self) -> dict[str, Any]:
        return copy.deepcopy(self._snapshot)

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy(self._snapshot)

    def __repr__(self) -> str:
        return f"LiveProfileFile({str(self.path)!r}, mtime={self.last_mtime!r})"

    def poll(self, env: Any) -> dict[str, Any] | None:
        """Check for changes; returns update info, None if unchanged.

        Raises :class:`RebuildRequired` for structural changes (without changing
        the accepted snapshot or env), :class:`ProfileFileError` for malformed
        files (old snapshot preserved), or :class:`StageValidationError` if a
        live update is rejected (old snapshot and env preserved).
        """
        data = self._read_bytes()
        stat = self._stat()
        digest = hashlib.sha256(data).hexdigest()
        if digest == self._digest:
            # Same contents (maybe touched): remember the new mtime, no reload.
            self.last_mtime = stat.st_mtime
            self._last_mtime_ns = stat.st_mtime_ns
            return None
        new_obj = self._parse()
        new_dict = _profile_to_dict(new_obj)
        module = _import_rl_profile()
        live_kwargs, needs_rebuild = _call_split_live_update(
            module, self._profile_obj, new_obj, self._snapshot, new_dict
        )
        if needs_rebuild:
            changes = _structural_changes(self._snapshot, new_dict)
            reason = ", ".join(changes) if changes else "profile shape changed"
            raise RebuildRequired(reason, changes)
        if not live_kwargs:
            # Only formatting or equivalent live values changed.
            self._commit(new_obj, new_dict, stat, digest)
            return None
        if env is None:
            raise StageValidationError("live profile changed but env is None")
        target = _live_targets(live_kwargs)
        if not target:
            self._commit(new_obj, new_dict, stat, digest)
            return None
        _validate_live_against_env(env, target)
        snapshot = _env_snapshot(env)
        try:
            changed = _apply_live_to_env(env, target)
        except Exception as exc:
            _env_restore(env, snapshot)
            raise StageValidationError(
                f"failed to apply live profile update from {self.path}: {exc}"
            ) from exc
        self._commit(new_obj, new_dict, stat, digest)
        info: dict[str, Any] = {
            "status": "updated",
            "changed": True,
            "applied": changed,
            "changes": copy.deepcopy(dict(live_kwargs)),
            "hyperparams": {},
            "profile": copy.deepcopy(new_dict),
            "snapshot": copy.deepcopy(new_dict),
            "mtime": stat.st_mtime,
            "last_mtime": stat.st_mtime,
        }
        if "reward_weights" in target:
            info["reward_weights"] = list(target["reward_weights"])
        if "kickoff_weight" in target or "reset_weights" in target:
            info["reset"] = {}
            if "kickoff_weight" in target:
                info["reset"]["kickoff_weight"] = target["kickoff_weight"]
                info["kickoff_weight"] = target["kickoff_weight"]
            if "reset_weights" in target:
                info["reset"]["weights"] = list(target["reset_weights"])
                info["reset_weights"] = list(target["reset_weights"])
        return info

    def _commit(self, obj: Any, snapshot: dict[str, Any], stat: os.stat_result, digest: str) -> None:
        self._profile_obj = obj
        self._snapshot = snapshot
        self.last_mtime = stat.st_mtime
        self._last_mtime_ns = stat.st_mtime_ns
        self._digest = digest


def apply_update(
    env: Any,
    update_index: int,
    live_file: Any = None,
    schedule: Any = None,
) -> dict[str, Any]:
    """Poll the live profile and apply due schedule stages at a checkpoint.

    Returns a combined dict with ``hyperparams`` suggestions and ``status``.
    """
    if not _is_int(update_index) or update_index < 0:
        raise ScheduleError(f"update_index must be an int >= 0, got {update_index!r}")
    if live_file is not None and not hasattr(live_file, "poll"):
        live_file = LiveProfileFile(live_file)
    if schedule is not None and not hasattr(schedule, "apply"):
        schedule = ProfileSchedule(schedule)
    live_info = live_file.poll(env) if live_file is not None else None
    schedule_info = schedule.apply(env, update_index) if schedule is not None else None
    hyperparams: dict[str, float] = {}
    if schedule_info is not None:
        hyperparams.update(schedule_info.get("hyperparams") or {})
    if live_info is not None:
        hyperparams.update(live_info.get("hyperparams") or {})
    live_changed = bool(live_info and live_info.get("status") == "updated")
    schedule_changed = bool(schedule_info and schedule_info.get("changed"))
    changed = live_changed or schedule_changed
    return {
        "hyperparams": hyperparams,
        "status": "updated" if changed else "unchanged",
        "changed": changed,
        "applied": bool(schedule_changed),
        "live_applied": live_changed,
        "schedule": schedule_info,
        "live": live_info,
        "last_applied": schedule_info.get("last_applied") if schedule_info else None,
        "update_index": int(update_index),
    }
