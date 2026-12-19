#!/usr/bin/env python3
"""Colab-ready CUDA benchmark for the RL engine rollout step.

Compares observation profiles (``nexto_packed``, legacy ``nexto``, ``raw_flat``)
on separate, freshly constructed ``rocketsim_cuda_ext.TrainStepper`` instances
with identical count, seed, ticks, reward profile and deterministic synthetic
continuous actions. Each pure ``env.step(actions)`` is timed with CUDA events
(host wall time is recorded separately), with warmup iterations first and no
host synchronization inside the timed loop.

An optional Python wrapper path then emulates the trainer rollout write:
``env.step`` followed by copies of the observations into preallocated fp16
rollout buffers. Legacy ``nexto`` additionally emulates the trainer's Python
``pack_kv`` (first 3 tokens full, 34 pad tokens keeping fields 5, 6, 7, 20, 21)
before the fp16 copy; ``nexto_packed`` copies ``kvp`` directly. Pass
``--no-python-pack`` to skip the pack emulation (legacy then stores the full
``kv`` tensor cast to fp16 instead).

The extension and torch are imported lazily inside :func:`run`, so ``--help``
and the pure helper tests work on CPU-only machines. The default profile list
is ``nexto_packed,nexto``; if the installed extension does not know
``nexto_packed``, that profile is skipped with a clear message and the
remaining profiles still run.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

PROFILE_CHOICES = ("nexto_packed", "nexto", "raw_flat")
DEFAULT_PROFILES = "nexto_packed,nexto"
ACTION_WIDTH = 8
SEATS = 2
RAW_FLAT_FEATURES = 81
NEXTO_Q_FEATURES = 32
NEXTO_KV_TOKENS = 37
NEXTO_KV_FEATURES = 24
NEXTO_KV_FLAT = NEXTO_KV_TOKENS * NEXTO_KV_FEATURES
NEXTO_PAD_FIELDS = (5, 6, 7, 20, 21)
NEXTO_PACKED_KV_FEATURES = 3 * NEXTO_KV_FEATURES + 34 * len(NEXTO_PAD_FIELDS)
_PROFILE_OUTPUTS = {
    "nexto_packed": ("q", "kvp"),
    "nexto": ("q", "kv"),
    "raw_flat": ("raw_flat",),
}


class BenchError(RuntimeError):
    """Benchmark setup or measurement failure."""


class ProfileUnavailable(RuntimeError):
    """The installed extension does not provide a requested obs profile."""


def positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected an integer, got {text!r}"
        ) from exc
    if value < 1:
        raise argparse.ArgumentTypeError(
            f"expected a positive integer, got {value}"
        )
    return value


def nonnegative_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected an integer, got {text!r}"
        ) from exc
    if value < 0:
        raise argparse.ArgumentTypeError(
            f"expected a non-negative integer, got {value}"
        )
    return value


def parse_obs_profiles(text: str) -> list[str]:
    """Parse a comma-separated deduplicated list of supported obs profiles."""
    profiles: list[str] = []
    for raw in text.split(","):
        token = raw.strip().lower()
        if not token:
            raise argparse.ArgumentTypeError(
                f"empty entry in --obs-profile {text!r}; expected e.g. "
                "nexto_packed,nexto"
            )
        if token not in PROFILE_CHOICES:
            raise argparse.ArgumentTypeError(
                f"unknown obs profile {raw!r}; expected one of "
                + ", ".join(PROFILE_CHOICES)
            )
        if token not in profiles:
            profiles.append(token)
    if not profiles:
        raise argparse.ArgumentTypeError(
            "--obs-profile must contain at least one profile"
        )
    return profiles


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark TrainStepper rollout steps for nexto vs nexto_packed "
            "(and optionally raw_flat) on a CUDA GPU."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Metric conventions:\n"
            "  evt = CUDA event elapsed time on the stream; wall = host\n"
            "  perf_counter around the loop including the final synchronize.\n"
            "  env/s = env steps per second; agent/s = 2 * env/s (two seats).\n"
            "  ms/upd = ms/step * rollout-steps (steady-state estimate,\n"
            "  excludes PPO); agent/upd = count * 2 * rollout-steps.\n"
            "  obs bytes/step = float32 bytes of stepper.obs_shapes * count.\n"
            "  collect_final_obs=True: step timing includes terminal_obs work\n"
            "  (not isolated).\n"
            "  python_wrapper = step + fp16 rollout-buffer copies; legacy\n"
            "  nexto also emulates pack_kv unless --no-python-pack, which\n"
            "  copies the full kv tensor to fp16 instead.\n"
            "  A missing nexto_packed profile is reported as skipped; the\n"
            "  remaining requested profiles still run.\n"
        ),
    )
    parser.add_argument(
        "--soccar-dir",
        default="collision_meshes/soccar",
        help="directory containing the soccar collision meshes "
        "(default: collision_meshes/soccar)",
    )
    parser.add_argument(
        "--obs-profiles",
        "--obs-profile",
        dest="obs_profiles",
        type=parse_obs_profiles,
        default=parse_obs_profiles(DEFAULT_PROFILES),
        help="comma-separated obs profiles to compare in freshest steppers; "
        "choices: nexto_packed, nexto, raw_flat (default: nexto_packed,nexto)",
    )
    parser.add_argument(
        "--count",
        type=positive_int,
        default=32768,
        help="number of parallel arenas N (default: 32768)",
    )
    parser.add_argument(
        "--ticks",
        type=positive_int,
        default=8,
        help="physics ticks per rollout step in [1, 255] (default: 8)",
    )
    parser.add_argument(
        "--iters",
        type=positive_int,
        default=100,
        help="timed step iterations per path (default: 100)",
    )
    parser.add_argument(
        "--warmup",
        type=positive_int,
        default=20,
        help="warmup step iterations >= 1 before each timed path (default: 20)",
    )
    parser.add_argument(
        "--rollout-steps",
        type=positive_int,
        default=32,
        help="rollout horizon T for ms/update estimates and wrapper buffer "
        "slots (default: 32)",
    )
    parser.add_argument(
        "--reward-profile",
        choices=("nexto", "zero"),
        default="nexto",
        help="TrainStepper reward profile, same for every compared stepper "
        "(default: nexto)",
    )
    parser.add_argument(
        "--reset-profile",
        choices=("default", "none"),
        default="default",
        help="TrainStepper reset profile (default: default)",
    )
    parser.add_argument(
        "--actions",
        choices=("soft", "zero"),
        default="soft",
        help="synthetic continuous actions: fixed softly random values in "
        "[-0.1, 0.1) or all zeros (default: soft)",
    )
    parser.add_argument(
        "--device",
        type=nonnegative_int,
        default=0,
        help="CUDA device index (default: 0)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="TrainStepper seed and action-generator seed (default: 42)",
    )
    parser.add_argument(
        "--max-episode-steps",
        type=positive_int,
        default=900,
        help="TrainStepper max_episode_steps (default: 900)",
    )
    parser.add_argument(
        "--max-steps-since-touch",
        type=nonnegative_int,
        default=225,
        help="TrainStepper max_steps_since_touch, 0 disables (default: 225)",
    )
    parser.add_argument(
        "--skip-wrapper",
        action="store_true",
        help="only time pure env.step(actions); skip the Python wrapper path",
    )
    parser.add_argument(
        "--no-python-pack",
        action="store_true",
        help="do not emulate the trainer's Python pack_kv in the wrapper; "
        "legacy nexto copies the full kv tensor to fp16 instead",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="run `python -m pip install -e . --no-build-isolation` first",
    )
    parser.add_argument(
        "--out-json",
        default=None,
        help="optional path for a machine-readable JSON report",
    )
    args = parser.parse_args(argv)
    if args.ticks < 1 or args.ticks > 255:
        parser.error("--ticks must be in [1, 255]")
    return args


def update_estimate(
    ms_per_step: float,
    count: int,
    rollout_steps: int,
    seats: int = SEATS,
) -> dict[str, Any]:
    """Estimate one T-step rollout update from a steady-state ms/step."""
    if ms_per_step <= 0.0 or count < 1 or rollout_steps < 1 or seats < 1:
        raise ValueError(
            "update_estimate needs positive ms_per_step, count, rollout_steps "
            f"and seats; got {ms_per_step!r}, {count!r}, {rollout_steps!r}, "
            f"{seats!r}"
        )
    update_ms = float(ms_per_step) * int(rollout_steps)
    env_steps = int(count) * int(rollout_steps)
    agent_steps = env_steps * int(seats)
    update_s = update_ms / 1000.0
    return {
        "update_ms": update_ms,
        "updates_per_s": 1.0 / update_s,
        "env_steps_per_update": env_steps,
        "agent_steps_per_update": agent_steps,
        "env_steps_per_s": env_steps / update_s,
        "agent_steps_per_s": agent_steps / update_s,
    }


def timing_metrics(
    *,
    count: int,
    iters: int,
    ticks: int,
    rollout_steps: int,
    event_ms: float,
    wall_s: float,
    seats: int = SEATS,
) -> dict[str, Any]:
    """Convert timed-loop totals into per-step, throughput and update stats."""
    if count < 1 or iters < 1 or ticks < 1 or rollout_steps < 1:
        raise ValueError("timing_metrics needs positive integer configuration")
    if event_ms <= 0.0 or wall_s <= 0.0:
        raise ValueError(
            f"invalid timing measurement: event_ms={event_ms!r}, "
            f"wall_s={wall_s!r}"
        )
    event_ms_per_step = float(event_ms) / iters
    wall_ms_per_step = float(wall_s) * 1000.0 / iters
    event_env_rate = count * iters / (event_ms / 1000.0)
    wall_env_rate = count * iters / wall_s
    event_update = update_estimate(
        event_ms_per_step, count, rollout_steps, seats
    )
    wall_update = update_estimate(
        wall_ms_per_step, count, rollout_steps, seats
    )
    return {
        "seats": int(seats),
        "event_total_ms": float(event_ms),
        "wall_total_s": float(wall_s),
        "event_ms_per_step": event_ms_per_step,
        "wall_ms_per_step": wall_ms_per_step,
        "event_env_steps_per_s": event_env_rate,
        "wall_env_steps_per_s": wall_env_rate,
        "event_agent_steps_per_s": event_env_rate * seats,
        "wall_agent_steps_per_s": wall_env_rate * seats,
        "event_ticks_per_s": event_env_rate * ticks,
        "wall_ticks_per_s": wall_env_rate * ticks,
        "event_ms_per_update": event_update["update_ms"],
        "wall_ms_per_update": wall_update["update_ms"],
        "event_updates_per_s": event_update["updates_per_s"],
        "wall_updates_per_s": wall_update["updates_per_s"],
        "env_steps_per_update": event_update["env_steps_per_update"],
        "agent_steps_per_update": event_update["agent_steps_per_update"],
        "event_update_agent_steps_per_s": event_update["agent_steps_per_s"],
        "wall_update_agent_steps_per_s": wall_update["agent_steps_per_s"],
    }


def pack_kv(kv: Any, torch: Any) -> Any:
    """Emulate the trainer's Python ``pack_kv`` on Nexto ``kv``.

    ``kv`` is ``[..., 37, 24]``; the result is ``[..., 242]``: the first three
    tokens keep all 24 fields and the 34 pad tokens keep only fields
    ``(5, 6, 7, 20, 21)``. Pure device tensor ops, no host synchronization.
    """
    if tuple(kv.shape[-2:]) != (NEXTO_KV_TOKENS, NEXTO_KV_FEATURES):
        raise ValueError(
            "pack_kv expects kv[..., 37, 24]; got "
            f"{tuple(kv.shape)}"
        )
    toks = kv[..., :3, :].flatten(-2)
    pads = kv[..., 3:, list(NEXTO_PAD_FIELDS)].flatten(-2)
    return torch.cat((toks, pads), dim=-1)


def obs_write_bytes(obs_shapes: dict[str, list[int]]) -> int:
    """Return float32 bytes written per step across all observation outputs."""
    total = 0
    for shape in obs_shapes.values():
        numel = 1
        for dim in shape:
            numel *= int(dim)
        total += numel * 4
    return int(total)


def is_missing_profile_error(message: str) -> bool:
    """Whether an extension error means the requested obs profile is absent."""
    text = message.lower()
    if "expected raw_flat" in text:
        return True
    markers = (
        "unknown obs_profile",
        "unsupported obs_profile",
        "unknown observation profile",
        "unsupported observation profile",
        "unknown obs profile",
        "unsupported obs profile",
        "invalid obs_profile",
        "no such obs_profile",
    )
    return any(marker in text for marker in markers)


def build_extension(repo_root: str) -> None:
    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-e",
        repo_root,
        "--no-build-isolation",
    ]
    print("[build] " + " ".join(command), flush=True)
    try:
        completed = subprocess.run(command, cwd=repo_root, check=False)
    except OSError as exc:
        raise BenchError(
            f"could not start build command {command!r}: {exc}"
        ) from exc
    if completed.returncode != 0:
        raise BenchError(
            "extension build failed with exit code "
            f"{completed.returncode}; command: {' '.join(command)}"
        )


def import_runtime(args: argparse.Namespace) -> tuple[Any, Any]:
    try:
        torch = importlib.import_module("torch")
    except ImportError as exc:
        raise BenchError(
            "PyTorch is required but could not be imported; install a CUDA "
            "build of torch in this runtime"
        ) from exc
    if not torch.cuda.is_available():
        raise BenchError(
            "CUDA is not available to PyTorch; select a GPU runtime "
            "(for example a Colab T4/L4/A100 runtime) before running this "
            "benchmark"
        )
    device_count = torch.cuda.device_count()
    if args.device < 0 or args.device >= device_count:
        raise BenchError(
            f"--device {args.device} is out of range; visible CUDA devices: "
            f"{device_count}"
        )
    torch.cuda.set_device(args.device)
    try:
        ext = importlib.import_module("rocketsim_cuda_ext")
    except ImportError as exc:
        raise BenchError(
            "could not import rocketsim_cuda_ext. Install the extension with "
            "`pip install -e . --no-build-isolation` from the repo root, or "
            f"re-run this script with --build. Original error: {exc}"
        ) from exc
    if not hasattr(ext, "TrainStepper"):
        raise BenchError(
            "rocketsim_cuda_ext has no TrainStepper; the loaded extension is "
            "older than the RL binding. Rebuild with --build or "
            "`pip install -e . --no-build-isolation`. Available names: "
            + ", ".join(sorted(n for n in dir(ext) if not n.startswith("_")))
        )
    return torch, ext


def environment_info(
    torch: Any, ext: Any, args: argparse.Namespace, device: Any
) -> dict[str, Any]:
    properties = torch.cuda.get_device_properties(device)
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "device_count": int(torch.cuda.device_count()),
        "device_index": int(args.device),
        "device_name": str(torch.cuda.get_device_name(device)),
        "device_capability": f"{properties.major}.{properties.minor}",
        "device_total_memory_bytes": int(properties.total_memory),
        "device_multi_processor_count": int(properties.multi_processor_count),
        "extension_file": getattr(ext, "__file__", None),
    }


def make_actions(
    torch: Any,
    count: int,
    device: Any,
    seed: int,
    mode: str,
) -> Any:
    if mode == "zero":
        return torch.zeros(
            (count, SEATS, ACTION_WIDTH),
            dtype=torch.float32,
            device=device,
        ).contiguous()
    if mode == "soft":
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        actions = (
            torch.rand(
                (count, SEATS, ACTION_WIDTH),
                generator=generator,
                dtype=torch.float32,
            )
            * 0.2
            - 0.1
        )
        return actions.to(device=device, dtype=torch.float32).contiguous()
    raise BenchError(f"unsupported action mode {mode!r}")


def build_stepper(
    ext: Any,
    args: argparse.Namespace,
    soccar_dir: str,
    profile: str,
) -> Any:
    kwargs = {
        "soccar_dir": soccar_dir,
        "count": int(args.count),
        "device_index": int(args.device),
        "seed": int(args.seed),
        "obs_profile": profile,
        "reward_profile": args.reward_profile,
        "reset_profile": args.reset_profile,
        "action_profile": "continuous",
        "ticks": int(args.ticks),
        "max_episode_steps": int(args.max_episode_steps),
        "max_steps_since_touch": int(args.max_steps_since_touch),
        "collect_final_obs": True,
    }
    try:
        return ext.TrainStepper(**kwargs)
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        if profile == "nexto_packed" and is_missing_profile_error(message):
            raise ProfileUnavailable(message) from exc
        raise BenchError(
            "failed to construct TrainStepper for obs_profile="
            f"{profile!r} (count={args.count}, ticks={args.ticks}): {message}"
        ) from exc


def validate_profile_outputs(profile: str, obs_names: list[str]) -> None:
    required = _PROFILE_OUTPUTS[profile]
    missing = [name for name in required if name not in obs_names]
    if not missing:
        return
    message = (
        f"TrainStepper obs_profile={profile!r} did not expose outputs "
        f"{list(required)} (missing {missing}); obs_names={obs_names}"
    )
    if profile == "nexto_packed":
        raise ProfileUnavailable(message)
    raise BenchError(message)


def time_loop(
    torch: Any, iters: int, fn: Callable[[int], Any]
) -> tuple[float, float]:
    """Time ``iters`` calls with CUDA events; no sync inside the loop."""
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    wall_start = time.perf_counter()
    start.record()
    for index in range(iters):
        fn(index)
    end.record()
    torch.cuda.synchronize()
    wall_s = time.perf_counter() - wall_start
    event_ms = float(start.elapsed_time(end))
    return wall_s, event_ms


def memory_snapshot(torch: Any, device: Any) -> dict[str, int]:
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated(device)),
        "reserved_bytes": int(torch.cuda.memory_reserved(device)),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }


def pop_stats(stepper: Any) -> dict[str, Any]:
    """Copy device stats after a timed path; this host sync is untimed."""
    try:
        raw = stepper.pop_stats()
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    try:
        return {str(key): int(value) for key, value in dict(raw).items()}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def make_rollout_buffers(
    torch: Any,
    profile: str,
    count: int,
    rollout_steps: int,
    device: Any,
    no_python_pack: bool,
) -> dict[str, Any]:
    """Allocate fp16 observation buffers plus reward/flag buffers for T steps."""
    prefix = (int(rollout_steps), int(count))
    dtype = torch.float16
    buffers: dict[str, Any] = {
        "rewards": torch.empty(
            (*prefix, SEATS), dtype=torch.float32, device=device
        ),
        "terminated": torch.empty(prefix, dtype=torch.uint8, device=device),
        "truncated": torch.empty(prefix, dtype=torch.uint8, device=device),
    }
    if profile == "raw_flat":
        buffers["raw_flat"] = torch.empty(
            (*prefix, SEATS, RAW_FLAT_FEATURES),
            dtype=dtype,
            device=device,
        )
    elif profile == "nexto_packed":
        buffers["q"] = torch.empty(
            (*prefix, SEATS, NEXTO_Q_FEATURES), dtype=dtype, device=device
        )
        buffers["kvp"] = torch.empty(
            (*prefix, SEATS, NEXTO_PACKED_KV_FEATURES),
            dtype=dtype,
            device=device,
        )
    elif profile == "nexto":
        buffers["q"] = torch.empty(
            (*prefix, SEATS, NEXTO_Q_FEATURES), dtype=dtype, device=device
        )
        if no_python_pack:
            buffers["kv_full"] = torch.empty(
                (*prefix, SEATS, NEXTO_KV_TOKENS, NEXTO_KV_FEATURES),
                dtype=dtype,
                device=device,
            )
        else:
            buffers["kvp"] = torch.empty(
                (*prefix, SEATS, NEXTO_PACKED_KV_FEATURES),
                dtype=dtype,
                device=device,
            )
    else:
        raise BenchError(f"unsupported profile {profile!r}")
    return buffers


def make_rollout_step(
    torch: Any,
    stepper: Any,
    actions: Any,
    buffers: dict[str, Any],
    profile: str,
    rollout_steps: int,
    no_python_pack: bool,
) -> tuple[Callable[[int], None], bool]:
    """Return the wrapper callable and whether legacy pack_kv is emulated."""
    rewards_buf = buffers["rewards"]
    terminated_buf = buffers["terminated"]
    truncated_buf = buffers["truncated"]
    q_buf = buffers.get("q")
    kvp_buf = buffers.get("kvp")
    kv_full_buf = buffers.get("kv_full")
    raw_buf = buffers.get("raw_flat")
    pack_emulated = profile == "nexto" and not no_python_pack

    def rollout_step(index: int) -> None:
        result = stepper.step(actions)
        obs = result["obs"]
        slot = index % rollout_steps
        rewards_buf[slot].copy_(result["rewards"])
        terminated_buf[slot].copy_(result["terminated"])
        truncated_buf[slot].copy_(result["truncated"])
        if profile == "nexto_packed":
            q_buf[slot].copy_(obs["q"])
            kvp_buf[slot].copy_(obs["kvp"])
        elif profile == "nexto":
            q_buf[slot].copy_(obs["q"])
            if pack_emulated:
                packed = pack_kv(obs["kv"], torch)
                kvp_buf[slot].copy_(packed)
            else:
                kv_full_buf[slot].copy_(obs["kv"])
        else:
            raw_buf[slot].copy_(obs["raw_flat"])

    return rollout_step, pack_emulated


def measure_pure_step(
    torch: Any,
    stepper: Any,
    actions: Any,
    args: argparse.Namespace,
    device: Any,
) -> dict[str, Any]:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(int(args.warmup)):
        stepper.step(actions)
    torch.cuda.synchronize()
    wall_s, event_ms = time_loop(
        torch, int(args.iters), lambda _index: stepper.step(actions)
    )
    memory = memory_snapshot(torch, device)
    stats = pop_stats(stepper)
    timing = timing_metrics(
        count=int(args.count),
        iters=int(args.iters),
        ticks=int(args.ticks),
        rollout_steps=int(args.rollout_steps),
        event_ms=event_ms,
        wall_s=wall_s,
    )
    return {"timing": timing, "memory": memory, "stats": stats}


def measure_wrapper_step(
    torch: Any,
    stepper: Any,
    actions: Any,
    buffers: dict[str, Any],
    profile: str,
    args: argparse.Namespace,
    device: Any,
) -> dict[str, Any]:
    rollout_step, pack_emulated = make_rollout_step(
        torch,
        stepper,
        actions,
        buffers,
        profile,
        int(args.rollout_steps),
        bool(args.no_python_pack),
    )
    rollout_buffer_bytes = sum(
        int(tensor.numel()) * int(tensor.element_size())
        for tensor in buffers.values()
    )
    warmup = int(args.warmup)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    for index in range(warmup):
        rollout_step(index)
    torch.cuda.synchronize()
    wall_s, event_ms = time_loop(
        torch,
        int(args.iters),
        lambda index: rollout_step(warmup + index),
    )
    memory = memory_snapshot(torch, device)
    stats = pop_stats(stepper)
    timing = timing_metrics(
        count=int(args.count),
        iters=int(args.iters),
        ticks=int(args.ticks),
        rollout_steps=int(args.rollout_steps),
        event_ms=event_ms,
        wall_s=wall_s,
    )
    return {
        "timing": timing,
        "memory": memory,
        "stats": stats,
        "rollout_buffer_bytes": int(rollout_buffer_bytes),
        "pack_kv_emulated": bool(pack_emulated),
    }


def benchmark_profile(
    torch: Any,
    ext: Any,
    args: argparse.Namespace,
    soccar_dir: str,
    profile: str,
    device: Any,
) -> dict[str, Any]:
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    actions = make_actions(
        torch, int(args.count), device, int(args.seed), args.actions
    )
    torch.cuda.synchronize()
    stepper = build_stepper(ext, args, soccar_dir, profile)
    try:
        torch.cuda.synchronize()
        obs_names = [str(name) for name in stepper.obs_names]
        validate_profile_outputs(profile, obs_names)
        obs_shapes = {
            str(name): [int(dim) for dim in shape]
            for name, shape in stepper.obs_shapes.items()
        }
        obs_bytes = obs_write_bytes(obs_shapes)
        properties = {
            "count": int(getattr(stepper, "count", args.count)),
            "ticks": int(getattr(stepper, "ticks", args.ticks)),
            "collect_final_obs": bool(
                getattr(stepper, "collect_final_obs", True)
            ),
            "obs_numel": int(getattr(stepper, "obs_numel", 0) or 0),
        }
        paths: dict[str, Any] = {
            "pure_step": measure_pure_step(torch, stepper, actions, args, device)
        }
        if not args.skip_wrapper:
            buffers = make_rollout_buffers(
                torch,
                profile,
                int(args.count),
                int(args.rollout_steps),
                device,
                bool(args.no_python_pack),
            )
            paths["python_wrapper"] = measure_wrapper_step(
                torch,
                stepper,
                actions,
                buffers,
                profile,
                args,
                device,
            )
        return {
            "profile": profile,
            "obs_names": obs_names,
            "obs_shapes": obs_shapes,
            "obs_write_bytes_per_step": int(obs_bytes),
            "steps_include_terminal_obs": True,
            "properties": properties,
            "paths": paths,
        }
    finally:
        del stepper
        gc.collect()
        torch.cuda.empty_cache()


def safe_ratio(numerator: float, denominator: float) -> float | None:
    if denominator == 0.0:
        return None
    return float(numerator / denominator)


def compute_comparisons(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare legacy nexto against nexto_packed on each measured path."""
    by_profile = {result["profile"]: result for result in results}
    legacy = by_profile.get("nexto")
    packed = by_profile.get("nexto_packed")
    if legacy is None or packed is None:
        return []
    comparisons: list[dict[str, Any]] = []
    for path in ("pure_step", "python_wrapper"):
        legacy_path = legacy["paths"].get(path)
        packed_path = packed["paths"].get(path)
        if legacy_path is None or packed_path is None:
            continue
        legacy_timing = legacy_path["timing"]
        packed_timing = packed_path["timing"]
        legacy_event_ms = legacy_timing["event_ms_per_step"]
        packed_event_ms = packed_timing["event_ms_per_step"]
        legacy_wall_ms = legacy_timing["wall_ms_per_step"]
        packed_wall_ms = packed_timing["wall_ms_per_step"]
        legacy_event_rate = legacy_timing["event_agent_steps_per_s"]
        packed_event_rate = packed_timing["event_agent_steps_per_s"]
        legacy_wall_rate = legacy_timing["wall_agent_steps_per_s"]
        packed_wall_rate = packed_timing["wall_agent_steps_per_s"]
        legacy_obs = int(legacy["obs_write_bytes_per_step"])
        packed_obs = int(packed["obs_write_bytes_per_step"])
        comparisons.append(
            {
                "path": path,
                "legacy_profile": "nexto",
                "packed_profile": "nexto_packed",
                "legacy_pack_kv_emulated": (
                    bool(legacy_path["pack_kv_emulated"])
                    if path == "python_wrapper"
                    else None
                ),
                "legacy_event_ms_per_step": legacy_event_ms,
                "packed_event_ms_per_step": packed_event_ms,
                "event_speedup": safe_ratio(
                    legacy_event_ms, packed_event_ms
                ),
                "legacy_wall_ms_per_step": legacy_wall_ms,
                "packed_wall_ms_per_step": packed_wall_ms,
                "wall_speedup": safe_ratio(legacy_wall_ms, packed_wall_ms),
                "legacy_event_agent_steps_per_s": legacy_event_rate,
                "packed_event_agent_steps_per_s": packed_event_rate,
                "event_agent_steps_gain_percent": (
                    (packed_event_rate / legacy_event_rate - 1.0) * 100.0
                    if legacy_event_rate > 0.0
                    else None
                ),
                "legacy_wall_agent_steps_per_s": legacy_wall_rate,
                "packed_wall_agent_steps_per_s": packed_wall_rate,
                "wall_agent_steps_gain_percent": (
                    (packed_wall_rate / legacy_wall_rate - 1.0) * 100.0
                    if legacy_wall_rate > 0.0
                    else None
                ),
                "legacy_ms_per_update": legacy_timing["event_ms_per_update"],
                "packed_ms_per_update": packed_timing["event_ms_per_update"],
                "legacy_obs_write_bytes_per_step": legacy_obs,
                "packed_obs_write_bytes_per_step": packed_obs,
                "obs_write_saved_bytes_per_step": legacy_obs - packed_obs,
                "obs_write_reduction_percent": (
                    (1.0 - packed_obs / legacy_obs) * 100.0
                    if legacy_obs > 0
                    else None
                ),
            }
        )
    return comparisons


def _fmt(value: float | None, spec: str) -> str:
    if value is None:
        return "-"
    return format(float(value), spec)


def format_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [
        max([len(str(header))] + [len(str(row[i])) for row in rows])
        for i, header in enumerate(headers)
    ]

    def render(cells: list[str]) -> str:
        parts = []
        for index, cell in enumerate(cells):
            text = str(cell)
            if index == 0:
                parts.append(text.ljust(widths[index]))
            else:
                parts.append(text.rjust(widths[index]))
        return "  ".join(parts)

    lines = [render(headers), "  ".join("-" * width for width in widths)]
    lines.extend(render(row) for row in rows)
    return "\n".join(lines)


_TIMING_HEADERS = [
    "profile",
    "evt ms/step",
    "wall ms/step",
    "evt env/s",
    "wall env/s",
    "evt agent/s",
    "wall agent/s",
    "evt ms/upd",
    "wall ms/upd",
    "agent/upd",
]


def timing_row(profile: str, path: dict[str, Any]) -> list[str]:
    timing = path["timing"]
    return [
        profile,
        _fmt(timing["event_ms_per_step"], ".3f"),
        _fmt(timing["wall_ms_per_step"], ".3f"),
        _fmt(timing["event_env_steps_per_s"], ",.0f"),
        _fmt(timing["wall_env_steps_per_s"], ",.0f"),
        _fmt(timing["event_agent_steps_per_s"], ",.0f"),
        _fmt(timing["wall_agent_steps_per_s"], ",.0f"),
        _fmt(timing["event_ms_per_update"], ".2f"),
        _fmt(timing["wall_ms_per_update"], ".2f"),
        _fmt(timing["agent_steps_per_update"], ",.0f"),
    ]


def memory_row(
    profile: str, path: dict[str, Any], obs_bytes: int
) -> list[str]:
    memory = path["memory"]
    obs_mb = obs_bytes / 1e6
    obs_mib = obs_bytes / (1024.0 * 1024.0)
    rollout_mib = path.get("rollout_buffer_bytes")
    return [
        profile,
        f"{obs_mb:.2f}",
        f"{obs_mib:.2f}",
        _fmt(
            None if rollout_mib is None else rollout_mib / (1024.0 * 1024.0),
            ".1f",
        ),
        _fmt(memory["peak_allocated_bytes"] / (1024.0 * 1024.0), ".1f"),
        _fmt(memory["peak_reserved_bytes"] / (1024.0 * 1024.0), ".1f"),
        _fmt(memory["allocated_bytes"] / (1024.0 * 1024.0), ".1f"),
        _fmt(memory["reserved_bytes"] / (1024.0 * 1024.0), ".1f"),
    ]


def print_report(report: dict[str, Any]) -> None:
    env = report["environment"]
    config = report["config"]
    print("Engine squeeze benchmark: TrainStepper rollout step")
    print(
        f"  device     : {env['device_name']} "
        f"(cc {env['device_capability']}, "
        f"{env['device_total_memory_bytes'] / (1024.0 ** 3):.1f} GiB)"
    )
    print(
        f"  torch/CUDA : {env['torch_version']} / {env['torch_cuda_version']}"
        f" | python {env['python_version']}"
    )
    print(f"  extension  : {env['extension_file']}")
    print(f"  soccar dir : {config['soccar_dir']}")
    print(
        f"  count={config['count']} ticks={config['ticks']} "
        f"rollout_steps={config['rollout_steps']} "
        f"iters={config['iters']} warmup={config['warmup']} "
        f"seed={config['seed']}"
    )
    print(
        f"  reward={config['reward_profile']} "
        f"reset={config['reset_profile']} actions={config['actions']} "
        "collect_final_obs=True"
    )
    print(
        "  timing: evt = CUDA events, wall = perf_counter including final "
        "synchronize; no sync inside timed loops"
    )
    print(
        "  step includes physics, obs and terminal_obs work "
        "(terminal_obs kernel is not isolated)"
    )
    print(
        "  rates: env/s = arenas/s, agent/s = 2 * env/s; "
        "ms/upd = ms/step * rollout_steps (excludes PPO)"
    )
    results = report["results"]
    for skipped in report["skipped"]:
        print(
            f"  skipped obs_profile={skipped['profile']!r}: "
            f"{skipped['reason']}"
        )
    if not results:
        print("\nNo observation profile was benchmarked.")
        return

    print("\nPure env.step(actions)")
    rows = [
        timing_row(result["profile"], result["paths"]["pure_step"])
        for result in results
    ]
    print(format_table(_TIMING_HEADERS, rows))
    memory_headers = [
        "profile",
        "obs MB/step",
        "obs MiB/step",
        "rollout MiB",
        "peak alloc MiB",
        "peak resv MiB",
        "steady alloc MiB",
        "steady resv MiB",
    ]
    rows = [
        memory_row(
            result["profile"],
            result["paths"]["pure_step"],
            result["obs_write_bytes_per_step"],
        )
        for result in results
    ]
    print(format_table(memory_headers, rows))

    wrapper_results = [
        result
        for result in results
        if "python_wrapper" in result["paths"]
    ]
    if wrapper_results:
        print(
            "\nPython rollout wrapper: env.step + fp16 rollout-buffer copies "
            "(q/kvp, rewards, terminated, truncated)"
        )
        rows = []
        for result in wrapper_results:
            path = result["paths"]["python_wrapper"]
            label = result["profile"]
            if result["profile"] == "nexto":
                label += (
                    "+pack_kv" if path["pack_kv_emulated"] else "+full_kv_copy"
                )
            elif result["profile"] == "nexto_packed":
                label += "+copy"
            else:
                label += "+copy"
            rows.append(timing_row(label, path))
        print(format_table(_TIMING_HEADERS, rows))
        rows = [
            memory_row(
                result["profile"],
                result["paths"]["python_wrapper"],
                result["obs_write_bytes_per_step"],
            )
            for result in wrapper_results
        ]
        print(format_table(memory_headers, rows))
        print(
            "  wrapper writes full-kv fp16 only for legacy nexto with "
            "--no-python-pack; python_wrapper rows include its rollout buffers"
        )
    print(
        "  memory: peak allocated/reserved are CUDA allocator high-water "
        "marks from warmup through the timed loop of each path"
    )

    comparisons = report["comparisons"]
    if comparisons:
        print(
            "\nnexto -> nexto_packed comparison "
            "(speedup = legacy ms / packed ms; > 1 means packed is faster)"
        )
        for item in comparisons:
            pack_note = ""
            if item["path"] == "python_wrapper":
                pack_note = (
                    " [legacy pack_kv emulated]"
                    if item["legacy_pack_kv_emulated"]
                    else " [no Python pack_kv emulation]"
                )
            obs_mb = item["obs_write_saved_bytes_per_step"] / 1e6
            print(
                f"  {item['path']}{pack_note}: "
                f"evt {item['legacy_event_ms_per_step']:.3f} -> "
                f"{item['packed_event_ms_per_step']:.3f} ms/step "
                f"({_fmt(item['event_speedup'], '.3f')}x); "
                f"wall {item['legacy_wall_ms_per_step']:.3f} -> "
                f"{item['packed_wall_ms_per_step']:.3f} ms/step "
                f"({_fmt(item['wall_speedup'], '.3f')}x)"
            )
            print(
                f"    agent/s: evt "
                f"{item['legacy_event_agent_steps_per_s']:,.0f} -> "
                f"{item['packed_event_agent_steps_per_s']:,.0f} "
                f"({_fmt(item['event_agent_steps_gain_percent'], '+.1f')}%), "
                f"wall {item['legacy_wall_agent_steps_per_s']:,.0f} -> "
                f"{item['packed_wall_agent_steps_per_s']:,.0f} "
                f"({_fmt(item['wall_agent_steps_gain_percent'], '+.1f')}%); "
                f"obs write saved {obs_mb:.2f} MB/step "
                f"({_fmt(item['obs_write_reduction_percent'], '.1f')}%)"
            )


def write_report(path: str, report: dict[str, Any]) -> Path:
    out_path = Path(path)
    if out_path.parent and str(out_path.parent) not in ("", "."):
        out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return out_path


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.build:
        repo_root = str(Path(__file__).resolve().parents[1])
        build_extension(repo_root)
    torch, ext = import_runtime(args)
    if not Path(args.soccar_dir).is_dir():
        raise BenchError(
            f"soccar mesh directory not found: {args.soccar_dir!r}; run from "
            "the repo root or pass --soccar-dir /path/to/collision_meshes/"
            "soccar"
        )
    device = torch.device("cuda", int(args.device))
    env = environment_info(torch, ext, args, device)
    config = {
        "soccar_dir": args.soccar_dir,
        "obs_profiles": list(args.obs_profiles),
        "count": int(args.count),
        "ticks": int(args.ticks),
        "iters": int(args.iters),
        "warmup": int(args.warmup),
        "rollout_steps": int(args.rollout_steps),
        "reward_profile": args.reward_profile,
        "reset_profile": args.reset_profile,
        "action_profile": "continuous",
        "actions": args.actions,
        "action_range": [-0.1, 0.1] if args.actions == "soft" else [0.0, 0.0],
        "device": int(args.device),
        "seed": int(args.seed),
        "max_episode_steps": int(args.max_episode_steps),
        "max_steps_since_touch": int(args.max_steps_since_touch),
        "collect_final_obs": True,
        "skip_wrapper": bool(args.skip_wrapper),
        "no_python_pack": bool(args.no_python_pack),
        "build": bool(args.build),
        "out_json": args.out_json,
    }
    results: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for profile in args.obs_profiles:
        try:
            result = benchmark_profile(
                torch, ext, args, args.soccar_dir, profile, device
            )
        except ProfileUnavailable as exc:
            reason = str(exc)
            skipped.append({"profile": profile, "reason": reason})
            print(
                f"[skip] obs_profile={profile!r} unavailable: {reason}",
                flush=True,
            )
            gc.collect()
            torch.cuda.empty_cache()
            continue
        results.append(result)
    if not results:
        raise BenchError(
            "no requested observation profile was available; all were skipped"
        )
    report = {
        "schema": "engine_squeeze_bench_v1",
        "environment": env,
        "config": config,
        "results": results,
        "skipped": skipped,
        "comparisons": compute_comparisons(results),
    }
    print_report(report)
    if args.out_json:
        written = write_report(args.out_json, report)
        print(f"\nWrote JSON report: {written}")
    return report


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run(args)
    except BenchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
