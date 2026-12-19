#!/usr/bin/env python3
"""Colab benchmark for TrainStepper (RL) and Stepper1v1 (physics baseline).

Examples:
  python tools/bench_rl_colab.py --soccar-dir /content/collision_meshes/soccar
  python tools/bench_rl_colab.py --soccar-dir /content/collision_meshes/soccar \
      --counts 1024,4096,16384,32768 --iters 200 --warmup 20 --ticks 8 \
      --profile raw_flat --compare-physics --out-json bench_rl.json
  python tools/bench_rl_colab.py --build --profile nexto \
      --action-profiles continuous,discrete

Run from a GPU Colab runtime with the extension installed
(`pip install -e . --no-build-isolation`) or pass `--build`.
The script never adds or commits anything; `--out-json` only writes the
requested report file.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from typing import Any, Callable


ARENA1V1_BYTES = 796
RL_STATE_BYTES = 104 * 4
STEP_ACCUM_BYTES = 100
ACTION_WIDTH = 8
CONTROL_BYTES_PER_ENV = 2 * ACTION_WIDTH * 4


class BenchError(RuntimeError):
    pass


def positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from exc
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value}")
    return value


def nonnegative_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from exc
    if value < 0:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer, got {value}")
    return value


def parse_counts(text: str) -> list[int]:
    counts: list[int] = []
    for raw in text.split(","):
        token = raw.strip()
        if not token:
            raise argparse.ArgumentTypeError(
                f"empty entry in --counts {text!r}; expected e.g. 1024,4096,16384"
            )
        try:
            value = int(token)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"invalid count {token!r} in --counts {text!r}"
            ) from exc
        if value < 1:
            raise argparse.ArgumentTypeError(
                f"counts must be positive, got {value} in --counts {text!r}"
            )
        counts.append(value)
    if not counts:
        raise argparse.ArgumentTypeError("--counts must contain at least one value")
    return counts


def parse_action_profiles(text: str) -> list[str]:
    profiles: list[str] = []
    valid = {"continuous", "discrete", "both"}
    for raw in text.split(","):
        token = raw.strip().lower()
        if token not in valid:
            raise argparse.ArgumentTypeError(
                f"unknown action profile {raw!r}; expected continuous, discrete, or both"
            )
        expanded = ["continuous", "discrete"] if token == "both" else [token]
        for name in expanded:
            if name not in profiles:
                profiles.append(name)
    if not profiles:
        raise argparse.ArgumentTypeError("--action-profiles must not be empty")
    return profiles


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark rocketsim_cuda_ext.TrainStepper and, optionally, the "
            "existing Stepper1v1 physics stepper with CUDA events and wall clock."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Metric conventions:\n"
            "  TrainStepper: env_steps/s = agent_steps/s = N*iters/elapsed "
            "(requested formula); player_steps/s = 2*N*iters/elapsed.\n"
            "  Stepper1v1: env_steps/s = N*iters/elapsed; "
            "agent_steps/s = 2*N*iters/elapsed (same as tools/bench_colab.py).\n"
            "  ticks/s = N*iters*ticks/elapsed for both.\n"
            "  wall includes Python dispatch; GPU event time is the CUDA stream span.\n"
            "  MB/s uses decimal MB (1e6 bytes). Traffic is an approximate model.\n"
        ),
    )
    parser.add_argument(
        "--soccar-dir",
        default="collision_meshes/soccar",
        help="directory containing the soccar collision meshes "
        "(default: collision_meshes/soccar)",
    )
    parser.add_argument(
        "--counts",
        type=parse_counts,
        default=parse_counts("1024,4096,16384,32768"),
        help="comma-separated environment counts "
        "(default: 1024,4096,16384,32768)",
    )
    parser.add_argument(
        "--iters",
        type=positive_int,
        default=200,
        help="timed step iterations per configuration (default: 200)",
    )
    parser.add_argument(
        "--warmup",
        type=nonnegative_int,
        default=20,
        help="warmup step iterations after the cold-start check (default: 20)",
    )
    parser.add_argument(
        "--ticks",
        type=positive_int,
        default=8,
        help="physics ticks per step in [1, 255] (default: 8)",
    )
    parser.add_argument(
        "--profile",
        choices=("raw_flat", "nexto"),
        default="raw_flat",
        help="observation profile (default: raw_flat)",
    )
    parser.add_argument(
        "--reward-profile",
        choices=("nexto", "zero"),
        default="nexto",
        help="reward profile passed to TrainStepper (default: nexto)",
    )
    parser.add_argument(
        "--reset-profile",
        choices=("default", "none"),
        default="default",
        help="reset profile passed to TrainStepper (default: default)",
    )
    parser.add_argument(
        "--action-profiles",
        type=parse_action_profiles,
        default=parse_action_profiles("continuous"),
        help="comma list of continuous, discrete, or both (default: continuous)",
    )
    parser.add_argument(
        "--action-table-rows",
        type=positive_int,
        default=27,
        help="rows in the deterministic discrete action table, 1..512 "
        "(default: 27)",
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
        help="TrainStepper max_steps_since_touch (default: 225)",
    )
    parser.add_argument(
        "--collect-final-obs",
        action="store_true",
        help="enable TrainStepper collect_final_obs (benchmarks terminal obs path)",
    )
    parser.add_argument(
        "--compare-physics",
        action="store_true",
        help="also benchmark the existing Stepper1v1 physics baseline",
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
        help="seed for TrainStepper, Stepper1v1, and action generation (default: 42)",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="run `python -m pip install -e . --no-build-isolation` before importing",
    )
    parser.add_argument(
        "--out-json",
        default=None,
        help="optional path for a machine-readable JSON report",
    )
    args = parser.parse_args(argv)
    if args.ticks < 1 or args.ticks > 255:
        parser.error("--ticks must be in [1, 255]")
    if args.action_table_rows < 1 or args.action_table_rows > 512:
        parser.error("--action-table-rows must be in [1, 512]")
    return args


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
        raise BenchError(f"could not start build command {command!r}: {exc}") from exc
    if completed.returncode != 0:
        raise BenchError(
            "extension build failed with exit code "
            f"{completed.returncode}; command: {' '.join(command)}"
        )


def import_extensions(args: argparse.Namespace, repo_root: str) -> tuple[Any, Any]:
    try:
        import torch
    except ImportError as exc:
        raise BenchError(
            "PyTorch is required but could not be imported; install a CUDA build "
            "of torch in this runtime"
        ) from exc
    if not torch.cuda.is_available():
        raise BenchError(
            "CUDA is not available to PyTorch; select a GPU runtime "
            "(for example a Colab T4/L4/A100 runtime) before running this benchmark"
        )
    count = torch.cuda.device_count()
    if args.device < 0 or args.device >= count:
        raise BenchError(
            f"--device {args.device} is out of range; visible CUDA devices: {count}"
        )
    torch.cuda.set_device(args.device)
    try:
        import rocketsim_cuda_ext as ext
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


def environment_info(torch: Any, ext: Any, args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device("cuda", args.device)
    properties = torch.cuda.get_device_properties(device)
    return {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_device_count": int(torch.cuda.device_count()),
        "device_index": int(args.device),
        "device_name": str(torch.cuda.get_device_name(device)),
        "device_capability": f"{properties.major}.{properties.minor}",
        "device_total_memory_bytes": int(properties.total_memory),
        "device_multi_processor_count": int(properties.multi_processor_count),
        "extension_file": getattr(ext, "__file__", None),
    }


def config_info(args: argparse.Namespace, soccar_dir: str) -> dict[str, Any]:
    return {
        "soccar_dir": soccar_dir,
        "counts": list(args.counts),
        "iters": int(args.iters),
        "warmup": int(args.warmup),
        "ticks": int(args.ticks),
        "profile": args.profile,
        "reward_profile": args.reward_profile,
        "reset_profile": args.reset_profile,
        "action_profiles": list(args.action_profiles),
        "action_table_rows": int(args.action_table_rows),
        "max_episode_steps": int(args.max_episode_steps),
        "max_steps_since_touch": int(args.max_steps_since_touch),
        "collect_final_obs": bool(args.collect_final_obs),
        "compare_physics": bool(args.compare_physics),
        "device": int(args.device),
        "seed": int(args.seed),
        "build": bool(args.build),
        "out_json": args.out_json,
    }


def traffic_model_description() -> dict[str, Any]:
    return {
        "arena1v1_bytes_per_env": ARENA1V1_BYTES,
        "rl_state_bytes_per_env": RL_STATE_BYTES,
        "step_accum_bytes_per_env": STEP_ACCUM_BYTES,
        "control_bytes_per_env": CONTROL_BYTES_PER_ENV,
        "assumptions": [
            "arena1v1_bytes_per_env = 796 from sizeof(Arena1v1) in env_step.h/"
            "rl_soa.h (199 uint32 words)",
            "rl_state_bytes_per_env = 104 int32 words = 416 bytes (rl_soa.h)",
            "physics state is read+written once by the hot step kernel",
            "rl history state is read+written once by finalize",
            "obs kernel reads arena state and rl state once and writes obs outputs",
            "rewards (2 float32) plus terminated/truncated/done bytes are written",
            "actions are copied D2D and controls are read by the step kernels",
            "StepAccum is written by hot and read by finalize (2x sizeof)",
            "ignores cold continuation, reset snapshots, stats atomics, scratch/scan "
            "buffers, graph launch overhead, and the tiny action table",
        ],
    }


def cuda_cleanup(torch: Any) -> None:
    gc.collect()
    try:
        torch.cuda.synchronize()
    except Exception:
        pass
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass


def memory_snapshot(torch: Any, device: Any) -> dict[str, int]:
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated(device)),
        "reserved_bytes": int(torch.cuda.memory_reserved(device)),
    }


def make_action_table(torch: Any, rows: int, device: Any) -> Any:
    table = torch.zeros((rows, ACTION_WIDTH), dtype=torch.float32)
    for row in range(rows):
        table[row, 0] = float((row % 3) - 1)
        table[row, 1] = float(((row // 3) % 3) - 1)
        table[row, 2] = float(((row // 9) % 3) - 1) if rows > 9 else 0.0
        table[row, 3] = float(((row // 27) % 3) - 1) if rows > 27 else 0.0
        table[row, 4] = 0.0
        table[row, 5] = 1.0 if row % 7 == 6 else 0.0
        table[row, 6] = 1.0 if (row // 9) % 2 == 1 else 0.0
        table[row, 7] = 1.0 if row % 11 == 10 else 0.0
    return table.to(device=device, dtype=torch.float32).contiguous()


def make_actions(
    torch: Any,
    count: int,
    action_profile: str,
    device: Any,
    seed: int,
    table_rows: int,
) -> Any:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    if action_profile == "continuous":
        actions = (
            torch.rand((count, 2, ACTION_WIDTH), generator=generator, dtype=torch.float32)
            * 0.2
            - 0.1
        )
        return actions.to(device=device, dtype=torch.float32).contiguous()
    if action_profile == "discrete":
        actions = torch.randint(
            0,
            table_rows,
            (count, 2),
            generator=generator,
            dtype=torch.int32,
        )
        return actions.to(device=device, dtype=torch.int32).contiguous()
    raise BenchError(f"unsupported action profile {action_profile!r}")


def action_input_bytes(action_profile: str) -> int:
    if action_profile == "continuous":
        return 2 * ACTION_WIDTH * 4
    if action_profile == "discrete":
        return 2 * 4
    raise BenchError(f"unsupported action profile {action_profile!r}")


def time_single_call(torch: Any, fn: Callable[[], Any]) -> tuple[Any, float, float]:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    wall_start = time.perf_counter()
    start.record()
    result = fn()
    end.record()
    torch.cuda.synchronize()
    wall_end = time.perf_counter()
    wall_us = (wall_end - wall_start) * 1e6
    event_us = float(start.elapsed_time(end)) * 1000.0
    return result, wall_us, event_us


def time_loop(
    torch: Any, iters: int, fn: Callable[[], Any]
) -> tuple[Any, float, float]:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    wall_start = time.perf_counter()
    start.record()
    result = None
    for _ in range(iters):
        result = fn()
    end.record()
    torch.cuda.synchronize()
    wall_end = time.perf_counter()
    return result, wall_end - wall_start, float(start.elapsed_time(end))


def count_nonfinite(torch: Any, tensor: Any) -> int:
    return int((~torch.isfinite(tensor)).sum().item())


def require_train_result(result: Any) -> None:
    if not isinstance(result, dict):
        raise BenchError(
            "TrainStepper.step returned "
            f"{type(result).__name__}; expected dict with obs/rewards/"
            "terminated/truncated/done"
        )
    missing = [
        key
        for key in ("obs", "rewards", "terminated", "truncated", "done")
        if key not in result
    ]
    if missing:
        raise BenchError(
            "TrainStepper.step result is missing keys "
            f"{missing}; got {sorted(result.keys())}"
        )
    if not isinstance(result["obs"], dict):
        raise BenchError(
            "TrainStepper.step result['obs'] must be a dict of tensors; got "
            f"{type(result['obs']).__name__}"
        )


def train_ptr_map(result: Any, reset_mask: Any | None = None) -> dict[str, int]:
    require_train_result(result)
    try:
        ptrs = {
            f"obs.{name}": int(tensor.data_ptr())
            for name, tensor in result["obs"].items()
        }
        for key in ("rewards", "terminated", "truncated", "done"):
            ptrs[key] = int(result[key].data_ptr())
        if reset_mask is not None:
            ptrs["reset_mask"] = int(reset_mask.data_ptr())
        return ptrs
    except Exception as exc:
        raise BenchError(f"could not read TrainStepper output pointers: {exc}") from exc


def read_reset_mask_property(stepper: Any, enabled: bool) -> Any | None:
    if not enabled:
        return None
    try:
        attribute = stepper.reset_mask
    except Exception as exc:
        raise BenchError(
            "could not read TrainStepper.reset_mask property with "
            f"collect_final_obs=True: {excinfo(exc)}"
        ) from exc
    try:
        return attribute() if callable(attribute) else attribute
    except Exception as exc:
        raise BenchError(
            f"TrainStepper.reset_mask property access failed: {excinfo(exc)}"
        ) from exc


def check_reset_mask(
    torch: Any, mask: Any | None, done: Any, enabled: bool
) -> dict[str, Any]:
    if not enabled or mask is None:
        return {
            "enabled": bool(enabled),
            "available": bool(mask is not None),
            "reason": "only allocated by TrainStepper when collect_final_obs=True",
        }
    try:
        shape = [int(dim) for dim in mask.shape]
        dtype = str(mask.dtype)
        numel = int(mask.numel())
        binary = bool(((mask == 0) | (mask == 1)).all().item())
        ones = int(mask.sum(dtype=torch.int64).item())
        done_ones = int(done.sum(dtype=torch.int64).item())
        return {
            "enabled": True,
            "available": True,
            "shape": shape,
            "dtype": dtype,
            "numel": numel,
            "data_ptr": int(mask.data_ptr()),
            "binary": binary,
            "ones_after_last_step": ones,
            "done_ones_last_step": done_ones,
            "matches_done_last_step": bool(ones == done_ones and binary),
        }
    except Exception as exc:
        raise BenchError(
            f"could not validate TrainStepper.reset_mask: {excinfo(exc)}"
        ) from exc


def check_train_outputs(torch: Any, result: Any) -> dict[str, Any]:
    require_train_result(result)
    try:
        nonfinite_obs = 0
        for tensor in result["obs"].values():
            nonfinite_obs += count_nonfinite(torch, tensor)
        nonfinite_rewards = count_nonfinite(torch, result["rewards"])
        flags_binary = True
        for key in ("terminated", "truncated", "done"):
            flags = result[key]
            binary = bool(((flags == 0) | (flags == 1)).all().item())
            flags_binary = flags_binary and binary
        return {
            "finite": bool(nonfinite_obs == 0 and nonfinite_rewards == 0),
            "nonfinite_obs_elements": int(nonfinite_obs),
            "nonfinite_reward_elements": int(nonfinite_rewards),
            "nonfinite_elements": int(nonfinite_obs + nonfinite_rewards),
            "flags_binary": bool(flags_binary),
        }
    except Exception as exc:
        raise BenchError(f"could not validate TrainStepper outputs: {exc}") from exc


def normalize_stats(raw: Any) -> dict[str, int]:
    try:
        return {str(key): int(value) for key, value in dict(raw).items()}
    except Exception as exc:
        raise BenchError(f"pop_stats() did not return a numeric dict: {excinfo(exc)}") from exc


def excinfo(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def throughput_metrics(
    count: int,
    iters: int,
    wall_s: float,
    event_ms: float,
    ticks: int,
    agent_multiplier: int,
) -> dict[str, float]:
    if wall_s <= 0.0 or event_ms <= 0.0:
        raise BenchError(
            f"invalid timing measurement: wall_s={wall_s!r}, event_ms={event_ms!r}"
        )
    event_s = event_ms / 1000.0
    wall_us_per_step = wall_s * 1e6 / iters
    event_us_per_step = event_ms * 1000.0 / iters
    wall_rate = count * iters / wall_s
    gpu_rate = count * iters / event_s
    return {
        "wall_elapsed_s": float(wall_s),
        "event_elapsed_ms": float(event_ms),
        "event_elapsed_s": float(event_s),
        "wall_us_per_step": float(wall_us_per_step),
        "gpu_event_us_per_step": float(event_us_per_step),
        "launch_gap_us_per_step": float(wall_us_per_step - event_us_per_step),
        "env_steps_per_s": float(wall_rate),
        "gpu_env_steps_per_s": float(gpu_rate),
        "agent_steps_per_s": float(agent_multiplier * wall_rate),
        "gpu_agent_steps_per_s": float(agent_multiplier * gpu_rate),
        "player_steps_per_s": float(2 * wall_rate),
        "gpu_player_steps_per_s": float(2 * gpu_rate),
        "ticks_per_s": float(ticks * wall_rate),
        "gpu_ticks_per_s": float(ticks * gpu_rate),
    }


def traffic_metrics(
    count: int,
    iters: int,
    wall_s: float,
    event_s: float,
    obs_numel: int,
    action_profile: str,
    collect_final_obs: bool,
) -> dict[str, Any]:
    action_bytes = action_input_bytes(action_profile)
    components = {
        "physics_state_read_write": 2 * ARENA1V1_BYTES,
        "rl_state_read_write": 2 * RL_STATE_BYTES,
        "obs_reads_state_and_rl": ARENA1V1_BYTES + RL_STATE_BYTES,
        "obs_storage_writes": int(obs_numel) * 4,
        "rewards_and_masks": 8 + 3 + (1 if collect_final_obs else 0),
        "step_accum_read_write": 2 * STEP_ACCUM_BYTES,
        "action_copy_and_decode": action_bytes + 2 * CONTROL_BYTES_PER_ENV,
    }
    per_env = int(sum(components.values()))
    env_steps = count * iters
    reward_bytes = env_steps * 2 * 4
    obs_bytes = env_steps * obs_numel * 4
    state_bytes = env_steps * (
        components["physics_state_read_write"] + components["rl_state_read_write"]
    )
    total_bytes = env_steps * per_env
    return {
        "reward_mb_per_s": float(reward_bytes / wall_s / 1e6),
        "gpu_reward_mb_per_s": float(reward_bytes / event_s / 1e6),
        "obs_write_mb_per_s": float(obs_bytes / wall_s / 1e6),
        "gpu_obs_write_mb_per_s": float(obs_bytes / event_s / 1e6),
        "state_rw_mb_per_s": float(state_bytes / wall_s / 1e6),
        "gpu_state_rw_mb_per_s": float(state_bytes / event_s / 1e6),
        "estimated_traffic_mb_per_s": float(total_bytes / wall_s / 1e6),
        "gpu_estimated_traffic_mb_per_s": float(total_bytes / event_s / 1e6),
        "reward_bytes_per_env_step": 8,
        "obs_write_bytes_per_env": int(obs_numel) * 4,
        "estimated_bytes_per_env_step": per_env,
        "components_bytes_per_env_step": {key: int(value) for key, value in components.items()},
    }


def cold_metrics(
    first_wall_us: float,
    first_event_us: float,
    second_wall_us: float,
    second_event_us: float,
    steady_wall_us: float,
    steady_event_us: float,
) -> dict[str, Any]:
    def ratio(numerator: float, denominator: float) -> float | None:
        if denominator <= 0.0:
            return None
        return float(numerator / denominator)

    return {
        "first_call_wall_us": float(first_wall_us),
        "first_call_event_us": float(first_event_us),
        "second_call_wall_us": float(second_wall_us),
        "second_call_event_us": float(second_event_us),
        "steady_wall_us_per_step": float(steady_wall_us),
        "steady_event_us_per_step": float(steady_event_us),
        "cold_event_overhead_us": float(first_event_us - steady_event_us),
        "cold_wall_overhead_us": float(first_wall_us - steady_wall_us),
        "first_to_steady_event_ratio": ratio(first_event_us, steady_event_us),
        "second_to_steady_event_ratio": ratio(second_event_us, steady_event_us),
        "first_to_steady_wall_ratio": ratio(first_wall_us, steady_wall_us),
        "cold_start_slower_than_steady": bool(
            first_event_us > steady_event_us and first_wall_us > steady_wall_us
        ),
        "cold_start_slower_event": bool(first_event_us > steady_event_us),
        "cold_start_slower_wall": bool(first_wall_us > steady_wall_us),
    }


def benchmark_train(
    torch: Any,
    ext: Any,
    soccar_dir: str,
    count: int,
    action_profile: str,
    args: argparse.Namespace,
    device: Any,
) -> dict[str, Any]:
    ticks = int(args.ticks)
    iters = int(args.iters)
    cuda_cleanup(torch)
    mem_before = memory_snapshot(torch, device)

    actions = make_actions(
        torch,
        count,
        action_profile,
        device,
        args.seed,
        args.action_table_rows,
    )
    table = None
    if action_profile == "discrete":
        table = make_action_table(torch, args.action_table_rows, device)
    after_script_tensors = memory_snapshot(torch, device)

    try:
        stepper = ext.TrainStepper(
            soccar_dir=soccar_dir,
            count=count,
            device_index=args.device,
            seed=args.seed,
            obs_profile=args.profile,
            reward_profile=args.reward_profile,
            reset_profile=args.reset_profile,
            action_profile=action_profile,
            action_table=table,
            ticks=ticks,
            max_episode_steps=args.max_episode_steps,
            max_steps_since_touch=args.max_steps_since_touch,
            collect_final_obs=args.collect_final_obs,
        )
    except Exception as exc:
        raise BenchError(
            f"failed to construct TrainStepper(count={count}, "
            f"action_profile={action_profile}, profile={args.profile}): "
            f"{excinfo(exc)}"
        ) from exc
    torch.cuda.synchronize()
    reset_mask = read_reset_mask_property(stepper, bool(args.collect_final_obs))
    after_construct = memory_snapshot(torch, device)

    try:
        obs_names = [str(name) for name in stepper.obs_names]
        obs_shapes = {
            str(name): [int(dim) for dim in shape]
            for name, shape in stepper.obs_shapes.items()
        }
        obs_numel = int(stepper.obs_numel)
        total_numel = int(stepper.numel)
        count_property = int(stepper.count)
        ticks_property = int(stepper.ticks)
        collect_final_obs_raw = getattr(stepper, "collect_final_obs", None)
        collect_final_obs_property = (
            None if collect_final_obs_raw is None else bool(collect_final_obs_raw)
        )
        try:
            obs_shape_list = [
                [int(dim) for dim in shape] for shape in stepper.obs_shape_list
            ]
        except AttributeError:
            obs_shape_list = [
                obs_shapes[name] for name in obs_names if name in obs_shapes
            ]
    except Exception as exc:
        raise BenchError(
            f"could not read TrainStepper properties: {excinfo(exc)}"
        ) from exc
    if (
        collect_final_obs_property is not None
        and collect_final_obs_property != bool(args.collect_final_obs)
    ):
        raise BenchError(
            "TrainStepper.collect_final_obs property "
            f"({collect_final_obs_property}) does not match constructor argument "
            f"({bool(args.collect_final_obs)})"
        )

    result, first_wall_us, first_event_us = time_single_call(
        torch, lambda: stepper.step(actions)
    )
    after_first = memory_snapshot(torch, device)
    first_ptrs = train_ptr_map(result, reset_mask)
    first_check = check_train_outputs(torch, result)
    stats_first = normalize_stats(stepper.pop_stats())

    result, second_wall_us, second_event_us = time_single_call(
        torch, lambda: stepper.step(actions)
    )
    for _ in range(args.warmup):
        result = stepper.step(actions)
    torch.cuda.synchronize()
    after_warmup = memory_snapshot(torch, device)
    warm_ptrs = train_ptr_map(result, reset_mask)
    stats_warm = normalize_stats(stepper.pop_stats())
    torch.cuda.synchronize()

    result, wall_s, event_ms = time_loop(
        torch, iters, lambda: stepper.step(actions)
    )
    after_bench = memory_snapshot(torch, device)
    stats_timed = normalize_stats(stepper.pop_stats())
    final_ptrs = train_ptr_map(result, reset_mask)
    final_check = check_train_outputs(torch, result)
    reset_mask_check = check_reset_mask(
        torch, reset_mask, result["done"], bool(args.collect_final_obs)
    )
    reset_mask_ok = bool(
        not args.collect_final_obs
        or (
            reset_mask_check.get("available", False)
            and reset_mask_check.get("binary", False)
            and reset_mask_check.get("matches_done_last_step", False)
        )
    )
    event_s = event_ms / 1000.0

    timing = throughput_metrics(
        count, iters, wall_s, event_ms, ticks, agent_multiplier=1
    )
    traffic = traffic_metrics(
        count,
        iters,
        wall_s,
        event_s,
        obs_numel,
        action_profile,
        bool(args.collect_final_obs),
    )
    cold = cold_metrics(
        first_wall_us,
        first_event_us,
        second_wall_us,
        second_event_us,
        timing["wall_us_per_step"],
        timing["gpu_event_us_per_step"],
    )

    delta_after_first = after_first["allocated_bytes"] - after_construct["allocated_bytes"]
    delta_warmup = after_warmup["allocated_bytes"] - after_first["allocated_bytes"]
    delta_bench = after_bench["allocated_bytes"] - after_warmup["allocated_bytes"]
    reserved_delta_bench = after_bench["reserved_bytes"] - after_warmup["reserved_bytes"]
    memory_stable = bool(delta_bench == 0)
    persistent_outputs = bool(
        first_ptrs == warm_ptrs and warm_ptrs == final_ptrs
    )
    finite = bool(first_check["finite"] and final_check["finite"])

    stat_steps = int(stats_timed.get("steps", -1))
    stat_ticks = int(stats_timed.get("ticks", -1))
    terminated = int(stats_timed.get("terminated", 0))
    truncated = int(stats_timed.get("truncated", 0))
    resets = int(stats_timed.get("resets", 0))
    stats_ok = bool(
        stat_steps == count * iters
        and resets == terminated + truncated
        and 0 <= stat_ticks <= count * iters * ticks
    )
    checks = {
        "finite_outputs": finite,
        "persistent_outputs": persistent_outputs,
        "memory_stable": memory_stable,
        "stats_ok": stats_ok,
        "reset_mask_ok": reset_mask_ok,
        "cold_start_slower_than_steady": cold["cold_start_slower_than_steady"],
    }
    return {
        "mode": "train",
        "engine": "TrainStepper",
        "count": int(count),
        "action_profile": action_profile,
        "obs_profile": args.profile,
        "reward_profile": args.reward_profile,
        "reset_profile": args.reset_profile,
        "ticks": ticks,
        "iters": iters,
        "warmup": int(args.warmup),
        "properties": {
            "count": count_property,
            "ticks": ticks_property,
            "obs_names": obs_names,
            "obs_shapes": obs_shapes,
            "obs_shape_list": obs_shape_list,
            "obs_numel": obs_numel,
            "total_numel": total_numel,
            "obs_bytes_per_env": obs_numel * 4,
            "collect_final_obs": bool(args.collect_final_obs),
            "collect_final_obs_property": collect_final_obs_property,
        },
        "timing": timing,
        "traffic": traffic,
        "cold": cold,
        "memory": {
            "before_construct": mem_before,
            "script_action_tensors_bytes": int(
                after_script_tensors["allocated_bytes"] - mem_before["allocated_bytes"]
            ),
            "stepper_alloc_bytes": int(
                after_construct["allocated_bytes"]
                - after_script_tensors["allocated_bytes"]
            ),
            "after_construct": after_construct,
            "after_first_call": after_first,
            "after_warmup": after_warmup,
            "after_bench": after_bench,
            "alloc_delta_after_first_vs_construct_bytes": int(delta_after_first),
            "alloc_delta_during_warmup_bytes": int(delta_warmup),
            "alloc_delta_during_bench_bytes": int(delta_bench),
            "reserved_delta_during_bench_bytes": int(reserved_delta_bench),
            "memory_stable": memory_stable,
        },
        "outputs": {
            "first_check": first_check,
            "final_check": final_check,
            "finite": finite,
            "nonfinite_elements": int(
                first_check["nonfinite_elements"] + final_check["nonfinite_elements"]
            ),
            "persistent_outputs": persistent_outputs,
            "first_ptrs": first_ptrs,
            "final_ptrs": final_ptrs,
            "reset_mask": reset_mask_check,
        },
        "stats": {
            "first_call": stats_first,
            "after_second_call_and_warmup": stats_warm,
            "second_plus_warmup_steps_observed": int(
                stats_warm.get("steps", 0) / count if count > 0 else 0
            ),
            "timed": stats_timed,
            "expected_timed_steps": int(count * iters),
            "expected_max_timed_ticks": int(count * iters * ticks),
            "stats_ok": stats_ok,
            "any_terminated": bool(terminated > 0),
            "any_truncated": bool(truncated > 0),
            "any_reset": bool(resets > 0),
        },
        "checks": checks,
    }


def require_physics_state(state: Any) -> None:
    if not isinstance(state, dict) or "ball" not in state or "cars" not in state:
        raise BenchError(
            "Stepper1v1.state(False) did not return a dict with ball/cars/pads/events"
        )


def physics_ptr_map(state: Any) -> dict[str, int]:
    require_physics_state(state)
    try:
        return {str(key): int(tensor.data_ptr()) for key, tensor in state.items()}
    except Exception as exc:
        raise BenchError(f"could not read Stepper1v1 output pointers: {excinfo(exc)}") from exc


def check_physics_outputs(torch: Any, state: Any) -> dict[str, Any]:
    require_physics_state(state)
    try:
        nonfinite = 0
        for key in ("ball", "cars", "pads"):
            if key not in state:
                raise BenchError(f"Stepper1v1 state is missing {key!r}")
            nonfinite += count_nonfinite(torch, state[key])
        return {
            "finite": bool(nonfinite == 0),
            "nonfinite_elements": int(nonfinite),
        }
    except BenchError:
        raise
    except Exception as exc:
        raise BenchError(f"could not validate Stepper1v1 state: {excinfo(exc)}") from exc


def benchmark_physics(
    torch: Any,
    ext: Any,
    soccar_dir: str,
    count: int,
    args: argparse.Namespace,
    device: Any,
) -> dict[str, Any]:
    ticks = int(args.ticks)
    iters = int(args.iters)
    cuda_cleanup(torch)
    mem_before = memory_snapshot(torch, device)
    controls = make_actions(
        torch, count, "continuous", device, args.seed + 1000, 0
    )
    after_controls = memory_snapshot(torch, device)
    try:
        stepper = ext.Stepper1v1(
            soccar_dir=soccar_dir,
            num_envs=count,
            device=args.device,
            seed=args.seed,
        )
    except Exception as exc:
        raise BenchError(
            f"failed to construct Stepper1v1(num_envs={count}): {excinfo(exc)}; "
            f"binding signature: {getattr(getattr(ext, 'Stepper1v1', None), '__doc__', '')!r}"
        ) from exc
    torch.cuda.synchronize()
    after_construct = memory_snapshot(torch, device)

    _, first_wall_us, first_event_us = time_single_call(
        torch, lambda: stepper.step(controls, ticks)
    )
    stats_first = normalize_stats(stepper.pop_stats())
    torch.cuda.synchronize()

    _, second_wall_us, second_event_us = time_single_call(
        torch, lambda: stepper.step(controls, ticks)
    )
    for _ in range(args.warmup):
        stepper.step(controls, ticks)
    torch.cuda.synchronize()
    after_warmup = memory_snapshot(torch, device)
    warm_state = stepper.state(False)
    torch.cuda.synchronize()
    warm_ptrs = physics_ptr_map(warm_state)
    stats_warm = normalize_stats(stepper.pop_stats())
    torch.cuda.synchronize()

    _, wall_s, event_ms = time_loop(
        torch, iters, lambda: stepper.step(controls, ticks)
    )
    after_bench = memory_snapshot(torch, device)
    stats_timed = normalize_stats(stepper.pop_stats())
    final_state = stepper.state(False)
    torch.cuda.synchronize()
    final_ptrs = physics_ptr_map(final_state)
    final_check = check_physics_outputs(torch, final_state)
    event_s = event_ms / 1000.0

    timing = throughput_metrics(
        count, iters, wall_s, event_ms, ticks, agent_multiplier=2
    )
    timing["physics_ticks_per_s"] = float(timing["ticks_per_s"])
    timing["gpu_physics_ticks_per_s"] = float(timing["gpu_ticks_per_s"])
    cold = cold_metrics(
        first_wall_us,
        first_event_us,
        second_wall_us,
        second_event_us,
        timing["wall_us_per_step"],
        timing["gpu_event_us_per_step"],
    )
    delta_bench = after_bench["allocated_bytes"] - after_warmup["allocated_bytes"]
    reserved_delta_bench = after_bench["reserved_bytes"] - after_warmup["reserved_bytes"]
    memory_stable = bool(delta_bench == 0)
    persistent_state_views = bool(warm_ptrs == final_ptrs)
    finite = bool(final_check["finite"])

    stat_steps = int(stats_timed.get("steps", -1))
    stat_physics_ticks = int(stats_timed.get("physics_ticks", -1))
    stats_ok = bool(
        stat_steps == iters and stat_physics_ticks == count * iters * ticks
    )
    event_keys = (
        "goals_blue",
        "goals_orange",
        "touches_blue",
        "touches_orange",
        "bumps_blue",
        "bumps_orange",
        "demos_blue",
        "demos_orange",
        "pickups_blue",
        "pickups_orange",
    )
    event_sum = int(sum(int(stats_timed.get(key, 0)) for key in event_keys))
    checks = {
        "finite_outputs": finite,
        "persistent_outputs": persistent_state_views,
        "memory_stable": memory_stable,
        "stats_ok": stats_ok,
        "cold_start_slower_than_steady": cold["cold_start_slower_than_steady"],
    }
    return {
        "mode": "physics",
        "engine": "Stepper1v1",
        "count": int(count),
        "action_profile": "continuous",
        "obs_profile": None,
        "reward_profile": None,
        "reset_profile": None,
        "ticks": ticks,
        "iters": iters,
        "warmup": int(args.warmup),
        "properties": {
            "ball_shape": [int(x) for x in final_state["ball"].shape],
            "cars_shape": [int(x) for x in final_state["cars"].shape],
            "pads_shape": [int(x) for x in final_state["pads"].shape],
            "events_shape": [int(x) for x in final_state["events"].shape],
            "control_bytes_per_env": 2 * ACTION_WIDTH * 4,
        },
        "timing": timing,
        "traffic": {
            "est_physics_state_rw_mb_per_s": float(
                2 * ARENA1V1_BYTES * count * iters / wall_s / 1e6
            ),
            "gpu_est_physics_state_rw_mb_per_s": float(
                2 * ARENA1V1_BYTES * count * iters / event_s / 1e6
            ),
        },
        "cold": cold,
        "memory": {
            "before_construct": mem_before,
            "script_controls_bytes": int(
                after_controls["allocated_bytes"] - mem_before["allocated_bytes"]
            ),
            "stepper_alloc_bytes": int(
                after_construct["allocated_bytes"]
                - after_controls["allocated_bytes"]
            ),
            "after_construct": after_construct,
            "after_warmup": after_warmup,
            "after_bench": after_bench,
            "alloc_delta_during_bench_bytes": int(delta_bench),
            "reserved_delta_during_bench_bytes": int(reserved_delta_bench),
            "memory_stable": memory_stable,
        },
        "outputs": {
            "final_check": final_check,
            "finite": finite,
            "nonfinite_elements": int(final_check["nonfinite_elements"]),
            "persistent_state_views": persistent_state_views,
            "final_ptrs": final_ptrs,
        },
        "stats": {
            "first_call": stats_first,
            "after_second_call_and_warmup": stats_warm,
            "timed": stats_timed,
            "expected_timed_steps": iters,
            "expected_timed_physics_ticks": int(count * iters * ticks),
            "stats_ok": stats_ok,
            "event_sum": event_sum,
            "any_events": bool(event_sum > 0),
            "events": {key: int(stats_timed.get(key, 0)) for key in event_keys},
        },
        "checks": checks,
    }


def series_key(result: dict[str, Any]) -> str:
    if result["mode"] == "train":
        return (
            f"train:{result['action_profile']}:{result['obs_profile']}:"
            f"{result['reward_profile']}:{result['reset_profile']}"
        )
    return "physics:Stepper1v1"


def safe_ratio(numerator: float, denominator: float) -> float | None:
    if denominator == 0.0:
        return None
    return float(numerator / denominator)


def compute_scaling(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        groups.setdefault(series_key(result), []).append(result)
    entries: list[dict[str, Any]] = []
    for key, group in groups.items():
        first = group[0]
        first_wall = first["timing"]["env_steps_per_s"]
        first_gpu = first["timing"]["gpu_env_steps_per_s"]
        first_count = first["count"]
        previous: dict[str, Any] | None = None
        for result in group:
            timing = result["timing"]
            count = result["count"]
            wall_rate = timing["env_steps_per_s"]
            gpu_rate = timing["gpu_env_steps_per_s"]
            entry: dict[str, Any] = {
                "series": key,
                "mode": result["mode"],
                "action_profile": result["action_profile"],
                "obs_profile": result["obs_profile"],
                "count": count,
                "prev_count": None if previous is None else previous["count"],
                "size_ratio_vs_prev": None,
                "wall_throughput_ratio_vs_prev": None,
                "wall_scaling_efficiency_vs_prev": None,
                "gpu_throughput_ratio_vs_prev": None,
                "gpu_scaling_efficiency_vs_prev": None,
                "wall_us_per_step_ratio_vs_prev": None,
                "gpu_us_per_step_ratio_vs_prev": None,
                "size_ratio_vs_first": float(count / first_count),
                "wall_speedup_vs_first": safe_ratio(wall_rate, first_wall),
                "wall_scaling_efficiency_vs_first": safe_ratio(
                    safe_ratio(wall_rate, first_wall) or 0.0, count / first_count
                ),
                "gpu_speedup_vs_first": safe_ratio(gpu_rate, first_gpu),
                "gpu_scaling_efficiency_vs_first": safe_ratio(
                    safe_ratio(gpu_rate, first_gpu) or 0.0, count / first_count
                ),
            }
            if previous is not None:
                size_ratio = count / previous["count"]
                prev_timing = previous["timing"]
                wall_ratio = safe_ratio(
                    wall_rate, prev_timing["env_steps_per_s"]
                )
                gpu_ratio = safe_ratio(
                    gpu_rate, prev_timing["gpu_env_steps_per_s"]
                )
                entry["size_ratio_vs_prev"] = float(size_ratio)
                entry["wall_throughput_ratio_vs_prev"] = wall_ratio
                entry["wall_scaling_efficiency_vs_prev"] = safe_ratio(
                    wall_ratio or 0.0, size_ratio
                )
                entry["gpu_throughput_ratio_vs_prev"] = gpu_ratio
                entry["gpu_scaling_efficiency_vs_prev"] = safe_ratio(
                    gpu_ratio or 0.0, size_ratio
                )
                entry["wall_us_per_step_ratio_vs_prev"] = safe_ratio(
                    timing["wall_us_per_step"], prev_timing["wall_us_per_step"]
                )
                entry["gpu_us_per_step_ratio_vs_prev"] = safe_ratio(
                    timing["gpu_event_us_per_step"],
                    prev_timing["gpu_event_us_per_step"],
                )
            entries.append(entry)
            result["scaling"] = entry
            previous = result
    return entries


def compute_comparisons(
    train_results: list[dict[str, Any]], physics_results: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    physics_by_count = {result["count"]: result for result in physics_results}
    comparisons: list[dict[str, Any]] = []
    for train in train_results:
        physics = physics_by_count.get(train["count"])
        if physics is None:
            continue
        tt = train["timing"]
        pt = physics["timing"]
        comparisons.append(
            {
                "count": train["count"],
                "action_profile": train["action_profile"],
                "obs_profile": train["obs_profile"],
                "ticks": train["ticks"],
                "train_wall_us_per_step": tt["wall_us_per_step"],
                "physics_wall_us_per_step": pt["wall_us_per_step"],
                "wall_time_ratio_train_over_physics": safe_ratio(
                    tt["wall_us_per_step"], pt["wall_us_per_step"]
                ),
                "wall_speedup_physics_over_train": safe_ratio(
                    pt["wall_us_per_step"], tt["wall_us_per_step"]
                ),
                "train_gpu_event_us_per_step": tt["gpu_event_us_per_step"],
                "physics_gpu_event_us_per_step": pt["gpu_event_us_per_step"],
                "gpu_time_ratio_train_over_physics": safe_ratio(
                    tt["gpu_event_us_per_step"], pt["gpu_event_us_per_step"]
                ),
                "gpu_speedup_physics_over_train": safe_ratio(
                    pt["gpu_event_us_per_step"], tt["gpu_event_us_per_step"]
                ),
                "train_env_steps_per_s": tt["env_steps_per_s"],
                "physics_env_steps_per_s": pt["env_steps_per_s"],
                "env_throughput_ratio_train_over_physics": safe_ratio(
                    tt["env_steps_per_s"], pt["env_steps_per_s"]
                ),
                "train_player_steps_per_s": tt["player_steps_per_s"],
                "physics_agent_steps_per_s": pt["agent_steps_per_s"],
                "player_throughput_ratio_train_over_physics": safe_ratio(
                    tt["player_steps_per_s"], pt["agent_steps_per_s"]
                ),
                "train_ticks_per_s": tt["ticks_per_s"],
                "physics_ticks_per_s": pt["physics_ticks_per_s"],
                "ticks_throughput_ratio_train_over_physics": safe_ratio(
                    tt["ticks_per_s"], pt["physics_ticks_per_s"]
                ),
                "train_gpu_env_steps_per_s": tt["gpu_env_steps_per_s"],
                "physics_gpu_env_steps_per_s": pt["gpu_env_steps_per_s"],
                "gpu_env_throughput_ratio_train_over_physics": safe_ratio(
                    tt["gpu_env_steps_per_s"], pt["gpu_env_steps_per_s"]
                ),
            }
        )
    return comparisons


def compute_gates(
    train_results: list[dict[str, Any]], physics_results: list[dict[str, Any]]
) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    hard_keys = (
        "finite_outputs",
        "memory_stable",
        "persistent_outputs",
        "stats_ok",
        "reset_mask_ok",
    )
    for result in train_results + physics_results:
        checks = result["checks"]
        reset_mask_info = result.get("outputs", {}).get("reset_mask", {})
        hard_pass = bool(all(checks.get(key, True) for key in hard_keys))
        item = {
            "mode": result["mode"],
            "engine": result["engine"],
            "count": result["count"],
            "action_profile": result["action_profile"],
            "obs_profile": result["obs_profile"],
            "finite_outputs": bool(checks["finite_outputs"]),
            "memory_stable": bool(checks["memory_stable"]),
            "persistent_outputs": bool(checks["persistent_outputs"]),
            "stats_ok": bool(checks["stats_ok"]),
            "reset_mask_enabled": bool(reset_mask_info.get("enabled", False)),
            "reset_mask_ok": bool(checks.get("reset_mask_ok", True)),
            "cold_start_slower_than_steady": bool(
                checks["cold_start_slower_than_steady"]
            ),
            "hard_pass": hard_pass,
        }
        items.append(item)
    failed = []
    for item in items:
        for key in hard_keys:
            if not item[key]:
                failed.append(
                    f"{item['mode']}:{item['count']}:{item['action_profile']}:{key}"
                )
    summary = {
        "results_total": len(items),
        "hard_gates_pass": bool(len(failed) == 0),
        "all_finite_outputs": bool(all(item["finite_outputs"] for item in items)),
        "all_memory_stable": bool(all(item["memory_stable"] for item in items)),
        "all_persistent_outputs": bool(
            all(item["persistent_outputs"] for item in items)
        ),
        "all_stats_ok": bool(all(item["stats_ok"] for item in items)),
        "all_reset_mask_ok": bool(all(item["reset_mask_ok"] for item in items)),
        "cold_start_observed_count": int(
            sum(1 for item in items if item["cold_start_slower_than_steady"])
        ),
        "cold_start_total": len(items),
        "failed_hard_gates": failed,
    }
    return {"summary": summary, "items": items}


def fmt_us(value: float | None) -> str:
    if value is None:
        return "-"
    if abs(value) >= 100.0:
        return f"{value:,.1f}"
    return f"{value:.2f}"


def fmt_rate(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:,.0f}"


def fmt_mb(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:,.2f}" if abs(value) < 100.0 else f"{value:,.1f}"


def fmt_ratio(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.3f}"


def fmt_x(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.2f}x"


def fmt_status(value: bool) -> str:
    return "PASS" if value else "FAIL"


def fmt_cold(value: bool) -> str:
    return "yes" if value else "no"


def fmt_mb_bytes(value: int) -> str:
    return f"{value / 1e6:,.3f}"


def print_table(title: str, headers: list[str], rows: list[list[Any]]) -> None:
    string_rows = [[str(cell) for cell in row] for row in rows]
    widths = [max(3, len(header)) for header in headers]
    for row in string_rows:
        if len(row) != len(headers):
            raise BenchError("internal table row width mismatch")
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))
    print(f"\n### {title}")
    print("| " + " | ".join(h.ljust(w) for h, w in zip(headers, widths)) + " |")
    print("| " + " | ".join("-" * w for w in widths) + " |")
    for row in string_rows:
        print("| " + " | ".join(c.ljust(w) for c, w in zip(row, widths)) + " |")


def train_event_text(result: dict[str, Any]) -> str:
    stats = result["stats"]["timed"]
    return (
        f"term={int(stats.get('terminated', 0))},"
        f"trunc={int(stats.get('truncated', 0))},"
        f"resets={int(stats.get('resets', 0))}"
    )


def physics_event_text(result: dict[str, Any]) -> str:
    events = result["stats"]["events"]
    goals = events["goals_blue"] + events["goals_orange"]
    touches = events["touches_blue"] + events["touches_orange"]
    bumps = events["bumps_blue"] + events["bumps_orange"]
    demos = events["demos_blue"] + events["demos_orange"]
    pickups = events["pickups_blue"] + events["pickups_orange"]
    return (
        f"goals={goals},touches={touches},bumps={bumps},"
        f"demos={demos},pickups={pickups}"
    )


def print_report(report: dict[str, Any]) -> None:
    config = report["config"]
    env = report["environment"]
    train = report["train_results"]
    physics = report["physics_results"]
    comparisons = report["comparisons"]

    print(
        f"\n# rocketsim_cuda RL benchmark\n"
        f"- device: {env['device_name']} (sm_{env['device_capability']}, "
        f"index {env['device_index']})\n"
        f"- torch: {env['torch_version']} (CUDA {env['torch_cuda_version']})\n"
        f"- obs profile: {config['profile']}, reward: {config['reward_profile']}, "
        f"reset: {config['reset_profile']}, ticks: {config['ticks']}, "
        f"iters: {config['iters']}, warmup: {config['warmup']}\n"
        f"- counts: {config['counts']}, action profiles: {config['action_profiles']}"
    )

    rows = []
    for r in train:
        timing = r["timing"]
        cold = r["cold"]
        rows.append(
            [
                f"{r['count']:,}",
                r["action_profile"],
                fmt_us(cold["first_call_wall_us"]),
                fmt_us(cold["second_call_wall_us"]),
                fmt_us(timing["wall_us_per_step"]),
                fmt_us(timing["gpu_event_us_per_step"]),
                fmt_us(timing["launch_gap_us_per_step"]),
                fmt_rate(timing["env_steps_per_s"]),
                fmt_rate(timing["agent_steps_per_s"]),
                fmt_rate(timing["player_steps_per_s"]),
                fmt_rate(timing["gpu_env_steps_per_s"]),
                fmt_rate(timing["ticks_per_s"]),
            ]
        )
    print_table(
        "TrainStepper latency and throughput",
        [
            "N",
            "Actions",
            "First call us",
            "2nd call us",
            "Wall us/step",
            "GPU event us/step",
            "Wall-GPU us/step",
            "Env steps/s",
            "Agent steps/s",
            "Player steps/s",
            "GPU env steps/s",
            "Physics ticks/s",
        ],
        rows,
    )

    rows = []
    for r in train:
        traf = r["traffic"]
        rows.append(
            [
                f"{r['count']:,}",
                r["action_profile"],
                fmt_mb(traf["reward_mb_per_s"]),
                fmt_mb(traf["obs_write_mb_per_s"]),
                fmt_mb(traf["state_rw_mb_per_s"]),
                fmt_mb(traf["estimated_traffic_mb_per_s"]),
                fmt_mb(traf["gpu_estimated_traffic_mb_per_s"]),
                f"{traf['obs_write_bytes_per_env']:,}",
                f"{traf['estimated_bytes_per_env_step']:,}",
            ]
        )
    print_table(
        "TrainStepper approximate traffic (wall clock; GPU-event columns also in JSON)",
        [
            "N",
            "Actions",
            "Reward MB/s",
            "Obs write MB/s",
            "State R+W MB/s",
            "Est traffic MB/s",
            "Est GPU traffic MB/s",
            "Obs bytes/env",
            "Est bytes/env/step",
        ],
        rows,
    )

    if physics:
        rows = []
        for r in physics:
            timing = r["timing"]
            cold = r["cold"]
            rows.append(
                [
                    f"{r['count']:,}",
                    fmt_us(cold["first_call_wall_us"]),
                    fmt_us(cold["second_call_wall_us"]),
                    fmt_us(timing["wall_us_per_step"]),
                    fmt_us(timing["gpu_event_us_per_step"]),
                    fmt_us(timing["launch_gap_us_per_step"]),
                    fmt_rate(timing["env_steps_per_s"]),
                    fmt_rate(timing["agent_steps_per_s"]),
                    fmt_rate(timing["physics_ticks_per_s"]),
                    fmt_mb(r["traffic"]["est_physics_state_rw_mb_per_s"]),
                ]
            )
        print_table(
            "Stepper1v1 physics baseline",
            [
                "N",
                "First call us",
                "2nd call us",
                "Wall us/step",
                "GPU event us/step",
                "Wall-GPU us/step",
                "Env steps/s",
                "Agent steps/s",
                "Physics ticks/s",
                "Est state R+W MB/s",
            ],
            rows,
        )
    elif config["compare_physics"]:
        print(
            "\n### Stepper1v1 physics baseline\n"
            f"_skipped_: {report.get('physics_baseline_error') or 'unavailable'}"
        )
    else:
        print("\n### Stepper1v1 physics baseline\n_skipped_: pass --compare-physics")

    if comparisons:
        rows = []
        for c in comparisons:
            rows.append(
                [
                    f"{c['count']:,}",
                    c["action_profile"],
                    fmt_us(c["train_wall_us_per_step"]),
                    fmt_us(c["physics_wall_us_per_step"]),
                    fmt_x(c["wall_time_ratio_train_over_physics"]),
                    fmt_x(c["env_throughput_ratio_train_over_physics"]),
                    fmt_rate(c["train_player_steps_per_s"]),
                    fmt_rate(c["physics_agent_steps_per_s"]),
                    fmt_x(c["player_throughput_ratio_train_over_physics"]),
                    fmt_us(c["train_gpu_event_us_per_step"]),
                    fmt_us(c["physics_gpu_event_us_per_step"]),
                    fmt_x(c["gpu_time_ratio_train_over_physics"]),
                ]
            )
        print_table(
            "TrainStepper vs Stepper1v1 physics baseline (same N and ticks)",
            [
                "N",
                "Actions",
                "Train wall us",
                "Physics wall us",
                "Train/Physics time",
                "Train/Physics env throughput",
                "Train player steps/s",
                "Physics agent steps/s",
                "Player throughput ratio",
                "Train GPU us",
                "Physics GPU us",
                "Train/Physics GPU time",
            ],
            rows,
        )

    scaling_entries = report["scaling"]["train"] + report["scaling"]["physics"]
    rows = []
    for entry in scaling_entries:
        rows.append(
            [
                entry["series"],
                f"{entry['count']:,}",
                "-" if entry["prev_count"] is None else f"{entry['prev_count']:,}",
                fmt_ratio(entry["size_ratio_vs_prev"]),
                fmt_x(entry["wall_throughput_ratio_vs_prev"]),
                fmt_ratio(entry["wall_scaling_efficiency_vs_prev"]),
                fmt_x(entry["gpu_throughput_ratio_vs_prev"]),
                fmt_ratio(entry["gpu_scaling_efficiency_vs_prev"]),
                fmt_x(entry["wall_speedup_vs_first"]),
                fmt_ratio(entry["wall_scaling_efficiency_vs_first"]),
                fmt_x(entry["gpu_speedup_vs_first"]),
                fmt_ratio(entry["gpu_scaling_efficiency_vs_first"]),
            ]
        )
    print_table(
        "Scaling (throughput ratios and parallel efficiency = throughput ratio / size ratio)",
        [
            "Series",
            "N",
            "Prev N",
            "Size x",
            "Wall thr x",
            "Wall eff",
            "GPU thr x",
            "GPU eff",
            "Wall vs first",
            "Wall eff vs first",
            "GPU vs first",
            "GPU eff vs first",
        ],
        rows,
    )

    rows = []
    for r in train:
        memory = r["memory"]
        cold = r["cold"]
        mask_info = r["outputs"]["reset_mask"]
        if mask_info.get("enabled"):
            mask_text = (
                f"{fmt_status(r['checks']['reset_mask_ok'])} "
                f"(ones={mask_info.get('ones_after_last_step', 0)}, "
                f"done={mask_info.get('done_ones_last_step', 0)})"
            )
        else:
            mask_text = "n/a"
        rows.append(
            [
                "train",
                f"{r['count']:,}",
                r["action_profile"],
                fmt_status(r["checks"]["finite_outputs"]),
                f"{r['outputs']['nonfinite_elements']:,}",
                fmt_mb_bytes(memory["stepper_alloc_bytes"]),
                fmt_mb_bytes(memory["after_warmup"]["allocated_bytes"]),
                f"{memory['alloc_delta_during_bench_bytes']:,}",
                f"{memory['reserved_delta_during_bench_bytes']:,}",
                fmt_status(r["checks"]["persistent_outputs"]),
                fmt_status(r["checks"]["stats_ok"]),
                mask_text,
                train_event_text(r),
                f"{fmt_us(cold['first_call_event_us'])}/{fmt_us(cold['steady_event_us_per_step'])}",
                fmt_cold(cold["cold_start_slower_than_steady"]),
            ]
        )
    for r in physics:
        memory = r["memory"]
        cold = r["cold"]
        rows.append(
            [
                "physics",
                f"{r['count']:,}",
                "continuous",
                fmt_status(r["checks"]["finite_outputs"]),
                f"{r['outputs']['nonfinite_elements']:,}",
                fmt_mb_bytes(memory["stepper_alloc_bytes"]),
                fmt_mb_bytes(memory["after_warmup"]["allocated_bytes"]),
                f"{memory['alloc_delta_during_bench_bytes']:,}",
                f"{memory['reserved_delta_during_bench_bytes']:,}",
                fmt_status(r["checks"]["persistent_outputs"]),
                fmt_status(r["checks"]["stats_ok"]),
                "n/a",
                physics_event_text(r),
                f"{fmt_us(cold['first_call_event_us'])}/{fmt_us(cold['steady_event_us_per_step'])}",
                fmt_cold(cold["cold_start_slower_than_steady"]),
            ]
        )
    print_table(
        "Memory, output and event checks (MB = 1e6 bytes; timed-window stats)",
        [
            "Mode",
            "N",
            "Actions",
            "Finite",
            "Nonfinite",
            "Stepper alloc MB",
            "Warmup alloc MB",
            "Bench alloc delta B",
            "Reserved delta B",
            "Persistent ptrs",
            "Stats ok",
            "Reset mask",
            "Timed events",
            "Cold first/steady us",
            "Cold slower",
        ],
        rows,
    )

    gate_items = report["gates"]["items"]
    rows = []
    for item in gate_items:
        rows.append(
            [
                item["mode"],
                f"{item['count']:,}",
                item["action_profile"],
                fmt_status(item["finite_outputs"]),
                fmt_status(item["memory_stable"]),
                fmt_status(item["persistent_outputs"]),
                fmt_status(item["stats_ok"]),
                fmt_status(item["reset_mask_ok"])
                if item["reset_mask_enabled"]
                else "n/a",
                "yes" if item["cold_start_slower_than_steady"] else "no (WARN)",
                fmt_status(item["hard_pass"]),
            ]
        )
    print_table(
        "Gates (cold-start is informational; the other columns are hard gates)",
        [
            "Mode",
            "N",
            "Actions",
            "finite_outputs",
            "memory_stable",
            "persistent_views",
            "stats_ok",
            "reset_mask_ok",
            "cold_start_observed",
            "Hard gates",
        ],
        rows,
    )
    summary = report["gates"]["summary"]
    print("\n### Gate summary")
    print(
        f"- hard gates: {fmt_status(summary['hard_gates_pass'])} "
        f"({summary['results_total']} configurations); finite="
        f"{fmt_status(summary['all_finite_outputs'])}, memory_stable="
        f"{fmt_status(summary['all_memory_stable'])}, persistent_outputs="
        f"{fmt_status(summary['all_persistent_outputs'])}, stats_ok="
        f"{fmt_status(summary['all_stats_ok'])}, reset_mask_ok="
        f"{fmt_status(summary['all_reset_mask_ok'])} "
        "(n/a unless --collect-final-obs is enabled)"
    )
    print(
        f"- cold first call slower than steady state: "
        f"{summary['cold_start_observed_count']}/{summary['cold_start_total']} "
        "configurations (expected when the binding lazily captures its CUDA graph; "
        "equal latency is a warning, not a hard failure)"
    )
    if summary["failed_hard_gates"]:
        print("- failed: " + ", ".join(summary["failed_hard_gates"]))
    print(
        "\nNotes: TrainStepper agent_steps/s follows the requested "
        "N*iters/elapsed convention; player_steps/s is 2x. Stepper1v1 "
        "agent_steps/s matches tools/bench_colab.py (2*N*iters/elapsed). "
        "Traffic MB/s is an approximate read/write model documented in the JSON "
        "report under traffic_model; it ignores cold passes and reset snapshots."
    )


def write_json_report(path: str, report: dict[str, Any]) -> None:
    absolute = os.path.abspath(path)
    parent = os.path.dirname(absolute)
    try:
        if parent:
            os.makedirs(parent, exist_ok=True)
        text = json.dumps(report, indent=2, allow_nan=False) + "\n"
        with open(absolute, "w", encoding="utf-8") as handle:
            handle.write(text)
    except (OSError, ValueError, TypeError) as exc:
        raise BenchError(f"could not write JSON report {absolute!r}: {excinfo(exc)}") from exc
    print(f"\n[json] wrote {absolute}", flush=True)


def run(args: argparse.Namespace) -> int:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    soccar_dir = os.path.abspath(args.soccar_dir)
    if not os.path.isdir(soccar_dir):
        raise BenchError(
            f"soccar mesh directory not found: {soccar_dir!r}. Pass "
            "--soccar-dir pointing at the collision_meshes/soccar directory."
        )
    if args.build:
        build_extension(repo_root)
    torch, ext = import_extensions(args, repo_root)
    device = torch.device("cuda", args.device)
    environment = environment_info(torch, ext, args)
    config = config_info(args, soccar_dir)
    print(
        f"[env] {environment['device_name']} sm_{environment['device_capability']} "
        f"torch={environment['torch_version']} cuda={environment['torch_cuda_version']}",
        flush=True,
    )

    train_results: list[dict[str, Any]] = []
    physics_results: list[dict[str, Any]] = []
    physics_error: str | None = None

    try:
        for count in args.counts:
            for action_profile in args.action_profiles:
                try:
                    result = benchmark_train(
                        torch, ext, soccar_dir, count, action_profile, args, device
                    )
                except BenchError:
                    cuda_cleanup(torch)
                    raise
                except Exception as exc:
                    cuda_cleanup(torch)
                    raise BenchError(
                        f"TrainStepper benchmark failed at N={count}, "
                        f"action_profile={action_profile}: {excinfo(exc)}"
                    ) from exc
                train_results.append(result)
                timing = result["timing"]
                print(
                    f"[train] N={count:,} action={action_profile} "
                    f"profile={args.profile} wall_us/step="
                    f"{timing['wall_us_per_step']:.2f} gpu_us/step="
                    f"{timing['gpu_event_us_per_step']:.2f} env_steps/s="
                    f"{timing['env_steps_per_s']:,.0f} reward_MB/s="
                    f"{result['traffic']['reward_mb_per_s']:.2f}",
                    flush=True,
                )
                cuda_cleanup(torch)

        if args.compare_physics:
            if not hasattr(ext, "Stepper1v1"):
                physics_error = "rocketsim_cuda_ext has no Stepper1v1 symbol"
                print(
                    f"[warn] skipping Stepper1v1 physics baseline: {physics_error}",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                for count in args.counts:
                    try:
                        result = benchmark_physics(
                            torch, ext, soccar_dir, count, args, device
                        )
                    except Exception as exc:
                        physics_error = excinfo(exc)
                        print(
                            f"[warn] skipping Stepper1v1 physics baseline at "
                            f"N={count}: {physics_error}",
                            file=sys.stderr,
                            flush=True,
                        )
                        cuda_cleanup(torch)
                        continue
                    physics_results.append(result)
                    timing = result["timing"]
                    print(
                        f"[physics] N={count:,} wall_us/step="
                        f"{timing['wall_us_per_step']:.2f} gpu_us/step="
                        f"{timing['gpu_event_us_per_step']:.2f} env_steps/s="
                        f"{timing['env_steps_per_s']:,.0f} physics_ticks/s="
                        f"{timing['physics_ticks_per_s']:,.0f}",
                        flush=True,
                    )
                    cuda_cleanup(torch)
    finally:
        cuda_cleanup(torch)

    train_scaling = compute_scaling(train_results)
    physics_scaling = compute_scaling(physics_results)
    comparisons = compute_comparisons(train_results, physics_results)
    gates = compute_gates(train_results, physics_results)

    report: dict[str, Any] = {
        "schema": "bench_rl_colab/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "argv": list(sys.argv),
        "config": config,
        "environment": environment,
        "traffic_model": traffic_model_description(),
        "conventions": {
            "ticks_per_s": "N*iters*ticks/elapsed",
            "train_agent_steps_per_s": "N*iters/elapsed (requested)",
            "train_player_steps_per_s": "2*N*iters/elapsed",
            "physics_agent_steps_per_s": "2*N*iters/elapsed (matches bench_colab.py)",
            "wall_elapsed": "perf_counter around launch loop and final synchronize",
            "event_elapsed": "CUDA events recorded on the current stream around the loop",
            "mb": "decimal megabytes (1e6 bytes)",
            "graph_capture": (
                "TrainStepper and Stepper1v1 capture lazily on first step for a "
                "ticks value; cold_start_slower_than_steady compares first-call "
                "latency with steady-state per-step latency. Equal latency may "
                "indicate direct-launch fallback and is reported as WARN."
            ),
        },
        "physics_baseline_error": physics_error,
        "train_results": train_results,
        "physics_results": physics_results,
        "comparisons": comparisons,
        "scaling": {"train": train_scaling, "physics": physics_scaling},
        "gates": gates,
    }
    print_report(report)
    if args.out_json:
        write_json_report(args.out_json, report)
    summary = gates["summary"]
    if not summary["hard_gates_pass"]:
        print(
            "error: hard benchmark gates failed: "
            + ", ".join(summary["failed_hard_gates"]),
            file=sys.stderr,
        )
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        return run(args)
    except SystemExit:
        raise
    except BenchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        if os.environ.get("BENCH_RL_COLAB_TRACEBACK"):
            traceback.print_exc()
        return 1
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"error: {excinfo(exc)}", file=sys.stderr)
        if os.environ.get("BENCH_RL_COLAB_TRACEBACK"):
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
