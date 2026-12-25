#!/usr/bin/env python3
"""Host-side clang++ syntax/type check for the CUDA launch translation units.

This is not an nvcc/ptxas replacement. It compiles the real source after
raising the CUDA execution-space keywords to host C++ and lowering each
``kernel<<<grid, block, shared, stream>>>(args)`` expression to a typed call
through ``rsc_cuda_stub::kernel_launch``. The real kernel bodies, device
helpers, CUB call signatures, and included RSC_* headers are type-checked.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import pathlib
import shlex
import shutil
import subprocess
import sys
import tempfile


ROOT = pathlib.Path(__file__).resolve().parents[1]
STUB_DIR = ROOT / "tools" / "cuda_stubs"
PRELUDE = STUB_DIR / "rl_host_kernel_launch.h"


def _skip_non_code(text: str, i: int) -> int:
    n = len(text)
    if text.startswith("//", i):
        end = text.find("\n", i + 2)
        return n if end < 0 else end + 1
    if text.startswith("/*", i):
        end = text.find("*/", i + 2)
        return n if end < 0 else end + 2
    if text[i] in "\"'":
        quote = text[i]
        i += 1
        while i < n:
            if text[i] == "\\":
                i += 2
                continue
            if text[i] == quote:
                return i + 1
            i += 1
        return n
    return i


def _find_matching_paren(text: str, open_paren: int) -> int:
    depth = 0
    i = open_paren
    n = len(text)
    while i < n:
        if text.startswith("//", i) or text.startswith("/*", i) or text[i] in "\"'":
            i = _skip_non_code(text, i)
            continue
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError("unterminated kernel launch argument list")


def _kernel_name_before(text: str, pos: int) -> tuple[int, str]:
    end = pos
    while end > 0 and text[end - 1].isspace():
        end -= 1
    scan = end
    while scan > 0 and text[scan - 1] == ">":
        depth = 0
        j = scan - 1
        while j >= 0:
            if text[j] == ">":
                depth += 1
            elif text[j] == "<":
                depth -= 1
                if depth == 0:
                    break
            j -= 1
        if depth != 0 or j < 0:
            raise ValueError(
                f"unbalanced template kernel name before launch at offset {pos}"
            )
        scan = j
        while scan > 0 and text[scan - 1].isspace():
            scan -= 1
    start = scan
    while start > 0 and (text[start - 1].isalnum() or text[start - 1] in "_:"):
        start -= 1
    name = text[start:end]
    if not name or not (name[0].isalpha() or name[0] == "_"):
        raise ValueError(f"cannot find kernel name before launch at offset {pos}")
    return start, name


STEP_SOURCES = (
    "cuda/rl_move_kernel.cu",
    "cuda/rl_contact_kernel.cu",
    "cuda/rl_solve_kernel.cu",
)

FIBER_KERNELS = (
    "step_match_hot_kernel",
    "step_match_wall_kernel",
)


def _launcher_for(kernel_name: str) -> str:
    if any(name in kernel_name for name in FIBER_KERNELS):
        return "kernel_launch_fibers"
    if "_opt_kernel" in kernel_name:
        return "kernel_launch_warps"
    return "kernel_launch"


def lower_kernel_launches(text: str) -> tuple[str, int]:
    out: list[str] = []
    i = 0
    count = 0
    n = len(text)
    while i < n:
        if text.startswith("//", i) or text.startswith("/*", i) or text[i] in "\"'":
            j = _skip_non_code(text, i)
            out.append(text[i:j])
            i = j
            continue
        if not text.startswith("<<<", i):
            out.append(text[i])
            i += 1
            continue
        close = text.find(">>>", i + 3)
        if close < 0:
            raise ValueError(f"unterminated <<< at offset {i}")
        prefix = "".join(out)
        name_start, kernel_name = _kernel_name_before(prefix, len(prefix))
        del out
        out = [prefix[:name_start]]
        config = text[i + 3 : close].strip()
        if not config:
            raise ValueError(f"empty kernel launch configuration at offset {i}")
        j = close + 3
        while j < n and text[j].isspace():
            j += 1
        if j >= n or text[j] != "(":
            raise ValueError(f"expected '(' after >>> at offset {close}")
        end = _find_matching_paren(text, j)
        args = text[j + 1 : end].strip()
        launcher = _launcher_for(kernel_name)
        replacement = f"::rsc_cuda_stub::{launcher}({config}, {kernel_name}"
        if args:
            replacement += f", {args}"
        replacement += ")"
        out.append(replacement)
        count += 1
        i = end + 1
    return "".join(out), count


def _run(command: list[str], cwd: pathlib.Path) -> tuple[int, str]:
    proc = subprocess.run(
        command,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    return proc.returncode, proc.stdout


COMPILE_JOBS = 4


def _compile_units(
    commands: list[list[str]],
) -> list[tuple[int, str]]:
    with concurrent.futures.ThreadPoolExecutor(COMPILE_JOBS) as pool:
        return list(pool.map(lambda command: _run(command, ROOT), commands))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        action="append",
        default=None,
        help="CUDA translation unit relative to repository root (repeatable)",
    )
    parser.add_argument("--cxx", default=None, help="clang++ executable")
    parser.add_argument(
        "--keep-temp", action="store_true", help="keep lowered temporary sources"
    )
    parser.add_argument(
        "--no-device-branch",
        action="store_true",
        help="skip the __CUDACC__/__CUDA_ARCH__ host-emulated pass",
    )
    parser.add_argument(
        "--extra-flag",
        action="append",
        default=[],
        help="extra compiler flag (repeatable)",
    )
    parser.add_argument(
        "--host-sim",
        action="store_true",
        help="also build and run host simulations for lowered kernels present "
        "in --source (rl_kernel.cu and/or rl_obs_kernel_opt.cu)",
    )
    parser.add_argument(
        "--obs-opt-host-sim",
        action="store_true",
        help="shortcut for --source cuda/rl_obs_kernel_opt.cu --host-sim",
    )
    parser.add_argument(
        "--mesh-dir",
        default="E:/rl-bot/collision_meshes/soccar",
        help="arena mesh directory for --host-sim",
    )
    args = parser.parse_args()
    cxx = args.cxx or shutil.which("clang++")
    if not cxx:
        print("clang++ not found; pass --cxx", file=sys.stderr)
        return 2
    if args.obs_opt_host_sim:
        args.host_sim = True
        if args.source is None:
            args.source = ["cuda/rl_obs_kernel_opt.cu"]
        elif "cuda/rl_obs_kernel_opt.cu" not in [
            s.replace("\\", "/") for s in args.source
        ]:
            args.source.append("cuda/rl_obs_kernel_opt.cu")
    sources = args.source or [
        "cuda/rl_kernel.cu",
        *STEP_SOURCES,
        "cuda/env_kernel.cu",
    ]
    if args.host_sim and "cuda/rl_kernel.cu" in sources:
        sources = list(dict.fromkeys([*sources, *STEP_SOURCES]))
    modes = [("host", [])]
    if not args.no_device_branch:
        modes.append(
            ("device-branches", ["-D__CUDACC__", "-D__CUDA_ARCH__=890"])
        )
    temp_root = pathlib.Path(
        tempfile.mkdtemp(prefix="rsc-rl-cuda-check-")
        if args.keep_temp
        else tempfile.mkdtemp(prefix="rsc-rl-cuda-check-")
    )
    failures = 0
    total = 0
    lowered_sources: dict[str, str] = {}
    try:
        for source in sources:
            src_path = (ROOT / source).resolve()
            text = src_path.read_text(encoding="utf-8")
            lowered, launch_count = lower_kernel_launches(text)
            lowered_sources[source.replace("\\", "/")] = lowered
            if launch_count == 0 and source.endswith(".cu"):
                print(f"warning: no kernel launches found in {source}")
            out_path = temp_root / (src_path.stem + ".hostcheck.cpp")
            out_path.write_text(lowered, encoding="utf-8")
            for mode_name, mode_flags in modes:
                total += 1
                command = [
                    cxx,
                    "-std=c++20",
                    "-fsyntax-only",
                    "-fno-delayed-template-parsing",
                    "-DRSC_CUDA_STUB_HOST",
                    "-include",
                    str(PRELUDE),
                    "-I",
                    str(STUB_DIR),
                    "-I",
                    str(ROOT / "include"),
                    "-I",
                    str(ROOT / "cuda"),
                    "-Wall",
                    "-Wextra",
                    "-Wpedantic",
                    "-Wno-unknown-pragmas",
                    "-Werror=return-type",
                    "-ferror-limit=0",
                    *mode_flags,
                    *args.extra_flag,
                    "-x",
                    "c++",
                    str(out_path),
                ]
                code, output = _run(command, ROOT)
                status = "PASS" if code == 0 else "FAIL"
                print(
                    f"[{status}] {source} ({mode_name}, "
                    f"{launch_count} launch sites lowered)"
                )
                print("  " + " ".join(shlex.quote(part) for part in command))
                if output.strip():
                    print(output.rstrip())
                if code != 0:
                    failures += 1
        if args.host_sim:
            sims = []
            if "cuda/rl_kernel.cu" in lowered_sources:
                sims.append(
                    (
                        "rl_kernel",
                        [lowered_sources["cuda/rl_kernel.cu"],
                         *(lowered_sources[s] for s in STEP_SOURCES)],
                        STUB_DIR / "rl_kernel_host_sim_test.cpp",
                        "rl_kernel.hostsim.cpp",
                        "rl_kernel_host_sim.exe",
                    )
                )
            if "cuda/rl_obs_kernel_opt.cu" in lowered_sources:
                sims.append(
                    (
                        "rl_obs_opt",
                        [lowered_sources["cuda/rl_obs_kernel_opt.cu"]],
                        STUB_DIR / "rl_obs_opt_host_sim_test.cpp",
                        "rl_obs_opt.hostsim.cpp",
                        "rl_obs_opt_host_sim.exe",
                    )
                )
            if not sims:
                print(
                    "--host-sim requires cuda/rl_kernel.cu or "
                    "cuda/rl_obs_kernel_opt.cu in --source",
                    file=sys.stderr,
                )
                failures += 1
            cpu_sources = [
                "src/cmf.cpp",
                "src/bvh.cpp",
                "src/bullet_order.cpp",
                "src/arena_geom.cpp",
                "src/broadphase.cpp",
                "src/rl_spec.cpp",
                "src/rl_obs_lower.cpp",
                "src/rl_reward_lower.cpp",
                "src/rl_host_env.cpp",
            ]
            for (
                sim_label,
                lowered_sim,
                driver,
                sim_name,
                exe_name,
            ) in sims:
                sim_sources = []
                for part, lowered in enumerate(lowered_sim):
                    sim_source = temp_root / f"{part}_{sim_name}"
                    sim_source.write_text(lowered, encoding="utf-8")
                    sim_sources.append(sim_source)
                sim_exe = temp_root / exe_name
                total += 1
                units = [*sim_sources, driver] + [
                    ROOT / source for source in cpu_sources
                ]
                objects: list[pathlib.Path] = []
                commands: list[list[str]] = []
                code = 0
                output = ""
                for index, unit in enumerate(units):
                    obj = temp_root / f"sim_{index}_{unit.stem}.obj"
                    command = [
                        cxx,
                        "-std=c++23",
                        "-O0",
                        "-g0",
                        "-ffp-contract=off",
                        "-fno-strict-aliasing",
                        "-fno-delayed-template-parsing",
                        "-DRSC_CUDA_STUB_HOST",
                        "-DRSC_CUDA_STUB_EXECUTE",
                        "-include",
                        str(PRELUDE),
                        "-I",
                        str(STUB_DIR),
                        "-I",
                        str(ROOT / "include"),
                        "-I",
                        str(ROOT / "cuda"),
                        "-Wno-unused-parameter",
                        "-Wno-unknown-pragmas",
                        "-c",
                        str(unit),
                        "-o",
                        str(obj),
                    ]
                    if unit in sim_sources:
                        command = command[:1] + ["-x", "c++"] + command[1:]
                    commands.append(command)
                    objects.append(obj)
                results = _compile_units(commands)
                for unit, command, (unit_code, unit_output) in zip(
                    units, commands, results
                ):
                    output += unit_output
                    if unit_code != 0:
                        code = unit_code
                        print(
                            f"[FAIL] {sim_label} host simulation compile "
                            f"{unit.name}"
                        )
                        print("  " + " ".join(shlex.quote(part)
                                             for part in command))
                if code == 0:
                    link_command = [cxx, *[str(obj) for obj in objects], "-o",
                                    str(sim_exe)]
                    code, link_output = _run(link_command, ROOT)
                    output += link_output
                    if code != 0:
                        print(f"[FAIL] {sim_label} host simulation link")
                        print("  " + " ".join(shlex.quote(part)
                                             for part in link_command))
                if code == 0:
                    run_command = [str(sim_exe), args.mesh_dir]
                    code, output2 = _run(run_command, ROOT)
                    output = output + output2
                    print(
                        f"[PASS] {sim_label} host simulation run"
                        if code == 0
                        else f"[FAIL] {sim_label} host simulation run"
                    )
                    print("  " + " ".join(shlex.quote(part)
                                         for part in run_command))
                    if output.strip():
                        print(output.rstrip())
                    if code != 0:
                        failures += 1
                else:
                    print(f"[FAIL] {sim_label} host simulation build")
                    if output.strip():
                        print(output.rstrip())
                    failures += 1
    finally:
        if args.keep_temp:
            print(f"temporary sources kept at {temp_root}")
        else:
            shutil.rmtree(temp_root, ignore_errors=True)
    print(f"{total - failures}/{total} compile passes succeeded")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
