#!/usr/bin/env python3
"""One-shot Colab orchestrator for the rocket-sim RL CUDA harness.

Stdlib-only driver that checks the Python/PyTorch/CUDA environment, builds
the extension, and runs the existing Colab tools in a fixed order:

    1. build      python -m pip install -e . --no-build-isolation
                  (ptxas -v lines are captured to logs/build_ptxas.log)
    2. verify     python tools/verify_rl_colab.py --soccar-dir DIR \
                      --count N --device-index D --skip-build
    3. sanitizer  compute-sanitizer --tool TOOL python tools/verify_rl_colab.py \
                      --soccar-dir DIR --count N --device-index D --skip-build
                  (default TOOL=memcheck; skipped with a warning if the tool
                  is not on PATH, or pass --sanitizer none)
    4. smoke      python tools/train_nexto_rl.py --soccar DIR --smoke \
                      --device-index D
    5. bench      python tools/bench_rl_colab.py --soccar-dir DIR \
                      --counts C1,C2,... --iters K --device D --compare-physics \
                      --out-json OUT/bench.json

The build step runs by default; pass --no-build to use an already installed
extension. The verifier requires --count >= 8 (it rejects count 7), so the
orchestrator defaults --verify-count and --sanitizer-count to 8 and rejects
smaller values. Full output of every stage is saved under OUT/logs/ and a
machine-readable summary is written to OUT/summary.json. The process exits
non-zero on the first failed stage (remaining stages are reported as NOT RUN)
or on a failed environment check.

Typical Colab usage (GPU runtime):

    %cd /content/rocketsim_cuda
    !python tools/colab_rl_runner.py --find-soccar

    !python tools/colab_rl_runner.py \\
        --soccar-dir /content/collision_meshes/soccar \\
        --bench-counts 1024,4096,16384 --bench-iters 200 \\
        --out-dir /content/rl_colab_out

    # Reuse an already built extension and skip profiling:
    !python tools/colab_rl_runner.py --find-soccar --no-build \\
        --sanitizer none --skip-smoke
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

DEFAULT_BENCH_COUNTS = "1024,4096,16384"
DEFAULT_BENCH_ITERS = 200
DEFAULT_VERIFY_COUNT = 8
DEFAULT_SANITIZER_COUNT = 8
DEFAULT_SANITIZER = "memcheck"
SANITIZER_CHOICES = ("none", "memcheck", "racecheck", "initcheck", "synccheck")
MIN_VERIFY_COUNT = 8

REQUIRED_REPO_FILES = (
    "setup.py",
    "tools/verify_rl_colab.py",
    "tools/bench_rl_colab.py",
    "tools/train_nexto_rl.py",
)

EXPECTED_SOCCAR_MESHES = tuple(f"mesh_{i}.cmf" for i in range(16))

BUILD_ECHO_RE = re.compile(
    r"ptxas|\berror\b|failed|fatal|successfully installed|building editable|"
    r"building wheel|ninja:|running setup|warning",
    re.IGNORECASE,
)
SANITIZER_SUMMARY_RE = re.compile(
    r"(ERROR|RACECHECK)\s+SUMMARY:\s*(\d+)\s+(\w+)", re.IGNORECASE
)

TORCH_PROBE_CODE = "\n".join(
    [
        "import json, torch",
        "info = {",
        "    'torch_version': str(torch.__version__),",
        "    'torch_cuda_version': None if torch.version.cuda is None else str(torch.version.cuda),",
        "    'cuda_available': bool(torch.cuda.is_available()),",
        "    'device_count': int(torch.cuda.device_count()),",
        "    'devices': [],",
        "}",
        "for i in range(info['device_count']):",
        "    p = torch.cuda.get_device_properties(i)",
        "    info['devices'].append({",
        "        'index': i,",
        "        'name': str(torch.cuda.get_device_name(i)),",
        "        'capability': f'{p.major}.{p.minor}',",
        "        'total_memory_bytes': int(p.total_memory),",
        "        'multi_processor_count': int(p.multi_processor_count),",
        "    })",
        "print('RSC_TORCH_PROBE=' + json.dumps(info))",
    ]
)


class RunnerError(RuntimeError):
    pass


@dataclass
class StageResult:
    name: str
    status: str = "NOT RUN"
    command: list[str] = field(default_factory=list)
    cwd: str | None = None
    log: str | None = None
    exit_code: int | None = None
    duration_s: float = 0.0
    note: str = ""
    tail: list[str] = field(default_factory=list)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def make_stdio_safe() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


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


def parse_counts(text: str) -> list[int]:
    counts: list[int] = []
    for raw in text.split(","):
        token = raw.strip()
        if not token:
            raise argparse.ArgumentTypeError(
                f"empty entry in --bench-counts {text!r}; "
                "expected e.g. 1024,4096,16384"
            )
        try:
            value = int(token)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"invalid count {token!r} in --bench-counts {text!r}"
            ) from exc
        if value < 1:
            raise argparse.ArgumentTypeError(
                f"counts must be positive, got {value} in --bench-counts {text!r}"
            )
        counts.append(value)
    if not counts:
        raise argparse.ArgumentTypeError(
            "--bench-counts must contain at least one value"
        )
    return counts


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build and validate rocketsim_cuda_ext.TrainStepper on a Colab GPU "
            "runtime: environment check, editable build, verifier, "
            "compute-sanitizer smoke, PPO trainer smoke, and benchmark."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Logs are written to <out-dir>/logs/ (build.log, build_ptxas.log,\n"
            "verify.log, sanitizer_<tool>.log, smoke.log, bench.log), the bench\n"
            "report to <out-dir>/bench.json and the run summary to\n"
            "<out-dir>/summary.json. Stages run in the order listed and the\n"
            "process stops at the first failure.\n"
        ),
    )
    parser.add_argument(
        "--soccar-dir",
        default=None,
        help=(
            "directory containing the soccar .cmf collision meshes "
            "(required unless --find-soccar is given)"
        ),
    )
    parser.add_argument(
        "--find-soccar",
        action="store_true",
        help=(
            "auto-detect the soccar mesh directory (searches "
            "/content/collision_meshes/soccar, repo/collision_meshes/soccar, "
            "cwd/collision_meshes/soccar, and other common locations)"
        ),
    )
    parser.add_argument(
        "--repo-dir",
        default=None,
        help=(
            "repo root containing setup.py and tools/ (default: auto-detect "
            "/content/rocketsim_cuda, the directory containing this script, "
            "or the current directory)"
        ),
    )
    build_group = parser.add_mutually_exclusive_group()
    build_group.add_argument(
        "--build",
        dest="build",
        action="store_true",
        help=(
            "run `python -m pip install -e . --no-build-isolation` in the repo "
            "dir before testing (default)"
        ),
    )
    build_group.add_argument(
        "--no-build",
        dest="build",
        action="store_false",
        help="skip the pip install build step and use the installed extension",
    )
    parser.set_defaults(build=True)
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="skip tools/verify_rl_colab.py",
    )
    parser.add_argument(
        "--skip-bench",
        action="store_true",
        help="skip tools/bench_rl_colab.py",
    )
    parser.add_argument(
        "--skip-smoke",
        action="store_true",
        help="skip the tools/train_nexto_rl.py --smoke trainer check",
    )
    parser.add_argument(
        "--bench-counts",
        type=parse_counts,
        default=None,
        metavar="N,N,...",
        help=(
            "comma-separated environment counts for bench_rl_colab.py "
            f"(default: {DEFAULT_BENCH_COUNTS})"
        ),
    )
    parser.add_argument(
        "--bench-iters",
        type=positive_int,
        default=DEFAULT_BENCH_ITERS,
        metavar="K",
        help=(
            "timed step iterations per benchmark configuration "
            f"(default: {DEFAULT_BENCH_ITERS})"
        ),
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="directory for logs, bench.json and summary.json (default: <repo-dir>/out)",
    )
    parser.add_argument(
        "--sanitizer",
        choices=SANITIZER_CHOICES,
        default=DEFAULT_SANITIZER,
        help=(
            "compute-sanitizer tool for the wrapped verifier smoke; 'none' "
            f"disables it (default: {DEFAULT_SANITIZER}, skipped with a warning "
            "when compute-sanitizer is not on PATH)"
        ),
    )
    parser.add_argument(
        "--verify-count",
        type=positive_int,
        default=DEFAULT_VERIFY_COUNT,
        metavar="N",
        help=(
            "environment count for verify_rl_colab.py; must be >= "
            f"{MIN_VERIFY_COUNT} (default: {DEFAULT_VERIFY_COUNT})"
        ),
    )
    parser.add_argument(
        "--sanitizer-count",
        type=positive_int,
        default=DEFAULT_SANITIZER_COUNT,
        metavar="N",
        help=(
            "environment count for the compute-sanitizer verifier run; must be "
            f">= {MIN_VERIFY_COUNT} (default: {DEFAULT_SANITIZER_COUNT})"
        ),
    )
    parser.add_argument(
        "--device-index",
        type=nonnegative_int,
        default=0,
        metavar="D",
        help="CUDA device index passed to every stage (default: 0)",
    )
    args = parser.parse_args(argv)
    if args.bench_counts is None:
        args.bench_counts = parse_counts(DEFAULT_BENCH_COUNTS)
    if not args.soccar_dir and not args.find_soccar:
        parser.error("--soccar-dir is required unless --find-soccar is passed")
    if args.verify_count < MIN_VERIFY_COUNT:
        parser.error(
            f"--verify-count must be at least {MIN_VERIFY_COUNT}; "
            "tools/verify_rl_colab.py rejects smaller counts"
        )
    if args.sanitizer_count < MIN_VERIFY_COUNT:
        parser.error(
            f"--sanitizer-count must be at least {MIN_VERIFY_COUNT}; "
            "tools/verify_rl_colab.py rejects smaller counts"
        )
    return args


def format_command(command: list[str] | tuple[str, ...]) -> str:
    parts = [str(part) for part in command]
    if os.name == "nt":
        return subprocess.list2cmdline(parts)
    return shlex.join(parts)


def dedupe_paths(paths: list[pathlib.Path]) -> list[pathlib.Path]:
    seen: set[str] = set()
    unique: list[pathlib.Path] = []
    for path in paths:
        key = os.path.normcase(os.path.abspath(str(path)))
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def is_repo_dir(path: pathlib.Path) -> bool:
    try:
        if not path.is_dir():
            return False
        return all((path / rel).is_file() for rel in REQUIRED_REPO_FILES)
    except OSError:
        return False


def resolve_repo_dir(explicit: str | None) -> pathlib.Path:
    if explicit:
        candidate = pathlib.Path(explicit).expanduser().resolve()
        if not is_repo_dir(candidate):
            missing = [
                rel for rel in REQUIRED_REPO_FILES if not (candidate / rel).is_file()
            ]
            raise RunnerError(
                f"--repo-dir {candidate} is not a rocketsim_cuda checkout; "
                f"missing: {', '.join(missing) if missing else 'directory'}"
            )
        return candidate
    script_root = pathlib.Path(__file__).resolve().parent.parent
    candidates = dedupe_paths(
        [
            pathlib.Path("/content/rocketsim_cuda"),
            script_root,
            pathlib.Path.cwd(),
            pathlib.Path("/content/rocketsim"),
            pathlib.Path("/content/drive/MyDrive/rocketsim_cuda"),
        ]
    )
    for candidate in candidates:
        if is_repo_dir(candidate):
            return candidate.resolve()
    searched = ", ".join(str(candidate) for candidate in candidates)
    raise RunnerError(
        "could not auto-detect the repo dir (needs setup.py and the tools/ "
        f"scripts); searched: {searched}. Pass --repo-dir explicitly."
    )


def list_cmf_files(directory: pathlib.Path) -> list[str]:
    try:
        return sorted(
            entry.name
            for entry in directory.iterdir()
            if entry.is_file() and entry.suffix == ".cmf"
        )
    except OSError:
        return []


def soccar_candidates(repo_dir: pathlib.Path) -> list[pathlib.Path]:
    home = pathlib.Path.home()
    return dedupe_paths(
        [
            pathlib.Path("/content/collision_meshes/soccar"),
            pathlib.Path("/content/drive/MyDrive/collision_meshes/soccar"),
            pathlib.Path("/content/rocketsim_cuda/collision_meshes/soccar"),
            repo_dir / "collision_meshes" / "soccar",
            repo_dir.parent / "collision_meshes" / "soccar",
            pathlib.Path.cwd() / "collision_meshes" / "soccar",
            home / "collision_meshes" / "soccar",
            home / "rocketsim_cuda" / "collision_meshes" / "soccar",
        ]
    )


def resolve_soccar_dir(
    explicit: str | None, find_soccar: bool, repo_dir: pathlib.Path
) -> pathlib.Path:
    if explicit:
        candidate = pathlib.Path(explicit).expanduser().resolve()
        if not candidate.is_dir():
            raise RunnerError(
                f"--soccar-dir does not exist or is not a directory: {candidate}"
            )
        return candidate
    if find_soccar:
        candidates = soccar_candidates(repo_dir)
        for candidate in candidates:
            try:
                if candidate.is_dir() and list_cmf_files(candidate):
                    return candidate.resolve()
            except OSError:
                continue
        searched = ", ".join(str(candidate) for candidate in candidates)
        raise RunnerError(
            "could not auto-find a soccar mesh directory containing .cmf files; "
            f"searched: {searched}. Pass --soccar-dir explicitly."
        )
    raise RunnerError("no soccar directory resolved")


def validate_soccar_dir(directory: pathlib.Path) -> tuple[int, list[str]]:
    files = list_cmf_files(directory)
    if not files:
        raise RunnerError(
            f"soccar mesh directory contains no .cmf files: {directory}"
        )
    warnings: list[str] = []
    missing = [name for name in EXPECTED_SOCCAR_MESHES if name not in files]
    if missing:
        shown = ", ".join(missing[:6])
        suffix = ", ..." if len(missing) > 6 else ""
        warnings.append(
            f"soccar dir is missing {len(missing)} expected RocketSim mesh file(s): "
            f"{shown}{suffix}"
        )
    if len(files) != len(EXPECTED_SOCCAR_MESHES):
        warnings.append(
            f"soccar dir has {len(files)} .cmf file(s); the standard RocketSim "
            f"soccar set has {len(EXPECTED_SOCCAR_MESHES)}"
        )
    return len(files), warnings


def probe_torch(repo_dir: pathlib.Path) -> dict:
    try:
        completed = subprocess.run(
            [sys.executable, "-c", TORCH_PROBE_CODE],
            cwd=str(repo_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=240,
            check=False,
        )
    except OSError as exc:
        raise RunnerError(f"could not start the PyTorch probe: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RunnerError("PyTorch import/CUDA probe timed out after 240s") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        if len(detail) > 2500:
            detail = detail[-2500:]
        raise RunnerError(
            "PyTorch probe failed (is torch installed in this Python "
            f"environment?): {detail or 'no output'}"
        )
    for line in reversed(completed.stdout.splitlines()):
        if line.startswith("RSC_TORCH_PROBE="):
            try:
                return json.loads(line[len("RSC_TORCH_PROBE=") :])
            except json.JSONDecodeError as exc:
                raise RunnerError(
                    f"could not parse PyTorch probe output: {exc}"
                ) from exc
    raise RunnerError("could not find the PyTorch probe result in subprocess output")


def run_logged(
    stage: StageResult,
    prefix: str,
    echo_filter=None,
    max_tail: int = 80,
) -> None:
    assert stage.command and stage.cwd and stage.log
    command = [str(part) for part in stage.command]
    log_path = pathlib.Path(stage.log)
    tail: collections.deque[str] = collections.deque(maxlen=max_tail)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTHONIOENCODING", "utf-8")
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace", newline="\n") as handle:
        handle.write(f"$ {format_command(command)}\n")
        handle.write(f"cwd: {stage.cwd}\n")
        handle.write(f"started_utc: {utc_now()}\n")
        handle.write("--- output ---\n")
        handle.flush()
        try:
            proc = subprocess.Popen(
                command,
                cwd=str(stage.cwd),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
            )
        except OSError as exc:
            handle.write(f"failed to start: {exc}\n--- exit code none ---\n")
            stage.exit_code = None
            stage.duration_s = time.perf_counter() - started
            stage.status = "FAIL"
            stage.note = f"could not start command: {exc}"
            return
        assert proc.stdout is not None
        try:
            for raw_line in proc.stdout:
                line = raw_line.rstrip("\r\n")
                handle.write(line + "\n")
                tail.append(line)
                if echo_filter is None or echo_filter(line):
                    print(f"{prefix} {line}", flush=True)
            returncode = proc.wait()
        except BaseException:
            try:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
            finally:
                handle.write("\n--- interrupted ---\n")
            raise
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass
        stage.exit_code = int(returncode)
        stage.duration_s = time.perf_counter() - started
        stage.tail = list(tail)
        handle.write(f"--- exit code {returncode} ({stage.duration_s:.2f}s) ---\n")


def run_external(
    name: str,
    command: list[str],
    repo_dir: pathlib.Path,
    log_path: pathlib.Path,
    prefix: str,
) -> StageResult:
    stage = StageResult(
        name=name,
        command=[str(part) for part in command],
        cwd=str(repo_dir),
        log=str(log_path),
    )
    run_logged(stage, prefix)
    if stage.status != "FAIL":
        if stage.exit_code == 0:
            stage.status = "PASS"
        else:
            stage.status = "FAIL"
            stage.note = f"exit code {stage.exit_code}; see {stage.log}"
    return stage


def read_log_lines(log_path: str | None) -> list[str]:
    if not log_path:
        return []
    try:
        return pathlib.Path(log_path).read_text(
            encoding="utf-8", errors="replace"
        ).splitlines()
    except OSError:
        return []


def run_build(
    repo_dir: pathlib.Path,
    logs_dir: pathlib.Path,
    ptxas_lines: list[str],
) -> StageResult:
    stage = StageResult(
        name="build",
        command=[
            sys.executable,
            "-m",
            "pip",
            "install",
            "-e",
            ".",
            "--no-build-isolation",
        ],
        cwd=str(repo_dir),
        log=str(logs_dir / "build.log"),
    )

    def echo_filter(line: str) -> bool:
        if "ptxas" in line.lower():
            ptxas_lines.append(line)
            return True
        return bool(BUILD_ECHO_RE.search(line))

    run_logged(stage, "[build]", echo_filter=echo_filter)
    ptxas_log = logs_dir / "build_ptxas.log"
    try:
        ptxas_log.write_text(
            ("\n".join(ptxas_lines) + "\n") if ptxas_lines else "",
            encoding="utf-8",
        )
    except OSError as exc:
        print(f"[warn] could not write {ptxas_log}: {exc}", flush=True)
    if stage.status == "FAIL":
        return stage
    if stage.exit_code != 0:
        stage.status = "FAIL"
        stage.note = f"pip install failed with exit code {stage.exit_code}"
        print(
            f"[build] FAILED (exit code {stage.exit_code}); last lines of "
            f"{stage.log}:",
            flush=True,
        )
        for line in stage.tail[-60:]:
            print(f"[build:tail] {line}", flush=True)
        return stage
    stage.status = "PASS"
    if ptxas_lines:
        stage.note = f"{len(ptxas_lines)} ptxas line(s) captured"
    else:
        stage.note = (
            "no ptxas lines in build output (incremental/no-op build or cached wheel)"
        )
    return stage


def run_verify_stage(
    args: argparse.Namespace,
    repo_dir: pathlib.Path,
    soccar_dir: pathlib.Path,
    logs_dir: pathlib.Path,
) -> StageResult:
    command = [
        sys.executable,
        "tools/verify_rl_colab.py",
        "--soccar-dir",
        str(soccar_dir),
        "--count",
        str(args.verify_count),
        "--device-index",
        str(args.device_index),
        "--skip-build",
    ]
    stage = run_external(
        "verify",
        command,
        repo_dir,
        logs_dir / "verify.log",
        "[verify]",
    )
    if stage.status == "PASS":
        passed = sum(
            1
            for line in read_log_lines(stage.log)
            if line.startswith("PASS [")
        )
        stage.note = f"{passed} verifier section(s) passed"
    elif stage.status == "FAIL":
        failed = sum(
            1
            for line in read_log_lines(stage.log)
            if line.startswith("FAIL [")
        )
        if failed:
            stage.note = (
                f"exit code {stage.exit_code}; {failed} verifier section(s) "
                f"failed; see {stage.log}"
            )
    return stage


def run_sanitizer_stage(
    args: argparse.Namespace,
    repo_dir: pathlib.Path,
    soccar_dir: pathlib.Path,
    logs_dir: pathlib.Path,
) -> StageResult:
    tool_name = args.sanitizer
    if tool_name == "none":
        return StageResult(
            name="sanitizer", status="SKIPPED", note="disabled by --sanitizer none"
        )
    executable = shutil.which("compute-sanitizer")
    if executable is None:
        candidates = []
        for env_name in ("CUDA_HOME", "CUDA_PATH"):
            cuda_home = os.environ.get(env_name)
            if cuda_home:
                candidates.append(
                    pathlib.Path(cuda_home) / "bin" / "compute-sanitizer"
                )
        candidates.extend(
            [
                pathlib.Path("/usr/local/cuda/bin/compute-sanitizer"),
                pathlib.Path("/opt/nvidia/cuda/bin/compute-sanitizer"),
            ]
        )
        for candidate in candidates:
            try:
                if candidate.is_file() and os.access(str(candidate), os.X_OK):
                    executable = str(candidate)
                    break
            except OSError:
                continue
    if executable is None:
        print(
            "[warn] compute-sanitizer was not found on PATH; skipping the "
            f"{tool_name} sanitizer smoke (pass --sanitizer none to disable "
            "this warning)",
            flush=True,
        )
        return StageResult(
            name="sanitizer",
            status="SKIPPED",
            note=(
                f"WARNING: compute-sanitizer not found on PATH; {tool_name} "
                "smoke not run"
            ),
        )
    command = [
        executable,
        "--tool",
        tool_name,
        sys.executable,
        "tools/verify_rl_colab.py",
        "--soccar-dir",
        str(soccar_dir),
        "--count",
        str(args.sanitizer_count),
        "--device-index",
        str(args.device_index),
        "--skip-build",
    ]
    stage = run_external(
        "sanitizer",
        command,
        repo_dir,
        logs_dir / f"sanitizer_{tool_name}.log",
        f"[sanitizer:{tool_name}]",
    )
    summaries = [
        match
        for line in read_log_lines(stage.log)
        for match in [SANITIZER_SUMMARY_RE.search(line)]
        if match is not None
    ]
    if summaries:
        last = summaries[-1]
        stage.note = last.group(0).strip()
        nonzero = any(int(match.group(2)) > 0 for match in summaries)
        if nonzero and stage.exit_code == 0:
            stage.status = "FAIL"
            stage.note = f"{stage.note}; compute-sanitizer reported findings"
        elif stage.status == "PASS":
            stage.note = f"{stage.note}; {tool_name} clean"
    elif stage.status == "PASS":
        stage.note = (
            f"{tool_name} exited 0 (no sanitizer summary line found; see {stage.log})"
        )
    return stage


def run_smoke_stage(
    args: argparse.Namespace,
    repo_dir: pathlib.Path,
    soccar_dir: pathlib.Path,
    logs_dir: pathlib.Path,
) -> StageResult:
    command = [
        sys.executable,
        "tools/train_nexto_rl.py",
        "--soccar",
        str(soccar_dir),
        "--smoke",
        "--device-index",
        str(args.device_index),
    ]
    stage = run_external(
        "smoke",
        command,
        repo_dir,
        logs_dir / "smoke.log",
        "[smoke]",
    )
    if stage.status == "PASS":
        updates = [
            line.strip()
            for line in read_log_lines(stage.log)
            if line.startswith("[update ")
        ]
        if updates:
            last = updates[-1]
            if len(last) > 240:
                last = last[:237] + "..."
            stage.note = f"{len(updates)} PPO update(s); last: {last}"
        else:
            stage.note = "completed (no [update] lines found in output)"
    return stage


def run_bench_stage(
    args: argparse.Namespace,
    repo_dir: pathlib.Path,
    soccar_dir: pathlib.Path,
    logs_dir: pathlib.Path,
    out_dir: pathlib.Path,
) -> tuple[StageResult, pathlib.Path, dict | None]:
    bench_json = out_dir / "bench.json"
    command = [
        sys.executable,
        "tools/bench_rl_colab.py",
        "--soccar-dir",
        str(soccar_dir),
        "--counts",
        ",".join(str(count) for count in args.bench_counts),
        "--iters",
        str(args.bench_iters),
        "--device",
        str(args.device_index),
        "--compare-physics",
        "--out-json",
        str(bench_json),
    ]
    stage = run_external(
        "bench",
        command,
        repo_dir,
        logs_dir / "bench.log",
        "[bench]",
    )
    report: dict | None = None
    if bench_json.is_file():
        try:
            loaded = json.loads(bench_json.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                report = loaded
            else:
                print(
                    f"[warn] {bench_json} does not contain a JSON object",
                    flush=True,
                )
        except (OSError, ValueError) as exc:
            print(f"[warn] could not parse {bench_json}: {exc}", flush=True)
    else:
        print(f"[warn] benchmark report was not written: {bench_json}", flush=True)
    if stage.status == "PASS":
        gates = {}
        if report is not None:
            gates = report.get("gates", {}).get("summary", {}) or {}
        if report is None:
            stage.status = "FAIL"
            stage.note = (
                f"bench exited 0 but {bench_json} is missing or unreadable"
            )
        elif gates.get("hard_gates_pass") is False:
            stage.status = "FAIL"
            stage.note = (
                f"bench exited 0 but recorded failed hard gates: "
                f"{gates.get('failed_hard_gates')}"
            )
        else:
            stage.note = f"report: {bench_json}; hard gates PASS"
    else:
        if report is not None:
            stage.note = (
                f"exit code {stage.exit_code}; report: {bench_json} "
                f"(see failed hard gates above); log: {stage.log}"
            )
    return stage, bench_json, report


def fmt_number(value, spec: str = ".2f") -> str:
    if value is None or isinstance(value, bool):
        return "-"
    try:
        return format(float(value), spec)
    except (TypeError, ValueError):
        return "-"


def print_bench_summary(report: dict, bench_json: pathlib.Path) -> None:
    print(f"\nBenchmark report: {bench_json}")
    environment = report.get("environment", {}) or {}
    if environment:
        print(
            f"  device={environment.get('device_name')} "
            f"sm_{environment.get('device_capability')} "
            f"torch={environment.get('torch_version')} "
            f"cuda={environment.get('torch_cuda_version')}"
        )
    config = report.get("config", {}) or {}
    gates = (report.get("gates", {}) or {}).get("summary", {}) or {}
    if gates:
        status = "PASS" if gates.get("hard_gates_pass") else "FAIL"
        print(
            f"  hard gates: {status} ({gates.get('results_total', '-')} "
            "configuration(s))"
        )
        failed = gates.get("failed_hard_gates") or []
        if failed:
            print(f"  failed hard gates: {', '.join(str(item) for item in failed)}")
    train_results = report.get("train_results", []) or []
    if train_results:
        print("  TrainStepper:")
        for result in train_results:
            timing = result.get("timing", {}) or {}
            print(
                f"    N={result.get('count')!s:>6} "
                f"actions={result.get('action_profile', '-'):<10} "
                f"wall={fmt_number(timing.get('wall_us_per_step'))} us/step "
                f"gpu={fmt_number(timing.get('gpu_event_us_per_step'))} us/step "
                f"env_steps/s={fmt_number(timing.get('env_steps_per_s'), ',.0f')} "
                f"agent_steps/s={fmt_number(timing.get('agent_steps_per_s'), ',.0f')}"
            )
    physics_results = report.get("physics_results", []) or []
    if physics_results:
        print("  Stepper1v1 physics baseline:")
        for result in physics_results:
            timing = result.get("timing", {}) or {}
            print(
                f"    N={result.get('count')!s:>6} "
                f"wall={fmt_number(timing.get('wall_us_per_step'))} us/step "
                f"gpu={fmt_number(timing.get('gpu_event_us_per_step'))} us/step "
                f"physics_ticks/s={fmt_number(timing.get('physics_ticks_per_s'), ',.0f')}"
            )
    elif config.get("compare_physics"):
        error = report.get("physics_baseline_error")
        print(f"  Stepper1v1 physics baseline: unavailable ({error or 'not run'})")
    comparisons = report.get("comparisons", []) or []
    if comparisons:
        print("  TrainStepper vs Stepper1v1:")
        for comparison in comparisons:
            print(
                f"    N={comparison.get('count')!s:>6} "
                f"actions={comparison.get('action_profile', '-'):<10} "
                "train/physics wall time="
                f"{fmt_number(comparison.get('wall_time_ratio_train_over_physics'), '.3f')}x "
                "player/agent throughput="
                f"{fmt_number(comparison.get('player_throughput_ratio_train_over_physics'), '.3f')}x"
            )


def run(args: argparse.Namespace) -> int:
    started_all = time.perf_counter()
    if sys.version_info < (3, 10):
        raise RunnerError(
            "Python >= 3.10 is required (found "
            f"{sys.version.split()[0]}); select a newer runtime"
        )
    print(f"[env] python {sys.version.split()[0]} ({sys.executable})", flush=True)
    repo_dir = resolve_repo_dir(args.repo_dir)
    soccar_dir = resolve_soccar_dir(args.soccar_dir, args.find_soccar, repo_dir)
    mesh_count, soccar_warnings = validate_soccar_dir(soccar_dir)
    out_dir = (
        pathlib.Path(args.out_dir).expanduser()
        if args.out_dir
        else repo_dir / "out"
    )
    out_dir = out_dir.resolve()
    logs_dir = out_dir / "logs"
    try:
        logs_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RunnerError(f"could not create out dir {out_dir}: {exc}") from exc
    print(f"[env] repo_dir={repo_dir}", flush=True)
    print(
        f"[env] soccar_dir={soccar_dir} ({mesh_count} .cmf mesh file(s))",
        flush=True,
    )
    for warning in soccar_warnings:
        print(f"[warn] {warning}", flush=True)
    print(f"[env] out_dir={out_dir}", flush=True)

    probe = probe_torch(repo_dir)
    print(
        f"[env] torch {probe.get('torch_version')} "
        f"(torch.version.cuda={probe.get('torch_cuda_version')})",
        flush=True,
    )
    print(
        f"[env] CUDA available={probe.get('cuda_available')} "
        f"device_count={probe.get('device_count')}",
        flush=True,
    )
    if not probe.get("cuda_available"):
        raise RunnerError(
            "PyTorch reports torch.cuda.is_available() == False; a CUDA GPU "
            "runtime is required (in Colab: Runtime > Change runtime type > "
            "T4/L4/A100 GPU), and torch must be a CUDA build. No stages were run."
        )
    devices = probe.get("devices", []) or []
    if args.device_index >= len(devices):
        raise RunnerError(
            f"--device-index {args.device_index} is out of range; "
            f"PyTorch reports {len(devices)} CUDA device(s)"
        )
    device = devices[args.device_index]
    memory_gib = float(device.get("total_memory_bytes", 0)) / float(1024**3)
    print(
        f"[env] selected cuda:{args.device_index}: {device.get('name')} "
        f"(sm_{device.get('capability')}, {memory_gib:.1f} GiB, "
        f"{device.get('multi_processor_count')} SMs)",
        flush=True,
    )

    stages: list[StageResult] = []
    ptxas_lines: list[str] = []
    failure = False

    def add_skip(name: str, note: str) -> None:
        stages.append(StageResult(name=name, status="SKIPPED", note=note))

    def add_not_run(name: str) -> None:
        stages.append(
            StageResult(name=name, status="NOT RUN", note="earlier stage failed")
        )

    if args.build:
        build_stage = run_build(repo_dir, logs_dir, ptxas_lines)
    else:
        build_stage = StageResult(
            name="build", status="SKIPPED", note="disabled by --no-build"
        )
    stages.append(build_stage)
    if build_stage.status == "FAIL":
        failure = True

    if args.skip_verify:
        add_skip("verify", "disabled by --skip-verify")
    elif failure:
        add_not_run("verify")
    else:
        verify_stage = run_verify_stage(args, repo_dir, soccar_dir, logs_dir)
        stages.append(verify_stage)
        if verify_stage.status == "FAIL":
            failure = True

    if args.sanitizer == "none":
        add_skip("sanitizer", "disabled by --sanitizer none")
    elif failure:
        add_not_run("sanitizer")
    else:
        sanitizer_stage = run_sanitizer_stage(
            args, repo_dir, soccar_dir, logs_dir
        )
        stages.append(sanitizer_stage)
        if sanitizer_stage.status == "FAIL":
            failure = True

    if args.skip_smoke:
        add_skip("smoke", "disabled by --skip-smoke")
    elif failure:
        add_not_run("smoke")
    else:
        smoke_stage = run_smoke_stage(args, repo_dir, soccar_dir, logs_dir)
        stages.append(smoke_stage)
        if smoke_stage.status == "FAIL":
            failure = True

    bench_json = out_dir / "bench.json"
    bench_report: dict | None = None
    if args.skip_bench:
        add_skip("bench", "disabled by --skip-bench")
    elif failure:
        add_not_run("bench")
    else:
        bench_stage, bench_json, bench_report = run_bench_stage(
            args, repo_dir, soccar_dir, logs_dir, out_dir
        )
        stages.append(bench_stage)
        if bench_stage.status == "FAIL":
            failure = True

    elapsed = time.perf_counter() - started_all
    overall = not failure

    print("\n" + "=" * 78, flush=True)
    print("Colab RL runner summary", flush=True)
    print("=" * 78, flush=True)
    print(f"overall: {'PASS' if overall else 'FAIL'} ({elapsed:.1f}s)", flush=True)
    print(f"repo_dir:   {repo_dir}")
    print(f"soccar_dir: {soccar_dir} ({mesh_count} .cmf mesh file(s))")
    print(f"out_dir:    {out_dir}")
    print(
        f"python: {sys.version.split()[0]}; torch: {probe.get('torch_version')}; "
        f"torch.version.cuda: {probe.get('torch_cuda_version')}"
    )
    print(
        f"device: cuda:{args.device_index} {device.get('name')} "
        f"(sm_{device.get('capability')}, {memory_gib:.1f} GiB)"
    )
    for warning in soccar_warnings:
        print(f"warning: {warning}")
    print("\nStages:")
    name_width = max([len("Stage")] + [len(stage.name) for stage in stages])
    print(
        f"  {'Stage':<{name_width}}  {'Status':<8}  {'Exit':>4}  {'Seconds':>8}  Log"
    )
    for stage in stages:
        exit_code = "-" if stage.exit_code is None else str(stage.exit_code)
        log_text = stage.log if stage.log else "-"
        print(
            f"  {stage.name:<{name_width}}  {stage.status:<8}  "
            f"{exit_code:>4}  {stage.duration_s:>8.2f}  {log_text}"
        )
        if stage.note:
            print(f"  {'':<{name_width}}  note: {stage.note}")
    print("\nCommands:")
    for stage in stages:
        if stage.command:
            print(
                f"  [{stage.name}] {format_command(stage.command)} "
                f"(cwd {stage.cwd})"
            )
    ptxas_log = logs_dir / "build_ptxas.log"
    if ptxas_lines:
        print(f"\nptxas: {len(ptxas_lines)} line(s) captured in {ptxas_log}")
        shown: list[str] = []
        for line in ptxas_lines:
            if ("Used " in line or "spill" in line.lower()) and line not in shown:
                shown.append(line)
        for line in shown[:10]:
            print(f"  {line}")
        if len(shown) > 10:
            print(f"  ... ({len(shown) - 10} more lines in {ptxas_log})")
    else:
        print(
            "\nptxas: no ptxas lines captured (build skipped, incremental/no-op "
            "build, or no ptxas output)"
        )
    if bench_report is not None:
        try:
            print_bench_summary(bench_report, bench_json)
        except Exception as exc:
            print(f"[warn] could not summarize {bench_json}: {exc}")
    elif bench_json.is_file():
        print(f"\nBenchmark report exists but could not be parsed: {bench_json}")

    summary = {
        "schema": "colab_rl_runner/v1",
        "generated_utc": utc_now(),
        "ok": overall,
        "elapsed_s": elapsed,
        "repo_dir": str(repo_dir),
        "soccar_dir": str(soccar_dir),
        "soccar_mesh_count": mesh_count,
        "soccar_warnings": soccar_warnings,
        "out_dir": str(out_dir),
        "python": {
            "version": sys.version.split()[0],
            "executable": sys.executable,
        },
        "environment": probe,
        "selected_device": device,
        "options": {
            "build": bool(args.build),
            "skip_verify": bool(args.skip_verify),
            "skip_smoke": bool(args.skip_smoke),
            "skip_bench": bool(args.skip_bench),
            "sanitizer": args.sanitizer,
            "verify_count": args.verify_count,
            "sanitizer_count": args.sanitizer_count,
            "bench_counts": list(args.bench_counts),
            "bench_iters": args.bench_iters,
            "device_index": args.device_index,
        },
        "stages": [asdict(stage) for stage in stages],
        "ptxas_lines": ptxas_lines,
        "ptxas_log": str(ptxas_log) if ptxas_log.is_file() else None,
        "bench_json": str(bench_json) if bench_json.is_file() else None,
        "bench_gates_summary": (
            (bench_report.get("gates", {}) or {}).get("summary", {})
            if bench_report is not None
            else None
        ),
    }
    summary_path = out_dir / "summary.json"
    try:
        summary_path.write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nSummary JSON: {summary_path}")
    except OSError as exc:
        print(f"[warn] could not write {summary_path}: {exc}")
    print(f"OVERALL: {'PASS' if overall else 'FAIL'}", flush=True)
    return 0 if overall else 1


def main(argv: list[str] | None = None) -> int:
    make_stdio_safe()
    args = parse_args(argv)
    try:
        return run(args)
    except RunnerError as exc:
        print(f"error: {exc}", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr, flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
