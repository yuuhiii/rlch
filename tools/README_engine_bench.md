# Engine squeeze benchmark (`bench_engine_squeeze.py`)

Colab-ready CUDA benchmark for the `TrainStepper` rollout step. It builds a
fresh stepper per observation profile with the same `count`, `seed`, `ticks`,
reward profile and fixed deterministic actions, then reports pure
`env.step(actions)` and an optional Python rollout-wrapper path. Use it before
and after merging the `nexto_packed` engine optimizations on the same GPU,
clock/power state and runtime.

## Colab usage

Run from the repo root on a GPU runtime (L4, T4 or A100):

```bash
pip install -e . --no-build-isolation
python tools/bench_engine_squeeze.py \
    --soccar-dir /content/collision_meshes/soccar \
    --count 32768 --ticks 8 --warmup 20 --iters 100 --rollout-steps 32 \
    --reward-profile nexto --actions soft --seed 42 \
    --out-json bench_engine_squeeze_before.json
```

After checking out/merging the optimized engine, rebuild the extension first
(`pip install -e . --no-build-isolation`, or pass `--build`), then run the same
command with `--out-json bench_engine_squeeze_after.json`. No measured GPU
numbers are recorded in this document; collect them on the target runtime.

Useful variants:

```bash
# Pure env.step only (no rollout copies / Python pack_kv emulation)
python tools/bench_engine_squeeze.py --soccar-dir /content/collision_meshes/soccar \
    --skip-wrapper

# Include raw_flat in the comparison (comma list; --obs-profile is an alias)
python tools/bench_engine_squeeze.py \
    --soccar-dir /content/collision_meshes/soccar \
    --obs-profile raw_flat,nexto_packed,nexto

# Copy-only wrapper: skip Python pack_kv emulation for legacy nexto
python tools/bench_engine_squeeze.py \
    --soccar-dir /content/collision_meshes/soccar --no-python-pack

# Zero rewards/actions for a minimal step
python tools/bench_engine_squeeze.py \
    --soccar-dir /content/collision_meshes/soccar \
    --reward-profile zero --actions zero
```

Defaults: `count=32768`, `ticks=8`, `iters=100`, `warmup=20`,
`rollout-steps=32`, `reward-profile=nexto`, `reset-profile=default`,
`actions=soft`, `seed=42`, and `obs_profiles=nexto_packed,nexto`. Every
stepper is constructed with `collect_final_obs=True`; the step timing therefore
includes the terminal-observation work, but that kernel is not timed in
isolation. Soft actions are fixed CPU-generated uniform values in `[-0.1, 0.1)`
moved to CUDA once, so every profile sees identical controls.

Before merge, an extension that lacks `nexto_packed` prints a
`[skip] obs_profile='nexto_packed' unavailable: ...` line and still benchmarks
legacy `nexto`; the skip reason is also written to `skipped` in the JSON
report. If the built-in profile is absent and legacy `nexto` also fails, the
script exits with an error instead of skipping unrelated failures.

## What is timed

* **`pure_step`**: CUDA events around the loop of `env.step(actions)` calls
  (and host `perf_counter` wall time including the final synchronize). There is
  no host sync inside the timed loop. Warmup runs before each timed path.
* **`python_wrapper`**: `env.step(actions)` plus the trainer-like writes into
  preallocated fp16 rollout buffers `[T, N, 2, ...]`: `q` and packed `kvp`
  copies, rewards, terminated and truncated flags. For legacy `nexto` the
  script emulates the trainer's Python `pack_kv` every step (first 3 tokens of
  24 fields + 34 pad tokens keeping fields `[5, 6, 7, 20, 21]`, fp32 cat) and
  then casts into the fp16 `kvp` buffer. For `nexto_packed` it copies the
  native `kvp` directly. `--no-python-pack` skips that emulation; legacy
  `nexto` then copies the full `kv` tensor into an fp16 rollout buffer instead
  (more memory: ~3.47 GiB for `kv` alone at `N=32768, T=32`).
* **Metrics**: CUDA-event and wall ms/step; env-steps/s (`N / s`) and
  agent-steps/s (`2N / s`, both seats) on each clock; `ms/update` estimated as
  `ms/step * rollout_steps` at `T=32` (steady-state rollout only, excludes PPO
  and buffer reset cost); `agent/update = N * 2 * T`. Peak allocated/reserved
  CUDA memory are allocator high-water marks from warmup through each path's
  timed loop (the wrapper rows include their rollout buffers).

## What to compare and expect

* **Engine gain (`pure_step`, `nexto` vs `nexto_packed`)**: physics, rewards,
  resets and actions are identical, so the difference comes from the obs kernel
  writing packed outputs instead of full `kv`. Expected direction: lower
  ms/step and higher agent-steps/s for `nexto_packed`; the report computes
  `evt ms`, `wall ms`, speedups and agent/s gain.
* **Obs write traffic**: computed from the installed stepper's `obs_shapes`
  and printed as `obs MB/step`. At `N=32768`, two seats, fp32:
  legacy `nexto` writes `2 * (32 + 37*24) * 4 * 32768 = 241,172,480 B`
  (~241.2 MB) per step; `nexto_packed` writes
  `2 * (32 + 242) * 4 * 32768 = 71,827,456 B` (~71.8 MB) per step. The
  profile should therefore save about **169.35 MB/step** (~70.2%) of obs write
  bytes, or ~5.42 GB over a 32-step update. The script reports the measured
  installed-shape bytes rather than assuming these constants.
* **Trainer-side pack elimination (`python_wrapper`, default)**: legacy
  `nexto` pays the Python `pack_kv` gather/cat plus fp16 copy on top of its
  larger step; `nexto_packed` pays only the `kvp` copy. The gap between the two
  wrapper rows shows the combined engine + trainer pack gain, while
  `--no-python-pack` isolates the pure copy/traffic difference without the
  Python pack cost. Run multiple times or raise `--iters` for a stable estimate,
  and prefer same-run A/B or event timing for kernel gains and wall timing for
  end-to-end dispatch gains.

## Local CPU validation

No CUDA or extension is needed for these:

```bash
python -m py_compile tools/bench_engine_squeeze.py
python tools/bench_engine_squeeze.py --help
python -m unittest discover -s tests -p "test_bench_engine.py" -v
```
