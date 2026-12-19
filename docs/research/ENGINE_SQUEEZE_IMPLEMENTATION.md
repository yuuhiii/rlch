# Engine performance squeeze: implementation record

This document records the code written on branch `research/gpu-throughput`
(worktree `E:\rl-bot\rocketsim_cuda\.worktrees\research`) after the research
reports. It is deliberately separate from measured results: no local CUDA GPU
or `nvcc` is available, so GPU timings below are predictions to validate on
Colab, not measurements.

## What landed

### 1. Native `nexto_packed` observation profile

- New built-in obs profile `nexto_packed` outputs `q` (float32 `[N,2,32]`) and
  `kvp` (float32 `[N,2,242]`) per step.
- `kvp` layout is bit-exact equal to taking the old `nexto` `kv [N,2,37,24]`
  and applying the overlay's `rl_arch.py::pack_kv`: three entity tokens
  (car0, car1, ball) x 24 features = 72, then 34 boost pads in
  `nexto_pad_order` with fields `[5,6,7,20,21]` = 170. Values were verified
  bit-exact, including every pad feature and both seats.
- Implemented in `src/rl_obs_lower.cpp` as two scalar-block sections
  (128+114 fields) on output `kvp`, plus the unchanged `q`/history sections.
  Registered in `cuda/rl_binding.cpp`; `python/rl_schema.py` mirrors the
  spec. `nexto` and `raw_flat` are unchanged.
- `python/rl_trainer.py` accepts `obs_profile="nexto_packed"` and
  `flatten_obs(..., mode="nexto_packed")` validates float32 `q`/`kvp` and
  concatenates to `[N,2,274]` without a host sync.
- Lowered storage falls from 1840 to 548 floats per env (70.2% less obs output
  traffic; ~169.35 MB/step saved at N=32768). It also removes the overlay's
  Python `pack_kv` gather/cat and its temporary allocation/copies.
- Expected effect: roughly +1.5-4% end-to-end on the L4 PPO trainer (predicted
  from the previous traffic profile; unmeasured). The pure engine step saves
  output bandwidth, but rollout/Python/critic work is still the majority of
  the budget. Measure with `tools/bench_engine_squeeze.py` (added here).

### 2. CUDA RL finalize/step and terminal observation kernels

- `TrainStepper::step` no longer copies the entire RL-state SoA (~13.6 MB at
  N=32768) device-to-device every step when `collect_final_obs=True`.
  `rl_finalize_kernel` now copies only the 104-word RL-state row for done rows
  into the terminal buffer immediately before reset/history mutation. A null
  terminal state is a no-op, so non-collect callers and host simulation work.
- Finalize statistics are now warp-aggregated in real CUDA: ballots count
  valid/terminated/truncated/reset rows and `__shfl_down_sync` sums ticks;
  only lane 0 issues the five shared `atomicAdd`s per warp instead of per
  row. Host-sim uses the original per-thread path because the stub does not
  emulate SIMT ballot/shuffle; the real path is selected automatically under
  `nvcc` and is syntax-checked separately with `-DRSC_CUDA_STUB_WARP_STATS`.
- Masked/terminal observation kernels now use a warp-uniform `__any_sync`
  early exit when a whole warp has no active row, and masked stores iterate
  only the ballot's active rows via `__ffsll`/bit clearing. Unmasked main-obs
  writes hoist the null-mask branch out of the row loop and avoid any mask
  test/ballot. Arithmetic, section order, indexing and values are unchanged.
- Expected effect: removes one 13.6 MB/step D2D copy (~0.02 ms at L4 copy
  bandwidth), lowers atomic contention in finalize, and skips empty terminal
  warps/blocks when done rows are sparse. Total predicted engine contribution
  is small (<0.5% e2e) compared with the packed-obs and trainer changes; these
  are safe constant-factor wins, not the 2x source.

### 3. Trainer overlay patches under `docs/patches/`

The live overlay `E:\rl-bot\unlabeled` is another active worktree; it was
never modified here. Instead the following reviewed unified diffs are
produced for it (authored/validated against overlay HEAD `ffdf56c`):

- `nexto_packed_trainer.patch`: requests `nexto_packed`, consumes
  `obs["q"]`/`obs["kvp"]` directly (legacy fallback to `pack_kv` remains),
  updates rollout, snapshot actor, opponent, bootstrap, eval, tools and tests;
  includes the `profile_rollout.py` fix. Pure LF, applies on both LF and
  CRLF checkout copies.
- `trainer_terminal_bootstrap.patch`: critic-only `forward_value` compiled as
  `value_only`; fixed-capacity `K=4096` device top-k gather/forward/scatter for
  truncated seats with no per-step host sync and no unconditional
  `next_values.zero_()`. A device-side overflow counter is rolled up without
  per-step sync and logged once per update; uncovered overflow rows use the
  shifted post-reset approximation (possible on synchronized first-wave
  truncation, up to 2*N seats, so monitor `terminal_overflow`). Missing/
  empty terminal obs maps fall back safely. This is the biggest expected
  trainer-side gain.
- `trainer_snapshot_compile.patch`: compiles only the snapshot actor logits;
  Gumbel sampling stays eager in the baseline op/order to avoid compiled RNG
  drift, with packed-obs support and legacy fallback.
- `trainer_reward_prune.patch`: evaluates only reward terms with a nonzero
  stage weight (start stage 7/22 active), preserves zero-weight breakdown
  entries, refreshes caches on weight/version/stage changes, and fixes
  breakdown dtype for half-precision weights. It is finite-value equivalent,
  not bitwise-equivalent to summing zero terms: outplay total can differ by
  ~1.9e-6 absolute from reduction order, and zero-weight NaN/Inf terms are
  now ignored. Direct `.data` weight edits and replacing cached term entries
  have documented stale-cache limitations.
- `trainer_all_perf_combined.patch` (see `COMBINED_OVERLAY_APPLY.md`): combined
  patch resolving the shared-hunk conflicts between the nexto, terminal
  bootstrap and snapshot patches so all can be applied at once.

The live overlay advanced while these were being written (`ffdf56c` to
`2945785` at final validation). Read-only `git apply --check` passed for all
five patch files on live `2945785`. The four individual patches were
temp-copy tested on `ffdf56c`; the combined patch was rebuilt and revalidated
on a fresh `2945785` copy (`test_train_d3.py` 25 tests OK with 1 skip,
`test_rewards.py` 24 OK, `test_d3_bot.py` 14 OK, plus train-tools/reward-bonus
extras all OK, and `py_compile` on all 13 patched files). Re-check before
applying if the overlay has moved again.

Expected trainer gains from prior research (not measured here): removing the
per-step truncation host sync/full critic forward and pruning reward terms are
the main quality-preserving speedups; snapshot compile and packed obs add
bandwidth/launch savings. Validate on L4 with matched env-step and matched
wall-time A/B runs plus Elo/KL/value-EV gates.

## Local validation performed

- CUDA host/device syntax + host simulations
  (`python tools/check_rl_cuda_compile.py --source cuda/rl_kernel.cu
  --source cuda/rl_obs_kernel_opt.cu --host-sim`):
  **6/6 compile passes**, `rl kernel host simulation: 1508 checks, 0 failures`,
  `rl_obs_opt host simulation: 8681 checks, 0 failures` (3 profiles, 204
  terminal rows, 103 goal terminals), packed parity:
  `23 arenas, q_mismatches=0, kvp_mismatches=0`.
- Forced real warp-stats branch syntax check on `rl_kernel.cu`:
  `2/2 compile passes` with `-DRSC_CUDA_STUB_WARP_STATS`.
- C++ `tests/test_rl_obs_lower.cpp` compiled/run with clang++:
  `failures=0`, `nexto_packed_qkvp=bit_exact`.
- Python: `tests/test_rl_schema.py` 11 tests OK (1 extension skip),
  `tests/test_rl_trainer.py` 55 tests OK, `tests/test_rl_profile.py` 20 tests
  OK, `tests/test_bench_engine.py` 18 tests OK; `py_compile` on changed
  modules and benchmark/help.
- Overlay patches: `git apply --check` standalone on live overlay passed for
  all four; temp-copy apply/py_compile/CPU tests reported in
  `NEXTO_PACKED_TRAINER_PATCH.md` and `TRAINER_PERF_PATCHES.md`. The combined
  patch has its own temp-copy validation in `COMBINED_OVERLAY_APPLY.md`.

## Not validated locally / next steps on Colab

- No local `nvcc`/GPU exists. The real-CUDA warp paths (stats ballot/shuffle,
  `__any_sync` early exit, ballot active-row stores) were compile/syntax
  checked against the stubs but not executed on hardware; the host simulator
  executes the serial-equivalent fallback paths.
- Rebuild the extension on Colab (`pip install -e . --no-build-isolation`) and
  run parity tests again, including terminal obs on done rows, packed obs
  with appended `state`/`qm` outputs, `collect_final_obs` on/off, CUDA graph
  capture/replay, and `pop_stats()` exact counts.
- Benchmark before/after with `tools/bench_engine_squeeze.py` (documented in
  `tools/README_engine_bench.md`), then A/B the complete trainer with the
  combined overlay patch. Watch `terminal_overflow` in `runlog.log`; if
  nonzero on truncation waves, lower K or adjust the fallback before
  trusting learning curves. The target 2-3x still requires the larger
  architectural trainer changes from the reports; this branch supplies the
  safe engine/profile work and the first quality-preserving trainer patches.
- Combined-patch review note: rollout storage is expected to be freshly
  allocated by the trainer. Reusing the same storage buffer across a
  `collect_final_obs` True -> False transition is not supported and could
  retain stale `terminal_covered` flags; fresh buffers are unaffected.
