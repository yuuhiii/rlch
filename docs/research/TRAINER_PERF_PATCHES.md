# Trainer performance patches (overlay `unlabeled`)

Current validation base: clean overlay `E:\rl-bot\unlabeled` at
`HEAD = 813adab4a8e0f9d46f1476c63de4cd53742a1f41`. The patches are LF-ending unified diffs
rooted at the overlay repository root
(the `rlch` checkout root after copying the overlay tree over it).

| patch | files | summary |
|---|---|---|
| `docs/patches/trainer_terminal_bootstrap.patch` | `python/rl_arch.py`, `tools/train_d3_1v1.py`, `tests/test_train_d3.py` | Critic-only packed `StrikerNet.forward_value`; zero-host-sync fixed-capacity terminal-observation gather in `collect_rollout_fast`. |
| `docs/patches/trainer_snapshot_compile.patch` | `python/rl_arch.py`, `tools/train_d3_1v1.py`, `tests/test_train_d3.py` | `StrikerNet.actor_logits` / `act_only`; compiled static packed actor-only Gumbel path for `SnapshotActor`, cached per pool snapshot. |
| `docs/patches/trainer_reward_prune.patch` | `python/rewards/stack.py`, `tests/test_rewards.py` | Host-side active mask: evaluate only non-zero-weight terms per stage; keep full-K breakdown semantics. |

Apply order for this series is **A -> B -> C** (A and B both edit `tools/train_d3_1v1.py` and
`python/rl_arch.py`; C only touches `stack.py` and `tests/test_rewards.py` and can also be
applied independently). B is rebased onto the clean live files and applies directly to the
base overlay as a standalone diff as well as after A; A and B also apply in the reverse order
(B -> A -> C was checked). From the overlay root:

```bash
git apply --check docs/patches/trainer_terminal_bootstrap.patch
git apply         docs/patches/trainer_terminal_bootstrap.patch
git apply --check docs/patches/trainer_snapshot_compile.patch
git apply         docs/patches/trainer_snapshot_compile.patch
git apply --check docs/patches/trainer_reward_prune.patch
git apply         docs/patches/trainer_reward_prune.patch
```

`patch -p1` is equivalent where GNU patch is available (it is not installed on the Windows
authoring host; validation used `git apply --check`, then `git apply`, on fresh temp copies
with the overlay's `core.autocrlf=true`, and LF patch files).

## A. Terminal bootstrap / per-step sync fix (largest win)

Problem in the old `collect_rollout_fast`:

```python
buf.next_values[t].zero_()
if env.collect_final_obs and bool(out.truncated.any()):
    with autocast(...):
        v_term = model.value(_seat_obs(env.terminal_obs)).reshape(n, 2)
    buf.next_values[t].copy_(v_term)
```

Every step paid a device-to-host sync (`bool(out.truncated.any())`) and, whenever any row in
the whole batch truncated, a full actor+critic-style value forward over all `N*2` rows.

Patch A changes:

- `StrikerNet.forward_value(obs)` is an explicit critic-only forward (shared encoder when
  `critic_d_model == 0`, separate critic encoder/fuse when `critic_d_model > 0`, critic blocks
  and critic head only; never runs actor blocks/heads). It accepts both full `{q, kv}` and
  packed `{q, kvp}` observations. Existing `value()` semantics are unchanged.
- `CompiledPolicy.value_only = torch.compile(model.forward_value)` (also exposed as
  `forward_value`) is used for terminal and end-of-rollout bootstraps. The old compiled
  `value` remains for compatibility/eval callers.
- `RolloutStorage.terminal_covered` is a small bool scratch buffer `[T, N, 2]` (not saved in
  checkpoints).
- Each rollout step, when `collect_final_obs` is true and a fast value method exists:
  - no `.item()`, no `bool(tensor)`, no `tensor.any()` host sync;
  - `scores = out.truncated` expanded to `[N*2]` and cast to float; if the fixed cap
    `TERMINAL_BOOTSTRAP_CAP = 4096` covers all rows it selects `arange(N*2)`, otherwise
    `torch.topk(scores, K, largest=True, sorted=False)` returns fixed-shape indices `[K]`
    (`K = min(4096, N*2)`). Selecting the largest float 0/1 values picks truncated rows first.
  - gathers only those `K` rows of `env.terminal_obs["q"]` and `["kv"]`, packs KV with
    `pack_kv`, casts to float, runs the critic-only value forward under the same autocast
    context on the fixed `[K, ...]` shape, and `index_copy_`s the values into
    `buf.next_values[t]` for the selected rows; `terminal_covered[t]` is marked with the
    selected rows' scores (so only selected **truncated** rows are covered).
  - no unconditional `buf.next_values[t].zero_()` in the fast path: only covered rows are
    read at the final shifted combine, so garbage in unselected rows is ignored.
- After the loop, `v_last` uses the critic-only packed rounded-observation path
  (`_rounded_packed_seat_obs`: fp16 round of packed KV, matching the old fp16-rounded
  storage semantics without casting the full 37x24 KV tensor) when the fast method exists.
  The final combine is `where(truncated & terminal_covered, next_values, shifted)`.
- **Overflow semantics:** if more than `K` seats truncate in one step (practically
  impossible at the default N; expected truncated rows/step is far below 4096), only `K`
  truncated seats get `V(terminal_obs)` and are covered; every other truncated seat is
  uncovered and therefore takes the **post-reset next-step value** (`shifted[t]`, which for
  the last step is `v_last`) instead of the terminal-observation value. This is explicit and
  device-only, never uninitialized memory; it is the documented best-effort fallback, not a
  silent garbage path.
- `collect_final_obs=False` or a missing/`None` `terminal_obs`: no gather runs; coverage is
  left false; all rows bootstrap from the next-step shifted value (no crash, no sync).
- **Fallback for models without a fast method (e.g. CPU tests' `FakeModel`):** the legacy
  `.value()` path is kept with its original `zero_()` / `bool(any())` behavior and marks
  coverage for all rows when it writes terminal values. It is never used by the real
  `StrikerNet`/`CompiledPolicy` hot path.

Expected L4 e2e gain from the research: **+4-10%** (central ~5%; T4 +5-12%, A100 +5-15%).
This is the biggest quality-preserving rollout waste (R1 in `GPU_THROUGHPUT_RESEARCH.md`,
section 5.1 of `trainer-profile.md`).

## B. Snapshot opponent compiled actor-only path

Old `SnapshotActor.act` called the raw eager model's `act_and_value({"q": q.float(), "kv":
kv.float()})[0]` under autocast: actor + critic + full KV unpacking + eager launches on the
pool's 20% of arenas (~6,554 rows/step).

Patch B changes:

- `StrikerNet.actor_logits(obs)` computes the actor trunk/head only (feature unpacking,
  shared core/pad encoder, fuse, actor blocks, norm, head) with no critic blocks/head.
- `StrikerNet.act_only(obs, deterministic=False)` computes `log_softmax` from those logits
  and samples exactly like `act_and_value`: deterministic argmax, or the same Gumbel-max
  (`rand_like(log_softmax)` + `log(-log(u))`) so the RNG consumption, shape, dtype and
  sampled actions match the old full forward for the same input/seed.
- `SnapshotActor(..., compile=True)` pre-packs `{"q": q.float(), "kvp": pack_kv(kv).float()}`
  and calls `torch.compile(model.act_only, dynamic=False)` when the model exposes
  `act_only`; if `compile=False` it still uses packed eager actor-only `act_only`; if the
  model has no `act_only` (mocks/older callers) it falls back to the original
  `model.act_and_value({"q": q.float(), "kv": kv.float()})[0]` code path unchanged.
- The trainer passes `compile=args.compile` and caches one `SnapshotActor` per live pool
  model in `snap_actors` (pruning entries no longer in the pool or current opponent), so
  static-shape compilation is amortized per snapshot instead of once per update.
- Packed KV uses the existing `pack_kv`/`kvp` mapping and is bit-identical to the old
  `kv` unpack for the fields StrikerNet reads; no new engine profile or obs-spec change is
  required. Keep this patch independent of any `nexto_packed` obs patch: both only share
  the already-existing packed `kvp`/`pack_kv` representation; a new emitted obs profile can
  be layered separately.

Expected L4 e2e gain from the research: **+4-10%** (R2; conservative profiler-only estimate
for this piece alone is lower, +0.3-1.2%, because the research's R2 row also values the
packed/compiled reduction of opponent overhead). Combined with A and C the research's
stage-1 estimate is **~+8-18% e2e** on L4 (plus larger on A100/T4 for the rollout fixes).

## C. Reward stack zero-weight pruning (exact)

Old `RewardStack` evaluated all 21 TOML terms every step through `raw_values` and only then
multiplied by `weights`; at the start stage only 7 terms have non-zero weight (and 12-15 in
later stages).

Patch C changes `python/rewards/stack.py`:

- Host-side `_host_weights`, `active_mask` (tuple bool, one per label) and `_active_idx` are
  initialized from term config and refreshed whenever `(id(weights), weights._version)`
  changes. This covers `set_stage` updates and any live in-place weight edits (including
  direct `stack.weights[i] = ...`), with the tensor-to-host read only on an actual weight
  version change, never per step in steady state. `set_stage` keeps its return semantics
  (`True` for a known stage, `False` unknown) and updates the GPU tensor as before.
- Per active-mask closures are cached: eager and compiled (`torch.compile(fn, dynamic=False)`
  when `compile()` was called), so switching stages compiles only a new mask and reuses the
  same mask's graph. Warm paths evaluate `[t.value(ctx) for t in active_terms]` only; zero
  weight terms are not called at all, not even their op chains/potential swaps.
- Weighted total = `stack(active values) * weights.index_select(0, active_index)` summed
  over only active terms. The per-term mean row for the breakdown is computed per active
  term exactly as before (`weighted.mean(dim=(1, 2))`) and copied into a zero `[K]` vector at
  the active indices, so breakdown labels are all `self.labels` in original order and
  zero-weight terms contribute exactly `0.0`. All-zero weights / zero-term stacks
  short-circuit to zero rewards and zero means without evaluating any term.
- Existing API is retained: `weights` tensor, `terms`, `labels`, `stages`, `raw_values(ctx)`
  (still all-term unweighted `[K,N,2]`), `set_stage`, `step`, `__call__`, `compile`,
  `pop_breakdown`; `_step_eager` remains as the full-coverage eager reference. No new deps.

Expected L4 e2e gain from the research: **+1-3%** for pruning (R6; trainer-profiler's
prune-only estimate +0.7-1.4% of e2e), only when `--rewards` is used.

## D. Optional PPO graphed-input recopy fix (not included)

Not shipped in this branch (time-boxed out to keep A/B/C clean). Follow-up for
`--cudagraphs`: hoist the per-minibatch `idx` gathers/casts of `q`, `kvp`, `actions`,
`logp`, `adv`, `ret` outside the `torch.compile`/CUDA-graph region into eager code, and
compile only a static core taking minibatch-sized tensors (`~18 MB` fp16 gathered inputs
instead of rewriting the whole-update buffers `q+kvp+... ~1.2 GB` per replay/minibatch;
about 305 GB/update avoided). Keep the non-graphed default path byte-identical and keep the
old `ppo_minibatch_loss` signature as a gather+core wrapper. Research expectation (S1):
**+1-3% vs graph-off on L4** (T4 +0.5-2%, A100 +3-11%); the measured broken path was
0.63 vs 1.05 M/s e2e, so fixing it is ~+67% relative to that broken setting. Validate with
an eager-vs-graphed loss parity unit test and an L4 `--cudagraphs` A/B before enabling it.

## Engine / profile requirements

- No new engine build, CUDA extension API, reward config flag, or obs-spec key is required
  for A/B/C. They work with the existing `nexto` profile and default `d3` training profile
  (with `collect_final_obs=True`, which `build_d3_profile` already sets). `nexto_packed` is
  optional and independent: these patches do not modify `pack_kv`, `_unpack_obs`,
  `_features`, or `_packed_seat_obs`; if a separate `nexto_packed` obs patch changes the
  emitted `cur_obs`/`terminal_obs` keys from `{q, kv}` to a packed representation, adapt
  the two `t_obs["kv"]`/`cur_obs["kv"]` accesses at that integration boundary.
- No default hyperparameters changed (`--cudagraphs` default stays off; epochs, batch,
  model widths, rewards config unchanged).

## Validation done locally (CPU only) and what remains for Colab

Local host: Windows, Python 3.11.9, `torch 2.15.0+cpu`, no CUDA. Validation was performed by
copying the current pristine overlay (`813adab`) to temp directories inside the worktree,
initializing each as a throwaway git repo (with `core.autocrlf=true`, matching the overlay),
then running `git apply --check` and `git apply` for:

- standalone B on the clean overlay (passed);
- the full series in order A -> B -> C (all three passed);
- reverse A/B order B -> A -> C (all three passed).

On the patched copies:

- `python -m py_compile tools/train_d3_1v1.py python/rl_arch.py python/rewards/stack.py
  tests/test_train_d3.py tests/test_rewards.py` -> exit 0.
- `python tests/test_train_d3.py` -> **12 tests OK** (all existing rollout/goal/mask/flag
  tests plus: fast critic-only parity vs reference, overflow fixed-K fallback, collect_final
  false/missing-terminal shifted fallback, actor-only vs act_and_value same-RNG and
  deterministic parity, packed actor-only path avoids full forward, fallback when
  `act_only` absent, `forward_value` vs `value` for shared and split critic).
- Standalone B copy: `python tests/test_train_d3.py` -> **8 tests OK** (5 existing tests plus
  the 3 snapshot-actor tests).
- `python tests/test_rewards.py -k StackTest -k LibraryTest` -> **20 tests OK** (existing
  reward library/stack tests plus: pruned vs old full evaluation parity across stage
  settings and breakdown labels, zero-weight term not evaluated / live `weights` tensor and
  stage edits, all-zero weight short-circuit). `StateSpecTest` is excluded locally only
  because the overlay lacks the `rlch` `python.rl_schema` module (a local import stub was
  used for the missing `rl_trainer`/`rl_profile`/`rl_profile_schedule`/`rl_schema` modules
  to make these CPU tests importable; the stubs are not part of the patches or branch).
- Not run locally: any CUDA/GPU code, `torch.compile`/Inductor/SnapshotActor compiled graph
  replay, `RewardStack.compile()` GPU graphs, real `StrikerNet` rollout timing, `nsys`, and
  L4 e2e. No GPU pass is claimed.

### Colab validation / A-B gates before trusting the speedup

1. **Correctness first:** run the CPU tests above in the rlch checkout (with real
   `rlch` modules, no stubs) and additionally a CUDA forced-truncation rollout where a
   controlled subset of rows truncates (including >K overflow in a tiny debug batch) and
   assert `buf.next_values` equals the old three-forward reference for covered rows and
   `shifted` for overflow rows; check `torch.equal`/tight `assert_close` for reward totals
   and breakdown against the old full evaluation across every stage transition. Profile
   one update with `torch.profiler`/nsys: steady rollout has no D2H sync/`.any()`/`.item()`
   and no full `N*2` value-only forward; expects one `[K=4096]` critic forward per step and
   snapshot actor launches from the compiled graph. Check overflow is zero in normal runs.
2. **Throughput A/B (matched settings, same seed/config):** run baseline (current overlay)
   vs patched for at least 100-200 updates (or 3-5 minutes steady-state after compile/eval
   warmup) on L4 with identical `--count`, `--rollout-steps`, epochs, minibatch, rewards
   config, opponent mix, and eval schedule. Report **agent steps/s and wall-clock** at
   matched environment steps, and separately at matched wall time; exclude/annotate eval
   and checkpoint save wall time, and confirm `roll_sps`/`e2e_sps` gains are within the
   expected ~+8-18% band (do not compare only the first update, which pays compile). Run a
   second matched-wall-time pair if the first is within noise.
3. **Learning quality gates:** compare eval Elo/win-rate vs previous snapshot, vs Nexto/QM,
   and vs pool at matched total agent steps (and matched wall time); monitor KL
   (`approx_kl` / new-vs-old logp), entropy, value explained variance / vf loss, reward
   terms breakdown and live goal shares. Require no systematic KL/entropy/value-EV
   regression beyond run-to-run variance, and no meaningful ELR/Elo drop at matched steps
   before enabling the patches by default. For C, matching reward totals and breakdown per
   step is the primary gate; for A, terminal bootstrap parity on forced truncation is the
   primary gate; for B, action equality on the same seed/RNG state plus opponent strength
   sanity (snapshot win rates) is the primary gate.
