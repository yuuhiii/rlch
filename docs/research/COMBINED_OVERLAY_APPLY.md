# Combined trainer perf overlay patch

## Overlay base

- Live overlay target: `E:\rl-bot\unlabeled`, branch `main...origin/main`, clean
  working tree, `HEAD = 29457850d355ce0c7cccb49205698f5f8ee9ed0e` (`2945785`,
  `fix(train): snapshot the state before stepping for the powerslide bonus`).
  The live checkout was only read/copied or queried with read-only
  `git apply --check`; it was never modified.
- **Base moved during authoring:** the live overlay was at
  `ffdf56c73888e0708c1c8fa337f98f94cbc89dd6` when work started; it advanced by
  one commit to `2945785`, touching `tools/train_d3_1v1.py` (snapshot
  `cur_obs["state"].clone()` before `env.step`) and `tests/test_train_d3.py`
  (adds `InPlaceStateEnv`/`RecordingSlide`/`SlideStateTest`). The combined diff
  was rebuilt from the current on-disk tracked files at `2945785`, preserves
  that commit's `prev_state` clone and `SlideStateTest`, and all validation below
  was repeated on a fresh archive of `2945785`. An earlier interim build on
  `ffdf56c` also applied cleanly and passed `test_train_d3.py` 24 OK (1 skip)
  before the live tree moved.
- Authoring worktree: `E:\rl-bot\rocketsim_cuda\.worktrees\impl-overlay-combined`,
  branch `perf/overlay-combined` (base `ac8637d`). Only `docs/patches/` and
  `docs/research/` files are committed there.
- Patch: `docs/patches/trainer_all_perf_combined.patch` — pure LF (0 CR bytes,
  1,722 LF lines, 81,577 bytes), unified `git diff` with paths relative to the
  overlay root (`a/python/...`, `b/python/...`, `a/tools/...`, `a/tests/...`).
- Build method: `git -C E:\rl-bot\unlabeled archive HEAD --format=tar` extracted
  to unique sibling temp directories under `%TEMP%`, text normalized to LF,
  initialized as a throwaway git repo (`core.autocrlf=false`), committed as
  base. The four patches were merged in order: `nexto_packed_trainer.patch`
  (clean), then `trainer_terminal_bootstrap.patch` (`git apply --3way`, clean),
  then `trainer_snapshot_compile.patch` (`git apply --3way`, one conflict in
  `tools/train_d3_1v1.py` `SnapshotActor.act`, resolved), then
  `trainer_reward_prune.patch` (`git apply --3way`, clean). The rebased combined
  patch is the diff from the `2945785` base tree to the resolved tree,
  normalized to LF.

## Exact apply command

From the overlay repo root (or a copy/worktree of it) with LF working files:

```bash
git apply --check docs/patches/trainer_all_perf_combined.patch
git apply docs/patches/trainer_all_perf_combined.patch
```

From another directory, pointing at the committed patch:

```powershell
git -C E:\rl-bot\unlabeled apply --check E:\rl-bot\rocketsim_cuda\.worktrees\impl-overlay-combined\docs\patches\trainer_all_perf_combined.patch
git -C E:\rl-bot\unlabeled apply E:\rl-bot\rocketsim_cuda\.worktrees\impl-overlay-combined\docs\patches\trainer_all_perf_combined.patch
```

Fallback for a tree whose working files and blobs are genuinely CRLF with
`core.autocrlf=false` (so plain `git apply` cannot match LF patch context):

```bash
git apply --ignore-whitespace --check docs/patches/trainer_all_perf_combined.patch
git apply --ignore-whitespace docs/patches/trainer_all_perf_combined.patch
```

On LF working files, on a `core.autocrlf=true` checkout whose working files are
CRLF (index/blobs LF), and on the current live overlay's mixed working tree,
plain `git apply --check` succeeds; the fallback is not needed there.

## What it supersedes

`docs/patches/trainer_all_perf_combined.patch` includes **all four** reviewed
patches together and supersedes applying any of them individually:

- `docs/patches/nexto_packed_trainer.patch`
- `docs/patches/trainer_terminal_bootstrap.patch`
- `docs/patches/trainer_snapshot_compile.patch`
- `docs/patches/trainer_reward_prune.patch`

Do not apply any of the four on top of the combined patch. Their files are left
unchanged on the branch; each original patch still passes standalone read-only
`git -C E:\rl-bot\unlabeled apply --check` on current `2945785` (all exit 0).
The combined patch touches the same 13 files:

`python/d3_dribble_profile.py`, `python/nexto_opponent.py`,
`python/rewards/stack.py`, `python/rl_arch.py`, `tests/test_d3_bot.py`,
`tests/test_rewards.py`, `tests/test_train_d3.py`, `tools/check_goals.py`,
`tools/check_obs_parity.py`, `tools/check_reward_state.py`,
`tools/profile_rollout.py`, `tools/profile_train.py`, `tools/train_d3_1v1.py`.

## Semantic merge decisions (no unresolved conflict left)

1. **`SnapshotActor.act` (textual conflict, `tools/train_d3_1v1.py`):** combined
   version accepts both native packed `kvp [B,242]` and legacy full
   `kv [B,37,24]`. When the model exposes `actor_logits`, it runs the cached
   compiled actor-logits-only function (or eager `actor_logits` when
   `compile=False`) and then performs Gumbel sampling eagerly in the baseline
   op/order inside the same autocast context. Native packed input goes straight
   into `{"q","kvp"}` without `pack_kv`; legacy full input is packed only for the
   logits path. Models without `actor_logits` (mocks/older callers) keep the
   `model.act_and_value` fallback, passing `{"q","kvp"}` for packed input or
   `{"q","kv"}` for legacy input, matching the nexto-patch behavior.
2. **Terminal bootstrap on packed obs and appended outputs:** `_has_terminal_obs`
   accepts `q` plus either `kv` or `kvp` (non-None). The fixed-capacity fast
   gather selects at most `K = min(4096, 2*N)` rows, takes only `q` and either
   native `kvp` directly (no `pack_kv`, no full `kv` requirement) or legacy full
   `kv` gathered to `K` rows and then packed; `term_obs` contains only `q`/`kvp`
   so appended `state`/`qm_raw` outputs are ignored. `_rounded_packed_seat_obs`
   rounds native `kvp` directly or legacy `kv` via `pack_kv`, and the legacy
   fallback path also works with packed obs.
3. **Nexto packed features preserved:** `--obs-profile {auto,nexto_packed,nexto}`
   and `resolve_obs_profile` (`auto` prefers real `nexto_packed` when schema
   provides it, else legacy), `_obs_kvp` / `_packed_seat_obs` / `_seat_obs`,
   packed-direct rollout copy, snapshot/opponent/eval paths, profiling/parity
   tools and the packed tests are all included unchanged in substance.
4. **Reward stack pruning preserved:** active-only term evaluation, cached eager
   and compiled closures per active mask, live weight/stage/term-entry refresh,
   zero-weight breakdown zeros with original labels and dtype-safe means,
   all-zero short-circuit, and API compatibility from `trainer_reward_prune.patch`.
5. **Tests updated to work together:** `tests/test_train_d3.py`'s A/B tests now
   run both native packed and legacy-`kv` fixtures; terminal reference values
   depend on `kvp` too (catching a dropped/wrong terminal gather), overflow and
   missing-`q`/`kv`/`kvp`/`None` cases are covered in both layouts, appended
   `state`/`qm_raw` outputs are covered, and `SnapshotActorTest` checks both full
   and packed inputs (including no `pack_kv` on native packed). Existing nexto
   tests for `obs_for`/`FakeEnv` legacy fallback, `pack_kv` identity, and the
   live `SlideStateTest` in-place-state regression were kept.
6. **Moved live commit preserved:** `prev_state = cur_obs["state"].clone()` in
   `collect_rollout_fast` and the `InPlaceStateEnv`/`SlideStateTest` regression
   test from `2945785` remain in the patched tree and pass.

## Validation performed locally (Windows, CPU only)

Python 3.11.9, `torch 2.15.0+cpu`, no CUDA (`torch.cuda.is_available()` False),
git 2.45.1. All apply/compile/test checks below were run on fresh extracts of
the current live archive at `2945785`.

### Apply checks

| Target | Command | Result |
|---|---|---|
| Fresh LF copy of live overlay archive (`2945785`), `core.autocrlf=false` | `git apply --check` then `git apply` | both exit **0**; `git status` shows 13 modified files |
| `core.autocrlf=true` checkout with CRLF working files (index/blobs LF; verified `rl_arch.py` had 394 CRLF, 0 lone LF) | plain `git apply --check` then `git apply` | both exit **0**; 13 modified files |
| True CRLF-blob repo (`core.autocrlf=false`, archive converted to CRLF before committing; blob/worktree CRLF) | plain `git apply --check` | exit **1** (`error: patch failed: python/d3_dribble_profile.py:2`, does not apply) |
| Same CRLF-blob repo | `git apply --ignore-whitespace --check`, then `--ignore-whitespace` apply | both exit **0**; 13 modified files |
| Live `E:\rl-bot\unlabeled` at `2945785` (read-only, clean) | `git apply --check` combined patch | exit **0** |
| Live `E:\rl-bot\unlabeled` at `2945785` (read-only) | `git apply --check` each of the 4 original patches on its own | all exit **0** |

### Compile

On the validated fresh LF copy after applying the combined patch:

```
python -m py_compile <all 13 patched .py files>
```

exit **0**. (Also exit 0 on the authoring temp copy.)

### CPU overlay tests

The overlay archive does not contain the engine `python/rl_*.py` modules. In
the temp validation copy only, the four modules from the research worktree
`E:\rl-bot\rocketsim_cuda\.worktrees\research\python\` were copied in:
`rl_profile.py`, `rl_profile_schedule.py`, `rl_schema.py`, `rl_trainer.py`.
They are not part of the patch and were not committed to the overlay. The
research schema reports real `nexto_packed` available
(`make_obs_profile("nexto_packed")` returns `q`, `kvp` outputs).

| Test file | Result |
|---|---|
| `python tests/test_train_d3.py` | **Ran 25 tests — OK (skipped=1)**; includes the moved-live `SlideStateTest` passing; the skip is `test_packed_branch_appends_state_on_packed_spec` because the real `nexto_packed` schema is present (the other packed profile-selection tests exercise the real schema) |
| `python tests/test_rewards.py` | **Ran 24 tests — OK** (StackTest 17, LibraryTest 5, StateSpecTest 2 including real packed `with_state_output`) |
| `python tests/test_d3_bot.py` | **Ran 14 tests — OK** |
| Extra: `python tests/test_train_tools.py` | Ran 10 tests — OK |
| Extra: `python tests/test_action_smoothness.py` | Ran 2 tests — OK |
| Extra: `python tests/test_powerslide_bonus.py` (`PYTHONPATH=.`) | Ran 4 tests — OK |
| Extra: `python tests/test_qm_opponent.py` | Ran 3 tests — OK (skipped=1) |

Not run locally: any CUDA/GPU code or CUDA extension (the overlay is the pure
Python `rlch` side anyway), TorchInductor GPU graph compile/replay for
`SnapshotActor` or `CompiledPolicy`, `--cudagraphs` PPO loss, real StrikerNet
GPU rollout timing, `nsys`, or L4 end-to-end A/B. `tests/test_train_d3.py` does
run `torch.compile(net.actor_logits, dynamic=False, backend="eager")` parity
and eager SnapshotActor RNG-state parity; no Inductor speedup is claimed.

## Caveats and remaining risk

- **No GPU/Inductor/L4 validation:** correctness on GPU, actual TorchInductor
  compiled graph behavior (including compiled `actor_logits` numeric parity vs
  eager), memory traffic savings, and the expected speedup must be measured on
  Colab/L4 per `docs/research/TRAINER_PERF_PATCHES.md` and
  `docs/research/NEXTO_PACKED_TRAINER_PATCH.md`. The research expectations are
  not measured here.
- **Schema requirement for packed mode:** `nexto_packed` requires the engine /
  `rl_schema` build providing `make_obs_profile("nexto_packed")`;
  `obs_profile="auto"` falls back to legacy `nexto` when that raises `ValueError`.
  The live `unlabeled` repo has no engine `python/rl_*` files; validation used
  the research worktree copies and did not test engine lowering/CUDA graph
  behavior of the packed profile or appended `state`/`qm_raw` sections. Legacy
  `nexto` / full-`kv` paths remain supported throughout.
- **Terminal bootstrap overflow approximation:** cap `K = 4096` rows per step.
  If a step truncates more than `K` seat-rows (e.g. synchronized truncation at
  default `N=32768`), only `K` selected truncated rows receive exact
  `V(terminal_obs)`; the remaining overflow rows are left uncovered and
  bootstrap from the shifted post-reset next-step value (`shifted`, or `v_last`
  on the last step). Which truncated rows are covered under equal scores comes
  from `torch.topk(..., sorted=False)` and is arbitrary; covered rows are exact.
  The device-side int64 counter `terminal_overflow` is zeroed per
  `collect_rollout_fast`, accumulates `truncated_seats - covered_truncated_seats`
  on device without per-step host sync, and is read once per update at the
  existing post-rollout sync boundary; nonzero prints
  `[terminal-bootstrap] ... overflow_seats=...` and records
  `terminal_overflow` in the `train` runlog row. Missing/`None`/partial
  terminal obs, or `collect_final_obs=False`, leave coverage false and the
  counter at 0 and fall back to shifted values; models without
  `value_only`/`forward_value` use the legacy host-sync `model.value` fallback
  (not used by real `StrikerNet`/`CompiledPolicy`).
- **Compiled snapshot sampling:** only `actor_logits` is compiled; Gumbel
  sampling runs eagerly with the baseline op/order and RNG state (tested with
  eager compiled fallback and eager `SnapshotActor`). Compiled logits are
  expected to match eager within Inductor numeric tolerance, not necessarily
  bitwise; action draws then match for the same logits/seed. Models lacking
  `actor_logits` fall back to `model.act_and_value`.
- **Reward pruning parity/caching:** for finite-valued terms, active-only
  totals and per-term means match the old full evaluation up to floating-point
  reduction order (research example: ~1.9e-6 absolute on an `outplay` total);
  zero-weight terms are no longer evaluated, so a zero-weight term that would
  produce NaN/Inf no longer leaks into returns (intentional exact-zero change).
  Cache invalidation covers active mask, term object identities/entry
  replacement, and weights id/version (including stage updates and in-place
  `weights[i] = ...`); in-place mutation of a cached `Term`'s own fields/ops or
  `.data` weight bypass is not detected and requires rebuilding the term/stack.
  All-zero weights short-circuit to zero totals/means; fp16/bf16 weights keep
  dtype-safe breakdown means. Real GPU `RewardStack.compile()` graph execution
  was not run here.
