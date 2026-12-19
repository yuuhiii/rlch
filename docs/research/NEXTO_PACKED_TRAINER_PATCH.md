# Nexto packed trainer integration patch

Unified overlay patch: [`docs/patches/nexto_packed_trainer.patch`](../patches/nexto_packed_trainer.patch).
Branch `perf/trainer-nexto-patch` (base `6d5fb05`), final overlay base `e91c4c6` (see below).

The engine's native `nexto_packed` observation profile emits only:

- `obs["q"]`: `float32 [N, 2, 32]`
- `obs["kvp"]`: `float32 [N, 2, 242]` (bit-exact `pack_kv(old obs["kv"])`: 3 full
  car/ball tokens of 24 floats + 34 pad tokens carrying only fields
  `[5, 6, 7, 20, 21]`)

The patch makes the D3 trainer request that profile by default, copies `kvp`
directly into the fp16 rollout buffer, and feeds packed obs directly to
`StrikerNet` (which already accepted `{"q", "kvp"}`). No full `kv` is requested
from the engine or packed in Python on the native path. Legacy `"nexto"` remains
a working explicit fallback.

## Overlay base and snapshots

`E:\rl-bot\unlabeled` was only ever read/copied, never modified.

- Final patch base: clean working tree at HEAD
  `e91c4c6f6f6e2c33d4495724209f0d9011a8a5dc` (`e91c4c6`, branch
  `main...origin/main`, action-change penalty commit). `git status --porcelain`
  was empty when this revision was generated/rechecked. The patch was
  regenerated in a temp copy of that raw tree (`core.autocrlf=false`) so hunk
  line numbers/context match this HEAD.
- Earlier in the task the overlay was clean at `82aa16d`; while work was in
  progress the other agent advanced it through `10a0912` (reward tweaks) to
  `e91c4c6` (action-smoothness work). Those are external overlay commits, not
  part of this patch; they are simply present in the base the patch now targets.
- The overlay working tree has mixed line endings (`python/rl_arch.py`,
  `python/d3_dribble_profile.py`, `python/nexto_opponent.py` are CRLF;
  `tools/train_d3_1v1.py`, `tools/profile_rollout.py`, etc. are LF). The
  delivered patch is **LF-normalized** (no CR bytes) so one file applies to
  both LF-normalized trees (Colab/Linux) and raw CRLF Windows working trees.
  `docs/patches/.gitattributes` marks `*.patch -text` so Git stores these LF
  bytes unmodified despite the repo's `* text=auto eol=lf`.

## What the patch changes (12 overlay files)

| File | Change |
|---|---|
| `python/d3_dribble_profile.py` | Adds `OBS_PROFILE_CHOICES = ("auto", "nexto_packed", "nexto")` and `resolve_obs_profile()`. `build_d3_profile(..., obs_profile="auto")` resolves `auto` to `nexto_packed` when `make_obs_profile("nexto_packed")` exists, else legacy `nexto`. Packed builds call `with_state_output(make_obs_profile("nexto_packed"))` / `obs_transform(...)` on the packed spec and store it as an explicit validated `custom` `obs_spec`. Legacy `nexto` profile output is unchanged. |
| `tools/train_d3_1v1.py` | New `--obs-profile {auto,nexto_packed,nexto}` (default `auto`) passed to both training and eval profile builders. `_obs_kvp(obs)` returns native `obs["kvp"]` directly or falls back to `pack_kv(obs["kv"])` for legacy obs. `collect_rollout_fast` copies `buf.kvp[t].copy_(cur_kvp)` (no Python pack on native), and opponent calls read native `kvp` slices. `_seat_obs` accepts packed `kvp` or legacy full `kv` for terminal/bootstrap/eval. `SnapshotActor` accepts packed `[B,242]` or full `[B,37,24]`. `_extract_nexto_kinematics` reads the ball token from the packed layout (offsets `48:72`) or full layout. Eval builds `{"q", "kvp"}` seat/opponent views from packed obs. Rollout storage stays fp16 `q` + `kvp`; `_packed_seat_obs(buf.q[t], buf.kvp[t])` is unchanged. |
| `python/rl_arch.py` | Keeps `pack_kv` unchanged. Adds `unpack_kv(kvp)` (`[...,242] -> [...,37,24]`) for consumers that truly need Nexto's full 37x24 layout. `StrikerNet` already accepts both `{"q","kvp"}` and `{"q","kv"}`; unchanged. |
| `python/nexto_opponent.py` | `logits/act` accept packed `[B,242]` and unpack it for the TorchScript actor (full `[B,37,24]` still accepted). `act_and_value`/new `act_obs` accept either packed or legacy obs. |
| `tools/profile_train.py` | Rollout timer copy uses `td._obs_kvp(cur)` instead of `td.pack_kv(cur["kv"])`. |
| `tools/profile_rollout.py` | Fixes packed-default crash: `_copy_rollout_obs(buf, t, obs)` copies `obs["q"]` and `buf.kvp[t].copy_(td._obs_kvp(obs))`; policy forward uses `td._packed_seat_obs(buf.q[0], buf.kvp[0])` (native obs bytes copied directly as fp16). `_packed_train_batch` / `profile_train_step` feed synthetic packed `{"q","kvp"}` minibatches instead of full `kv`. |
| `tools/check_reward_state.py` | State-augmented vs plain parity compares `q` with `kvp` when packed (or `kv` on legacy). |
| `tools/check_obs_parity.py` | Pins the legacy `nexto` profile since this checker compares full `kv [37,24]` against the CPU mirror. |
| `tools/check_goals.py` | Uses `obs["kvp"]` when present (passes it to `NextoOpponent.act`, which accepts packed or full). |
| `tests/test_train_d3.py` | Fake env emits native `{"q","kvp"}` only by default; legacy `{"q","kv"}` variants prove fallback parity. New tests cover fp16 buffer contents, `_obs_kvp` native identity/legacy pack, `_seat_obs` both layouts, packed/full kinematics equality, `SnapshotActor` both inputs, `NextoOpponent` packed unpack, `profile_rollout._copy_rollout_obs` native/legacy and `_packed_train_batch` through `StrikerNet`, `--obs-profile` parsing, packed/legacy profile selection, and state appended to the packed spec (base-schema stub when `nexto_packed` is absent). |
| `tests/test_d3_bot.py` | Adds `unpack_kv(pack_kv(kv)) == kv` and `pack_kv(unpack_kv(kvp)) == kvp` on the Nexto schema. Existing full-`kv` StrikerNet/RLBot tests are unchanged. |
| `tests/test_rewards.py` | Adds a `with_state_output(make_obs_profile("nexto_packed"))` validation test, skipped cleanly when the current schema build lacks the profile. Existing legacy `nexto` state test is unchanged. |

## Expected traffic savings

Per rollout step at the default `N = 32768` arenas, 2 seats:

| Item | Old `nexto` | New `nexto_packed` | Notes |
|---|---:|---:|---|
| Engine obs output `kv` (2x37x24 fp32) | 232.78 MB written | — | removed output |
| Engine obs output `kvp` (2x242 fp32) | — | 63.44 MB written | **169.35 MB/step** less obs write (161.5 MiB) |
| Python `pack_kv(kv)` | 63.44 MB logical packed result (242 floats/seat) | none | `pack_kv` only gathers those fields into the packed result; it is **not** a literal 232.8 MB logical read. The pad field gathers are strided and may pull extra cache lines. |
| Python `pack_kv` temp output | 63.44 MB fp32 allocation + write, then read by `.copy_` | none | removes one Python-op/`torch.cat` kernel, ~63 MB temp write + ~63 MB temp read, and the allocation; native `.copy_` reads the 63.44 MB `kvp` view directly |
| Nexto opponent unpack (new) | none | ~11.64 MB/step temp allocation at `--nexto-frac 0.1` | only Nexto-driven arenas (3277 of 32768) unpack to full `[37,24]` fp32 for TorchScript; learner obs copies, eval learner, and SnapshotActor/self-play pool feed packed `kvp` directly and never unpack |

Headline engine saving: obs write drops from 232.78 MB to 63.44 MB per step, saving
**169.35 MB/step** (about 10.8 GB per 64-step update). The extra Python-side
saving is one `pack_kv` `cat` kernel plus roughly 63 MB temporary write, 63 MB
temporary read, and the temp allocation per step — not a literal 232.8 MB read.
`q`, action/logp/value/reward buffers, fp16 rollout storage layout, PPO math,
and evaluation behavior are unchanged. The new `NextoOpponent` full-kv unpack
costs ~11.6 MB/step transient allocation with `--nexto --nexto-frac 0.1`; keep
it in mind when comparing runs with a live Nexto opponent. A **+1.5–4% e2e
speedup is plausible but unbenchmarked**; measure both profiles directly.

## Applying

From the overlay/repo root (`E:\rl-bot\unlabeled` when applying locally):

```powershell
git -C E:\rl-bot\unlabeled apply --check `
    E:\rl-bot\rocketsim_cuda\.worktrees\impl-trainer-patch\docs\patches\nexto_packed_trainer.patch
git -C E:\rl-bot\unlabeled apply `
    E:\rl-bot\rocketsim_cuda\.worktrees\impl-trainer-patch\docs\patches\nexto_packed_trainer.patch
```

On Colab/bash from the rocketry overlay root:

```bash
git apply --check /path/to/nexto_packed_trainer.patch
git apply /path/to/nexto_packed_trainer.patch
# or: patch -p1 < /path/to/nexto_packed_trainer.patch
```

The patch includes only overlay paths (`python/...`, `tools/...`, `tests/...`).
It contains **no** C++/CUDA, `python/rl_schema.py`, `python/rl_profile.py`,
`python/rl_trainer.py`, or `python/rl_arch.py` StrikerNet-layout changes: the
engine/schema contribution from the packed-engine branch must be merged first
so `make_obs_profile("nexto_packed")` exists. The patch file itself is LF-only;
`docs/patches/.gitattributes` (`*.patch -text`) prevents Git EOL conversion
from rewriting it.

## Validation

### Performed locally (Windows, CPU-only, outside `unlabeled`)

All work was done in copies under `.cache/nexto_packed_patch_r2/` inside this
worktree:

1. Copied the raw clean overlay tree (`e91c4c6`) to a temp git repo with
   `core.autocrlf=false`, applied the earlier revision, added the
   `profile_rollout.py` fix/tests, and generated `git diff`. Normalized the
   generated diff bytes (`CRLF -> LF`) into the committed patch.
   `E:\rl-bot\unlabeled` was never written (only read-only `git apply --check`).
2. Applied the final LF-only patch in two fresh copies:
   - LF-normalized tree copy (all text files CRLF/LF -> LF,
     `core.autocrlf=false`): `git apply --check` exit 0, `git apply` exit 0.
   - raw CRLF tree copy as on overlay disk (`git init` default
     `core.autocrlf=true`): `git apply --check` exit 0, `git apply` exit 0.
   - read-only `git -C E:\rl-bot\unlabeled apply --check <patch>` on current
     clean `e91c4c6` working tree: exit 0.
3. `python -m py_compile` on all 12 patched files -> exit 0.
4. Overlay CPU tests in the assembled temp copy:
   - `test_train_d3.py`: **16/16 pass** (includes new `ProfileRolloutTest`).
   - `test_rewards.py`: **19 tests OK** (1 skip: packed state test on the old
     base schema without `nexto_packed`).
   - `test_train_tools.py`: **10/10 pass**.
   - `test_d3_bot.py`: **14/14 pass** in the final rerun, including the new
     `unpack_kv` round-trip and existing packed/full/mirror/export tests.

### On Colab after merging the engine branch

1. Build/install the extension (`pip install -e . --no-build-isolation`).
2. Run the CPU unit tests above, then GPU parity:
   - `python tools/check_reward_state.py --soccar <soccar_dir>` (should print
     `q/kvp parity ... worst abs diff 0` when packed+state is available).
   - `python tools/check_obs_parity.py --soccar <soccar_dir>` (pinned legacy
     full-kv vs CPU mirror still passes).
3. Explicit GPU bit-exact packed-vs-legacy parity, e.g.:

```python
import torch
from python.d3_dribble_profile import build_d3_profile
from python.rl_trainer import RLTrainEnv
from python.rl_arch import pack_kv, unpack_kv

kw = dict(soccar_dir="collision_meshes/soccar", count=256, seed=42)
legacy = RLTrainEnv.from_profile(build_d3_profile(obs_profile="nexto", **kw))
packed = RLTrainEnv.from_profile(build_d3_profile(obs_profile="nexto_packed", **kw))
with_state = RLTrainEnv.from_profile(
    build_d3_profile(obs_profile="nexto_packed", with_state=True, **kw))
assert set(packed.obs) == {"q", "kvp"}
assert set(with_state.obs) == {"q", "kvp", "state"}
gen = torch.Generator(device="cuda").manual_seed(123)
for step in range(60):
    ol, op = legacy.obs, packed.obs
    assert torch.equal(op["q"], ol["q"]), "q differs"
    assert torch.equal(op["kvp"], pack_kv(ol["kv"])), "kvp differs from pack_kv(old kv)"
    assert torch.equal(op["kvp"][:, :, :72], ol["kv"][:, :, :3, :].reshape(256, 2, 72))
    assert torch.equal(unpack_kv(op["kvp"]), ol["kv"][:, :, :, :].clone())  # pads are schema constants
    acts = torch.randint(0, 90, (256, 2), device="cuda", generator=gen, dtype=torch.int64)
    legacy.step(acts); packed.step(acts); with_state.step(acts)
print("nexto_packed parity: PASS")
```

(If engine pad constants ever differ, the final `unpack_kv` assertion is the
place that would flag it; `q`/`kvp` equality is the release gate.)

4. End-to-end A/B with identical seeds/bootstrap, e.g. `--updates 20
   --rollout-steps 32 --count 32768`:
   - `python tools/train_d3_1v1.py --obs-profile nexto_packed --checkpoint-dir checkpoints/ab_packed ...`
   - `python tools/train_d3_1v1.py --obs-profile nexto --checkpoint-dir checkpoints/ab_legacy ...`
   - `python tools/train_d3_1v1.py --obs-profile auto --rewards configs/rewards_d3.toml ...`
     to exercise packed + `state` + QM/`obs_transform` appending; add `--nexto
     <nexto-model.pt> --nexto-frac 0.1` to exercise packed -> full-kv unpack for
     the frozen Nexto opponent (and account for its ~11.6 MB/step allocation).
   Compare `run.jsonl`/`metrics.jsonl` `roll_sps`, `e2e_sps`, reward/entropy/KL
   and eval metrics at equal updates. Expect parity in learning behavior and a
   plausible modest throughput gain (+1.5–4% e2e estimate, unbenchmarked).
   `tools/profile_rollout.py` can profile obs_copy/policy/env_step and packed
   train minibatches on the same build.
   - `profile.json` should show `observation.profile = "custom"` with
     `obs_spec.outputs` names `["q","kvp"]` (plus `"state"`/`"qm_raw"` if
     appended). That is the authoritative record of the active packed schema.
   - `env.obs_profile` will read **`"raw_flat"`** for packed builds: the
     profile maps a custom `obs_spec` through the generic `raw_flat` slot and
     the explicit `obs_spec` wins at lowering. It does not mean old raw_flat
     tensors are active; inspect `env.obs` keys/shapes (`q`, `kvp`, ...).
   - `run.jsonl` meta `args.obs_profile` is the raw CLI value (`"auto"` by
     default, or explicit `"nexto_packed"`/`"nexto"`), not the resolved name.
   Passing `--obs-profile nexto` must still work unchanged.

## Assumptions and integration caveats

- **Engine contract**: merged branch's `python/rl_schema.py::make_obs_profile`
  accepts `"nexto_packed"` and returns an `ObsSpec` with outputs `q` `[2,32]`
  and `kvp` `[2,242]`; `TrainStepper`/`RLTrainEnv` accepts that explicit
  `obs_spec` as a custom spec, including after `with_state_output(...)` or
  `with_qm_output(...)` append extra outputs/sections. The built-in profile and
  custom `obs_spec` lower to the same native q+kvp output and preserve CUDA
  graph/terminal_obs behavior.
- **Why explicit custom spec / logging quirks**: `TrainingProfile` validation
  in the current base only allows observation profiles `raw_flat`, `nexto`,
  `custom`. Packed builds therefore always store the engine's packed `ObsSpec`
  explicitly under `observation = {"profile": "custom", "obs_spec": ...}`
  rather than relying on a new `nexto_packed` enum value in `rl_profile.py`
  (which this patch does not change). `auto` detects availability through
  `make_obs_profile("nexto_packed")`. Because `RLTrainEnv` routes custom specs
  through the `raw_flat` profile slot (`obs_profile="raw_flat"`, `obs_spec`
  wins), `env.obs_profile == "raw_flat"` even when packed obs are emitted; the
  CLI/run log records raw `"auto"`. Verify via `profile.json` outputs or
  `env.obs` keys/shapes, not `env.obs_profile`.
- **Nexto opponent**: the TorchScript Nexto actor needs full `[37,24]` tokens.
  `unpack_kv` rebuilds the omitted pad fields as static schema constants: field
  4 = 1.0, every other non-packed pad field = 0.0; the first 3 tokens are all
  present in `kvp`. This restores old full kv bit-exactly for `nexto_packed`
  output. The unpack runs only on Nexto-opponent arenas when `--nexto` is used;
  it is not on the learner obs copy, eval-learned, or SnapshotActor paths. Its
  temporary allocation is ~11.6 MB/step for 10% of 32768 arenas. If the
  engine's pad schema changes, update `unpack_kv` and its test.
- **Legacy compatibility**: `pack_kv`, `StrikerNet` full-`kv` obs dicts, legacy
  profile `"nexto"`, full-kv `SnapshotActor`/`NextoOpponent` inputs and existing
  RLBot CPU inference all keep working. The trainer's `_obs_kvp`/`_seat_obs`
  helpers accept either layout; legacy pays the old Python pack only when
  explicitly selected.
- **Checkpoint metadata**: checkpoint payloads still record
  `"obs_profile": "nexto"` **intentionally** because exported RLBot CPU
  inference feeds full Nexto `(q, kv)`; the network weights/architecture are
  layout-compatible with both. It is not an assertion that training used the
  legacy full-kv env; use `profile.json` or `env.obs` keys for the active
  training layout. No model weights/architecture change is needed; packed and
  legacy checkpoints are interchangeable.
- **Overlay ownership**: external overlay commits/edits (including
  action-smoothness work now in `e91c4c6`) are not modified by this task and
  are not part of the patch diff. If the overlay moves again, rebase the patch
  onto the then-current files and re-run the LF/CRLF `git apply --check` pair.
