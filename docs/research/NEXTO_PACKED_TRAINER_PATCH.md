# Nexto packed trainer integration patch

Unified overlay patch: [`docs/patches/nexto_packed_trainer.patch`](../patches/nexto_packed_trainer.patch).
Branch `perf/trainer-nexto-patch` (base `6d5fb05`), overlay root base `82aa16d` (see snapshot below).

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

## Overlay snapshot used as patch base

Inspected and copied (read-only) from `E:\rl-bot\unlabeled`:

- HEAD at snapshot: `82aa16d29e863cb8b5881040199984cd0ff10b1b` (`82aa16d`,
  `feat(train): log goals vs each opponent ...`, branch `main...origin/main`)
- `git status --porcelain`: empty; `git diff --stat`: empty at snapshot time.
- The files on disk were copied byte-for-byte; the overlay has mixed line
  endings (`python/rl_arch.py`, `python/d3_dribble_profile.py`,
  `python/nexto_opponent.py` are CRLF; `tools/train_d3_1v1.py` is LF). The
  patch was generated against those raw bytes, so its context lines preserve
  that mix. Apply with `git apply` (or `patch -p1`) from the overlay root.
- Snapshot SHA-256 of the primary files inspected:
  - `python/d3_dribble_profile.py` `B53C0391952C3047D1E3250344EA7367CF214A4D3A819E370A75A2F1C04C7692`
  - `python/rl_arch.py` `85406EC84D0F6AB11462ABDC2DC38A79FCBB4DA84FAB2053BC25F1F1E2E4F520`
  - `tools/train_d3_1v1.py` `2D2E5B2BC54FC0A3C38C03FE7A02BC69E9A765ED1AC7BE16967FD5CA680698BD`
  - `tests/test_d3_bot.py` `47F93188BBC810692CAF6A584B2447CEF18776FA8652DC7EA52C588729210F7E`
  - `tests/test_train_d3.py` `E1FCF163625FB430CDF4CD73C4BEC13B68C1EF85438F04C99AB4BF0D5674A3B1`

**External overlay edits are not touched or included.** The overlay is owned
by another agent and was edited concurrently while this patch was authored:
after the snapshot above, its HEAD advanced to `10a0912` (reward tweaks), and
its working tree then showed uncommitted changes (`configs/rewards_d3.toml`,
`tools/plot_run.py`, `tools/train_d3_1v1.py` action-smoothness hook,
`python/action_smoothness.py`, `tests/test_action_smoothness.py`). None of
those edits were made, reverted, or folded into this patch. A read-only
`git apply --check` against that later overlay state still exits 0 because the
hunks do not overlap; if the overlay moves again, rebase the patch onto the
then-current files.

## What the patch changes

| File | Change |
|---|---|
| `python/d3_dribble_profile.py` | Adds `OBS_PROFILE_CHOICES = ("auto", "nexto_packed", "nexto")` and `resolve_obs_profile()`. `build_d3_profile(..., obs_profile="auto")` resolves `auto` to `nexto_packed` when `make_obs_profile("nexto_packed")` exists, else legacy `nexto`. Packed builds call `with_state_output(make_obs_profile("nexto_packed"))` / `obs_transform(...)` on the packed spec and store it as an explicit validated `custom` `obs_spec`. Legacy `nexto` profile output is unchanged. |
| `tools/train_d3_1v1.py` | New `--obs-profile {auto,nexto_packed,nexto}` (default `auto`) passed to both training and eval profile builders. `_obs_kvp(obs)` returns native `obs["kvp"]` directly or falls back to `pack_kv(obs["kv"])` for legacy obs. `collect_rollout_fast` copies `buf.kvp[t].copy_(cur_kvp)` (no Python pack on native), and opponent calls read native `kvp` slices. `_seat_obs` accepts packed `kvp` or legacy full `kv` for terminal/bootstrap/eval. `SnapshotActor` accepts packed `[B,242]` or full `[B,37,24]`. `_extract_nexto_kinematics` reads the ball token from the packed layout (offsets `48:72`) or full layout. Eval builds `{"q", "kvp"}` seat/opponent views from packed obs. Rollout storage stays fp16 `q` + `kvp`; `_packed_seat_obs(buf.q[t], buf.kvp[t])` is unchanged. |
| `python/rl_arch.py` | Keeps `pack_kv` unchanged. Adds `unpack_kv(kvp)` (`[...,242] -> [...,37,24]`) for consumers that truly need Nexto's full 37x24 layout. `StrikerNet` already accepts both `{"q","kvp"}` and `{"q","kv"}`; unchanged. |
| `python/nexto_opponent.py` | `logits/act` accept packed `[B,242]` and unpack it for the TorchScript actor (full `[B,37,24]` still accepted). `act_and_value`/new `act_obs` accept either packed or legacy obs. |
| `tools/profile_train.py` | Rollout timer copy uses `td._obs_kvp(cur)` instead of `td.pack_kv(cur["kv"])`. |
| `tools/check_reward_state.py` | State-augmented vs plain parity compares `q` with `kvp` when packed (or `kv` on legacy). |
| `tools/check_obs_parity.py` | Pins the legacy `nexto` profile since this checker compares full `kv [37,24]` against the CPU mirror. |
| `tools/check_goals.py` | Uses `obs["kvp"]` when present (passes it to `NextoOpponent.act`, which accepts packed or full). |
| `tests/test_train_d3.py` | Fake env emits native `{"q","kvp"}` only by default; legacy `{"q","kv"}` variants prove fallback parity. New tests cover fp16 buffer contents, `_obs_kvp` native identity/legacy pack, `_seat_obs` both layouts, packed/full kinematics equality, `SnapshotActor` both inputs, `NextoOpponent` packed unpack, `--obs-profile` parsing, packed/legacy profile selection, and state appended to the packed spec (base-schema stub when `nexto_packed` is absent). |
| `tests/test_d3_bot.py` | Adds `unpack_kv(pack_kv(kv)) == kv` and `pack_kv(unpack_kv(kvp)) == kvp` on the Nexto schema. Existing full-`kv` StrikerNet/RLBot tests are unchanged. |
| `tests/test_rewards.py` | Adds a `with_state_output(make_obs_profile("nexto_packed"))` validation test, skipped cleanly when the current schema build lacks the profile. Existing legacy `nexto` state test is unchanged. |

## Expected traffic savings

Per rollout step at the default `N = 32768` arenas, 2 seats:

| Item | Old `nexto` | New `nexto_packed` | Saved per step |
|---|---:|---:|---:|
| Engine obs output `kv` (2x37x24 fp32) | 232.78 MB | — | — |
| Engine obs output `kvp` (2x242 fp32) | — | 63.44 MB | **169.35 MB/step** written by the obs kernel (161.5 MiB) |
| Python `pack_kv` read of full kv | 232.78 MB | — | — |
| Python `pack_kv` temp packed output | 63.44 MB write | — | — |
| Native `buf.kvp` copy source | — | 63.44 MB read (fp32 view, same as old temp) | no full-kv read / no Python `cat` temp |

So the headline savings are about **169 MB/step of obs write** (232.8 -> 63.4 MB)
and about **233 MB/step of Python `pack_kv` full-kv read** (plus its ~63 MB
temporary write and allocation) eliminated. `q`, action/logp/value/reward
buffers, fp16 rollout storage layout, PPO math, and evaluation behavior are
unchanged. At a 64-step rollout this is ~10.8 GB less obs write per update and
~14.9 GB less full-kv Python read.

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
so `make_obs_profile("nexto_packed")` exists.
`docs/patches/.gitattributes` marks `*.patch -text` so Git stores these raw
mixed CRLF/LF bytes unmodified (the repo's `* text=auto eol=lf` would
otherwise strip the CRs that match the CRLF overlay files on disk).

## Validation

### Performed locally (Windows, CPU-only, outside `unlabeled`)

All work was done in copies under
`.cache/nexto_packed_patch/` inside this worktree:

1. Copied the snapshot overlay tree to a temp git repo with
   `core.autocrlf=false`; applied edits there and generated the patch with
   `git diff`. `E:\rl-bot\unlabeled` was never written.
2. Copied the then-current overlay working tree (including the other agent's
   later edits) to a second fresh temp dir; `git apply --check` -> exit 0,
   `git apply` -> exit 0. Read-only `git -C E:\rl-bot\unlabeled apply --check`
   also exits 0 without modifying it.
3. `python -m py_compile` on all 11 patched files -> exit 0.
4. `python -m unittest discover -s tests -p test_train_d3.py -v` -> **14/14
   pass** (native packed fake env, fp16 buffer contents, legacy fallback,
   helpers, profile selection/state stub).
5. `test_rewards.py` -> **19 tests OK** (1 skip: packed state test on the old
   base schema without `nexto_packed`); `test_train_tools.py` -> **10/10 pass**.
6. `test_d3_bot.py`: new `unpack_kv` test and existing packed/full logits
   parity, mirrored-seat, obs-mirror, and export tests pass. The unrelated
   existing `test_gumbel_sampling_matches_softmax_frequencies` OOMs locally
   (`DefaultCPUAllocator` cannot allocate 307 MB in this agent's CPU
   sandbox); it does not touch the changed code paths.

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
     the frozen Nexto opponent.
   Compare `run.jsonl`/`metrics.jsonl` `roll_sps`, `e2e_sps`, reward/entropy/KL
   and eval metrics at equal updates. Expect parity in learning behavior and a
   rollout/e2e throughput gain from removing the obs write and Python pack.
   `profile.json` should show `observation.profile = "custom"` with
   `obs_spec.outputs` names `["q","kvp"]` (plus `"state"` if `--rewards`).
   Passing `--obs-profile nexto` must still work unchanged.

## Assumptions and integration caveats

- **Engine contract**: merged branch's `python/rl_schema.py::make_obs_profile`
  accepts `"nexto_packed"` and returns an `ObsSpec` with outputs `q` `[2,32]`
  and `kvp` `[2,242]`; `TrainStepper`/`RLTrainEnv` accepts that explicit
  `obs_spec` as a custom spec, including after `with_state_output(...)` or
  `with_qm_output(...)` append extra outputs/sections. The built-in profile and
  custom `obs_spec` lower to the same native q+kvp output and preserve CUDA
  graph/terminal_obs behavior.
- **Why explicit custom spec**: `TrainingProfile` validation in the current
  base only allows observation profiles `raw_flat`, `nexto`, `custom`. Packed
  builds therefore always store the engine's packed `ObsSpec` explicitly under
  `observation = {"profile": "custom", "obs_spec": ...}` rather than relying on
  a new `nexto_packed` enum value in `rl_profile.py` (which this patch does not
  change). `auto` detects availability through `make_obs_profile("nexto_packed")`.
- **Nexto opponent**: the TorchScript Nexto actor needs full `[37,24]` tokens.
  `unpack_kv` rebuilds the omitted pad fields as static schema constants: field
  4 = 1.0, every other non-packed pad field = 0.0; the first 3 tokens are all
  present in `kvp`. This restores old full kv bit-exactly for `nexto_packed`
  output. The unpack runs only on opponent arenas when `--nexto` is used; it is
  not on the learner obs copy path. If the engine's pad schema changes, update
  `unpack_kv` and its test.
- **Legacy compatibility**: `pack_kv`, `StrikerNet` full-`kv` obs dicts, legacy
  profile `"nexto"`, full-kv `SnapshotActor`/`NextoOpponent` inputs and existing
  RLBot CPU inference all keep working. The trainer's `_obs_kvp`/`_seat_obs`
  helpers accept either layout; legacy pays the old Python pack only when
  explicitly selected.
- **Checkpoint metadata**: checkpoint payloads still record
  `"obs_profile": "nexto"` because exported RLBot CPU inference feeds full
  Nexto `(q, kv)` and the network is layout-compatible. The actual training
  profile is logged in `args` and `profile.json`, and `env.obs_profile` is the
  resolved profile. No model weights/architecture change is needed; packed and
  legacy checkpoints are interchangeable.
- **Unmodified overlay edits**: any concurrent uncommitted changes in
  `E:\rl-bot\unlabeled` (including action-smoothness work) are outside this
  patch and were not touched; if they touch the same hunks, merge them with
  the usual overlay conflict resolution before applying.
