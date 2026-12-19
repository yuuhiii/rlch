# Trainer execution-path profile: `tools/train_d3_1v1.py` on L4, T4 and A100

Author: `trainer-profiler` subagent. Scope: read-only analysis of `E:\rl-bot\unlabeled`
(git `main` at `762c96f`, working tree clean at time of reading; the QM commit
`762c96f` landed mid-analysis and is included) plus the CUDA extension sources in
`E:\rl-bot\rocketsim_cuda\.worktrees\research` (`python/rl_trainer.py`,
`cuda/rl_binding.cpp`, `cuda/rl_kernel.cu`, `cuda/rl_obs_kernel_opt.cu`).
No file in either repo was modified. Everything below is either **MEASURED**
(quoted from the user's status line, a commit message/comment, or a recorded
benchmark) or **ESTIMATE** (arithmetic with stated assumptions). I could not run
anything on an L4/T4/A100; all per-phase splits inside a measured total are
estimates that must be confirmed with `tools/profile_train.py` / nsys.

---

## 1. MEASURED facts

### 1.1 The only throughput numbers that exist for this trainer

From `BRIEF.md` (user's status lines; default N=32768, T=32, 2 seats -> 2,097,152
agent-steps per update):

| update | roll M/s | e2e M/s | roll/e2e |
|---:|---:|---:|---:|
| 335 | 1.06 | 0.51 | 2.08 |
| 380 | 0.93 | 0.48 | 1.94 |
| 430 | 1.08 | 0.51 | 2.12 |
| 445-470 | 0.95-0.96 | 0.48 | ~2.0 |
| 530 | 1.06 | 0.51 | 2.08 |
| 540 | 0.96 | 0.48 | 2.00 |
| 600-605 | 0.97-1.00 | 0.49 | ~2.0 |

Vendor/git grep of the whole `unlabeled` history found **no other recorded
timings** except one commit comment (next). `tools/profile_train.py` and
`tools/profile_rollout.py` have never had their output committed; no
`run.jsonl`/`metrics.jsonl` exists in the workspace.

### 1.2 Recorded cudagraph benchmark (commit `f4ab569`, 09:19)

`git show f4ab569 -- tools/train_d3_1v1.py`:

```python
-    p.add_argument("--cudagraphs", action=argparse.BooleanOptionalAction, default=True,
+    # Off by default: on the power-capped L4 graphs gave no rollout gain and the
+    # graphed PPO loss re-copies the whole advantage buffer per minibatch (0.63 vs 1.05M/s e2e).
+    p.add_argument("--cudagraphs", action=argparse.BooleanOptionalAction, default=False,
```

MEASURED: with CUDA graphs on, e2e = 0.63 M/s (3.33 s/update); off = 1.05 M/s
(2.00 s/update) at that commit -> graphs **added 1.33 s/update (+67%)**. My byte
arithmetic in section 5.4 reproduces that 1.33 s almost exactly, confirming the
mechanism. The same comment says graphs gave "no rollout gain" on the
power-capped L4.

### 1.3 Commit timeline (all 2026-12-19, `+0200`)

`f35e3e6` 09:12 packed kv / fused compiled PPO loss / CUDA graphs / fused AdamW;
`f4ab569` 09:19 graphs off (benchmark above, net then was 256x1 shared per
`aa5987b` 08:49); `4859e21`/`d2cd894` 09:02-09:04 Python reward stack (compiled);
`2254083` 09:21 `profile_train.py`; `4ac4e73` 09:23 its defaults;
`a77ee66`/`bcae755` 13:16-13:20 Nexto opponent + `exclude_orange`/`valid_idx`
in PPO; `ee3ceb7` 15:05 return norm, **separate 384x2 critic**, opponent pool,
behaviour gates; `86a7f8e` 15:47 `--high-vram`; `762c96f` 17:57 QM opponent.
The user's readings (updates 335-605, restarts 14:43 and 15:44) are therefore
from a build **before** `ee3ceb7` (no pool, likely `valid_idx=None`, i.e. 128
minibatch iterations) or a later build launched with `--pool-frac 0`; see 1.4.
The 1.05 -> ~0.50 M/s drop coincides with adding the separate 384-wide critic,
pool/Nexto/QM forwards and return normalization after 15:05.

### 1.4 Exact number of PPO minibatches at current HEAD (important correction)

`ppo_update_fast` (`train_d3_1v1.py:338-361`):

```python
batch = buf.t_steps * buf.n_envs * 2
valid = buf.valid_idx
n_samples = batch if valid is None else int(valid.numel())
...
for start in range(0, n_samples - minibatch_size + 1, minibatch_size):
```

`buf.exclude_orange(n_nexto + n_qm + n_pool)` is called at line 751, and
`n_pool = int(round(env.count * args.pool_frac))` with default `pool_frac=0.2`
(line 750) -> `n_pool = 6554` **always**, even with no `--nexto`/`--qm`.
`exclude_orange` flattens `[T, N, 2]` and drops the orange seat of those arenas
at every timestep, so `n_samples = T * (2N - n_arenas)`:

| config | n_arenas | n_samples | iters/epoch = floor(n_samples/32768) | iterations/update (epochs=2) |
|---|---:|---:|---:|---:|
| pre-`bcae755` or `--pool-frac 0` (valid=None) | 0 | 2,097,152 | 64 | **128** |
| current HEAD default (pool only) | 6,554 | 1,887,424 | 57 | **114** |
| + `--nexto` (10%) | 9,831 | 1,782,560 | 54 | **108** |
| + `--nexto --qm` (10%+10%) | 13,108 | 1,677,696 | 51 | **102** |

Each iteration still runs **32768 rows** (full forward+backward+AdamW). Tail
remainders (1-2%) are silently dropped; if `n_samples < 32768` (more than half
the seats excluded) the loop runs zero times and `torch.stack(stats)` at line
376 raises. The task's "128 minibatch steps" is right only for `valid_idx=None`,
which matches the measured e2e/roll≈0.5; current HEAD defaults give 114, so
PPO time is ~89% of the 128-iteration value if per-iteration cost is unchanged.

### 1.5 Older harness numbers (NOT this trainer; context only)

`E:\rl-bot\PROFILE_REPORT.md` (nsys/ncu on an earlier `rlch` harness, L4):
1v1 physics-only 37.7M agent-steps/s at N=32768 (1.74 ms/step, 8 ticks),
hot kernel avg 1.42 ms; `step_obs` fp16 fused at N=16384: physics 477.8 us +
policy GEMM 136.6 us. `rocketsim_cuda` commit `402589f` message claims
"perf/core-rewrite (63M/s)" for 1v1 physics. These show the hardware can do the
physics in ~1-3 ms/step at N=32768; they are not measurements of today's
`rl_train_env` path (which adds finalize/reward/reset/obs + terminal obs and
the RL obs spec).

### 1.6 Hardware (vendor datasheets)

| GPU | sm | SMs | FP32 TFLOPS | Tensor dense TFLOPS | BW (GB/s) | L2 | TDP | bf16/TF32 |
|---|---|---:|---:|---|---:|---:|---:|---|
| L4 | 89 | 58 | 30.3 | BF16/FP16 121, TF32 60.5 | 300 | 48 MB | 72 W | yes / yes |
| T4 | 75 | 40 | 8.14 | FP16 65 (no BF16) | 320 | 4 MB | 70 W | **no / no** |
| A100 40GB | 80 | 108 | 19.5 | BF16/FP16 312, TF32 156 | 1555 | 40 MB | 250-300 W | yes / yes |
| A100 80GB | 80 | 108 | 19.5 | same | 2039 | 40 MB | 300-400 W | yes / yes |

(NVIDIA L4 / T4 / A100 datasheets; "dense" = without 2:4 sparsity.) T4 is
`sm_75`, so `torch.cuda.is_bf16_supported()` is False and the trainer's
`amp_dtype` stays `None`: **T4 runs the whole trainer in fp32** with no TF32
(`allow_tf32` flags are no-ops on Turing). Ridge point FP32: L4 101 FLOP/B,
T4 25 FLOP/B, A100 10-13 FLOP/B. Ridge point BF16 dense: L4 403, A100 153 (80GB)
/ 201 (40GB) FLOP/B. Achievable-BW ridge (70% of peak) roughly halves these.

---

## 2. Exact execution path: every op, copy, kernel and sync per update

### 2.1 Update envelope (`main`, lines 805-1037)

Before `t0`: `schedule.apply`, `torch.cuda.synchronize()` (line 821, untimed
idle/launch gap), `set_reward_weights` H2D copy if Python rewards and
`device_rewards=false` (line 823-824, once per update), `pool.pick` (host).

Inside `t0..t_roll` (roll metric): `collect_rollout_fast`, then
`raw_rew_mean = buf.rewards.mean().item()` (line 836: reduction kernel + **host
sync**), `normalizer.normalize_(buf.rewards, buf.terminated.bool() |
buf.truncated.bool())` (line 838), `torch.cuda.synchronize()` (839).

Inside `t_roll..t1` (PPO part of e2e): `ppo_update_fast`, then
`stats = env.pop_stats()` (line 856: `stats_.cpu()` + `zero_()`, **host sync**,
`rl_binding.cpp:1192-1194`), `torch.cuda.synchronize()` (857).

After `t1` (NOT in roll/e2e, still real wall time): `live_frac =
loss_mask(...).mean().item()` (line 865, **sync**); every `log_interval=5`
updates printing + `runlog.log` JSON write/flush; every `eval_interval=25`
updates `evaluate_policy` 2-4 times on 256 arenas x 450 steps with **~10
`.item()` syncs per eval step** (lines 442-472) + `metrics.jsonl` append +
`_save_checkpoint` when `do_save` (line 989, every 25 updates) + `prev_snapshot
= copy.deepcopy(raw_m)`; `pool.add` every 50 updates; `--max-minutes` stop
eval. `evaluate_policy` uses the raw eager model (not `CompiledPolicy`).

### 2.2 `collect_rollout_fast` (lines 244-310): per rollout step t (32x default, 64x high-vram)

State: `n=32768`, seats rows = 65536. `buf` = `RolloutStorage` (lines 165-191):
`q` fp16 `[T,N,2,32]` (134.2 MB at T=32), `kvp` fp16 `[T,N,2,242]` (**1015 MB**),
`actions` int64 16.8 MB, `logp/values/rewards/next_values` fp32 `[T,N,2]` 8.4 MB
each, `terminated/truncated` uint8 `[T,N]` 1.05 MB each, `valid_idx` int64
[1.68M] 13.4 MB. `OBS_DTYPE = torch.float16` (line 99).

| # | code (line) | what runs on GPU | traffic/step (ESTIMATE) | note |
|---|---|---|---:|---|
| 1 | `buf.q[t].copy_(cur_obs["q"])` (262) | cast fp32->fp16 copy | 8.4 R + 4.2 W MB | 1 kernel |
| 2 | `pack_kv(cur_obs["kv"])` (263, `rl_arch.py:42-46`) | `kv[..., :3, :].flatten` view; advanced-index gather of 5 fields for 34 pads (eager kernel, writes [N,2,34,5] fp32 44.6 MB); `torch.cat` writes [N,2,242] fp32 63.4 MB; then `copy_` casts to fp16 31.7 MB | kv read 18.9 MB toks + ~107-214 MB pad-gather sectors + 44.6 W + 63.4 W/R cat + 63.4 R + 31.7 W ~= **390-500 MB** | 4+ kernels, eager, not compiled |
| 3 | `_packed_seat_obs(buf.q[t], buf.kvp[t])` (204-206) | `.reshape(n*2,32).float()` (fp16->fp32: 4.2 R 8.4 W), `.reshape(n*2,242).float()` (31.7 R 63.4 W); dict alloc | ~108 MB | **double cast**: linear under autocast casts fp32->bf16 again |
| 4 | `model.act_and_value(...)` (268, compiled default mode) | actor (256 wide, 2 res blocks) + critic (384 wide, separate, 2 blocks), 65536 rows, bf16 GEMMs; `_features` (where/flip/sub/vector_norm/cat) runs in **fp32** because autocast only casts GEMM/LN-family ops; then `log_softmax(logits.float())`, Gumbel `rand_like`, `log(-log(u))`, argmax, gather logp; returns actions int64, logp fp32, val fp32 | activations ~**1.4-2.4 GB** (see 3.3) | ~16 GEMMs + ~25-40 fused kernels |
| 5 | `actions.reshape(n,2).contiguous()` (270) | no-op (already contiguous view) | 0 | |
| 6 | opponent loop (271-278) | for each `(lo,hi,opp)`: `act_2d[lo:hi,1] = opp...` strided write; after (276-278) `opp.observe(act_2d[lo:hi])` (QM only: gather `table[idx]`) | small (~0.1-0.5 MB) + opponent nets (4.2) | Nexto rows 0..3276, QM 3277..6554, snapshot 6555..13107 by default with `--nexto --qm` |
| 7 | buffer writes (279-281) | `act_2d` int64 -> `buf.actions[t]` (0.52 MB), logp fp32 0.26 MB, values 0.26 MB | ~1 MB | 3 copies |
| 8 | `out = env.step(act_2d)` (283) | binding (4.1): `cudaMemcpyAsync` actions 0.52 MB; `cudaMemcpyAsync` rl_state_terminal 104 words x N x 4 = **13.63 MB** (because `collect_final_obs=True`, `d3_dribble_profile.py:266`); decode_i64; rl_step_hot; CUB InclusiveSum scan; rl_scatter_active; rl_step_cold; rl_finalize (reward eval + reset-after-done); rl_obs_opt scalar+entity+pad+action kernels; rl_obs_terminal_opt scalar+entity+pad+action kernels | writes q fp32 8.4 MB + kv fp32 **232.8 MB** (+ `state` fp32 [N,2,71] 18.6 MB when `--rewards`) + physics loads/stores + terminal snapshot | 2 D2D copies + ~13 kernel launches |
| 9 | `buf.rewards[t].copy_(out.rewards)` (284) | uint? fp32 copy 0.26 MB | small | |
| 10 | PyRewards (285-286, 146-159) | `out.done.bool()` (uint8->bool), `nxt=out.obs["state"].float()` (no-op), `torch.where(done, env.terminal_obs["state"].float(), nxt)` writes [N,2,71] fp32 **18.6 MB** (reads terminal 18.6 + nxt 18.6); `stack.step` compiled over 21 TOML terms (all evaluated, even weight-0 terms, `stack.py:162-173`); `prev.copy_(nxt)` 18.6 R+W; `buf.rewards[t].add_(r)` | ~110-160 MB | compiled reward graph ~10-30 kernels; PyRewards allocates 18.6 MB fresh each step |
| 11 | `buf.reward_scale` (287-288) | skipped at default 1.0 | 0 | |
| 12 | flags copies (289-290) | 2 x 32 KB | small | |
| 13 | `opp.reset_where(out.done[lo:hi])` (291-293) | QM only: `_held*keep`, `_dodge*keep`, `_was_flipping & keep` | tiny | 3 kernels |
| 14 | `buf.next_values[t].zero_()` (298) | 0.26 MB memset | small | |
| 15 | `if env.collect_final_obs and bool(out.truncated.any())` (299) | `truncated.any()` reduction kernel + **host sync (D2H of 1 bool)** every step | stall | **see 5.1** |
| 16 | `v_term = model.value(_seat_obs(env.terminal_obs))` (300-302) | almost always executed: `_seat_obs` casts terminal q fp32 (no-op) reshape; `torch.compile(model.value)`; Inductor DCE very likely drops the actor head/trunk (only value is returned) -> critic-only forward: **109.3 GFLOPs** for 65536 rows; if DCE does not happen, full 164.4 GFLOPs. Then `buf.next_values[t].copy_(v_term)` 0.26 MB | **~0.6-1.0 GB** traffic | second full forward nearly every step |

After the T steps (306-310): `v_last = model.value(_seat_obs(_rounded(cur_obs)))`
(one more critic forward on 65536 rows, `_rounded` casts q/kv to fp16 then
`_seat_obs` casts back to fp32), `torch.cat((buf.values[1:], ...))` copies
7.9 MB, `buf.truncated.bool() & env.collect_final_obs`, `buf.next_values.copy_(
torch.where(...))` ~25 MB traffic. Once per update (~0.5-1 ms GPU).

### 2.3 `ppo_update_fast` (lines 313-377)

Prelude per update: `compute_gae` (`rl_trainer.py:619-730`): casts flags via
`_mask_like`, `1-term`, `1-maximum`, then an eager Python loop over T=32 steps
with `delta = rewards[t] + gamma*next_values[t]*not_term[t] - values[t]`,
`gae = delta + gamma_lam*live[t]*gae`, `advantages[t]=gae`; ~8-10 kernels x 32
= ~300 launches, ~100-150 MB traffic; `returns = advantages + values` (+16.8 MB).
Then `b_adv = (b_adv - ref.mean()) / (ref.std(unbiased=False)+1e-8)`: if
`valid_idx` is not None (`ref = b_adv[valid]`, 1.68M gather = 13 MB) mean/std
two-pass reductions + elementwise over 2.097M floats (~35 MB). Estimated total
prelude **2-5 ms/update** (<0.15% of e2e). `b_q/b_kvp/b_act/...` are zero-copy
reshapes of `buf`.

Per minibatch iteration (128 / 114 / 108 / 102 per update, see 1.4), rows M=32768:

| # | code | what runs | traffic/iter (ESTIMATE) |
|---|---|---|---:|
| 1 | `torch.randperm(n_samples, device)` (357), `perm=valid[perm]` (359) | random permutation 1.7-2.1M int64 (one-time per epoch) | 15 MB gather per epoch |
| 2 | inside compiled `ppo_minibatch_loss` (209-237): `b_q[idx].float()`, `b_kvp[idx].float()` (224) | random row gather from fp16 buffers: q 32768x64 B=2.1 MB; kvp 32768x484 B=15.9 MB (rows span ~4x128 B lines) -> fp32 intermediates 4.2 MB + **31.75 MB** written | ~60-75 MB |
| 3 | `mb_adv = b_adv[idx]`; `b_act[idx]`, `b_logp[idx]`, `b_ret[idx]` (225, 227, 228, 233) | gathers 4 x 32768 x (4 or 8) B | ~1 MB |
| 4 | `model.evaluate_actions_and_value(mb_obs, b_act[idx])` (227), autocast bf16 | same actor+critic forward on 32768 rows: `_features` in fp32 (where/flip/sub/norm/cat on 112+170 floats/row), 16 bf16 GEMMs (approximate), LN/SiLU, `log_softmax(logits.float())` (11.8 MB fp32), gather logp, `entropy = -(p*log p).sum(-1)` (exp + mul + sum over [32768,90] fp32) | activations **~0.7-1.2 GB** |
| 5 | PPO losses (228-237) | log_ratio, exp, ratio*adv, clamp, min, means (pg); MSE (vf); mean entropy; kl mean; 5 outputs with 4 detached, `kl.detach()` | ~20 MB |
| 6 | `loss.backward()` (370) | AOT-compiled backward graph: 2 GEMMs per linear (~32 GEMMs) + LN/SiLU/where/flip/cat backward fused kernels; grad accumulation fp32 into 1.26M params (5 MB) | **~1.4-2.4 GB** |
| 7 | `optimizer.zero_grad(set_to_none=True)` (369) | host only | 0 |
| 8 | `nn.utils.clip_grad_norm_(params, 0.5)` (371) | `_foreach_norm` over ~36 tensors (1-2 fused kernels), stack/clamp, foreach mul scale | ~30 MB, ~5-8 kernels + Python loop |
| 9 | `optimizer.step()` (372), `AdamW(..., fused=True)` (701-703) | multi-tensor fused AdamW kernel: read grads 5 MB, read/write m,v 10 MB, read/write params 10 MB | ~25-30 MB, ~1-3 kernels |
| 10 | `stats.append(torch.stack((pg,vf,ent,kl)).clone())` (374) | stack kernel + redundant clone (fresh tensors when cudagraphs off) | ~2 tiny kernels |

After the loops: `torch.stack(stats).mean(dim=0).tolist()` (376) = one host
sync; per-iteration fixed overhead (Python guards, autograd engine dispatch,
gather/randperm, clip Python, optimizer Python, stats) estimated
**1.5-3.5 ms/iter** on a Colab 2-vCPU host (ESTIMATE; larger on slow hosts).

Total per-minibatch-iteration GPU traffic ESTIMATE: **~2.0-3.4 GB**;
FLOPs: **246.57 GFLOP** (3 x 82.19 GFLOP, section 3).

### 2.4 Hidden host synchronizations inventory

| location | sync? | in roll/e2e metric? | cost |
|---|---|---|---|
| `bool(out.truncated.any())` line 299 | **yes, every rollout step** | yes (roll) | pipeline drain + exposed CPU dispatch; also triggers second forward ~every step |
| `raw_rew_mean = buf.rewards.mean().item()` line 836 | yes, 1/update | yes (roll) | one reduction + D2H; bubble before normalizer launch (~0.1-0.5 ms) |
| `torch.cuda.synchronize()` lines 821, 839, 857 | yes | 839/857 yes, 821 before t0 | timing fence |
| `env.pop_stats()` line 856 -> `stats_.cpu()` (`rl_binding.cpp:1192-1193`) | yes | yes (PPO) | D2H 5 int64 + zero_ (~0.05-0.2 ms) |
| `torch.stack(stats).mean(...).tolist()` line 376 | yes, 1/update | yes (PPO) | small |
| `ret_std=normalizer.std.item()` line 885, `live_frac ... .item()` line 865, `stats.get` prints | yes | **no** (after t1) | adds real wall time |
| eval `_extract_nexto_kinematics` + `.item()` x~10/step lines 442-472 | **yes ~10 per eval step** | no | 4500 syncs per `evaluate_policy` call |
| eval `if term.any():` line 498, `pool.record` Python, `stages.observe` | yes | no | |
| `RunLogger._clean` on tensors, `normalizer.state_dict()` `.item()` x3 at save | yes | no | |
| `torch.compile` default mode / `fused=True` AdamW / `randperm` / `clip_grad_norm_` / `optimizer.step()` | no | - | verified: no `.item()` in those paths |
| `env.set_reward_weights` line 824 H2D copy | async copy | yes but tiny | |

No `.cpu()`, `.numpy()`, `.tolist()` or `.item()` exists in
`python/rl_trainer.py` or the extension `step`/`launch_sequence` path; the only
per-step sync is line 299.

---

## 3. FLOPs, bytes, arithmetic intensity, roofline

### 3.1 StrikerNet default (d_model=256, d_pad=96, n_blocks=2, critic_d_model=384, critic_blocks=2, action_dim=90)

Inputs per row: core 32 q + 3x24 tokens + 8 geom = 112; pads 34x5 = 170.
FLOPs per linear = 2*in*out per row (bias negligible).

| layer | in -> out | MAC/row | fwd FLOPs/row | params |
|---|---|---:|---:|---:|
| actor core | 112->256 | 28,672 | 57,344 | 28,928 |
| actor pad | 170->96 | 16,320 | 32,640 | 16,416 |
| actor fuse | 352->256 | 90,112 | 180,224 | 90,368 |
| actor blocks (2 x fc1+fc2) | 256->256 x4 | 262,144 | 524,288 | 263,168 |
| actor head | 256->90 | 23,040 | 46,080 | 23,130 |
| **actor total** | | **420,288** | **840,576** | **422,010** |
| critic core | 112->384 | 43,008 | 86,016 | 43,392 |
| critic pad | 170->96 | 16,320 | 32,640 | 16,416 |
| critic fuse | 480->384 | 184,320 | 368,640 | 184,704 |
| critic blocks (2 x fc1+fc2) | 384->384 x4 | 589,824 | 1,179,648 | 591,360 |
| critic head | 384->1 | 384 | 768 | 385 |
| **critic total** | | **833,856** | **1,667,712** | **836,257** |
| LayerNorms (bias/gain) | | | | 4,032 |
| **TOTAL** | | **1,254,144** | **2,508,288 (2.508 MFLOP/row)** | **1,262,299** |

Shares of forward FLOPs: critic **66.5%**, actor 33.5%.

Derived totals (ESTIMATE; exact arithmetic, ignoring LN/elementwise FLOPs which
are <1%):

| quantity | FLOPs |
|---|---:|
| rollout policy forward, 1 step, 65536 rows | 164.38 GFLOP |
| rollout policy forward, 32 steps/update | **5.260 TFLOP** |
| extra `model.value` forward if run every step (critic-only via DCE), 32 steps | **3.498 TFLOP** (109.3 GFLOP/step); 5.260 TFLOP if no DCE |
| final bootstrap value, 1/update | 0.164 TFLOP |
| PPO one minibatch forward, 32768 rows | 82.19 GFLOP |
| PPO one minibatch fwd+bwd (~3x fwd) | **246.57 GFLOP** |
| PPO per update, 128 iterations | **31.56 TFLOP** |
| PPO per update, 114 iterations (HEAD default) | 28.11 TFLOP |
| PPO per update, 102 iterations (HEAD + nexto + qm) | 25.15 TFLOP |

PPO does ~3x the FLOPs of the rollout (31.6 vs 8.8-10.7 TFLOP/update).

### 3.2 Roofline times at vendor peak (lower bounds, ms per update)

| GPU / precision | rollout fwd only (5.26 TFLOP) | rollout fwd + extra value fwd | PPO 128 iters (31.56 TFLOP) | PPO 114 iters |
|---|---:|---:|---:|---:|
| L4 bf16 dense (121 TFLOPS) | 43.5 | 86.9 | 260.8 | 232.3 |
| L4 TF32 dense (60.5) | 86.9 | 173.9 | 521.7 | 464.6 |
| L4 fp32 (30.3) | 173.6 | 347.2 | 1,041.6 | 927.7 |
| T4 fp32 (8.14) | 646.2 | 1,292.4 | **3,877.3** | 3,453.3 |
| T4 fp16 tensor (65) | 80.9 | 161.9 | 485.6 | 432.5 |
| A100 80GB bf16 dense (312) | 16.9 | 33.7 | 101.2 | 90.1 |
| A100 fp32 (19.5) | 269.8 | 539.5 | 1,618.5 | 1,441.5 |

### 3.3 Arithmetic intensity: the layers are memory-bound on L4/T4

For a linear `M x K -> M x N` in bf16/fp16 (2 bytes), FLOPs = 2MNK, minimal
bytes = 2(MK + MN + KN). For large M, **AI = NK/(N+K) FLOP/byte**
(weights negligible).

| layer | K->N | AI (FLOP/B) | L4 ridge 403 (peak) / ~280 (achievable) | A100 80GB ridge 153 |
|---|---|---:|---|---|
| core | 112->256 | 77.9 | memory-bound | memory-bound |
| pad | 170->96 | 61.4 | memory-bound | memory-bound |
| fuse | 352->256 | **148.6** | memory-bound | ~balanced |
| blocks 256 | 256->256 | **128** | memory-bound | memory-bound/balanced |
| actor head | 256->90 | 66.6 | memory-bound | memory-bound |
| critic core | 112->384 | 86.7 | memory-bound | memory-bound |
| critic pad | 170->96 | 61.4 | memory-bound | memory-bound |
| critic fuse | 480->384 | **213.3** | memory-bound | compute-bound-ish |
| critic blocks | 384->384 | **192** | memory-bound | slightly compute-bound |
| critic head | 384->1 | ~1 | purely bandwidth (GEMV-like) | memory-bound |

* **L4/T4 (per forward or backward): every layer is memory-bound**; the best
  layer (critic fuse) has AI 213 < achievable ridge ~280-400. Max achievable
  tensor throughput is AI x BW ≈ 100 x 230 GB/s ≈ **23 TFLOPS**, ~19% of L4's
  121 TFLOPS peak. L4's power cap is not the limit for the MLP: the limiter is
  DRAM traffic from writing/reading each layer's activations (Inductor cannot
  fuse across cuBLAS GEMM boundaries).
* **A100:** ridge is 153 FLOP/B (80GB), so 384-wide layers (192-213) and
  256-wide fuse (148) become roughly compute/balanced-bound; narrower layers
  stay memory-bound. A100 therefore benefits most from launch/Python overhead
  cuts, and gets relatively less from pure byte cuts than L4.
* **T4:** fp32 mode has ridge 25 FLOP/B, so with vector FP32 (8.14 TFLOPS)
  every layer except the tiny critic-head is **compute-bound**; T4 is the one
  GPU where the policy is a true FLOP bottleneck (and fp16 tensor cores would
  change that to memory-bound).
* **Backward** has the same NK/(N+K) AI per layer for each of its two GEMMs
  (grad_input: N->K, grad_weight: M x K x N with different byte balance);
  grad_weight GEMMs for large M are efficient (AI grows with M), grad_input is
  like a forward layer. Overall backward traffic ~2x forward, FLOPs 2x forward,
  so AI stays ~100-190 -> still memory-bound/balanced on L4.

### 3.4 Traffic budget from the shapes (ESTIMATE, order-of-magnitude)

bf16/fp16 activation of a 256-wide layer at 65536 rows = 33.55 MB; 384-wide =
50.33 MB; 90-wide logits = 11.80 MB; `kvp` fp32 = 63.44 MB; `kv` fp32 = 232.8 MB.

* **Rollout policy forward (65536 rows, actor+critic):** GEMM outputs total
  540.5 MB written + read by the next pointwise/GEMM; LN/SiLU/residual
  pointwise outputs ~600 MB written + read; input fp32->bf16 casts ~111 MB.
  With perfect pointwise fusion ~**1.4 GB**; without ~2.4 GB. Add fp16->fp32
  `_packed_seat_obs` casts 108 MB. Use **~1.5-2.5 GB/step**.
* **Extra `model.value` forward (critic only, DCE assumed):** critic share of
  traffic ≈ 0.6-1.0 GB/step; ~109 GFLOPs.
* **pack_kv + q copy + casts:** ~450 MB (pack) + 108 MB (seat obs casts) +
  12.6 MB q copy (some double counted with above) ≈ **0.5 GB/step**.
* **env.step:** kv obs fp32 write 232.8 MB, q 8.4 MB, state 18.6 MB (with
  `--rewards`), terminal snapshot D2D 13.63 MB read + write (27 MB), physics
  loads/stores (~1-2 KB/arena/tick, tens of MB per tick -> ~0.3-0.8 GB/step
  guess, unmeasured), terminal obs for done rows small, flags/rewards small.
  **~0.7-1.2 GB/step**.
* **opponents + PyRewards:** ~0.15-0.3 GB/step GPU traffic plus their own
  kernel/Python counts.
* **Rollout total: ~3.3-4.5 GB/step**, i.e. **~105-145 GB/update** at T=32.
  At L4 achievable 220 GB/s -> **15-20 ms/step memory floor** -> 0.48-0.64 s
  per update just for memory, before launch gaps/sync/Python/opponents.
* **PPO iteration (32768 rows):** gather+casts ~0.07 GB; fwd activations
  0.7-1.2 GB; bwd ~1.4-2.4 GB; clip+AdamW ~0.06 GB -> **~2.0-3.4 GB/iter**
  -> **256-435 GB/update** at 128 iters. At 220 GB/s -> **8-15 ms/iter
  memory floor**; measured is **~15.6-17.2 ms/iter** (section 4). This is a
  close match: PPO on L4 is memory-bandwidth-bound plus 1-3 ms Python/launch
  overhead per iteration.

### 3.5 Verdict per part

| part | L4 | T4 (fp32 fallback) | A100 80GB |
|---|---|---|---|
| rollout policy forward | memory-bound (AI 60-213 < 403) | compute-bound (AI >> 25) | balanced/memory-bound |
| extra value forward | pure duplicate memory traffic | duplicate compute (fp32) | duplicate small compute + memory |
| pack_kv / casts / obs kv write | memory-bound (400-600 MB/step) | memory-bound (same GB/s) | memory-bound, small ms share |
| env.step physics | launch/memory (small) | launch/memory (small vs fp32 MLP) | launch-bound |
| PPO fwd+bwd per minibatch | memory-bound + launch | **compute-bound** (3.5-3.9 s FLOP floor at peak, realistically 5-8 s) | balanced; launch/Python overhead becomes large share |
| Python per rollout step (~35-50 launches + sync) | 0.5-3 ms/step exposed (estimate) | smaller relative share | **dominant** once GPU work shrinks to <0.1 s/update |
| Python per PPO iteration | 1.5-3.5 ms/iter | 1.5-3.5 ms of 30-60 ms | 1.5-3.5 ms of ~8-12 ms GPU -> large share |
| eval/save | untimed, 4-15% real wall | 2-6% real wall | 15-35% real wall (update ~0.9-1.2 s) |

Cross-check of achieved throughput at measured L4 timings:
PPO: 246.57 GFLOP / 16.4 ms = **15.0 TFLOPS effective** = 12.4% of 121 peak;
if ~2.5 GB/iter in 16.4 ms -> 152 GB/s effective (51% of peak) — consistent
with a memory-bound mixed kernel stream with launch gaps.
Rollout: (164.4+109.3) GFLOP/step / 65.5 ms = **4.2 TFLOPS effective**; if
4 GB/step / 65.5 ms = 61 GB/s effective (20% of peak) — **there is a 3-5x gap
between the measured rollout step (65.5 ms) and the ~13-25 ms memory/launch
model.** That gap is the single most important thing to measure (section 6):
candidates are (a) host-sync bubble at line 299 serialising Python dispatch
with GPU for the whole step, (b) `--rewards`/`--nexto`/`--qm`/snapshot costs
in the actual run (the user's run is the D3 config, almost surely launched with
`--rewards configs/rewards_d3.toml --nexto ...`), (c) achieved bandwidth far
below peak on power-capped L4, (d) Colab 2-vCPU Python overhead (~30-50 eager
dispatches + compiled-wrapper guard checks). QM (section 5.7) and the reward
stack are the strongest candidates for (b).

---

## 4. Numeric mapping of roll/e2e to seconds (MEASURED-derived)

`batch_steps = T*N*2 = 32*32768*2 = 2,097,152`; `roll_sps = batch/(t_roll-t0)`,
`total_sps = batch/(t1-t0)` (lines 860-863).

| reading | roll M/s | e2e M/s | roll s/update | e2e s/update | PPO part s | per rollout step (T=32) | per minibatch iter (128 iters) | per iter at 114 iters |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| U335/430/530 | 1.06-1.08 | 0.51 | 1.94-1.98 | 4.11 | 2.13-2.17 | 61-62 ms | 16.6-17.0 ms | 18.7-19.0 ms |
| U380 | 0.93 | 0.48 | 2.25 | 4.37 | 2.11 | 70 ms | 16.5 ms | 18.5 ms |
| U445-470 | 0.95-0.96 | 0.48 | 2.18-2.21 | 4.37 | 2.16-2.19 | 68-69 ms | 16.9-17.1 ms | 19.0-19.2 ms |
| U600 | 0.97-1.00 | 0.49 | 2.10-2.16 | 4.28 | 2.12-2.18 | 66-68 ms | 16.6-17.0 ms | 18.6-19.1 ms |

(114-iteration column applies to current HEAD default with pool exclusion;
102-iteration with `--nexto --qm` gives 20.8-21.4 ms/iter.)

Key ratio: PPO part ≈ roll part in every row (48-52% each). Rollout =
32 x (policy act forward + ~50% chance extra value forward ~~every step~~ +
pack/casts + env.step + opponents/rewards + Python) = 62-70 ms per step;
PPO = 102-128 x (32768-row compiled fwd+bwd+clip+AdamW) = 17-21 ms each.

Restart effect (5-10% faster right after restart, settles): consistent with
L4 clock/power-throttling and/or CUDA allocator/cache state; both roll and PPO
shift together, so it is a GPU-clock/thermal or host-load effect, not code.

---

## 5. Concrete waste found in the code, with predicted e2e gains

Percentages are of **e2e agent-steps/s** unless stated. "saves" = ESTIMATE of
ms per update on L4 unless noted; predictions are ranges because the measured
rollout budget has an unresolved 3-5x gap. Baseline on L4: 4.2 s/update
(2.1 s roll + 2.1 s PPO). For T4 baseline assume ~7.5-10 s/update
(compute-bound fp32); for A100-80GB assume ~0.8-1.1 s/update (overhead-bound).
T=64 --high-vram has the same per-step/per-iter times; percentages scale with
the same share.

### 5.1 `bool(out.truncated.any())` host sync + full terminal-value forward every rollout step (lines 299-302)

Code:

```python
if env.collect_final_obs and bool(out.truncated.any()):
    with torch.amp.autocast(...):
        v_term = model.value(_seat_obs(env.terminal_obs)).reshape(n, 2)
    buf.next_values[t].copy_(v_term)
```

Truncation fires on `max_steps_since_touch=225` steps or `max_episode_steps=900`
(`rl_trainer.py` doc lines 12-16). With 32768 arenas, if the per-arena-step
truncation hazard is p, expected truncations/step = 32768 p; `any()` is true
whenever p > ~3e-5/step (one truncation per ~1000 steps across the whole
batch). In practice `any()` is true nearly every step, so the second forward
runs ~32x/update, and every step pays a GPU->host sync that drains the
pipeline and exposes the whole Python dispatch of the next step.

Waste:
1. the extra forward: critic-only FLOPs 109.3 GFLOP/step, 3.5 TFLOP/update,
   ~0.6-1.0 GB/step -> memory-bound cost ~2.7-4.5 ms/step at 220 GB/s, plus
   ~10-25 launches/step; 32 steps -> **~90-160 ms/update** at memory roofline,
   more if achieved BW is lower or Inductor does not DCE the actor trunk
   (worst case full forward 164 GFLOP, 1.5-2.5 GB -> ~0.4 s/update).
2. the sync bubble: CPU waits for env.step+forward, then launches ~40-60 ops
   with GPU idle; exposed Python+launch 0.5-3 ms/step -> **16-96 ms/update**.

Fix: (a) make `value` critic-only explicitly (a `forward_value` method that
never touches actor blocks; don't rely on Inductor DCE); (b) stop asking the
host every step. Zero-sync variants: run the critic forward on a
**fixed-capacity gather** of truncated rows only: `flat =
torch.nonzero(out.truncated, as_tuple=False).flatten()` is device-only; to keep
shapes static without a host read, gather the first C rows of the done set via
a fixed-size `topk`/masked select on the bool mask, run critic on C x 2 rows,
scatter back with `index_copy_` gated by the mask (rows beyond the true count
are masked out). C=1024 rows costs 0.05% of the current forward. Or defer
truncation bootstraps to PPO time: store `out.truncated` only, and at PPO
time recompute V(terminal_obs) for truncated rows — requires storing terminal
obs for truncated rows (memory) or re-simulating; the gather variant is
simpler. (c) if one keeps the forward, at least make `value` critic-only.

Predicted e2e gain:
* L4: **+3-8%** (0.13-0.34 s/update), central ~5%.
* T4: **+5-10%** (fp32 critic forward ~22 ms/step at 5 TFLOPS effective ->
  ~0.7 s/update of ~8 s; sync bubble 0.5-2%): **+6-11%**.
* A100-80GB: **+6-15%** (critic forward ~1.5-2 ms/step -> 50-65 ms of ~0.95 s;
  sync bubble 16-96 ms -> 2-10% since update is short): **+7-16%**.
Effort: medium (critic-only value is easy; zero-sync truncated gather needs a
unit test). Risk: low-medium (must preserve exact V(terminal_obs) for truncated
rows; `tests/test_train_d3.py::RolloutBootstrapTest` is the reference; on
current HEAD the test uses FakeModel with only `.value`, so adding a new method
needs a fallback). Validation: run the CPU test; on L4 compare
`profile_train.py`/nsys kernel list before/after, confirm `value` kernels
disappear from the steady step, GAE parity for a forced-truncation rollout,
then roll M/s.

### 5.2 fp16 -> fp32 -> bf16 double casts in both hot paths (lines 199-206, 224, 97-99)

`_packed_seat_obs` (rollout) and `ppo_minibatch_loss` (PPO) do
`buf.q[t].reshape(...).float()` and `.float()` on the fp16 `kvp`; inside
autocast bf16 the first GEMMs cast them again to bf16. Meanwhile `_features`
(torch.where on tokens/pads, vector_norm, sub, cat) runs in fp32 because
autocast does not downcast those ops. Traffic: rollout ~108 MB/step casts +
~0.3-0.5 GB/step fp32 feature intermediates; PPO ~36 MB/iter casts + ~100-200
MB/iter fp32 feature intermediates. Over an update: ~7-12 GB (roll) + ~15-25 GB
(PPO) of ~400 GB total -> 5-9% of bytes and ~6-10 extra kernels/step & /iter.

Fix: on bf16-capable GPUs store `OBS_DTYPE = torch.bfloat16` (same 2 bytes,
same rounding semantics: policy acts on the same rounded obs it trains on) and
drop `.float()`; or keep fp16 buffer and cast once to bf16 in a fused kernel;
move `_features` to compute dtype. On T4 keep fp16 buffer + fp32 (correct as
is).

Predicted e2e gain: L4 **+3-6%**; A100 **+3-7%**; T4 **0%** (fp32 is required;
changing OBS_DTYPE to bf16 on T4 would be worse). Effort low-medium. Risk
medium (numerical: bf16 has 7 mantissa bits vs fp16 10; the obs values are
O(1) so bf16 is acceptable and matches what GEMMs already saw after cast —
must verify ratios/logp parity and a short training A/B). Validation:
`tests/test_d3_bot.py` parity, exact logp equality when acting on the rounded
obs, 50-update A/B on L4 vs control.

### 5.3 PPO minibatch size / number of optimizer iterations (lines 356-374)

Per-iteration fixed costs (randperm index path, gather launch, Python guard
checks, autograd engine, `clip_grad_norm_` Python over 36 tensors, fused AdamW
dispatch, stats stack/clone, kernel launch gaps ~50-100 launches) are
**~1.5-3.5 ms/iteration** on Colab's 2 vCPUs (ESTIMATE). Measured 16.4 ms/iter
at mb=32768. Doubling mb to 65536 halves iterations (128 -> 64; 114 -> 57):
saves 64 x (1.5-3.5) = **96-224 ms/update**. Quadrupling to 131072 -> 32 iters
(28 with pool): saves 96 x (1.5-3.5) = **144-336 ms/update**; plus larger M
improves GEMM efficiency for the 112->256/170->96 layers (more reuse of the
tiny weights, better tensor-core occupancy), maybe another 0.5-1.5 ms/iter ->
total **0.2-0.45 s/update**. `tools/profile_rollout.py:89,111-114` already
sweeps minibatches 32768/131072/262144: use that.

Note: `--minibatch-size 131072` also changes the number of Adam updates per
update from 102-128 to 26-32 at epochs=2. Correctness/training dynamics change
(fewer, larger steps; KL per iteration similar per sample). Compensate by
raising epochs to 4-8 if sample reuse per update matters, at proportional PPO
cost (trade-off).

Predicted e2e gain: L4 **+4-9%** (mb 65536: 2.3-5.3%; mb 131072: 3.4-8%); T4
**+2-5%** (overhead is a smaller share of 30-60 ms fp32 iterations; GEMM
efficiency gain included); A100-80GB **+15-35%** (overhead is 25-45% of PPO
time there). Effort low (flag exists). Risk medium (learning dynamics).
Validation: L4 A/B on eval metrics/ELO at equal total agent-steps, watch
kl/clip-fraction and reward curves; no code change needed to test.

### 5.4 CUDA-graph regression mechanism and the fix (lines 106-120, 265-266, 363-364; commit `f4ab569`)

MEASURED: graphs on 0.63 M/s e2e vs off 1.05 M/s at `f4ab569`. Mechanism
(ESTIMATE, exact bytes): in `ppo_minibatch_loss` the gather `b_adv = b_adv[idx]`
(and `b_q[idx]`, `b_kvp[idx]`, ...) is **inside** the compiled region. When
`torch.compile` uses cudagraphs (`mode="reduce-overhead"`), every call copies
**all graph inputs** into static buffers. The graph inputs are the whole
rollout buffers: `b_q` 134.2 MB + `b_kvp` **1015 MB** + `b_act` 16.8 MB +
`b_logp` 8.4 MB + `b_adv` 8.4 MB + `b_ret` 8.4 MB + `idx` 0.26 MB ≈ **1.19 GB
copied per minibatch** = 2.38 GB read+write traffic. x 128 iterations = 305 GB
extra/update; at ~230 GB/s = **1.33 s/update** — the measured regression is
+1.33 s/update (3.33 s vs 2.00 s). The commit's wording "re-copies the whole
advantage buffer" understates it: the 8.4 MB advantage buffer is only 0.7% of
the copied bytes; the 1.015 GB `kvp` buffer is the bulk.

Fix: hoist the per-minibatch gather/cast out of the graph (compute `mb_q =
b_q[idx]`, `mb_kvp = b_kvp[idx]`, `mb_adv = b_adv[idx]`, `mb_act = b_act[idx]`,
`mb_logp = b_logp[idx]`, `mb_ret = b_ret[idx]` in eager before the compiled
call; pass only minibatch-sized tensors). Graph inputs then total ~19 MB
(fp32) or ~16 MB (bf16) -> copies 128 x ~32 MB = 4 GB -> ~0.02 s/update. Then
cudagraphs can be re-enabled for the PPO loss and (separately) for
`act_and_value` (its graph inputs are just `mb_obs` ~70 MB fp16->fp32? for
rollout: q fp32 8.4 MB + kvp fp32 63.4 MB = 72 MB copied per step if passed
fp32; make `_packed_seat_obs` output bf16 or move casts outside to halve).
Rollout graph input copy 72 MB x 32 = 2.3 GB -> ~0.01 s; benefit is removing
launch gaps of ~30 kernels/step. Also note `CompiledPolicy.value` is compiled
**without** `mode=hot` even when `cudagraphs=True` (line 111), and the
`torch.compile(model.value)` separate graph recompiles; split CUDA-graph
control per method (rollout-only graphs on L4 where commit says "no rollout
gain" on power-capped L4 measured, but likely useful on A100; PPO-loss graphs
only after the hoist fix).

Predicted e2e gain (from the hoist + re-enable graphs, relative to today's
non-graphed code): L4 **+2-6%**; T4 **+1-4%**; A100-80GB **+8-18%** (rollout +
PPO launch gaps and Python wrapper overhead shrink). Effort medium. Risk
medium (cudagraph trees require static shapes and careful mutation handling;
the `.clone()` in stats exists for this reason — keep it when graphed).
Validation: L4 A/B e2e with `--cudagraphs` before/after hoist; nsys check that
no 1 GB `copy_` appears per iteration; unit test PPO loss equality eager vs
graphed.

### 5.5 `pack_kv` / fp32 obs kv traffic (lines 263, `rl_arch.py:42-46`; env obs spec)

`pack_kv` per step: toks read 18.9 MB, pad gather from fp32 kv (~107-214 MB of
sectors touched), write pads fp32 44.6 MB, cat write 63.4 MB (reads 63.4),
fp16 cast read 63.4/write 31.7 -> **~390-500 MB/step**. Then `_packed_seat_obs`
casts the fp16 packed buffer back to fp32 (31.7 R + 63.4 W). Separately env.step
writes the full fp32 kv [N,2,37,24] = **232.8 MB/step** only for the policy to
throw away 26 of 37 tokens and 19 of 24 fields per token.

Fixes, in increasing effort:
* `pack_kv_compiled = torch.compile(pack_kv, dynamic=False)` or a fused Triton
  kernel for gather+cat+fp16 cast: traffic drops to ~toks+selected pad sectors
  read + fp16 write 31.7 MB ≈ 160-265 MB/step, saves **~200-250 MB/step**
  (6-8 GB/update) and 3-4 kernels/step. L4 **+1.5-3%**, A100 **+0.5-1.5%**,
  T4 **+1-2%**. Effort low, risk low (same rounding; test pack_kv parity with
  existing tests). Note `rl_arch.py:44-45` advanced indexing is the slow part;
  a compiled index_select on dims + cat is enough.
* Request a compact obs output from the env (new obs spec that emits only the
  242 packed fields per seat, ideally fp16): removes the 232.8 MB fp32 kv
  write from env.step and the whole pack_kv read (saves ~400-450 MB/step ≈
  13-15 GB/update ~10-12% of rollout bytes). L4 **+3-6%**, T4 **+2-4%**,
  A100 **+1-2%**. Effort high (C++ obs spec/lowering + schema + tests), risk
  medium (obs parity gate `tools/check_obs_parity.py`). Validation: parity test
  nexto obs vs old full obs for packed fields, nsys DRAM bytes per step.

### 5.6 Policy forward computed for opponent-controlled orange rows that are discarded (lines 268, 271-275, 751, 190-191, 345-348)

With default `pool_frac=0.2` (and +0.1 Nexto +0.1 QM), the learner's
`act_and_value` is run on all 65536 rows including orange rows of arenas
`[0, n_arenas)`; those rows' actions are **overwritten** in the opponent loop
(271-275), their logp/values are stored but later excluded from PPO by
`valid_idx` (never gathered into a minibatch). With `--nexto --qm` that is
13,108 of 65,536 rows = **20.0%** of every rollout forward; default pool-only
is 6,554/65,536 = 10.0%. Fix: build a gather index of trainable rows, run the
policy on `[n_train_rows]` (52428 or 58982), scatter the learner actions into
an int64 `act_2d` buffer (fill opponent slots after). Saves 20% of the rollout
act forward (~0.28-0.5 GB/step, 33 GFLOP/step) -> **~1.5-3.5 ms/step** at
L4 memory roofline (48-112 ms/update) + smaller if extra value forward also
restricted. Note RNG: `torch.rand_like(logp_all)` on fewer rows changes the
Gumbel draws for all rows relative to the old run (statistically identical,
not bitwise-reproducible vs old); acceptable for training but note it.

Predicted e2e gain: L4 **+1.5-3%** (pool only 10% -> +0.8-1.8%), T4
**+2-4%** (compute-bound -> full 20% FLOP saving -> up to ~3-5% of total e2e),
A100 **+0.5-1.5%**. Effort medium. Risk low-medium (index bookkeeping, action
order, RNG stream). Validation: unit test that non-excluded rows' actions,
logp, values are identical given the same RNG seed by comparing with a
fixed-generator run; check `valid_idx` equivalence; speed A/B.

### 5.7 Opponent forwards: QM (`python/qm_opponent.py`), Nexto (`nexto_opponent.py`), snapshot (`SnapshotActor`, lines 133-143)

* **QM**: `self._decide = torch.vmap(lambda p,s,b,pd,g: self.net(p,s,b,pd,g,self.rows))`
  (line 99) where `self.net` is `OnnxTorch` (`python/onnx_torch.py`): a Python
  interpreter over ONNX nodes (`forward` loops `self.nodes` and calls
  `getattr(self, "_"+op)(...)` per node, lines 85-95, dozens of ops like
  Gemm/MatMul/LayerNormalization/Gather/CumSum). Under `vmap`, every node
  incurs Python dispatch + vmap batching-rule overhead on [3277,...] tensors,
  in **every rollout step and every eval step**. In addition `tables(raw)`
  (lines 118-188) allocates ~15 tensors per step including `torch.zeros((m,8,56))`
  and `torch.zeros((m,8,29))` and stack/cat ops. I could not see the user's
  ONNX file (external policy dir), so the node count is unknown; a typical
  QuestionMark 1v1 policy has O(50-200) nodes -> ESTIMATE **5-40 ms/step**
  (160-1280 ms/update) if `--qm` was used. With the per-step sync at line 299
  this CPU time is fully exposed.
  Fix: wrap `self._decide = torch.compile(torch.vmap(...), dynamic=False)`
  (first call per shape compiles; shapes fixed m = n_qm in rollout, 256 in
  eval), or bypass vmap and batch natively, or trace/export the ONNX to a
  torch.compile-friendly module; compile `tables` too. Predicted e2e gain if
  `--qm` is in use: L4 **+4-25%** (central ~10%), T4 **+2-12%**, A100
  **+15-50%** (CPU overhead dominates a ~1 s update). Effort low-medium. Risk
  medium (dynamo graph breaks on OnnxTorch shape/int ops; `torch.compile` on
  vmap of a Python interpreter may need `torch._dynamo.config.capture_scalar_outputs`
  or fall back; test numerics vs eager). Validation: parity
  `tests/test_qm_opponent.py` + action equality; time `opp.act_obs` alone on
  GPU with CUDA events; `py-spy`/nsys CPU sampling per rollout step.
* **QM `observe`/`reset_where`**: `table[act_2d.long()]` gather [3277,8] and 3
  tiny elementwise ops — negligible (<0.1 ms/step).
* **Snapshot actor** (20% arenas -> 6554 rows): `SnapshotActor.act` runs the
  **raw eager** `model.act_and_value` under autocast in
  `collect_rollout_fast` (lines 141-143), computing both actor and critic and
  sampling Gumbel, while only the argmax action is needed; and it is not
  compiled. Eager launches ~50 kernels/step -> ESTIMATE **0.5-2 ms/step**
  (16-64 ms/update) + wasted critic FLOPs (~54.7 GFLOPs x 6554/32768 = 10.9
  GFLOP per step). Fix: cache `torch.compile(lambda q,k: model.forward_all(...)[0].argmax(-1))`
  per snapshot (or a critic-free actor forward), evaluate at bf16 directly
  without `.float()` casts. Predicted L4 **+0.3-1.2%**, A100 **+1-3%**, T4
  **+0.2-0.8%**. Effort low, risk low (argmax identical if deterministic;
  stochastic sampling not needed for opponent strength). Validation: action
  equality; kernel trace per step.
* **Nexto** (`nexto_opponent.py:56-68`): TorchScript actor on 3277 rows; `.float()`
  on already-fp32 inputs; allocates a zeros mask [b,37] per step. Unknown
  externally-supplied model but typical Nexto is small; TorchScript launches
  many kernels -> ESTIMATE **1-5 ms/step** (32-160 ms/update). Fix: freeze the
  TorchScript module and export via `torch.export`/ONNX to a compiled callable;
  hoist mask allocation. Predicted L4 **+0.8-3.8%**, T4 **+0.3-1.5%**, A100
  **+3-10%**. Effort medium, risk low-medium. Validation: argmax equality,
  timing with CUDA events.
* **Note**: if the user's run used only `--rewards` (no `--nexto/--qm`),
  snapshot pool (20% arenas) is still always active from HEAD `ee3ceb7`.

### 5.8 Python reward stack + PyRewards (lines 146-159, 285-286; `rewards/stack.py`, `rewards/state.py`, `configs/rewards_d3.toml`)

`--rewards configs/rewards_d3.toml` sets `device_rewards=false` (all device
terms zeroed via `set_reward_weights`, line 823-824, though `rl_finalize_kernel`
still evaluates the 10-term device reward with zero weights) and adds a `state`
obs output [N,2,71] fp32 (18.6 MB/step written by obs scalar kernel; terminal
state too for done rows). 21 `[[term]]` entries are instantiated; **all 21 are
evaluated every step regardless of weight** (weight multiply happens after
`raw_values`, `stack.py:162-173`), using `RewardContext` views over `prev`,
`cur`, `terminated`, `truncated`. Compiled with `torch.compile(_step_eager,
dynamic=False)` (line 144) -> inductor fuses into a graph of maybe 10-30
kernels. GPU bytes ~110-160 MB/step (PyRewards where + prev copy + stack reads
+ `_acc += means`). Python per step: ~8 torch ops + compiled call + `add_` +
`_acc += means` + `_acc_steps += 1` (~0.2-0.6 ms CPU).
Predicted cost: GPU **~0.7-1.2 ms/step** + CPU 0.2-0.6 ms/step -> 29-58
ms/update -> **0.7-1.4% e2e on L4**; A100 CPU-bound share 1-3%; T4 0.4-0.9%.
Fix options:
* skip weight-0 terms at compile/trace time (the graph still computes `touch`,
  `face_ball`, `goal`, etc. even when their weight is 0 at the current stage;
  weights change only at stage gates via `set_stage`, so a per-stage
  recompiled graph or a `torch.where(weight != 0, ...)` on the Python side
  requires knowing weights on host — `set_stage` already runs on host, so
  rebuild a term subset per stage: start stage has 7 active of 21 terms,
  outplay 13 of 21) -> cuts ~40-65% of reward GPU/Python work.
* fused custom reward kernel (or add terms back to the C++ device reward
  evaluator in `include/rsc/rl_reward.h`, `rl_finalize_kernel`) -> eliminates
  the 18.6 MB `state` write + PyRewards 110-160 MB/step + ~20 kernels, leaving
  only a small H2D on stage change. L4 **+2-4%**, T4 **+1-2.5%**, A100
  **+2-5%**; effort high (reward parity tests `tests/test_rewards.py`,
  `tools/check_reward_state.py`), risk medium-high (bit-level reward changes
  alter learning).
* avoid the 18.6 MB `torch.where` allocation each step by preallocating `cur`
  and using `torch.where(..., out=cur)`; trivial ~0.1-0.3 ms/step.
Effort low for per-stage term pruning; risk low-medium (must reproduce exact
weighted sums). Validation: `tests/test_rewards.py`, compare `pop_breakdown`
and total rewards vs old for 50 steps, then A/B e2e.

### 5.9 Return normalizer and GAE loop (train_tools.py:93-106; rl_trainer.py:619-730)

`normalize_`: fp64 `self.ret` [N,2] (512 KB) x T=32 eager loop with ~8 kernels
per step (mul, `.double()` cast, add, write `rets[t]`, `done[t].bool()`,
`unsqueeze`, `zeros_like`, `torch.where`) = ~256 kernels; then `_update(rets)`
over 16.8 MB fp64 (mean + var two-pass ~50 MB) and `rewards.div_().clamp_()`
over 8.4 MB fp32. Total ~170-200 MB + ~260 launches -> ESTIMATE **1.5-3 ms**
per update (T=32; ~3-6 ms at T=64). GAE eager loop: 32 x ~8-10 kernels = ~300
launches, ~100-150 MB -> **0.7-1.5 ms**. Combined <0.15% of e2e on L4. Not
worth prioritizing except `torch.compile`ing the GAE loop / normalizer if
going for the last 0.1-0.3%; risk low. (The fp64 return accumulator is
deliberate precision for a running scalar, keep it or use fp32 with care.)

### 5.10 Gradient clip, stats clone, misc micro (lines 371, 374, 240-241)

* `clip_grad_norm_` per iteration: `_foreach_norm` over ~36 tensors (all fp32
  CUDA) -> 1-2 kernels; host Python loops; foreach mul -> ~4-8 kernels, GPU
  ~0.05-0.15 ms, Python ~0.1-0.25 ms -> 13-32 ms/update (**0.3-0.8% e2e L4**;
  A100 1-3%). Fusing clipping into the optimizer kernel or using
  `torch.nn.utils.clip_grads_with_norm_` saves little; skipping clip is a
  training change (risk medium). Low priority.
* `torch.stack((pg,vf,ent,kl)).clone()`: when cudagraphs off, `pg/vf/ent/kl`
  are fresh tensors per call; `.clone()` is a redundant kernel + allocation
  (128 per update). Negligible GPU (<0.05%) but remove when graphs are off.
* `_rounded(cur_obs)` then `_seat_obs` double-casts the final bootstrap obs
  fp32->fp16->fp32 (one 65536-row cast pair once/update, ~0.1 ms).
* `entropy = -(logp_all.exp()*logp_all).sum(-1)` on fp32 [32768,90] (11.8 MB)
  and `logits.float()` cast: ~35-50 MB/iter (~2% of iteration traffic); a fused
  softmax+logp+entropy kernel or bf16 compute would save ~0.05-0.15 ms/iter ->
  6-20 ms/update (**0.15-0.5% e2e**). Effort medium, risk low.
* `buf.actions` int64 (16.8 MB) + binding int64 staging copy of 0.52 MB/step:
  store int32 actions (env supports int32 `launch_rl_decode_actions`,
  `rl_kernel.cu:323-331`) halves buffer and copy; ~0.05% e2e. Trivial.
* `buf.next_values[t].zero_()` each step + final `torch.where` over [T,N,2]:
  ~0.3 MB/step, negligible; could store only truncated values in a sparse
  buffer with 5.1.
* `torch.cuda.synchronize()` at line 821 before `t0`: outside metric, adds
  real wall time equal to one fence; negligible (~0.05 ms).

### 5.11 torch.compile modes / whole-model compilation

Currently `CompiledPolicy` compiles three separate entry points in default
mode (`act_and_value` mode None, `value` mode None, `evaluate_actions_and_value`
default, `ppo_loss` default) (lines 106-120). Default mode already fuses
pointwise ops and uses cuBLAS for GEMMs; `_features` ops (where/flip/cat/
vector_norm) are compiled inside. Options: `mode="max-autotune"` or
`max-autotune-no-cudagraphs` for `ppo_loss`/`evaluate_actions_and_value`
(cuBLASLt/Triton GEMM autotuning; our GEMMs M=32768/65536, K=96-480, N=1-384
so tuning can pick better tilings than cuBLAS defaults for odd shapes like
170->96 and 256->90), `torch._inductor.config.coordinate_descent_tuning=True`,
and compiling the *whole* `StrikerNet.forward_all` once rather than four
entry points (avoids separate guards/graphs, enables cross-method weight
layout reuse). Expected: L4 **+1-6%** (memory-bound so autotune helps mainly
fused epilogues/odd GEMMs; cudagraph part covered in 5.4), T4 **+0-5%**
(sm_75 Triton templates weaker, long compile), A100 **+5-12%** (launch
reduction + autotuned GEMMs). Effort low-medium; risk low-medium (numerical
within tolerance, compile time); validation: L4 `profile_train.py` per-phase
table before/after, correctness tests.

### 5.12 Architectural trade-off (not waste, but the biggest lever): separate 384x2 critic

`critic_d_model=384, critic_blocks=2` makes the critic **66.5% of forward
FLOPs** and 836k of 1.26M params; the comment (lines 183-184) says it exists
so value-loss gradients do not interfere with policy features. It is a
deliberate quality choice, not provably wasteful. For reference, critic at
256x2 would have MAC/row 28,672(core 112->256)+16,320+90,112(fuse 352->256)+
262,144(blocks)+256 = 397,504 vs 833,856 -> total MAC/row 817,792 vs
1,254,144 = **-34.8% FLOPs**; params ~0.80M vs 1.26M; forward/backward traffic
~-28-33%. Critic 256x1 (aa5987b's "256x1") would be MAC 397,504 - 131,072 =
266,432 -> total 686,720 (-45%). Sharing the encoder (critic_d_model=0) gives
critic trunk on actor features: total MAC = actor 420,288 + critic blocks
262,144 + head 256 = 682,688 (-45.6%).
Predicted e2e gain: `--critic-d-model 256` (2 blocks): L4 **+12-22%**, T4
**+15-25%**, A100 **+8-15%**; 256x1: L4 **+18-30%**, T4 **+22-35%**, A100
**+12-20%**. Effort low (flag exists), risk **high for learning quality**
(must A/B eval metrics). Validation: equal-steps eval curves (goals/min,
win_vs_nexto, Elo) on L4; not a correctness risk.

### 5.13 Real-wall-only overhead: eval and checkpointing (lines 890-1016, 381-519, 522-560, 144-159 train_tools.py)

Not in roll/e2e but in user-visible wall time. Every `eval_interval=25`
updates: `evaluate_policy(eval_env, raw_m, prev_snapshot, steps=450)` (eager
raw model, 256 arenas), plus vs Nexto if `--nexto`, plus vs QM if `--qm`, plus
vs pool snapshot -> up to **4 x 450 = 1800 env steps**; each step: eager
uncompiled model forward (outside autocast for `opponent is None`? it is inside
autocast at 477), `_extract_nexto_kinematics` (~40 Python ops incl atan2/cos/
sin/stack on [256,2,...]), **~10 `.item()` host syncs** (lines 442-445, 453-455,
464, 470-472), `opponent` torchscript/QM/raw forward. ESTIMATE per step
3-10 ms -> **5-18 s per eval round**; every 25 updates -> **0.2-0.7 s/update
amortised (5-17% of real wall time on L4)**. Plus `_save_checkpoint` every 25
updates (model 5 MB + optimizer states ~10-15 MB + pool snapshots: 8 (default)
or **32 (--high-vram)** x ~5 MB = up to 160 MB serialized to Drive every 25
updates; ESTIMATE 2-10 s with high-vram pool; 0.08-0.4 s/update), `prev_snapshot
= copy.deepcopy(raw_m)` every eval (GPU copy, trivial), `pool.add` every 50
updates.
Fixes: (a) accumulate eval hit counts in GPU tensors and do one `.item()` per
`evaluate_policy` call instead of ~4500; (b) expose compiled methods from
`CompiledPolicy` for eval too (or compile `raw_m.act_and_value` once and reuse
for eval and snapshot actors); (c) reduce eval steps or evaluate opponents on
alternate evals; (d) skip serializing pool snapshots on every save (save them
only with periodic `update_XXXXXX.pt` snapshots or keep only learner model +
Elo, or store snapshots as fp16); avoid saving on eval updates that are not
best except periodic.
Predicted real-wall gain: L4 **+5-15%** (not reflected in printed e2e),
T4 **+2-6%**, A100-80GB **+15-35%** (update ~0.9 s). Effort low (a), medium
(b,d). Risk low (logging/checkpoint only; must keep resume compatibility).
Validation: measure `time.perf_counter()` around eval/save blocks on L4; compare
wall-clock per 100 updates with `t=` printed.

### 5.14 T4-specific: enable fp16 tensor cores (AMP fp16 + GradScaler)

On T4 `torch.cuda.is_bf16_supported()` is False -> `amp_dtype=None` (lines
635-637) and `torch.amp.autocast` disabled -> every GEMM runs in fp32 at
8.14 TFLOPS peak (ridge 25 FLOP/B -> compute-bound). FP16 tensor cores are
65 TFLOPS dense (8x). Fix: add `--amp-dtype fp16` path: autocast fp16 +
`torch.cuda.amp.GradScaler` for the PPO backward (loss scaling, unscale before
clip, scaler.step), keep optimizer states fp32 and LayerNorm/softmax/logp in
fp32 (autocast already does this). Rollout inference needs no scaler.
Predicted T4 gain: PPO fp32 FLOP floor 3.45-3.88 s/update at peak -> fp16
tensor memory-bound floor ~0.45-0.7 s; realistically PPO 6-8 s -> 1.2-2 s;
rollout policy 1.3 s -> 0.3-0.5 s. Total T4 e2e **2.5-4x (+150-300%)**,
e.g. 0.25 -> 0.6-1.0 M/s. Effort medium; risk medium (fp16 overflow/underflow
in logits/entropy, loss-scale tuning on first steps; test parity for 100
updates with bf16 L4 run). Not applicable to L4/A100 (already bf16 tensor
cores). Validation: T4 short run, compare loss/KL/grad-scale, eval parity.

### 5.15 `tools/profile_train.py` / `profile_rollout.py` caveats (measurement gap)

`profile_train.py` at HEAD is **stale** vs the trainer and will under-report:
* line 136: `n_blocks` default **1** whereas trainer default is 2; line 140:
  `td.StrikerNet(d_model, d_pad, n_blocks)` omits `critic_d_model=384,
  critic_blocks=2` -> builds the shared-critic 256-wide model (~0.42M params
  vs 1.26M, ~31% of the FLOPs/traffic of the real default model);
* `rollout()` (49-89) omits opponents (Nexto/QM/SnapshotActor), `PyRewards`,
  `reset_where`, `raw_rew_mean .item()`, and normalizer; uses `torch.no_grad()`
  around model calls; `ppo()` (92-124) omits `valid_idx` (assumes full batch,
  64 iters/epoch) and normalizer, and builds `b_adv` normalization over the
  full batch.
* `profile_rollout.py` is older still: it copies `buf.kv` (which does not exist
  on `RolloutStorage` now — the attribute is `kvp`) and calls
  `model.act_and_value(_seat_obs(...))` with a 384/2 shared-critic net, so it
  will crash or mis-time; and it times model-only train steps at mb sizes.
Recommendation: first fix `profile_train.py` to instantiate the real default
net (`n_blocks=2, critic_d_model=384, critic_blocks=2`), pass `opponents` and
`py_rewards` from the trainer's `main`, or better add optional phase toggles
(`--nexto`, `--qm`, `--rewards`, `--pool-frac`) and CUDA-event brackets around
each opponent/reward-policy segment. Also use `nsys profile --cuda-graph-trace=node`
or torch profiler with `record_shapes=True` for one update to get the true
per-kernel list; ncu for DRAM throughput of `act_and_value` and of the PPO
fwd+bwd kernels. This measurement is required to close the 3-5x rollout gap
(section 3.5) before trusting the smaller percentages.

---

## 6. Ordered optimization table (e2e % predicted per GPU)

Ordering = expected value (predicted central e2e gain / effort). Ranges are
ESTIMATES from section 5; "cfg" notes whether the gain needs `--nexto/--qm`
or `--rewards`. Baseline assumptions: L4 4.2 s/update (2.1 roll + 2.1 PPO);
T4 ~8 s/update (fp32 compute-bound); A100-80GB ~0.95 s/update (overhead-bound).

| # | change | what it saves per update (L4 ESTIMATE) | L4 e2e % | T4 e2e % | A100 e2e % | effort | risk | validation |
|---|---|---|---|---|---|---|---|---|
| 1 | Remove per-step `bool(truncated.any())` sync; critic-only `forward_value`; fixed-capacity gather of truncated rows only (5.1) | 0.13-0.34 s (extra critic fwd 3.5 TFLOP + sync bubble) | **+3-8%** | **+6-11%** | **+7-16%** | medium | low-med | CPU bootstrap test, forced-truncation GAE parity, nsys kernels, roll M/s |
| 2 | `torch.compile` QM vmap'd ONNX net + snapshot actor actor-only compiled (5.7; only if `--qm`/pool active) | 0.17-1.3 s if QM slow | **+4-25%** | **+2-12%** | **+15-50%** | low-med | medium | test_qm parity, time `act_obs`, py-spy |
| 3 | Larger PPO minibatch 65536-131072 (5.3) | 0.10-0.34 s (fixed per-iter overhead) | **+4-9%** | **+2-5%** | **+15-35%** | low | medium (dynamics) | A/B eval @ equal steps, KL/clip |
| 4 | GPU-accumulate eval metrics, compiled eval forward, lighter saves (5.13) | real wall only, 5-18 s / 25 upd | **+5-15% wall** | +2-6% wall | +15-35% wall | low-med | low | timer around eval/save |
| 5 | Hoist per-minibatch gather/cast out of compiled region; re-enable cudagraphs where helpful (5.4) | removes 305 GB/update copy if graphed; launch gaps | **+2-6%** | **+1-4%** | **+8-18%** | medium | medium | A/B `--cudagraphs`, nsys, loss parity |
| 6 | bf16 obs buffer + drop `.float()` round-trips, features in compute dtype (5.2; not T4) | 0.3-0.5 s (memory + kernels) | **+3-6%** | 0% | **+3-7%** | low-med | medium (numerics) | logp parity, short A/B |
| 7 | Eliminate learner forward on opponent-controlled rows (10-20% of rows) (5.6) | 48-112 ms | **+1.5-3%** | **+2-4%** | **+0.5-1.5%** | medium | low-med | action/logp equality w/ fixed RNG, speed |
| 8 | Compile/fuse `pack_kv` (5.5 low) | 6-8 GB/update, 0.06-0.12 s | **+1.5-3%** | **+1-2%** | **+0.5-1.5%** | low | low | pack_kv parity, nsys bytes |
| 9 | Python reward stack: prune weight-0 terms per stage, preallocated `cur`; eventually fuse into C++ device rewards (5.8; cfg `--rewards`) | 29-58 ms (prune); 0.08-0.17 s (fuse) | **+0.7-1.4%** / **+2-4%** | +0.4-0.9% / +1-2.5% | +1-3% / +2-5% | low / high | low-med / med-high | tests/test_rewards.py, breakdown parity, A/B |
| 10 | Env emits packed fp16 obs (removes 232.8 MB fp32 kv write + pack) (5.5 high) | 13-15 GB/update | **+3-6%** | **+2-4%** | **+1-2%** | high | medium | obs parity gate, nsys DRAM |
| 11 | Critic width 256x2 or 256x1 / shared encoder (5.12) | −35 to −46% of policy FLOPs+bytes | **+12-30%** | **+15-35%** | **+8-20%** | low | **high (quality)** | equal-step eval curves, Elo vs Nexto |
| 12 | `mode="max-autotune"`/whole-model compile (5.11) | unknown, 1-12% | **+1-6%** | **+0-5%** | **+5-12%** | low-med | low-med | phase table, correctness |
| 13 | T4 only: fp16 AMP + GradScaler (5.14) | 2.5-4x on T4 | 0% | **+150-300%** | 0% | medium | medium | T4 loss-scale/parity run |
| 14 | Micro: drop `.clone()`, int32 actions, fused entropy, compiled GAE/normalizer, fused clip (5.9, 5.10) | ~10-40 ms total | **+0.3-1.5%** | **+0.2-0.8%** | **+1-4%** | low | low | unit tests, e2e A/B |
| 15 | Lower `--nexto-frac/--qm-frac`/`--pool-frac` or cheaper opponents (algorithmic) | proportional opponent cost | cfg-dependent | cfg-dependent | cfg-dependent | low | medium (quality) | eval curves |

Not listed as "waste": `normalizer.normalize_` fp64 loop, `compute_gae` eager
loop, `randperm`, `optimizer.step` fused AdamW, `zero_grad(set_to_none)` —
measured-by-arithmetic cost <0.2% of e2e on L4; they are not where time goes.

---

## 7. Per-GPU estimate table (whole-update model and achievable speedup)

Assumptions: same code and N=32768, T=32, 128 minibatch iterations (or 114 on
HEAD default). Rollout GPU traffic ~3.3-4.5 GB/step (105-145 GB/update);
PPO traffic ~2.0-3.4 GB/iter (256-435 GB/update at 128 iters). Effective BW
assumed 70-75% of peak for regular kernels; launch/Python overhead per rollout
step 0.5-3 ms (2-vCPU Colab host), per PPO iteration 1.5-3.5 ms, both host
independent of GPU model.

| GPU | predicted pure-default roll (s/update) | predicted PPO (s/update) | predicted e2e M/s | measured / notes | pure-waste optimizations (#1,3,5,6,7,8,9,14) predicted speedup | with tuning + quality-risk levers (#11,12,13) |
|---|---|---:|---:|---|---|---|
| L4 | 1.6-2.4 (memory 0.6-1.1 s + launch/Python 0.1-0.3 s + gap; measured roll 1.94-2.25 s) | 1.6-2.3 (measured ~2.1 s) | **0.48-0.51 (MEASURED)** | only actual measurement | **1.25-1.5x** -> 0.60-0.75 M/s; central ~1.35x | 1.6-2.0x -> 0.78-1.0 M/s (critic 256x2 + graphs + autotune); >=1.0 M/s needs closing the gap too |
| T4 (fp32 fallback) | 1.8-2.6 (FLOP floor 1.3 s at peak fp32, realistic 5-6 TFLOPS -> 1.7-2.2 s + memory) | 4.5-7.5 (FLOP floor 3.9 s at peak) | **0.21-0.30** | not measured; ~2-2.5x slower than L4 | **1.15-1.4x** (+0.3-1.5% from #1 extra compute share) -> 0.25-0.40 M/s | with #13 fp16 AMP: **2.5-4x** -> 0.6-1.0 M/s; plus critic 256x2 -> up to 1.2 M/s |
| A100 80GB | 0.12-0.25 (33.7 ms FLOP floor x2 fwd + memory 65-85 ms + launch/Python 16-96 ms + opponents) | 0.45-0.8 (compute floor 0.10 s, memory 0.13-0.21 s, fixed overhead 0.19-0.45 s) | **1.5-3.0** | not measured; overhead-bound | **1.5-2.3x** (mostly #5 graphs, #3 mb, #2 opponents, #4 eval) -> 2.5-5 M/s | +max-autotune + critic 256x2: up to 1.8-2.8x -> 3-6 M/s |
| A100 40GB PCIe | ~10-20% slower than 80GB (BW 1555 vs 2039, same 108 SMs/312 TFLOPS) | | **1.3-2.5** | | same | |

T=32 default vs T=64 `--high-vram`: `--high-vram` sets `rollout_steps=64` and
`pool_size=32` (`parse_args` lines 617-620). T=64 doubles rollout steps
(64 x 65.5 ms = 4.2 s) and doubles PPO rows/iterations (n_samples =
T*(2N-n_arenas) doubles -> 228 iterations pool-only / 204 with nexto+qm at
epochs=2; 2.1 GB kvp buffer vs 1.015; q 268 MB vs 134; fp32 [T,N,2] arrays
16.8 MB each) so **ms/update ~doubles** and agent-steps/update doubles
(4.194M), leaving roll/e2e M/s essentially unchanged (+0-4% from halving
per-update fixed costs: eval every 25 updates and saves now amortised over 2x
steps; normalizer/GAE loops are ∝T so no per-step change; per-rollout-step and
per-minibatch costs identical). VRAM: T=64 adds ~1.2 GB buffers at N=32k
(kvp +1.015 GB, q +134 MB, fp32 trajectories +50 MB) on top of ~2.5-3 GB
working set; fits T4 16 GB, L4 24 GB, A100. `pool_size=32` increases eval
`pool.pick` nothing but `_save_checkpoint` serializes up to 32 snapshots
(~160 MB) every 25 updates -> more real wall time in high-vram (see #4).
Longer GAE context (T=64) may improve learning slightly. No correctness risk.

---

## 8. What to measure next (highest value first)

1. Fix `tools/profile_train.py` to the real default net (n_blocks=2,
   critic_d_model=384, critic_blocks=2), real `valid_idx` and optional
   opponents/PyRewards; run one update on L4 with CUDA-event brackets per
   phase of `collect_rollout_fast` (q copy, pack_kv, seat casts, act forward,
   opponent acts/observe, env.step, rewards, reset_where, truncation
   any()+value fwd, final bootstrap) and per PPO step. That alone will locate
   the 3-5x rollout gap.
2. `nsys profile --cuda-graph-trace=node` one update: count kernels per phase,
   check whether `model.value` is critic-only after DCE, measure DRAM bytes of
   `act_and_value` and PPO fwd+bwd; `ncu` the compiled forward.
3. Toggle experiments on L4 (same seed, 10 updates each): `--no-compile`,
   `--cudagraphs`, `--minibatch-size 65536/131072`, `--rewards` on/off,
   `--nexto` on/off, `--qm` on/off, `--pool-frac 0`, `--critic-d-model 256`,
   `--return-norm/--no-return-norm`; record roll and e2e M/s and real wall
   time per 25 updates (eval/save included).
4. Confirm which configuration produced the user's readings (pre-`ee3ceb7`
   snapshot vs current HEAD with `--pool-frac 0`): iteration count 128 vs
   114/108/102 changes the PPO ms/iter interpretation by 12-25%.

---

## 9. Sources

* Code: `E:\rl-bot\unlabeled\tools\train_d3_1v1.py` (line numbers at HEAD
  `762c96f`), `python/rl_arch.py`, `python/train_tools.py`,
  `python/nexto_opponent.py`, `python/qm_opponent.py`, `python/rewards/stack.py`,
  `python/rewards/state.py`, `python/d3_dribble_profile.py`,
  `configs/rewards_d3.toml`, `tools/profile_train.py`,
  `tools/profile_rollout.py`; `E:\rl-bot\rocketsim_cuda\.worktrees\research\python\rl_trainer.py`,
  `cuda/rl_binding.cpp`, `cuda/rl_kernel.cu`, `cuda/rl_obs_kernel_opt.cu`.
* Git history of `unlabeled`: commits `f35e3e6`, `f4ab569`, `4859e21`,
  `d2cd894`, `2254083`, `4ac4e73`, `bcae755`, `ee3ceb7`, `86a7f8e`, `762c96f`
  (messages and diffs quoted above).
* Prior L4 profile of older harness: `E:\rl-bot\PROFILE_REPORT.md` (nsys/ncu,
  `rlch` commit `12e47bb`).
* Hardware: NVIDIA L4 product page https://www.nvidia.com/en-us/data-center/l4/ ;
  NVIDIA T4 Tensor Core GPU datasheet
  https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet.pdf ;
  NVIDIA A100 Tensor Core GPU datasheet
  https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf
  (FP32/Tensor TFLOPS dense = datasheet value / 2 where marked with sparsity;
  memory bandwidth and SMs as listed in section 1.6).
