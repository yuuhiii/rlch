# Metrics, transient analysis, experiment design and L4/T4/A100 roofline

Author: metrics-experimenter (subagent). Scope: read-only mining of `E:\rl-bot\unlabeled`,
`E:\rl-bot\rocketsim_cuda\.worktrees\rl` and top-level `E:\rl-bot\*.md`; quantitative analysis
of the user-supplied status table; measurement plan; roofline for L4, T4 and A100.

**Evidence labels used throughout**

- **MEASURED** = a number written in source/comments/docs/git history, or counted mechanically
  from the model with `torch.utils.flop_counter` (FLOP counts are exact for the current code,
  not a hardware measurement).
- **REPORTED** = the user's status readings (not independently verifiable here: no run logs exist
  under `E:\rl-bot`, see §1.3).
- **DERIVED** = algebra on REPORTED numbers or on MEASURED hardware/code facts.
- **ESTIMATE** = model or judgement, not measured on hardware.

No Colab GPU (L4/T4/A100) was reachable from this session (local box only has GTX 960/970, and the
workspace has no Colab runtime). Everything below is therefore grounded in code reading, recorded
numbers, exact FLOP/byte counting, and explicit roofline assumptions.

---

## 1. Measured-facts table (what the repository actually records)

### 1.1 Trainer configuration and recorded performance notes (active overlay: `unlabeled`, HEAD `5af257a` + uncommitted edits)

| # | Fact | Value | Source |
|---|---|---|---|
| 1 | Default trainer config at HEAD | `count=32768`, `rollout_steps=32` (64 with `--high-vram`), `epochs=2`, `minibatch_size=32768`, `ticks=8`, `d_model=256`, `d_pad=96`, `n_blocks=2`, `critic_d_model=384`, `critic_blocks=2`, `bf16=True`, `compile=True`, `cudagraphs=False`, `return_norm=True`, `pool_frac=0.2`, `pool_size=8` (32 with `--high-vram`), `eval_interval=25`, `save_interval=25`, `log_interval=5`, `eval_steps=450` | `tools/train_d3_1v1.py:563-621` |
| 2 | Batch size used for both throughput lines | `batch_steps = rollout_steps * count * 2`; `roll_sps = batch_steps/(t_roll-t0)`; `total_sps = batch_steps/(t1-t0)`; `t0` after a sync before rollout, `t_roll` after sync after rollout, `t1` after sync after PPO | `tools/train_d3_1v1.py:821-863` |
| 3 | **Recorded L4 CUDA-graph A/B** | `--cudagraphs`: **0.63 vs 1.05 M agent-steps/s e2e** (graphed vs off); "on the power-capped L4 graphs gave no rollout gain"; "the graphed PPO loss re-copies the whole advantage buffer per minibatch" | commit `f4ab569` (2026-12-19 09:19 +0200), comment at `tools/train_d3_1v1.py:597-599` |
| 4 | Why `cudagraphs` is off | `CompiledPolicy` compiles `act_and_value`, `value`, `evaluate_actions_and_value`, and a fused `ppo_minibatch_loss`; with `cudagraphs=True` each gets `mode="reduce-overhead"`, and `torch.compiler.cudagraph_mark_step_begin()` is called per rollout step / per PPO minibatch; graphed outputs must be `.clone()`d per minibatch (`stats.append(torch.stack(...).clone())`) because graph replay overwrites them | `tools/train_d3_1v1.py:102-130, 265-268, 363-374` |
| 5 | Packed KV layout | `37x24 = 888` Nexto KV values → `242` packed values (`3*24 + 34*5`); "3.7x less memory traffic" for rollout KV storage; `pack_kv` done in Python every step by `collect_rollout_fast` | commit `f35e3e6`; `python/rl_arch.py:39-46`; `tools/train_d3_1v1.py:261-263` |
| 6 | Historical architecture note | SDPA pad cross-attention "spent ~45% of a PPO step there" and was replaced by einsum (commit `9d1fbf6`, 08:09). The flat seat-canonical pad encoder replaced that attention entirely (`c5fa6a8`, 08:18). This is an older-architecture fact, not the current network. | commits `9d1fbf6`, `c5fa6a8` |
| 7 | Architecture history (matters for interpreting 1.05 vs 0.5 M/s) | 08:49 `aa5987b`: "256x1 net at N=32k"; 09:12 `f35e3e6` defaults `d_model=256, d_pad=96, n_blocks=1` with shared 256-wide critic; 15:05 `ee3ceb7`: `n_blocks=2` actor + separate `critic_d_model=384, critic_blocks=2`; `--high-vram` added 15:47 `86a7f8e` | `git show <commit>:tools/train_d3_1v1.py`; commit log |
| 8 | Exact parameter counts / FLOPs (MEASURED via `torch.utils.flop_counter`, CPU, current `python/rl_arch.py`) | **Current default** `d256/96/2blk + critic384/2blk`: 1,265,051 params (actor 424,762; critic 840,289); forward (either `act_and_value` or `evaluate_actions_and_value` or `value`, because `forward_all` always computes both trunks) **2,508,288 FLOPs/sample**; forward+backward of `evaluate_actions_and_value` + loss **7,316,224 FLOPs/sample**. **Older shared 1-block** `d256/96/1blk, critic=0`: 425,531 params; forward 841,088; fwd+bwd 2,433,280 FLOPs/sample. **Doc-style** `d384/128/2blk shared`: 1,486,427 params; forward 2,951,936; fwd+bwd 8,726,272 FLOPs/sample. | counted with `FlopCounterMode` on `StrikerNet` from `E:\rl-bot\unlabeled\python\rl_arch.py`; architecture lines 189-328 |
| 9 | Recorded older-physics profile (harness differs) | `rlch` L4 (`sm_89`, driver 580.82.07, CUDA 13.0, PyTorch 2.14.1+cu130): standalone `1v1` Stepper1v1 (8 ticks) peaks **37.67 M agent-steps/s at N=32768** (nsys mean step 1.74 ms) and **38.24 M/s at N=131072**; nsys split at N=32k: hot kernel 1421.4 µs (84.5%), wall 243.7 µs (14.5%), cold 14.5 µs (0.9%). Model-owned state ~816 B/arena; L4 48 MB L2 boundary. **Profiles the older `rlch` harness, not the D3 `TrainStepper`.** | `E:\rl-bot\PROFILE_REPORT.md` §1, §3.1, §3.3, §5 |
| 10 | Newer physics number | merge commit `402589f` (07:40): "bring perf/core-rewrite (**63M/s**)" into policy-agnostic RL harness; physics commit `5cf80e9` (07:21) register-only ball solver + compacted HotCar smem | `git -C .worktrees/rl log/show 402589f` |
| 11 | Open-loop RL-loop numbers (old `rlch`/MLP, not StrikerNet PPO) | `bench_rl_loop` L4 `1v1` export_obs fp32: 12.49 M agent-steps/s at N=16384 (baseline from `CORE_REWRITE_TASK.md:12`); PROFILE_REPORT §3.4 fused fp16 step_obs at N=16384: total step 645 µs vs 1124 µs fp32 export. Not PPO throughput. | `CORE_REWRITE_TASK.md:9-19`; `PROFILE_REPORT.md` §3.4 |
| 12 | `--high-vram` semantics | 64-step rollouts and 32-snapshot pool; "spend idle VRAM where it costs ~no compute: ~1.2 GB more buffers at N=32k"; explicit `--rollout-steps`/`--pool-size` override the preset | `tools/train_d3_1v1.py:568-626`; commit `86a7f8e` |
| 13 | Rollout path per update (hot loop) | For each of T steps: copy q fp32→fp16; `pack_kv(cur_obs["kv"])` → cast-copy fp32→fp16 into `buf.kvp[t]`; `model.act_and_value(_packed_seat_obs(...))` (casts fp16→fp32, then autocast bf16); opponents: `Nexto.act` (TorchScript), `QmOpponent.act_obs` (ONNX-on-torch under vmap), or `SnapshotActor.act` (raw eager `StrikerNet.act_and_value` under autocast, **not compiled**); `env.step(act_2d)`; copy rewards/terminated/truncated; **`if env.collect_final_obs and bool(out.truncated.any()):` → one host sync every step** (+ rare full `model.value` on terminal obs); `opp.reset_where(out.done[lo:hi])` | `tools/train_d3_1v1.py:244-310` |
| 14 | End of rollout inside `t_roll` window | `raw_rew_mean = buf.rewards.mean().item()` (host sync), `ReturnNormalizer.normalize_` (32-step Python loop over T with GPU ops, fp64 accumulator), `torch.cuda.synchronize()`, then `t_roll` | `tools/train_d3_1v1.py:835-840`; `python/train_tools.py:60-106` |
| 15 | `env.step` internals (per decision step) | Python wrapper forwards actions to `TrainStepper.step`. Binding does: (a) **D2D copy of actions** `[N,2]` int64 = 512 KiB at N=32k; (b) because D3 profile hardcodes `collect_final_obs=True`, **D2D copy of `rl_state_` → `rl_state_terminal_` = `kRlStateWords=104` int32 words × N = 416 B/arena = 13.63 MB copied every step**; (c) replay of a self-captured CUDA graph (or launch sequence): decode actions, `rl_step_hot_kernel`, CUB `InclusiveSum`, `rl_scatter_active_kernel`, `rl_step_cold_kernel`, `rl_finalize_kernel` (device reward spec + reset), `rl_obs_scalar_opt`, `rl_obs_entity_opt`, `rl_obs_pad_opt` (nexto-equivalent obs sections), `rl_obs_terminal_opt` (masked) | `cuda/rl_binding.cpp:1145-1195, 1772-1811`; `cuda/rl_kernel.cu:168-266, 363-405`; `cuda/rl_obs_kernel_opt.cu:439-556`; `include/rsc/rl_soa.h:168,196`; `python/d3_dribble_profile.py:266` |
| 16 | `collect_final_obs=True` | Always set for the D3 profile; terminal obs holds pre-reset state for done rows; `train_d3_1v1.py` relies on it for truncation bootstrap | `python/d3_dribble_profile.py:256-267`; `rl_binding.cpp:1155-1161` |
| 17 | PPO work per update | `compute_gae` over T×N×2; advantage normalisation over valid subset; per epoch: `randperm(n_samples)` (valid samples only), then **`for start in range(0, n_samples - minibatch_size + 1, minibatch_size)`** → tail remainder is dropped. Each minibatch: fused `ppo_loss` (gather `b_q[idx].float()`, `b_kvp[idx].float()`, forward, log-softmax/gather/entropy, clip loss), `zero_grad`, `backward`, `clip_grad_norm_`, fused AdamW step, `torch.stack((pg,vf,ent,kl)).clone()` (one extra tiny copy per minibatch, needed for graph outputs; harmless without graphs). `stats = env.pop_stats()` (host copy) is inside the PPO-timed window | `tools/train_d3_1v1.py:313-377, 842-858` |
| 18 | Valid sample count with opponents | `exclude_orange(n_nexto+n_qm+n_pool)` removes the orange seat for arenas `[0,n_arenas)`; `n_nexto=round(N*nexto_frac)` default 0.1N, `n_qm=round(N*qm_frac)` default 0.1N, `n_pool=round(N*pool_frac)` default 0.2N. With all three: 52,428 valid of 65,536 seats/step → 1,677,728 samples, **51 minibatches/epoch (102/update), 6,560 samples dropped/epoch**; pool only: 57/epoch; nexto+qm (no pool): 57/epoch; nexto only: 60/epoch; none: 64/epoch | `tools/train_d3_1v1.py:182-191, 742-753, 338-361` |
| 19 | Evaluation / checkpoint overhead is outside `roll`/`e2e` timers | Every 25 updates (or final): `evaluate_policy` on `eval_env` count=256, `steps=450`, Python loop with ~10 `.item()` host syncs per step; called for prev snapshot, plus Nexto if configured, plus qm if configured, plus one pool snapshot; `pool.record`; every 50 updates `pool.add(raw_m, update)` deep-copies the model; `_save_checkpoint` writes `latest.pt` (model + optimizer + pool snapshots + normalizer/stage state) via `torch.save` to temp then `os.replace`, plus `best.pt` if improved, plus `update_%06d.pt` every 100 updates. `run.jsonl` row every 5 updates. All happen after `t1` | `tools/train_d3_1v1.py:522-560, 867-1016`; `python/train_tools.py:127-181` |
| 20 | Reward stack | If `--rewards` is passed: Python `RewardStack` from config (current `configs/rewards_d3.toml`: 21 terms, `device_rewards=false`, 2 gates); `stack.compile()` compiles `_step_eager`; each step `PyRewards.__call__` does `out.done.bool().view(...)`, `env.obs["state"].float()`, `torch.where(done, terminal_obs["state"].float(), nxt)`, compiled `stack.step`, `prev.copy_(nxt)`, plus `.float().clone()` init. When device rewards are disabled the trainer also calls `env.set_reward_weights([0]*10)` before `t0` (outside update timers) | `tools/train_d3_1v1.py:146-159, 732-738, 823-824`; `python/rewards/stack.py:117-201`; `configs/rewards_d3.toml` |
| 21 | No predecessor measurement of `--compile`, `--bf16`, `--rewards`, `--nexto`, `--qm`, `--high-vram` or `--return-norm` deltas in repo | Only the cudagraphs A/B (#3) and the qualitative "compile on by default" commit `670124a` (08:19); `profile_train.py` / `profile_rollout.py` added but **no recorded outputs** | full `git log -p` grep over `unlabeled`; repo/workspace file search |
| 22 | Profiler scripts status | `tools/profile_train.py` is runnable in principle (CUDA events per phase, real `CompiledPolicy` + `ppo_minibatch_loss`) but constructs `StrikerNet(d_model, d_pad, n_blocks)` with its own defaults `n_blocks=1`, shared critic, no opponents/rewards/normalizer, ignores `--high-vram`, and `rollout()` mirrors an earlier `collect_rollout_fast`. `tools/profile_rollout.py` is stale: it references `buf.kv` (removed; now `kvp`) and omits packed-KV buffering → would fail on current code. Neither has recorded results. | `tools/profile_train.py`; `tools/profile_rollout.py:35-45` |

### 1.2 Git history / timeline facts around the reported run

All timestamps are author-local (+0200) from `git -C E:\rl-bot\unlabeled log`; commit bodies are empty
(only subjects + code comments).

| Time (2026-12-19) | Commit | Significance |
|---|---|---|
| 08:01–09:23 | `33a0a5b` … `4ac4e73` | trainer + perf series; cudagraphs measured slower at 09:19 (`f4ab569`) with 1-block shared-critic architecture and `allow_tf32=True` |
| 13:16–13:28 | `a77ee66`, `bcae755`, `457ecd6` | Nexto opponent support, `--nexto-frac` default 0.1, traced CPU pin fixed so Nexto runs on CUDA |
| **14:43** | — | user reports restart; update 335 fresh |
| 15:05 | `ee3ceb7` | **separate critic d_model=384, 2 critic blocks, actor n_blocks=2; return norm; opponent pool with Elo; behaviour-gated reward stages; RunLogger** |
| 15:23–15:26 | `316bfe2`, `0e8ddcc` | reward tweaks; structured `run.jsonl` with `wall_min` and `unix` per row |
| **15:44** | — | user reports restart (last reading updates 600–605) |
| 15:47 | `86a7f8e` | `--high-vram` preset added (64-step, 32-pool) |
| 16:10–17:43 | later commits | plotting fix ("drop rows a resume re-trains"), kickoff eval metrics, reward changes, ONNX runner; uncommitted qm opponent + trainer edits at HEAD |

**Implications**

- The status table (14:43→15:44) overlaps commits that changed the network size and logging. Either
  the user's run was launched from a snapshot before these commits landed (most likely code as of
  ~09:19–13:28 or a locally modified copy), or the run picked up changes across restarts. The table
  cannot be attributed to a specific architecture without the run's startup log line
  `[init] StrikerNet params=... parameter counts` or `run.jsonl` `meta.params`.
- The recorded 1.05 M/s e2e (cudagraphs off) is from the morning 1-block shared-critic network;
  the 15:05 separate-critic 2-block network does ~3× the FLOPs/params per update (11.97→35.95 TFLOPs,
  425,531→1,265,051 params per §1.1 #8). **If the status-table run used the new default, the drop
  from 1.05 to ~0.5 M/s is qualitatively explained by 3× network work**, not by GPU wattage.
- `run.jsonl` (if retrievable from the Colab Drive checkpoint dir) records `unix`, `wall_min`, `args`,
  `params`, `actor_params`, `arenas`, plus `roll_sps`/`e2e_sps` every `log_interval=5` updates;
  `meta` rows are written per launch. That file is the single highest-value missing artifact.

### 1.3 Workspace search result

Searched `E:\rl-bot` (excluding `.venv`, build objects, `.git/objects`, collision meshes, `src`)
for `*.jsonl`, `metrics*`, `run.json`, `*.log`, `profile*`, `bench*`, `report*`, `NOTE`, `RESULT`,
`CONTINU*`, checkpoints `*.pt`/`*.pth`, notebooks. Found only: top-level docs (`PROFILE_REPORT.md`,
`PROFILE_TASK.md`, `CORE_REWRITE_TASK.md`, `CUDA_OPTIMIZATIONS.md`, `colab_bench_pipeline.txt`,
`plan_review.txt`, `CUDA_ROCKETSIM_PLAN.md`), `rl` worktree docs (`RL_HARNESS.md`,
`RL_TRAINING_PROFILE.md`, `RL_CONFORMANCE.md`), `CONTINUATION.md`, source/tests/profilers, and the
bot model `rlbot_d3_bot/model.pt`. **No `run.jsonl`, `metrics.jsonl`, `profile.json`, checkpoint dir,
TensorBoard/nsys/ncu output, or Colab log exists under `E:\rl-bot`.** `RL_HARNESS.md` /
`RL_TRAINING_PROFILE.md` document API design/tests and advertise `bench_rl_colab.py` but contain no
D3 PPO throughput numbers. `CONTINUATION.md` has only older prototype kernel numbers
(e.g., 8–9 M agent-steps/s era) and M4 target ≥200k; not current D3 PPO.

---

## 2. Quantitative analysis of the status table

### 2.1 Assumptions and algebra

- Let `B = N * T * 2` agent-steps per update. Unless stated, `N=32768, T=32 ⇒ B=2,097,152`.
  `T=64 ⇒ B=4,194,304`. All timings below are in seconds per update.
- `t_roll = B / roll_sps`, `t_e2e = B / e2e_sps`, **`t_ppo = t_e2e - t_roll = B/e2e − B/roll`**.
- Readings are reported to 2 decimals (roll: 2 decimals of M/s; e2e: 2 decimals of M/s; status values
  0.93–1.08 and 0.48–0.51). Rounding bounds: roll ±0.005 M/s, e2e ±0.005 M/s; propagated to times.
- Assumes both readings in a pair use the same N, T, minibatch count and code; `t_roll`/`t_ppo`
  exclude setup, compile, eval, checkpointing and idle; `t_roll` includes `raw_rew_mean.item()` sync
  and return normalisation; `t_ppo` includes `env.pop_stats()` and final `.tolist()` sync.
- REPORTED table (verbatim values):

| Update | Context | roll (M/s) | e2e (M/s) |
|---:|---|---:|---:|
| 335 | right after 14:43 restart | 1.06 | 0.51 |
| 380 | settled | 0.93 | 0.48 |
| 430 | right after a restart | 1.08 | 0.51 |
| 445–470 | settled (mid 0.955) | 0.95–0.96 | 0.48 |
| 530 | right after a restart | 1.06 | 0.51 |
| 540 | settled | 0.96 | 0.48 |
| 600–605 | last before 15:44 restart (mid 0.985) | 0.97–1.00 | 0.49 |

### 2.2 Implied phase times

**T = 32, N = 32768, B = 2,097,152 agent-steps/update (DERIVED from REPORTED):**

| Row | roll M/s | e2e M/s | t_roll (s) | t_e2e (s) | t_ppo = t_e2e−t_roll (s) | roll share | ppo share |
|---|---:|---:|---:|---:|---:|---:|---:|
| U335 fresh | 1.060 | 0.51 | 1.978 | 4.112 | **2.134** | 48.1% | 51.9% |
| U380 settled | 0.930 | 0.48 | 2.255 | 4.369 | **2.114** | 51.6% | 48.4% |
| U430 fresh | 1.080 | 0.51 | 1.942 | 4.112 | **2.170** | 47.2% | 52.8% |
| U445–470 settled | 0.955 | 0.48 | 2.196 | 4.369 | **2.173** | 50.3% | 49.7% |
| U530 fresh | 1.060 | 0.51 | 1.978 | 4.112 | **2.134** | 48.1% | 51.9% |
| U540 settled | 0.960 | 0.48 | 2.185 | 4.369 | **2.185** | 50.0% | 50.0% |
| U600–605 mid | 0.985 | 0.49 | 2.129 | 4.280 | **2.151** | 49.7% | 50.3% |

**T = 64, N = 32768, B = 4,194,304 (same percentages, doubled absolute work):**

| Row | t_roll (s) | t_e2e (s) | t_ppo (s) | roll / ppo share |
|---|---:|---:|---:|---:|
| U335 fresh | 3.957 | 8.224 | 4.267 | 48.1% / 51.9% |
| U380 settled | 4.510 | 8.738 | 4.228 | 51.6% / 48.4% |
| U430 fresh | 3.884 | 8.224 | 4.341 | 47.2% / 52.8% |
| U445–470 settled | 4.392 | 8.738 | 4.346 | 50.3% / 49.7% |
| U530 fresh | 3.957 | 8.224 | 4.267 | 48.1% / 51.9% |
| U540 settled | 4.369 | 8.738 | 4.369 | 50.0% / 50.0% |
| U600–605 mid | 4.258 | 8.560 | 4.302 | 49.7% / 50.3% |

Per-step rollout latency at T=32: **61.8 ms/step fresh (U335)**, **70.5 ms/step settled (U380)**,
**60.7 ms/step fresh (U430)**, **68.6 ms/step settled (U445–470)**, **68.3 ms/step settled (U540)**;
each step advances 65,536 agent-steps (32,768 arenas × 2 seats). PPO per epoch at full batch:
`t_ppo/2 ≈ 1.07 s` for 64 minibatches → **~16.7 ms/minibatch** (32,768 samples → ~1.96 M samples/s
forward+backward+AdamW).

### 2.3 Fresh vs settled deltas

| Pair | Δ t_roll | Δ t_e2e | Δ t_ppo | roll rate change | e2e rate change |
|---|---:|---:|---:|---:|---:|
| U335→U380 | +0.277 s (+14.0%) | +0.257 s (+6.25%) | −0.020 s (−0.9%) | −12.3% | −5.9% |
| U430→U445–470 | +0.254 s (+13.1%) | +0.257 s (+6.25%) | +0.003 s (+0.1%) | −11.6% | −5.9% |
| U530→U540 | +0.206 s (+10.4%) | +0.257 s (+6.25%) | +0.051 s (+2.4%) | −9.4% | −5.9% |
| U335→U600–605 | +0.151 s (+7.6%) | +0.168 s (+4.1%) | +0.017 s (+0.8%) | −7.1% | −3.9% |

**Rounding bounds (T=32):**

| Value | t_roll range (s) | t_e2e range (s) | implied t_ppo range (s) |
|---|---:|---:|---:|
| roll 1.06, e2e 0.51 | 1.969–1.988 | 4.072–4.153 | 2.084–2.184 |
| roll 0.93, e2e 0.48 | 2.243–2.267 | 4.324–4.415 | 2.057–2.172 |
| roll 1.08, e2e 0.51 | 1.933–1.951 | 4.072–4.153 | 2.121–2.220 |
| roll 0.955, e2e 0.48 | 2.185–2.208 | 4.324–4.415 | 2.116–2.231 |
| roll 0.96, e2e 0.48 | 2.173–2.196 | 4.324–4.415 | 2.128–2.242 |
| roll 0.985, e2e 0.49 | 2.118–2.140 | 4.237–4.324 | 2.097–2.206 |

Even with worst-case rounding, pairwise Δt_ppo lies inside roughly **[−0.13, +0.16] s**
(−6% to +7% of ~2.15 s), whereas Δt_roll is **+0.20 to +0.28 s** (+10–14%). Point estimates for
t_ppo are flat within +0.05 s (+2.4%). **Conclusion (DERIVED): the repeatable restart transient is
localised to the rollout window, not PPO.** PPO is ~50% of e2e; therefore a rollout-only slowdown of
10–14% lowers e2e by `0.48–0.52 × 10–14% ≈ 4.8–7.3%`, matching the observed 5.9–6.25% drop. If both
rollout and PPO had slowed by the same 10–14% (as a global SM clock/power limitation would predict),
e2e would have dropped 10–14% (0.51→0.44–0.46 M/s), roughly twice the observed drop. The data
therefore **disfavour a global GPU wattage/clock explanation and favour a rollout-specific overhead**,
with the caveat that 2-decimal rounding permits at most a few percent of PPO slowdown.

### 2.4 How long does the transient persist?

The table is too sparse to fit a decay constant:

- U335 fresh → U380 settled: settled by ≤45 updates (no readings in between; could have settled
  after 5).
- U430 fresh → U445–470 settled: settled by ≤15–40 updates.
- U530 fresh → U540 settled: **settled within ≤10 updates** (≈42 s of e2e compute at 4.2 s/update).
- U600–605 (0.97–1.00 M/s roll, 0.49 e2e) is intermediate between fresh and settled although it is
  "last before restart". Either the transient partially recovers/exhibits drift, or this is ordinary
  run-to-run noise (~±3%) / a different config or opponent mix.

Minimum statement: **decay is complete within ~10 updates in at least one restart (U530→U540), and
in all restarts within 45 updates.** Fitting an exponential time constant requires the every-5-update
`run.jsonl` series (or status-line capture at every update). A time constant of tens of seconds to a
few minutes (typical GPU thermal/power control loop or host CPU frequency/steal settling) is
compatible with 10–50 updates at 4.2–13.6 s/update, but is not proven by these readings.

### 2.5 Timeline consistency: 14:43 → 15:44 vs 4.2 s/update

- Updates 335→605 = **270 updates**. At U335/U430/U530/U540 e2e ≈ 0.48–0.51 M/s, an update's
  measured compute is ~4.11–4.37 s (T=32) or ~8.22–8.74 s (T=64).
- At 4.2 s/update: 270 × 4.2 = **1,134 s = 18.9 min**. Observed wall span 61 min = 3,660 s.
  **Average 13.56 s/update; 2,526 s = 42.1 min (69% of wall) is not accounted for by measured
  per-update e2e time.** At T=64 (8.4 s/update) compute is 37.8 min and 23.2 min is unaccounted.
- Therefore the timeline is **not consistent with an uninterrupted T=32 run at 4.2 s/update**.
  Candidates, in order of likely contribution:
  1. **Idle/gaps between sessions/resumes** (Colab run started/stopped; notebook detached; user
     restarted at 14:43 and 15:44, and U430/U530 "right after a restart" imply at least two
     additional restarts inside the interval — 4+ launches between 14:43 and 15:44).
  2. **Startup/compile/resume cost per launch** excluded from e2e: Python/torch/extension import,
     loading `latest.pt` (model + optimizer + pool) from Drive, `torch.compile` of 4+ functions
     (policy methods, fused PPO loss, reward stack) and Triton/Inductor caches (lost on fresh Colab
     VM unless cached), warmup. Plausibly 30 s–3 min per launch; 3–4 fresh launches = 2–12 min.
  3. **Evaluation every 25 updates** (outside timers): 10–11 eval events in 270 updates; each does
     2–4 `evaluate_policy` calls of 450 Python steps with ~10 host syncs/step → ESTIMATE 2–20 s per
     eval event, i.e. ~0.3–4 min total.
  4. **Checkpoint saving every 25 updates** (outside timers) to checkpoint dir; if on Google Drive,
     FUSE write + flush of tens of MB (model 5 MB + optimizer ~10 MB + pool snapshots up to 8×5 MB
     + extra state) → ESTIMATE 1–20 s each; 10–11 saves → 0.2–4 min; snapshot every 100 updates
     adds two more.
  5. **Retrained updates after resume**: `plot_run.py` fix in `b6a6a50` "drop rows a resume
     re-trains so lines don't double back" proves resumes can repeat already-logged update numbers
     after the last saved checkpoint; update numbers in the table may not be a single monotonic
     trajectory. Duplicates also consume wall time.
  6. Measurement rounding/terminal throughput variation (roll 0.93–1.00 settled) — minor.
- If a single run were truly taking ~13.6 s/update wall while claiming 4.2 s e2e, then ~9.4 s/update
  of host-only stalls (e.g., Drive sync, CPU contention at eval, thermal pause) would be needed
  *between* updates, not inside them. `run.jsonl` `wall_min` deltas between consecutive train rows
  minus `1/e2e` immediately separates these. Request the file (or rerun with `--log-interval 1`).

---

## 3. Hypothesis table: what fits, what does not

H1–H8 ordered by current plausibility. "Fit" = explains (i) repetition after every restart, (ii)
~10–14% rollout-only slowdown, (iii) sawtooth/settling within ≤10–45 updates, (iv) no obvious trend
with update number across 270 updates.

| ID | Hypothesis | Predicted signature | Evidence for | Evidence against | Verdict / discriminating experiment |
|---|---|---|---|---|---|
| H2 | **Host-side / launch overhead inside the rollout loop** (Colab shared-vCPU contention or steal; Python/torch.compile guard/dispatch; per-step `bool(out.truncated.any())` host sync; eager opponent forwards; many tiny kernels; buffer copy/pack Python calls) | Wall time per rollout step grows (61.8→68–70 ms) while sum of GPU kernel durations per step is flat; px `nsys`/torch.profiler shows gaps between kernels / long CPU enqueue; `process_time`/steal grows; PPO (long ~17 ms minibatches with fewer per-update Python iterations: 128 vs 32 steps) is much less affected; GPU util/power low; clocks steady | Rollout is 32 Python iterations each with many tensor ops, one host sync per step, and **compiled-policy latency on tiny per-step work**; PPO is 128 iterations of large 32768-sample minibatches where host overhead is amortised. Rollout-only slowdown is exactly the observed pattern. 61.8 ms/step vs ~7–15 ms GPU roofline (§5) leaves ~45–55 ms/step of non-GPU or latency time. A fresh Colab VM's CPU behaviour can change as the host load/thermal state settles, and e2e excludes compile which re-creates CPU-side caches per launch | Does not by itself explain why slowdown would be monotone after a restart (requires host CPU/steal to drift over tens of s, plausible on shared Colab hosts but not certain); no CPU telemetry in repo | **Top priority.** Experiment E1 (per-step CUDA events vs wall, nsys, process_time, steal) + E4 (`--eval/save` disabled) + E6 (microbenchmarks fresh vs settled). If GPU kernel durations flat and host wall grows → confirmed; expected slowdown +6–9 ms/step rollout, PPO unchanged |
| H1 | **GPU power/thermal boost decay** (L4 72 W cap; SM clock drops after sustained load; reset on restart) | `dmon`: `clocks.sm` drops ~8–14% (e.g., ~2.0 GHz → ~1.8 GHz) while `power.draw` approaches `power.limit` 72 W or temp approaches slowdown threshold, throttle flags active; *both* rollout and PPO slow broadly in proportion to clock-sensitive work; clock-lock at max removes sawtooth; lowering `-pl` lowers both | Physical mechanism naturally resets at every process/VM restart; decay over tens of seconds matches 10–45 updates; author comment calls L4 "power-capped"; L4 has only 72 W and 2.04 GHz boost (a 10% clock cut is within normal boost range) | **PPO time is flat** (2.13–2.17 fresh vs 2.11–2.19 settled): compute-dense PPO GEMMs/AdamW should be at least as clock-sensitive as rollout; observed e2e drop (5.9–6.25%) is about half of what a uniform 10–14% clock drop predicts; achieved compute only ~8.7% of BF16 peak and ~23% of HBM bandwidth → unlikely to be power-saturated (though possible if stalls dominate and power is spent on memory/leakage); no dmon yet | **Test directly, do not assume.** Experiment E2 (`dmon` 1 Hz full session) + E5 (clock lock, power-limit test) + E3 (BF16 GEMM/copy microbenchmarks fresh vs hot). Confirmed only if clocks/power/thermal signature exists **and** PPO/microbench durations slow; refuted if clocks steady & power well below 72 W while rollout still decays. Expected magnitude if true: roll +10–14%, PPO +6–10%, microbench GEMM +8–12% |
| H4 | **Environment physics-state distribution drift after fresh reset** (fresh env scenarios cheap hot-floor play; later more wall/curve/cold/goal-reset states; more done rows → reset kernel work) | `env.step` CUDA-event time alone grows from fresh to settled; `stop` hot/wall/cold fractions, `done/terminated/truncated` counts or `stats` change monotonically; replaying a fixed action sequence or frozen policy on a persistent env reproduces the drift; env-only microbenchmark shows drift | Restart restores env to initial reset distribution; physics hot-kernel spikes up to ~11× on wall/curve states in PROFILE_REPORT; done rows trigger reset and write terminal obs; replay after resume does not restore env RNG/state | Physics is only ~2–8% of rollout window: at 63 M agent-steps/s, 2.097 M steps = 33 ms/update; even 5× slower physics adds ~0.13 s, and the whole rollout includes obs export; PYRewards resets etc. Cold/wall fraction would need to change dramatically; policy weights after restart come from checkpoint but env starts fresh, so early games might be *more* energetic not cheaper | Medium-low. Experiment E6a: time `env.step` alone per step over 80+ steps fresh vs after training; log `pop_stats` done counts. If env.step grows by ≥0.2 s/update and correlates with wall/cold state → contributes; expected realistic magnitude a few % at most, not full 10–14% |
| H3 | **Allocator / caching / `torch.compile` state growth** (caching allocator fragmentation, reserved memory growth, guards/accumulated Dynamo state, autotuning warm state) | `torch.cuda.memory_reserved/allocated` or allocator block counts grow over first tens of updates; `nsys`/torch.profiler shows `cudaMalloc`/`cudaFree` or synchronisation inside compiled rollout late vs early; `TORCH_LOGS=recompiles,graph_breaks,guard_added` shows recompiles/guards accumulating; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` or pre-warming changes transient | Everything resets with process; compile/allocator caches definitely warm during first updates; `CompiledPolicy` uses four separate compiled callables and training calls eval/train switches each update | A healthy caching allocator reaches steady state in first few updates, not 10–45; fragmentation typically plateaus soon; PPO also allocates per minibatch yet is flat; no recompiles expected with static shapes; would more likely be worse early, not better | Low. Experiment E7: log `memory_allocated/reserved/max_allocated`, Dynamo counters, nsys allocator calls per update; `--no-compile` run. If reserved memory/allocator events keep changing over 50 updates and correlate → contributes; expected <2–3% if any |
| H5 | **Opponent / eval / pool / reward-stage schedule** (Nexto/qm/pool forwards, pool size growth 0→8/32, stage transitions, eval-driven heating) | Rollout time changes at pool fill milestones or stage boundaries (updates 180/390 for default schedule), or only when Nexto/qm/rewards enabled; `pool.pick` cost changes with pool length; eval updates (every 25) show post-eval dips; disappears with opponents/rewards off | Restart run may include Nexto (10% arenas) + pool (20%) + maybe qm; pool grows to 8 snapshots by update ~400; D3 schedule stage transition at 390 falls inside table; eval every 25 updates heats GPU and does heavy Drive I/O | Only one snapshot is picked per update (`pool.pick` once) regardless of pool size; fractions fixed; rewards stack and opponent set constant per update; sawtooth repeats at U430/U530 with different update numbers modulo schedule (430 and 530 both `%50=30`? 430%50=30, 530%50=30 — same phase; 335%25=10, 430%25=5, 530%25=5; restarts were user-chosen, not schedule-aligned); eval/saves happen after timers and every 25 updates, so cannot explain a decay lasting 10–45 updates after arbitrary restart unless post-eval/post-save recovery, which is not the stated correlation | Opponent/reward costs affect *level* (measure in E4), not the restart sawtooth. Experiment E4: full toggle sweep fresh vs settled with scratch dirs; `--eval-interval`/`--save-interval` disabled. If sawtooth persists with no opponents, no rewards, no eval/save → excluded. Predicted level deltas: Nexto/qm/pool and `--rewards` can be several–tens of % of roll (§4) |
| H6 | **Checkpoint saving / logging / Drive I/O interference** (periodic `torch.save` to Drive, FUSE write-back, CPU/network work after saves, log flushes) | `run.jsonl` per-update series shows dips at multiples of 25 (save/eval) and recovery time after them; transient absent with scratch dir and eval/save disabled; system logs show Drive/FUSE CPU; moving checkpoint dir from Drive to `/content` changes slope | Explains the 42-min timeline gap (§2.5) as real overhead; checkpoints include optimizer + pool and may be written to Google Drive; periodic I/O can perturb CPU/GPU caches | Timers start after a sync and exclude save/eval; effect would be periodic every 25 updates, not “right after restart then settle”; status table mentions restarts, not saves; Drive writes are relatively small (tens of MB) | Explains **timeline gap** very likely (along with idle/compile); not primary cause of roll decay. Experiment E4a: `--eval-interval 1000000 --save-interval 1000000 --checkpoint-dir /content/ckpt_scratch` vs default schedule. Expected wall overhead from eval/save+startup: seconds to minutes per event, likely a large part of 42 min |
| H7 | **Driver / CUDA context / clocks policy / other GPU tenant** | `dmon` shows other compute processes (`nvidia-smi --query-compute-apps`), unexpected P-state/clocks, throttle flags unrelated to power (applications clocks, SW thermal), or ECC/retired-page events; driver version anomaly; `-lgc` fixes | Fresh runtime may get a different physical GPU/host; driver 580.82.07 is new; Colab may run other jobs on shared host CPU | If other GPU tenant shared the device, L4 would be time-sliced/context-switched with large irregular spikes, not smooth 10% decay; no MIG on L4; nvidia-smi observations absent | Low-medium; cheap to rule in/out with E2 (`--query-compute-apps`, dmon). If a second process appears, stop and report tenancy (can't fix). |
| H8 | **Measurement/config artifact** (status rows from different code/configs or duplicate resumed rows; rounded numbers; normal variation; T=64 vs 32) | `run.jsonl` meta shows different `args`, `params`, arena counts per launch; duplicate update numbers across resumes; per-5-update series shows step changes at restart/config change rather than smooth exponential; T differs | Timeline spans commits that changed architecture at 15:05 and logging at 15:26/15:47; restart rows U430 and U530 both post-restart; U600–605 intermediate values; `plot_run` needed dedup after resumes | The same pattern (fresh faster ~10% roll, e2e drops ~0.03) repeats three times with consistent ratios, unlikely pure noise; code changed mid-day, so some apparent changes could be artifacts | Must be checked first from `run.jsonl` meta/dedup. If roll/e2e per-launch metadata differ, compare only within-architecture launches. Does not change the measurement plan; it explains discrepancies |

**Bottom line on the "GPU wattage limits throughput" theory**

1. It **cannot explain the restart transient** without also slowing PPO; PPO's implied time is flat
   (±2% point estimate), and a global 10–14% clock cut over-predicts the e2e drop by ~2×.
2. It **cannot be the main limit at 0.5 M/s** if the GPU is idle a large fraction of each step:
   achieved compute is ~8.7% of L4 BF16 dense peak (35.95 TFLOPs / 4.11 s = 8.7 TFLOPS vs 121 peak),
   and implied HBM traffic (~280 GB/update / 4.1 s ≈ 68 GB/s) is ~23% of the 300 GB/s peak. Those
   numbers are typical of an overhead/latency-bound loop, not a power-saturated GPU. (Caveat: a 72 W
   part can be power-limited at low utilisation if much time is spent in memory/leakage; `dmon`
   settles this.)
3. What the recorded evidence **does** show: a 3.7× smaller packed KV rollout, a 3× heavier network
   since 15:05, and an e2e benchmark that was already 1.05 M/s before that change; the current
   ~0.5 M/s is quantitatively in line with the architecture growth. Cudagraphs are independently
   measured slower on this L4 workload (0.63 vs 1.05 M/s) and must not be assumed helpful.

---

## 4. Measurement plan for Colab L4 (and variants for T4 / A100)

All experiments are **read-only w.r.t. `unlabeled` and the active worktrees**: use copy scripts under
`/content/metrics/`, scratch checkpoint directories under `/content/ckpt_...` (local disk, not
Drive), and toggles are existing CLI flags / env vars. Never use the production checkpoint dir unless
explicitly making a copy. Restore any `nvidia-smi` settings in a `finally` block. Keep sessions under
the Colab runtime limit; each run is short (5–12 min).

### 4.0 First: zero-compute evidence from `run.jsonl`

On the machine/browser that can see the Colab Drive checkpoint dir, copy (read-only) `run.jsonl` and
`metrics.jsonl` to a local file and analyze. `RunLogger.log` writes one JSON per line with fields
`kind`, `update`, `total_agent_steps`, `wall_min`, `unix`; train rows have `roll_sps`, `e2e_sps`;
`meta` rows have `args`, `params`, `actor_params`, `arenas`, `resumed`; `eval` rows mark eval updates.

```python
# analyze_runlog.py  (run locally or on Colab CPU; no GPU needed)
import json, sys, statistics
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
metas = [r for r in rows if r["kind"] == "meta"]
print("launches:", len(metas))
for m in metas:
    print(" meta unix", m["unix"], "resumed", m.get("resumed"), "params", m.get("params"),
          "args", {k: m["args"].get(k) for k in
                   ("count","rollout_steps","epochs","minibatch_size","d_model","n_blocks",
                    "critic_d_model","critic_blocks","compile","cudagraphs","bf16","rewards",
                    "nexto","qm","nexto_frac","qm_frac","pool_frac","pool_size","eval_interval",
                    "save_interval","log_interval")})
tr = [r for r in rows if r["kind"] == "train"]
# de-duplicate re-trained updates across resumes: keep last occurrence per update
byu = {}
for r in tr: byu[r["update"]] = r
tr = sorted(byu.values(), key=lambda r: r["update"])
for a, b in zip(tr, tr[1:]):
    du = b["update"] - a["update"]; dt = (b["unix"] - a["unix"]) / 60.0
    if du <= 0: continue
    # a train row at update u is logged after update u; seconds per update between rows:
    spa = dt * 60.0 / du
    # implied in-timer seconds per update from the two rows' average e2e:
    e2e_s = 1.0 / (0.5 * (a["e2e_sps"] + b["e2e_sps"]))
    print(f"u{a['update']:4d}->u{b['update']:4d} du={du:2d} wall/upd={spa:5.2f}s  "
          f"e2e_time={e2e_s:5.2f}s  roll={a['roll_sps']/1e6:.3f}->{b['roll_sps']/1e6:.3f} M/s  "
          f"e2e={a['e2e_sps']/1e6:.3f}->{b['e2e_sps']/1e6:.3f} M/s  gap/upd={spa-e2e_s:5.2f}s")
```

What to read from it:
- `params` settles which architecture (425,531 vs 1,265,051 etc.); `args` settles T, N, opponents,
  rewards, cudagraphs, compile; `resumed` and `meta` count show how many launches occurred.
- Consecutive train rows are 5 updates apart (default `log_interval=5`), each row is logged after its
  update. `wall/upd` includes everything between logs (eval/save if they occurred in the interval,
  compile only in first interval of a launch). `gap/upd = wall/upd − e2e_time` is the average non-e2e
  overhead per update; summing `du × (wall/upd)` vs `du × e2e_time` over 335→605 decomposes the 42 min.
- Plot `roll_sps` and `e2e_sps` vs `unix` (or `wall_min`) within each launch: exponential settle vs
  step at eval/save vs flat noise.
- If Drive access is unavailable, ask the user to paste the first/last `[init]` and `[upd ...]` lines
  or upload `run.jsonl`.

### 4.1 Instrumentation: per-phase events + 1 Hz GPU telemetry (one session)

Run from a fresh Colab GPU runtime inside the rlch checkout overlaid with `unlabeled`, from `/content`.
Place scripts under `/content/metrics/` (not in the repo).

**(a) GPU telemetry logger** (`/content/metrics/dm.py`), started in background before the benchmark;
1 Hz is negligible overhead (<1%):

```python
# /content/metrics/dm.py
import subprocess, sys, time, os
out = open(sys.argv[1], "a", buffering=1)
fields = ("timestamp,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem,pstate,power.draw,"
          "power.limit,enforced.power.limit,temperature.gpu,temperature.memory,utilization.gpu,"
          "utilization.memory,memory.used,clocks_throttle_reasons.active,"
          "clocks_throttle_reasons.sw_power_cap,clocks_throttle_reasons.hw_slowdown,"
          "clocks_throttle_reasons.sw_thermal_slowdown,clocks_throttle_reasons.hw_thermal_slowdown")
while True:
    r = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    out.write(time.strftime("%Y-%m-%dT%H:%M:%S") + "," + r.stdout.strip().replace(", ", ",") + "\n")
    time.sleep(1.0)
```

Launch in a separate cell/terminal:
`nohup python /content/metrics/dm.py /content/metrics/dmon_<gpu>.csv >/dev/null 2>&1 & echo $! > /content/metrics/dm.pid`

`nvidia-smi dmon -s pucvmet -d 1 -o DT` is an equivalent human-readable view (`p` power/temp,
`u` utilization, `c` clocks, `v` violations, `m` memory, `e` ECC, `t` PCIe). Some driver builds omit
`temperature.memory` → check `nvidia-smi --help-query-gpu`; drop unsupported fields if the query errors.
Also capture once: `nvidia-smi -q` (full), `nvidia-smi -L`, `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv`,
`nvidia-smi -q -d POWER,CLOCK,PERFORMANCE,TEMPERATURE` → files in `/content/metrics/`.

**(b) Instrumented update benchmark** (`/content/metrics/measure_update.py`): standalone copy of the
trainer's hot paths with CUDA events (`torch.cuda.Event(enable_timing=True)`) + wall counters; do
**not** edit `tools/train_d3_1v1.py`. It uses the trainer's own `collect_rollout_fast`? For per-step
breakdown, mirror the body of `collect_rollout_fast` (only ~65 lines) with event marks; for PPO, call
`td.ppo_update_fast` for an unbroken total and run a second instrumented mirror of its minibatch loop
for phase split. Always run an unmodified-trainer baseline alongside to ensure the mirror reproduces
the official `roll`/`e2e` numbers within ~1%.

```python
# /content/metrics/measure_update.py  (sketch; run: python measure_update.py --updates 40 --tag base)
import argparse, json, time, torch, torch.nn as nn, resource, os, sys
sys.path.insert(0, "/content/rlch")            # overlay checkout root
sys.path.insert(0, "/content/rlch/tools")
import train_d3_1v1 as td
from python.rl_trainer import RLTrainEnv, compute_gae, loss_mask

p = argparse.ArgumentParser()
p.add_argument("--updates", type=int, default=40); p.add_argument("--tag", default="run")
p.add_argument("--soccar", default="/content/rlch/collision_meshes/soccar")
p.add_argument("--count", type=int, default=32768); p.add_argument("--rt", type=int, default=None)
p.add_argument("--epochs", type=int, default=2); p.add_argument("--mb", type=int, default=32768)
p.add_argument("--no-compile", action="store_true"); p.add_argument("--cudagraphs", action="store_true")
p.add_argument("--no-bf16", action="store_true"); p.add_argument("--high-vram", action="store_true")
p.add_argument("--rewards", default=None); p.add_argument("--pool-frac", type=float, default=0.2)
p.add_argument("--nexto", default=None); p.add_argument("--nexto-frac", type=float, default=0.1)
p.add_argument("--eval-interval", type=int, default=10**9); p.add_argument("--save-interval", type=int, default=10**9)
p.add_argument("--no-normalizer", action="store_true"); p.add_argument("--env-only", action="store_true")
a = p.parse_args()
rt = a.rt if a.rt is not None else (64 if a.high_vram else 32)
torch.manual_seed(42); torch.cuda.manual_seed_all(42)
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
amp = torch.bfloat16 if (not a.no_bf16 and torch.cuda.is_bf16_supported(including_emulation=False)) else None
prof = torch.cuda.get_device_properties(0)
print(json.dumps({"event": "env", "tag": a.tag, "gpu": prof.name, "cc": f"{prof.major}.{prof.minor}",
                  "sm": prof.multi_processor_count, "torch": torch.__version__, "amp": str(amp),
                  "bf16_default_api": torch.cuda.is_bf16_supported(), "rt": rt, "count": a.count}))
env = RLTrainEnv.from_profile(td.build_d3_profile(soccar_dir=a.soccar, count=a.count, rollout_steps=rt,
                              updates=10000, epochs=a.epochs, minibatch_size=a.mb, with_state=a.rewards is not None))
raw = td.StrikerNet(d_model=256, d_pad=96, n_blocks=2, critic_d_model=384, critic_blocks=2).cuda()
model = td.CompiledPolicy(raw, cudagraphs=a.cudagraphs) if not a.no_compile else raw
opt = torch.optim.AdamW(raw.parameters(), lr=3e-4, eps=1e-5, weight_decay=1e-4, fused=True)
buf = td.RolloutStorage(rt, env.count, torch.device("cuda"))
from python.train_tools import ReturnNormalizer
norm = None if a.no_normalizer else ReturnNormalizer((env.count, 2), 0.995, torch.device("cuda"))
# ... construct optional NextoOpponent / OpponentPool / PyRewards exactly as trainer main() lines 740-760 ...
opponents = []          # replace with the trainer's (lo, hi, opp) list for the run you are profiling
py_rewards = None       # replace with td.PyRewards(stack, env) if --rewards is enabled
log = open(f"/content/metrics/updates_{a.tag}.jsonl", "a", buffering=1)
E = lambda: torch.cuda.Event(enable_timing=True)
def ev_since(ev, prev): ev.synchronize(); return prev.elapsed_time(ev)  # ms; use only at update boundaries

def timed_rollout(update):
    model.eval(); n = env.count; cur = env.obs
    w0_start = time.perf_counter()
    sec = {k: 0.0 for k in ("copy_pack","policy","opponents","env_step","rew_and_flags","trunc_sync","bootstrap_final")}
    t_roll_wall_ms = 0.0
    for t in range(rt):
        # --- copy/pack ---
        e0, e1 = E(), E(); e0.record()
        buf.q[t].copy_(cur["q"]); buf.kvp[t].copy_(td.pack_kv(cur["kv"]))
        e1.record(); e1.synchronize(); sec["copy_pack"] += e0.elapsed_time(e1)
        # --- policy forward + Gumbel sampling ---
        e0.record()
        with torch.amp.autocast("cuda", enabled=amp is not None, dtype=amp or torch.float32):
            actions, logp, values = model.act_and_value(td._packed_seat_obs(buf.q[t], buf.kvp[t]))
        e1.record(); e1.synchronize(); sec["policy"] += e0.elapsed_time(e1)
        act_2d = actions.reshape(n, 2).contiguous()
        # --- opponents (mirror trainer lines 271-278; time eager/Nexto/qm segments) ---
        # ... same opponent calls as trainer; time with e0/e1 if configured ...
        buf.actions[t].copy_(act_2d); buf.logp[t].copy_(logp.reshape(n, 2)); buf.values[t].copy_(values.reshape(n, 2))
        # --- env.step ---
        e0.record(); out = env.step(act_2d); e1.record(); e1.synchronize(); sec["env_step"] += e0.elapsed_time(e1)
        # --- reward/flags copies + optional PyRewards ---
        e0.record()
        buf.rewards[t].copy_(out.rewards)
        if py_rewards is not None: buf.rewards[t].add_(py_rewards(out, env))
        buf.terminated[t].copy_(out.terminated); buf.truncated[t].copy_(out.truncated)
        e1.record(); e1.synchronize(); sec["rew_and_flags"] += e0.elapsed_time(e1)
        # --- the per-step host sync point that exists in the trainer ---
        e0.record(); w0 = time.perf_counter()
        buf.next_values[t].zero_()
        need = env.collect_final_obs and bool(out.truncated.any())
        if need:
            with torch.amp.autocast("cuda", enabled=amp is not None, dtype=amp or torch.float32):
                v_term = model.value(td._seat_obs(env.terminal_obs)).reshape(n, 2)
            buf.next_values[t].copy_(v_term)
        torch.cuda.synchronize(); sec["trunc_sync"] += (time.perf_counter() - w0) * 1e3
        # ... reset_where(out.done[lo:hi]) for opponents ...
        cur = out.obs
    # final bootstrap (value forward)
    e0.record()
    with torch.amp.autocast("cuda", enabled=amp is not None, dtype=amp or torch.float32):
        v_last = model.value(td._seat_obs(td._rounded(cur))).reshape(n, 2)
    shifted = torch.cat((buf.values[1:], v_last.float().unsqueeze(0)), dim=0)
    trunc = buf.truncated.bool().unsqueeze(-1) & env.collect_final_obs
    buf.next_values.copy_(torch.where(trunc, buf.next_values, shifted))
    e1.record(); e1.synchronize(); sec["bootstrap_final"] += e0.elapsed_time(e1)
    # raw mean + normalizer, as trainer
    raw_mean = buf.rewards.mean().item()
    if norm is not None: norm.normalize_(buf.rewards, buf.terminated.bool() | buf.truncated.bool())
    torch.cuda.synchronize(); t_roll_wall_ms = (time.perf_counter() - w0_start) * 1e3
    return sec, raw_mean, t_roll_wall_ms

# NOTE: serializing e1.synchronize() inside timed_rollout makes sections additive but removes
# CPU/GPU overlap; run two variants: (i) "additive" (sync per section) for breakdown, and
# (ii) a single whole-rollout event pair + wall clock (no inner syncs) as the overlap-faithful total.
# Simpler still: wrap td.collect_rollout_fast with one event pair for official-like roll time and
# read per-step nsys/torch.profiler for overlap. Use this mirror only for additive attribution.

def timed_ppo(update):
    # GAE + normalisation (exactly as td.ppo_update_fast lines 329-348)
    t = {}
    e0 = E(); e0.record()
    advantages, returns = compute_gae(buf.rewards, buf.values, buf.terminated, buf.truncated, buf.next_values, gamma=0.995, lam=0.95)
    batch = rt * buf.n_envs * 2
    b_q = buf.q.reshape(batch, td.NEXTO_Q_DIM); b_kvp = buf.kvp.reshape(batch, td.PACKED_KV_DIM)
    b_act = buf.actions.reshape(batch); b_logp = buf.logp.reshape(batch)
    b_adv = advantages.reshape(batch); b_ret = returns.reshape(batch)
    valid = buf.valid_idx; ref = b_adv if valid is None else b_adv[valid]
    b_adv = (b_adv - ref.mean()) / (ref.std(unbiased=False) + 1e-8)
    n_samples = batch if valid is None else int(valid.numel())
    e1 = E(); e1.record(); e1.synchronize(); t["gae_norm"] = e0.elapsed_time(e1)
    for k in ("randperm","fwd_loss","zero_grad","backward","clip","adamw","stats_clone"): t[k] = 0.0
    acc = {"pg": 0.0, "vf": 0.0, "ent": 0.0, "kl": 0.0}
    model.train(); fused = getattr(model, "ppo_loss", None); params = list(model.parameters()); nb = 0
    for _ in range(a.epochs):
        e0.record(); perm = torch.randperm(n_samples, device=b_logp.device)
        if valid is not None: perm = valid[perm]
        e1.record(); e1.synchronize(); t["randperm"] += e0.elapsed_time(e1)
        for start in range(0, n_samples - a.mb + 1, a.mb):
            idx = perm[start:start + a.mb]; nb += 1
            args = (b_q, b_kvp, b_act, b_logp, b_adv, b_ret, idx, 0.2, 0.5, 0.01, amp)
            if a.cudagraphs: torch.compiler.cudagraph_mark_step_begin()
            e0.record(); out = fused(*args) if fused is not None else td.ppo_minibatch_loss(model, *args)
            e1.record(); e1.synchronize(); t["fwd_loss"] += e0.elapsed_time(e1)
            e0.record(); opt.zero_grad(set_to_none=True); e1.record(); e1.synchronize(); t["zero_grad"] += e0.elapsed_time(e1)
            e0.record(); out2 = out[0] if isinstance(out, tuple) else out; out2.backward(); e1.record(); e1.synchronize(); t["backward"] += e0.elapsed_time(e1)
            e0.record(); nn.utils.clip_grad_norm_(params, 0.5); e1.record(); e1.synchronize(); t["clip"] += e0.elapsed_time(e1)
            e0.record(); opt.step(); e1.record(); e1.synchronize(); t["adamw"] += e0.elapsed_time(e1)
            e0.record(); stats = torch.stack(tuple(x.detach() for x in out[1:5])).clone(); e1.record(); e1.synchronize(); t["stats_clone"] += e0.elapsed_time(e1)
            for i, k in enumerate(("pg","vf","ent","kl")): acc[k] += float(stats[i])
    t["n_minibatches"] = nb; t["total"] = sum(v for k, v in t.items() if k != "n_minibatches")
    for k in ("pg","vf","ent","kl"): t[k] = acc[k] / max(nb, 1)
    return t
```

The sketch shows the right measurement points; for the actual run adapt it to the overlay's current
API and mirror `pool`/`nexto`/`qm`/`py_rewards` exactly from `train_d3_1v1.main()` lines 740–760.
If mirroring is undesirable, use unmodified `td.collect_rollout_fast` / `td.ppo_update_fast` timed by
one event pair each (official-style measurements) and get per-phase attribution from `nsys` /
`torch.profiler` kernel tables (§4.2), which requires no code change at all.

In the per-update loop:
- Record wall `t0=time.perf_counter()` after `torch.cuda.synchronize()`, run rollout (official or
  mirrored), `torch.cuda.synchronize()`, `t_roll`, run `td.ppo_update_fast(...)`,
  `torch.cuda.synchronize()`, `t1`; append `{"update": u, "t_roll": t_roll-t0, "t_ppo": t1-t_roll,
  "e2e": t1-t0, "roll_sps": batch/(t_roll-t0), "e2e_sps": batch/(t1-t0), "sec": ..., "cpu_utime":
  resource.getrusage(...).ru_utime, "cpu_stime": ..., "nvcsw": ..., "nivcsw": ...,
  "mem_alloc": torch.cuda.memory_allocated(), "mem_reserved": torch.cuda.memory_reserved(),
  "max_alloc": torch.cuda.max_memory_allocated(), "clocks": ...}` to JSONL, flush each update.
- Before updates 1–3 skip (compile/warmup); log every update 1…`--updates` so the settling curve is
  visible at 4 s resolution.
- Run once per session with `--tag base` for 60–80 updates (~5–6 min at 4.2 s/update) and start
  `dm.py` just before. Also run `python tools/train_d3_1v1.py --soccar ... --checkpoint-dir /content/ckpt_prod_probe --updates 3`-
  style minimal sanity? Prefer not to mix; the official baseline can be a 40-update run with scratch
  dir and `--eval-interval 1000000 --save-interval 1000000` to isolate the trainer's normal hot loop.
- Record `nvidia-smi --query-gpu=...` once at each update boundary too (clocks/power/temp instant),
  since 1 Hz sampling may alias phase transitions between roll and PPO.

**(c) `torch.profiler` wrapper** (`/content/metrics/torch_prof.py`): wrap one official update after
warmup; no trainer edits:

```python
from torch.profiler import profile, ProfilerActivity, schedule, tensorboard_trace_handler
# ... same setup as measure_update; run 2 warmup updates; then:
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
             schedule=schedule(wait=0, warmup=1, active=2, repeat=1),
             on_trace_ready=tensorboard_trace_handler("/content/metrics/trace_" + tag),
             record_shapes=False, profile_memory=False, with_stack=False) as prof:
    for u in range(3):
        rollout_and_ppo_once()          # exact td.collect_rollout_fast + td.ppo_update_fast
        prof.step()
print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=40))
print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=40))
```

Compare the same trace fresh (updates 3–5) and settled (updates 40–42) in the *same* run. Look at
sum of CUDA kernel durations vs wall per update, CPU→CUDA gaps, `cudaStreamSynchronize` / `cudaMemcpy`
/ `CachingAllocator` entries, and the operator names under `act_and_value` vs `ppo_minibatch_loss`.

### 4.2 `nsys` / `ncu`

- `nsys` (installed per PROFILE_REPORT on Colab images; if missing `pip -q install nsight-sys` or
  skip; `nsys --version`):
  ```bash
  nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node --sample=cpu --stats=true \
      -o /content/metrics/nsys_base --force-overwrite=true \
      python /content/metrics/measure_update.py --updates 12 --tag base_nsys
  nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum,osrt_sum \
      /content/metrics/nsys_base.nsys-rep
  ```
  `--trace=cuda,nvtx,osrt` + `--sample=cpu` shows both host call stacks and GPU kernels. For the
  fresh-vs-settled contrast either profile a 12-update window starting at update 1 and another
  separate 12-update window after 50 warm updates in one process (custom script), or profile 70
  updates and compare first vs last third in the sqlite export. Check: per-update gap between
  `act_and_value` launches and `env.step` graph launch; host API time; `cudaGraphLaunch` duration;
  kernel-name durations for PPO's big GEMMs vs elementwise/cast kernels.
- `ncu` may be blocked on Colab by `ERR_NVGPUCTRPERM`; if so report fallback. Do **not** run `ncu`
  on the whole trainer (replays every kernel, huge slowdown, thermal perturbation). Profile isolated
  microbenchmarks only:
  ```bash
  ncu --set full --launch-skip 20 --launch-count 5 -o /content/metrics/ncu_bf16_gemm \
      python /content/metrics/micro.py --kernel gemm_bf16
  ```
  Useful metrics for PPO minibatch/fwd+bwd and policy forward: `sm__throughput.avg.pct_of_peak_sustained_elapsed`,
  `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`,
  `dram__throughput.avg.pct_of_peak_sustained_elapsed`, `dram__bytes_read.sum`, `dram__bytes_write.sum`,
  `lts__t_sector_hit_rate.pct`, `sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed`
  (names vary by version; `--query-metrics`). This is how to replace the ESTIMATE activation-traffic
  numbers in §5 with measured DRAM bytes for one policy forward and one PPO fwd+bwd minibatch.

### 4.3 Microbenchmark suite (`/content/metrics/micro.py`) and how to run it fresh vs hot

Run from the same process: (1) immediately after CUDA initialisation and 2 s idle (cool/fresh),
(2) immediately after 60 baseline updates (hot/settled), (3) optionally every 10 updates. All inputs
preallocated; events around N repetitions after warmup; `torch.cuda.synchronize()` around repeats;
report ms and effective TFLOP/s or GB/s. Keep each burst short (<2 s) or run bursts at both states.

| Microbench | Shape / code | Purpose | Fresh→settled expectation if H1 (clock) | If H2 (host) |
|---|---|---|---|---|
| HBM copy | `dst.copy_(src)` for 256 MB fp32 (512 MB traffic) ×20 | achievable HBM bandwidth | GB/s drops ~10–14% | constant |
| BF16 GEMM (cuBLAS) | `torch.mm` on `[32768,384] @ [384,384]` (and 256/256), bf16 autocast/fp32 out, ×50 | achievable tensor-core TFLOPs at PPO-like shapes | TFLOPs drops ~8–14% | constant |
| BF16 fused MLP fwd | warmed compiled `act_and_value` on fixed `[65536, 32]/[65536,242]` bf16/fp32 inputs, ×32 iterations back-to-back, events around whole loop (no host sync inside) | pure GPU policy-forward cost per rollout-step batch | time increases ~10% | constant |
| PPO minibatch fwd+bwd | fixed `[32768,...]` gathered inputs, compiled `ppo_loss` + backward + AdamW, ×8 iterations, no host sync inside | pure GPU PPO throughput | time increases ~6–12% | constant (or small) |
| Env step only | `env.step(actions_fixed)` ×64, no policy, events around each step or whole loop | physics+obs+reset GPU cost & state drift | increases with clock | constant; if drift → H4 |
| Empty compiled graph / elementwise chain | `torch.compile` trivial `x*2+1` on fixed input ×1000, and `torch.add` eager ×1000 | launch/Python/guard overhead, no GPU work | constant or tiny | grows if host; exposes CPU dispatch cost |
| Gather/cast only | `b_q[idx].float(); b_kvp[idx].float()` ×64 | PPO input-prep cost (uncached gathers) | memory-bound: ~proportional to mem clock (usually constant) | CPU dispatch flat |

`micro.py` sketch:

```python
import torch, time, json, sys, torch.nn as nn
sys.path.insert(0, "/content/rlch"); sys.path.insert(0, "/content/rlch/tools")
import train_d3_1v1 as td
def bench(fn, iters=20, warm=3):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters): fn()
    e.record(); e.synchronize(); return s.elapsed_time(e) / iters
def run_suite(tag):
    out = {"tag": tag}
    a = torch.randn(64*1024*1024, device="cuda"); b = torch.empty_like(a)
    ms = bench(lambda: b.copy_(a), iters=20); out["copy_256MB_ms"] = ms; out["copy_GBps"] = 2*a.numel()*4/ms/1e6
    for (M, K, N) in ((32768,384,384),(32768,256,256),(32768,352,256),(65536,242,256)):
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16); w = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
        ms = bench(lambda: torch.mm(x, w), iters=50); out[f"bf16_gemm_{M}x{K}x{N}_ms"] = ms
        out[f"bf16_gemm_{M}x{K}x{N}_TF"] = 2*M*K*N/ms/1e9
        del x, w
    raw = td.StrikerNet(d_model=256, d_pad=96, n_blocks=2, critic_d_model=384, critic_blocks=2).cuda().eval()
    model = td.CompiledPolicy(raw)
    q = torch.randn(65536, td.NEXTO_Q_DIM, device="cuda"); kvp = torch.randn(65536, td.PACKED_KV_DIM, device="cuda")
    obs = {"q": q, "kvp": kvp}
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(3): model.act_and_value(obs)
        ms = bench(lambda: model.act_and_value(obs), iters=32, warm=2); out["policy_fwd_batch65536_ms"] = ms
    print(json.dumps(out)); return out
# call run_suite("fresh") right after setup; run baseline updates; call run_suite("hot")
```

Expected values as sanity checks (ESTIMATE): L4 HBM copy 200–260 GB/s achievable; BF16 GEMM at
`32768x384x384` maybe 40–90 TFLOPS depending on cuBLAS/torch version (peak 121); compiled policy
forward on 65,536 seats should be single-digit to low-tens ms if GPU-only; PPO loss+backward on 32,768
~10–25 ms. If `policy_fwd_batch65536_ms` is ~10–20 ms but the rollout step takes ~62–69 ms, the
remainder is copies/opponents/env/host gaps — direct attribution.

### 4.4 Clock locking and power-limit tests (only if `nvidia-smi` permits; reversible)

Check capability/permissions first (Colab notebook runs as root on the VM but the NVIDIA container
may restrict NVML setter calls):

```bash
nvidia-smi -q -d POWER,CLOCK,PERFORMANCE | tee /content/metrics/gpu_caps.txt
nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,clocks.mem,clocks.max.mem,power.limit,power.default_limit,power.min_limit,power.max_limit,power.max_limit --format=csv
```

- **Clock lock at a fixed SM clock** (use the max reported `clocks.max.sm`, e.g. 2040 MHz on L4;
  do not lock above max):
  ```bash
  nvidia-smi -lgc 2040,2040            # L4 example; substitute queried max
  # run: python /content/metrics/measure_update.py --updates 60 --tag locked_clock
  # ... full run, restore immediately afterwards:
  nvidia-smi -rgc
  ```
  If permission denied (`Insufficient Permissions` / `N/A`), record that and skip; do not attempt
  other tricks. Interpretation: throughput sawtooth disappears and roll/PPO stay at fresh values →
  H1 confirmed. Sawtooth persists with SM clock pinned at max → H1 refuted (unless `dmon` shows the
  lock didn't hold; verify `clocks.sm` in dmon stays flat). If clock lock itself lowers fresh
  throughput (e.g., max reported > sustained), compare hot-locked to hot-default.
- **Power-limit sweep** (only if `power.min_limit`/`power.max_limit` are settable):
  ```bash
  nvidia-smi -pl 60                     # example lower cap; check min_limit first
  # run 40-update measure_update --tag pl60
  nvidia-smi -pl <default_limit>        # restore (e.g., 72)
  nvidia-smi -pl <max_limit>            # optional raise test if supported
  ```
  Interpretation: if H1 (power cap binding), lowering cap reduces power.draw to new limit and slows
  both roll and PPO roughly proportionally; raising to max speeds them; if default already equals
  max (72 W) and power.draw never approaches it, cap is not binding. Always restore default in a
  `finally`/next cell and verify with `nvidia-smi -q -d POWER`.
- **Idle/thermal probe**: log dmon for 60 s while running the baseline; correlate `clocks.sm` with
  wall time and with per-update `t_roll`, `t_ppo`. Also read throttle reason bitmask
  (`clocks_throttle_reasons.active`; `0x0` = none). If `SW Power Cap` bit set while power.draw ≈
  power.limit → power-limited; if active=0 and clocks stable → H1 out.
- **Do not** change persistence mode, ECC, MIG, GPU reset, or memory clocks; do not lock clocks on a
  shared production session; restore `-rgc` and default power limit at the end. All software toggles
  below are in-process and require no root.

### 4.5 Toggle experiment matrix (each: fresh vs settled, scratch dirs, local disk)

For each row run `/content/metrics/measure_update.py --updates 45 --tag <tag> <flags>` (≈3–7 min each)
or the unmodified trainer with a scratch local checkpoint dir and `--eval-interval/save-interval`
disabled unless that is the tested factor. Order: baseline → each toggle → baseline repeat, to
separate session-to-session drift from toggle effects. Compare mean t_roll/t_ppo over updates 3–8
(fresh) and 33–43 (settled); report fresh/settled ratio per phase. Approximate test-time budget on L4:
9 runs ×5–7 min ≈ 50–60 min, well within a Colab session.

| Exp | Toggle / flags | What it isolates | Predicted result & magnitude (ESTIMATE, L4) | Confirms / refutes |
|---|---|---|---|---|
| B0 | default (compile on, cudagraphs off, bf16 on, no opponents/rewards in measure script; `--eval/save` disabled) | baseline transient | t_roll ~1.9–2.0 s fresh → ~2.2 s settled; t_ppo ~2.1 s flat | reproduces user table in controlled harness |
| E1 | default + dmon + per-phase events + nsys/torch.profiler | H1 vs H2 vs H4 | GPU kernel sums flat if H2; growing env_step if H4; clocks drop if H1 | primary discriminator |
| E2 | `--no-compile` | compile/guard/dispatch cost; H2/H3 | rollout slower (eager Python per step; maybe +20–100% t_roll); PPO likely much slower (+30–150%). If transient disappears and steady state equals fresh eager speed → compile/CPU-side; if persists → not compile | compile dependence of transient |
| E3 | `--cudagraphs` (with compile) | recorded 0.63 vs 1.05 M/s; graph replay path | PPO slower substantially (graphed loss re-copies whole advantage buffer per minibatch; PPO +40–70% pointwise; e2e −30–40%); rollout same or slightly worse/better (no gain on L4); on A100 rollout could gain ~10–30% if launch-bound, PPO still recopy-limited; on T4 retire if slower | confirms recorded L4 result; tells whether graphs help rollout on faster GPUs |
| E4 | `--no-bf16` (on T4 also compare default vs `--no-bf16`) | bf16 tensor-core path vs fp32/TF32; cast overhead | L4: with autocast off, `allow_tf32=True` → TF32 GEMMs (peak 121 TF like bf16) but fp32 activations double saved traffic and lose half mantissa; PPO +30–100% slower, roll +10–40% slower. On A100 TF32 156 TF vs BF16 312; similar slower. On T4 no TF32: `--bf16` and `--no-bf16` should be identical if amp_dtype resolves None; if default crashes or enables emulated bf16, this reveals it | isolates bf16 benefit & T4 fallback |
| E4b | `NVIDIA_TF32_OVERRIDE=0 python ... --no-bf16` | true IEEE fp32 vs TF32 | PPO even slower (compute-bound floor 1.19 s/update at 100% FP32 peak just for GEMMs) | documents TF32 confound |
| E5 | `--rewards configs/rewards_d3.toml` vs off | Python RewardStack + state obs overhead on rollout | adds `state` output to obs (69 fp32/seat) + each-step PyRewards (done.bool, where, compiled 21-term stack, prev copy): t_roll +5–30% (+0.1–0.6 s/update); PPO unchanged except same valid samples; if `--rewards` on with device_rewards=false, trainer also zeroes 10 device reward weights outside timer (free) | level cost, not drift; if transient only exists with rewards on → H5 |
| E6 | `--nexto <nexto-model.pt> --nexto-frac 0.1` vs off; `--qm <policy_dir> --qm-frac 0.1` (if available) vs off; `--pool-frac 0.2` vs 0 vs 0.4 | opponent forward/observe/reset costs & PPO valid-sample reduction | Nexto TorchScript 3277 arenas/step: t_roll +0.05–0.4 s?; qm vmap of 3277 tiny ONNX graphs could add several ms–tens ms per step (large, measure); pool snapshot eager StrikerNet on 6554 seats/step ~similar to 0.1× policy fwd; **PPO time falls** as valid samples drop: pool 0→0.2 drops minibatches/epoch 64→57 (−11% PPO work), pool+nexto+qm → 51 (−20%) → t_ppo decreases 5–20% (unless per-sample cost rises due to gather locality). Important: don't misread PPO time changes as GPU speed | isolates fixed opponent cost & sample masking; not cause of drift if persists with all off |
| E7 | `--high-vram` (T=64, pool 32) vs default; explicit `--rollout-steps 16` | T effect on transient & throughput; memory scaling | B doubles, PPO 2× minibatches (same 32768 minibatch) → t_roll/t_ppo roughly double if per-sample costs constant; memory +~1.2 GB. Transient % should match if per-step host overhead independent of T (host overhead per step × T so % same); if transient grows with T, per-step memory/thermal effect; if shrinks, something per-update | T/config check; on T4/16 GB fine for T=64 in theory (~4–5 GB), but test T=32 first |
| E8 | `--minibatch-size 16384, 65536`; `--epochs 1`; `--no-return-norm` on/off | PPO time scaling; normalizer cost inside roll window | epochs=1 halves t_ppo; minibatch 16384 doubles iterations/launches and lowers GEMM efficiency → per-sample cost ↑ (maybe +10–40%); 65536 fewer iterations/higher efficiency → maybe −5–20% per sample but activation memory ~1.4–2.8 GB; `--no-return-norm` removes 32-iteration fp64 loop from roll window (likely only ~5–20 ms/update, <1% roll; measure) | attributes PPO & normalizer; not drift |
| E9 | eval/save schedule: default (25/25, Drive dir) vs `--eval-interval 1000000 --save-interval 1000000 --checkpoint-dir /content/ckpt_scratch` | H6 and timeline gap | default schedule wall/update > e2e by eval+save cost; disabling removes gap; transient in roll should remain (since timers exclude them) unless thermal/Drive interference is significant. If roll decay disappears only without eval/save → H6/thermal from eval | separates schedule overhead from restart sawtooth |
| E10 | `--count` {8192, 16384, 32768, 65536} × T {16, 32} on micro/official harness | fixed vs per-sample costs; batch scaling | t_roll/t_ppo should be affine in samples/update; per-update fixed host/launch overhead shows as intercept. On L4 at 0.5 M/s likely intercept significant in rollout. VRAM at N=65536 T=32: rollout buffers 2.4 GB + obs buffers ~0.6 GB + activations (minibatch fixed 0.73 GB) → fits 24 GB | quantifies fixed overhead to remove |
| E11 | `--ticks` {4, 8, 16} in measure script | env physics share | env_step time scales with ticks; at ticks=8 estimate ~1–5 ms/step; if env_step is tiny share, H4 cannot explain 10% | bounds physics contribution |
| E12 | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (env, before process) vs default; `TORCH_LOGS=recompiles,graph_breaks,guard_added` to file | allocator/compile state H3 | if recompiles occur or allocator churn appears in trace, addresses H3; otherwise rules out | H3 |
| E13 | Pin CPU affinity `taskset -c 0-3` (optional) / log `mpstat 1`, `ps -L`; run a pure Python busy-loop timing beside training | host contention H2 | if Python loop throughput/CPU time per update varies with roll latency and steal grows → host CPU; no fix via trainer except fewer syncs/smaller Python path | H2 |

**Minimum decisive session** (if Colab time is tight, ~35–45 min): `run.jsonl` parse → B0 with dmon
and per-update logging (60 updates, ~5–6 min) → E1 microbench fresh/hot at updates 1 and 60 → E9
(40 updates, no eval/save, local dir) → E3 (`--cudagraphs`, 25 updates) → E2 (`--no-compile`, 15
updates) → E4 (`--no-bf16`, 25 updates) → optional E5/E6 one run each. Clock-lock test takes one
extra 50-update run if permitted. Keep every raw JSONL/CSV and copy them off Colab before the
runtime is released.

**Interpretation shortcut for E1:** in the same process, if
`t_roll settled − t_roll fresh` is ~0.2–0.3 s while the summed CUDA duration of all rollout kernels
changes by <0.03 s and `dmon` clocks/power are stable → **H2 host-side confirmed**. If CUDA kernel
durations grow by ~10% and `clocks.sm` dropped ~10% with PPO minibatch CUDA time also growing ~5–10%
→ **H1 confirmed** (then lock clock / lower power cap to verify causality). If only `env.step` grows
and `done` rates / hot-wall-cold mix drift → **H4**. If GPU kernels flat, clocks flat, and
`process_time`/steal grows → **H2 specifically Colab CPU contention** (mitigate by fewer per-step
Python ops/syncs, not by GPU flags).

---

## 5. Roofline: L4, T4 and A100

### 5.1 Work per update (exact FLOP counts; DERIVED from code)

Default new architecture (d256/96/2blk + critic384/2blk). `B=2,097,152` samples/update (T=32,N=32768).

| Component | Per sample | Per update (full batch) |
|---|---:|---:|
| Rollout policy forward (`act_and_value`, computes actor+critic trunks) | 2.508 MFLOPs | 2.097M × 2.508M = **5.26 TFLOPs** |
| PPO per epoch `evaluate_actions_and_value` fwd + loss + backward | 7.316 MFLOPs | 2.097M × 7.316M = 15.34 TFLOPs |
| PPO 2 epochs, 64 minibatches/epoch (128 total) | — | **30.69 TFLOPs** |
| **Total, full batch** | — | **35.95 TFLOPs/update** |
| Total with 20% samples masked by opponents (51 mb/epoch, 102 total) | — | rollout 5.26 + PPO 24.55 = **29.81 TFLOPs** |
| Older 1-block shared-critic config (425,531 params) | fwd 0.841, fwd+bwd 2.433 | rollout 1.76 + PPO 10.21 (128 mb) = **11.97 TFLOPs**; with 20% mask **9.93 TFLOPs** |

- `FlopCounterMode` counts matmul FLOPs (2 per MAC). LayerNorm, SiLU, softmax/log-softmax, gathering,
  clip, entropy, optimiser elementwise ops are extra and not included; they add instructions and
  memory traffic but not tensor-core FLOPs. Cudagraphs/compile do not change FLOPs.
- Parameter memory: 1.265M fp32 params = 5.06 MB weights + 5.06 MB grads + 10.1 MB AdamW moments
  (exp_avg, exp_avg_sq) ≈ 20 MB; negligible bandwidth vs activations. Autocast caches bf16 weight
  copies ≈2.3 MB (L2-resident).

**Activation-memory traffic (MEASURED saved-tensor counts via autograd hooks on the actual model):**

| Architecture / precision | Unique activations saved for backward per sample (excl. params) | Per minibatch 32,768 | PPO fwd-write + bwd-read HBM traffic per update (128 mb, full batch) |
|---|---:|---:|---:|
| New default, fp32 | 42,660 B | 1.398 GB | 2 × 1.398 GB × 128 = **358 GB** |
| New default, bf16 autocast | 22,308 B (per-sample; plus 2.30 MB shared cached bf16 weights) | 0.731 GB | 2 × 0.731 GB × 128 = **187 GB** |
| Older 1-block shared, bf16 | 10,120 B | 0.332 GB | 85 GB |

- These are compulsory saved activation sizes (forward writes, backward reads); they do not count
  weights, inputs, outputs, gradient accumulation, reduction passes, or recomputation. HBM traffic
  is at least ~2× saved bytes because activations (0.73–1.4 GB/minibatch) exceed the 48 MB L4 L2 by
  15–30×, so forward outputs are written back to HBM and reread in backward. `torch.compile` fuses
  elementwise sequences but cannot keep GEMM outputs on-chip across layers at these batch sizes, so
  the estimate is representative, though real DRAM bytes should be measured with `ncu`.
- Rollout forward (no-grad): no saved tensors, but intermediates are still produced/consumed. Per
  sample ~22 KB bf16 of intermediate writes → **~47 GB per update single-pass** (plus reads; some
  L2 hits because one step's 65,536 seats × ~1 KB/layer = 16–64 MB per layer ≈ L2 size). This is
  tiny compared to PPO's 187 GB but not zero.
- Environment/rollout buffers: per step `q`/`kv` fp16 writes 4.2 + 31.7 MB; `pack_kv` reads full
  fp32 kv 232.8 MB and creates a 63.4 MB fp32 temp; fp16→fp32 casts of `q` and `kvp` read 35.9 MB
  and write 71.8 MB; env writes full fp32 obs `q` 8.4 MB + `kv` 232.8 MB per step; `rl_state_`
  snapshot copies 416 B × 32768 = 13.6 MB read + 13.6 MB write per step. Rough total ~0.7–0.9 GB
  per step → **~25–30 GB/update**, <10% of PPO traffic, but it is many small kernels/launches and
  full fp32 KV export of 37×24 tokens when only 242 values are kept is pure waste (optimisation
  target for the implementation team, not this report).
- Physics: at 63 M agent-steps/s (`402589f`), 2.097 M agent-steps = **33 ms/update** (~1.7% of 1.98 s
  rollout); older 37.7–38.2 M/s → 55 ms/update. Even a 2× physics slowdown is <3% of rollout.

### 5.2 Achieved utilization of L4 at 0.5 M/s (DERIVED)

- Fresh U335: 35.95 TFLOPs / 4.112 s = **8.74 TFLOPs/s = 7.2% of L4 BF16 dense peak (121 TF)**;
  relative to 80%-valid 29.81 TF → 7.25 TF → 6.0% peak.
- Rollout forward: 5.26 TF / 1.978 s = 2.66 TF/s (2.2% of peak) at 65,536 seats per step
  (164.4 GFLOPs per step; at peak 1.36 ms vs measured 61.8 ms/step).
- PPO: 30.69 TF / 2.134 s = **14.4 TFLOPs/s = 11.9% of BF16 peak**.
- Implied HBM traffic at least ~187 GB PPO + ~25–90 GB rollout per update ≈ 210–280 GB / 4.11 s =
  **50–68 GB/s ≈ 17–23% of 300 GB/s**. Real traffic is higher (reads, weights, reductions, DRAM
  write-allocate), so utilization may be ~25–35%, still far from saturation.
- PPO memory floor: 187 GB / 300 GB/s = **0.62 s/update** (bf16 saved) or 1.19 s (fp32 saved);
  plus gather/cast/inputs/outputs maybe +0.1–0.2 s; observed t_ppo 2.13 s → **2.5–3× above its
  activation-bandwidth floor**. PPO GEMM compute floor 0.254 s. So PPO is memory/latency/launch
  inefficient, not tensor-core-saturated.
- Rollout floor: compute 43 ms (5.26 TF/121), activation writes ~156 ms (47 GB/300), env ~33–55 ms,
  obs/copies ~0.08–0.12 s (25–30 GB/300), total GPU-only lower bound ≈ **0.3–0.45 s/update** if all
  kernels ran back-to-back at roofline; observed 1.98 s → **4.5–6.5× above**; the extra ~1.5–1.7 s
  over 32 steps is ~47–53 ms/step of launch/latency/host-gap time. This is the single largest
  recoverable pool in the trainer.

### 5.3 Theoretical ceilings and realistic L4 expectations (ESTIMATE)

| Bound | Time/update (T=32 full batch) | e2e M agent-steps/s | Assumptions |
|---|---:|---:|---|
| Absolute BF16 tensor peak (35.95 TF / 121 TF) | 0.297 s | **7.06 M/s** | 100% dense BF16 peak on every matmul, zero memory/launch/optimizer time; unreachable |
| Same with 80% opponent-masked PPO (29.81 TF) | 0.246 s | **8.51 M/s** | same |
| L4 activation-HBM floor (new default, bf16 saved, PPO 187 GB + rollout 47 GB) | ≥0.78 s | ≤**2.69 M/s** | 300 GB/s at 100% efficiency, perf/bandwidth overlap perfect, no extra traffic/physics; optimistic lower bound on achievable time. With realistic 70–85% of peak and extra traffic → 0.9–1.3 s |
| "All avoidable overhead removed", realistic L4 | **0.85–1.3 s** | **1.6–2.5 M/s** | PPO 0.65–0.95 s (memory-bound, fused elementwise, no recopy, fewer launches), rollout 0.35–0.55 s (GPU-only, host syncs/launch gaps reduced), physics ~0.04–0.06 s; overlaps at best |
| Target ≥1.0 M/s (2× current 0.5) | ≤2.10 s/update (T=32), ≤1.05 s per 1.05M-step half-update | 1.0 M/s | Needs −2.0 s/update from 4.11–4.37 s: e.g., rollout −0.2 to −0.4 s (host/launch reduction) + PPO −0.7 to −1.2 s (fuse cuts/activation traffic/minimise gather & casts) + no regression from GPU clock; plausible without touching physics |
| L4 genuine FP32 (no TF32, no bf16) vector peak 30.3 TF | 1.19 s compute alone (35.95/30.3) | ≤1.77 M/s | 100% FP32 FMA peak; fp32-saved activation memory (358 GB→1.19 s) is the same order, so absolute roof ≈1.19 s (1.77 M/s); realistic with partial overlap/efficiency **0.6–1.2 M/s** (ESTIMATE). Trainer normally uses bf16 or TF32; this is only the `--no-bf16` + `NVIDIA_TF32_OVERRIDE=0` case |
| L4 `--no-bf16` with `allow_tf32=True` (TF32 peak 121 TF) | compute 0.30 s, fp32-saved HBM 358 GB→1.19 s | ≤~1.6–2.0 M/s | TF32 tensor compute but fp32-sized activations; actual tensor FLOPs same as BF16, ~memory floor 1.19 s → ~1.6 M/s roof; mantissa accuracy differs (risk: not numerically equivalent to bf16/fp32) |

**Realistic ceiling:** with the current network and algorithm, **~1.6–2.5 M agent-steps/s e2e on L4
is the realistic "all avoidable overhead removed" roof** (memory-bound by saved activations more than
by FLOPs). Reaching the 1.0 M/s user goal requires roughly halving the update time: ~0.15–0.3 s from
rollout (host sync/launch/opponent/copy overhead) and ~0.6–1.0 s from PPO (activation traffic,
gather/cast, elementwise/launch overhead). Going beyond ~2.5 M/s needs algorithmic/memory changes
(activation checkpointing/recomputation, lower-precision saved activations, smaller critic, fewer
epochs/minibatch trade-off), not just removing overhead. All are ESTIMATES until E1/microbench/ncu
measure real DRAM bytes and achieved bandwidths.

### 5.4 Hardware comparison matrix (L4 / T4 / A100) — verified specs

NVIDIA official: compute capabilities L4 8.9, A100 8.0, T4 7.5 [CUDA GPUs page](https://developer.nvidia.com/cuda/gpus);
Turing has 64 FP32 cores + 8 Tensor Cores per SM, FP16/INT8/INT4/1-bit tensor modes, no BF16/TF32
[Turing Tuning Guide](https://docs.nvidia.com/cuda/turing-tuning-guide/index.html); Ampere adds
BF16/TF32/FP64 tensor modes, A100 40 MB L2, ~1550 GB/s [Ampere Tuning Guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html);
Ada has 48 warps/SM, 128 KB combined L1, 100 KB smem/SM, exp. FP32 2×/SM vs 8.0
[Ada Tuning Guide](https://docs.nvidia.com/cuda/ada-tuning-guide/index.html). Product pages:
[L4](https://www.nvidia.com/en-us/data-center/l4/), [T4](https://www.nvidia.com/en-us/data-center/tesla-t4/),
[A100](https://www.nvidia.com/en-us/data-center/a100/). Colab GPU type availability varies by plan and
over time [Colab FAQ](https://research.google.com/colaboratory/faq.html); L4/A100 are premium
compute-unit choices, T4 is the free-tier typical GPU. All figures below for A100 are SXM4 40GB/80GB
variants (Colab typically exposes A100-SXM4-40GB; confirm with `nvidia-smi -L`).

| Property | **NVIDIA L4** (observed) | **NVIDIA T4** | **A100 40GB SXM4** | **A100 80GB SXM4** |
|---|---|---|---|---|
| Architecture / CC | Ada, `sm_89` | Turing, `sm_75` | Ampere, `sm_80` | Ampere, `sm_80` |
| SMs | 58 | 40 | 108 | 108 |
| CUDA cores (FP32) | 7,424 (128/SM) | 2,560 (64/SM) | 6,912 (64/SM) | 6,912 |
| Tensor Cores | 232 (4th gen; 4/SM) | 320 (2nd gen; 8/SM) | 432 (3rd gen; 4/SM) | 432 |
| Boost clock (reference) | ~2,040 MHz (30.3 TF FP32 / (58×128×2) ≈ 2.04 GHz) | ~1,590 MHz (8.1 TF FP32 / (40×64×2) ≈ 1.58 GHz) | ~1,410 MHz (19.5 TF FP32 / (108×64×2) ≈ 1.41 GHz) | ~1,410 MHz |
| FP32 vector peak (dense) | 30.3 TFLOPs | 8.1 TFLOPs | 19.5 TFLOPs | 19.5 TFLOPs |
| TF32 tensor peak (dense) | 121 TFLOPs | **none** | 156 TFLOPs | 156 TFLOPs |
| BF16 tensor peak (dense) | 121 TFLOPs | **none** (no BF16 MMA) | 312 TFLOPs | 312 TFLOPs |
| FP16 tensor peak (dense) | 121 TFLOPs | 65 TFLOPs | 312 TFLOPs | 312 TFLOPs |
| FP8 tensor peak | 242 TFLOPs | none | none | none |
| Memory | 24 GB GDDR6, ECC | 16 GB GDDR6 | 40 GB HBM2 | 80 GB HBM2e |
| Memory bandwidth | 300 GB/s | 320 GB/s | 1,555 GB/s | 2,039 GB/s |
| L2 cache | 48 MB | 4 MB | 40 MB | 40 MB |
| Shared mem / SM | 100 KB | 64 KB | 164 KB | 164 KB |
| TDP / power cap | **72 W** (hard cap per user/Colab; official TDP 72 W) | 70 W | 400 W | 400 W |
| CUDA graphs | yes | yes (Volta+) | yes | yes |
| `torch.compile`/Triton | supported | supported in principle (sm_75; test on image) | supported | supported |
| bf16 autocast in current trainer | yes (`amp_dtype=torch.bfloat16`) | **problematic** — see below | yes | yes |
| TF32 via `allow_tf32=True` | yes (when not bf16 autocast) | no (no TF32 hardware) | yes | yes |
| Colab availability | premium GPU (compute units), subject to availability | free-tier typical / subject to availability | premium (compute units / Pro+ / pay-as-you-go), usually 40GB SXM | less common on Colab than 40GB; check actual runtime |

Boot notes: T4 16 GB vs L4 "23,034 MiB usable" (24 GB card) vs A100 40/80 GB. Bandwidth and SM counts
should be confirmed on the actual allocated GPU with `nvidia-smi --query-gpu=name,memory.total,clocks.max.sm,clocks.max.mem,power.limit,power.max_limit --format=csv`
and `torch.cuda.get_device_properties(0)`.

### 5.5 Roofline ceilings for each GPU (same work, T=32, full batch 35.95 TFLOPs/update)

**Compute-only time at 100% dense peak** (unreachable in practice; memory/launch lower bounds below):

| GPU | BF16/FP16 tensor time → e2e ceiling | with 20% opponent mask | FP32 vector time → ceiling | Notes |
|---|---|---:|---|---|
| **L4** | 0.297 s → **7.06 M/s** | 0.246 s → 8.51 M/s | 1.19 s → 1.77 M/s | TF32 peak = BF16 121 TF; fp32 activations memory ~1.2 s floor |
| **T4 (current fp32 path)** | — (none) | — | **4.44 s → 0.47 M/s** | with 20% mask 3.68 s → 0.57 M/s; *hard compute ceiling of current fp32 path; cannot reach 1.0 M/s for this config* |
| **T4 (if FP16 tensor-core AMP were implemented)** | 0.553 s → **3.79 M/s** | 0.459 s → 4.57 M/s | 4.44 s → 0.47 M/s | requires fp16 autocast + GradScaler/fp32 master weights (code change); not a current flag |
| **A100 40GB SXM** | 0.115 s → **18.2 M/s** | 0.096 s → 21.95 M/s | 1.84 s → 1.14 M/s | TF32 156 TF gives 0.23 s → 9.1 M/s |
| **A100 80GB SXM** | 0.115 s → **18.2 M/s** | 0.096 s → 21.95 M/s | 1.84 s → 1.14 M/s | same compute as 40GB; higher BW |

**Memory-roof estimate for new default under bf16-like activation saving (per-sample saved traffic
from §5.1; PPO 187 GB + rollout 47 GB at full batch; 2× for fp32 saving):**

| GPU | HBM time, bf16-like activations (187+47 GB)/BW | HBM time, fp32 saved (358+89 GB)/BW | Realistic e2e ceiling given launch/host overhead (ESTIMATE) |
|---|---:|---:|---|
| L4 (300 GB/s) | 0.78 s → ≤2.7 M/s | 1.49 s → ≤1.4 M/s | **1.6–2.5 M/s** if L4-specific overhead removed; ~2.1–3.3 M/s if fully memory-roof-limited at 80–100% bandwidth |
| T4 (320 GB/s) | 0.73 s (memory would allow ~2.8 M/s) but fp32 compute is 4.44 s → **fp32 compute-bound at 0.47 M/s ceiling**; with fp16 tensor + low-precision activations, compute 0.55 s + memory ~0.7 s → realistic maybe **0.8–1.5 M/s** (ESTIMATE; must measure) | 1.40 s → 1.5 M/s memory, still dominated by 4.44 s fp32 compute | current fp32 path: ≲0.3 M/s realistic (0.47 ceiling before host overhead); fp16 path: needs implementation, then ~1 M/s class |
| A100 40GB (1,555 GB/s) | 0.150 s → ≤14 M/s | 0.287 s → ≤7.3 M/s | **GPU roof 0.12–0.29 s/update**; with current Python/launch per-iteration overhead likely **host/launch-bound** at maybe 1–5 M/s; measure before predicting |
| A100 80GB (2,039 GB/s) | 0.115 s → ≤18 M/s | 0.219 s → ≤9.6 M/s | same order; HBM not a bottleneck |

**Which observed numbers are L4-only?** Every status-table number and every recorded trainer
measurement (1.05 vs 0.63 M/s cudagraphs, cudagraphs comment, 63 M/s physics merge is from L4 Colab)
is **L4-only**. The `rlch` PROFILE_REPORT numbers are L4-only too. None were measured on T4 or A100.

### 5.6 What changes on T4 and A100 for diagnosis, experiments and predicted gains

**T4 (sm_75, Turing, 16 GB, 320 GB/s, 4 MB L2, 70 W, no native bf16/TF32):**

- **Throughput:** far lower for the current network; FP32 vector roofline alone caps e2e at
  ~0.47 M/s (full batch) / 0.57 M/s (20% masked) for the 2-block separate-critic default, i.e. the
  same ballpark as the observed L4 0.5 M/s but for *compute-roofline* reasons, not wattage. Realistic
  T4 fp32 will be well below that (perhaps 0.1–0.3 M/s, ESTIMATE). Going to ≥1 M/s is **impossible
  on T4 in fp32**; it requires FP16 tensor-core AMP with loss scaling/fp32 master weights (new code,
  not just a flag) and the memory/work reductions; with fp16 the compute roof rises to 3.79 M/s and
  realistic ~1 M/s is conceivable (ESTIMATE, high uncertainty).
- **bf16 path is not what it seems:** current trainer gates on `torch.cuda.is_bf16_supported()`.
  In PyTorch 2.15 source (checked locally) the default is `including_emulation=True`: for CC<8 it tries
  to create a bf16 CUDA tensor and can return **True** on T4. Then `amp_dtype=torch.bfloat16` and
  `torch.autocast("cuda", dtype=torch.bfloat16)` is used on Turing, where bf16 has **no Tensor Core
  MMA**; depending on torch/cuBLAS build it may error or emulate via fp32/CUDA-core conversions
  (slower, not a speedup). Older torch versions return False → `amp_dtype=None` → explicit fp32 path.
  Probe on the actual T4 before running:
  ```python
  import torch
  print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
  print("is_bf16_supported()", torch.cuda.is_bf16_supported(),
        "| including_emulation=False", torch.cuda.is_bf16_supported(including_emulation=False))
  x = torch.randn(4096, 256, device="cuda"); w = torch.randn(256, 256, device="cuda")
  y = torch.mm(x, w)
  try:
      with torch.autocast("cuda", dtype=torch.bfloat16):
          z = x @ w
      print("bf16 autocast matmul OK", z.dtype, z.float().sub(y).abs().max().item())
  except Exception as e:
      print("bf16 autocast matmul FAILED:", repr(e))
  ```
  If it fails or emulates, an implementation fix is to gate bf16 on
  `torch.cuda.get_device_capability()[0] >= 8` (or `is_bf16_supported(including_emulation=False)`)
  and use fp16 autocast + `torch.amp.GradScaler("cuda")` for T4 (requires code change and T4
  numeric validation; fp16 autocast may overflow on some ops — GradScaler handles grad scaling).
  Do not trust the current `--bf16/--no-bf16` toggle on T4 until probed: with older torch both are
  identical fp32; with newer torch default may be bf16-emulated, so `--no-bf16` is the only way to
  guarantee fp32. Our experiments on T4: E4 becomes "measure default vs `--no-bf16`; if identical
  and `amp=None` → confirmed fallback; if default errors/slow → implement fp16 path."
- **Memory/cache:** 4 MB L2 vs 48 MB on L4 (12× smaller): saved activations, rollout KV buffers
  (1.2 GB at T=32), and full fp32 obs 37×24 (232.8 MB per step) all miss L2; bandwidth 320 GB/s
  similar to L4 so fp32 activation traffic (~358 GB/update → 1.12 s) would hit HBM hard, but compute
  4.44 s dominates. T=64 high-vram adds ~1.2 GB buffers (total ~4–5 GB plus CUDA context/workspace)
  and likely fits 16 GB, but test T=32 first on T4; if OOM reduce N/T (T=16/N=16k) for profiling.
- **CUDA graphs / compile:** CUDA graphs supported (Volta+), but T4 tensor-core speed is low and
  host overhead proportionally larger; cudagraphs may behave differently than L4 (retest E3; the
  graphed PPO recopy bug is architecture-independent and likely still hurts). `torch.compile`
  Triton on sm_75: test `--no-compile`; if Inductor fails, note error and fall back to eager.
  `allow_tf32=True` is a no-op on T4 (no TF32).
- **Wattage theory on T4:** even less plausible: 70 W cap, FP32 vector compute roofline already
  ~0.47 M/s; if observed T4 e2e is far below that (likely), overhead/host is the limiter; use same
  dmon plan (T4 may not expose power-limit controls; `-pl`/`-lgc` may be unsupported → note and skip).
  Transient on T4 (if any) must be measured separately; do not extrapolate L4 sawtooth.

**A100 (sm_80, Ampere, 40/80 GB HBM2, 1555/2039 GB/s, 40 MB L2, 108 SMs, 400 W):**

- **Roofline:** BF16 tensor peak 312 TF (2.6× L4), HBM 5.2–6.8× L4, L2 similar (40 vs 48 MB).
  Compute time 0.115 s, activation memory 0.12–0.29 s per update → GPU roof ~0.12–0.29 s
  (8–22 M/s full batch depending on variant/method). Realistic e2e will likely be dominated by the
  **constant host/Python/launch overhead** per update (32 rollout steps with Python+syncs, 128 PPO
  minibatch iterations with gather/clip/AdamW launches), which barely shrinks with GPU speed. So:
  - If L4's rollout 1.98 s has ~1.5 s of host/launch time and ~0.4 s GPU, A100 rollout might be
    ~1.5–1.8 s (barely faster!) unless the host path is fixed; PPO might drop from 2.1 s to
    ~0.4–0.9 s. A100 e2e could therefore be only ~1.5–2× L4 in the current code (ESTIMATE), far
    below its roofline; measure B0 on A100 before assuming scaling.
  - Consequently, on A100 the **host-overhead reductions (fewer per-step syncs, cudagraphs for
    rollout, fewer PPO Python iterations, packed obs, fused loss) matter even more**, while memory
    optimisations matter less (bandwidth 5× higher). The relative gain of reduced activation traffic
    is smaller; relative gain of removing launch gaps is larger.
  - Predicted transient: power/thermal boost decay is **less likely** on A100 (400 W cap, workload
    only a few percent of peak → power far below 400 W; though HBM3/2e clocks differ). If a restart
    transient appears on A100, compare roll vs PPO again; if roll-only, host/launch mechanism (H2)
    likely, not wattage. If both roll and PPO drop, check `dmon` for clocks/power throttle (A100 has
    `-lgc`/`-pl` settable typically).
  - Experiments: same plan; `--high-vram` (T=64, pool 32) fits easily in 40 GB (rollout buffers
    ~2.4 GB, minibatch activations ~0.73–1.4 GB, terminal obs ~0.5 GB); can also test larger N
    (65536) or minibatch 65536 with ample VRAM. CUDA graphs on A100 may help rollout more (since
    host overhead is a bigger fraction) but the graphed PPO loss recopy of whole advantage buffer
    per minibatch remains a known flaw (0.63 vs 1.05 M/s on L4); re-measure both phases separately;
    don't enable globally without fixing recopy.
  - A100 TF32 (156 TF) vs BF16 (312 TF): `--no-bf16` on A100 gives TF32 tensor cores (half the
    BF16 tensor throughput) plus fp32-sized activation traffic; ~2–4× slower PPO than bf16 likely.
  - Numerics/validation: bf16 autocast on A100 is native and well-supported; the D3 `OBS_DTYPE=fp16`
    rollout storage is unchanged.

**Physical meaning of the wattage debate across GPUs:** L4's 72 W is the only part where a power cap
could plausibly bind; T4's 70 W caps an already FP32-limited engine; A100's 400 W is far above what
this tiny MLP can draw. The observation that L4 e2e is only ~6–7% of BF16 peak and ~20% of HBM
bandwidth is the strongest indicator that wattage is not the primary limiter anywhere; `dmon` on each
GPU will verify.

---

## 6. Key uncertainties / what to request from user

1. `run.jsonl` (and `metrics.jsonl`) from the checkpoint dir — settles config (`params`, T, N,
   opponents, rewards, cudagraphs), launch count, duplicate retrained updates, per-5-update decay
   curve, and the 42-min timeline gap.
2. The exact command/flags used for the reported run and whether it was the 08:19–13:28 code
   (1-block shared critic) or post-15:05 code (2-block separate critic); startup `[init]` line.
3. L4 `nvidia-smi -q` snapshot during a settled run (clocks, power.draw, power.limit, temp,
   throttle reasons, compute apps) — the single cheapest test of H1.
4. Whether Colab checkpoint dir is on Google Drive and whether `--rewards configs/rewards_d3.toml`,
   `--nexto ...`, `--qm ...` were enabled; whether `--high-vram` was manually active before commit
   `86a7f8e`.
5. Permission/availability to run the ~45-min measurement session on L4; if available, run T4/A100
   baseline + probe for bf16/fp16 first, since predictions there are roofline-only.

*End of report.*
