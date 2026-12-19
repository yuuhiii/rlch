# Why the 1v1 PPO trainer runs at ~0.5M agent-steps/s on L4 — and what actually gets it to 2×

**Research date:** 2026-12-19. **Scope:** `E:\rl-bot\unlabeled\tools\train_d3_1v1.py` on top of `rocketsim_cuda` (RL harness + physics extension), for **NVIDIA L4 (observed), NVIDIA T4 and NVIDIA A100**. No T4/A100/L4 hardware was available locally (the local box only has GTX 960/970), so every T4/A100 number and every % below is a **model-based ESTIMATE** unless it is tied to the user's log or a cited measurement. The subagent reports in this folder contain the full derivations, sources and validation scripts.

---

## 0. Bottom line

1. **The ~0.5M/s figure is not new physics.** The only other e2e measurement in the repo is **1.05M/s** for this trainer on the same L4 earlier in the day (`f4ab569`, 09:19). Commit `ee3ceb7` (15:05) replaced the 425,531-parameter, 1-block shared-critic net (11.97 TFLOPs/update) with a 1,265,051-parameter, 2-block actor + separate 384×2 critic (**35.95 TFLOPs/update, 3×**). Half the old throughput is quantitatively in line with 3× more NN math per update. Anyone benchmarking "the trainer" against the morning number is comparing different networks.
2. **The logged update is ~50% rollout / ~50% PPO on L4.** With `batch = 32 × 32768 × 2 = 2,097,152` agent-steps/update, the table implies `t_roll = 1.94–2.26 s` and `t_ppo = 2.11–2.19 s` (`t_ppo = batch/e2e − batch/roll`).
3. **The restart sawtooth is a rollout-only slowdown (+10–14% rollout time, PPO flat).** That is exactly what produces the observed −5.9–6.25% e2e; a uniform GPU clock/power drop would also slow PPO and roughly double the e2e drop. The "wattage limits throughput" theory is therefore **not supported as the dominant cause**; it remains testable with `nvidia-smi dmon` for the dense PPO phase only.
4. **Power/clock-side changes alone predict +0–3% e2e on L4, +0–3% on T4, +0–2% on A100** (central ~0–1% on L4). Caps cannot be raised above 72W/70W/250–400W, and the reported (non-peer-reviewed) T4/L4 cap tests found that *lowering* caps cost throughput (T4 60W: −15.7 to −20.3%; L4 60W: −11.2 to −12.0%).
5. **Physics is not the lever either.** The measured standalone 1v1 physics kernels take 1.68 ms per 32,768-arena step (PROFILE_REPORT, L4), i.e. **~2.6% of the 65ms rollout step, ~1.3% of e2e** at the old 12e47bb profile. Even the newer kernels and every RL-kernel improvement combined are estimated at only **+0.8–2% e2e on L4**.
6. **The real levers are: (a) rollout waste — a per-step host sync plus a redundant full critic forward on all 65,536 rows, eager opponent forwards, and cast/pack round-trips; (b) PPO math — the critic is 66.5% of per-row FLOPs, and 2 PPO epochs mean 2 fwd+bwd passes per sample; (c) scheduling — bounded-staleness overlap of rollout and PPO.**
7. **Can it double?** Yes, but not from free micro-optimisations alone on L4:
   - **Quality-preserving sequential fixes** (rollout waste + compile/fusion + fixed graphs + larger N): **≈1.3–1.6× on L4** (0.65–0.80M/s central), **more on A100**.
   - **Adding async rollout/PPO overlap** (quality-gated, V-trace/ratio correction): central **~2.0× on L4 (0.95–1.05M/s, range 0.74–1.26)**, and **≥2× on A100**.
   - **Alternatively/additionally** cutting PPO compute (epochs 2→1 and/or critic 384→256) with A/B quality gating: **+35% and +17–26% e2e respectively on L4**, which stacks to **~1.9× without overlap** and **>2.1–2.4× with it**.
   - **T4 cannot reach 1M/s in its current fp32/emulated-bf16 path**: hard FP32 compute ceiling is ~0.47M/s (0.57M/s with 20% opponent masking). The trainer currently runs **emulated bf16** there (cuBLAS non-tensor-core kernel, FP32-class speed). **FP16 autocast + GradScaler is mandatory on T4**, predicted **+57–160% e2e raw (central ~+112%)**, or **+50–135% after a 70W derate (central ~+90–95%)**, taking T4 from ~0.15–0.21M/s to ~0.32–0.39M/s — still below L4's ~0.5M/s. Reaching ≥1M/s on T4 would need the full stack of compute cuts; it is not achievable by fp16 alone.
   - **A100** is estimated at **0.64–1.18M/s now (central ~0.87M/s, ~1.7× L4)**: it is overhead/launch-bound, not power-bound. Low-risk fixes (sync removal, N→131k, fixed graphs) should give **~1.3–1.6× (~1.3M/s)**; adding epochs/critic cuts or async overlap reaches **2.1–3.3×**.

---

## 1. Decomposition of the supplied status table (MEASURED-derived)

`roll_sps = batch / (t_roll − t0)`, `total_sps = batch / (t1 − t0)`. The gaps are additive: `t_e2e = t_roll + t_ppo`.

| Reading | roll M/s | e2e M/s | t_roll (s) | t_e2e (s) | t_ppo (s) |
|---|---:|---:|---:|---:|---:|
| U335 fresh (14:43) | 1.06 | 0.51 | 1.978 | 4.112 | 2.134 |
| U380 settled | 0.93 | 0.48 | 2.255 | 4.369 | 2.114 |
| U430 fresh | 1.08 | 0.51 | 1.942 | 4.112 | 2.170 |
| U445–470 settled | 0.955 | 0.48 | 2.196 | 4.369 | 2.173 |
| U530 fresh | 1.06 | 0.51 | 1.978 | 4.112 | 2.134 |
| U540 settled | 0.96 | 0.48 | 2.185 | 4.369 | 2.185 |
| U600–605 | 0.985 | 0.49 | 2.129 | 4.280 | 2.151 |

- Rollout slows **+10.4 to +14.0%** settled; PPO point estimates change by only **−0.9 to +2.4%** (rounding bounds ±6–7%).
- Rollout share ≈48–52%. A rollout-only slowdown of 10–14% predicts e2e **+4.8–6.3%**, matching the observed +5.9–6.25%. A uniform 10–14% GPU clock drop predicts ~10–14% e2e loss (0.44–0.46M/s) — about twice what happened.
- `T = 64` (`--high-vram`) doubles absolute times and batch size, leaving all percentages unchanged. It is not a throughput lever by itself (+0–4% band).
- **Timeline caveat:** updates 335→605 are 270 updates × ~4.2s = 18.9 min of measured compute, but wall time was 61 min (14:43→15:44). The missing ~42 min is outside the timed regions: idle/detached gaps, startup/compile/resume, eval every 25 updates (2–4 `evaluate_policy` × 450 eager Python steps, each with ~10 `.item()` syncs), checkpoint saves (pool up to 32 snapshots in high-vram), and re-trained duplicate updates after resume (`b6a6a50`). This matters for **real wall-clock**, but not for the printed roll/e2e metric.

**Configuration caveat:** the logged run (14:43–15:44) predates the uncommitted `--qm` opponent (17:5x). It almost certainly had `--nexto` (13:20) and `--rewards`; the snapshot pool arrived with `ee3ceb7` at 15:05, so only later readings have pool opponents. At default `--pool-frac 0.2` and Nexto 10%, only 55,705 of 65,536 rows/step are valid for PPO (85%); PPO runs **108** optimizer steps/update at minibatch 32k (114 pool-only, 102 with Nexto+QM, 128 only if `--pool-frac 0`). `tools/profile_train.py` still builds the old 1-block net without opponents/rewards/valid_idx and **under-reports**; it must be updated before trusting its table.

Recorded cudagraph measurement (`f4ab569`): `--cudagraphs` gave **0.63M/s vs 1.05M/s e2e** without. Mechanism: `ppo_minibatch_loss` gathers `b_q[idx]`, `b_kvp[idx]`, … *inside* the graphed region, so cudagraph trees re-copy all graph inputs every replay: q 134MB + kvp 1,015MB + act/logp/adv/ret ~42MB + idx ≈ **1.2GB/minibatch ×128 ≈ 305GB/update ≈ 1.3s at 230GB/s**. It is a bug in the graph boundary, not evidence that graphs cannot help if fixed.

---

## 2. Hardware matrix (verified from NVIDIA datasheets/product pages) and what it means

| | **L4** (measured) | **T4** | **A100 40GB PCIe / 80GB** |
|---|---|---|---|
| Arch / CC | Ada `sm_89` | Turing `sm_75` | Ampere `sm_80` |
| SMs | 58 | 40 | 108 |
| FP32 vector | 30.3 TFLOPS | 8.14 TFLOPS | 19.5 TFLOPS (lower than L4) |
| Tensor dense | BF16/FP16 121 TFLOPS (242 sparse), TF32 60 | **FP16 65 TFLOPS; no BF16/TF32 Tensor path** | BF16/FP16 312 TFLOPS, TF32 156 |
| Memory | 24GB GDDR6, 300GB/s | 16GB GDDR6, 300–320GB/s | 40GB HBM2 1,555GB/s; 80GB 1,935–2,039GB/s |
| L2 / smem per SM | 48MB / 100KB | 4MB / 64KB | 40MB / 164KB |
| TDP | **72W** | **70W** | 250W (40GB PCIe), 300W (80GB PCIe), 400W SXM |
| bf16 in current trainer | native, works | **Currently runs emulated bf16**: `is_bf16_supported()` in PyTorch 2.15 defaults `including_emulation=True`, returns True on sm_75, so the trainer selects bf16 autocast; cuBLAS then dispatches a non-tensor-core BF16 GEMM (`magma_sgemmEx_kernel<float,__nv_bfloat16,...>`), measured ~1.44 TFLOPS vs 1.53 FP32 TFLOPS on a comparable sm_75 part (PyTorch issue #206832). Older torch (`--no-bf16`) is plain fp32. Either way T4 Tensor Cores are idle. | native, works |
| Practical T4 note | — | Triton/Inductor cannot natively compile bf16 on sm_75 (`.bf16` requires sm_80+), but **Triton 3.8/Inductor do run natively on T4 for FP16** (PyTorch PR #209872) — after switching AMP to fp16, A/B `--compile` vs `--no-compile`. | — |

**Per-GPU baseline estimate for the current default (N=32768,T=32, 1.265M-param net):** L4 measured 0.48–0.51M/s. T4: FP32/emulated-bf16 compute roof 4.44s/update → 0.47M/s absolute ceiling (0.57M/s masked), realistic **0.15–0.21M/s (~11.9s/update, PPO share ~0.66)**. A100: **0.64–1.18M/s, central ~0.87–0.885M/s** — BF16 GEMMs/bandwidth are 2.6–6.8× L4, but fixed Python/host/launch/sync cost dominates.

---

## 3. GPU power, DVFS and the restart transient: what the literature says

- **How the cap works.** NVIDIA's power limit is enforced by internal DVFS: the GPU manipulates performance state to hold board power under `-pl`; Auto Boost is opportunistic. Throttle reasons are visible via `nvidia-smi -q -d PERFORMANCE` (`SW Power Cap`, `HW Slowdown`, thermal flags). `-pl`/`-lgc` need root and cannot exceed Max (L4 72W, T4 70W, A100 250/300/400W). ([nvidia-smi docs](https://docs.nvidia.com/deploy/nvidia-smi/index.html))
- **Performance vs power is not linear.** Zeus (NSDI'23, [arXiv:2208.06102](https://arxiv.org/abs/2208.06102)) shows GPUs are not power-proportional and maximum power gives diminishing returns; power-limit sweeps reduce *energy* 3–31.5% at target accuracy on V100, not throughput gains. Perseus (SOSP'24, [arXiv:2312.06902](https://arxiv.org/abs/2312.06902)) cuts training energy up to 30% without throughput loss via frequency control in large pipelines.
- **A100 has large headroom; L4 is frequency-sensitive; T4 can be genuinely cap-prone under dense work.** GROMACS Unplugged ([arXiv:2510.06902](https://arxiv.org/abs/2510.06902)): A100 stays near peak under reduced caps down to workload thresholds (~150W small, ~250W larger in their MD tests); L4 saturates quickly and small workloads rely on high clocks. A Colab-T4 preprint (Regime-First, Research Square, **non-peer-reviewed**, synthetic CNNs, [DOI](https://doi.org/10.21203/rs.3.rs-11264835/v1)) found Colab T4 training persistently `SW Power Cap`-limited at native ~67W, and **lowering** the cap to 64/60W cut throughput 4.8–8.5% / 15.7–20.3% (energy/step +6.4–11.7% at 60W). On L4, 60/64W caps cut throughput ~11–12% / ~5.6–6.0%. None of these are this trainer, but they establish the direction: capping costs speed.
- **Under a true cap, runtime ≈ energy per call / cap.** Joule is FLOP ([arXiv:2611.32440](https://arxiv.org/abs/2611.32440)): reducing data movement/cycles under a power wall lets the GPU hold a higher sustained clock; power-aware GEMM choices beat exhaustive cuBLAS by 2–6.6% on B200/H100/RTX PRO 6000. This is the mechanism by which *software* waste removal helps perf/watt — not clock knobs.
- **GEEPAFS** (EuroSys'24, [DOI](https://doi.org/10.1145/3627703.3629584)): transparent frequency scaling saves 20–27% energy on A100/V100 at ~5.8% average performance loss — an energy, not throughput, win. **DVFS empirical study** ([arXiv:1905.11012](https://arxiv.org/abs/1905.11012)): optimal frequency saves 8.7–23.1% training energy vs default; again not a speedup.

**Applied to this trainer:** L4 at 0.5M/s does **35.95 TFLOPs / 4.11s ≈ 8.7 TFLOPS ≈ 7% of dense BF16 peak**, and moves roughly 200–300GB/update ≈ **17–25% of 300GB/s**. That is an under-utilised, latency/overhead-bound loop, not a power-saturated one. PPO bursts can touch 72W, but the restart decay cannot be uniform clock throttling because PPO stays flat. Power/clock-side predictions:

| Power/clock change | L4 e2e % | T4 e2e % | A100 e2e % | Verdict |
|---|---:|---:|---:|---|
| Restore `-pl` to default/max if host under-set it | +0–1% (usually 0) | +0–1% | +0–2% | Check `nvidia-smi -q -d POWER`; default is normally already Max |
| Persistence mode (`-pm 1`) | +0–1% startup only | +0–1% | +0–1% | No steady-state effect |
| Lock SM clock (`-lgc` at observed steady value) | −5% to +4% (central 0) | −5% to +3% | −3% to +2% | Diagnostic; locking too high just throttles, too low slows |
| Raise cap above TDP | 0% (impossible) | 0% | 0% | Max is hardware limit |
| Lower cap / underclock memory to "free power for SM" | −3% to −12% | −2% to −15% | 0 to −8% | Published measurements show throughput loss; T4 energy/step worsened at 60W |
| HBM/clock persistence, CUDA_MODULE_LOADING | 0% steady state | 0% | 0% | Startup only |

**Verdict: power/clock-side alone cannot double throughput (0–3% at best).** Keep a 1Hz `nvidia-smi dmon -s pucv` log during the next run; if `SW Power Cap` is active and clocks sag during the rollout decay, the software changes below also raise sustained clocks because they remove cycles/bytes per step.

---

## 4. Where the update time actually goes

- **L4 rollout = 32 sequential Python decision steps, ~62–70ms each.** Measured physics (old profile, 12e47bb) at N=32768 ticks=8: hot 1.421ms + wall 0.244ms + cold 0.015ms = **1.68ms/step**. Current `TrainStepper` does not even use the newest sub-warp HotCar/wall kernels (it is one thread/arena in `rl_step_hot_kernel`, no RL wall kernel), so realistic RL physics is ~1.5–4ms/step, still **<6% of rollout**.
- Remaining per-step costs estimated from code/shapes: learner actor+critic forward on 65,536 rows (164.4 GFLOPs/step; at 300GB/s memory-bound the pure math could be ~3–8ms, but agent models put the observed policy-forward share anywhere from ~5 to ~25ms/step because the 62–70ms measured step has a **3–5× unexplained gap vs GPU-work models**); a second `model.value(terminal_obs)` forward on all rows whenever any truncation fires (likely almost every step) plus a host sync; eager uncompiled `SnapshotActor` on 6,554 rows (20% pool), Nexto (~3,277 rows, TorchScript fp32 outside autocast) and QM if enabled; `pack_kv`/fp16↔fp32↔bf16 casts; `PyRewards` compiled stack; env.step graph replay.
- **The unexplained gap is the single most important measurement target.** Either Python/launch/sync overhead or GPU memory-bound kernel time dominates; the first 30-minute profiling session decides how much each row below is worth.
- **PPO = 102–114 minibatches of 32,768 rows × (fwd+bwd+clip+AdamW).** At 2.1–2.2s/update this is ~17–21ms per iteration and ~12–15 effective TFLOPs/s (~10–13% of BF16 peak) on memory-bound GEMMs (arithmetic intensity 45–148 FLOP/B vs L4 ridge ~403). PPO cost scales with `valid_samples × epochs × per-row FLOPs`; optimizer/clip/GAE/normalizer micro-costs are small.
- Critic = **66.5% of forward MACs** (833,856 of 1,254,144 MACs/row): 384-wide 2-block separate critic was added deliberately for value stability.

---

## 5. Every researched change with predicted e2e improvement (L4 / T4 / A100)

Percentages are **throughput gain vs the current trainer on that GPU**, ranges are model estimates unless marked. Effort: S/M/H. Risk is to learning quality/correctness.

### 5.1 Rollout and environment-interface changes (mostly quality-preserving)

| # | Change (file/function) | L4 e2e % | T4 e2e % | A100 e2e % | Effort / risk | Evidence |
|---|---|---:|---:|---:|---|---|
| R1 | **Terminal bootstrap fix**: add critic-only `forward_value`; compute `V(terminal_obs)` only for truncated rows (fixed-capacity device gather/top-k, no host read); remove per-step `bool(out.truncated.any())` sync (`collect_rollout_fast` ~299–302). Keep exact terminal bootstrapping. | **+4–10%** | **+5–12%** | **+5–15%** (central ~12) | M / Low–Med | Code: sync every step + full forward on all rows; ppo-algo C12, rl-systems R1, trainer-profiler #1, a100-specialist C12 (+6.7/+11.9/+18.5) |
| R2 | **Compile/pack snapshot opponent**: add `StrikerNet.act_only` (packed-kv, actor logits only, no critic/Gumbel value branch); `SnapshotActor` uses compiled static-shape forward, same RNG/determinism handling. | **+4–10%** | **+4–9%** | **+5–13%** | M / Low–Med | Snapshot runs eager raw model + unpacked 37×24 fp32 kv + actor+critic+Gumbel on 6,554 rows/step; ppo-algo C11, rl-systems R2 |
| R3 | **Nexto/QM wrapper optimization**: Nexto preallocated zero-mask/dtype path, compile/graph TorchScript actor if legal; QM cache static tensors, compile `vmap` ONNX graph, avoid rebuilding zeros broadcast per step. Configuration-dependent (0 if opponent absent). | **+1–8%** (higher with `--qm`) | **+1–7%** | **+2–9%** | M–H / Med (action parity) | trainer-profiler #2 (+4–25% if QM active), rl-systems R2 (+3–9 default; +10–25 with Nexto+QM) |
| R4 | **Skip learner forward/storage for opponent-controlled orange rows** (15–20% of rows with defaults; 20–30% with pool+Nexto+QM). Gather valid learner rows, run compiled forward, scatter actions/logp/values; excluded rows unused. | **+1–3%** | **+1–3%** | **+0.5–2.5%** | M / Low–Med | ppo-algo C10 (+1.2–2.0), rl-systems R8-like (+1.5–3), trainer-profiler #7 |
| R5 | **Packed low-precision obs from the GPU kernel**: emit nexto packed KV (242 features/seat) directly as fp16/bf16 into rollout buffers; remove `pack_kv` cat+slices+fp32 intermediates and fp16→fp32→bf16 `.float()` round-trips (`_packed_seat_obs`, `ppo_minibatch_loss`, `_features`). On T4 keep fp16→fp32 compute (no bf16 benefit). | **+2–5%** | **+1–3%** | **+2–5%** | M–H / Low–Med numerics | kernel-analyst #1–3 (+1.5–4.5 L4), trainer-profiler #6/#8/#10 (+3–6 bf16 obs), ppo-algo C7/C10 |
| R6 | **Reward stack pruning/fusion**: evaluate only terms with non-zero weight for the active stage (start stage has only 7 of 21 non-zero; score 15, outplay 12); preallocate `cur`/where; eventually implement rewards as a CUDA/obs-kernel term (`--rewards` only; 0 without it). | **+1–3%** | **+0.5–2%** | **+1–4%** | Low–Med / Low (H for native CUDA) | trainer-profiler #9 (+0.7–1.4 prune, +2–4 fuse), kernel-analyst #10 (+0.5–1.5), my code audit |
| R7 | **Physics: port RL hot stepping to the landed sub-warp HotCar/smem kernels** (currently `rl_step_hot_kernel` is 1 thread/arena; T4 needs 64-thread blocks/stride to fit 64KB smem). | **+0.3–0.8%** | **+0.15–0.5%** | **+0.5–1.2%** | H / Med (bit-exact parity) | kernel-analyst #4; hot kernel 82–85% of standalone physics but physics tiny in RL |
| R8 | **Physics: RL wall-near fast path / smaller cold grid** (10% of 1v1 arena-steps hit wall; currently routed to coupled cold path). | **+0.2–0.6%** | **+0.1–0.4%** | **+0.3–0.8%** | M / Med | kernel-analyst #5 |
| R9 | **Physics/RL graph tightening**: fuse finalize into hot/cold, replace CUB scan/scatter with warp ballot compaction, warp-aggregate stats atomics, warp early-exit terminal obs, partial history snapshot. Combined. | **+0.4–1.0%** | **+0.3–0.8%** | **+0.6–1.5%** | M–H / Med | kernel-analyst #6–#8 |
| — | **All physics/RL-kernel work combined** | **+0.8–2%** | **+0.5–1.5%** | **+1–2.5%** | H | kernel-analyst summary; not the path to 2× |

### 5.2 Compile / GPU-systems changes

| # | Change | L4 e2e % | T4 e2e % | A100 e2e % | Effort / risk | Evidence |
|---|---|---:|---:|---:|---|---|
| S1 | **Fix graphed PPO recopy + PPO-only CUDA graphs**: hoist `index_select`/gather of q, kvp, act, logp, adv, ret, idx *outside* the compiled region into static minibatch buffers; graph only the static core (or manual CUDAGraph with static outputs). Adds only ~18.6MB graph inputs instead of 1.2GB. | **+1–3%** vs graph-off; **+67% vs the broken graphed path** | **+0.5–2%** (post-fp16); ~0–1% fp32 | **+3–11%** | M / Low–Med | Measured 0.63 vs 1.05M/s; PyTorch cudagraph_trees copies every graph input; PyGraph arXiv:2503.19779; gpu-systems C2, a100-specialist +5.3/+9.7/+16.8 (incl full-step graphs) |
| S2 | **`mode="max-autotune-no-cudagraphs"` + epilogue fusion** for compiled PPO loss/policy; optionally whole-model compile. | **+5–14%** | **0 to +8%** (Triton sm_75 support uncertain; verify before relying; eager fp16 if not) | **+5–14%** | Low / Med (compile time, numerics) | PyTorch 2 ASPLOS'24 ([DOI](https://doi.org/10.1145/3620665.3640366)); max-autotune docs; gpu-systems C3, trainer-profiler #12 (+1–6 conservative) |
| S3 | **Custom fused LayerNorm+Linear and SiLU/residual kernels** (Triton/CUDA) | **+2.6–7%** | **0–2%** (custom CUDA only) | **+2.6–7%** | H / Med–High | Mirage arXiv:2405.05751 (1.5× A100 norm+matmul fused kernel); Liger arXiv:2410.10989 (+20% training throughput); gpu-systems C4 |
| S4 | **Larger PPO minibatch** (65536/131072) after fixing the tail-dropping loop `range(0, n_samples, mb)`. Note: at default masking, 131072 currently drops ~4–6% of samples and crashes if `n_samples<mb`. | **+1–6%** (wide; ppo-algo says +1–2.5, trainer-profiler +4–9, gpu-opt +0.3–2) | **+1–4%** | **+3–15%** (trainer-profiler +15–35, a100 +0.4–1.5, gpu-opt +0.3–1) | Low / Med quality (fewer optimizer steps) | Only removes optimizer/clip/launch overhead; total FLOPs unchanged; ppo-algo C2, trainer-profiler #3, a100-specialist |
| S5 | **Micro cleanups**: drop `torch.stack(...).clone()`, int32 actions, compiled/fused GAE+normalizer, fused grad clip/capturable, `CUDA_DEVICE_MAX_CONNECTIONS` experiment. | **+0.3–1.5%** | **+0.2–0.8%** | **+1–4%** | Low / Low | trainer-profiler #14; GAE/normalizer are <0.2% each |
| S6 | **Larger arena batch N** (65536/131072) where VRAM allows; T=32. L4 24GB fits 64k; T4 16GB fits N=65536 (~5–8 GiB) only after smoke-test; A100 40/80GB comfortable (N=131k ~7–8 GiB). | **+1.5–5%** (up to ~+10% if fixed CPU overhead is large) | **0–3% current path; +4–16% (central ~+9) after fp16 AMP** | **N=64k +5–14% (central ~+9); N=131k +11–30% (central ~+20)** | S / Med (OOM, batch/lr retune) | rl-systems R8, t4-fp16, a100-specialist §3.3; amortises per-step Python/launch and fills SMs |
| S7 | **`--high-vram` T=64 / pool 32** | **+0–4%** (quality knob) | **+0–4%** | **0–3.4%** (a100: T=64 alone +0/1.7/3.4) | S / Low | Doubles samples/update AND time; +1.2GB buffers; only per-update fixed costs amortise |
| S8 | **Rollout-only CUDA graphs/full-step graph** | **0–3%** (measured no rollout gain at current graph boundary; revisit after sync removal) | **0–2%** | **0–5%** | H / Med | rl-systems rejected row; gpu-opt C6 estimates sync removal +0.1–1% only; a100 full-step graphs part of S1 |

### 5.3 Algorithmic / numerical changes (quality or precision trade-offs)

| # | Change | L4 e2e % | T4 e2e % | A100 e2e % | Effort / risk | Evidence |
|---|---|---:|---:|---:|---|---|
| A1 | **PPO epochs 2→1** (same rollout T=32, N=32k, mb=32768). Halves per-sample fwd+bwd work; fixed GAE/adv-norm ~2–5% of PPO remains. | **+31–37%** (central +35) | **+42–50%** (central +47) | **+20–23%** (central +22) | S / **Med–High quality** | ppo-algo C1; rl-systems R9; a100 C epochs +20.3/23.1/23.1; literature: PPO needs multiple passes for sample efficiency (Andrychowicz arXiv:2006.05990), extra epochs signal saturates/waste grows (CAPO arXiv:2603.12596). Gate on matched-step and matched-wall-time Elo. |
| A2 | **Critic 384×2 → 256×2 (still separate encoder)** via existing `--critic-d-model 256`. Total forward FLOPs −34.8%. | **+14–26%** (central ~21) | **+15–32%** (central ~26) | **+12–21%** (central ~16) | S / **High quality** | ppo-algo C3 (+17–26 L4), trainer-profiler #11 (+12–30), gpu-systems C9 (+14–21); wider value networks help (Andrychowicz) — must A/B value explained variance/Elo. |
| A3 | **Critic 384×2 → 256×1 / shared encoder** (FLOPs −45%). | **+18–36%** | **+22–44%** | **+12–27%** | S / **Very high quality** | ppo-algo C3b, trainer-profiler #11; risks value underfitting/policy gradient interference; exploratory only. |
| A4 | **Asymmetric second epoch**: actor both epochs, critic only epoch 1 (skip critic fwd/bwd on epoch 2). | **+14–19%** | **+19–25%** | **+10–13%** | M–H / **Med–High** | ppo-algo C4; preserves policy passes; value lag risk; no direct literature for exact scheme. |
| A5 | **T4 only: FP16 autocast + GradScaler** (`torch.amp.GradScaler("cuda")`, keep fp32 master weights/AdamW, unscale before clip, fp32 LayerNorm/logsumexp/loss reductions; select fp16 by `is_bf16_supported(including_emulation=False)` / capability, not the default check; save scaler state in checkpoints). | **0%** (already bf16) | **+57–160% raw (central ~+112%); with 70W derate +50–135% (central ~+90–95%)** → ~0.15–0.21 → 0.32–0.39M/s | **0%** (already bf16) | M / Med numerics | T4 FP16 Tensor 65 vs FP32 8.14 TFLOPS; measured emulated-bf16 ~1.44 vs FP32 1.53 TFLOPS (PyTorch issue #206832); PPO fwd+bwd floor 30.44→3.79ms/step; t4-fp16 §2, gpu-systems C1 |
| A6 | **T4 compile support**: after switching to fp16, test `torch.compile` on sm_75 (Triton 3.8/Inductor support T4 FP16 per PyTorch PR #209872); A/B `--no-compile` + eager fp16 (cuBLAS still uses Tensor Cores) if compile is unstable or slower. | 0% | **0–5%** (compile on/off choice; avoids failed runs) | 0% | S / Low | t4-fp16, gpu-systems C7 |
| A7 | **GAE/advantage recomputation per PPO epoch** (quality improvement, not speed) | **−0.5% to 0%** cost | −0.5–0% | −0.5–0% | S / quality upside | rl-systems R4; What Matters study found stale advantages hurt, per-pass recompute best. |

### 5.4 Scheduling / overlap

| # | Change | L4 e2e % | T4 e2e % | A100 e2e % | Effort / risk | Evidence |
|---|---|---:|---:|---:|---|---|
| O1 | **Bounded-staleness async overlap of rollout and PPO on one GPU**: double-buffer `RolloutStorage` (~+1.2GB), separate inference copy of weights, actor fills buffer B while learner runs PPO on A; refresh weights every K minibatches; clip/V-trace/IS or staleness-aware correction; validate KL/Elo. Standalone after equal stages; after micro-trims gain is smaller in absolute %. | **+29–70%** standalone (central ~+48); **+17–41%** after trimming; a100 model central +20% at η=0.3–0.6 | **+20–50%** (central ~+32; fewer SMs, fp32 heavier) | **+35–85%** standalone (central ~+55); a100-specialist η=0.3–0.6 +12.7/+20.3/+29.0 | **H / Med–High** (staleness quality, races, extra memory) | Sample Factory/APPO arXiv:2006.11751 (135.9k vs68.9k Atari FPS etc.); IMPALA arXiv:1802.01561; SEED arXiv:1910.06591; AReaL arXiv:2505.24298 (2.77× async vs sync same GPUs matched quality); rl-systems R5, ppo-algo C14 |
| O2 | **Multi-GPU split** (actor GPU(s) + learner GPU, or two GPUs each running a role) if Colab offers 2 GPUs | near **1.8–2.0×** vs one GPU (rollout and PPO run truly simultaneously) | likewise if 2 T4s | likewise | H / Med | Sample Factory/SEED/AReaL/HybridFlow arXiv:2409.19256; not available on a single Colab GPU |
| O3 | **Multi-stream overlap inside rollout** (opponent forwards on second stream while learner forward runs) | **+1–5%** | +1–4% | **+1–7%** (a100 specialist +1.9–6.7) | M / Med | a100-scaling; independent opponent/learner kernels can fill idle SMs; power-capped L4 may limit |

### 5.5 Real-wall-only changes (not in the printed roll/e2e metric)

| # | Change | L4 real wall % | T4 wall % | A100 wall % | Evidence |
|---|---|---:|---:|---:|---|
| W1 | **Eval/checkpoint overhead reduction**: accumulate eval metrics on GPU (1 sync instead of ~4500 `.item()`), compile eval forward, reduce eval steps/frequency, skip serialising pool snapshots on every save, write checkpoints locally then sync. | **+5–15% wall** | **+2–6%** | **+15–35%** (a100: ~0.3–1.4s/update + saves) | trainer-profiler #4/#5.13, metrics §2.5, a100-specialist |
| W2 | Persistence mode, eager module loading, warm compile caches | startup only | startup only | startup only | power/GPU docs |

### 5.6 Evaluated and rejected / neutral (with predicted %)

| Candidate | Predicted e2e % | Why rejected |
|---|---|---|
| T=64 / `--high-vram` as a speed feature | +0–4% | Doubles both work and time; only quality/longer GAE; +1.2GB VRAM |
| L2-resident rollout buffers | ~0–1% | 1.2GB buffer vs 48MB L2; DRAM traffic of two epochs is only ~8ms at L4 peak |
| CPU-offload GAE/normalizer | negative | Already tiny (<0.2%); PCIe copy of 1.2GB costs more |
| Separate action-server process alone | ~0% | Already batched on GPU; adds IPC copies |
| Static SM partitioning alone | 0 to −20% | Shrinks each stage; only dynamic overlap helps |
| PDL / programmatic dependent launch | 0% | sm_90+ only; unavailable on L4/T4/A100 |
| LLM-style megakernel/persistent kernel | ~0% now | Only few % in H100 decode literature; large effort; revisit only if launch gaps >30% after S1–S3 |
| `--cudagraphs` as currently implemented | **−40%** measured (0.63 vs 1.05M/s) | Whole-buffer graph input recopy; must fix boundary first |
| Lower power cap / memory underclock for speed | −3 to −15% | Throughput loss; T4 energy/step worsened at 60W |
| Action repeat / decide every 2nd step | potential +15–35% raw, **not recommended** | Changes MDP/control latency; likely hurts dribble/aerial; needs RL quality study |
| `--no-bf16`/TF32 on L4/A100 | 0 to negative | Already native BF16; TF32 half throughput; T4 TF32 unavailable |
| FP8, MPS, MIG partitioning | 0% | FP8 not on Ampere/Turing; MPS no single-client gain; MIG cuts SMs/memory (A100) |
| Return-normalizer stats frequency | <0.1% | Correctness tweak only |
| `ent_coef`/entropy removal | ≤0.5% | Risk entropy collapse in 90 discrete actions |

---

## 6. Cumulative estimates: how to reach ≥2×

### 6.1 Quality-preserving stack (no epochs/critic change)

From rl-systems §C and trainer-profiler:
- Sequential low-risk stack R1+R2+R3+S1+S2+S4+R8/N (L4): **0.56–0.76M/s (1.13–1.53×), central ~0.65M/s (1.3×)**. This is **short of 2×**.
- Add bounded-staleness overlap O1 (central efficiency hides ~70% of the shorter stage): **0.99–1.05M/s central (~2.0×), range 0.74–1.26M/s (~1.5–2.5×)** on L4. Without R7/native physics or with weak overlap efficiency, central falls to ~0.95M/s (~1.9×).
- On A100 the same stack (sync removal + larger N + fixed graphs + fusion + overlap) is predicted **≥2×** with margin (a100-specialist: quality-preserving plan 1.28–1.66× without overlap, ~2.4–3.3× with overlap after cuts). A100 baseline central 0.87M/s.
- On T4 the quality-preserving stack needs A5 fp16 first. Current baseline is ~0.15–0.21M/s (emulated bf16, PPO-heavy); fp16 AMP alone is predicted **+57–160% raw / +50–135% after 70W derate**, i.e. ~0.32–0.39M/s — a 2× win over the T4 baseline but still below L4. Adding rollout fixes, N=65536 (+4–16%), critic/epochs cuts and overlap can push T4 toward ~1M/s, but that is not guaranteed and T4 16GB cannot use N=131k.

### 6.2 Algorithmic stack (same-update, no async overlap), from ppo-algo §5.2

`Stage 1` = R1+C11(snapshot)+C13(opponents)+R4 (rollout reduction 20–35%, central 30%). `PPO factor` multiplies PPO time.

| Plan | Rollout reduction | PPO factor | L4 speed-up (throughput) | T4 | A100 |
|---|---:|---:|---|---|---|
| Stage 1 only | −20 to −35% | 1.00 | 1.11–1.21× (+11–21%) | 1.08–1.15× | 1.15–1.29× |
| Stage 1 + A1 epochs=1 | −20 to −35% | 0.50 | 1.45–1.78× (+45–78%) | 1.58–1.98× | 1.37–1.66× |
| **Base: Stage 1(−30%) + epochs=1 + critic 256×2** | −30% | ≈0.355 | **1.91× (+91%) → 0.97M/s** | **2.09× (+109%)** | **1.74× (+74%)** |
| Aggressive: Stage 1(−38%) + epochs=1 + critic 256×1 | −38% | 0.31–0.325 | **2.05–2.14× (+105–114%)** | **2.25–2.32×** | **1.86–1.95×** |
| Base + async overlap η=0.3–0.6 | −30% | 0.355 + overlap | **2.14–2.42× (+114–142%) → 1.09–1.23M/s** | **2.4–2.8×** | **1.86–2.0×** |
| Aggressive + async overlap | −38% | 0.31–0.325 + overlap | **2.3–2.7× (+130–170%)** | **2.7–3.3×** | **2.1–2.3×** |

A100 specialist independently gets: quality-preserving plan (sync removal + N=131k + fixed graphs + skip rows + compiled snapshot/opponents + multi-stream) **1.28–1.66× (central ~1.47×, ~1.3M/s)**; adding epochs=1 + critic 256×2 gives **2.10–2.79× (~1.83–2.44M/s)**; adding async overlap on top **~2.4–3.3×**.

### 6.3 Recommended order (maximise probability of ≥2× per GPU)

1. **Measure first (Stage 0):** get `run.jsonl`/`meta.args` to know whether the table is the 2-block/384 critic config, T=32 vs64, pool/Nexto/QM flags. Update `tools/profile_train.py` to the real net (`n_blocks=2`, separate critic 384×2, opponents, PyRewards, valid_idx, normalizer) and run one L4 update with per-phase CUDA events + `nvidia-smi dmon -s pucv`. Also probe the T4 bf16/fp16 path and A100 scaling. This decides whether the missing ~45ms/step is host-side (favours graphs/overlap) or GPU-memory-bound (favours S2/S3/R5).
2. **Stage 1 — free/quality-preserving rollout fixes:** R1 (terminal bootstrap/sync) → R2 (snapshot actor-only compiled) → R3 (Nexto/QM if enabled) → R5 (packed low-precision obs/casts) → R6 (prune zero-weight rewards). Expected L4 +10–18% (0.56–0.59M/s), T4 +7–13%, A100 +12–22%.
3. **Stage 2 — compiled PPO/GPU path:** S1 fix the graph input boundary (never re-enable the old `--cudagraphs` path without it), S2 max-autotune-no-cudagraphs/epilogue fusion, S4 minibatch 65k only after tail-loop fix and quality check, S3 fused kernels if profiling confirms LN/SiLU bandwidth. L4 additional ~+5–15%; A100 larger; T4 verify Triton/compile support.
4. **Stage 3 — algorithm A/B (quality-gated):** try A1 epochs=1 and A2 critic 256×2 separately with paired 600-update runs from the same checkpoint/seed; compare eval Elo/goals vs Nexto at equal env steps AND equal wall time; if either loses >5–10% matched-step quality, try A4 asymmetric critic or lr compensation. Together they are the biggest same-update throughput lever (L4 +35% and +17–26%).
5. **Stage 4 — bounded-staleness overlap (O1):** required for a robust ≥2× on L4 without relying on algorithmic cuts; after trim, rollout and PPO are smaller but still comparable. Prototype with fixed-stale weights first to measure achievable kernel concurrency η on the 72W L4; if η<0.3, rely on A1/A2 and micro-opts. Add V-trace/IS or staleness clipping if KL/Elo drift. A100 gets the most from overlap; T4 gets least (memory/fewer SMs).
6. **T4 only:** implement A5 fp16 autocast+GradScaler before all performance comparisons; the trainer currently uses emulated bf16, not fp16 Tensor Cores. Verify compile support (A6: fp16 works with newer Triton/Inductor). Without fp16, 1M/s on T4 is arithmetically impossible (FP32 roof 0.47–0.57M/s); with fp16 alone expect ~0.32–0.39M/s sustained; to approach 1M/s on T4 requires fp16 + rollout fixes + critic/epoch cuts (+ larger N / overlap), and should be measured before promising it.
7. **A100:** S1 graphs + R1 sync removal + S6 larger N (64k→131k) + O1 overlap are the main levers; power knobs are not.

---

## 7. Uncertainties and what would falsify these predictions

- **Rollout gap:** measured 62–70ms/step vs 10–25ms of modeled GPU work. Until per-phase events identify host gaps vs memory-bound kernel time, rollout-fix percentages (R1/R2/R5) could be 2× too high or low; PPO percentages (A1/A2/S2) rest on more solid FLOPs/time arithmetic (~12–15 effective TFLOPs).
- **T4 bf16 behavior (confirmed by code/source, still probe the actual Colab wheel):** PyTorch 2.15's `torch.cuda.is_bf16_supported()` defaults `including_emulation=True`; on sm_75 it returns True and the trainer selects bf16 autocast, but cuBLAS executes non-tensor-core emulated BF16 GEMMs at ~FP32 speed (PyTorch issue #206832: 1.44 vs 1.53 TFLOPS on a comparable sm_75 card). T4 Tensor Cores sit idle. Pre-2.4 PyTorch / `--no-bf16` yields clean fp32. Probe `is_bf16_supported(including_emulation=False)` and a bf16 matmul on the real T4 before quoting its baseline.
- **T4/A100 were not measured.** Their baselines and phase shares come from roofline + L4 calibration. A100 in particular could be faster or slower than the ~0.87M/s central estimate depending on how much of the rollout is host-side on Colab's vCPUs.
- **Restart transient attribution:** rollout-only slowdown points to host/launch overhead or workload drift, but `nvidia-smi dmon` on a fresh vs settled run is required to exclude boost-clock decay on the rollout's GPU phases. Even if confirmed, power-side recovery is ≤3–5%.
- **Learning quality:** A1/A2/A3/A4 are not free; literature warns multiple PPO passes and wide value networks matter. Their percentages are throughput gains; whether time-to-quality doubles must be measured with matched-step and matched-time eval curves.
- **Reference status:** some cited 2026 preprints (CAPO arXiv:2603.12596, Reusing Past Samples arXiv:2610.01399, Joule is FLOP arXiv:2611.32440, Ada-MK arXiv:2605.11581) are recent/non-peer-reviewed; core conclusions also rest on established works (PPO, IMPALA/APPO, Sample Factory, Andrychowicz, Engstrom, Pardo, Zeus, GROMACS). The T4 power-cap percentages come from a non-peer-reviewed preprint on synthetic CNNs and are directional only.

---

## 8. Appendix — subagent reports (full derivations and verified references)

All under `docs/research/` in this branch:
- [`ppo-algo.md`](ppo-algo.md) — PPO/statistical levers, per-change + per-GPU table, cumulative plans, literature (PPO details, What Matters, Implementation Matters, APPO, CAPO, AReaL…).
- [`rl-systems-lit.md`](rl-systems-lit.md) — GPU RL systems literature and per-GPU predicted table, async overlap analysis.
- [`trainer-profile.md`](trainer-profile.md) — exact execution path, FLOPs/bytes, hidden syncs, optimized tables, per-GPU estimates.
- [`gpu-systems-lit.md`](gpu-systems-lit.md) — CUDA graphs/PyTorch 2/fusion/megakernel literature, recopy quantification, systems change table.
- [`physics-kernels.md`](physics-kernels.md) — RL/physics kernel launch structure and small headroom, sm_75 build check.
- [`metrics-and-experiments.md`](metrics-and-experiments.md) — status-table decomposition, hypotheses H1–H8, full Colab experiment scripts (dmon, phase events, microbenchmarks, toggles), roofline L4/T4/A100.
- [`power-dvfs.md`](power-dvfs.md) — L4/T4/A100 power/DVFS/boost evidence and verified references.
- [`t4-fp16.md`](t4-fp16.md) — T4 specialist: bf16 emulation vs fp32, FP16 AMP implementation, memory/compile notes.
- [`a100-scaling.md`](a100-scaling.md) — A100 specialist: baseline/phase model, scaling N/T, per-change table, power.
- [`speedup_model.py`](speedup_model.py) — simple first-order planning model (NOT measurement) used to sanity-check percentages.

**Key external references used in this synthesis** (all fetched and verified by subagents; full tables in the files above):
Zeus [arXiv:2208.06102](https://arxiv.org/abs/2208.06102) · Perseus [arXiv:2312.06902](https://arxiv.org/abs/2312.06902) · GROMACS Unplugged [arXiv:2510.06902](https://arxiv.org/abs/2510.06902) · GEEPAFS [DOI 10.1145/3627703.3629584](https://doi.org/10.1145/3627703.3629584) · Joule is FLOP [arXiv:2611.32440](https://arxiv.org/abs/2611.32440) · nvidia-smi docs [link](https://docs.nvidia.com/deploy/nvidia-smi/index.html) · NVIDIA [L4](https://www.nvidia.com/en-us/data-center/l4/), [T4](https://www.nvidia.com/en-us/data-center/tesla-t4/), [A100](https://www.nvidia.com/en-us/data-center/a100/) · Sample Factory/APPO [arXiv:2006.11751](https://arxiv.org/abs/2006.11751) · IMPALA [arXiv:1802.01561](https://arxiv.org/abs/1802.01561) · SEED RL [arXiv:1910.06591](https://arxiv.org/abs/1910.06591) · AReaL [arXiv:2505.24298](https://arxiv.org/abs/2505.24298) · Brax [arXiv:2106.13281](https://arxiv.org/abs/2106.13281) · WarpDrive [arXiv:2108.13976](https://arxiv.org/abs/2108.13976) · EnvPool [arXiv:2206.10558](https://arxiv.org/abs/2206.10558) · PPO [arXiv:1707.06347](https://arxiv.org/abs/1707.06347) · What Matters [arXiv:2006.05990](https://arxiv.org/abs/2006.05990) · Implementation Matters [arXiv:2005.12729](https://arxiv.org/abs/2005.12729) · Time Limits in RL [arXiv:1712.00378](https://arxiv.org/abs/1712.00378) · PyTorch 2 ASPLOS [DOI 10.1145/3620665.3640366](https://doi.org/10.1145/3620665.3640366) · PyGraph [arXiv:2503.19779](https://arxiv.org/abs/2503.19779) · Mirage [arXiv:2405.05751](https://arxiv.org/abs/2405.05751) · Liger [arXiv:2410.10989](https://arxiv.org/abs/2410.10989) · NVIDIA CUDA Graphs blog [link](https://developer.nvidia.com/blog/cuda-graphs/) · PyTorch CUDA graphs blog [link](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/).
