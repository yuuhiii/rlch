# Extreme L4 roofline: are 5×, 7×, 9× or 10× physically possible on a single Colab L4?

**Research date:** 2026-12-19. **Question:** the user measures ~0.5M agent-steps/s (L4, T=32, N=32,768, 2 seats/arena → **B=2,097,152 agent-steps/update**). Can **5× = 2.5M/s, 7× = 3.5M/s, 9× = 4.5M/s, 10× = 5.0M/s** be reached **on Colab only** (one L4, no second GPU/TPU), accepting numerical/approximation error and modest quality loss?

**Method.** All floors below are **roofline bounds** built from the repository's measured FLOPs/bytes (`metrics-and-experiments.md` §5.1, `ppo-algo.md` §1) and verified NVIDIA L4 specs. They assume **perfect overlap of compute with memory traffic inside each phase**, zero non-compulsory traffic, zero launch/host gaps, zero eval/optimizer time. A real update also has separate rollout and PPO phases, so the floor is the **sum of the two phase floors** (I do not credit cross-phase async overlap; async overlap with bounded staleness could hide the shorter phase but changes the algorithm/quality). "100%" = dense hardware peak / nameplate HBM bandwidth; "60–85%" is a deliberately generous *achievable-efficiency* band for whole-update useful work, not a promise that a width-256/384 MLP reaches it. Nothing here was measured on a new L4 run; labels: **[SPEC]** vendor/datasheet, **[MEASURED-DERIVED]** from supplied logs/profiles, **[MODEL]** arithmetic/estimate.

---

## 1. Hardware envelope (verified) and target budgets

NVIDIA L4 product page ([nvidia.com/en-us/data-center/l4](https://www.nvidia.com/en-us/data-center/l4/), fetched via r.jina.ai mirror) **[SPEC]**:
- Ada Lovelace, `sm_89`, 58 SMs (per Colab device profile in prior reports), 24 GB GDDR6, **300 GB/s**, L2 48 MB, shared memory 100 KB/SM, **max TDP 72 W**; clock range 210–2,040 MHz, memory 6,251 MHz in the GROMACS testbed **[SPEC/R3]**.
- Tensor throughput **with sparsity** on the page: FP32 30.3 TFLOPS, TF32 120, FP16/BF16 242, **FP8 485**, **INT8 485 TOPS**. Page footnote: "Specifications are one-half lower without sparsity." Hence **dense**: BF16/FP16 **121 TFLOPS**, TF32 60, **FP8 ~242.5 TFLOPS**, **INT8 ~242.5 TOPS**; **sparse** = 2× those (BF16 242, FP8/INT8 485).
- Prior repo reports (`power-dvfs.md`, `metrics-and-experiments.md`) independently record the same L4 envelope: 58 SMs, 48 MB L2, 121 TFLOPS dense BF16, 72 W cap (configurable range 40–72 W per GROMACS testbed; Colab normally exposes Max=72 W).
- FP8 hardware support on Ada: NVIDIA Ada Tuning Guide says 4th-gen Tensor Cores include the "Hopper FP8 Transformer Engine" **[SPEC]**. FP8/INT8 are real peak numbers for GEMM-shaped ops; training support is a software/accuracy matter (see §6). **No instruction in the current BF16 trainer automatically uses them.**

**Work model (from `metrics-and-experiments.md` §5.1, measured hooks/FLOP counter) [MEASURED-DERIVED]:**
- Current net: actor d=256, 2 blocks (420,288 MACs/row) + separate critic d=384, 2 blocks (833,856 MACs/row) = 1,254,144 MACs/row = 2.508 MFLOPs/row forward; fwd+bwd ≈3× forward = 7.52 MFLOPs/row/pass.
- Rollout learner forward: 5.26 TFLOPs/update. PPO: 7.316 MFLOPs/row × 2.097M rows = 15.34 TFLOPs per epoch; **2 epochs = 30.69 TFLOPs**. **Total = 35.95 TFLOPs/update** (29.81 TFLOPs with 20% opponent-masked rows).
- Saved bf16 activations: **22,308 B/sample/pass**; write on forward + read on backward = 2×; 2 epochs × full batch → **187 GB/update PPO traffic**. Rollout forward intermediates ≈22 KB/sample written once → **47 GB/update**. Compulsory activation traffic baseline = **234 GB/update**. (Environment/observation buffers add another ~23–29 GB/update currently; see §5; excluded from table floors below unless noted.)

**Target time and 72 W energy budgets [MODEL]:**

| Target | Throughput | T = B / throughput | Max board energy at 72 W continuous (72 W × T) |
|---|---:|---:|---:|
| 5× | 2.5M/s | 2,097,152 / 2.5e6 = **0.8389 s** | **60.40 J** |
| 7× | 3.5M/s | 2,097,152 / 3.5e6 = **0.5992 s** | **43.14 J** |
| 9× | 4.5M/s | 2,097,152 / 4.5e6 = **0.4660 s** | **33.55 J** |
| 10× | 5.0M/s | 2,097,152 / 5.0e6 = **0.4194 s** | **30.20 J** |

Baseline measured e2e is 4.11–4.37 s/update; at 0.5M/s the 5× target is 4.11/0.839 ≈ 4.9× faster and the 10× target is ~9.8×. Current achieved rate is 35.95 TF/4.11 s ≈8.7 TFLOPS =7.2% of BF16 dense peak; at least 210–280 GB/update flows =50–68 GB/s ≈17–23% of HBM bandwidth. Both Tensor Cores and HBM are far from saturated today; the 32-step rollout is ~50% of wall time and has a large host/launch gap.

---

## 2. Scenario arithmetic (BF16 compute 121 TF, 300 GB/s HBM, bf16 saved activations)

### 2.1 FLOPs and activation bytes by scenario

Critic-256 arithmetic (exact layer counts from `ppo-algo.md` §1.1): actor = core 112×256 + pad 170×96 + fuse 352×256 + 4×256² blocks + head 256×90 = **420,288 MACs**. Critic d=256, 2 blocks = core 112×256 + pad 170×96 + fuse 352×256 + 4×256² + head 256×1 = **397,504 MACs**; total **817,792 MACs/row** (1.6356 MFLOPs fwd; 4.9068 MFLOPs fwd+bwd), **−34.8%** vs 1,254,144. Critic d=256, **1 block** = core 28,672 + pad 16,320 + fuse 90,112 + **2×256²=131,072** + head 256 = **266,432 MACs**; total **686,720 MACs/row** (1.3734 MFLOPs fwd; 4.1203 fwd+bwd), **−45.2%**. Shared-encoder critic (`critic_d_model=0`) is the same ~−45% FLOP class (params ~0.69M).

Saved-activation bytes are **not** proportional to FLOPs (FLOPs scale as width², stored activations roughly as width×depth). I estimate bytes with a saved-tensor unit model calibrated to the measured 22,308 B/sample baseline: per branch units = input/core/pad/fuse inputs (112+170+fuse width) + 4·d per residual block? Concretely actor units =112+170+352 + 2 blocks×4×256 (2,048) + head 256 = **2,938**; critic384×2 =112+170+480 + 2×4×384 (3,072)+384 = **4,218**; total 7,156 units ↔ 22,308 B → 3.118 B/unit. Critic256×2 =112+170+352+2,048+256=**2,938** units (same as actor) → total 5,876 units ×3.118 = **≈18.3 KB/sample (−18%)**. Critic256×1 =112+170+352+4×256 (1,024)+256=**1,914** units → total 4,852 units ×3.118 = **≈15.1 KB/sample (−32%)**. These are **[MODEL] estimates** (±10–15%); only the baseline 22,308 B is measured. Rollout forward traffic is scaled by the same footprint ratio (0.821 for c256×2, 0.678 for c256×1).

| Scenario | FLOPs/update | Saved act. B/sample | PPO traffic (1 epoch) | Rollout traffic | Total traffic |
|---|---:|---:|---:|---:|---:|
| **(a)** current net, 2 epochs, bf16 saved | **35.95 TF** | 22,308 | 2×93.5=**187 GB** | **47 GB** | **234 GB** |
| **(b)** epochs=1, same net | 5.26+15.34=**20.60 TF** | 22,308 | **93.5 GB** | 47 GB | **140.5 GB** |
| **(c)** e=1 + critic 256×2 | 3.430+10.291=**13.72 TF** | ~18,300 | **76.8 GB** | 38.6 GB | **115.4 GB** |
| **(d)** e=1 + critic 256×1 (shared ≈ same) | 2.880+8.641=**11.52 TF** | ~15,100 | **63.5 GB** | 31.9 GB | **95.4 GB** |

Check: PPO traffic = B × bytes ×2 (write+read): baseline 2.097M×22,308×2 =93.57 GB/epoch. FLOPs per epoch =2.097M×3×2×MACs_row: c: 2.097M×3×1.635584M=10.29 TF. With 20% rows masked: multiply PPO (not rollout) FLOPs by 0.8 and activation traffic by 0.8; all scenarios remain memory-bound, so floors fall ~10–20%.

### 2.2 Phase-separated floors: time and throughput ceiling

Phase floor = max(FLOPs/peak, bytes/BW); update floor = rollout floor + PPO floor (no cross-phase overlap). Divide phase floors by efficiency factor for the 85%/60% columns (generous assumption that both compute and memory scale together). Ceiling M/s = 2.097152e6 / floor seconds.

**At 100% dense peak / 100% HBM bandwidth [MODEL]:**

| Scenario | Rollout floor (C 43.5 ms, M 156.7 ms) | PPO floor | Update floor | Ceiling |
|---|---:|---:|---:|---:|
| **(a)** | max(0.0435, 0.1567)=**0.1567 s** | max(0.2536, 0.6233)=**0.6233 s** | **0.7800 s** | **2.69M/s (5.4×)** |
| **(b)** | **0.1567 s** | max(0.1268, 0.3117)=**0.3117 s** | **0.4683 s** | **4.48M/s (9.0×)** |
| **(c)** | max(0.0284, 0.1287)=**0.1287 s** | max(0.0850, 0.2560)=**0.2560 s** | **0.3847 s** | **5.45M/s (10.9×)** |
| **(d)** | max(0.0238, 0.1063)=**0.1063 s** | max(0.0714, 0.2117)=**0.2117 s** | **0.3180 s** | **6.59M/s (13.2×)** |

**At realistic 85% and 60% of both roofs (floors divide; ceiling multiplies by efficiency):**

| Scenario | Floor @85% | Ceiling @85% | Floor @60% | Ceiling @60% |
|---|---:|---:|---:|---:|
| **(a)** 2 epochs | **0.918 s** | 2.29M/s (4.6×) | **1.300 s** | 1.61M/s (3.2×) |
| **(b)** 1 epoch | **0.551 s** | 3.81M/s (7.6×) | **0.781 s** | 2.69M/s (5.4×) |
| **(c)** 1 ep + c256×2 | **0.453 s** | 4.63M/s (9.3×) | **0.641 s** | 3.27M/s (6.5×) |
| **(d)** 1 ep + c256×1 | **0.374 s** | 5.61M/s (11.2×) | **0.530 s** | 3.96M/s (7.9×) |

**Read against targets:** (a) misses 5× even at 100% HBM bandwidth (0.780 s) and needs 0.780/0.8389=93.0% of nameplate bandwidth for the *whole* update plus zero compute/host time; impossible realistically. (b) has CPU/host budget 0.839−0.551=+0.288 s @85% for 5×, +0.048 s for 7×, and fails 9×/10× at 100% (0.468>0.466/0.419). (c) fits 5×/7× with 0.198–0.386 s left @60–85%; 9× leaves 0.013–0.092 s; 10× leaves 0.000–0.079 s. (d) fits 5×/7×/9× with 0.092–0.521 s for overhead; 10× leaves 0.045–0.151 s @60–85%. **Every one of these excludes host launch gaps, extra env buffers and optimizer time**; the real floor is higher.

**Additive (no compute/memory overlap) reference @100%:** (a) 0.297+0.780=1.077 s; (b) 0.170+0.468=0.639 s; (c) 0.113+0.385=0.498 s; (d) 0.095+0.318=0.413 s. This is why (d) at 10× has essentially no margin even before overhead if compiled kernels do not overlap elementwise traffic with GEMMs.

---

## 3. Precision changes: FP8 / INT8 saved activations and compute; sparsity (e)

**Hardware support [SPEC]:** Ada L4 has FP8 (E4M3/E5M2) and INT8/INT4 Tensor Core MMA (verified L4 page and Ada Tuning Guide; a 2026 L4 GEMM study also benchmarks FP16/INT8/INT4 PTX `mma.sync` on SM89, arXiv:2608.10103). FP8 dense peak ≈242.5 TFLOPS and INT8 ≈242.5 TOPS, both **2× BF16**; sparse versions ≈485, **2× again**. INT8 accumulates int32 and outputs integers, so training gradients require scaling/STE/dequantization; FP8 uses wider exponent and is the realistic low-precision training route. Neither is used by the current BF16 trainer.

**Overlay results [MODEL]:** FP8-saved activations halve activation bytes (write+read) but do not change BF16 compute. If the GEMMs themselves run FP8/INT8 at 242 TF, compute time halves again. Since all plain scenarios are activation-HBM-bound at baseline, **the decisive effect is halving saved-activation bytes**; the compute doubling only matters once traffic is fixed by recompute (or in energy).

| Configuration | Floor @100% | Ceiling @100% | Floor @85% | Floor @60% | Ceiling @85% / @60% |
|---|---:|---:|---:|---:|---:|
| **FP8 saved only** (BF16 compute), (a) 2 ep | 0.390 s | 5.38M/s | 0.459 s | 0.650 s | 4.57 / 3.23M/s |
| FP8 saved only, (b) e=1 | 0.234 s | 8.96M/s | 0.275 s | 0.390 s | 7.61 / 5.37M/s |
| FP8 saved only, (c) e=1+c256×2 | 0.192 s | 10.90M/s | 0.226 s | 0.321 s | 9.27 / 6.54M/s |
| FP8 saved only, (d) e=1+c256×1 | 0.159 s | 13.19M/s | 0.187 s | 0.265 s | 11.21 / 7.91M/s |
| **FP8 or INT8 compute (242 TF) + FP8/INT8 saved**, (a) | 0.390 s (mem) | 5.38M/s | 0.459 s | 0.650 s | 4.57 / 3.23M/s |
| same, (b) | 0.234 s | 8.96M/s | 0.275 s | 0.390 s | 7.61 / 5.37M/s |
| same, (c) | 0.192 s | 10.90M/s | 0.226 s | 0.321 s | 9.27 / 6.54M/s |
| same, (d) | 0.159 s | 13.19M/s | 0.187 s | 0.265 s | 11.21 / 7.91M/s |
| **Sparse BF16 compute (242 TF), bf16 saved** (a) | 0.780 s (mem) | 2.69M/s | 0.918 s | 1.300 s | 2.29 / 1.61M/s |
| Sparse FP8 compute (485 TF), bf16 saved (a) | 0.780 s | 2.69M/s | 0.918 s | 1.300 s | 2.29 / 1.61M/s |

Exact arithmetic examples: (b) FP8 saved total traffic = (47+93.5)/2=70.25 GB → 0.2342 s at 300 GB/s; PPO 46.75 GB vs rollout 23.5 GB; per-phase: rollout max(5.26/242=0.0217, 23.5/300=0.0783)=0.0783 s; PPO max(15.34/242=0.0634, 46.75/300=0.1558)=0.1558 s; sum 0.2341 s. (d) traffic=(31.9+63.5)/2=47.7 GB → phase sum 0.0532+0.1058=0.159 s.

**Key findings:**
- **Sparsity does nothing for the plain scenarios**: every one is memory-bound; halving compute time from 0.297→0.149 s (or 0.149→0.074 s sparse FP8) leaves the 0.78 s HBM floor unchanged. It only helps recompute/FP8-compute cases that become compute-bound, and requires 2:4 structured pruning with accuracy risk.
- **FP8 saved activations alone** are as effective as FP8 compute for time in these memory-bound scenarios, and much cheaper to adopt numerically than FP8 GEMMs with scaled backward (though backward still consumes quantized values, so accuracy is affected).
- **Caveats:** real FP8 training keeps FP32/BF16 master weights, LayerNorm/softmax/loss/optimizer in higher precision, computes scaling factors/amaxes, and cannot store every tensor at 1 byte without conversions that add traffic. Peak FP8 only applies to the GEMM fraction. So these are **lower bounds**, not predicted throughput; expect 60–85% efficiency on the surviving traffic.
- INT8 training for a PPO MLP with signed, heavy-tailed gradients and AdamW moments is non-standard and likely requires per-channel scales/STE; accuracy risk is higher than FP8 for the same byte floor. FP8 E4M3/E5M2 with delayed/current scaling is the plausible route.

---

## 4. Recomputation / fused activations (f)

**Trade-off logic:** For each PPO pass, normal fwd+bwd costs 3F FLOPs and writes+reads S saved bytes. Full gradient checkpointing stores only layer/block inputs and recomputes one forward during backward: compute becomes **4F** (one extra forward; +33.3% PPO FLOPs, total update FLOPs +25–30%), while saved-activation traffic can drop toward the checkpoint boundary traffic. Let **r = residual PPO HBM traffic fraction** after selective checkpointing/fusion (r=1 = no benefit; r=0.25 = store only ~1/4 of baseline activation bytes, e.g. only residual-block inputs and use fused recompute-and-backward so recomputed intermediates stay in registers/shared/L2, not HBM; r=0.1 = idealized full fused recompute storing almost only inputs). **Caveat [MODEL]:** naive `torch.utils.checkpoint` still writes and rereads recomputed intermediates to HBM (and can *increase* traffic to ~3S); r=0.25–0.1 requires fused recompute-backprop kernels or micro-batching chunks so activations fit the 48 MB L2. r=0.5 is plausible with block-boundary checkpointing; r≤0.25 is aspirational.

**Recomputed FLOPs:** (a) 5.26+30.69×4/3=**46.18 TF**; (b) 5.26+15.34×4/3=**25.71 TF**; (c) 3.43+10.29×4/3=**17.15 TF**; (d) 2.88+8.64×4/3=**14.40 TF**.

**Phase-separated floors, BF16 compute, recompute, r=0.25 (r=0.10 is essentially identical because PPO turns compute-bound):**

| Scenario | Rollout floor | PPO compute floor (4/3 FLOPs) | PPO memory floor (0.25×) | Update floor @100% | Ceiling @100% | @85% floor | @60% floor |
|---|---:|---:|---:|---:|---:|---:|---:|
| (a) 2 ep | 0.157 s | **0.338 s** | 0.156 s | **0.495 s** | 4.24M/s (8.5×) | **0.582 s** | **0.825 s** |
| (b) 1 ep | 0.157 s | **0.169 s** | 0.078 s | **0.326 s** | 6.44M/s (12.9×) | **0.383 s** | **0.543 s** |
| (c) 1 ep+c256×2 | 0.129 s | **0.113 s** | 0.064 s | **0.242 s** | 8.66M/s (17.3×) | **0.285 s** | **0.403 s** |
| (d) 1 ep+c256×1 | 0.106 s | **0.095 s** | 0.053 s | **0.202 s** | 10.41M/s (20.8×) | **0.237 s** | **0.336 s** |

With r=0.5, BF16: PPO memory for (a) 93.5/300=0.312<0.338 compute, so (a) is unchanged at **0.495 s**; (b) PPO max(0.169,46.75/300=0.156)=0.169 →0.326 s unchanged; (c) PPO max(0.113,0.128)=0.128→0.257 s (vs0.242); (d) PPO max(0.095,0.106)=0.106→0.212 s. **Recompute works best once compute is fast (FP8/INT8) or critic/epochn cuts shrink FLOPs**: then it converts the memory wall into a lower compute floor.

**Recompute + FP8 compute (242 TF), r=0.25, BF16 storage (no FP8 saved activations):**

| Scenario | Rollout floor | PPO floor | Update @100% | @85% | @60% |
|---|---:|---:|---:|---:|---:|
| (a) | 0.157 | max(0.191,0.156)=0.191 | **0.326 s** (6.44M/s) | 0.383 s | 0.543 s |
| (b) | 0.157 | max(0.106,0.078)=0.106 | **0.241 s** (8.70M/s) | 0.284 s | 0.402 s |
| (c) | 0.129 | max(0.071,0.064)=0.071 | **0.193 s** (10.88M/s) | 0.227 s | 0.321 s |
| (d) | 0.106 | max(0.060,0.053)=0.060 | **0.159 s** (13.17M/s) | 0.187 s | 0.265 s |

**Recompute + FP8 compute + FP8 saved storage (1 byte), r=0.25:**

| Scenario | Rollout floor | PPO floor | Update @100% | @85% | @60% |
|---|---:|---:|---:|---:|---:|
| (a) | 0.078 | max(0.169,0.156)=0.169 | **0.247 s** (8.48M/s) | 0.291 s | 0.412 s |
| (b) | 0.078 | max(0.106,0.039)=0.106 | **0.163 s** (12.88M/s) | 0.192 s | 0.271 s |
| (c) | 0.064 | max(0.071,0.032)=0.071 | **0.121 s** (17.33M/s) | 0.142 s | 0.202 s |
| (d) | 0.053 | max(0.060,0.026)=0.060 | **0.101 s** (20.81M/s) | 0.119 s | 0.168 s |

Fusion without recompute can remove non-compulsory traffic (casts, gathers, optimizer reads, elementwise intermediates) and push closer to the compulsory-byte floors in §2, but **cannot reduce the 187 GB PPO saved-activation writes/reads unless the activations are stored smaller (FP8/INT8), recomputed, kept L2-resident by micro-chunking, or never materialized via fused kernel boundaries**. Note L2 is 48 MB vs 0.73 GB/minibatch (15× larger): micro-chunks ≤~1,000–2,000 rows would fit activations in L2 with 4–8× more GEMM/optimizer iterations and weight-gradient accumulation overhead—a real but nontrivial route to r<1 without full recompute.

---

## 5. Rollout memory floor with packed obs, physics, etc. (g), and host/launch/eval/AdamW floors

**Current rollout components (from `metrics-and-experiments.md` §5.1/§5.2, [MEASURED-DERIVED]):**
- Learner forward compute: 5.26 TF/121=43.5 ms @100%.
- Forward intermediate activation writes: 47 GB/300=**156.7 ms** @100%.
- Environment/observation buffers: per step ~0.7–0.9 GB → 22.7–28.8 GB/update → **76–96 ms** @100% BW (fp16 q+kv writes 35.9 MB; pack_kv reads 232.8 MB fp32 kv + creates 63.4 MB; casts read 35.9 MB/write 71.8 MB; env writes fp32 obs 241.2 MB; snapshot copies 27.2 MB).
- Physics kernels: measured standalone 63M agent-steps/s →33 ms/update; older 37.7–38.2M/s →55 ms/update (RL step has overhead; standalone includes launch).
- Sum additive @100% ≈0.317–0.356 s (prior report quotes 0.30–0.45 s lower bound). Observed rollout **1.94–2.26 s** → **~1.5–1.9 s of additional per-step gap** (32 sequential Python steps ×62–70 ms measured vs ~5–10 ms of modeled GPU work per step).

**Packed obs:** emitting packed nexto KV (242 features/seat, fp16) directly from the GPU kernel and removing fp32 KV export/casts/pack round-trips shrinks env/obs traffic from 22.7–28.8 GB to roughly **3–6 GB/update** (fp16 q/kv writes 1.15 GB, snapshot 0.87 GB, forward input reads ~1.1 GB plus packed writes). This saves **~17–26 GB/update ≈57–87 ms @100% BW, 67–102 ms @85%, 95–144 ms @60%**. Packed rollout component floors:

| Rollout component | Current @100% | Packed obs @100% |
|---|---:|---:|
| Learner fwd compute | 43.5 ms | 35–44 ms (if 15–20% masked rows skipped/terminal duplicate removed) or 43.5 ms |
| Activation writes | 156.7 ms | 156.7 ms (needs FP8/FP16 narrower save or fusion to cut) |
| Env/obs/copies | 76–96 ms | **10–20 ms** |
| Physics | 33–56 ms | 33–56 ms (atomic stats included; RL kernel may be higher) |
| **Additive floor** | **0.31–0.36 s** | **0.24–0.28 s @100%; ~0.29–0.32 s @85%; ~0.41–0.46 s @60%** |
| **Perfect intra-rollout overlap floor** | ~0.24–0.25 s memory-bound | **~0.167–0.177 s @100%; 0.20–0.21 s @85%; 0.28–0.30 s @60%** |

So the *GPU-only* packed rollout floor is ~0.20–0.30 s at realistic efficiency if memory traffic and compute/physics overlap (or 0.29–0.46 s if serialized across 32 steps). With FP8 activations + FP8 compute it halves roughly to 0.14–0.19 s @100% and 0.18–0.28 s @60–85%. **Rollout alone consumes 50–70% of the entire 10× budget (0.419 s) before PPO runs.** Async overlap of rollout with PPO could hide some of it but cannot make a single GPU's tensor work and memory traffic free; bounded staleness changes the algorithm.

**Host/launch floor (32 sequential rollout steps):**
- Minimum *host* work per step: one Python iteration, loop/control, launch physics step + policy/opponent forwards, obs pack, store step. With a single static CUDA graph replay per step (capturing physics + learner + opponent forwards, no host sync; gather/obs handled on GPU), replay cost ~5–15 µs/step → **0.16–0.5 ms over 32 steps**, plus GPU-side inter-step dependency bubbles (kernel drain/launch tail ~5–20 µs/step → another 0.2–0.6 ms). That is negligible *if* the whole step can be graphed and inputs stay static. But the current code's per-step `bool(out.truncated.any())` host sync and eager uncompiled snapshot/Nexto/QM paths prevent this; prior reports note rollout `--cudagraphs` gave no gain and the graphed PPO recopy bug made things worse. Fixed graphs are required.
- Without graphs but with a tight compiled/eager loop: ~50–100 kernels/step ×3–10 µs launch/dispatch ≈0.15–1.0 ms/step → **5–32 ms/update**, plus syncs (10–30 µs each) if not removed. So an optimized host floor is roughly **0.01–0.05 s/update**; current observed gap is **~1.5 s**, 30–100× above that.
- A useful budget check: at 10× the *entire* update is 0.419 s. If any irreducible per-step latency is ~10 ms/step, 32 steps =0.32 s leaving 0.10 s for PPO, optimizer, eval and all syncs → impossible. Achieving 10× requires average rollout step time **≤~10–12 ms** and overlapped/packed floors of ~6–9 ms/step; current 62–70 ms/step must fall ~6–7×. That is the hardest non-math requirement.

**AdamW/clip/optimizer [MODEL]:** params/optimizer state ≈20 MB (1.265M params: weights 5.06 MB, grads 5.06 MB, exp_avg 5.06 MB, exp_avg_sq 5.06 MB); per optimizer step read/write ~25–30 MB plus grad-clip/norm reductions. At epochs=1, 64 full minibatches/update (51 with 20% masking) → ~1.6–1.9 GB/update ≈**5–8 ms @300 GB/s**, ~10–17 ms at 60–85% efficiency, plus ~8–10 launches/step (~500 launches) ~2–5 ms → **~0.01–0.025 s/update** (halves with minibatch 65,536; 2× with 2 epochs). Small vs 0.419 s but not zero (3–6% of 10× budget). `torch.compile`/captured optimizer steps and larger minibatch reduce it.

**Eval/checkpoint wall overhead:** excluded from printed `roll/e2e` log time but real Colab wall time. Current `evaluate_policy` runs ~450 eager Python steps with ~10 `.item()` syncs each, every 25 updates; checkpoint/32-snapshot pool serialization adds I/O. If eval+save costs even 1–3 s per 25 updates, amortized **0.04–0.12 s/update**, i.e. 10–29% of the 10× budget (and 5–14% of 5×). At 5–10× targets, eval must move to GPU-resident batched forward with one sync and infrequent local checkpoints; otherwise sustained wall-clock throughput falls short even when the timed update meets floor.

**Atomics:** physics RL kernel uses warp-aggregated stats atomics; standalone profile measures them inside the 33–56 ms/update physics floor. At 10× they become 8–13% of the budget, so physics kernel occupancy/atomic contention cannot be ignored, but they are not the primary gap (host/launch and activation HBM are).

---

## 6. 72 W energy floor per update [MODEL]

**Energy model.** At vendor dense peak and 72 W TDP, best-case energy per TFLOP = 72 W / 121 TFLOPS = **0.595 J/TFLOP** (BF16/FP16); FP8/INT8 at 242.5 TF = **0.298 J/TFLOP** (still optimistic: 72 W must also power HBM, L2, SFUs/elementwise, static leakage). If the GPU actually sustains only fraction r of peak while drawing the full 72 W (the 60–85% band), useful energy is 0.595/r J/TFLOP: **0.70 J/TFLOP at 85%, 0.99 J/TFLOP at 60%**. This is compute-only; every read/written activation byte adds board energy on top, so total energy ≥ compute-only values below.

| Scenario | E_comp @100% | E_comp @85% | E_comp @60% | 5× budget 60.4 J | 7× 43.1 J | 9× 33.6 J | 10× 30.2 J |
|---|---:|---:|---:|---|---|---|---|
| **(a)** base 35.95 TF | 21.4 J | 25.2 J | 35.7 J | room 24.8–39 J | room 7.5–21.8 J | **fails @60%** (−2.1 J); room ≤12.2 J | **fails @60%** (−5.5 J); room ≤8.8 J |
| **(a)+recompute** 46.18 TF | 27.5 J | 32.3 J | 45.8 J | room 14.6–32.9 J | room −2.7 to 15.6 J (fails @60%) | fails @60%, @85% room 1.3 J | fails @60/85% |
| **(b)** e=1 20.60 TF | 12.3 J | 14.4 J | 20.4 J | room 40–48 J | room 22.7–30.9 J | room 13.2–21.3 J | room 9.8–17.9 J |
| **(c)** e=1+c256×2 13.72 TF | 8.2 J | 9.6 J | 13.6 J | room 46.8–52.2 J | room 29.5–34.9 J | room 19.9–25.4 J | room 16.6–22.0 J |
| **(d)** e=1+c256×1 11.52 TF | 6.9 J | 8.1 J | 11.4 J | room 49.0–53.5 J | room 31.7–36.3 J | room 22.2–26.7 J | room 18.8–23.3 J |
| **FP8/INT8 compute** (a) 35.95 TF @242 TF | 10.7 J | 12.6 J | 17.8 J | room 42.6–49.7 J | room 25.3–32.4 J | room 15.8–22.9 J | room 12.4–19.5 J |

**Required sustained fraction of dense BF16 peak to fit the 72 W×T compute-energy budget (before any memory energy):** compute-only energy ≤72T ⇔ utilization ≥ FLOPs/(peak×T):

| Scenario | 5× | 7× | 9× | 10× |
|---|---:|---:|---:|---:|
| (a) base | 35.4% | 49.6% | 63.8% | **70.8%** |
| (b) e=1 | 20.3% | 28.4% | 36.5% | 40.6% |
| (c) e=1+c256×2 | 13.5% | 18.9% | 24.3% | 27.0% |
| (d) e=1+c256×1 | 11.3% | 15.9% | 20.4% | 22.7% |

**Interpretation.**
- At 10×, baseline (a) would need **70.8% of dense BF16 peak sustained for the entire 0.419 s and zero energy for memory/other**—already above the realistic 60–85% envelope at its low end and impossible with 234 GB of HBM traffic added. At 9× it needs 63.8% with zero memory energy. So (a) fails the 72 W energy test at 9×/10× even before bandwidth; at 7× it needs 49.6% compute +234 GB memory energy in 43.1 J (remaining 7.5–17.9 J over 234 GB = **0.032–0.077 J/GB =4–10 pJ/bit**), leaving very little for GDDR6 + L2 + overheads. At 5× it needs 35.4% compute; remaining 24.8–39 J for 234 GB =106–167 pJ/B (13–21 pJ/bit), plausible energetically but still fails the bandwidth/overhead floor.
- Epochs=1 and critic cuts reduce compute energy to 7–20 J, leaving 10–48 J for memory. At 10×: c has 16.6–22.0 J headroom over 115 GB (0.14–0.19 J/GB), d has 18.8–23.3 J over 95 GB (0.20–0.24 J/GB), b has 9.8–17.9 J over 140 GB (0.07–0.13 J/GB). These are plausible only if sustained at high efficiency; the energy model is consistent with the time verdicts, not looser.
- **Can an L4 sustain dense Tensor peak under 72 W?** Vendor 121 TF BF16 is the dense peak at max boost within the 72 W envelope; it is not sustainable for this workload's memory-heavy tiny MLPs. Published evidence: GROMACS Unplugged (arXiv:2510.06902) shows L4 is strongly frequency-sensitive and saturates quickly under power capping, unlike A100 which holds near-peak performance down to workload-dependent caps (~150–250 W) **[R3]**; the regime-first preprint (Research Square DOI 10.21203/rs.3.rs-11264835/v1, non-peer-reviewed, synthetic CNNs) found L4 at native 72 W loses 5.6–6.0% throughput when capped to 64 W and 11.2–12.0% at 60 W, meaning dense work at native 72 W is already at/near the power envelope and lowering the cap costs throughput, not raises it **[R4]**. The 2026 L4 GEMM study (arXiv:2608.10103) finds that for large matrices performance tracks DRAM-active cycles/global coalescing more than Tensor Core utilization, and PTX gains vanish for FP16 because kernels become memory-bound. Prior `power-dvfs.md` analysis: current trainer averages only ~8.7 TFLOPS =7% of peak and moves 50–68 GB/s =17–23% of HBM, so it is not continuously power-capped; bursts can touch 72 W, but holding 121 TF sustained would require near-peak dense GEMM with negligible memory stalls, which 22 KB/sample activation traffic prevents. **Realistic sustainable dense fraction on this workload is far below 60–85% of 121 TF; the 60–85% band is itself an optimistic planning assumption.**

---

## 7. Accuracy compromise required, qualitatively (numerical/accuracy analysis delegated elsewhere)

| Lever | What changes numerically / statistically | Quality risk |
|---|---|---|
| **Epochs 2→1** | Halves PPO passes over the same rollout; each sample used once per update; effective sample reuse/KL constraint changes, more updates needed for same env steps if per-update progress drops. | Medium–high; gates on matched-env-step and matched-wall-clock Elo/win rate, KL/entropy. |
| **Critic 384×2→256×2** | Value trunk width −33%, params −34.6%, fwd/bwd FLOPs −34.8%; actor unchanged; noisier value targets/advantages, possibly lower explained variance. Wider value nets are generally helpful in RL. | High; monitor value loss, explained variance, return correlation, Elo. |
| **Critic 256×1 or shared encoder** | Removes one residual block and/or lets value/policy gradient paths share trunks; higher value approximation error and potential gradient interference; exploratory. | Very high; not recommended without strong ablation. |
| **FP8/INT8 saved activations** | Backward consumes quantized activations; quantization error enters gradient. FP8 (E4M3/E5M2) with scaling is supported on Ada and standard in LLM training; INT8 activations/grads need per-channel scales/STE and are riskier. | Medium–high (FP8), high (INT8); needs loss-scale/amax handling and matched-learning A/B. |
| **FP8/INT8 GEMM compute** | Lower precision multiply inputs, higher-precision accumulate; LayerNorm/softmax/loss/AdamW stay FP32/BF16. Tiny 256-wide RL MLP has little compute to amortize scaling overhead. | Medium–high; test gradient parity and learning curves. |
| **2:4 sparsity** | Requires pruning/reordering weights into structured sparse pattern; dense MLP capacity drops unless retrained. | High quality risk, zero benefit for plain memory-bound scenarios. |
| **Recomputation/fusion** | Same mathematical forward/backward in exact arithmetic; bf16 recompute is deterministic and should reproduce activations bitwise if same kernels/order; fusion may change summation order slightly. | Low / quality-preserving (recommended first). |
| **Packed low-precision obs** | Emits fp16/bf16 (or FP8) packed KV directly instead of fp32→fp16 casts; changes rounding path of features, and FP8 obs adds input quantization. Physics float state unchanged. | Low if fp16/bf16 matches existing autocast inputs; medium if FP8 obs. |
| **Async overlap / staleness** (if used to hide rollout) | Policy lag, off-policy data; needs V-trace/IS/clip correction. | Medium–high; outside pure roofline. |

---

## 8. Verdict table: 5× / 7× / 9× / 10× on a single Colab L4

Legend: ✅ physically reachable on the roofline with margin; ⚠️ only on/above the optimistic edge (near-100% efficiency, zero overhead) or requires stacking an extra lever; ❌ below the hard floor / not realistic. All verdicts assume **no cross-phase async overlap**; adding bounded-staleness overlap can hide part of rollout behind PPO but adds algorithm quality risk and does not change single-phase floors or energy.

| Target (T) | (a) current net, 2 ep, bf16 | (b) epochs=1, bf16 | (c) e=1 + critic256×2, bf16 | (d) e=1 + critic256×1/shared, bf16 | (e) FP8/INT8 saved (+FP8 compute optional) | (f) recompute/fused (BF16, r=.25) | Overall verdict |
|---|---|---|---|---|---|---|---|
| **5× (0.839 s, 60.4 J)** | ❌ needs 93% of HBM BW entire update, zero overhead; @85% floor 0.918 s >T | ⚠️ floor 0.468–0.781 s; only with near-roof bandwidth (≥56% eff.) + host gap eliminated; 5× plausible with strong systems work | ✅ floor 0.385–0.641 s leaves 0.20–0.45 s overhead | ✅ floor 0.318–0.530 s leaves 0.31–0.52 s | ✅ (a)+FP8 saved floor 0.390–0.650 s already makes 5–7× plausible; (b)+FP8 floor 0.234–0.390 s comfortable | ✅ (a) recompute floor 0.495–0.825 s makes 5× plausible quality-preserving; (b) 0.326–0.543 s comfortable | **Physically possible.** Easiest with quality-preserving recompute/fusion + host fixes; epochs=1 and/or FP8 storage/critic cuts add margin. Requires 32-step rollout host gap (~1.5 s today) removed. |
| **7× (0.599 s, 43.1 J)** | ❌ hard HBM floor 0.780 s >T; energy headroom 4–10 pJ/bit over 234 GB unrealistic | ⚠️ floor 0.468 s @100%, 0.551 @85%, 0.781 @60%: only at ≥≥78% BW with almost no overhead; tight alone | ⚠️/✅ floor 0.385–0.641 s: feasible at 85% eff. (0.453 s leaves 0.147 s) or better, fails at 60% | ✅ floor 0.318–0.530 s leaves 0.07–0.28 s @60–85% | ✅ (a)+FP8 saved floor 0.390–0.650 s: feasible @85% (0.459 s), edge @60%; (b)/(c)/(d)+FP8 0.159–0.390 s comfortable | ✅ (a) recompute 0.495–0.825 s: feasible @85% (0.582 s) but not @60%; (b)/(c)/(d) 0.202–0.543 s mostly feasible | **Possible with a stack:** epochs=1 + critic256×2/×1 or FP8/recompute/fusion, plus fused kernels/graphs and host gap removed. Not possible on current net/2 epochs/bf16. |
| **9× (0.466 s, 33.6 J)** | ❌ HBM floor 0.780 s; even FP8-saved (a) floor 0.390 s leaves only 76 ms at 100% and 7 ms at 85%; energy fails @60% | ❌ BF16 floor 0.468 s is 2.3 ms above T even at 100%; ⚠️ with FP8 saved/recompute floor 0.234–0.390 s leaves 0.076–0.232 s | ⚠️ BF16 floor 0.385–0.641 s only feasible at ≥~82% eff. with near-zero overhead; ✅ with FP8/recompute floor 0.121–0.321 s | ⚠️ BF16 floor 0.318–0.530 s leaves 0.092 s @85%, fails @60%; ✅ with FP8/recompute floor 0.101–0.265 s | ✅ (b)+FP8 floor 0.234–0.390 s leaves 76–232 ms; (c)/(d)+FP8 floor 0.159–0.321 s comfortable | ✅ (b)/recompute 0.326–0.543 s: feasible @85% (0.383 s); (c)/(d) 0.202–0.403 s; (a) 0.495–0.825 s only @≥85% | **Only with epochs=1 + (critic cut) + precision/recompute, plus near-roofline bandwidth/efficiency and host/launch removal.** Quality compromise unavoidable (epochs and/or critic; FP8/INT8). |
| **10× (0.419 s, 30.2 J)** | ❌ HBM floor 0.780 s; energy needs 70.8% dense peak whole update with zero memory energy; even FP8 saved floor 0.390 s leaves 29 ms @100%, fails @85%; recompute+FP8 (a) floor 0.247 s leaves172 ms but quality-preserving BF16 recompute floor0.495 s fails | ❌ BF16 floor 0.468 s >T; ⚠️ FP8/recompute (b) floor 0.234–0.390 s leaves only 29–185 ms @60–85% | ⚠️ BF16 floor 0.385–0.641 s fails @85%; ✅/⚠️ FP8/recompute floor 0.192–0.321 s leaves 98–227 ms, but rollout+PPO host/launch/eval/AdamW likely exceed 0.10–0.20 s | ✅ on roofline with FP8/recompute floor 0.159–0.265 s leaves 0.154–0.260 s; BF16 floor 0.318–0.530 s leaves only 45 ms @85%, fails @60% | ✅ floors 0.159–0.390 s across (b)/(c)/(d); (a)+FP8 saved floor0.390 s leaves29ms only; energy 10.4–17.8 J leaves room | ✅ (c)/(d) recompute 0.202–0.403 s; (b) 0.326–0.543 s (fits @85% 0.383 s only); (a) 0.495 s fails @100% and @85% 0.582 s>T | **Physically possible only on paper with the full stack:** epochs=1 + critic256×1/shared (or aggressive recompute+FP8 even with wider critic) + FP8/INT8 saved activations/compute + fused recompute/chunking + packed obs + zero host/launch/eval overhead. Extremely tight (rollout GPU floor alone 0.20–0.30 s at 60–85%; 32-step average must be ≤~10–12 ms), high numerical/quality risk; **not compatible with "learning quality not hindered much" and not realistic as a guaranteed target.** |

**Bottom line for the lead:**
1. **No combination of quality-preserving kernel/fusion/clock/power tweaks alone reaches 10×.** With the current two epochs, 384×2 critic and bf16 saved activations, the hard HBM bandwidth floor is 0.780 s/update → **2.69M/s (5.4×) absolute maximum at 100% bandwidth**, and the realistic 60–85% range is 1.61–2.29M/s (3.2–4.6×). So even 5× is not realistic on the unmodified algorithm.
2. **The biggest legal lever is cutting compulsory activation traffic/FLOPs**: epochs=1 halves PPO work → floor 0.468 s (2.69–4.48M/s across 60–100% BW); recomputation/fused L2-resident activation handling can cut the 187 GB PPO traffic at +33% PPO FLOPs, making even the quality-preserving 2-epoch/384-critic net compute-bound at 0.495 s floor (4.24M/s ideal, 2.54–3.60M/s at 60–85%). FP8-saved activations halve bytes with Ada-supported FP8 hardware; FP8/INT8 compute at 242 TF only helps once traffic is cut (or recompute makes it compute-bound); 2:4 sparsity is useless while memory-bound and carries quality risk.
3. **Combining epochs=1 + critic256×2 or ×1 + FP8 saved/recompute** brings GPU floors to 0.10–0.40 s across 60–85% efficiency. That is the only region where 9×–10× is even arithmetically plausible.
4. **Execution reality dominates at these speeds:** 32 sequential rollout steps currently take 1.94–2.26 s (~62–70 ms/step) vs a packed GPU floor of ~0.20–0.30 s; the host/launch gap (~1.5 s/update) is bigger than the entire 10× budget (0.419 s). Reaching 5× requires removing most of that gap; 9–10× requires an average rollout step of ~10–12 ms including PPO/optimizer/eval amortization, plus GPU-resident eval/checkpointing. Without measurement on Colab of per-phase CUDA events, `ncu` DRAM bytes, and graph-replayed step latency, treat 7×+ as research-risk targets, not commitments; 5× is the only target with a credible path via epochs=1/critic cuts + FP8-saved or recompute + host fixes.
5. **Power:** 72 W is a real hard ceiling, but with work cut to 11–20 TFLOPs and packed/fused traffic, computed energy floors are 6–20 J, leaving 10–48 J for memory within the 30–60 J target budgets. At baseline work, 9–10× fail the energy test as well as bandwidth. Power/clock tuning cannot raise 72 W; only work/traffic reduction raises perf/W and sustained clocks under the cap.

---

## 9. References (verified via web fetch in this research or parent reports)

1. **NVIDIA L4 product page** — https://www.nvidia.com/en-us/data-center/l4/ (fetched via https://r.jina.ai/https://www.nvidia.com/en-us/data-center/l4/). Specs used: 24 GB, 300 GB/s, 72 W max TDP, FP32 30.3 TFLOPS, TF32 120, FP16/BF16 242, FP8 485, INT8 485 TOPS, footnote "*Shown with sparsity. Specifications are one-half lower without sparsity." Dense: FP16/BF16 121, FP8/INT8 242.5 TFLOPS/TOPS, TF32 60. SM count 58 / L2 48 MB / 100 KB smem per SM from repo's Colab device profiles and `metrics-and-experiments.md` §5.4.
2. **NVIDIA Ada GPU Architecture Tuning Guide** — https://docs.nvidia.com/cuda/ada-tuning-guide/index.html. Confirms compute capability 8.9, 48 concurrent warps/SM, 64K registers, 100 KB shared memory per SM, 2× FP32 throughput vs 8.0, and that Ada fourth-generation Tensor Cores include the Hopper FP8 Transformer Engine.
3. **NVIDIA nvidia-smi documentation** — https://docs.nvidia.com/deploy/nvidia-smi/index.html (as used/verified in `power-dvfs.md` [R9]). Power limit enforced by internal DVFS; `-pl`/`-lgc` require root and cannot exceed reported Max; Auto Boost opportunistic.
4. **GROMACS Unplugged: How Power Capping and Frequency Shapes Performance on GPUs** — A. Afzal, A. Kahler, G. Hager, G. Wellein, arXiv:2510.06902 (Oct 2025), https://arxiv.org/abs/2510.06902 and HTML https://arxiv.org/html/2510.06902v1. Testbed includes NVIDIA L4: memory clock 6,251 MHz, graphics range 210–2,040 MHz; power cap range 40–72 W; L4 performance is strongly frequency-sensitive and saturates quickly under power capping (unlike A100, near-peak down to ~150–250 W workload thresholds). Used only for L4 frequency/power-cap directional evidence, not as a trainer measurement.
5. **Regime-First GPU Power Management for Deep Learning: Cross-Hardware Evidence from Power, Performance, and Energy** — D. V. N. Raju et al., Research Square preprint DOI 10.21203/rs.3.rs-11264835/v1 (2026; non-peer-reviewed). Reported Colab T4 cap behavior and L4 relative throughput at caps: L4 at 60 W −11.23 to −11.96%, at 64 W −5.55 to −5.95% versus native 72 W (synthetic CNNs, not this trainer). Directional evidence that dense work on L4 sits at the power envelope and lower caps cost throughput.
6. **Hand-Written PTX Tensor-Core GEMM Kernels: A Multi-Precision Study on NVIDIA L4** — M. J. Borowski, B. Osinski, arXiv:2608.10103 (Aug 2026), https://arxiv.org/abs/2608.10103. Single-GPU NVIDIA L4 (Ada, SM89) study across FP16, INT8, INT4 WMMA/PTX GEMM, N=512–8192; FP16 PTX gives no end-to-end gain over WMMA; INT8/INT4 quantization escapes DRAM bottleneck; for large matrices performance tracks memory-system behavior/global coalescing/DRAM-active cycles more than Tensor Core utilization. Supports memory-bound framing and Ada FP8/INT8/INT4 tensor-core availability (FP8 from vendor docs above).
7. **Joule is FLOP: Optimizing Tensor-Core Kernels Beyond Latency Hiding at the GPU Power Wall** — T. Liu, Z. Mo, H. Fan, A. Zhao, arXiv:2611.32440 (Nov 2026). Under a power cap, runtime ≈ energy per call / cap; reducing data movement/cycles raises sustained clock and gives measured GEMM gains 2.12–6.64% over best cuBLAS on B200/H100/RTX PRO 6000 (not L4). Supports the energy≈power×time cap identity and that data-movement energy competes with compute under 72 W.
8. **Zeus: Understanding and Optimizing GPU Energy Consumption of DNN Training** — J. You, J.-W. Chung, M. Chowdhury, NSDI 2023, arXiv:2208.06102. Power limit triggers internal DVFS; GPUs are not power-proportional, maximum power has diminishing returns; power-limit sweeps alone save energy, not throughput. Basis for "72 W cannot be raised; reducing work raises perf/W".
9. **Internal prior reports** (same `docs/research/` folder): `GPU_THROUGHPUT_RESEARCH.md`, `metrics-and-experiments.md` §5.1–5.6, `ppo-algo.md` §1, `power-dvfs.md` §1–4. Source of measured baseline (0.48–0.51M/s, 4.11–4.37 s/update, 1.94–2.26 s rollout, 2.11–2.19 s PPO), exact per-row MAC counts, saved-activation bytes 22,308 B/sample and 187 GB PPO/47 GB rollout traffic, physics timing, per-step launch/host evidence, and the prior 0.3–0.45 s rollout floor and 2.7M/s memory ceiling.
10. **Recomputation background** (standard technique, not re-fetched here; named for completeness): Chen et al., *Training Deep Nets with Sublinear Memory Cost*, arXiv:1604.06174; Jain et al., *Checkmate: Breaking the Memory Wall with Optimal Tensor Rematerialization*, arXiv:2205.01557; Korthikanti et al., *Reducing Activation Recomputation in Large Transformer Models*, arXiv:2205.05198. All recomputed-traffic fractions r and FLOP multipliers (4/3) are my [MODEL] parameters, not claims extracted from those papers.

### Model limitations / what to measure next on Colab
- No new hardware measurement was performed for this report. The critical unknowns are per-phase effective HBM bandwidth (ncu `dram__bytes` + achieved GB/s), achieved dense utilization under 72 W during PPO bursts vs rollout (`nvidia-smi dmon -s pucv`), and the fixed host/launch latency of a graph-replayed 32-step rollout after removing the per-step `.item()`/truncation sync and eager opponents.
- r=0.25/0.10 recompute traffic requires fused recompute-and-backward or L2-resident micro-chunking; naive checkpointing may not reduce HBM traffic. FP8/INT8 training floors ignore scaling/reduction/non-GEMM kernels and are lower bounds only. Shared-critic numbers are approximated by critic256×1 (−45% FLOPs, ~0.69M params).
- Eval/checkpoint overhead is wall-clock only and excluded from the printed update metric; sustained Colab throughput at 5–10× needs it fixed (GPU-resident batched eval, one sync, local/fewer checkpoints).
