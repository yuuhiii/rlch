# Are 5–10× (and 7–9×) possible on Colab only? Physical limits, accuracy margin, and verdicts

**Date:** 2026-12-19. **Baseline for multipliers:** user's measured L4 ~0.50M agent-steps/s (4.11–4.37 s/update; 2,097,152 agent-steps/update at N=32768,T=32,2 seats). **Targets:** 5× = 2.5M/s = 0.839 s/update; 7× = 3.5M/s = 0.599 s; 9× = 4.5M/s = 0.466 s; 10× = 5.0M/s = 0.419 s. **Constraint:** Google Colab only, reasonable numerical/approximation error provided bot learning quality "isn't hindered a lot." This note extends `GPU_THROUGHPUT_RESEARCH.md`; full derivations are in `extreme-l4-roofline.md`, `precision-quant.md`, `accuracy-budget.md`, `resident-loop-ceiling.md`, `colab-scaling.md`.

---

## 0. Bottom line

1. **On one Colab L4, 3× is realistic; 4× is the practical upper edge; 5× is physically on the edge but needs both algorithm/work cuts and a fully resident kernel engine; 7–9× is not achievable on the current network/2-epoch PPO in any practical implementation; 10× is on-paper-only with the full stack and almost certainly sacrifices quality.**
2. **Why 7–9× is hard physically, not just engineering:** the current update moves ~234 GB of compulsory BF16 activations (187 GB PPO + 47 GB rollout) and does 35.95 TFLOPs. L4 HBM is 300 GB/s → **0.780 s memory floor at 100% bandwidth** (2.69M/s = 5.4×). At realistic 60–85% bandwidth the floor is **0.918–1.300 s (1.61–2.29M/s = 3.2–4.6×)**. 7× (0.599 s) is *below* the 100%-bandwidth floor of the current algorithm, and 9/10× are far below it. You cannot reach them by launch tuning, graphs, fusion epilogues, or clock work.
3. **The physical floor drops only when compulsory work/traffic drops:**
   - `epochs 2→1`: 20.6 TFLOPs, ~140 GB → **0.468 s @100% (4.48M/s = 9.0×)**; 0.551–0.781 s @85–60% → **2.69–3.81M/s (5.4–7.6×)**.
   - `epochs=1 + critic 384×2→256×2`: 13.72 TF, ~115 GB → **0.385 s @100% (5.45M/s = 10.9×)**; 0.453–0.641 s @85–60% → **3.27–4.63M/s (6.5–9.3×)**.
   - `epochs=1 + critic256×1/shared`: 11.52 TF, ~95 GB → **0.318 s @100%**; 0.374–0.530 s @85–60% → **3.96–5.61M/s (7.9–11.2×)**.
   - **Recompute/fusion** (store ~25% of activations, recompute the rest; PPO FLOPs ×4/3): current net/2 epochs floor **0.495 s @100% (4.24M/s = 8.5×)**, 0.582–0.825 s @85–60% → **2.54–3.60M/s**. Combined with epochs/critic cuts the floor falls to **0.20–0.40 s**.
   - **FP8/INT8 saved activations** theoretically halve activation bytes if every tensor is 8-bit; real FP8 training keeps LN/SiLU/logits/optimizer high precision and saves only **15–21% of activation traffic**, worth **~+5–20% e2e on L4 (central ~+10%)**, not a multiplier. FP8/INT8 compute is 2× BF16 peak (242.5 vs 121 dense TFLOPS), but the layers are memory-bound and small-shape scaling overhead is large.
4. **A second wall is rollout/launch/host:** measured ~62–70 ms per rollout decision step vs a GPU-only packed/fused floor of ~6–10 ms/step (and ~4–7 ms/step for an aggressively resident optimized loop). The 32-step sequential loop's ~1.5 s host/launch gap is larger than the entire 10× update budget (0.419 s). 7–10× requires rebuilding the loop as a C++/CUDA-graph resident engine (multi-week) **and** cutting work/traffic; fast PyTorch flags alone do not get there.
5. **72 W is a hard ceiling:** target energy budgets are 60.4 J (5×), 43.1 J (7×), 33.6 J (9×), 30.2 J (10×). Current 35.95 TF update needs ≥21.4 J of tensor compute at ideal peak/W, plus memory energy; at 9–10× the current algorithm fails both the bandwidth and energy budget. After epochs/critic cuts, computed floors are 7–20 J, so energy is feasible only after reducing work.
6. **Colab-only reality:** one runtime = one GPU; no multi-GPU/NVLink/NCCL runtime. Concurrent sessions are dynamic, often restricted to 1–3, and multi-account/retry automation to get more GPUs is explicitly against Colab terms and has led to reported blocks (Dec 2026). A single A100 40/80GB is the only dependable single-GPU step up, but its current e2e is ~0.65–1.15M/s (~1.7× L4); a low-risk optimized stack gives **~1.3–1.5M/s (2.6–3×)** and with aggressive accuracy-trading cuts + overlap a best-case envelope of **~2.6–4.9M/s (central ~3.5M/s ≈ 7× L4)**, which is a research bet, not a promised speedup. 10× (5M/s) is not realistic on one A100. TPU is irrelevant: the CUDA extension cannot run on TPU and a JAX/Pallas physics port is a huge rewrite with parity risk.

---

## 1. L4 physical floors (single GPU, no host time, BF16 peak 121 TF dense, HBM 300 GB/s)

Hardware verified from NVIDIA L4 page and Ada tuning guide: 58 SMs, 24GB GDDR6, 300 GB/s, 48MB L2, 72W TDP; dense BF16/FP16 121 TF, dense FP8/INT8 ~242.5 TF/TOPS (sparse versions are 2×; all vendor headline tensor numbers are sparse). FP32 30.3 TF.

| Scenario | TFLOPs | Traffic (GB) | Compute floor @100% | Memory floor @100% | Realistic floor @85% / @60% | Ceiling @100% / @85% |
|---|---:|---:|---:|---:|---:|---|
| (a) current net, 2 epochs, BF16 | 35.95 | 234 | 0.297 s | **0.780 s** | 0.918 / 1.300 s | 2.69 / 2.29M/s (5.4× / 4.6×) |
| (b) epochs=1 | 20.60 | 140.5 | 0.170 s | **0.468 s** | 0.551 / 0.781 s | 4.48 / 3.81M/s (9.0× / 7.6×) |
| (c) epochs=1 + critic256×2 | 13.72 | 115.4 | 0.113 s | **0.385 s** | 0.453 / 0.641 s | 5.45 / 4.63M/s (10.9× / 9.3×) |
| (d) epochs=1 + critic256×1/shared | 11.52 | 95.4 | 0.095 s | **0.318 s** | 0.374 / 0.530 s | 6.59 / 5.61M/s (13.2× / 11.2×) |
| (e) current net + recompute/fused (×4/3 FLOPs, ~25% traffic) | 46.18 | ~58 | 0.382 s | 0.193 s | 0.582 / 0.825 s | 4.24 / 3.60M/s (8.5× / 7.2×) |
| (f) e=1 + critic256×2 + recompute | ~18.3 | ~29 | 0.151 s | 0.096 s | 0.242 / 0.403 s | 8.7 / 6.5M/s |

These floors ignore all host/launch/eval/optimizer overhead beyond compulsory activation traffic; they are **lower bounds**. Note `memory floor` is phase-separated: rollout and PPO cannot hide each other's traffic unless tokens/activations are kept on-chip or phases overlap (which is off-policy and needs correction). Naive activation checkpointing alone does **not** reduce HBM traffic unless fused recompute-backward or L2-resident micro-chunking is implemented; store 0.731 GB/minibatch activations vs 48 MB L2, so chunking needs ≤~1–2k rows and gradient accumulation.

**Target comparison:**
- **5× (0.839 s):** current net at 100% bandwidth needs 0.780 s leaving 59 ms for all compute/launch/host — impossible in practice. It becomes physically comfortable after `epochs=1` (0.468–0.781 s floor) or recompute/fusion (0.495–0.825 s); `epochs=1 + critic256×2` leaves 0.20–0.45 s headroom. So 5× is possible **only with work/traffic cuts and a near-roofline engine**.
- **7× (0.599 s):** current net impossible (0.780 s memory floor). `epochs=1` alone only at ≥78–85% bandwidth with almost no overhead (0.551 s @85%). `epochs=1 + critic256×2` fits at 85% (0.453 s) leaving 0.15 s; recompute/fusion fits similarly. Requires accuracy-trading epochs/critic or fused recompute **and** resident host-free rollout.
- **9× (0.466 s):** current net/`epochs=1` BF16 fail even at 100% bandwidth (0.780/0.468 s). Only `epochs=1 + critic256` (0.385–0.641 s), recompute with cuts (0.242–0.403 s), or reduced-precision saved activations reach near this line; at 60–85% efficiency leaves only milliseconds to ~0.25 s for all other work and AdamW. **Near-roofline efficiency required.**
- **10× (0.419 s):** only on paper with the full stack (`epochs=1 + critic 256×1/shared + fused recompute/chunking + FP8 or equivalent + packed obs + resident CUDA/C++ loop`); best-case floors 0.10–0.32 s leave very little for runtime/host/eval and require near-peak bandwidth/compute at 72 W. Assessment: **not realistic within "quality isn't hindered a lot."**

**Energy check @72 W:** budgets 5× 60.4 J / 7× 43.1 J / 9× 33.6 J / 10× 30.2 J. Current 35.95 TF compute floor energy is 21.4 J at ideal peak/W (more realistically 25–36 J at 85–60% utilization, before memory energy), so 9–10× fails current-work energy even before bandwidth. `epochs=1` (12.3 J ideal), `epochs=1+critic256` (8.2 J) fit time/energy, leaving 10–48 J for memory. Energy is feasible only after cutting work; 72 W caps cannot be raised.

---

## 2. What the accuracy margin can and cannot buy

**Numerical precision/approximation results on L4:**
- BF16/FP16 already what the trainer uses for matmuls; TF32/FP16 on L4 gives 0 or negative.
- **FP8 on L4:** Ada Tensor Cores support FP8; Transformer Engine support matrix shows sm_89 supports **per-tensor/v delayed or current scaling only**, no block scaling/MXFP8/NVFP4 (Hopper/Blackwell features). Keep FP32 master weights, FP32 accumulations/LN/log_softmax/loss/GAE/optimizer. Saved activation traffic drops only ~15–21% (linear inputs are 41% of saved bytes; LN/SiLU/residuals/logits stay BF16/FP32). Estimate: **critic-only FP8 +2–10% (central 5–7%); both trunks unified precision +5–20% (central ~10%)** e2e; INT8 mixed precision similar but prototype/TorchAO-level effort and higher risk. Main risk: policy logit/ratio noise, clip-boundary flips, KL/entropy drift; rollout and PPO precision should be unified, not FP8-actor/BF16-rollout mismatch. [FP8 formats paper arXiv:2209.05433; PyTorch FP8/TE docs; precision-quant.md].
- **FP16/BF16 physics/obs/reward:** physics is ≤2% of e2e; breaking the bit-exact FP32 oracle for ≤2% theoretical gain is not worth it. FP8 obs ≤3%. QAT fake-quant adds overhead. 2:4 sparsity gives 2× peak but is useless while memory-bound and risks quality.
- **FP8 is not a 7–10× unlock.** Even halving *all* PPO time with rollout unchanged only takes 4.11→3.04 s (+35%); practical FP8 estimate +5–20%.

**Algorithmic/architectural cuts (these are quality trade-offs, not small numerical errors):**
| Config | Params | Total TF (E=1 unless noted) | FLOP reduction | Quality risk |
|---|---:|---:|---:|---|
| Baseline (E=2) | 1.265M | 35.95 | 1× | — |
| epochs=1 only | 1.265M | 21.0 | 1.75× | Medium (multiple PPO passes help sample efficiency; official Atari uses 4 epochs; What Matters says multiple passes "crucial") |
| critic 384×2→256×2 | 0.827M | 24.0 | 1.53× | Medium-High (wider/separate critics generally help value accuracy) |
| critic 256×1 | 0.695M | 20.2 | 1.83× | High |
| shared critic 256×2 | 0.690M | 20.0 | 1.84× | Very High (shared trunks can interfere) |
| actor 256×2→192×2 | 1.10M | 32.05 | 1.15× | Medium |
| pad 96→64/48 | ~1.22M | ~35.5 | 1.03–1.04× | Low but **≤1% e2e**, reject as a lever |
| E1 + critic256×2 + actor192×2 + pad64 | 0.638M | 10.6 | 3.48× | Medium/High stacked |
| E1 + critic256×2 + actor128×2 + pad48 | 0.506M | 8.4 | 4.40× | High |
| Extreme E1 + critic192×1 + actor128×1 + pad48 | 0.243M | 4.0 | 9.18× | Very High; likely destroys capacity |
| Old measured net A256×1+shared256×1 | 0.425M | 12.35 (E2) | 2.98× | High/unverified quality; measured 1.05M/s on L4 (~2.1× current) |

Realistic quality-gated compute cuts cap around **~3–4× FLOP reduction** (E1+critic256×2+modest actor shrink); even that stacked with rollout fixes and async overlap in a conservative model reaches only **~2.3–2.7× e2e on L4** (accuracy-budget.md), while a fully resident custom engine could theoretically push the same config toward 5–7× roofline. The gap between those is engineering (eliminating host floor + fused memory traffic), not accuracy.

**Learning-quality acceptance gates for "not hindered a lot":** paired seeds/checkpoint, ≥600 updates; matched-env-step Elo within ~15–20 pts / win rate vs Nexto within ~2 pp / goals within ~10%, AND matched-wall-clock time-to-quality at least as fast (ideally ≥1.5–2×). Track value explained variance, KL/approx_kl, clip fraction, entropy. If 1-epoch needs 1.5× more env steps to reach the same Elo, a 1.8× e2e gain collapses to ~1.2× faster learning. Epochs=1 and critic shrink are the biggest throughput lever but are **not free accuracy-neutral changes**.

---

## 3. What a realistic 3–5× vs 7–10× stack looks like on one L4

| Stack | Rollout | PPO | Update | e2e rate | × baseline | Evidence |
|---|---:|---:|---:|---:|---:|---|
| Current | 1.98 s | 2.13 s | 4.11 s | 0.51M/s | 1× | measured |
| Quality-preserving resident engine (fixed whole-step graph/C++ loop, packed obs, compiled/merged opponents, no host sync; PPO graphs/fusion/fixed recopy) | ~0.15 s | ~0.92 s | **1.07 s** | **1.97M/s** | **3.9×** (range 3.5–4.4×) | resident-loop-ceiling.md, central roofline |
| + epochs=1 | ~0.15 s | ~0.50 s | **0.65 s** | **3.23M/s** | **6.4×** | resident-loop-ceiling; medium quality risk |
| + epochs=1 + critic256×2 | ~0.15 s | ~0.41 s | **0.54 s** | **3.88M/s** | **7.8×** | roofline best-case; medium-high quality risk |
| + epochs=1 + critic256×1/shared | ~0.15 s | ~0.26–0.40 s | ~0.41–0.55 s | ~3.8–5.1M/s | ~7.6–10.2× | very high quality risk; on-paper |
| Conservative realistic stack (not fully resident/fused): Stage1 rollout fixes + overlap + quality-gated cuts | — | — | — | ~1.2–1.4M/s | ~2.4–2.7× | accuracy-budget.md; central |

The **quality-preserving resident engine** is the key to 3–4×: its rollout floor assumes a fully rewritten actor loop (multi-week) and PPO near memory-roofline. It is not achieved by turning on `torch.compile` and CUDA graphs ~this gets rollout only to the ~0.7–0.9 s class (maybe 1.3–1.6× total) unless Python/sync gaps are actually eliminated. To credibly chase 5×, first target this engine, then A/B epochs=1/critic cuts; 7×+ requires all of it plus aggressive cuts/recompute/FP8 and still leaves no margin.

---

## 4. Colab-only options beyond one L4

**Single Colab A100 40/80GB (250–400W, 312 TF BF16, 1555–2039 GB/s):** current ~0.65–1.15M/s (central ~0.87M/s, ~1.7× L4). Low-risk optimized same-update stack ~1.1–1.5M/s (~2.3–3× L4). Aggressive full engine unchanged net central ~2.1M/s (~4.2×); with accuracy cuts (epochs=1+critic256×2) central ~2.9M/s (~5.7×), best-case envelope up to ~4–5M/s (~8–10× L4) only if every fusion/overlap assumption lands; 10× (5M/s) not realistic even on A100. A100 has no FP8, power headroom large (not power-bound), but host/launch/Python floor remains and 40GB memory limits.

**Multiple Colab sessions:** one runtime = one GPU, no NVLink/NCCL cluster, sessions/availability dynamic and often 1–3; multi-account workarounds forbidden. Raw aggregate throughput N× is only possible as independent runs (not one bot learning N× faster). Only plausible single-policy design is **local SGD / periodic weight averaging (DiLoCo-style)** across N concurrent sessions: each runs the full trainer from shared weights, average 5MB weights/deltas every K updates. To reach raw 2.5 / 3.5–4.5 / 5M/s at ideal near-linear scaling would need roughly 2–3 / 3–4 / 4–5 optimized L4 sessions (~1.0–1.3M/s each), or 2 / 2–3 / 2–3 optimized A100 sessions (~1.8–2.3M/s each); at 70–50% efficiency multiply counts by 1.4–2×. Single-bot time-to-quality may gain less (10–50% sample-efficiency loss at huge effective batch) and operational/terms risk is real. Treat as research prototype only, not a Colab speedup commitment.

**Colab Pro+ H100/G4:** current reports indicate H100 80GB/G4 RTX PRO 6000 Blackwell (96GB) allocations are Pro+ only and availability volatile (frequently downgraded/unavailable); if actually allocated they could make 5–10× absolute throughput plausible with a resident engine, but no guarantee for a long training run and not something to plan around. TPU v5e/v6e cannot run the CUDA extension; JAX rewrite is huge.

---

## 5. Final verdict table

| Target | Single Colab L4 verdict | Single Colab A100 verdict | Multi-session Colab |
|---|---|---|---|
| **3× (1.5M/s, 1.40 s)** | ✅ **Realistic**: resident engine + quality-preserving fixes ~1.97M/s ceiling; overlap/cuts add margin | ✅ Comfortable (low-risk optimized A100 ~1.1–1.5M/s is already 2.3–3× L4; 1.5M/s needs more work) | ✅ 1–2 sessions |
| **5× (2.5M/s, 0.84 s)** | ⚠️ **Physical edge only**: needs epochs=1 or critic cut or fused recompute + fully resident loop + near-roofline bandwidth; unlikely without quality trade. Current net impossible below 0.78 s memory floor | ✅/⚠️ Best-case aggressive envelope touches 2.5M/s; not delivered by low-risk plan; accuracy-trading cuts likely needed | 2–4 concurrent GPUs, unreliable availability |
| **7–9× (3.5–4.5M/s, 0.47–0.60 s)** | ❌ **Not credible**: below current HBM floor; requires stacked epochs=1+critic shrink+recompute/fusion and/or FP8, custom fused backward, ~85%+ bandwidth, resident loop; likely quality regression | ⚠️ Research best-case tail only with all cuts+overlap+full resident engine; central optimistic ~3.5M/s (~7× L4), 9× tail; not a dependable outcome | Several A100s/sessions, terms/availability constrained, local-SGD unproven for PPO |
| **10× (5.0M/s, 0.42 s)** | ❌ **Unrealistic**: on-paper full-stack floors 0.10–0.32 s leave essentially zero margin; energy/bandwidth near limits; quality likely destroyed | ❌ Not realistic on one A100; would need H100/G4-class Colab Pro+ allocation (volatile) + full stack | Not dependable/against anti-abuse limits |

**Practical recommendation:** if staying on one Colab L4, plan for **~3–4×** with a resident loop + quality-preserving rollout fixes, and only chase **5×** as a stretch by first implementing the resident engine and then A/B testing `epochs=1` / critic shrink with strict matched-wall-clock Elo gates. If **5–10×** is a hard requirement, Colab-only is the wrong constraint: an A100-class session is the minimum plausible single-GPU option for ~5×, and 7–10× requires either a rented multi-GPU/interconnect environment or a risky multi-session local-SGD research prototype plus significant accuracy-trading cuts. Do not design the project assuming 7–10× on a single L4.

---

## 6. Reports behind this note (all in `docs/research/`)

- `extreme-l4-roofline.md` — exact floors, FP8/INT8/recompute/energy scenarios and verdict table for 5/7/9/10×.
- `resident-loop-ceiling.md` — achievable rollout/PPO ceilings with a fully resident optimized engine and effort breakdown.
- `precision-quant.md` — FP8/INT8/FP16 support on L4, saved-activation reality, accuracy and validated assumptions.
- `accuracy-budget.md` — exact architecture/epoch FLOPs/memory table, quality evidence and acceptance gates.
- `colab-scaling.md` — Colab tiers/availability/terms, single-A100 envelope, multi-session local-SGD analysis.
- Parent reports `GPU_THROUGHPUT_RESEARCH.md`, `metrics-and-experiments.md`, `power-dvfs.md`, `ppo-algo.md`, `rl-systems-lit.md`, `gpu-systems-lit.md`, `t4-fp16.md`, `a100-scaling.md`.
