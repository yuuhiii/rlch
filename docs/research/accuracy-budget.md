# Accuracy budget for 5×–10× throughput on Colab: what compute cuts can PPO/StrikerNet afford?

**Research date:** 2026-12-19. **Scope:** read-only analysis of `E:\rl-bot\unlabeled\tools\train_d3_1v1.py`, `python\rl_arch.py`, `configs\rewards_d3.toml`, plus the existing `docs\research\` reports (especially `metrics-and-experiments.md`, `trainer-profile.md`, `ppo-algo.md`). **All speedups below are ESTIMATES** from exact parameter/FLOP arithmetic plus an Amdahl/roofline time model calibrated on the measured L4 baseline; nothing was run on a GPU. **MEASURED** facts are labelled.

---

## 0. Bottom line

1. **No: 5×, 7×, 9× or 10× e2e throughput is not achievable from quality-acceptable algorithmic/architectural cuts alone**, and not from the full quality-gated stack as currently modelled either. Compute-only cuts (fewer epochs, smaller actor/critic, smaller pad encoder) give a **1.2–2.0× FLOP-level reduction for defensible configs** and only **≈1.1–1.6× e2e on L4** without systems work. With quality-preserving rollout fixes and corrected async overlap, the realistic stack reaches **≈2.0–2.7× on L4 (~1.0–1.4M/s)** even when shrinking the actor to 128–192 and the critic to 256. **7× (3.57M/s, 0.59 s/update), 9× (4.59M/s, 0.46 s) and 10× (5.10M/s, 0.41 s) are far beyond that**; even an extreme, almost certainly quality-destroying skeleton net still sits at ≈2.9–3.2× in the model.
2. **The main reason is Amdahl's law, not just network size.** At the measured L4 baseline (rollout 1.978 s, PPO 2.134 s, total 4.112 s = 0.51M agent-steps/s), PPO is ~52% of time and scalable per-row NN math, but **rollout has a large non-model floor** (physics, host/launch gaps, obs packing/casts, eager/uncompiled opponent forwards, terminal-value forward). Architecture cuts only reduce the model's part of rollout; the rest stays.
3. **The largest legitimate cuts are the critic and PPO epochs**, not the actor. Baseline forward math: actor 420,288 MACs/row (33.5%, 0.841 MFLOPs), critic 833,856 MACs/row (66.5%, 1.668 MFLOPs), total 1,254,144 MACs = 2.508 MFLOPs/forward. A full PPO update at defaults is **5.26 TFLOPs rollout forward + 31.56 TFLOPs PPO fwd+bwd (analytic, 2 epochs, 128×32k rows)**; with the default opponent mask (80% valid) PPO is ~25.2 TF. The repo's FlopCounter measured 5.26 + 30.69 = 35.95 TF (2.4% below analytic; ratios are identical).
4. **What cuts can plausibly keep learning quality ("not hindered a lot"):** epochs 2→1 (medium risk, must A/B), critic 384×2→256×2 separate (medium-high risk, plausible), actor 256×2→192×2 (medium risk), pad 96→64 (low risk but only ~1–3% compute saving — not worth it as a speed lever). Stacked this is **FLOP reduction ≈3.5×**, same-update e2e **≈1.6×** on L4. Adding rollout systems fixes gives **≈2.0×**; adding bounded-staleness overlap gives **≈2.4–2.6×** (~1.2–1.3M/s). This is the defensible "learning still works while compute per update drops 3–5×" region.
5. **7–10× would require accepting a large learning regression or an unproven systems breakthrough.** Reaching 7–10× e2e demands cutting time to 0.41–0.59 s/update, below the documented L4 "all avoidable overhead removed" realistic roof for the current net (0.85–1.3 s/update, 1.6–2.5M/s) and below what any shown architecture cut plus systems/overlap stack delivers. Extreme nets (A128×1/C192×1/pad48, 0.24M params, 5.25× fewer FLOPs) plus all systems/overlap give only ≈2.6–3.2× in-model, while almost certainly wrecking policy/value capacity. **50–70%+ of a 5–10× target would have to come from systems/precision/async work outside this report, and even that combination is not demonstrated.** The old 425,531-param net's **MEASURED 1.05M/s e2e on L4** (≈2.1× current 0.50M/s, from 3× fewer FLOPs) is a concrete illustration of the ceiling from network cuts alone — and it was never matched-quality A/B'd.

---

## 1. Model, code facts and accounting conventions

### 1.1 StrikerNet forward cost (exact from `rl_arch.py`, MACs; ×2 = FLOPs)

Inputs: core `112` (`q[32]+3×24 tokens+8 geom`), flat pads `170` (34×5). Actor width `w`, pad width `p`, `nb` blocks, head to 90 actions; separate critic width `c`, `nc` blocks, head to 1.

- Actor MACs = `112w + 170p + (w+p)w + nb·(2w²) + 90w`
- Separate critic MACs = `112c + 170p + (c+p)c + nc·(2c²) + c`
- Shared critic (`--critic-d-model 0`, `nc>0`): runs `nc` blocks at actor width `w` on the actor fused hidden state `h`: MACs `nc·2w² + w` (no separate critic encoder/fuse).
- Parameters: actor 424,762; critic 840,289; total **1,265,051** (matches `rl_arch.py`; formula verified in the analysis script). Note `--d-pad` is shared by both branches; current CLI default `--critic-blocks 2` even for shared mode, so the old net needs `--n-blocks 1 --critic-d-model 0 --critic-blocks 1` explicitly.

| Branch (baseline A256×2/p96 + C384×2) | Params | MACs/row | FLOPs fwd/row | Share of fwd MACs |
|---|---:|---:|---:|---:|
| Actor: core 112→256, pads 170→96, fuse 352→256, 2×(2×256²), head 256→90, LNs | 424,762 | 420,288 | 0.841 M | 33.5% |
| Critic: core 112→384, pads 170→96, fuse 480→384, 2×(2×384²), head 384→1, LNs | 840,289 | 833,856 | 1.668 M | 66.5% |
| **Total** | **1,265,051** | **1,254,144** | **2.508 M** | 100% |

**Per update (full batch `B = T·N·2 = 2,097,152` rows, no opponent mask):** rollout learner forward `B×2.508M = 5.26 TF`; PPO fwd+bwd per row = 3× fwd = 7.525 MFLOPs (analytic; FlopCounter got 7.316, 2.8% lower), so 2 epochs = `B×2×7.525M = 31.56 TF`. Total **36.82 TF** analytic (**35.95 TF** counted). Constants per row that do NOT shrink with width: 90-class log-softmax/entropy/gather over `[B,90]`, q/kvp gathers & casts (32+242 features), PPO clip/loss, per-minibatch launches, AdamW (scales with params, tiny). GAE/normalizer ≈<0.2% of e2e.

### 1.2 Memory accounting

- **Parameters + training state:** fp32 params + grads + Adam m,v = 16 B/param, plus ~2 B/param cached bf16 weights ≈ **18 B/param**. Baseline ≈ **22.8 MB**; a 0.24M-param extreme net ≈4.4 MB. Negligible.
- **Saved activations for backward** (MEASURED baseline bf16 via autograd hooks in `metrics-and-experiments.md`: **22,308 B/sample**, i.e. **0.731 GB per 32,768-row minibatch**, 187 GB traffic per full-batch 2-epoch update). Other configs below are a structural estimate (linear/SiLU inputs + LayerNorm inputs/stats, calibrated to the measured 22,308 B/sample), ±10–15%; ratios are the useful part.
- **Rollout storage (fixed unless T/N change):** q 134.2 MB + kvp 1,015 MB fp16 + actions 16.8 MB + logp/values/rewards/next_values 33.6 MB + flags 2.1 MB + valid_idx 13.4 MB ≈ **1.19 GB**. Working set with env obs buffers, transient activations and PPO activations ≈ **2.5–3 GB** on a 16 GB T4 / 24 GB L4. **VRAM is not the bottleneck.** Shrinking the net reduces the ~0.73 GB activation working set (to 0.15–0.60 GB) and ~20 MB of state, but not the 1.19 GB rollout buffers; memory savings alone yield no throughput, they only permit larger minibatch/T/N, which saves only 1–2.5% overhead or nothing in steps/s. Skipping excluded opponent rows can free ~0.23 GB of buffers (C7/C10) but that is a rollout-waste fix, not a sizing lever.

### 1.3 L4 e2e time model (ESTIMATE, calibrated to MEASURED 4.112 s = 0.51M/s)

Fresh measured baseline: `t_roll = 1.978 s`, `t_ppo = 2.134 s`, total **4.112 s**, batch 2,097,152 → **0.510M agent-steps/s**. Targets: **5× = 2.55M/s (0.822 s/update), 7× = 3.57M/s (0.587 s), 9× = 4.59M/s (0.457 s), 10× = 5.10M/s (0.411 s)**.

For a config with per-row forward ratio `r_fwd` and saved-activation ratio `r_act`, let effective model cost `r_eff = sqrt(r_fwd·r_act)` (dense width/block cuts reduce both; FLOP-only cuts like low-rank would use `r_fwd`). Model:

- `R = t_roll·[1 − s_R·(1 − r_eff)]`, where `s_R` = share of rollout time that is learner-forward NN work. Central **s_R = 0.20**, sensitivity 0.12–0.30. Justification: baseline learner forward is only 164.4 GFLOPs/step (5.26 TF/update, ~33 ms at BF16 peak, ~10–25 ms/step memory-bound) out of ~62–70 ms/step measured; physics ~1.5–4 ms/step; the rest is terminal-value forward, eager snapshot/opponents, obs packing/casts, Python/launches.
- `P = t_ppo·[f_fix + (1 − f_fix)·(epochs/2)·r_eff]`, with per-update fixed PPO overhead `f_fix = 0.08` (range 0.05–0.15: GAE/adv-norm, log-softmax/entropy 90-class work, gathers, launches).
- Async overlap: `T = R + P − η·min(R,P)`, `η = 0.45` (ppo-algo range 0.3–0.6) and **only applies after** both stages are trimmed.
- Systems "Stage 1" (C12 terminal-value fix, C11 compiled actor-only snapshot, C13 opponent compile, C10 skip excluded rows; ppo-algo): rollout × **0.70** (range 0.62–0.80) at zero learning cost.
- Precision is owned by another agent; NOT included in compute-only numbers. Where stacked I use an illustrative placeholder `prec = 0.85` cost multiplier on the variable NN parts (≈1.18× on those parts), i.e. **1.0× on T4/A100 unless precision agent says otherwise**; on L4 best case maybe 1.1–1.35× e2e, not 2×+, because achieved utilization is only ~7–14 TFLOPS vs 121 BF16 peak.

This model reproduces the prior base plan (`Stage1 + epochs=1 + critic 256×2`) at **1.87×** vs ppo-algo's 1.91×.

---

## 2. TFLOPs, parameters, activation memory and speedup for every requested combination

### 2.1 Single changes (epochs = 2 unless stated; FLOPs are full-batch analytic; factor is vs baseline E=2)

| Config (CLI flags) | Params | Fwd MACs/row | Rollout TF | PPO TF E=2 | Total TF E=2 | **FLOP factor (E2)** | **FLOP factor with E=1** | Saved act KB/row (GB/minibatch) | r_act | **L4 e2e factor (same-update)** | Learning risk |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Baseline** default A256×2/p96 + C384×2 | 1,265,051 | 1,254,144 | 5.26 | 31.56 | 36.82 | 1.00× | 1.75× (E1 only) | 22.3 KB (0.731) | 1.00 | 1.00× (E2) / **1.31×** (E1) | — |
| **Epochs 2→1** only | 1,265,051 | 1,254,144 | 5.26 | 15.78 | 21.04 | 1.00× | **1.75×** | same | 1.00 | **1.31×** | Medium |
| Critic 384×2 → **256×2** | 826,651 | 817,792 | 3.43 | 20.58 | 24.01 | **1.53×** | 2.68× | 18.0 KB (0.603) | 0.82 | **1.18×** / 1.49× with E1 | Medium-High |
| Critic → **256×1** | 694,555 | 686,720 | 2.88 | 17.28 | 20.16 | **1.83×** | 3.20× | 15.9 KB (0.535) | 0.73 | **1.27×** / 1.57× with E1 | High |
| Shared critic **256×2** (A256×2, C=shared2) | 689,723 | 682,688 | 2.86 | 17.18 | 20.04 | **1.84×** | 3.21× | 14.3 KB (0.479) | 0.65 | **~1.30×** / 1.60× with E1 | Very High |
| Shared critic **256×1** (A256×2, shared1) | 557,627 | 551,616 | 2.31 | 13.88 | 16.20 | **2.27×** | 3.98× | 12.2 KB (0.410) | 0.56 | **~1.41×** / 1.69× with E1 | Very High |
| **Old net** A256×1 + shared256×1 | 425,531 | 420,544 | 1.76 | 10.58 | 12.35 | **2.98×** | 5.22× | 10.2 KB (0.342) | 0.47 | **1.42×** / 1.79× with E1 | High (quality unknown) |
| Actor 256→**192** (×2, p96, critic unchanged) | 1,101,595 | 1,091,712 | 4.58 | 27.47 | 32.05 | **1.15×** | 2.01× | 19.9 KB (0.667) | 0.91 | **1.07×** | Medium |
| Actor 256→**128** (×2, p96, critic unchanged) | 979,099 | 970,240 | 4.07 | 24.42 | 28.49 | **1.29×** | 2.26× | 18.0 KB (0.603) | 0.82 | **1.13×** | Medium-High |
| Actor blocks **2→1** only (A256×1 + C384×2) | 1,132,955 | 1,123,072 | 4.71 | 28.26 | 32.97 | **1.12×** | 1.95× | 19.8 KB (0.663) | 0.91 | **1.06×** | Medium |
| Pad encoder 96→**64** only | 1,233,499 | 1,222,784 | 5.13 | 30.77 | 35.90 | **1.03×** | 1.79× | 21.4 KB (0.718) | 0.98 | **1.01×** | Low |
| Pad encoder 96→**48** only | 1,217,723 | 1,207,104 | 5.06 | 30.38 | 35.44 | **1.04×** | 1.82× | 21.2 KB (0.712) | 0.97 | **1.01×** | Low |
| Pad 64 + C256×2 | 799,195 | 790,528 | 3.32 | 19.89 | 23.21 | **1.59×** | 2.78× | 17.6 KB (0.590) | 0.81 | **1.20×** | Medium-High |
| Pad 48 + C256×2 | 785,467 | 776,896 | 3.26 | 19.55 | 22.81 | **1.61×** | 2.83× | 17.4 KB (0.584) | 0.80 | **1.20×** | Medium-High |

Notes: actor width/block cuts alone are poor ROI (actor is only 33.5% of math; one block is only ~10% of total fwd MACs). Pad 96→64/48 is essentially free in learning risk but saves **≤4% total FLOPs and ~1% e2e** — reject it as a throughput lever worth risking anything for. The old net's **MEASURED 1.05M/s** (commit `f4ab569` comment) is 2.1× current, consistent with its 3× FLOP cut plus fixed rollout floor; it was pre-return-norm/pool/opponent and has no matched-quality evidence.

### 2.2 Stacked architecture/algorithm combinations (full-batch analytic; E=1 unless noted)

| Stacked config | Params | Fwd MACs/row | Total TF (E=1) | **FLOP reduction vs baseline E=2** | Saved act GB/minibatch | r_act | **Compute-only e2e (L4, no Stage1/overlap)** | **+Stage1 systems (R×0.70)** | **+Stage1 + overlap η=.45** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E=1 + C256×2 ("base compute") | 826,651 | 817,792 | 13.72 | **2.68×** | 0.603 | 0.82 | **1.49×** | 1.87× | **2.28×** |
| E=1 + C256×2 + A192×2 + pad64 | 637,787 | 630,144 | 10.57 | **3.48×** | 0.526 | 0.72 | **1.59×** | 2.02× | **2.43×** |
| E=1 + C256×2 + A128×2 + pad48 | 505,659 | 499,136 | 8.37 | **4.40×** | 0.456 | 0.62 | **1.69×** | 2.15× | **2.56×** |
| E=1 + C256×1 + A128×2 + pad96 | 408,603 | 402,816 | 6.76 | **5.45×** | 0.406 | 0.56 | **1.76×** | ~2.27× | ~2.66× |
| E=1 + C192×2 + A128×2 + pad48 | 350,971 | 345,472 | 5.80 | **6.35×** | 0.391 | 0.54 | **1.80×** | ~2.33× | ~2.71× |
| E=1 + C256×1 + A128×1 + pad48 | 340,283 | 335,296 | 5.63 | **6.55×** | 0.353 | 0.48 | ~1.83× | ~2.38× | ~2.75× |
| **Extreme:** E=1 + C192×1 + A128×1 + pad48 | 243,195 | 238,976 | 4.01 | **9.18×** | 0.306 | 0.42 | **1.92×** | **2.52×** | **2.87×** (range 2.6–3.2) |
| E=1 + shared128×1 + A128×1 + pad48 | 124,747 | 122,208 | 2.05 | **17.96×** | 0.187 | 0.26 | **2.09×** | ~2.78× | ~3.09× |
| **Skeleton:** E=1 + shared96×1 + A96×1 + pad48 | 80,299 | 78,336 | 1.31 | **28.0×** | 0.151 | 0.21 | **2.15×** | **2.89×** | **3.18× (2.8–3.6)** |
| *Zero-NN time floor* (r_eff→0, central s_R=.20) | 0 | 0 | 0 | ∞ | 0 | 0 | **2.64×** | **2.64×** | **2.78×** (s_R=.30: 3.61× / 3.87×) |

Sensitivity over `s_R∈[0.12,0.30]`, `f_fix∈[0.05,0.15]`: base compute+Stage1 1.77–1.94×, +overlap 2.18–2.36×; recommended 1.88–2.13× / 2.29–2.55×; aggressive 1.98–2.30× / 2.38–2.72×; extreme 2.23–2.78× / 2.60–3.16×; skeleton 2.48–3.32× / 2.80–3.61×. **Even zero-cost NNs with only Stage1+overlap give only 2.78× in the central model (s_R=.20), and 3.87× in the optimistic s_R=.30, f_fix=.05 corner**, because the non-model rollout floor and fixed PPO overhead remain. Adding the precision placeholder (0.85× cost on variable NN parts) raises stack factors by only ~0.1–0.2× (e.g., base 2.28→2.40×, aggressive 2.56→2.66×, extreme 2.87→2.94×). Therefore **5× is not reached and 7/9/10× is far outside the model**. On T4 the relative factor can be larger because the PPO phase is compute-bound (~64% share, rough arch-only 1.7–2.1× for base/recommended before the separate fp16 AMP win of 1.5–2×); T4 could plausibly reach ~4–5× its slow emulated-bf16 baseline with fp16 + aggressive cuts + systems, but its absolute throughput is still ~1M/s class and T4 has no FP8. On A100 compute cuts matter less (overhead-bound; ppo-algo base plan ~1.74×), so 5–10× is even further away there.

**Cumulative maximum from quality-gated cuts**: compute-only (arch+epochs, no systems/precision) **≈1.5–1.8× e2e on L4** for configs whose quality is plausibly defensible; with Stage1 systems **≈1.9–2.3×**; with async overlap **≈2.3–2.7×**; precision maybe **+0.1–0.3×**. This agrees with ppo-algo's 1.91× base and 2.14–2.42× with overlap. The gap to 5× is at least ~2×, to 10× ~4×.

---

## 3. Learning-quality evidence and risk assessment per change

### 3.1 PPO multi-epoch (epochs 2→1) — **Medium risk; likely small-to-moderate sample-efficiency cost, not catastrophic, but must be A/B'd**

- **What Matters (Andrychowicz et al. 2020, arXiv:2006.05990)**, >250,000 agents, five continuous-control tasks: *"Unsurprisingly, going over the experience multiple times appears to be crucial for good sample complexity (Fig. 54)"*; recommendation: *"Go over experience multiple times."* Authors also warn choices strongly interact (e.g., learning rate and minibatch size) and single-choice ablations can mislead. Caveat: continuous control, not discrete 90-action Rocket League.
- **PPO (Schulman et al. 2017, arXiv:1707.06347)** was explicitly designed for *multiple epochs of minibatch updates* over the sampled batch; **37 Implementation Details (Huang et al. 2022)** reports official Atari PPO config `nsteps=128, nminibatches=4, noptepochs=4` — 4 epochs; our 2 is already low, 1 is below typical PPO. The 37-details post also documents code-level details (advantage norm, GAE, grad clip 0.5, Adam eps 1e-5, ortho init + small policy-head gain 0.01, lr schedule) whose removal is risky; keep them fixed.
- **Implementation Matters (Engstrom et al. 2020, arXiv:2005.12729)**: code-level optimizations are responsible for most of PPO's gain over TRPO and change trust-region behaviour; architecture/epoch changes must be judged on both reward and KL/trust-region metrics with all details held fixed.
- **CAPO (Su Mustafaoglu et al. 2026, arXiv:2603.12596, preprint)**: Fisher decomposition shows *"signal saturates but waste grows with additional epochs"*; in Hopper return peaks around E=10 then collapses, waste KL grows ×11 from E=2 to E=40, and PPO with K× epochs degrades on every task. This says 2 epochs already carry diminishing signal vs 1 and extra epochs are wasteful — cutting 2→1 is directionally defensible for quality-per-FLOP — but the same results show return keeps rising from 1 to 2 to several epochs, so 1 epoch is not proven equal to 2. Caveat: continuous-control, 2026 non-peer-reviewed.
- **Newer sample-reuse:** wPPO (Montenegro et al. 2026, arXiv:2610.01399, preprint) finds reusing past samples in PPO improves sample efficiency/final performance only in some regimes; stale/old-policy advantages add a penalty growing with window; benefits scenario-dependent. This is about *more* reuse than PPO's on-policy epochs; it cautions that reuse is not a free speed lever and that our 2→1 goes against a generally helpful direction.
- **Domain judgment for discrete-action Rocket League:** unlike vanilla A2C, 1 epoch here still performs 51–57 Adam updates per update on 32k-row minibatches (51 with pool+Nexto+QM, 57 pool-only, 64 full batch), so every fresh sample still gets one gradient step and clipping still operates within the epoch (later minibatches are slightly off-policy from the behaviour policy). It is not "no reuse" but half the gradient steps per env step. Expect some loss in per-env-step sample efficiency; whether wall-clock time-to-Elo improves depends on whether that loss is <~35–45% (raw 1.31× epoch-only, ~1.5–1.9× with other cuts). **Do not assume lr↑ compensates**; the stage-gated LR schedule (`start_lr=2e-4` → `1e-4` at `touches_per_min≥40` → `8e-5` at `win_rate_vs_nexto≥0.15`, patience 3 evals) must be retuned/checked.

### 3.2 Critic width and sharing — **256×2 separate: Medium-High risk but plausible; 256×1 or shared: High/Very High**

- **What Matters**: separate value/policy networks lead to better performance on 4/5 environments; *"for the value function there seems to be no downside in using wider networks"*, and on some tasks a value net wider than the policy is best (e.g., HalfCheetah policy 16–32 vs value 256). Two hidden layers work well for both.
- **37 Implementation Details**: separate networks clearly outperform shared on simple environments, probably because of competing policy/value objectives; shared-network speed advantage comes at quality risk. **PPG (Cobbe et al. 2021, arXiv:2009.04416)** explicitly frames the trade-off: separate nets avoid interference, shared nets share features; it uses phased optimization + feature distillation to recover both, not a free sharing win.
- Applied: critic 384×2 is 66.5% of forward math, so going to 256×2 (−52% critic MACs, −35% total) is the single biggest quality-plausible cut. 256 wide ×2 blocks is still a substantial value net and is *not* obviously under-capacity versus 384; but this specific Rocket League task has dense shaped rewards, return normalization, behavior-gated stages, and the repo deliberately upgraded to a separate 384×2 critic at commit `ee3ceb7` "for value stability." **No matched-quality evidence exists for 256×2 here.** Treat as a cheap CLI A/B: if value explained variance / return correlation and Elo hold, keep; otherwise revert.
- 256×1 or shared encoder: removes capacity and/or invites gradient interference; the old pre-15:05 425,531-param shared 256×1 net ran **1.05M/s** but was only run ~3 h, before return norm/pool/behavior gates; there is **no evidence it learned as well**. Do not treat its throughput as accuracy evidence.

### 3.3 Actor width / blocks — **Medium to Medium-High risk; low compute leverage**

- **What Matters**: optimal policy width depends on task complexity; *too low or too high can cause significant performance drop*; two hidden layers work well for policy; small final-layer init is important (ours uses orthogonal gain 0.01 on the actor head — keep).
- Actor 192×2 (params 267k vs 425k) seems a moderate cut; actor 128×2 (≈183k params?) is more aggressive; actor block count 2→1 removes one residual block (~31% of actor MACs, ~10% of total fwd) and risks underfitting policy refinement, though encoder+fuse+one block+head still gives a 4-layer MLP. Because actor is only 33.5% of math, even aggressive actor cuts yield little e2e alone (1.07–1.13×). Actor is the **entire deployed policy** at test time; shrinking it directly caps test-time behaviour and cannot be hidden by a bigger critic or test-time tricks (unless distillation/ensembling is added, which costs inference).
- **Pad encoder 96→64/48**: low risk (96→64 modestly reduces pad-context width) but saves only ~1.3–1.7% of total MACs; not worth an A/B cycle; keep 96 unless bundling with larger cuts for marginal gain.

### 3.4 Distillation / pretrained teacher; ECA; low-rank; precision

- **Policy distillation (Rusu et al. 2016, arXiv:1511.06295)**: can train a much smaller network to expert-level Atari performance from a teacher's soft Q/logits. **Kickstarting (Schmitt et al. 2018, arXiv:1803.03835)** uses previously trained teacher agents + policy distillation/population-based training; on DMLab-30 multi-task, a kickstarted agent matched from-scratch performance in *almost 10× fewer steps* and surpassed teacher by 42% in the multi-teacher setting. **Implication:** distillation is the most credible route to recover accuracy lost by shrinking the actor or to cut env steps, **but**: (a) it needs a strong teacher already (from-scratch training has none; a D3 checkpoint or Nexto could be used but Nexto is a different action head/interface, and cloning current D3 caps at current D3); (b) teacher forward adds compute (actor-only 0.841 MFLOPs/sample; once per fresh rollout sample it is ~4.8% of baseline per-sample math; every PPO epoch ~5–11% of PPO math), though inference-mode/no-grad is cheap; (c) evidence is Atari/DMLab/continuous control, not Rocket League 1v1; (d) RL after distillation can surpass teacher but is not guaranteed. **Risk: Medium; direct speedup: ×0.9–1.0 standalone (it costs compute); may enable extra 1.2–1.5× actor shrink / epoch quality recovery only if A/B shows it.**
- **ECA (Efficient Channel Attention, Wang et al. 2020, arXiv:1910.03151, taken as the 1D-conv channel-attention module):** adds a few parameters/ops (80 params, 4.7e-4 GFLOPs on ResNet50) to improve CNN accuracy; it is **not a compression method** and does not remove dense-layer FLOPs. On this MLP actor-critic it would add compute; no RL evidence. **Direct speedup 1.0×; not a lever** (at best a speculative accuracy-recovery add-on for narrowed nets; do not count it).
- **Low-rank factorization:** splitting square `w×w` Linear into `U(w×r)·V(r×w)` reduces that layer's MACs/params to ratio `2r/w`; only `r<w/2` saves anything, and `r=w/4` halves layers' MACs. Dense residual blocks are 67.9% of baseline fwd MACs (actor blocks 262k + critic blocks 590k of 1,254k), so rank `w/4` on all blocks is at most ~1.5× total FLOP reduction (and less traffic reduction because residual-stream activations/LN remain full width), plus two sequential small GEMMs where the wide layer was already memory/launch-bound. No RL accuracy evidence for this net; rank truncation can hurt precision of value/logits. **Upper-bound compute factor ~1.5× FLOPs; realistic e2e maybe 1.1–1.25×; risk High; not recommended as a 5× lever.**
- **int8/fp8:** owned by the precision agent; not counted here. Context only: L4 has FP8 Tensor Cores (~2× BF16 peak) but this workload achieves ~7–14 TFLOPS vs 121 BF16 peak and is memory/latency-bound; peak FP8 alone cannot translate to 2×, and fewer bits could help traffic/occupancy modestly. T4/A100 have no FP8 tensor path (T4 needs fp16 AMP first); INT8 training is research-grade and risky for PPO ratios/value targets. Placeholder in stack table is illustrative only; replace with precision agent's numbers.

### 3.5 What counts as "accuracy isn't hindered a lot" / test-time behaviour

Operationalize as end-to-end policy quality, not logit closeness:
1. **Matched env steps** (same agent-steps/update = 2.097M, so update index = steps): paired run from the same checkpoint/seed(s) on the same reward config for ≥600 updates (~1.26B agent-steps); candidate must track baseline: Elo vs Nexto/pool within **≤15–20 Elo** (95% CI; early Elo moves ~1 pt/eval), `win_rate_vs_nexto` within **≤2 pp absolute**, `goals_for_vs_nexto/min` no worse than −10%, `goals_against/min` no worse than +10%, behaviour gates open no later than baseline (within one 25-update eval) and `value_explained_variance` (add metric on valid rows) not collapsed relative to baseline. Reject if matched-step Elo deficit >25–30, win rate >4–5 pp worse, or entropy/KL/value loss diverge.
2. **Matched wall-clock:** at the wall time baseline needs to reach a target Elo/win-rate milestone, the candidate (running S× faster) must meet or exceed that quality. Accept a change only if **time-to-quality improves by ≥30%** (effective ≥1.4×) for the 2× class, or ≥50% for aggressive stacks; equivalently sample-efficiency loss must be smaller than raw speedup. A raw 1.3× epochs=1 gain is wiped out by >~23% more env steps needed.
3. **Test-time/deployment:** export final actor (critic discarded at inference); evaluate deterministic/low-noise Elo, goals vs Nexto/QM, action-distribution health. Smaller actor directly changes deployed behaviour; critic cuts don't affect test-time latency but affect learned advantages. For distillation, require student-teacher action agreement/KL on held-out states plus Elo vs Nexto/teacher, and continued-RL improvement.
4. **Optimization health:** log `approx_kl`, clip fraction, entropy, value loss, explained variance, grad norms; ensure KL/clip not collapsing (epochs=1 may under-use clip) and entropy not collapsing with 90 discrete actions.
5. **Noise control:** ≥2–3 seeds or paired resume from a common checkpoint; fixed held-out eval seeds/opponent snapshots; report both train-time e2e and full wall including eval/checkpoint overhead (eval currently outside timers and can dominate real wall).

---

## 4. Algorithmic throughput tricks: safe vs risky, with estimated factor

| Trick | Est. effect on speed | Learning risk / verdict | Evidence |
|---|---|---|---|
| **Larger minibatch (32k→65k/131k)**, lr retuned | PPO time −1–4% only (optimizer/clip/launch overhead); FLOPs unchanged. 131k currently drops 6.3% tail unless loop fixed. | **Medium** (fewer Adam steps per epoch; batch–lr interaction). Not a 5× lever. What Matters: increasing batch size did not hurt sample complexity in its tested range, but interactions mean retune. McCandlish et al. 2018 (arXiv:1812.06162): noise scale limits useful batch, diminishing returns. | Safe-ish only after loop fix; +1–2.5% e2e. |
| **Larger N/T (`--high-vram` T=64, N=64k/131k)** | Throughput ~1.00× (samples and work scale together); only ~0–5% fixed-overhead savings (more on A100). | **Medium**: longer T fine, larger N shortens experience chunks per env (What Matters) and changes GAE; T=16 shorter horizon likely hurts. | Not a compute cut. |
| **LR retuning for 1 epoch / smaller nets** | 0% direct speed; could recover quality lost to epochs=1/shrink. | **Medium**, conditional. Test around stage schedule (2e-4/1e-4/8e-5); don't blindly raise. | Do only as part of A/B. |
| **Async rollout/PPO overlap with V-trace/IS correction** | Scheduling factor: +17–41% post-trim on L4 (ppo-algo), ideal ≤2×; NOT compute reduction. | **Medium-High**: corrected async can preserve sample efficiency (IMPALA arXiv:1802.01561; Sample Factory arXiv:2006.11751 — *"without sacrificing sample efficiency"*; AReaL arXiv:2505.24298 reports up to 2.77× async speedup with staleness-enhanced PPO, LLM domain). Uncorrected staleness hurts; must add V-trace/ratio correction, trust-region monitoring; L4 72W contention lowers η. | Safe only with correction and A/B; gives +0.2–0.6× e2e. |
| **Off-policy / replay sample reuse beyond current PPO** | Lowers printed fresh-sample steps/s (adds PPO compute per fresh sample); not a throughput gain. | **High**: wPPO 2026 finds benefit only in some regimes, stale-advantage penalty grows with window; needs importance/balance-heuristic correction and tuning. Avoid for speed. | Reject. |
| **GAE recompute per epoch** | ~0% speed (costs <0.5–1%). | **Low risk, slight quality upside** (What Matters found per-pass advantage recompute best). With E=1 no effect. | Keep if epochs≥2; not speed lever. |
| **Action repeat / decide every 2nd decision step** | Potentially up to ~1.3–1.5× e2e (halves policy forwards & PPO transitions per real second; physics still simulates) but changes MDP/control rate 15→7.5Hz, doubles reaction latency, halves decision-horizon for aerial/dribble/flip recovery. | **High risk; not recommended.** What Matters found frame skip improves 2/5 continuous envs; Atari frame-skip works because emulator cheap/frame-based; no Rocket League evidence and precision mechanics likely suffer. Printed "agent-steps/s" would also inflate artificially if held action counted per tick. | Reject for quality-first target. |
| **Episode truncation/time-limit shortening, curriculum changes** | ~0% compute savings (resets/physics unchanged; shortening T hurts credit assignment); could speed *apparent* learning via easier stages only. | **Medium-High** (time-limit bootstrapping correctness important; Pardo et al. 2018 arXiv:1712.00378). Keep exact terminal-obs bootstrapping. | Not a speed lever. |
| **Opponent mix: fewer Nexto/QM/pool snapshots** | Saves opponent forwards/rollout waste (Nexto/QM/pool estimated 5–25% of rollout depending flags), but increases valid learner samples → PPO time rises (pool 0→0.2 cuts PPO work 11%). Net e2e modest, config-dependent; FLOPs/row unchanged. | **Medium-High** for robustness/self-play quality; opponents deliberately added. | Not a compute cut; keep mix for quality; optimize/pack/compile opponents instead (Stage 1). |
| **Train only one seat (orange always opponent/snapshot)** | Halves learner rows/PPO work (if valid fraction 100%→50%, PPO ×~0.5–0.625; rollout learner forward halves) → rough e2e ~1.3–1.5×, mostly from dropping half the gradient data. | **High**: halves independent training transitions per arena-step and removes symmetric self-play; needs more updates for same learning, likely sample-efficiency loss. Architecture is already seat-equivariant, so no capacity gain. | High risk, not recommended. |
| **Precision (FP16 T4, FP8 L4, INT8)** | T4 FP16 AMP is the one precision change with large relative gain (central ~+90–112% on T4; mandatory); L4/A100 already BF16, FP8/INT8 gains speculative (~1.1–1.35× L4 at best). | FP16 Medium numerics; FP8/INT8 Medium-High. Owned by precision agent. | Not counted in compute-only; see precision report. |
| **Activation checkpointing/fusion, compiled graphs, fixed graph boundary** | Memory-only or systems; checkpointing adds compute (bad for speed); correct graph/fusion gives ~5–15% e2e. | Low-Med. | Systems report; not a 2×+ cut. |

---

## 5. Direct answers to the lead's questions

1. **Compute contributions and combinations:** see §1.1 and §2. Actor 33.5% / critic 66.5% of forward MACs; critic 66.4% of parameters. Epochs 2→1 = 1.75× fewer FLOPs, 1.31× e2e. Critic 256×2 = 1.53× FLOPs, 1.18× e2e; critic 256×1 = 1.83× FLOPs, 1.27× e2e; 256×1 shared old net = 2.98× FLOPs, 1.42× e2e. Actor 192×2 = 1.15× FLOPs/1.07× e2e; actor 128×2 = 1.29×/1.13×; actor blocks 2→1 = 1.12×/1.06×; pad 96→64/48 = ≤1.04× FLOPs/~1.01× e2e. Stacked E1+C256×2+A192×2+p64 = 3.48× FLOPs but only **1.59× compute-only e2e, 2.02× with Stage1 systems, 2.43× with overlap**. Memory numbers in tables; VRAM never binding.
2. **Learning-quality evidence:** §3. Multiple PPO epochs appear important for sample complexity (What Matters), official Atari PPO uses 4; CAPO shows extra epochs' signal saturates and waste grows, supporting 2→1 as a reasonable but non-free trade. Wider/separate value nets generally help; 256×2 separate is plausible, 256×1/shared risky. Actor cuts have low compute leverage; smaller policy widths can hurt depending on task. Distillation/kickstarting is the only literature-backed way to recover small-net accuracy or cut env steps (~10× fewer steps in DMLab-30 with multi-task kickstarting/teacher; smaller expert-level Atari nets via policy distillation), but needs a strong teacher and adds inference compute; not a from-scratch speedup. ECA is not compression; low-rank max ~1.5× FLOPs with high risk and less e2e; precision owned by another agent. Gate on matched-step and matched-wall-time Elo/goals vs Nexto as specified, plus test-time actor eval.
3. **Algorithmic tricks:** safe/quality-preserving: Stage 1 rollout waste fixes (exact math), corrected async overlap (quality-conditional), keeping GAE/PPO details, skips of unused rows. Risky/not recommended for speed: epochs/architecture aside, action repeat (High), shortened horizons/truncation (Medium-High), shrinking opponents/one-seat training (High), replay/sample reuse beyond 2 epochs (High), larger minibatch as a compute cut (only 1–4%), GAE recompute (quality upside only). The **compute-only factor from quality-gated cuts is ≈1.3–1.9× e2e (1.2–2.5× in FLOPs at the conservative end; up to ~3.5× FLOPs/≈1.6× e2e for the recommended stack; aggressive 4.4× FLOPs/≈1.7× e2e).** Adding Stage1 systems + overlap + systems/precision at best yields **≈2.4–2.9× e2e on L4 (~1.2–1.5M/s)** in this model, with uncertainty up to ~3.2–3.6× for the extreme/skeleton nets and ~3.9× in the optimistic zero-model-cost corner; that is the max total factor from the evidenced stack. It is not 5×, and far from 7–10×.
4. **Honest verdict:**
   - **3–5× compute (FLOPs) reduction while learning can still work: yes, conditionally.** E=1 + critic 256×2 + actor 192×2 (+pad 64) gives 3.5× FLOP reduction and is the best risk-adjusted candidate; E=1 + critic 256×2 + actor 128×2 gives 4.4×; both rely on Medium/Medium-High-risk assumptions and must pass paired A/B. On L4 their e2e gain is only ~1.6–1.7× compute-only, ~2.0–2.2× with Stage 1, ~2.4–2.6× with overlap.
   - **5× e2e (2.55M/s, 0.82s) from quality-acceptable cuts alone: no.** Needs either (a) far more rollout systems progress than Stage 1 estimates (closing the 3–5× rollout overhead gap; unproven), (b) T4 fp16 relative-to-slow-baseline case possibly approaching ~4–5×, not L4, or (c) stronger approximations that change the learning problem (extreme tiny nets/action repeat/one-seat) with likely quality regression.
   - **7× / 9× / 10× e2e: no** — outside every evidenced compute/systems/overlap stack and outside the documented "all avoidable overhead removed" roof for the current net; only an extreme skeleton net (5–28× FLOP cut) plus major additional rollout-overhead elimination could approach ~3–4×, and such nets are untested and almost certainly weaker. If the user needs 5–10×, the honest answer is that it is only possible by accepting significant learning regression or redefining throughput (e.g., counting action-repeat ticks as agent-steps), not by "reasonable numerical error" or free algorithmic cuts.

---

## 6. Recommended A/B sequence (cheap → informative)

1. **Instrument first:** log value explained variance, clip fraction, entropy, per-phase times (rollout forward vs terminal vs opponents vs env; PPO fwd/bwd vs overhead) on current default; update `tools/profile_train.py`.
2. **A/B-1 (CLI only): epochs 2→1.** Paired 300–600 updates from same checkpoint/seed(s), evaluate every 25 on fixed held-out Nexto/pool/baseline snapshots; inspect EV/KL/entropy. If matched-step Elo deficit >20–25 or win-rate loss >2 pp and not recovering by 600, reject or try lr +20–30% / E=1 with smaller T? (note T smaller not free).
3. **A/B-2: critic 256×2** separately and on top of A/B-1; then **A/B-3: actor 192×2** (or 128×2) if 1–2 pass. Keep pad 96 (pad 48 only bundled if needed).
4. Only after those pass, implement Stage 1 rollout fixes (C12/C11/C13/C10) with parity tests; then corrected async overlap; then precision agent's best safe precision change.
5. Report for each accepted config: measured throughput (train-only and full wall), matched-step Elo/win-rate/goals, matched-time time-to-target, final bot Elo, and FLOP ratio; this becomes the evidence table replacing these estimates.

---

## 7. References (all fetched/verified via web_fetch unless marked MEASURED in repo)

1. Andrychowicz et al., *What Matters In On-Policy Reinforcement Learning? A Large-Scale Empirical Study*, arXiv:2006.05990, 2020. https://arxiv.org/abs/2006.05990 (HTML https://arxiv.org/html/2006.05990v1)
2. Engstrom et al., *Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO*, ICLR 2020, arXiv:2005.12729. https://arxiv.org/abs/2005.12729
3. Huang, Dossa, Raffin, Kanervisto, Wang, *The 37 Implementation Details of Proximal Policy Optimization*, ICLR Blog Track 2022. https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/
4. Su (Mustafaoglu) et al., *Optimize Wider, Not Deeper: Consensus Aggregation for Policy Optimization* (CAPO), arXiv:2603.12596, Mar 2026 (preprint). https://arxiv.org/abs/2603.12596
5. Montenegro et al., *Reusing Past Samples in Proximal Policy Optimization: When and How Does It Help?*, arXiv:2610.01399, Oct 2026 (preprint). https://arxiv.org/abs/2610.01399
6. Schulman et al., *Proximal Policy Optimization Algorithms*, arXiv:1707.06347, 2017. https://arxiv.org/abs/1707.06347
7. Petrenko et al., *Sample Factory: Egocentric 3D Control from Pixels at 100000 FPS with Asynchronous Reinforcement Learning*, ICML 2020, arXiv:2006.11751. https://arxiv.org/abs/2006.11751
8. Espeholt et al., *IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures*, ICML 2018, arXiv:1802.01561. https://arxiv.org/abs/1802.01561
9. Rusu et al., *Policy Distillation*, arXiv:1511.06295, 2016. https://arxiv.org/abs/1511.06295
10. Schmitt et al., *Kickstarting Deep Reinforcement Learning*, arXiv:1803.03835, 2018. https://arxiv.org/abs/1803.03835
11. Cobbe et al., *Phasic Policy Gradient*, arXiv:2009.04416, 2020. https://arxiv.org/abs/2009.04416
12. Wang et al., *ECA-Net: Efficient Channel Attention for Deep Convolutional Neural Networks*, CVPR 2020, arXiv:1910.03151. https://arxiv.org/abs/1910.03151
13. McCandlish et al., *An Empirical Model of Large-Batch Training*, arXiv:1812.06162, 2018. https://arxiv.org/abs/1812.06162
14. Fu et al., *AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning*, arXiv:2505.24298 (2025/2026). https://arxiv.org/abs/2505.24298
15. Pardo et al., *Time Limits in Reinforcement Learning*, ICML 2018, arXiv:1712.00378. https://arxiv.org/abs/1712.00378
16. Repo evidence (MEASURED): `docs/research/metrics-and-experiments.md` (FLOP counts via FlopCounterMode 35.95 TF, saved activation bytes 22,308 B/sample bf16, L4 baseline numbers); `docs/research/trainer-profile.md`; `docs/research/ppo-algo.md`; commit `f4ab569` comment (0.63 vs 1.05M/s e2e with cudagraphs on/off, old 425,531-param net); commit messages `aa5987b` (256×1 net, 08:49), `ee3ceb7` (separate 384×2 critic, 15:05).

## 8. Caveats

- All e2e factors are model estimates from one measured L4 point (U335, 0.51M/s fresh); settled baseline is ~0.48M/s. Real per-phase times and achieved memory bandwidth must be measured; if rollout's learner-forward share `s_R` is higher than 0.20 (e.g., 0.30) or PPO fixed share lower, compute cuts help somewhat more; if rollout is more host/launch-bound (s_R=0.12), less. The qualitative verdict (5–10× unreachable) holds across the full sensitivity ranges.
- T4/A100 numbers are rough phase-share models only; T4 currently runs fp32/emulated-bf16 and needs FP16 AMP (precision agent); A100 is overhead-bound so relative gains are smaller.
- 2026 preprints (CAPO, wPPO) are recent/non-peer-reviewed and tested on continuous control; directional evidence only. No literature or repo experiment directly measures learning quality for smaller StrikerNet variants on Rocket League 1v1; the A/B gates are mandatory.
- Precision gains are not included; illustrative placeholder only. Do not quote the placeholder as a prediction.
