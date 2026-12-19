# PPO algorithm / statistical-efficiency levers for `train_d3_1v1.py`

Scope: read-only audit of `E:\rl-bot\unlabeled\tools\train_d3_1v1.py`
(`collect_rollout_fast`, `ppo_update_fast`, `ppo_minibatch_loss`,
`RolloutStorage.exclude_orange`), `python/rl_arch.py` (`StrikerNet`),
`python/rl_trainer.py` (`compute_gae`), `python/train_tools.py`
(`ReturnNormalizer`, `OpponentPool`), `python/nexto_opponent.py`,
`python/qm_opponent.py`, `python/d3_dribble_profile.py`, `configs/rewards_d3.toml`.
Target hardware: Colab **L4** (primary, measured baseline) plus **T4** and **A100**.
Every predicted % below is an **ESTIMATE** unless marked MEASURED; it is derived
from a phase model that is calibrated on L4 and roofline-scaled for T4/A100, not
from per-GPU timing runs. The single most important recommendation is to profile
first: the existing `tools/profile_train.py` / `profile_rollout.py` do **not**
match the current trainer (no separate critic, no opponents, no reward stack or
normalizer, `n_blocks=1`, unpacked `kv`), so their numbers cannot be reused.

---

## 0. Bottom line (overlap-aware)

* MEASURED baseline from the user's logs (L4): rollout 1.05M agent-steps/s, e2e
  0.51M/s. Per update at defaults: `batch_steps = T*N*2 = 32*32768*2 =
  2,097,152`; total wall = 2.097M/0.51M = **4.11 s**; rollout window =
  2.097M/1.05M = **2.00 s (48.6%)**; PPO = **2.11 s (51.4%)**.
* Contrary to the briefing's "128 fwd+bwd steps over 2.097M samples": with the
  default `--pool-frac 0.2` the snapshot pool already excludes 6,554 orange rows
  per step, so `valid_idx` has **58,982 of 65,536 rows (90%)**; valid samples =
  1,887,424; one epoch = 57 full minibatches of 32,768 (range loop drops 1.0%),
  so **114 optimizer steps/update**, ~1.98 passes/valid sample. With
  `--nexto --qm` at defaults (0.1/0.1/0.2) valid = **52,428 rows (80%)**,
  1,677,696 samples, **102 optimizer steps/update**. 128 steps only happens if
  `--pool-frac 0` (no opponents). This matters because epoch/minibatch savings
  scale with these actual step counts, not 128.
* PPO time is dominated by per-sample forward+backward math, **not** by optimizer
  iterations, casts, GAE, clipping, stats or normalizer. Halving epochs (2→1)
  halves that work and gives the largest single algorithmic win: **+35% e2e L4,
  +47% T4, +22% A100**. Enlarging minibatch alone is worth only **~1–2.5% e2e**
  because it leaves all fwd+bwd FLOPs unchanged.
* Critic capacity is the next largest lever: the separate 384-wide, 2-block critic
  is **66.5% of per-row FLOPs and 66.4% of parameters**. Dropping it to 256×2 or
  256×1 saves ~29%/38% of PPO time and ~3–10% of rollout time (all learner
  forwards include the critic), but literature says wider value networks are
  usually *helpful*, so this is a medium/high learning-risk A/B, not a free lunch.
* Rollout has three concrete, quality-preserving wastes bigger than all the PPO
  micro-optimizations combined: (a) `model.value()` runs the full actor+critic on
  **all 65,536 rows** whenever *any* arena truncates, plus a host sync every
  step; (b) `SnapshotActor.act()` runs the raw StrikerNet **eager, uncompiled,
  with unpacked kv and the actor+critic+Gumbel** on the pool rows; (c) the learner
  forward and storage include orange rows of Nexto/QM/snapshot arenas whose
  outputs are overwritten/unused (~20% of rows, 10% if pool-only). Together these
  can plausibly cut rollout 20–35% at no learning cost, with the biggest e2e
  leverage on A100 (rollout-heavy) and least on T4 (PPO-heavy).
* Cumulative same-update plan (rollout −20..38%, epochs 2→1, critic 256×2):
  **L4 1.55–2.14×, T4 1.64–2.32×, A100 1.45–1.95×**. Adding asynchronous overlap
  of rollout and PPO (double-buffered, one-update policy lag, ideally with
  V-trace-like correction) is what guarantees **≥2× on L4 and A100**:
  adding overlap to the base plan gives **L4 ~2.14–2.42×, T4 ~2.4×, A100
  ~1.86–2.0×**; with the aggressive rollout cuts A100 reaches ≥2.1×. Do not rely
  on epochs/minibatch tuning alone.

---

## 1. What the code actually computes (analytic cost model)

### 1.1 StrikerNet cost per row (exact parameter/MAC count from `rl_arch.py`)

Architecture in use: `d_model=256, d_pad=96, n_blocks=2, critic_d_model=384,
critic_blocks=2, action_dim=90` (`parse_args` lines 580–584; `StrikerNet` init
lines 168–233). Linear layers only; MACs counted per row (multiply-add = 2
FLOPs); LayerNorm/SiLU/softmax are elementwise and counted separately below.

| Branch | Layers | Params | MACs / row | FLOPs fwd / row |
|---|---|---:|---:|---:|
| Actor | core 112→256; pad 170→96; fuse 352→256; 2 res blocks (4×256²); head 256→90; LNs | 424,762 | 420,288 | 0.841 MFLOPs |
| Critic | core 112→384; pad 170→96; fuse 480→384; 2 res blocks (4×384²); head 384→1; LNs | 840,289 | 833,856 | 1.668 MFLOPs |
| **Total** | | **1,265,051** | **1,254,144** | **2.508 MFLOPs** |

Forward+backward is ~3× forward FLOPs (dW and dX matmuls) = **7.52 MFLOPs per
row per pass**. Actor is 33.5% of MACs; critic is 66.5%. Critic params = 66.4%.

### 1.2 Per-update FLOPs at defaults (`N=32768, T=32, epochs=2, mb=32768`)

| Item | Rows × passes | TFLOPs | Notes |
|---|---:|---:|---|
| Rollout learner `act_and_value` (all 2N rows ×T) | 2.097M ×1 fwd | 5.26 | computed for both seats even where orange is overwritten |
| Rollout final bootstrap `model.value` | 65,536 ×1 fwd | 0.16 | `collect_rollout_fast` lines 306–308 |
| Rollout terminal `model.value` when any truncation | up to 2.097M ×1 fwd | **0–5.26** | full actor+critic forward, every step with ≥1 truncated arena; plus GPU→CPU sync (lines 299–302) |
| Snapshot opponent forward (pool 6,554 rows ×32) | 209,728 fwd | 0.53 (compiled equivalent) | currently eager, uncompiled, unpacked kv, actor+critic+Gumbel: effective cost is several× this |
| Nexto (3,277 rows) + QM (3,277 rows) per step | 209,728 fwd-equivalents | unknown | external models, quantify by phase timers |
| PPO fwd+bwd, pool-only valid 1.887M ×2 epochs | 3.775M ×3 fwd-eq | **28.4** | 114 steps |
| PPO fwd+bwd, all opponents valid 1.678M ×2 epochs | 3.355M ×3 fwd-eq | **25.3** | 102 steps |

MEASURED L4 PPO time 2.11 s for ~25–28 TFLOPs implies an effective end-to-end
**~12–13 TFLOPs/s** for the whole compiled PPO pass (GEMMs + LayerNorm/SiLU +
90-class log-softmax/entropy + gather/cast + AdamW/clip). That is ~10–15% of
L4's dense bf16 tensor peak (~121 TFLOPS at 72 W; vendor spec), plausible for
width-256/384 MLPs at a 72 W cap. The important consequence: PPO cost is almost
strictly proportional to `valid_samples × epochs × per-row FLOPs`; optimizer step
count is a minor additive term (Section 3).

### 1.3 Per-GPU phase-share assumptions (ESTIMATE)

| GPU (vendor specs) | Measured/est. phase split | Assumptions behind the estimate |
|---|---|---|
| **L4** — AD104, 58 SMs, 24 GB GDDR6, 300 GB/s, 72 W, FP32 30.3 TFLOPS, BF16 tensor ~121 TFLOPS dense (242 sparse) | **PPO 51.4%, rollout 48.6% (MEASURED ratio)** | from logs 1.05M/s rollout vs 0.51M/s e2e |
| **T4** — Turing, 40 SMs, 16 GB GDDR6, 320 GB/s, 70 W, FP32 8.1 TFLOPS, FP16 tensor 65 TFLOPS, no BF16/TF32 | **PPO 60–68% (central 64%), rollout 32–40%** | `torch.cuda.is_bf16_supported()` is False on SM75 → `amp_dtype=None` → **fp32 fallback** in rollout and PPO (`main` lines 635–637; autocast disabled lines 267, 300, 306). PPO compute 2.2–3.2× slower than L4; rollout kernels/forwards 1.35–2.0× slower. |
| **A100** — Ampere, 108 SMs, 40/80 GB HBM2, 1.55–2.0 TB/s, 250–400 W, FP32 19.5 TFLOPS, BF16 tensor 156 TFLOPS dense (312 sparse) | **PPO 30–42% (central 36%), rollout 58–70%** | bf16 GEMMs 2.5–3× faster than L4, bandwidth 5–6.5× higher, so PPO and memory passes shrink; rollout retains a Python/host-sync/per-step-launch floor (`for t in range(32)` with opponent calls and `bool(out.truncated.any())`). Estimate rollout only 1.2–1.7× faster than L4. |

Gain formula used for every candidate: with `p` = PPO share, `r = 1-p`, `s_pp`
= fraction of PPO time removed, `s_roll` = fraction of rollout time removed,
`new_time = r(1-s_roll) + p(1-s_pp)`, `e2e gain = 1/new_time - 1`. Effects are
normalized to each GPU's baseline, so the same fractional speedup of PPO yields
a larger e2e % on T4 and a smaller one on A100; rollout savings do the reverse.

---

## 2. Audit: where compute is wasted, ranked by real impact

| Rank | Finding (code location) | Direct cost | Verdict |
|---|---|---|---|
| 1 | **Terminal-value path**: `collect_rollout_fast` lines 298–302 does `if env.collect_final_obs and bool(out.truncated.any())` then `model.value(_seat_obs(env.terminal_obs))`. `bool(any())` is a GPU→CPU sync **every rollout step** (contradicts docstring "zero host syncs"), stalling overlap; if any of 32,768 arenas truncated that step, StrikerNet.value→forward_all runs the **full actor and critic** on all 65,536 rows, though only truncated rows need `V(terminal_obs)`. `model.value` (`rl_arch.py` 339–341) calls `forward_all`, so actor blocks+head are computed and discarded. | Extra learner forward equal to 0–100% of the policy forward's FLOPs (up to 5.26 TFLOPs/update) on most steps once truncations are frequent (225-step no-touch rule at 32k arenas); plus 32 serializing syncs. ESTIMATE 8–20% of rollout (central ~13%). | **Fix first**; quality-preserving if exact truncated rows keep `V(terminal_obs)`. See C12. |
| 2 | **Snapshot opponent eager forward**: `SnapshotActor.act` (lines 140–143) calls raw `self.model.act_and_value({"q": q.float(), "kv": kv.float()})` under autocast; not `torch.compile`, not `pack_kv` (full 37×24 kv → `_features` recomputes packing each step), returns actor+critic+Gumbel (values/logp discarded), and is called on `n_pool=6,554` rows every step (`opponents` lines 830–835; `act` call lines 271–275). If pool empty it uses the live raw model the same way. | Analytic compiled-equivalent FLOPs 0.53 TFLOPs/update; eager unfused overhead plausibly 5–20× → ESTIMATE 0.17–0.53 s/update (8–25% of rollout; central ~12%). | **Fix**: dedicated compiled `act_only` (actor logits only, packed kv, same RNG semantics). See C11. |
| 3 | **PPO per-sample fwd+bwd**: 2 epochs over all valid samples (`ppo_update_fast` 356–372), each sample ~7.52 MFLOPs; 25–28 TFLOPs/update. | 2.11 s/update on L4 (~51%). Epochs=1 cuts ~50% of PPO. | **Largest algorithmic lever** (C1). Critic FLOPs are 2/3 of it (C3/C4). |
| 4 | **Excluded orange rows still processed**: `collect_rollout_fast` 261–281 forwards learner `act_and_value` on all 2N rows; for opponents' orange seats the action is overwritten (lines 270–275) and values/logp are never trained (`valid_idx`, `exclude_orange` 182–191). They are copied to `buf.q/kvp/actions/logp/values/next_values` (lines 262–263, 279–281), packed (`pack_kv` fp32 alloc every step, 262–263), and included in GAE (line 329) and `ReturnNormalizer._update` (train_tools.py 94–105). | 20% of learner rollout forward rows wasted (10% if pool-only, 0% if `--pool-frac 0`); ~0.23 GB of 1.15 GB fp16 obs buffer unused; copy traffic saving ~0.8 ms/update (<0.05%). Normalizer stats slightly polluted by excluded seats (quality, tiny). | Skip learner forward rows and store only valid rows (C10); do not expect >2% e2e. |
| 5 | **Opponent forwards Nexto/QM**: Nexto `logits` (nexto_opponent.py 56–61) allocates a zero mask [M,37] and casts q/kv to float every call; QM `act_obs` (qm_opponent.py 196–200) runs `vmap(OnnxTorch graph)` on the slice plus many table ops and an argmin against 624 controls (broadcast [M,624,8]). | Unknown until timed; ESTIMATE 5–20% of rollout combined (likely lower than terminal-value + snapshot if those are unfixed). | Profile and optimize (C13); keep exact action parity. |
| 6 | **Critic width 384 vs actor 256**: separate critic+encoder is 66.5% of every learner forward/backward, including rollout. | Analytic −35% total FLOPs if 384→256 (2 blocks); −45% if 256→1 block or shared encoder. | Medium/high learning risk; cheap CLI A/B (C3). |
| 7 | **`policy_loss` optional work**: `evaluate_actions_and_value` computes entropy from full 90-class log-softmax (`rl_arch.py` 371–374); `ppo_minibatch_loss` also computes approx-KL and detaches 4 stats per step. | Entropy exp+mul+sum over [B,90]×102 steps: ~0.5–1.5% of PPO. Stats clone/stack tiny (<0.05%). | Not a lever (C6); keep entropy. |
| 8 | **Per-minibatch optimizer/clip/zero/gather overhead**: `.float()` gather-cast (line 224) ~35.9 MB/minibatch = ~5.5 GB total/update (~18 ms at 300 GB/s ≈ 0.4% of update); `zero_grad`+`clip_grad_norm_`+`AdamW(fused=True)`+`torch.stack(...).clone()` (lines 369–374). | ESTIMATE 0.2–0.6 ms/minibatch → 20–60 ms/update = **1–3% of PPO** (0.5–1.5% e2e). | Larger minibatch saves only this (C2). Do not remove grad clip: literature says small boost, and saving <0.5% e2e. |
| 9 | **GAE + normalizer + stats**: `compute_gae` loops T=32 Python ops on [N,2] float32 (~200 launches, 1–3 ms/update, <0.1% e2e); `ReturnNormalizer.normalize_` runs 32 float64 steps + stats on 2.1M elements (~1–2 ms/update, ~0.03–0.1% e2e; FP64 slow on L4 but volume tiny). | <0.2% e2e combined. | Not throughput levers; fix only normalizer masking for correctness. |
| 10 | **Loop boundary bug / sample loss**: `range(0, n_samples - minibatch_size + 1, minibatch_size)` (line 360) silently drops the tail (0.4% at defaults, **6.3% at mb=131072**) and crashes (`torch.stack([])`) if `n_samples < minibatch_size`. | No speed issue; at larger mb it silently reduces passes/learning. | Fix to `range(0, n_samples, minibatch_size)` and handle partial last minibatch before increasing mb (C2 precondition). |
| 11 | **CUDA graphs default off** (lines 597–600; commit f4ab569 measured 0.63 vs 1.05M/s e2e). | Measured negative on L4; graphed PPO loss re-copies buffers per replay. | Do not re-enable without fixing static replay semantics. |

**Explicitly not levers** (bounded above): `.float()` casts and `torch.where`
inside the compiled PPO region (fused, ≤~1% e2e together with gather); per-minibatch
grad clip (<0.5%); `stats.append(torch.stack(...).clone())` (<0.05%); GAE
memory traffic (<0.1%); return-normalizer update frequency (<0.1%); dropping
stored logp/values for excluded rows (VRAM only, ~0.2 GB; speed <0.05%). Full-batch
L-BFGS is irrelevant: PPO's clipping/AdamW is already first-order and the cost is
the per-sample forward/backward, which second-order methods do not remove (they
add Hessian-vector products). Trying "fewer fresh samples × more epochs" at fixed
compute lowers printed agent-steps/s because the numerator (`batch_steps`) falls
while PPO FLOPs stay constant; see Section 6.

---

## 3. Verified literature

All entries fetched/verified via `web_fetch` during this study. Claims quoted are
from the abstract/full text seen; caveats note domain transfer.

| Ref | Citation / verified source | Verified findings relevant here | Implication for this trainer |
|---|---|---|---|
| L1 | Huang, Dossa, Raffin, Kanervisto, Wang (2022), *The 37 Implementation Details of Proximal Policy Optimization*, ICLR Blog Track, https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/ | 13 core + domain details; official Atari config `nsteps=128, nminibatches=4, noptepochs=4` (4 epochs); 9 details matter; lists code-level optimizations (advantage normalization, value clipping, GAE/TD(λ), global grad clip 0.5, Adam eps 1e-5, ortho init+layer scaling, lr annealing, reward scaling); cites Andrychowicz for per-minibatch advantage normalization mattering little (C67, Fig. 35), GAE > n-step (C6), value clipping hurting (C13), entropy bonus giving no evidence of improvement in continuous control, global grad clipping giving a small boost (C68); notes shared vs separate policy/value networks can perform worse when shared. | Keep GAE, advantage normalization, reward normalization, ortho init, grad clip 0.5, eps 1e-5, separate critic. Removing "auxiliary" details for speed is high risk. Our 2 epochs is already below official Atari's 4. |
| L2 | Engstrom, Ilyas, Santurkar, Tsipras, Janoos, Rudolph, Madry (ICLR 2020), *Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO*, arXiv:2005.12729, https://arxiv.org/abs/2005.12729 | Code-level optimizations (value clipping, reward scaling, orthogonal init, Adam lr annealing, grad clipping, observation normalization, tanh) "are responsible for most of PPO's gain in cumulative reward over TRPO" and fundamentally change trust-region behavior; PPO-M (no code optimizations) 2735 vs PPO 3292 on Walker2d-v2, 2142 vs 2513 Hopper-v2, 674 vs 806 Humanoid-v2; average code-level improvement larger than algorithm change. | Quality-sensitive comparisons must hold these details fixed. Our candidates mostly keep them; changing critic architecture/epochs alters optimization dynamics, so A/B against full baseline on both reward and KL/trust-region metrics. |
| L3 | Andrychowicz et al. (2020), *What Matters In On-Policy Reinforcement Learning? A Large-Scale Empirical Study*, arXiv:2006.05990, https://arxiv.org/abs/2006.05990 | >50 choices, >250,000 agents, 5 continuous-control tasks. Verified from HTML: separate value/policy networks better on 4/5; "for the value function there seems to be no downside in using wider networks", and on some tasks wider value than policy is best (e.g. HalfCheetah 16–32 policy units vs 256 value); two hidden layers work well; last-layer init scale matters hugely for policy; many choices strongly interact (e.g. lr and minibatch size), so single-choice ablations can mislead. | Direct warning against shrinking the 384-wide critic (wider value nets help). Also says minibatch-size changes must be tuned jointly with lr/schedule and validated for sample efficiency, not assumed free. |
| L4 | Su Mustafaoglu et al. (2026), *Optimize Wider, Not Deeper: Consensus Aggregation for Policy Optimization*, arXiv:2603.12596, https://arxiv.org/abs/2603.12596 | Fisher-geometric decomposition of PPO updates into signal and waste across epochs: "signal saturates but waste grows with additional epochs"; Hopper return peaks around E=10 then collapses; waste KL grows ×11 from E=2 to E=40; compute-matched deeper PPO (K× epochs) degrades on every task; CAPO (K PPO replicates on same batch aggregated) outperforms PPO/deeper baselines by up to ×8.6 under fixed sample budgets. | Extra epochs have diminishing returns and eventually hurt; cutting 2→1 is directionally low-risk for quality-per-FLOP. Replicate ensemble (CAPO) is an alternative use of compute, not a throughput win here. |
| L5 | Song & Wu (2018), *An Empirical Analysis of Proximal Policy Optimization with Kronecker-factored Natural Gradients*, arXiv:1801.05566 (verified abstract) | Combining PPO with K-FAC can beat PPO in sample complexity/speed, but "adding more epochs is not necessarily helpful for sample efficiency." | Supports not assuming more passes = better; our extra epoch is not automatically valuable. |
| L6 | Petrenko, Huang, Kumar, Sukhatme, Koltun (ICML 2020), *Sample Factory: 100000 FPS with Asynchronous RL*, arXiv:2006.11751, https://arxiv.org/abs/2006.11751 | APPO = asynchronous PPO with double-buffered sampling, off-policy correction (PPO clipping + V-trace), immediate parameter sharing; single machine, one RTX 2080 Ti. Verified Table 1 throughput (FPS): Atari 135,893 APPO vs 68,880 rlpyt PPO (+97%); VizDoom 146,551 vs 73,544 (+99%); DMLab 42,149 vs 32,948 (+28%); reports 4× wall-time advantage over best baseline in VizDoom training; "without sacrificing sample efficiency" (comparable to SeedRL). Notes policy lag, can reduce lag with shorter T or larger minibatch, and larger batches may reduce sample efficiency; cites McCandlish et al. for noise-scale batch limits. | Strongest published evidence that overlapping acting/inference with learning on one GPU can approach ~2× e2e with correction, and that overlap can preserve sample efficiency. Our pipeline is 49/51 split, so ideal overlap = 1.96×; realistic η gives +12–41% alone. Need V-trace/IS or trust-region mitigation for 1-update staleness. |
| L7 | Espeholt et al. (2018), *IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures*, arXiv:1802.01561 | Decoupled acting and learning with V-trace off-policy correction achieves stable learning at high throughput, "without sacrificing data efficiency or resource utilisation". | Template for correcting 1-update-stale PPO rollouts; do not run stale data uncorrected. |
| L8 | Espeholt et al. (2020), *SEED RL: Scalable and Efficient Deep-RL with Accelerated Central Inference*, arXiv:1910.06591 | Centralized inference + optimized communication; SOTA on Atari-57 3× faster in wall-time; 40–80% cost reduction for considered scenarios. | More evidence that decoupling inference/acting from learning is the architectural lever at scale (TPU/accelerator setting; transfer qualitative). |
| L9 | Pardo, Tavakoli, Levdik, Kormushev (ICML 2018), *Time Limits in Reinforcement Learning*, arXiv:1712.00378 | Proper handling of time limits requires bootstrapping from the terminal observation at truncation; otherwise state aliasing/invalidated data cause instability. | Current code already implements this via `collect_final_obs=True` and terminal-obs value. Any optimization (C12) must preserve exact V(terminal_obs) for truncated rows. |
| L10 | McCandlish, Kaplan, Amodei et al. (2018), *An Empirical Model of Large-Batch Training*, arXiv:1812.06162 | Gradient noise scale predicts the largest useful batch size across supervised/RL domains; describes compute-efficiency vs time-efficiency tradeoff of increasing batch size. | Raising minibatch from 32k toward full 1.7M valid rows is in/near the diminishing-returns regime for sample efficiency; if attempted, retune lr/epochs and measure time-to-quality, not just step count. |
| L11 | Montenegro, Venturelli, Mussi, Papini, Metelli (2026), *Reusing Past Samples in Proximal Policy Optimization: When and How Does It Help?*, arXiv:2610.01399, https://arxiv.org/abs/2610.01399 | Multiple-importance-weighting reuse window (wPPO-U, wPPO-BH) improves sample efficiency/final performance only in some regimes; stale/old-policy advantages introduce an uncontrollable penalty that grows with window size; excessive reuse harmful; benefits depend on scenario. | Don't add cross-update replay expecting free speed: it raises PPO compute per fresh step (lowers printed steps/s) and needs tuning/correction; only if time-to-quality is bottleneck. |
| L12 | Queeney, Paschalidis, Cassandras (NeurIPS 2021), *Generalized Proximal Policy Optimization with Sample Reuse*, arXiv:2111.00072; Wang & Yang (2026), *ExO-PPO*, arXiv:2602.09726; Liang et al. (2021), *PTR-PPO*, arXiv:2112.03798 (verified abstracts) | Off-policy PPO variants with sample reuse/prioritized replay improve sample efficiency/stability in tested tasks, but require modified clipping/importance weights, advantage re-evaluation under current critic or tuned priorities and add computation. | Research direction for sample efficiency, not an immediate e2e-steps/s speedup; avoid in first stages. |
| L13 | Ma et al. (2026), *Freshness-Aware Prioritized Experience Replay for LLM/VLM RL*, arXiv:2604.16918 (verified abstract) | Standard PER without age decay consistently degrades performance on LLM/VLM RL; exponential age decay helps (+46% NQ Search, +367% Sokoban, +133% FrozenLake reported). | Any async/replay staleness needs explicit age/importance correction; supports caution and our V-trace/IS mitigation for C14. |
| L14 | DeepSeek-AI (2024), *DeepSeekMath* (introduces GRPO), arXiv:2402.03300 | GRPO, a PPO variant, "enhances mathematical reasoning abilities while concurrently optimizing the memory usage of PPO" by removing the critic and using group-relative advantages. | Confirms critic is a major memory/compute cost, but group sampling/verifiable rewards don't exist in dense-reward 1v1 continuous car control with GAE; no critic-free PPO for this trainer without replacing advantage estimation (high risk). |

Not found/verified: a paper titled "Secrets of RL" or "APPO" as an independent
peer-reviewed paper; APPO here is the Sample Factory algorithm. "On Reusing Old
Data in Policy Gradient" matches the sample-reuse line L11–L13 above, not a single
canonical paper.

---

## 4. Candidate changes

Notation: `s_pp` = fraction of PPO time saved, `s_roll` = fraction of rollout time
saved; e2e % columns are computed with the section-1.3 phase shares and ranges
include uncertainty in `s_pp`/`s_roll` (not statistical training noise).
Effort: Low = CLI/config; Medium = localized code; High = engine/scheduling change.

| ID | Change (specific to this code) | `s_pp` (PPO) | `s_roll` (rollout) | E2E gain **L4** | **T4** | **A100** | Learning risk & evidence | Effort | Validation |
|---|---|---|---|---|---|---|---|---|---|
| **C1** | `--epochs 2 → 1` (keep rollout T=32, N=32k, mb=32768, all else fixed). Removes 1 of 2 fwd+bwd passes over each fresh batch: PPO ~2.11→~1.03 s on L4 (fixed per-update GAE/adv-norm/hook ≈2–5% remains). | 46–52% (central 50%) | 0 | **+31 to +37%** (central +35%) | **+42 to +50%** (central +47%) | **+20 to +23%** (central +22%) | **Medium.** Halves gradient steps per env step; clipped PPO with 1 epoch is closer to A2C/REINFORCE+baseline (clip often inactive). Literature: extra epochs yield saturating signal and growing "waste" (L4; Hopper optimum E≈10 in their setup, collapse later), more epochs not necessarily better sample efficiency (L5), PPO's own design uses multiple epochs (Schulman 2017); official Atari uses 4 epochs (L1). Risk is sample-efficiency loss > speedup for time-to-quality. | **Low** (CLI only; also set `--rollout-steps`/others unchanged) | Paired 600-update runs at fixed seed(s): compare Elo vs Nexto, goals/min, win_rate_vs_pool at matched env steps AND matched wall-clock; log approx_kl, clip fraction, entropy. Target: time-to-quality −20% or better; abort/stay at 2 epochs if matched-step Elo lags >10–15% without catching up. Optionally compensate with lr +10–30% or 1.2× updates (test separately). |
| **C2** | Fix loop tail: `for start in range(0, n_samples, minibatch_size)` (line 360) and support partial last batch; then `--minibatch-size 32768 → 65536` or `131072` (epochs unchanged). Removes optimizer/clip/zero/stats/dispatch overhead only; all forward/backward sample FLOPs unchanged. | 1.5–4% (65k); 1–4% (131k) | 0 | **+0.8 to +2.1%** (65k); **+0.5 to +2.1%** (131k) | **+1.0 to +2.6%** (65k); **+0.6 to +2.6%** (131k) | **+0.5 to +1.5%** (65k); **+0.4 to +1.5%** (131k) | **Medium (at fixed lr/epochs).** Fewer optimizer steps → slower per-sample progress; larger batch/noise-scale effects (L10), lr–batch interaction (L3). Without loop fix, 131k silently drops 6.3% of each epoch (learning loss, no speed gain). | **Low** (CLI 65k is already safe; 131k needs loop fix) | Sweep mb ∈ {32k, 65k, 131k} × epochs {1,2} with lr tuned around 3e-4; compare matched-step and matched-time learning; verify optimizer step count and samples/epoch with unit test. Do NOT expect big throughput from this row; it is a quality/compute-overhead knob. |
| **C3** | Stronger critic: `--critic-d-model 384 → 256 --critic-blocks 2` (still separate encoder/trunk). FLOPs/row 1,254,144 → 817,792 MACs (−34.8%); params 1.265M → 0.827M. Also changes all rollout learner/value forwards. | 25–33% (central 29%) | 3–8% (central 5%) | **+17 to +26%** (central +21%) | **+21 to +32%** (central +26%) | **+12 to +21%** (central +16%) | **Medium-High.** Contradicts L3 finding that wider value networks help / no downside; separate wider critic was deliberately added for value accuracy (commit ee3ceb7); weaker critic → noisier advantages and returns. Policy network unchanged. | **Low** (existing CLI flag; no code change) | A/B 600 updates: vf loss, **value explained variance** (add metric on valid rows), return-correlation, Elo vs Nexto/pool at matched env steps and matched wall-clock; also check policy entropy/KL. Keep only if Elo curve within ~5% at matched steps or better at matched time. |
| **C3b** | Aggressive critic: `--critic-d-model 256 --critic-blocks 1` (or `--critic-d-model 0` shared fused encoder+separate blocks). FLOPs −45%; params ~0.69M. | 35–42% | 6–10% | **+26 to +36%** | **+33 to +44%** | **+20 to +27%** | **High.** Single-block critic or shared encoder risks value underfitting/interference; architecture comments (rl_arch.py 159–163) say split trunks were chosen so value gradients never interfere with policy. Treat as exploratory ablation only. | Low (CLI) / Medium if sharing | Same as C3 plus monitor actor gradient norms and KL; reject on any sustained Elo lag. |
| **C4** | Asymmetric second epoch: run actor policy loss on both epochs but update critic only on epoch 1 (skip critic forward/backward and value loss on epoch 2; requires `evaluate_actions_and_value`/loss flag). Keeps full critic width and 2 policy passes, cuts 1 of 2 critic passes: total FLOPs −33% (1,254+420 vs 2×1,254 thousand MACs). | 24–31% (central 28%) | 0 | **+14 to +19%** (central +17%) | **+19 to +25%** (central +22%) | **+10 to +13%** (central +11%) | **Medium-High.** Critic updated half as often; value lag biases advantages/returns; no direct published ablation for this exact scheme (engineering extrapolation from critic-cost split; L3 warns value capacity matters). Preserves policy sample reuse better than epochs=1. | **Medium-High** (conditional critic graph; compiled region changes) | Compare vf/EV and Elo vs C1 and C3; ensure no dead-value or EV collapse over 600 updates; test gradient parity on a fixed minibatch. |
| **C5** | Epoch strategy alternatives: (i) 2 epochs with smaller fresh batch (e.g. T=16) — throughput-neutral or worse for fixed flux; (ii) 1 epoch + more frequent updates (more updates for same total env steps, e.g. T=16/32) — printed e2e similar to C1; (iii) replay window/late reuse from past updates — adds PPO compute per fresh step. | varies | varies | ≤0 to negative vs C1 | same | same | (i)/(ii) trade GAE horizon/sample reuse; T=16 shorter chunks likely hurts credit assignment (L3 notes shortened chunks hurt). (iii) L11/L12/L13: reuse helps sample efficiency only in some regimes, needs IS/BH correction and tuning; printed steps/s drops (more PPO per fresh step). | Medium–High | Only pursue replay if C1/C3/C12 show time-to-quality limited by env-step sample efficiency rather than PPO compute; then compare time-to-quality, not e2e steps/s. |
| **C6** | Entropy simplification (`ent_coef=0` or omit entropy accumulation). Actor must still compute `log_softmax` for logp; only saves `exp+mul+sum` over [B,90]. | 0.5–1.5% | 0 | **+0.3 to +0.8%** | **+0.3 to +1.0%** | **+0.2 to +0.5%** | Low–Medium: L1 cites Andrychowicz finding no evidence entropy term improves continuous control, but our task is discrete action exploration in a 90-action space; entropy collapse risk on 1-epoch updates. | Low (CLI `--ent-coef 0` or code) | Monitor policy entropy and eval performance; not worth code change for throughput. |
| **C7** | Micro-opts: hoist casts/avoid `.float()` round trip, fuse GAE/normalizer, accumulate stats in preallocated buffer, remove `torch.stack(...).clone()`, compute GAE only on valid rows, drop storing excluded rows' logp/values/q/kvp. | 0.2–1% combined | 0.1–0.5% | **≤1% e2e** | **≤1%** | **≤0.5%** | Low (correctness work only). Dropping excluded storage saves ~0.23 GB VRAM (useful headroom for T=64/N=64k), not time. | Low–Medium | Benchmark; use for memory headroom and code clarity, not as a primary speedup. |
| **C8** | Return-normalizer stats frequency reduction (normalize every 2–4 updates) or masked stats on valid rows only. | 0 | <0.1% | **<0.05%** | **<0.05%** | **<0.05%** | Frequency reduction negligible speed gain; masking excluded orange seats from running std is a small correctness improvement (stats currently include opponent-controlled seats, train_tools.py 94–105). | Low | Unit test normalizer statistics vs masked reference; no throughput justification. |
| **C10** | Skip learner `act_and_value` rows controlled by frozen opponents: gather only valid learner seats (80% rows with all opponents, 90% pool-only), run compiled forward, scatter actions/logp/values back; opponent actions come from opponent models as today. Also skip storing excluded rows (combine with C7). | 0 (PPO already uses `valid_idx`) | 2.5–4% (central 3.25%) | **+1.2 to +2.0%** | **+0.9 to +1.5%** | **+1.6 to +2.6%** | **Low.** Exact same math on same rows; must keep seat-major ordering and fp16 rounding identical; excluded rows truly unused (values/logp overwritten or never indexed; GAE per seat independent). | **Medium** (row gather/scatter in rollout, valid-seat index builder) | Gradient parity test on one update; verify action/logp/value tensors for valid rows bit-identical, excluded rows unused; check Nexto/QM/snapshot action inputs unchanged. |
| **C11** | Fix `SnapshotActor`: compile a packed-kv, actor-only (critic-free) forward; call `model.act` not `act_and_value` so no critic/value/Gumbel-over-wasted-branch; preserve sampling RNG semantics. Also avoid constructing it/raw live model path unnecessarily when pool empty. | 0 | 8–25% (midpoint 16.5%; 0.33–0.50 s at midpoint) | **+4.0 to +13.8%** (midpoint +8.7%) | **+3.0 to +9.9%** (central +6.3%) | **+5.4 to +19.0%** (central +11.8%) | **Low.** Frozen snapshot needs only argmax action (currently stochastic Gumbel, but actor logits unchanged); same weights/obs; actor-only removes unused critic. Must keep action distribution for opponent behavior identical if stochastic sampling is expected (use same Gumbel seed or deterministic; validate agreement/KL and pool Elo evolution). | **Medium** (add `act_only` to StrikerNet + compile cache in SnapshotActor) | Measure snapshot phase time separately; compare action agreement and logit KL vs current on 1k obs; 200-update A/B pool Elo/learning curve. |
| **C12** | Fix terminal-value bootstrap: (a) add critic-only `value_only` path skipping actor blocks/head; (b) compute V(terminal_obs) only for truncated rows (gather after a single existing-style sync or compact index kernel), not all 65,536 rows every step; (c) remove per-step `bool(any())` sync if truncation mask can be handled branchlessly/compactly. Keep exact terminal-obs bootstrapping. | 0 | 8–20% (midpoint 14%; 0.28 s/update at midpoint) | **+4.0 to +10.8%** (midpoint +7.3%) | **+3.0 to +7.8%** (central +5.3%) | **+5.4 to +14.7%** (central +9.8%) | **Low–Medium.** Must preserve `V(terminal_obs)` for every truncated row (L9; current code already does; bug risk is off-by-one/stale terminal rows and dtype rounding). Actor skip is mathematically exact for value target (value head depends only on critic trunk). | **Medium** (add `value_only` method to StrikerNet, modify `collect_rollout_fast` 299–310, tests) | Unit test: seeded rollouts with forced truncations compare `next_values`, GAE/returns bit-wise/near-exact vs current implementation; verify truncation handling mask, no host sync count regression via profiler; A/B learning curve. |
| **C13** | Optimize opponent forwards: wrap Nexto `actor` forward with compile/CUDA graph or cached mask/dtype path (avoid per-step zero mask + casts); optimize QM `decide`/vmap (compile OnnxTorch graph, cache static tables, replace argmin broadcast with faster matching if exact); profile per-opponent step time first. | 0 | 5–20% of rollout (midpoint 12.5%; unknown, measure) | **+2.5 to +10.8%** (midpoint +6.5%) | **+1.8 to +7.8%** (central +4.7%) | **+3.3 to +14.7%** (central +8.7%) | **Low–Medium.** Must preserve exact deterministic actions (Nexto argmax, QM controls→argmin index mapping); TorchScript/torch.compile numerical tolerance could flip near-tie argmax; validate action parity and eval win rates. If only pool active, Nexto/QM terms are zero. | **Medium–High** (TorchScript/QM vmap optimization) | Add separate event timers around opponent calls in rollout profiling; measure Nexto-only/QM-only/pool-only configurations; assert action parity on 10k states; A/B eval vs Nexto/QM. |
| **C14** | Asynchronous overlap of rollout and PPO on the same GPU: double-buffer `RolloutStorage` and model weights; rollout worker fills buffer B while learner runs PPO on buffer A; policy used for next rollout lags by one update (or partially within update). Add V-trace/importance-ratio clipping or trust-region correction for stale samples; weight updates between rollout chunks. | hides part of PPO when overlapped | hides part of rollout (max saving = min(R,P)) | **+17 to +41%** (η=0.3–0.6 of ideal `min(R,P)` saving; ideal +96%) | **+12 to +28%** | **+12 to +28%** | **Medium–High.** One-update policy staleness makes data off-policy; IMPALA/Sample Factory show V-trace corrected async preserves sample efficiency and gives ~1.3–2× throughput (L6–L8), while wPPO/PER literature (L11–L13) shows uncorrected stale reuse can hurt and requires tuning. L4 72 W power cap means overlapping physics kernels with tensor-core GEMMs may contend for power, limiting η; A100/T4 more SM headroom but T4 both phases use fp32 CUDA cores (more contention). | **High** (two streams/processes, weight sync, double buffers ~+1.3 GB fp32/fp16, corrected loss) | First measure per-step timeline gaps; prototype with fixed stale weights/dummy overlap to measure pure kernel concurrency gain (no learning change); then add 1-update lag with ratio monitoring (KL between behavior and target per step, clip fraction, approx_kl) and short A/B vs sync; keep correction if eval Elo matches sync at matched env steps. |
| **C15** (T4 only) | Enable FP16 autocast (`amp_dtype=torch.float16`, with loss scaling if needed) instead of fp32 fallback on T4; requires code choosing fp16 when bf16 unsupported and validating PPO loss/softmax stability. | T4 only: 35–55% | T4 only: 15–30% | n/a | **+38 to +85%** (T4 baseline; central ~+58%) | n/a | **Medium.** FP16 range issues in 90-class log-softmax/loss and GAE advantage; Need dynamic GradScaler or bf16-like care; L4/A100 already bf16 so no change there. | **Medium** | T4 only: numerical parity tests, no NaN/inf over 600 updates, compare learning curve to fp32 T4; check fused AdamW/fp16 support. |

---

## 5. Overlap-aware cumulative plan

### 5.1 Stage ordering (each stage validated before stacking)

**Stage 0 — Instrument (1–2 h GPU time, no learning change).**
Rewrite `tools/profile_train.py` to match current trainer: separate 384 critic,
`--nexto/--qm/--rewards` options, pool, return normalizer, packed kv, compiled
fused PPO; record CUDA events per phase: rollout obs copy+pack, learner forward,
each opponent call, terminal-value branch, final bootstrap, env.step+rewards;
PPO GAE/adv norm, per-minibatch gather+fwd, backward, grad-clip, optimizer step,
stats; eval/checkpoint wall time outside printed e2e. Run on L4, T4, A100 with
same flags/seeds. Output a table like section 1.3 measured, replacing estimates.
Also log: number of steps with any truncation, truncation frequency, snapshots
per update, valid sample count, value explained variance on valid rows, clip
fraction (currently only approx_kl/vf/pg/ent are logged).

**Stage 1 — Quality-preserving rollout fixes (C12, C11, C13, C10; plus C2 loop fix).**
Expected e2e: L4 **+10–18%**, T4 **+7–13%**, A100 **+13–22%** before overlap.
All are exact-math or same-distribution changes; gate each with unit parity tests
and a short 100–200 update learning curve check. C12/C11 depend on measurement
from Stage 0; if snapshot/truncation forwards are smaller than modeled, trim
expectations proportionally. This stage is especially valuable on A100 because
rollout is the larger phase there.

**Stage 2 — PPO compute cuts (C1 epochs 2→1, C3 critic 384→256×2; keep C2 mb=32768
or test 65536 for quality only).**
Gate C1 and C3 separately with paired 600-update L4/T4/A100 runs; if either hurts
matched-step Elo >5–10%, try C4 (critic only epoch 1) or lr compensation before
discarding. Expected e2e relative to Stage-1 baseline: L4 **+50 to +75% additional**
(i.e., PPO time ×0.50×0.71 ≈ 0.355), T4 **+55 to +85%**, A100 **+35 to +50%**.
Avoid stacking C3b/shared critic unless C3 passes with margin; do not reduce
minibatch below 32768 to chase step count (sample efficiency risk).

**Stage 3 — Async overlap (C14), only after both phases trimmed.**
After Stage 1+2, rollout is again the larger phase on all GPUs (e.g. L4 R≈1.4 s,
P≈0.75 s). Overlap hides most/all remaining PPO if kernel concurrency efficiency
η=30–60%. Expected additional e2e: L4 **+25–45%**, T4 **+20–40%**, A100
**+15–35%**; this is what pushes past 2× on L4/A100. If η is poor due to L4 72 W
cap, fall back to remaining rollout micro-opts (Nexto/QM compile, obs/pack
fusion) and T4 fp16 C15.

**Stage 4 — Optional T4 fp16 (C15), replay/reuse research (C5), CAPO-style
replicate aggregation (L4), or eval-cost reduction.** Only if a given GPU still
misses 2× and quality gates pass.

### 5.2 Cumulative estimates (ESTIMATE, relative to each GPU's baseline)

Same-update cumulative (no overlap) = rollout reduction `s_roll_total` and PPO
time factor `f_pp`; e2e speedup `= 1 / (r(1-s_roll_total) + p·f_pp)`.

| Plan | Rollout reduction | PPO factor | L4 speedup (gain) | T4 speedup (gain) | A100 speedup (gain) |
|---|---:|---:|---:|---:|---:|
| Stage 1 only (C12+C11+C13+C10) | −20 to −35% | 1.00 | **1.11–1.21×** (+11–21%) | **1.08–1.15×** (+8–15%) | **1.15–1.29×** (+15–29%) |
| Stage 1 + C1 (epochs=1) | −20 to −35% | 0.50 | **1.45–1.78×** (+45–78%) | **1.58–1.98×** (+58–98%) | **1.37–1.66×** (+37–66%) |
| **Base plan**: Stage1 (−30%) + C1 + C3 (critic 256×2; f_pp=.5×.71=.355) | −30% | 0.355 | **1.91×** (+91%) | **2.09×** (+109%) | **1.74×** (+74%) |
| Aggressive: Stage1 (−38%) + C1 + C3b/critic256×1 (f_pp≈.5×.62≈.31) | −38% | 0.31–0.325 | **2.05–2.14×** (+105–114%) | **2.25–2.32×** (+125–132%) | **1.86–1.95×** (+86–95%) |
| **Base + async overlap** (η=0.3–0.6 of remaining PPO hidden) | −30% | 0.355, overlap | **2.14–2.42×** (+114–142%) | **2.4–2.8×** (+140–180%) | **1.86–2.00×** (+86–100%) |
| **Aggressive + async overlap** | −38% | 0.31–0.325, overlap | **2.3–2.7×** (+130–170%) | **2.7–3.3×** (+170–230%) | **2.1–2.3×** (+110–130%) |

For reference, base plan in absolute L4 throughput: baseline 0.51M/s → 1.91× =
**0.97M/s** same-update; with overlap **1.09–1.23M/s** (≥2×). On T4 the same plan
exceeds 2× even without overlap because PPO (fp32 fallback) is ~64% of the time;
on A100 overlap plus rollout cuts are required to reach ~2×.

### 5.3 Risks to the 2× target

* **Phase split uncertainty on A100/T4**: the estimates are roofline guesses.
  If A100 rollout is more host-sync-bound than assumed (p lower, e.g. 0.25),
  PPO cuts matter less and async overlap + rollout fixes must carry ≥2×; Stage 0
  measurement is mandatory before committing to C1/C3 alone.
* **Learning-quality loss from C1/C3**: if epochs=1 costs >~15% sample efficiency
  and critic 256 costs additional Elo, the speedup is still real for the printed
  steps/s metric but **time-to-quality** may not improve by 2×. Gate on both
  evaluations; prefer C1 over C3b if quality must be preserved. C4/actor-extra
  pass is the compromise if critic training is the bottleneck.
* **Async staleness/power cap**: if L4 concurrency efficiency is below ~20%,
  overlap contributes <15%; rely on rollout optimizations C11–C13 plus T4 fp16
  and possibly removing eval overhead from sustained wall time. Shorten PPO
  further only via epochs/critic (already at base).
* **Bug risk in C12/C11/C10**: these change data paths; require exact parity
  tests described in the table and short before/after learning curves. C12 must
  not break truncated-episode bootstrapping (L9).

### 5.4 Validation protocol details

1. **Unit/parity tests (CPU/GPU, fast)**:
   * Minibatch loop: `n_samples=100, mb=32` yields 4 batches (32,32,32,4); `n<mb`
     yields 1; per-epoch total sample count equals `n_samples` after fix.
   * C10: construct mixed opponent/self-play seats; compare actions/logp/values
     for valid rows against old all-row forward; assert `valid_idx` mapping and
     seat order; compare one PPO update gradient norm on same idx.
   * C11: snapshot actor-only logits/actions vs old `act_and_value` on frozen
     weights; deterministic argmax agreement 100%; stochastic sample agreement /
     KL; verify packed kv equals old unpack.
   * C12: force truncations in synthetic rollout; compare `next_values`, GAE,
     returns to old implementation (terminal obs values for truncated rows);
     check no stale-data alias; measure host sync count.
   * C3/C3b/C4: forward/backward FLOPs & param counts match analytic table;
     gradient parity on fixed minibatch; logging of value EV/clipfrac.
2. **Throughput regression runs (L4/T4/A100)**: fixed seed/config 30–50 updates
   with Stage-0 profiler; report roll_sps, e2e_sps, per-phase ms; compare to
   baseline with variance bars. Use `--updates 50 --eval-interval 1000` to isolate
   train loop; separately measure eval overhead (outside printed e2e).
3. **Learning runs (L4 primary, spot-check T4/A100)**: paired seeds (≥2, ideally
   3 if budget allows) × 600 updates from same resume checkpoint to reduce noise;
   compare (a) matched env steps, (b) matched wall-clock. Metrics: Elo, win rate
   vs Nexto/pool, goals/min, dribble metrics; optimization stats: approx_kl, clip
   fraction, entropy, value loss, value explained variance, valid fraction.
   Accept change only if matched-step quality is within ~5% and matched-time
   quality improves; for C14 require no sustained KL blow-up and target Elo.
4. **T4/A100 specifics**: on T4 verify `amp_dtype is None` currently and measure
   fp32 fallback cost before C15; confirm CUDA extension/kernels support GPU
   sm_75/sm_80 and memory fits (T4 16 GB: buffers ~1.3 GB fp16 + checkpoints;
   A100 40/80 GB plenty). On A100 increase `T`/`N` only if profiler shows fixed
   overhead not amortized (see Section 6).

---

## 6. Direct answers to the remaining hypotheses in the task

* **Smaller rollout T or more arenas?** Throughput is `N*T*2/(t_roll+t_ppo)`.
  At fixed per-sample cost both phases scale linearly with `N*T`, so changing T
  or N does not change steps/s except via fixed per-update overhead (GAE,
  perm/stats, kernel launch tails) and GPU occupancy. Larger T/N slightly
  amortize overhead (ESTIMATE +0–5% until saturation) and `--high-vram` T=64
  also doubles per-update sample count (good for batch stats) but increases
  within-batch age (older samples in epoch 2) and VRAM (~+1.3 GB). Smaller T
  shortens GAE chunks, increasing bootstrap frequency; L3 explicitly notes
  increasing N with shortened experience chunks hurts sample efficiency. Neither
  is a path to 2×; keep T=32 (or test T=64 for quality) and N=32768.
* **Normalizer stats frequency?** Normalizer costs ~1–2 ms/update (<0.1% e2e).
  No throughput reason to change; only mask excluded seats in stats for
  correctness (C8).
* **Next-value bootstrap / truncation?** Keep exact terminal-obs bootstrapping
  (L9). The current implementation is correct in value semantics but computes it
  wastefully (full actor+critic on all rows + per-step host sync); C12 fixes
  that with low learning risk. Do not replace with next-step post-reset value or
  zeros to save compute.
* **Exclude orange seats from model forward during rollout?** Yes for learner
  rows controlled by frozen opponents (C10): they are overwritten by Nexto/QM/
  snapshot and never trained. Cannot skip physics/obs for those arenas because
  game dynamics need both cars. Save ~10–20% of learner rollout forward rows
  (10% pool-only, 20% all opponents) → ~1–3% e2e, plus VRAM if storage also
  compacted. Nexto/QM/snapshot rows still need their own opponent forwards.
* **Drop storing logp/values for excluded rows?** Memory only (~0.23 GB of ~1.15
  GB fp16 buffers at T=32; ~0.05% time). Useful headroom for T=64/N=64k, not a
  speed lever.
* **Multiple PPO epochs on fewer fresh samples?** At fixed `N*T*epochs` compute,
  this does not raise steps/s unless epochs × samples decreases, which lowers
  data reuse/sample efficiency. Example: halve fresh batch and double epochs keeps
  PPO time same, halves rollout time; with 49/51 split total 4.11→3.03 s (+36%
  throughput) but each env sample still receives same 2 gradient passes while
  gradient batch is smaller/noisier; quality per env step likely worse and
  time-to-quality uncertain. With one epoch already (C1), extra epochs are the
  opposite direction: more compute per env sample, lower steps/s. Literature
  (L1, L3–L5, L11) does not support free sample-efficiency gains from epoch
  inflation; CAPO (L4) finds waste grows after signal saturates.
* **Async PPO staleness?** Sample Factory/IMPALA show corrected async can give
  ~1.3–2× system throughput without losing sample efficiency (L6–L8), but stale
  data without correction is risky (L11–L13). On one power-capped L4, realistic
  overlap benefit is +12–41%, not the ideal +96%; worth doing after Stage 1/2
  when PPO is smaller and can hide under rollout, with V-trace/ratio monitoring.
* **Critic width 384 vs actor 256?** Yes, critic is the largest PPO FLOPs item
  (66.5%) and a legitimate speed target (C3/C3b/C4); however L3 found wider value
  functions help and L2/L1 emphasize optimizer/architecture details matter.
  Treat shrinking as a quality-risk A/B; keep separate critic (no shared encoder)
  unless C3b ablation unexpectedly passes.
* **Return normalization / value loss clipping / vf_coef / entropy?** Return
  normalization and no value clipping are deliberate, literature-aligned choices
  (L1/L2/L3); keep. `vf_coef=0.5` affects loss weighting not compute; don't tune
  for speed. Entropy compute saves <1% and may hurt discrete exploration; keep
  entropy as-is for quality.
* **Full-batch L-BFGS?** Irrelevant: PPO's expensive part is forward/backward
  over valid samples × epochs; full-batch second-order would need full-batch
  gradients/Hessian-vector products each pass, same (or higher) memory/compute
  and loses stochastic minibatch benefits; not implemented and not recommended.

---

## 7. References (all verified via web_fetch unless noted)

1. Huang, Dossa, Raffin, Kanervisto, Wang. *The 37 Implementation Details of
   Proximal Policy Optimization*. ICLR Blog Track, 25 Mar 2022.
   https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/
2. Engstrom, Ilyas, Santurkar, Tsipras, Janoos, Rudolph, Mądry. *Implementation
   Matters in Deep Policy Gradients: A Case Study on PPO and TRPO*. ICLR 2020.
   https://arxiv.org/abs/2005.12729
3. Andrychowicz, Raichuk, Stańczyk, Orsini, Girgin, Marinier, Hussenot, Geist,
   Pietquin, Michalski, Gelly, Bachem. *What Matters In On-Policy Reinforcement
   Learning? A Large-Scale Empirical Study*. arXiv:2006.05990, 2020.
   https://arxiv.org/abs/2006.05990
4. Su Mustafaoglu, Lee, Balachandar, Miikkulainen, Pingali. *Optimize Wider, Not
   Deeper: Consensus Aggregation for Policy Optimization*. arXiv:2603.12596,
   2026. https://arxiv.org/abs/2603.12596
5. Song, Wu. *An Empirical Analysis of Proximal Policy Optimization with
   Kronecker-factored Natural Gradients*. arXiv:1801.05566, 2018.
   https://arxiv.org/abs/1801.05566
6. Petrenko, Huang, Kumar, Sukhatme, Koltun. *Sample Factory: Egocentric 3D
   Control from Pixels at 100000 FPS with Asynchronous Reinforcement Learning*.
   ICML 2020, arXiv:2006.11751. https://arxiv.org/abs/2006.11751
7. Espeholt, Soyer, Munos, Simonyan, Mnih, Ward, Doron, Firoiu, Harley, Dunning,
   Legg, Kavukcuoglu. *IMPALA: Scalable Distributed Deep-RL with Importance
   Weighted Actor-Learner Architectures*. arXiv:1802.01561, 2018.
   https://arxiv.org/abs/1802.01561
8. Espeholt, Marinier, Stanczyk, Wang, Michalski. *SEED RL: Scalable and
   Efficient Deep-RL with Accelerated Central Inference*. arXiv:1910.06591, 2020.
   https://arxiv.org/abs/1910.06591
9. Pardo, Tavakoli, Levdik, Kormushev. *Time Limits in Reinforcement Learning*.
   ICML 2018, arXiv:1712.00378. https://arxiv.org/abs/1712.00378
10. McCandlish, Kaplan, Amodei, OpenAI Dota Team. *An Empirical Model of
    Large-Batch Training*. arXiv:1812.06162, 2018. https://arxiv.org/abs/1812.06162
11. Montenegro, Venturelli, Mussi, Papini, Metelli. *Reusing Past Samples in
    Proximal Policy Optimization: When and How Does It Help?* arXiv:2610.01399,
    2026. https://arxiv.org/abs/2610.01399
12. Queeney, Paschalidis, Cassandras. *Generalized Proximal Policy Optimization
    with Sample Reuse*. NeurIPS 2021, arXiv:2111.00072.
    https://arxiv.org/abs/2111.00072
13. Wang, Yang. *ExO-PPO: an Extended Off-policy Proximal Policy Optimization
    Algorithm*. arXiv:2602.09726, 2026. https://arxiv.org/abs/2602.09726
14. Liang, Ma, Feng, Liu. *PTR-PPO: Proximal Policy Optimization with Prioritized
    Trajectory Replay*. arXiv:2112.03798, 2021. https://arxiv.org/abs/2112.03798
15. Ma et al. *Freshness-Aware Prioritized Experience Replay for LLM/VLM
    Reinforcement Learning*. arXiv:2604.16918, 2026.
    https://arxiv.org/abs/2604.16918
16. DeepSeek-AI. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in
    Open Language Models* (GRPO). arXiv:2402.03300, 2024.
    https://arxiv.org/abs/2402.03300
17. Schulman, Wolski, Dhariwal, Radford, Klimov. *Proximal Policy Optimization
    Algorithms*. arXiv:1707.06347, 2017. https://arxiv.org/abs/1707.06347
18. NVIDIA product pages/datasheets for L4, T4, A100 (vendor published specs:
    SM counts, memory bandwidth, power, FP32/BF16/TF32/FP16 tensor throughput):
    https://www.nvidia.com/en-us/data-center/l4/ ,
    https://www.nvidia.com/en-us/data-center/tesla-t4/ ,
    https://www.nvidia.com/en-us/data-center/a100/ ; Ampere architecture
    precision matrix (Turing lacks BF16/TF32): https://en.wikipedia.org/wiki/Ampere_(microarchitecture)
