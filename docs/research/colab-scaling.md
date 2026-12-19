# Colab-only scaling beyond one L4: is 5–10× (or 7–9×) achievable?

**Research date:** 2026-12-19. **Question:** can a Rocket League 1v1 PPO trainer (the `train_d3_1v1.py` / `rocketsim_cuda` stack analysed in this folder) get **5–10×**, specifically **7–9×**, speedup using **only Google Colab** (no rented cluster, no custom hardware), allowing reasonable accuracy margins?

**Evidence labels used below**

- **VERIFIED-OFFICIAL** — fetched on 2026-12-19 from Google's Colab FAQ, Google Developers Blog, official `googlecolab/colabtools` tracker (including a Colab PM reply), or Google Cloud docs.
- **USER-REPORTED** — issues in the official Colab tracker; real-world evidence of behaviour, but not Google policy or a guarantee.
- **THIRD-PARTY** — outside trackers/docs; used only where Google publishes nothing, clearly marked.
- **ESTIMATE / DERIVED** — model or arithmetic, not measurement. Only the L4 `~0.5M agent-steps/s` baseline is measured for this trainer. No A100/T4/G4/H100 runtime was benchmarked for this report.

Counterfactual baseline: **0.5M agent-steps/s** on one L4 (range 0.48–0.51), batch **2,097,152 agent-steps/update** (N=32768, T=32, 2 seats, 2 PPO epochs).

| Target | Rate vs current L4 | Required time per 2.097M-step update |
|---|---:|---:|
| 5× | **2.5M/s** | ≤ **0.839 s** |
| 7× | **3.5M/s** | ≤ **0.599 s** |
| 8× | **4.0M/s** | ≤ **0.524 s** |
| 9× | **4.5M/s** | ≤ **0.466 s** |
| 10× | **5.0M/s** | ≤ **0.419 s** |

---

## 0. Bottom line

1. **On one Colab GPU at a time, 5× is a stretch and 7–9× is not a credible planning target.**
   - **One L4:** realistic maximum **~2–2.7×** (about 1.0–1.35M/s) after quality-preserving fixes + bounded-staleness overlap, and only with accuracy-gated PPO cuts. Never 5×.
   - **One A100 40/80GB:** current code **~0.65–1.15M/s (central ~0.87M/s, ~1.7×)**; low-risk quality-preserving fixes **~1.1–1.5M/s (~2.3–2.9×)**; adding async rollout/PPO overlap **~1.3–2.3M/s (~2.6–4.6×)**. My roofline-informed aggressive envelope for the **unchanged net** is **~2–3M/s central (~4–6×)**, up to ~4M/s only if every host/fusion/overlap assumption lands at the optimistic edge. With **accuracy-trading cuts** (epochs 2→1 + critic 256×2) plus overlap, the aggressive envelope is **~2.6–4.9M/s (~5.3–9.8×), central ~3.5M/s (~7×)**. That is a best-case research bet (three unverified leaps stacked), **not** a dependable Colab offer; **10× (5M/s) is not realistic on A100 alone**.
   - **FP8 is unavailable on A100**, and the trainer is memory/host-bound, so there is no hidden precision multiplier.
2. **Multiple Colab sessions could in raw aggregate reach 5–10×, but not as a reliable single-policy speedup.**
   - To hit 2.5 / 3.5–4.5 / 5.0M/s at near-linear scaling you need roughly **2–3 / 3–5 / 4–6** optimized A100-class sessions, or **3–5 / 4–7 / 5–10** optimized L4 sessions; at realistic 50–70% multi-worker efficiency multiply those counts by ~1.4–2×.
   - **Synchronous per-minibatch data parallel (NCCL/AllReduce) is impractical:** consumer Colab gives isolated VMs with no advertised GPU interconnect or inbound networking, and each session is one GPU. Even a 5MB gradient exchange every minibatch dominates <10ms GPU work.
   - **Async actor–learner over the internet is bandwidth-infeasible for this simulator:** one agent-step of learner-needed data is ~572 bytes, so 1M env-steps/s requires ~0.57GB/s (~4.6Gbit/s) per actor stream. At a generous 10–125MB/s WAN stream that supports only **0.017–0.219M env-steps/s** per actor.
   - **The only plausible multi-session design is local SGD / periodic parameter averaging (DiLoCo-style):** every session runs its own complete PPO trainer and only weights/deltas (~5MB fp32, ~1–2.5MB compressed) are averaged every K updates. Communication becomes negligible, but the effective batch grows ~N×K×, so a single policy's **time-to-quality** speedup is unproven and likely below N×. It also requires multiple concurrent GPU sessions, which Colab does not guarantee and which its terms/anti-abuse system actively constrain.
3. **Colab's current terms and capacity make multi-session clusters fragile:** using multiple accounts to work around resource limits is explicitly prohibited; GPU types and limits are unpublished and change over time; concurrent GPU sessions are commonly restricted to 1–3 (USER-REPORTED); in late 2026 several paid users reported account blocks after running 2–3 concurrent training/agent sessions or retry loops. Google AI plan integration (Sept 22, 2026) and compute-unit price changes (late Oct 2026) add further volatility.
4. **TPU/CPU are not a path** to 5–10× for this codebase: `rocketsim_cuda` is a CUDA C++ extension and cannot run on TPU; porting the physics to JAX/Pallas would be a huge rewrite with bit-parity risk, and CPU is far slower. Research option only.
5. **Printed steps/s exaggerate learning speed.** Eval/checkpoint overhead excluded from `e2e` is estimated at 0.3–1.4s/update on A100 (12–40% of baseline update; 30%+ once compute is faster), and loss of sample efficiency from epochs/critic/large-batch/async changes can convert a 5× throughput gain into a much smaller wall-clock Elo gain. Judge every option by **matched-wall-clock time-to-Elo**, not printed `e2e=`.

---

## 1. What Colab actually offers today (verified 2026-12-19; high volatility)

### 1.1 Tiers and accelerators

Google publishes no static per-tier GPU guarantee. Its FAQ says the types of GPUs/TPUs vary over time, usage limits and idle/maximum lifetimes are unpublished and fluctuate, and **"Colab resources are not guaranteed and not unlimited"** ([Colab FAQ](https://research.google.com/colaboratory/faq.html), fetched 2026-12-19). The sign-up/pricing page is client-rendered and returns no plan contents to a static fetch, so exact plan prices and monthly compute-unit (CU) allowances are **not verified here**.

What is supported by fetched official/current evidence as of 2026-12-19:

| Tier | What is available | Status / evidence |
|---|---|---|
| **Free** | NVIDIA **T4 16GB**, subject to quota/availability; CPU; current signed-out dialog lists TPU **v5e-1** | FAQ says GPUs/TPUs vary, free access "heavily restricted". THIRD-PARTY runtime-dialog capture (Fastero, 2026-11-11/12-13) and USER-REPORTED eligibility list in issue #6318. Free GPU allowance is small and unpublished. |
| **Paid (Pro, Pro+, Pay As You Go, eligible Google AI plans)** | Paid compute units unlock **L4 24GB**, **A100 40GB**, **A100 80GB "High-RAM"**, and TPUs **v5e-1 / v6e-1** | USER-REPORTED/THIRD-PARTY (multiple Oct–Dec 2026 tracker reports, Fastero). Google publishes no rate table. Official FAQ: paid plans get increased availability based on CU balance; paid users whose CU balance is exhausted revert to free-tier policies. |
| **Pro+ only (since Aug 2026)** | **H100 80GB** and **G4 = RTX PRO 6000 Blackwell Server Edition, 96GB** | **VERIFIED-OFFICIAL** statement by Colab product manager `spencersgoogle` in [issue #6076, comment 5246425476](https://github.com/googlecolab/colabtools/issues/6076#issuecomment-5246425476) (2026-08-10): "H100 and G4(RTX Pro 6000) runtimes are only available to Pro+ users for the time being. The H100 change is likely permanent, but we are looking to bring back G4 to Pro users in the near future." G4 specs/96GB from THIRD-PARTY. |
| **Older TPUs (v2-8 etc.)** | Not found in any current official/current-report source; the 2026 runtime lists show v5e-1/v6e-1 only | Treat v2 as unavailable/legacy unless the runtime dialog shows it today. |

Changes in 2026 (THIRD-PARTY Fastero timeline, corroborated where noted): L4 paid (Apr 2024); A100/L4/T4 cost reduction + high-memory A100 (Oct 2025); H100 rollout (Jan 2026); G4 added (Mar 2026); H100/G4 made Pro+ only (Aug 2026 — official PM reply above); Colab folded into Google AI plans (Sept 22, 2026 — [Google Developers Blog](https://developers.googleblog.com/colab-is-now-part-of-your-google-ai-plan/)); compute-unit rates reported rising/changing from late Oct 2026 (USER-REPORTED, issue #6194).

**Implication:** A10G/T4/L4/A100 availability is dynamic. A100 80GB and G4/H100 are *not* capacities to design a guaranteed workflow around.

### 1.2 Compute units, prices, and runtime limits

- **VERIFIED-OFFICIAL (FAQ):** plans are Free, Pro, Pro+, Pay As You Go, plus Google AI plans that bundle Colab CUs/benefits; Pro+ supports **continuous execution up to 24h with sufficient CU balance**; in general notebooks run **at most 12h** depending on availability/usage patterns; idle timeouts apply; more VM memory is available in paid versions subject to availability/CU balance; GPU/TPU types and usage limits are not published and vary.
- **Compute-unit rates are unpublished and volatile.** USER-REPORTED in official tracker #6194: mid-2026 L4 ~1.5–1.7 CU/h, A100 40GB ~5.3 CU/h, A100 80GB ~6.8 CU/h; from 2026-10-29 several users reported A100 rates rising to ~7–9 CU/h, L4 to ~1.8–1.94 CU/h; one 2026-12-16 user reports A100 80GB at **13.1 CU/h** (#6468). G4 was reported >9–10 CU/h, H100 ~18 CU/h (THIRD-PARTY Fastero). These are user observations, **not** official prices. Budget in wall-clock hours, and expect cost per training hour to change.

### 1.3 How many sessions / GPUs can one account run?

- **No official fixed number was found.** FAQ says usage limits, idle timeouts, max VM lifetime, GPU types "vary over time" and are not published. Concurrent-session limits are likewise not guaranteed.
- **USER-REPORTED (official tracker), Nov–Dec 2026:**
  - #6311 (PAYG, paid CUs): attempting a second session immediately triggered "number of sessions exceeds the limit".
  - #6208 (Colab Pro): account restricted to **one** concurrent session one day; next day allowed three for ~1h, then Colab auto-disconnected two with "Too many sessions".
  - #6404 bug-report template itself says "Pro+ limits concurrent sessions"; #6425 had "Active Sessions: 1".
  - Many paid users report allocation failures before even reaching concurrency limits.
- **Bottom line:** plan for **one** guaranteed session; **2–3** on a paid plan is sometimes possible but not stable; **4–10 concurrent GPU sessions is not a dependable entitlement** and cannot be assumed for a speedup claim.

### 1.4 Multi-GPU in one runtime?

- Consumer Colab's runtime picker selects **one hardware accelerator** (one GPU, or a TPU slice). No official multi-GPU/NVLink/NCCL runtime, multi-GPU SKU, or inter-session RDMA was found. Treat "one session = one GPU" as the operating assumption; verify with `nvidia-smi -L` / `torch.cuda.device_count()` if in doubt.
- **Colab Enterprise** (Vertex AI) is a different product: runtimes are configurable with GCP machine types/accelerators, billed at Google Cloud rates, with idle shutdown ([Google Cloud Colab Enterprise intro](https://docs.cloud.google.com/colab/docs/introduction); [pricing](https://cloud.google.com/colab/pricing)). That is effectively renting GCP VMs/clusters, outside "only Colab" consumer plans. Colab on **GCP Marketplace was deprecated 2025-03-21** ([marketplace page](https://research.google.com/colaboratory/marketplace.html)); **local runtimes** run on the user's own hardware ([local runtimes](https://research.google.com/colaboratory/local-runtimes.html), whose Docker image is tested with T4/L4/A100).

### 1.5 Terms, acceptable use, and anti-abuse reality

**VERIFIED-OFFICIAL ([FAQ "Which activities are restricted in Colab?"](https://research.google.com/colaboratory/faq.html)):**

- Disallowed on all managed Colab runtimes: "**using multiple accounts to work around access or resource usage restrictions**", file hosting/media serving unrelated to interactive compute, torrents/P2P, remote proxies, crypto mining, DoS, password cracking, deepfakes, containerisation to circumvent anti-abuse.
- Free runtimes **without a positive Colab CU balance** also disallow "remote control such as SSH shells, remote desktops", "bypassing the notebook UI to interact primarily via a web UI", "running distributed computing workers", and may be terminated at any time without warning.
- "You can remove these types of restrictions by purchasing one of our paid plans and maintaining a positive compute unit balance." So a **paid** account with positive CUs is not categorically barred from running distributed workers by that bullet; it remains subject to resource limits, concurrency limits, and the general anti-abuse rules.
- Google warns that abuse detection details are not disclosed and that actions affecting others or bypassing anti-abuse policies are restricted.

**USER-REPORTED enforcement in Dec 2026** (official tracker, not policy):

- #6482 (2026-12-17, paid Google AI Ultra): after CLI 503 retry loops and "briefly ran **two concurrent training sessions**", account was blocked: "This account has been blocked from accessing Colab runtimes due to suspected abusive activity."
- #6412 (2026-12-07, Pro+ with 900+ CUs): opening **three parallel CPU sessions** with high-concurrency HTTP downloads led to the same block, including CPU runtimes.
- #6381 (2026-12-03, Pro+/AI Ultra): **three concurrent v5e-1 TPU sessions** run unattended with repeated reconnects over ~10 days (554 CUs) led to a runtime block.
- #6208: two of three active sessions disconnected automatically after ~1h.

**Practical reading:** a legitimate paid user can probably run a couple of interactive/background sessions within the plan's dynamic limits, but **automating a pool of Colab workers, retry-looping allocations, or opening many accounts to get more GPUs is precisely the pattern Google's anti-abuse system blocks**, and multiple accounts to bypass limits is explicitly forbidden. Do not build a scaling claim on that foundation.

### 1.6 Actual A100/H100/G4 capacity in Nov–Dec 2026

USER-REPORTED in official tracker (sampled 2026-11-24 to 2026-12-17):

- #6318 (2026-11-26, >1,800 CUs): CLI `ccu-info` listed eligibility for H100, G4, A100, L4, T4, V6E1, V5E1; **G4 and H100 assignments failed with HTTP 503**, A100-80GB succeeded only ~1 in 3 attempts, while T4 (~4.6s), L4 (~30s) and TPU v5e-1 (~4.3s) allocated reliably.
- #6425 (2026-12-09, Pro+ + Google AI Pro, 1,047.5 CUs): requesting A100 80GB + High-RAM repeatedly downgraded to L4 ("The selected GPU type was not available. You are now connected to a L4.").
- #6468 (2026-12-15, AI Pro + Pro+, >2,200 CUs, no concurrent sessions): H100/G4 requests downgraded to L4/T4/High-RAM CPU; commenter reports G4 consistently unavailable and A100 80GB spiking to 13.1 CU/h.
- #6301 (2026-11-24): paid user could not get L4 for 2+ days; T4 assignment took ~20 min.

So even the *single* A100 tier is an availability-dependent allocation; a multi-A100 cluster would be even more so.

---

## 2. Single-runtime alternative: A100 40GB / 80GB

### 2.1 Hardware and why A100 is not a linear L4 multiplier

Verified NVIDIA specs from the prior reports (see `GPU_THROUGHPUT_RESEARCH.md` §2 and `a100-scaling.md` §1):

| Spec | L4 (measured GPU) | A100 40GB PCIe | A100 80GB PCIe/SXM | Ratio A100 vs L4 |
|---|---:|---:|---:|---:|
| Arch / CC | Ada `sm_89` | Ampere `sm_80` | Ampere `sm_80` | build `sm_80` kernels; verify |
| SMs | 58 | 108 | 108 | 1.86× |
| Dense BF16/FP16 Tensor peak | 121 TFLOPS | 312 TFLOPS | 312 TFLOPS | 2.58× |
| FP32 CUDA-core peak | 30.3 TFLOPS | 19.5 TFLOPS | 19.5 TFLOPS | 0.64× |
| HBM/GDDR | 24GB GDDR6, ~300GB/s | 40GB HBM2, 1,555GB/s | 80GB HBM2e, 1,935–2,039GB/s | 5.2–6.8× |
| TDP | 72W | 250W | 300W PCIe / 400W SXM | headroom, not the bottleneck |
| FP8 Tensor | Ada supports (unused here) | **not available** | **not available** | no FP8 path |
| Ridge point (BF16 peak / BW) | ~403 FLOP/B | ~201 FLOP/B | ~161 FLOP/B | MLP layers AI 45–148 → **memory-bound on A100 too** |

The workload's per-row forward is 2.508 MFLOPs and forward+backward ~7.52 MFLOPs for the current 1.265M-parameter net. A100 helps GEMMs (~2.6× peak) and bandwidth (5–7×), but **cannot speed up the 32-tick sequential Python loop, host dispatch, D2H syncs, eager opponents, or session startup**, and its lower FP32 clock/throughput slightly hurts scalar physics. The prior A100 report is explicit: at defaults A100 is **overhead/launch-bound**, not power-bound.

### 2.2 Phase model and roofline floors (all ESTIMATE)

Prior A100 baseline model (`a100-scaling.md`): rollout R ≈ **1.47s** (range 0.97–2.28), PPO P ≈ **0.90s** (0.80–1.02), total ≈ **2.37s** → **0.885M/s central**, range **0.64–1.18M/s**, i.e. **1.3–2.4× L4 (central ~1.75×)**. Quality-preserving rollout fixes alone (sync/terminal subset, compiled snapshot, opponents, larger N=131k, fixed graphs, skip opponent rows) were predicted to cut rollout 35–62% → R' ≈ **0.56–0.96s (central ~0.68)**, P ≈ 0.87–0.90, total ≈ **1.44–1.88s** → **1.12–1.47M/s (~2.3–2.9× L4)**.

Now let us push the roofline to ask what a *fully optimized* A100 could do, independent of the conservative staged plan. Work per 2.097M-step update with the current net:

| Item | FLOPs / traffic | A100-40GB ideal floor | A100-80GB ideal floor | Realistic optimized estimate |
|---|---:|---:|---:|---:|
| PPO, 2 epochs, current net | 28.4 TFLOPs; 192–631 GB at AI 45–148 FLOP/B | compute 0.091s; memory peak 0.123–0.406s; at 80% BW (1.24TB/s) **0.15–0.51s** | compute 0.091s; memory peak 0.10–0.33s; at ~1.55–1.6TB/s **0.12–0.41s** | **~0.40–0.65s** (40GB), **~0.35–0.60s** (80GB) after non-GEMM/LN/clip/optimizer/launch overhead |
| Rollout learner forward | 5.26 TFLOPs; 25–86 GB forward activation traffic | memory 0.02–0.07s; compute at 100–150 TFLOPS 0.035–0.053s | slightly lower | **~0.03–0.06s** GPU math |
| Physics `env.step` + obs/reward | ~56 ms/update standalone on L4 | ~0.04–0.06s (A100 physics only 1.0–1.5× faster) | same | ~0.04–0.08s |
| Snapshot / Nexto / QM / bootstrap | small FLOPs, launch-bound | — | — | ~0.04–0.12s if well optimized |
| Host/Python per-tick floor | 32 sequential ticks, independent of A100 speed | 32 × 5–15ms = **0.16–0.48s** unless hidden by graphs/async launch; worse if sync remains | same | **~0.15–0.45s** at T=32; amortized ~4× better per step at N=131k |
| **Serial update** | | | | R' **~0.35–0.60s**, P' **~0.40–0.65s**, total **~0.75–1.25s** → **1.7–2.8M/s** |
| **With rollout/PPO overlap** (hide η=0.4–0.6 of P') | T = R' + (1−η)P' | | | T ≈ **0.50–0.95s** → **2.2–4.2M/s**, central ~2.9M/s |

Key caveats on that table:

- The **PPO memory floor of 0.12–0.4s is not the whole story**: the trainer's current unfused graph achieves only ~28–35 TFLOPS effective (~9–11% peak) and takes ~0.9s. Reaching 0.4–0.6s requires kernel fusion (LN+Linear, SiLU/residual), larger minibatch, fixed graph boundary and minimal host overhead — none of which is measured on A100. I treat that as an aggressive but plausible 1.5–2× PPO-only improvement over today's A100 estimate.
- The **rollout host floor is the dominant uncertainty**. At T=32 there are 32 serial decision ticks; even 10ms/tick of un-hidden host/launch time is 0.32s/update, capping throughput near 6.5M/s no matter how fast the GPU is. Larger N (131k) amortizes it but changes batch/learning dynamics and requires more VRAM. Prior A100 plan assumed R'=0.56–0.96s, not 0.35s; the aggressive 0.35–0.6s column assumes sync removal, full-step graphs and amortization all work.
- Power is not the lever (+0–2%). A100 40GB's 250W (and 80GB 300W) far exceeds the tiny MLP's average draw; MIG slices would be a large regression — detect 108 SMs and 40/80GB before trusting any benchmark.

### 2.3 Scenario table (ESTIMATE; all speedups vs 0.5M/s L4 baseline)

| Scenario (A100 40GB unless noted) | R' (s) | P' (s) | overlap η | T (s) | e2e M/s | ×L4 | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| Current code, central (`a100-scaling.md`) | 1.47 | 0.90 | 0 | 2.37 | **0.88** | **1.8×** | why buy A100 for this alone? |
| Quality-preserving same-update fixes (central) | 0.68 | 0.88 | 0 | 1.56 | **1.35** | **2.7×** | low-risk target |
| Same, low/high | 0.96/0.56 | 0.90/0.87 | 0 | 1.86/1.43 | **1.13–1.47** | **2.3–2.9×** | robust range |
| Quality-preserving + async overlap, central | 0.68 | 0.88 | 0.45 | 1.16 | **1.81** | **3.6×** | requires V-trace/IS, quality A/B |
| Quality-preserving + overlap, low/high | 0.96/0.56 | 0.90/0.87 | 0.30/0.60 | 1.59/0.91 | **1.32–2.31** | **2.6–4.6×** | best quality-preserving envelope |
| **Aggressive full engine, unchanged net**, serial central | 0.45 | 0.55 | 0 | 1.00 | **2.10** | **4.2×** | fusion/graphs/131k, all land |
| Aggressive full engine, unchanged net + overlap central | 0.45 | 0.55 | 0.50 | 0.725 | **2.89** | **5.8×** | optimistic; low/high 2.0–4.1M/s (4.0–8.2×) |
| **Accuracy cuts: epochs=1 + critic 256×2**, same-update central | 0.45 | 0.28 | 0 | 0.73 | **2.87** | **5.7×** | quality risk high |
| Accuracy cuts + overlap central | 0.45 | 0.28 | 0.50 | 0.59 | **3.55** | **7.1×** | stacks every optimistic assumption |
| Accuracy cuts + overlap low/high | 0.55/0.35 | 0.35/0.20 | 0.30/0.60 | 0.80/0.43 | **2.64–4.88** | **5.3–9.8×** | best-case edge only; not a plan |

How the reduced-net row is derived (DERIVED): critic 384×2→256×2 cuts per-row MACs by **34.8%** (1,254,144→817,792), a 0.652× multiplier; epochs 2→1 halves PPO passes. PPO FLOPs become 28.4×0.652×0.5 = **9.26 TFLOPs/update** (vs 28.4), rollout learner forward 5.26×0.652 = **3.43 TFLOPs**; PPO memory traffic falls to ~63–206GB. Pure compute floor 9.26/312 = 0.030s; 80%-BW memory floor ~0.05–0.17s (40GB). Realistic PPO after overhead ~0.20–0.35s. Rollout remains dominated by physics + host + snapshot/opponents, so R' only falls modestly to ~0.35–0.55s. Note also `--epochs 1` + critic 256 were flagged in prior reports as **medium-high learning risk** (PPO needs passes for sample efficiency; wider critics improve value learning); they are only acceptable if matched-wall-clock Elo A/B passes with margin.

**Answer to "can A100 alone hit 2.5–5M/s?"**

- **2.5M/s (5×):** yes only in the aggressive upper envelope — essentially all host/rollout/fusion gains + overlap at η≥~0.4–0.5 on the unchanged net, or epochs/critic cuts plus moderate overlap. It is **not** delivered by buying an A100 and flipping flags; the low-risk plan gives ~1.3–1.5M/s.
- **3.5–4.5M/s (7–9×):** only if you also cut PPO compute via accuracy-trading changes **and** land optimistic rollout/overlap/fusion assumptions. Expected central under aggressive stack is ~3.5M/s (7×) with cuts, or ~2.9M/s (5.8×) without cuts. The 9M/s edge (4.9M/s) is a tail outcome, not something to promise.
- **5M/s (10×):** no. At 5M/s the whole update must finish in 0.419s. Even a hypothetical serial floor of R'≈0.35s plus P'≈0.20–0.28s already exceeds that without overlap, and achieving those floors simultaneously on real Colab hardware with no session overhead is unsupported. There is also no FP8 on A100 to bail it out.

**A100 40GB vs 80GB:** 80GB mainly buys VRAM headroom for larger N / longer T / double-buffered async buffers and ~25% more HBM bandwidth; it does not change the host floor or BF16 peak. In the model it gives perhaps a few percent to ~10% over 40GB for this workload, not a tier jump. Both are the same scarce allocation in practice; 80GB was the least reliably allocated in the reports above.

**What about G4 (RTX PRO 6000 Blackwell, 96GB) / H100 (Pro+ only)?** They have much higher Tensor peaks and FP8/FP4, but this trainer is tiny-MLP/host-bound; raw peak would not translate linearly. They also require `sm_120`/`sm_90` builds and benchmarks we do not have, are Pro+ only, and in Nov–Dec 2026 G4/H100 allocations were repeatedly failing even for Pro+ users. Not a dependable Colab-only shortcut; treat as speculative upside if you happen to get one.

---

## 3. Multiple Colab sessions / GPUs: architectures and quantified overheads

First separate two meanings of "speedup":

- **Aggregate printed steps/s** — sum of independent workers' `e2e_sps`. This scales ~N× trivially if you run N independent trainers, but gives you N different bots unless their updates are combined.
- **Single-policy time-to-quality** — wall-clock time for one policy to reach a target Elo/win rate. This is what matters for "training a Rocket League bot faster".

### 3.1 Architecture A — N independent runs (different seeds/hyperparameters)

Each session runs the normal trainer independently. Aggregate throughput is ~N× per-session rate (minus sessions that die or get downgraded). **This is embarrassingly parallel and requires zero inter-session communication, but it is not a speedup of one training run** — it is N runs. Use only for sweeps/ensembles; a single bot does not learn N× faster.

### 3.2 Architecture B — synchronous data-parallel PPO, gradient AllReduce per minibatch

Textbook distributed PPO: N workers each compute gradients on different minibatches, then AllReduce (NCCL ring/tree) before the optimizer step; every minibatch (102–128 per update) needs at least one allreduce round.

Why it fails on Colab:

- Consumer Colab VMs have **no advertised GPU-to-GPU interconnect, RDMA/NVLink, or inbound network service**; each runtime is behind Google's managed front end. NCCL requires reachable peers (and strongly prefers RDMA); there is no built-in multi-node launcher across Colab sessions.
- Communication must go through a WAN relay you operate (violating "only Colab" and requiring external infra) or Google Drive. Drive is documented by Google to be slow when distant from the runtime, prone to timeouts with many files, and subject to operation/bandwidth quotas (FAQ). It has no low-latency atomic collective primitive; polling latency is typically seconds, not microseconds.
- Gradient size is small — 1.265M params ×4B = **5.06MB fp32** (2.53MB bf16) — but the GPU work per minibatch is only ~5–10ms on A100. Even at a very generous 100Mbps–1Gbps WAN (12.5–125MB/s), one 5MB exchange costs **0.04–0.40s** transfer plus round-trip/relay latency; an AllReduce exchanges roughly 2× that volume per worker. That makes each optimizer step 5–80× slower than local compute. At 8 workers, a ring exchanges ~8.75MB/worker; at 12.5MB/s that is 0.70s per collective.
- Drive adds seconds of upload/poll latency per round; synchronous PPO would spend >95–99% of wall time waiting, and one slow/preempted session stalls everyone.

**Verdict: impractical; do not implement.**

### 3.3 Architecture C — synchronous multi-session with one gradient AllReduce per full PPO update

Variant: each session locally accumulates gradients over its own rollout (or its share of minibatches for the update) and the group does one gradient average per update (or every few updates), with all sessions starting from the same weights. Effective global batch = N × local batch.

- One ring allreduce/update at N=8 moves ~8.75MB per worker (fp32) or ~4.4MB (bf16). At 100Mbps ≈0.70s (fp32) per update; at 1Gbps ≈0.07s; plus a relay rendezvous. Drive would be several seconds and is not a synchronization primitive.
- Update compute is ~4.1s (L4 current), ~1.5s (L4 optimized), ~1.0–2.4s (A100), ~0.6–0.9s (A100 aggressive/cuts). A 0.1–0.7s sync is therefore 5–30% (L4) but **20–80%+ (optimized A100)** — Amdahl caps speedup well below N unless sync is overlapped with next rollout or amortized over multiple updates (which becomes Architecture E).
- Worse, effective batch becomes N× larger; to keep it fixed each worker's local N must shrink by N, which makes each L4 slower per step (host overhead at smaller N) and erodes the gain. If you keep per-worker batch, you face large-batch sample-efficiency/lr issues.
- Stragglers, 12h/24h session limits, and allocation failures mean a synchronous group is often down one worker.

**Verdict: technically possible only with an external relay and a committed group of paid sessions; fragile, modest efficiency, not recommended as a 5–10× route.** Drive is unsuitable for per-update sync; at best it could serve for periodic averaging every several updates.

### 3.4 Architecture D — asynchronous actor–learner (IMPALA / APPO / AReaL-style)

One learner GPU trains from trajectories generated continuously by K actor sessions; policy staleness is handled by bounded lag, V-trace/importance sampling, or pruning. In datacenter RL systems this decouples rollout and training and can give large gains (Sample Factory/APPO arXiv:2006.11751; AReaL reports up to 2.77× over synchronous with matched quality, arXiv:2505.24298). Those systems run actors and learners on tightly connected cluster hosts (fast Ethernet/InfiniBand and, for LLMs, co-located inference engines) — not consumer WAN sessions.

For this trainer, the killer is **trajectory bandwidth**. A learner replay sample needs at least the stored observation plus action/logp/value/reward/flags:

- `q`: 2 seats × 32 fp16 = 64B per agent-row; packed `kvp`: 2 × 242 fp16 = 484B → **548B observation**.
- actions, logp, value, reward, next_value, flags ≈ 24–32B → **~572–580B per agent-row** (DERIVED from `RolloutStorage`; same 573B/row figure in `a100-scaling.md`).
- 1M agent-steps/s × 572B = **572MB/s = 4.58Gbit/s** sustained, per actor stream. 2M/s = 9.15Gbit/s; 3M/s = 13.7Gbit/s.

At WAN/relay throughput of 10, 25, or 125MB/s (80Mbps, 200Mbps, 1Gbps) an actor can deliver only **17k, 44k, or 219k agent-steps/s** (0.017–0.219M/s) to the learner — 1–20% of one L4's rollout rate and far below the 2.5–5M/s target. Compression/quantisation cannot close a 5–50× gap without changing learning; uploading batches to Drive is worse. Sending gradients from actors instead means each actor is doing PPO locally (Architecture E). Having actors only run inference and the learner own env states is impossible because the learner would need the env simulation state/transitions on its own GPU anyway.

**Verdict: bandwidth-infeasible for observation-heavy 1M+ steps/s Rocket League simulation across Colab sessions.** Only viable if actors+learner sit on the same high-speed network in one datacenter, i.e. a rented cluster.

### 3.5 Architecture E — local SGD / periodic parameter averaging (most plausible multi-session design)

Each of N sessions runs the full single-GPU trainer on its own fresh rollouts, starting from identical weights. Every K local updates, workers publish weights or weight deltas (5.06MB fp32; 2.53MB bf16; ~0.6–1.5MB quantised delta) to Drive/object storage, and a coordinator (can be one of the sessions) averages them and broadcasts the new weights. With an outer Nesterov/momentum optimizer this is essentially DiLoCo (arXiv:2311.08105), which trained LLMs across poorly connected islands with 500× less communication; local SGD theory (Stich, arXiv:1805.09767) shows linear speedup in workers/minibatch under convex assumptions with periodic averaging.

**Communication:** negligible when amortized. 5MB every K=10 updates on a 4s update = 0.125MB/s average per worker; even a slow Drive round of a few seconds is <10% overhead at K=10. Weight averaging every update (K=1) over Drive may cost 1–10s/update and eat 25–70% of a fast A100 update; K=4–20 is the practical range. Compressed/bf16 deltas reduce bytes further. Fault tolerance is natural: workers that disconnect are dropped and rejoin from latest averaged weights.

**Throughput:** aggregate generated steps/s and local updates/s scale nearly linearly with the number of healthy workers (N× per-session rate) because there is no per-minibatch dependency. E.g., 4 optimized L4 sessions at ~1.1–1.3M/s each → ~4.4–5.2M/s raw (9–10× baseline) if all four get GPUs and stay alive. 3 A100 sessions at ~1.8–2.3M/s → ~5.4–6.9M/s raw (11–14×) in the optimistic quality-preserving envelope.

**Single-policy time-to-quality:** this is where the N× can shrink a lot.

- Every worker is doing its own PPO update on its own batch; averaging parameters after N independent updates is not identical to one update on the union of the data. The **effective batch between global syncs is N×K times larger** than today (e.g., N=4,K=10 → 40× larger: ~84M agent-steps between global model consensus). PPO/Adam/lr scaling may not preserve sample efficiency; value function, KL, clip fraction, entropy, and Elo must be monitored.
- Literature gives mechanisms that make it work (small K, outer momentum, inner AdamW, lr scaling), and DiLoCo worked for LLM pretraining; but there is **no evidence for PPO on a Rocket League control task**. Reasonable guess: raw steps/s scales ~N×; useful learning progress per generated step may drop 10–50% at large effective batch, so time-to-quality scales maybe 0.5–0.9×N× if tuned well, and can diverge/collapse if not.
- Divergence/quality can be mitigated with K=1–4 (sync often), lower per-worker batch or lr scaling, gradient/weight averaging rather than weight averaging, and evaluating against the averaged model. All require experimentation.
- If instead each worker trains on the same rollout data (data-parallel gradients), you're back to Architecture B/C; local SGD shares only weights, not data.

**Operational risk:** requires N concurrently running GPU sessions. Given §1.3–1.5, N>3 GPUs is not a dependable entitlement, multiple accounts to get more are against the rules, and automation/retry patterns have triggered blocks in Dec 2026. One A100 is far more likely than 3–6 A100s; even L4s may be limited to 1–3. So Architecture E is a **research prototype, not a promised Colab-only solution**.

### 3.6 How many sessions/GPUs would 5–10× require?

Ideal near-linear local-SGD scaling (no communication loss, all workers equal); multiply by 1/efficiency for real overhead (e.g., ×1.4 at 70%, ×2.0 at 50%):

| Per-session realistic e2e (printed) | 5× = 2.5M/s | 7× = 3.5M/s | 9× = 4.5M/s | 10× = 5.0M/s |
|---|---:|---:|---:|---:|
| L4 baseline current ~0.5M/s | **5** | **7** | **9** | **10** |
| T4 FP16 AMP ~0.32–0.39M/s | 7–8 | 9–11 | 12–14 | 13–16 |
| L4 optimized (quality-pres. + overlap/cuts) ~1.0–1.3M/s | **2–3** | **3–4** | **4–5** | **4–5** |
| A100 optimized, quality-preserving ~1.8–2.3M/s | **2** | **2–3** | **2–3** | **2–3** |
| A100 aggressive + accuracy cuts ~3.0–3.5M/s central | **1** | **1–2** | **2** | **2** |

These are **raw aggregate throughput counts**. For one bot's time-to-quality, any efficiency below 100% from local-SGD batch effects, stragglers, preemption, and queueing pushes counts toward the upper end. For example, 7–9× with quality-preserving L4s would need 3–5 optimized L4 sessions running for the whole training campaign at high utilization; on A100-class it needs 2–3 such sessions — and the 2–3 A100 allocation is exactly what current reports say is hardest to get.

---

## 4. TPU / CPU: why irrelevant for this codebase

- `rocketsim_cuda` is a custom CUDA C++20 PyTorch extension (`cuda/env_kernel.cu`, `cuda/binding.cpp`, `RSC_HD` device code). TPUs and CPUs cannot load or execute CUDA kernels; Colab TPUs run JAX/PyTorch-XLA with no CUDA. The existing `pip install -e . --no-build-isolation` path builds `sm_80`/`sm_89` cubins only.
- A TPU path would require porting the entire physics (ball, Octane car, arena, boost pads, broadphase, solver, obs/reward export) to JAX/Pallas and reproducing Bullet float operation/contact order bit-exactly (or proving RL-equivalent). That is a multi-person, high-risk rewrite far larger than the training speedup problem; and tiny scalar physics maps poorly to TPU's matrix-oriented systolic hardware, so even after porting the physics step could be slower. The MLP actor/critic/PPO math could run on TPU in bf16, but it is only part of a host/physics-bound loop.
- TPU pods would also be a different model (multi-chip ICI mesh) and consumer Colab TPUs are single-chip v5e-1/v6e-1 with their own limits; not a shortcut to 5–10×.
- CPU runtime: no CUDA, physics/MLP orders of magnitude slower than L4. Not relevant.
- Research-only if the team ever considers a JAX rewrite; explicitly out of scope for a "Colab-only speedup".

---

## 5. Time-to-quality, not just printed steps/s

The `e2e` metric printed by the trainer covers only rollout + PPO between `t0` and `t1`. Faster hardware/software makes the excluded work relatively larger.

1. **Eval and checkpoint overhead.** Estimated in `a100-scaling.md`: evaluation every 25 updates (3–4 evals × 450 eager Python steps with host syncs) plus saving latest.pt + pool snapshots ≈0.3–1.4s/update amortized on baseline A100 (12–40% of the 2.4s update), and Drive uploads can take 1–20s per save. At a 1.0–1.5s optimized update, unchanged eval/save could consume **30–60% of real wall time**. Fix eval syncs/compilation, lower eval/save frequency (or tie it to env steps), save locally then async-upload, and sample lighter evals. Prior estimate: +5–25% real wall-clock from these alone (larger for high-vram pool/Drive).
2. **Session realities.** Compile/startup, pip/CUDA extension build (the CUDA code builds on Colab only; after each fresh runtime you must rebuild or restore a cached wheel), model/checkpoint reload, allocation retries, idle disconnects, 12h/24h limits all consume wall-clock. A multi-session local-SGD job must checkpoint/restart workers; a single A100 attempt may spend many minutes failing over to L4/T4. These reduce sustained speedup, especially for 7–10× claims that leave little slack.
3. **Accuracy margins are not free.** The speedups beyond ~2–3× rely on:
   - PPO epochs 2→1 (−~35% e2e on L4, +20–23% A100) — literature warns multiple passes matter for sample efficiency; 1-epoch PPO needs lr retuning and matched-step A/B.
   - Critic 384×2→256×2 (+14–26% L4, +12–21% A100) — weaker values → noisier advantages; wider critics help value learning.
   - Larger N (65k/131k) — larger batch/update; lr/batch retune and fewer updates per unit env steps.
   - Bounded-staleness rollout/PPO overlap — policy lag without V-trace/IS or staleness control can hurt sample efficiency; needs KL/ratio monitoring.
   - Local-SGD averaging across sessions — changes effective batch/optimization.
   - FP16 on T4 only (+57–160% raw, central ~+112%; ~0.32–0.39M/s sustained) — still below L4, and an accuracy-neutral numerical fix but not a path to 5× on T4.
   A speedup measured as env-steps/s is **not** evidence of faster learning if each step is less useful. Define the allowed margin (e.g., Elo/goal-difference vs Nexto at fixed wall-clock within X%) and compare learning curves from the same resume checkpoint over ≥200–600 updates, multiple seeds, at matched wall-clock and matched env-steps. Also note training progress may not be linear in steps/s: if 1-epoch PPO needs 1.5× more env steps to reach the same Elo, a 1.8× throughput gain becomes only 1.2× time-to-quality.
4. **Illustrative time-to-quality** (ESTIMATE, assuming fixed wall-clock baseline T): A100 quality-preserving + overlap at ~3.6× printed throughput and ~5–15% sample-efficiency loss (typical for small lr/batch retune, not guaranteed) → ~3.0–3.4× faster to Elo. Aggressive cuts at ~7× printed but 30–50% more steps to quality → ~4.7–5.4× faster to Elo, and if they fail quality the gain is zero. Local SGD 4 L4s at ~9× raw but 20–50% more samples due to huge effective batch/stragglers → ~6–7.5× faster to Elo; if averaging destabilises, worse than single GPU. So **5× time-to-quality is plausibly reachable only with A100 + accuracy cuts or multi-session local-SGD, and 7–9× time-to-quality is not supported by current evidence for any single-session config; multi-session might reach it only in an optimistic, terms-sensitive setup.**

---

## 6. Practical recommendation / decision tree

**If the constraint is one Colab GPU session at a time (the dependable interpretation):**

1. Use A100 40GB/80GB when you can actually get it; log `nvidia-smi -L`, SM count, memory, power, and reject MIG. Expect ~0.65–1.15M/s baseline, not a game changer by itself.
2. Implement and measure the quality-preserving stack in order: R1 terminal bootstrap/sync removal → compiled actor-only snapshot → Nexto/QM cleanup → skip opponent rows → larger N (65k→131k on A100; 40GB fits) → fixed CUDA graph boundary + `max-autotune`/fusion → async rollout/PPO overlap with V-trace/IS. Target on A100: **1.1–1.5M/s (~2.3–2.9×)** without overlap, **~1.3–2.3M/s (~2.6–4.6×)** with overlap; central ~1.8M/s. Fix eval/save overhead for real wall-clock.
3. Only then A/B the accuracy-trading cuts (epochs=1, critic 256×2, perhaps asymmetric critic) with matched-wall-clock Elo. If both hold quality, an aggressive A100 stack might approach **3–4M/s (~6–8× printed, maybe 5–7× time-to-quality)**; treat **>5M/s (10×) as out of reach** and 9× as a laboratory best case.
4. On a single L4, accept a ceiling around **~2–2.7×** (roughly 1.0–1.35M/s). T4 is slower (~0.3–0.4M/s after FP16 fix); G4/H100 only if Pro+ allocation actually succeeds and benchmarked, not as a plan.

**If multiple sessions are allowed and the user accepts research risk:**

1. Do **not** use multiple accounts, automated allocation retry loops, or unattended pools of sessions; official FAQ forbids circumventing resource limits with multiple accounts and Dec 2026 reports show account blocks for similar patterns.
2. Do **not** build NCCL data-parallel or trajectory-streaming actor–learner over the internet/Drive; physics of bandwidth and latency rule them out (§3.2, §3.4).
3. If the account can reliably hold 2–3 paid GPU sessions, prototype **local SGD / periodic weight averaging** (Architecture E): identical init, K=1 then K=4–10, bf16/quantised deltas via Drive/object store, outer momentum, evaluate the averaged model. Compare against a single best GPU at matched wall-clock; measure divergence, KL, value EV, Elo. Expect raw steps/s ~N× if sessions survive; single-policy time-to-quality perhaps 1.3–2.5× with 2–3 sessions in the good case, with meaningful risk it is <1.5× or unstable.
4. To reach 5–10× raw would require **4–10 optimized L4-class or 2–3+ A100-class concurrent sessions** (table §3.6) sustained for the whole run. That is not an entitlement Colab offers and is contradicted by current availability/enforcement reports; so the honest answer is **"possible only as an unreliable experiment, not as a Colab-only guarantee."**
5. Present the user with the honest range: **one Colab GPU: ~2–3× reliable, ~4–6× stretch on A100; 5× possible only with aggressive optimization/accuracy cuts; 7–9× not credible single-session. Multiple sessions: raw aggregate can reach 5–10× with enough concurrently allocated GPUs, but single-bot quality speedup and Colab terms/capacity make 7–9× speculative.** If 7–9× time-to-quality is a hard requirement, Colab-only is not the right tool; a single rented A100/H100 VM or on-prem GPU with proper multi-GPU interconnect is the engineering answer (and outside the user's constraint).

---

## 7. Sources (fetched 2026-12-19 unless noted)

**Official Colab / Google**

- Google Colab FAQ — plans (Free/Pro/Pro+/Pay As You Go; Google AI plans), resource limits, 12h/24h lifetimes, restricted activities, multi-account ban, free-tier distributed-worker restriction: <https://research.google.com/colaboratory/faq.html>
- Google Developers Blog, "Colab is now part of your Google AI plan" (2026-09-22): <https://developers.googleblog.com/colab-is-now-part-of-your-google-ai-plan/>
- Google for Developers Colab landing (Pro/Pro+ compute units, more powerful GPUs/TPUs, background execution up to 24h): <https://developers.google.com/colab>
- Colab PM reply on H100/G4 availability (2026-08-10): <https://github.com/googlecolab/colabtools/issues/6076#issuecomment-5246425476>
- Google Cloud, Introduction to Colab Enterprise (configurable machine types/accelerators, GCP integration): <https://docs.cloud.google.com/colab/docs/introduction>
- Google Cloud Colab pricing: <https://cloud.google.com/colab/pricing>
- Colab GCP Marketplace deprecation (2025-03-21): <https://research.google.com/colaboratory/marketplace.html>
- Colab local runtimes (Docker image tested with T4/L4/A100): <https://research.google.com/colaboratory/local-runtimes.html>
- Google One Help, benefit restrictions (Colab subject to additional terms; compute units not guaranteed — indexed text; page body truncated in fetch): <https://support.google.com/googleone/answer/16105039>

**Official Colab issue tracker — USER-REPORTED behaviour (not Google policy)**

- #6194 "Sudden gpu usage rate increase" (CU-rate changes Oct–Nov 2026): <https://github.com/googlecolab/colabtools/issues/6194>
- #6318 "Progressive CU Pricing & Cooldown Limits…" (2026-11-26; eligibility list, G4/H100 503, A100-80GB ~1/3 success, L4/T4/v5e-1 reliable): <https://github.com/googlecolab/colabtools/issues/6318>
- #6425 "Colab Pro+ + Google AI Pro unable to allocate A100-80GB — downgrades to L4" (2026-12-09): <https://github.com/googlecolab/colabtools/issues/6425>
- #6468 "Persistent premium GPU allocation failures despite 2,200+ compute units" (2026-12-15; comment 2026-12-16 reports A100 80GB at 13.1 CU/h): <https://github.com/googlecolab/colabtools/issues/6468>
- #6301 "L4 GPU unavailable for 2+ days; T4 takes ~20 minutes to assign" (2026-11-24): <https://github.com/googlecolab/colabtools/issues/6301>
- #6311 "Unable to provision non-T4 GPUs or open multiple concurrent sessions with Pay As You Go compute units" (2026-11-25): <https://github.com/googlecolab/colabtools/issues/6311>
- #6208 "Follow-up: Colab Pro Concurrent Session Restrictions" (2026-11-07; 1 session then 3 for 1h then auto-disconnect): <https://github.com/googlecolab/colabtools/issues/6208>
- #6412 (2026-12-07; 3 parallel CPU sessions → suspected-abuse block): <https://github.com/googlecolab/colabtools/issues/6412>
- #6482 (2026-12-17; CLI 503 retries + briefly two concurrent training sessions → runtime block on paid AI Ultra): <https://github.com/googlecolab/colabtools/issues/6482>
- #6381 (2026-12-03; 3 concurrent v5e-1 TPU sessions unattended → runtime block on Pro+/AI Ultra): <https://github.com/googlecolab/colabtools/issues/6381>
- #6404 (2026-12-06; Pro+ unable to connect to G4; template notes "Pro+ limits concurrent sessions"): <https://github.com/googlecolab/colabtools/issues/6404>

**THIRD-PARTY current trackers (unofficial, used only to fill gaps Google does not publish)**

- Fastero, "Google Colab GPU: Which GPU You Get… (2026)", updated 2026-12-13 — runtime-dialog captures, GPU memory, measured CU/hour table, 2026 change timeline, G4/H100 Pro+ note: <https://fastero.com/blog/google-colab-gpu/> (their reported rates are user measurements; Google publishes none, and late-Oct 2026 increases were reported in #6194/#6468).

**Internal prior analyses (MEASURED L4 baseline; A100/T4 estimates)**

- [`GPU_THROUGHPUT_RESEARCH.md`](GPU_THROUGHPUT_RESEARCH.md) — L4 decomposition, hardware matrix, per-change table, cumulative plans.
- [`a100-scaling.md`](a100-scaling.md) — A100 phase model, roofline, VRAM budgets, A1–A21 change estimates, eval/save overhead.
- [`t4-fp16.md`](t4-fp16.md) — T4 emulated BF16 vs FP16 AMP, T4 throughput/memory.
- [`ppo-algo.md`](ppo-algo.md), [`rl-systems-lit.md`](rl-systems-lit.md), [`trainer-profile.md`](trainer-profile.md) — FLOPs/bytes, overlap, algorithmic trade-offs.

**External literature (abstracts fetched)**

- Petrenko et al., *Sample Factory: Egocentric 3D Control… with Asynchronous RL*, ICML 2020, arXiv:2006.11751 — asynchronous single-machine sampler + off-policy correction: <https://arxiv.org/abs/2006.11751>
- Fu et al., *AReaL: A Large-Scale Asynchronous RL System for Language Reasoning*, arXiv:2505.24298 (v5, 2026) — up to 2.77× over synchronous with matched/improved quality in a datacenter cluster: <https://arxiv.org/abs/2505.24298>
- Douillard et al., *DiLoCo: Distributed Low-Communication Training of Language Models*, arXiv:2311.08105 — federated averaging with inner AdamW / outer Nesterov, 500× less communication, robust to poorly connected islands: <https://arxiv.org/abs/2311.08105>
- Stich, *Local SGD Converges Fast and Communicates Little*, ICLR 2019, arXiv:1805.09767 — linear speedup in workers/minibatch under convex analysis: <https://arxiv.org/abs/1805.09767>
- IMPALA (arXiv:1802.01561), SEED RL (arXiv:1910.06591) — cited in prior reports for decoupled actor–learner + V-trace/off-policy correction.

---

## 8. Unknowns and what would change the answer

- **No A100/T4/H100/G4 run was done here.** The biggest unknowns for A100 are (a) how much of rollout is host/launch/sync vs GPU, (b) whether fusion + fixed graphs + large minibatch truly takes PPO from ~0.9s to 0.4–0.6s, (c) achievable overlap efficiency η on a single A100, (d) whether epochs=1/critic-256 preserve Elo at matched wall-clock. A single ~1–2h A100 profiling/benchmark session (per `a100-scaling.md` §8) would replace most of this with data.
- **Colab availability is volatile.** Everything in §1 is a 2026-12-19 snapshot of a service that changed GPU eligibility, pricing, and corporate bundling several times in 2026; re-verify in the runtime dialog before committing.
- **Local SGD for PPO is untested.** A 2-session prototype K∈{1,4,10} over a day, comparing averaged-model Elo per wall-clock against one session, would quickly show whether multi-session is worth pursuing. Until then, multi-session 7–9× is speculation.
- **If the user actually means "I can use many Colab accounts/sessions legitimately"** (e.g., an organization with multiple licensed seats), then local SGD with N optimized A100s is the only sane architecture, and raw 5–10× is plausible with 2–5 seats at good efficiency; single-policy time-to-quality still needs A/B validation. If they mean one account within plan limits, the answer is the single-session limits above.
