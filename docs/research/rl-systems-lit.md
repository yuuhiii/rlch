# RL-systems literature and what it predicts for `train_d3_1v1.py`

Scope: published RL-system / GPU-simulation / asynchronous-RL work mapped onto
the 1v1 RocketSim trainer (`E:\rl-bot\unlabeled\tools\train_d3_1v1.py` +
`python/rl_arch.py` + `python/rl_trainer.py` + `rocketsim_cuda` `TrainStepper`)
on Colab NVIDIA L4, T4 and A100.

Labels: **MEASURED** = supplied by the user, already recorded in the code, or
reported in a cited paper. **ESTIMATE** = this report's projection onto this
trainer; no Colab run was available to this researcher. All `%` in the change
tables are end-to-end agent-steps/s relative to the trainer's current speed on
that GPU unless explicitly marked "rollout" or "PPO".

---

## 0. Baseline arithmetic, hardware, and what is actually in the hot path

### 0.1 Measured baseline (user status rows)

At `N=32768`, `T=32`: `batch_steps = T*N*2 = 2,097,152` agent-steps/update.

| Quantity | Reading | Wall time/update |
|---|---|---|
| rollout | 0.93–1.08M/s | **1.94–2.26 s** |
| end-to-end | 0.48–0.51M/s | **4.11–4.37 s** |
| PPO (by subtraction) | ~0.47–0.51M/s equivalent | **~1.9–2.4 s** |

Midpoint: `T_roll = 2.10 s`, `T_ppo = 2.09 s`, `T_total = 4.19 s`, i.e. **rollout
and PPO are ~50/50**. `T_roll` includes `ReturnNormalizer.normalize_`, the
runtime sync, and the Python tail of the rollout; `T_ppo` includes GAE,
advantage normalisation, both epochs (128 minibatches), grad clip, optimizer and
sync. The repeatable 5–10% speed-up immediately after a restart, decaying on a
similar timescale, is consistent with clock/power-state or cache/allocator state,
not with a code-path change; compare variants at matched elapsed time, not
"right after restart" numbers.

### 0.2 Per-GPU facts that change the predictions

| GPU | Arch / cc | SMs | Mem / bandwidth | L2 | Power | Relevance here |
|---|---|---:|---|---:|---|---|
| **L4** | Ada sm_89 | 58 | 24 GB GDDR6, ~300 GB/s | 48 MB | 72 W cap | Current measured target. `bf16` AMP, `torch.compile`, CUDA graphs all work. 72 W makes PPO FLOPs/power the likely floor. Prior profile: 1v1 physics alone ~38M agent-steps/s at large N, hot kernel latency/occupancy-bound (~19–20% occupancy), not DRAM-bound. |
| **T4** | Turing sm_75 | 40 | 16 GB GDDR6, ~320 GB/s | 4 MB | 70 W | **No bf16**: `torch.cuda.is_bf16_supported()` is false, so `amp_dtype=None` and both policy and PPO run **fp32**; no TF32 on Turing. Only Tensor-Core fast path is fp16 (needs loss scaling). 16 GB limits larger N / double-buffered rollout storage. Less L2, fewer SMs. |
| **A100** | Ampere sm_80 | 108 | 40/80 GB HBM2e, ~1555/2039 GB/s | 40 MB | 250–400 W | `bf16`, `tf32`, `compile`, graphs all first-class. MLP compute is much cheaper relative to Python/C++ host time, launch latency, per-step sync and eager opponent calls: **overhead removal, larger batches and overlap matter more; pure-FLOP tweaks matter less**. |

Specs from NVIDIA's L4, T4 and A100 product pages (links in §A); L4 figure
300 GB/s / 58 SMs / 72 W is also in the supplied brief. `bf16` fallback is read
from `main()` in `train_d3_1v1.py`.

### 0.3 Code-derived cost model (used for every estimate below)

These are **MEASURED/DERIVED from code**, not profiler output. They explain why
some literature-famous optimisations matter here and others do not.

**MLP size (DERIVED from `StrikerNet` defaults: d_model=256, d_pad=96, 2 actor
blocks; critic 384, 2 blocks, separate encoder).**

- Actor path: ~0.42M parameters (core 112→256, pad 170→96, fuse 352→256, two
  256→256 residual blocks, 256→90 head).
- Critic path: ~0.84M parameters (112→384, 170→96, fuse 480→384, two 384→384
  blocks, 384→1 head).
- Total ~**1.26M parameters**, ~66% of them in the critic.
- `act_and_value` and `evaluate_actions_and_value` both call `forward_all`,
  which evaluates **actor and critic**; even `value()` calls `forward_all`.

**FLOPs per update (DERIVED, dense-matmul approximation `2*params*tokens`).**

- Rollout: 65,536 seat-observations × 32 decisions × 2×1.26M ≈ **5.3 TFLOP**
  forward only.
- PPO: 2 epochs × 2.097M samples × 2×1.26M × ~3 (fwd+bwd) ≈ **31.7 TFLOP**.
- PPO therefore carries **~6× the MLP FLOPs of rollout**. If L4 sustains
  ~15 TFLOP/s effective bf16 for this small, LayerNorm/SiLU-heavy MLP under the
  72 W cap, PPO's 2.09 s is already close to its pure-compute floor; if it
  sustains 25–30 TFLOP/s there is ~0.4–0.8 s of launch/fusion headroom. This is
  why **launch-only tricks cannot halve PPO**, while removing FLOPs or
  overlapping stages can.

**RolloutStorage size (DERIVED from `RolloutStorage.__init__`).**
`q` fp16 134 MB + `kvp` fp16 1,015 MB + actions int64 17 MB + logp/values/
rewards/next_values fp32 34 MB + flags 2 MB ≈ **1.20 GB per rollout buffer**
(double-buffering for async costs ~1.2 GB more). It is 25× L4 L2, 30× A100 L2
and ~300× T4 L2: **L2 residency of the rollout buffer is not achievable**.
Reading all of `q+kvp` once is ~1.15 GB; for comparison L4 DRAM roofline for
2.3 GB of dense reads (2 epochs) is only ~8 ms, <0.3% of the 4.19 s update.
Random minibatch gather/cast traffic is larger than the dense lower bound, but
still not the primary cost.

**Where rollout time plausibly goes (ESTIMATE, to be replaced by a profile).**
This split is a working prior only; it sums to the measured 2.10 s at default
`--nexto/--qm` off, pool fraction 0.2.

| Bucket | Mid (s) | Share of rollout | Basis |
|---|---:|---:|---|
| main actor+critic forward/sampling, 65,536 seats ×32 | 0.40 | 19% | 5.3 TFLOP at ~13–15 TFLOP/s effective; includes Gumbel sampling |
| opponent inference: default 20% pool `SnapshotActor` (6,554 seats/step) | 0.30 | 14% | eager uncompiled, full 37×24 `kv` cast to fp32, separate small batch; grows a lot if Nexto/QM enabled |
| `env.step` physics+obs+reward (TrainStepper) | 0.45 | 22% | graph-launched sequence: decode, step hot, CUB scan, scatter, cold, finalize/reset, obs; older RL entry path may be slower than profiled hot kernel |
| copies/pack: `pack_kv`, `buf.*.copy_`, `_packed_seat_obs`, Python | 0.15 | 7% | ~233 MB fp32 kv read + ~16 MB pack/write per step; many small ops |
| truncation sync + conditional full `model.value(terminal_obs)` | 0.45 | 22% | host sync every step; if **any** row truncates, full 65,536-seat forward (actor+critic) runs |
| `ReturnNormalizer` double-precision Python loop T=32 | 0.10 | 5% | ~T×several small kernels |
| other launch gaps / allocator / Python | 0.25 | 12% | residuals, compiled-call dispatch, dataclass/dict construction |

**Rollout code facts driving the recommendations.**

1. `TrainStepper.step` already does `cudaMemcpyAsync`, then either
   `cudaGraphLaunch(exec, stream)` of its captured `launch_sequence` (decode,
   step, finalize, obs, terminal_obs) or the same sequence as ordinary launches;
   `try_capture_graph` silently falls back and sets `graph_disabled_` on
   failure. **The env's internal launches are already graph-collapsed**; only
   `--cudagraphs` (TorchInductor graphs for the NN) is off.
2. `collect_rollout_fast` does `if env.collect_final_obs and
   bool(out.truncated.any()):` **inside the 32-step loop**. `bool(tensor.any())`
   is a device→host sync every step. When true, it runs
   `model.value(_seat_obs(env.terminal_obs))` over **all N arenas** (the
   compiled `value` still evaluates actor+critic). Truncation (225 steps since
   touch, or 900 steps) is rare per arena but `any` over 32,768 arenas is likely
   true on many steps.
3. `SnapshotActor.act` is eager and uncompiled; it uses `_seat_obs` (full
   37×24 `kv`, `.float()`) and is invoked on `n_pool = 0.2*N = 6,554` orange
   seats for at least the default pool path. Nexto (`n_nexto=0.1*N`) is
   TorchScript with a freshly allocated mask each call; QM (`n_qm=0.1*N`) runs
   an ONNX graph rebuilt in torch under `torch.vmap` every step. If either flag
   is active, these sit in the rollout loop, not in the loss.
4. The main policy forward evaluates both blue and orange seats for all N
   arenas, including orange seats whose actions are then overwritten by an
   opponent (20% by default; up to 40% with pool+Nexto+QM).
5. `ppo_minibatch_loss` does `b_q[idx].float()` and `b_kvp[idx].float()`:
   gather fp16 → write fp32 (~36 MB/MB for kvp+q) → autocast immediately casts
   to bf16 for the first Linear. 128 minibatches/update = ~7.2 GB of redundant
   casts/write traffic plus gathers.
6. `--cudagraphs` is off because it was **measured worse on L4**: "graphed
   PPO loss re-copies the whole advantage buffer per minibatch (0.63 vs
   1.05M/s e2e)" (comment in `parse_args`). Blanket re-enabling is not a
   recommendation; a fixed partial graph is.
7. `compute_gae` and `ReturnNormalizer.normalize_` are Python loops over T=32
   on GPU tensors; each step does a handful of small launches. With rollout
   2.1 s and PPO 2.1 s, even eliminating all of GAE/normalizer saves only a few
   percent of e2e; they are **not** where the 2× lives. Advantage normalisation
   is already a single GPU reduction over 2.1M floats.

---

## A. Verified reference table

All links were fetched in this session (arXiv API/HTML, OpenAlex/Crossref/DOI
publisher metadata, or official project pages). Numbers are the papers'
reported numbers on **their** hardware/workloads, not ours.

### A.1 GPU simulators, GPU-native RL environments, and environment engines

| Paper / system (authors) | Verified link | Reported mechanism and numbers | Applicability here |
|---|---|---|---|
| **Brax** — C. Daniel Freeman, Erik Frey, Anton Raichuk, Sertan Girgin, Igor Mordatch, Olivier Bachem (NeurIPS 2021 D&B) | https://arxiv.org/abs/2106.13281 | JAX engine + PPO/SAC/ES on same accelerator; whole training loop in one non-interrupted jitted function; millions of sim steps/s on a single accelerator for Ant; **Fig. 3: Brax PPO reaches locomotion in ~10 s vs ~half an hour for standard PPO** (10M steps, 5 seeds); for best PPO hyperparams **~75% of time is the environment** for Ant; SAC: 12% env, 10% replay, 78% SGD. | Keep the whole loop on device and avoid host round-trips (already mostly done). Even a very fast env leaves the learner as the bottleneck for tiny nets; both 50% stages matter. Its jitted-single-function approach is not directly available in PyTorch; partial graphs/overlap are the analogue. |
| **Isaac Gym** — Viktor Makoviychuk, Lukasz Wawrzyniak, Yunrong Guo, Michelle Lu, Kier Storey, Miles Macklin, David Hoeller, Nikita Rudin, Arthur Allshire, Ankur Handa, Gavriel State (tech report 2021) | https://arxiv.org/abs/2108.10470 | Physics and policy training both on GPU; direct physics buffers → PyTorch tensors with no CPU bottleneck; **2–3 orders of magnitude** improvement vs CPU-simulator + GPU-network RL. | This architecture is already in place (CUDA `TrainStepper` returns persistent tensor views). Remaining Python/opponent/sync work is what escapes the GPU-resident design. |
| **EnvPool** — Jiayi Weng, Min Lin, Shengyi Huang, Bo Liu, Denys Makoviichuk, Viktor Makoviychuk, Zichen Liu, Yufan Song, Ting Luo, Yukun Jiang, Zhongwen Xu, Shuicheng Yan (NeurIPS 2022) | https://arxiv.org/abs/2206.10558 | C++/thread-pool batched env execution; **1M frames/s Atari, 3M frames/s MuJoCo** env execution on a DGX-A100; 2.8× Python subprocess on a laptop; Atari Pong and MuJoCo Ant in ~5 min on a laptop. | CPU env engine; not a drop-in win for a GPU-resident sim. Lesson: envs must be batched in native code and not crossed by Python per-env. Already true for our `TrainStepper`, except Python-side pack/copy/reward/normalizer wrappers. |
| **Sample Factory / APPO** — Aleksei Petrenko, Zhehui Huang, Tushar Kumar, Gaurav Sukhatme, Vladlen Koltun, ICML 2020 | https://arxiv.org/abs/2006.11751 | Single-machine async: rollout workers, GPU policy workers, learner; double-buffered sampling; shared-memory FIFO; params updated in shared CUDA memory (<1 ms), **policy lag** analysed; PPO clipping **plus** V-trace. **Peak >10^5 FPS; Table 1 on 36-core CPU + one RTX 2080 Ti: pure sim 181,740 Atari / 322,907 VizDoom / 49,679 DMLab FPS; SampleFactory APPO 135,893 / 146,551 / 42,149 FPS; SeedRL 39,726 / 34,428 / 34,773; rlpyt PPO 68,880 / 73,544 / 32,948; RLlib IMPALA 22,440 / 12,391 / 13,932; DeepMind IMPALA 9,961 / 10,708 / 8,782. ~4× wall-time advantage over SEED on two VizDoom envs.** | Best direct evidence for decoupled rollout/learner overlap and for **bounded policy lag with off-policy correction**. Their workers are CPU sim + GPU learner; our sim is also on the GPU, so overlap efficiency is lower than their 4×. Also validates compiling/packing the sampler and keeping all actors in one batched GPU forward, and multi-policy workers (pool opponents). |
| **SEED RL** — Lasse Espeholt, Raphaël Marinier, Piotr Stanczyk, Ke Wang, Marcin Michalski, ICLR 2020 | https://arxiv.org/abs/1910.06591 | Centralised batched inference on accelerator + optimised communication; **reaches SOTA on Atari-57 three times faster in wall-time; 40–80% cost reduction** on considered scenarios; evaluated Atari-57, DeepMind Lab, Google Research Football. | Central inference is already one batched GPU forward per step. Its win comes when actors are remote/CPU and inference is under-batched; to benefit we must overlap that GPU inference/rollout with learning (R5), not merely move it into a separate process. |
| **IMPALA** — Lasse Espeholt, Hubert Soyer, Rémi Munos, Karen Simonyan, Volodymyr Mnih, Tom Ward, Yotam Doron, Vlad Firoiu, Tim Harley, Iain Dunning, Shane Legg, Koray Kavukcuoglu, ICML 2018 | https://arxiv.org/abs/1802.01561 | Decoupled acting and learning with **V-trace** importance-weighted off-policy correction; scales to thousands of machines; stable at high throughput. | Theoretical basis for tolerating stale/off-policy rollout data (R5). Without correction, APPO/AReaL-style overlap risks degrading quality. |
| **A3C** — Volodymyr Mnih, Adrià Puigdomènech Badia, Mehdi Mirza, Alex Graves, Timothy P. Lillicrap, Tim Harley, David Silver, Koray Kavukcuoglu, ICML 2016 | https://arxiv.org/abs/1602.01783 | Asynchronous actor-learners; best variant (A3C) surpasses SOTA Atari while training for half the time on a single multi-core CPU instead of a GPU. | Historical; asynchrony helps hide latency, but A3C's staleness and lack of trust region are why modern systems use PPO clipping/V-trace (IMPALA/APPO/AReaL). |
| **WarpDrive** — Tian Lan, Sunil Srinivasa, Huan Wang, Stephan Zheng (2021) | https://arxiv.org/abs/2108.13976 | End-to-end multi-agent RL on one GPU; runs simulations and agents in parallel; eliminates CPU↔GPU data copies; single in-place GPU data store; **2.9M environment steps/s with 2,000 envs × 1,000 agents in Tag, ≥100× a CPU implementation; near-linear scaling to many agents/envs**. | Strong evidence for killing residual copies/allocations/casts and batching all agents in one store. Our env already obeys this; R2/R3 remove the remaining CPU-side eager/cast/copy leaks. |
| **Madrona Engine** — Brennan Shacklett, Luc Guy Rosenzweig, Zhiqiang Xie, Bidipta Sarkar, Andrew Szot, Erik Wijmans, Vladlen Koltun, Dhruv Batra, Kayvon Fatahalian, ACM TOG 2023 | https://doi.org/10.1145/3592427 | Fully GPU-accelerated ECS for batched simulation; custom logic/data-oriented layout; **GPU speed-ups 2–3 orders of magnitude over open-source CPU baselines, 5–33× over strong CPU baselines on a 32-thread CPU; 3D hide-and-seek with rigid-body physics + ray tracing at >1.9M environment steps/s on a single GPU**. | Lesson for physics/env side: data-oriented SoA, coalesced batched work, GPU-friendly control flow. The supplied L4 profile already found the RL env's hot kernel occupancy/latency-bound; migrating `TrainStepper`'s RL path to those hot-subwarp kernels is R7. |
| **GPUDrive** — Saman Kazemkhani, Aarav Pandya, Daphne Cornelisse, Brennan Shacklett, Eugene Vinitsky, ICLR 2025 | https://arxiv.org/abs/2408.01584 | Built on Madrona; >**1M simulation steps/s**; observation/reward/dynamics in C++ lowered to CUDA, Python API. | Most direct "single GPU, million steps/s" existence proof; shows keeping obs/reward in lowered CUDA rather than Python. Our default Nexto obs/reward are already CUDA kernels; Python `PyRewards`/normalizer/opponents are the analogue of the leaks it avoids. |
| **Gigastep** — Mathias Lechner, Lianhao Yin, Tim Seyde, Tsun-Hsuan Johnson Wang, Wei Xiao, Ramin M. Hasani, Josh Rountree, Daniela L. Rus, NeurIPS 2023 | https://doi.org/10.52202/075280-0009 | Fully vectorizable JAX MARL environment; up to **one billion environment steps/s on consumer-grade hardware**; supports continuous/discrete actions, RGB/vector observations. | Sim-only ceiling. Confirms that vectorized/JIT-compiled accelerator sim can massively outrun a PPO learner; end-to-end target is set by the learner unless sim overhead is removed. Does not imply our RocketSim extension can hit 1B/s (complex contacts/BVH). |
| **Jumanji** — Clément Bonnet et al., ICLR 2024 | https://arxiv.org/abs/2306.09884 | JAX suite for combinatorial/general RL, accelerator execution; abstract claims speed/flexibility, no transferable end-to-end number extracted. | Context only: JAX-style whole-program compilation is not available for this C++/PyTorch trainer; supports keeping data on device. |
| **MuJoCo Playground (MJX)** — Kevin Zakka, Baruch Tabanpour, Qiayuan Liao et al., 2025 | https://arxiv.org/abs/2502.08844 | Built on MJX JAX physics + Madrona batch renderer; on-device physics/rendering; **most DM-Control tasks train in under 10 minutes on a single GPU; Go1 joystick in <5 min on 2× RTX 4090; most tasks minutes**; states on-device loop enables wide on-policy batches. | Evidence that keeping *everything* (sim, obs, reward, learning) on accelerator and wide on-policy batches yields large wall-time gains. For this trainer the missing pieces are overlap/removing host sync, not moving physics to JAX. |
| **PufferLib** — Joseph Suarez, 2024 | https://arxiv.org/abs/2406.12905 | Environment wrappers and fast vectorisation across CleanRL/SB3/Atari/Procgen/NetHack; abstract gives no throughput number. | Engineering/usability context only; no numeric claim used. |
| **TorchRL** — Albert Bou, Matteo Bettini, Sebastian Dittert, Vikash Kumar, Shagun Sodhani, Xiaomeng Yang, Gianni De Fabritiis, Vincent Moens, 2023 | https://arxiv.org/abs/2306.00577 | TensorDict-centred modular PyTorch RL library; benchmarked reliability/efficiency but abstract has no single transferable speed-up. | Context: library abstractions/TensorDict can add per-step Python overhead; our hand-rolled buffers avoid it; no speedup claimed. |
| **Tianshou** — Jiayi Weng, Huayu Chen, Dong Yan, Kaichao You, Alexis Duburcq, Minghao Zhang, Yi Su, Hang Su, Jun Zhu, 2021 | https://arxiv.org/abs/2107.14171 | Modular PyTorch RL library, MuJoCo benchmarks, online/offline; no systems speedup claim. | Context only; not evidence for a change here. |
| **CleanRL** — Shengyi Huang, Rousslan Fernand Julien Dossa, Chang Ye, Jeff Braga, 2021 | https://arxiv.org/abs/2111.08819 | High-quality single-file implementations; experiment tracking/scaling tools; no throughput claim. | Context only (code clarity/reproducibility for A/B tests). |

### A.2 Asynchronous / distributed RL and LLM-RL systems (mechanism transfer, not workload)

| Paper / system (authors) | Verified link | Reported mechanism and numbers | Applicability / caveat |
|---|---|---|---|
| **AReaL** — Wei Fu, Jiaxuan Gao, Xujie Shen, Chen Zhu, Zhiyu Mei, Chuyi He, Shusheng Xu, Guo Wei, Jun Mei, Jiashu Wang, Tongkai Yang, Binhang Yuan, Yi Wu, Wu Y et al., NeurIPS 2025 | https://arxiv.org/abs/2505.24298 | Fully asynchronous decoupling of generation from training; rollout workers continuously produce while training workers update on collected batches; workload balancing to **control data staleness**; staleness-enhanced PPO; **up to 2.77× training speed-up vs synchronous systems with same number of GPUs and matched or improved final performance** on math/code reasoning. | Strongest recent evidence that decoupled on-policy RL with bounded staleness can both speed up and preserve quality. It uses separate GPU pools for rollout/train; our single GPU can only hide the non-compute/host fraction of one stage behind the other. Hence R5 estimate is below 2.77×. |
| **HybridFlow / verl** — Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang, Yanghua Peng, Haibin Lin, Chuan Wu (EuroSys 2025; DOI 10.1145/3689031.3696075) | https://arxiv.org/abs/2409.19256 | Hybrid single-/multi-controller RLHF dataflow; 3D-HybridEngine actor resharding between training and generation with zero memory redundancy and reduced communication; **1.53×–20.57× throughput improvement** vs state-of-the-art baselines across RLHF algorithms. | Architectural evidence that decoupling/overlapping rollout (generation) and training is the main systems lever in modern RL. Gains come from eliminating resharding/communication and bubbles across many GPUs; tiny single-GPU MLP has no resharding analogue. Only the pipeline/overlap idea transfers. |
| **OpenRLHF** — Jian Hu, Xibin Wu, Wei Shen, Jason Klein Liu, Zilin Zhu, Weixun Wang et al., 2024–2025 | https://arxiv.org/abs/2405.11143 | Ray + vLLM + DeepSpeed + HF; simplified design, **1.22×–1.68× speed-ups** over SOTA frameworks at different model sizes; fewer lines of code. | Inference-engine/rollout orchestration win for large LLMs; not a FLOP or kernel win for a 1.26M-param MLP. Its "separate inference engine" pattern maps only to R5's separate actor process, whose benefit we cap because our whole rollout is already one batched GPU forward. |
| **SkyRL-Agent** — Shiyi Cao, Dacheng Li, Fangzhou Zhao, Shuo Yuan et al., 2025 | https://arxiv.org/abs/2511.16108 | Optimised **asynchronous pipeline dispatcher achieves 1.55× speed-up over naive asynchronous batching**; multi-turn LLM agent RL; >2× cost reduction to reach similar SWE-Bench Verified performance. | Supports pipelined/asynchronous dispatch over naive async batching; LLM tool-latency setting, not comparable FLOPs. No verified primary paper for the base "SkyRL-train" system was located in this pass; do not cite it as measured here. |
| **PPO** — John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov, 2017 | https://arxiv.org/abs/1707.06347 | Clipped surrogate objective enables **multiple epochs of minibatch updates** per sampled batch; balances sample complexity, simplicity, wall-time. | Baseline algorithm already implemented. Multiple passes are intentional sample reuse, not free throughput. |
| **What Matters In On-Policy RL? A Large-Scale Empirical Study** — Marcin Andrychowicz, Anton Raichuk, Piotr Stańczyk, Manu Orsini, Sertan Girgin, Raphael Marinier, Léonard Hussenot, Matthieu Geist, Olivier Pietquin, Marcin Michalski, Sylvain Gelly, Olivier Bachem, Google Research, 2020 | https://arxiv.org/abs/2006.05990 | >50 choices, >250,000 agents, five continuous-control MuJoCo tasks. Relevant verified findings: **multiple passes over experience are crucial for good sample complexity**; **increasing minibatch size did not hurt sample complexity in the tested range and should be increased for faster iteration**; **stale advantages hurt; recomputing advantages at the start of each pass partially mitigates and performs best**; more parallel envs can hurt sample complexity on some tasks yet usually speeds wall-clock; per-minibatch advantage normalisation "not too much" effect; separate value network better on 4/5; wider value nets no downside in their suite; GAE λ=0.9 good; PPO clipping 0.2–0.3 robust. | Directly informs R4: do **not** cut epochs for throughput without measuring return per env step; increasing minibatch may give modest wall-time gain; recompute GAE per epoch for quality at negligible cost. Caveat: continuous-control MuJoCo, not discrete 1v1 Rocket League; treat as prior to A/B test, not proof. |
| **Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO** — Logan Engstrom, Andrew Ilyas, Shibani Santurkar, Dimitris Tsipras, Firdaus Janoos, Larry Rudolph, Aleksander Madry, ICLR 2020 | https://arxiv.org/abs/2005.12729 | Code-level optimisations (reward/advantage normalisation, clipping, etc.) are responsible for **most of PPO's cumulative-reward gain over TRPO** and change algorithm behaviour; attribution is hard. | Caution for algorithmic throughput levers (fewer epochs, critic slimming, staleness): they change effective algorithm, not just speed. Keep normalization/clip/GAE semantics fixed when measuring systems changes. |
| **PyTorch 2** — Jason Ansel, Edward Z. Yang, Horace He, Natalia Gimelshein et al., ASPLOS 2024 | https://doi.org/10.1145/3620665.3640366 | TorchDynamo bytecode capture + TorchInductor (Triton GPU / C++ CPU) behind `torch.compile`; **2.27× inference and 1.41× training geometric-mean speed-up on NVIDIA A100 across 180+ real-world models**, beating six other compilers. | `torch.compile` is already on (default `--compile`), so this gain is already banked. It validates keeping compiled actor/critic/loss and extending compiled/static graphs to the still-eager `SnapshotActor`/loss sub-parts (R2/R3). |
| **TorchBeast** — Heinrich Küttler, Nantas Nardelli, Thibaut Lavril, Marco Selvatici, Viswanath Sivakumar, Tim Rocktäschel, Edward Grefenstette, 2019 | https://arxiv.org/abs/1910.03552 | PyTorch IMPALA (MonoBeast pure Python, PolyBeast C++ actors); on par with IMPALA on Atari; demonstrates async actor-learner with CPU actors. | Context for R5; CPU actors are not our setting. |

### A.3 Explicitly screened out or not verifiable (no numeric evidence used)

- **"Endor" (RL environment/runtime)**: no matching RL-systems paper was found
  via arXiv title/abstract search, OpenAlex or Crossref. The only matching
  arXiv title is *Endor: Hardware-Friendly Sparse Format for Offloaded LLM
  Inference* (Donghyeon Joo, Ramyad Hadidi, Soheil Feizi, Bahar Asgari,
  https://arxiv.org/abs/2406.11674), an unrelated LLM offloading format
  (1.70× OPT-66B, 1.78× Llama2-70B, up to 2.25×/2.37× with SSD→GPU transfer).
  **Excluded from RL evidence.** If "Endor" meant a specific new RL project, its
  primary source was not reachable in this pass.
- **PodRL**, **"Accelerated RL"**, **Megatron RL**, **NeMo-RL**, **Tinker**,
  **"zero-bubble async RL"**, **"GPU-based RL survey"**: no verified primary
  peer-reviewed paper / reported number was located under those names in this
  pass. They are not cited as evidence. "Zero-bubble pipeline" ideas are
  pipeline schedules for model parallelism and do not map onto a two-stage
  rollout/PPO loop with a single tiny model. Tinker/NeMo-RL are product /
  framework docs, not controlled published systems results found here.
- **Genesis**, **Newton**: project/vendor releases; no peer-reviewed primary
  paper with auditable numbers was verified here. Excluded from numeric
  evidence; their claimed throughput is not needed for any recommendation.
- **Gato/AlphaStar/OpenAI Five-style RL-for-games systems**, **DD-PPO**, etc.:
  not needed; they either rely on massive distributed infrastructure or don't
  isolate a single-GPU throughput mechanism transferable to this trainer.
- **CUDA Graphs vendor claims**: not used numerically. The only graph evidence
  used for L4 is the trainer's own MEASURED regression note and the code fact
  that `TrainStepper` already graph-captures its sequence. The general
  mechanism (collapsing many small kernel launches into one graph launch) is
  documented by PyTorch/NVIDIA; our quantitative predictions come from the
  code-specific cost model above.

---

## B. Prioritised changes for THIS trainer, with per-GPU e2e predictions

Predictions are standalone deltas versus the current trainer on the named GPU,
holding other things equal. `% e2e` is computed from the 2.10 s + 2.09 s stage
model: saving `Δs` seconds improves e2e throughput by `Δs / (4.19 − Δs)`.
Because the two stages are equal, a `δ` fractional speed-up of rollout alone
gives roughly `δ/2` e2e (exact: `1/(0.5+0.5(1−δ)) − 1`).

### B.1 Priority table

| ID | Concrete change (file/function) | Literature / measurement support | Predicted e2e Δ% **L4** | Predicted e2e Δ% **T4** | Predicted e2e Δ% **A100** | Effort | Risk / correctness | Validation on target GPU |
|---|---|---|---:|---:|---:|---|---|---|
| **R1** | **Remove per-step truncation host sync and full-batch `V(terminal_obs)` recompute** in `collect_rollout_fast` (`train_d3_1v1.py`). No `bool(out.truncated.any())` in loop. Best: copy only truncated rows' terminal obs into a compact device buffer asynchronously (atomic counter / fixed-capacity ring, fallback if overflow), then run a **value-only critic forward** once per update on those rows (skip actor trunk); or at minimum run critic-only on a static worst-case slice without host sync. Also drop unconditional `next_values[t].zero_()` (overwritten later). | Code facts §0.3(2) + WarpDrive/Brax/Isaac "no host sync / keep loop on device". Each `any().item` drains GPU pipeline; each true step adds a full forward (`value` calls `forward_all`). | **+4–10%** (mid 7) | **+6–14%** (mid 9; fp32 forward is heavier) | **+4–10%** (mid 7; sync latency relatively worse, forward cheaper) | S–M | **Low–Medium**: semantics must stay exact for truncated rows only (`terminated` never bootstraps). Overflow path must be correct. | Unit test: compare `next_values` on truncated rows vs old implementation to tolerance; assert zero host syncs via `torch.cuda.set_sync_debug_mode` or nsys; per-phase CUDA events (`profile_train.py`). |
| **R2** | **Stop running opponents eagerly inside the step loop**: (a) give `SnapshotActor` a compiled, static-shape, **packed-kv bf16/fp16** forward (same `_packed_seat_obs` path as main actor; optional CUDA graph since shape is fixed 6,554); (b) for Nexto preallocate the `[B,37]` mask and avoid repeated `.float().reshape` allocations; compile/graph the TorchScript actor if legal, otherwise batch only the active slice once; (c) for QM avoid rebuilding huge zeros tensors per step (`players = torch.zeros((m,8,56))`), hoist constants, compile/vmap once; (d) consider a single batched actor call for main+pool seats to remove the 6,554-seat eager pass. Opponents already sit outside the loss; keep them there and make them a single batched inference. | Sample Factory multi-policy workers / SEED centralised inference / PyTorch 2 compile gains for eager models. §0.3(3–4): default 20% pool seats run eager uncompiled on full fp32 `kv`; Nexto/QM add more if flags set. | **+3–9%** default (mid 6); **+10–25%** if Nexto+QM enabled | **+4–11%** default (mid 7); **+12–30%** with Nexto+QM (fp32 eager heavier) | **+5–13%** default (mid 8; small-batch launch overhead dominates more); **+12–28%** with Nexto+QM | M | **Low–Medium** for pool/Nexto; **Medium** for QM parity. Compiled/cudagraph output must be copied before next replay if values needed. | Instrument each opponent (`CUDA events` around `act_obs`/`act`/`observe`/`reset_where`). Action/logit parity vs eager on fixed obs; then e2e A/B with same opponent flags. If opponents are disabled entirely, gain is 0; hence always report configuration. |
| **R3** | **Clean the PPO minibatch data path and graph only static-shaped regions.** In `ppo_minibatch_loss`: gather fp16/bf16 directly into preallocated static minibatch buffers (or index-select into fp16) and let the first Linear autocast; remove `.float()` round-trip for `b_q`, `b_kvp` and avoid fp32 `mb_obs`. If using CUDA graphs, copy **only** `idx`/targets (or gathered MB tensors) into static graph inputs outside the graph; never re-copy the 2.1M-element advantage/return buffers per minibatch. Keep `--cudagraphs` default off; add a separate opt-in `--ppo-cudagraph` only after A/B shows a win. | PyTorch 2 compiled graphs; memory-traffic arithmetic §0.3(5); trainer's MEASURED note that whole-buffer recopy made graphs 0.63 vs 1.05M/s. | **+3–10%** (mid 6; dtype part ~+1–3, fixed graphs ~+1–7) | **+2–8%** (mid 5; fp32 cast waste may be larger, graphs less mature on sm_75) | **+4–14%** (mid 8; launch overhead of many small MB ops is more exposed on 108-SM A100) | S–M (dtype) / M (partial graph) | **Low** for dtype cleanup; **Medium** for graphs (must A/B, memory pool capture). | `tools/profile_train.py` per-MB time and `nsys` kernel count; bitwise/tolerance check of loss/kl on same batch; one full update e2e A/B; reject graph if not faster. |
| **R4** | **Algorithm-level schedule, quality-gated**: (a) try `--minibatch-size 65536` (maybe `131072` on A100) and tune LR/epochs; expect only modest throughput gain because dense FLOPs are unchanged; (b) **recompute GAE/returns at the start of each epoch** (currently once before both epochs) to avoid stale advantages per What Matters; cost is negligible (<1% e2e); (c) keep `epochs=2` as default. Do not reduce epochs for throughput without measuring returns-to-target. | What Matters §3.5: multiple passes crucial; larger minibatch did not hurt sample complexity in tested range and should be raised for faster iteration; stale advantages hurt, per-pass recompute best. Implementation Matters: these are algorithmic changes with real behaviour impact. | **+0–5%** (mid 2.5) for larger MB; GAE recompute **−0.5–0%** cost with expected quality upside | **+0–4%** (mid 1.5); GAE recompute ~−0.5% cost | **+1–7%** (mid 3; A100 saves more launch/optimizer overhead) | S | **Medium** quality: fewer optimizer steps per sample at same epochs; may need LR/epoch adjustment; all changes must be compared on eval curves over equal env steps and wall-clock, multi-seed. | Fixed-seed runs: reward/win-rate vs env steps and vs wall minutes; monitor KL, clip-fraction, pg/vf/ent; acceptance only if time-to-quality improves. |
| **R5** | **Overlap rollout and PPO with bounded staleness (the decisive lever).** Double-buffer `RolloutStorage` (~+1.2 GB) and keep a separate inference copy of weights. While the learner runs PPO epochs/minibatches on buffer A, an actor thread/process/stream runs the next rollout into buffer B from the frozen inference weights; then swap. Start with **one-update lag** or tighter: refresh actor weights every K minibatches (K≪128) to bound policy lag in gradient steps, not whole updates. Use PPO clipping already present; if KL/discard rises, add V-trace/IS correction (APPO) or staleness-aware clipping/advantage as in AReaL. On CUDA, use separate streams and, if needed, MPS/green contexts for true concurrency; if Python GIL/IPC dominates, separate actor process with CUDA IPC/shared pinned staging for compact buffers only. | Sample Factory/APPO (full decoupling, policy lag analysis, 4× wall-time on CPU-sim + GPU learner), SEED (3× Atari wall-time), AReaL (2.77× async vs sync same GPUs, matched/improved quality), HybridFlow/verl/OpenRLHF/SkyRL-Agent (pipeline/decoupling is the dominant systems lever). Caveat: all multi-worker/multi-GPU examples; single-GPU overlap can only hide non-GPU-saturated time. | **+29–70%** (mid ~48%; equivalent to hiding ~45–82% of the shorter stage, mid ~65%. When combined with R1–R3, central efficiency ~0.7 yields ~1.0M/s; see §C) | **+20–50%** (mid ~32%; fewer SMs + fp32 makes both stages compute-heavier, lower hiding efficiency; R6 raises headroom by making NN compute cheaper) | **+35–85%** (mid ~55%; rollout relatively host/launch/eager-bound, PPO much faster on A100, so PPO hides well behind rollout and both share 108 SMs) | **High** | **Medium–High**: staleness quality risk; data races on weights/buffers; GPU memory +1.2 GB; double-buffered epoch/minibatch loop changes update semantics; concurrent kernels may slow each other or fail to co-schedule. T4 VRAM headroom is smallest. | `nsys` timeline: overlap fraction = (duration where rollout and PPO kernels co-execute)/(shorter stage); e2e throughput at fixed wall time; **matched-seed quality** curves vs synchronous baseline; monitor approx_kl, clip fraction, ratio mean/max, eval metrics at updates 25/50/...; sweep lag K/update and overlap on/off. |
| **R6** | **T4-only numeric fast path: fp16 AMP with dynamic loss scaling for PPO and fp16/autocast inference for rollout** (since `bf16` unsupported -> currently fp32). Test `torch.amp.GradScaler` + `autocast("cuda", dtype=torch.float16)` for training; keep normalisation/GAE/loss reductions fp32. Alternative if compile/fp16 unstable on Turing: leave rollout fp32 but fp16 the large first and hidden matmuls only. | Hardware fact T4 sm_75 lacks bf16; trainer code falls back to fp32; T4 Tensor Cores support fp16. PyTorch 2/compile gains assume working reduced precision; without it T4 is compute-disadvantaged. | n/a (already bf16) | **+15–35%** standalone (policy rollout forward + PPO matmuls; bigger if PPO dominates on T4) | n/a (already bf16) | M | **Medium** numerical: overflow/underflow, GradScaler tuning, LayerNorm/softmax stability; validate KL/loss parity and learning curves. | Track GradScaler scale, skipped steps, inf/nan counts; compare loss/KL per batch fp16 vs fp32; eval curves multi-seed; benchmark with `--no-bf16` vs fp16 flag on T4 only. |
| **R7** | **If profiling confirms `env.step` is ≥20% of rollout: migrate the RL `TrainStepper` step/obs path onto the optimized hybrid hot-subwarp/SoA physics kernels and staged/fused obs from the L4 profile work** (currently `rl_step_hot_kernel`/`rl_step_cold_kernel` load full per-arena state per thread in the older path; `PROFILE_REPORT` shows the newer hot kernel at ~38M agent-steps/s standalone). Also fold per-step reward/history/obs writes into that graph rather than extra passes. | Madrona ECS/data-oriented design; profile report (38M agent-steps/s standalone at large N, hot kernel occupancy/latency-bound); GPUDrive >1M steps/s with lowered C++ obs/reward. **Caveat:** profile report profiled older `rlch` harness, not guaranteed identical to current `TrainStepper`. | **+5–14%** (mid 9) at mid env-share; **~+0–4%** if env <10% of rollout | **+4–11%** (mid 7) | **+6–15%** (mid 9; more SMs/bandwidth favor optimized hot kernels) | M–H (CUDA C++ parity work) | **Medium**: bit-level physics parity (`hot_cold_identity`, oracle tests), graph capture with CUB scan must succeed; avoid duplicating another agent's work; only do after profile confirms env share. | `nsys`/CUDA events around `env.step` and sub-kernels; confirm graph capture not disabled; compare state/obs parity vs current path; measure rollout with/without. |
| **R8** | **Larger N (`--count 65536`, maybe 131072) where VRAM/SM count allow** to amortize per-step fixed Python/launch/sync overhead; keep `T=32` or higher only for GAE quality, not throughput. T4: stay at N=32768 or check OOM (16 GB; each rollout buffer ~1.2 GB at 32k, doubling N doubles activation/env/buffer memory). A100 40/80 GB is the natural target. Also consider fewer, larger minibatches when N doubles. | WarpDrive near-linear scaling to many envs/agents; What Matters: more parallel envs usually faster wall-clock (can hurt sample complexity); Brax wide batches. §0.3 buffer size. | **+1.5–5%** (mid 3; L4 24 GB fits, but more work may not raise clock-limited efficiency much) | **+0–3%** (mid 1; VRAM-limited; possible OOM, prefer not) | **+4–12%** (mid 7; host overhead amortized over 2× work, 108 SMs underfilled at 32k in tiny MLP launches) | S (CLI/memory sizing) | **Medium**: OOM, larger update batch changes optimization dynamics, more VRAM may reduce OS headroom; with N doubled and fixed minibatch, PPO iterations double (same FLOPs/sample), so only rollout fixed overhead and GEMM efficiency improve. | N sweep at fixed GPU power state: rollout M/s, PPO ms/MB, e2e; sample-efficiency curves at equal env steps and equal wall time; monitor VRAM `torch.cuda.max_memory_allocated`. |
| **R9** | **Optional quality-risked lever if overlap is weaker than expected:** reduce PPO work algorithmically, e.g. `epochs=1` (halves PPO fwd+bwd FLOPs; ideal e2e +33% before overlap; with optimized P=1.7 -> e2e from ~0.65 to ~0.8M/s alone, and after overlap pushes central above 1.0) or slim critic (e.g. 256×2 instead of 384×2, ~+10–25% e2e by FLOP reduction). Also adaptive epochs: 1 epoch early when easy, 2+ later. | PPO clipping permits multiple epochs; What Matters says multiple passes are crucial for good sample complexity; wider value nets had no downside and separate critic helped on 4/5 tasks. Implementation Matters warns these change behaviour. | epochs 2→1 ideal **+25–33%** e2e throughput; critic slim **+10–25%**; realized time-to-quality may be worse | epochs 2→1 **+20–35%** (PPO share likely ≥50); critic slim +10–20% | epochs 2→1 **+15–25%** (PPO is cheaper/more saturated share lower? if PPO faster, saving smaller share); critic slim +8–18% | S (epochs) / M (arch) | **High** quality: fewer gradient steps per sample; critic under-capacity biases advantages; not recommended as default systems fix. | Only accept if multi-seed time-to-eval-target improves or ties, not steps/s alone; track explained variance/value loss, KL, win-rate; togglable flag. |

### B.2 Per-GPU synthesis of the table

- **L4 (primary measured):** PPO is near a power/FLOPs floor (~15 TFLOP/s effective inferred); pure-launch micro-optimisations R3/R4 are modest (+3–14% combined). Biggest low-risk rollout wins R1/R2 and conditional R7; **overlap R5 is the only lever with enough range to reach 2×**. R9 can close the gap but trades quality. CUDA graphs on L4: keep off by default; rollout graph historically gave no gain, full PPO graph lost 40% due to whole-buffer recopy. fp16/bf16 already on; no R6.
- **T4 (sm_75, fp32 fallback):** NN compute is relatively heavier, so R1 (removes a full extra forward), R2 (eager fp32 opponents) and **R6 fp16 AMP (+15–35%)** are the high-value items. Fewer SMs make overlap less efficient; 16 GB/4 MB L2 argue against large N or L2 tricks. `torch.compile` on Turing is usable but Triton codegen/maturity should be A/B tested; graphs supported but less beneficial. Expect T4 to need R6 + R1/R2 + R5 to approach 2×; without R6 likely below L4 relative speed-up.
- **A100 (sm_80, 108 SMs, huge bandwidth):** per-step Python/C++/launch/sync/eager-opponent overhead is a larger fraction. R1/R2/R3(graph)/R8(64k N) and especially R5(overlap) have the largest relative payoffs; pure PPO FLOP tweaks R4 are smaller. CUDA graphs and full `torch.compile` are well-supported and most likely to deliver the launch-overhead savings that L4 did not. PPO can hide behind rollout or vice versa; with both stages fast, target 2× is more likely on A100 than L4, provided N is raised enough to keep 108 SMs busy per kernel (otherwise launch overhead dominates even more).

### B.3 Candidate directions evaluated and rejected / deprioritised

| Candidate | Verdict and evidence | Predicted e2e Δ% (L4 / T4 / A100) |
|---|---|---|
| **L2-resident rollout buffers** | Reject. `RolloutStorage` is ~1.20 GB vs L2 48 MB/40 MB/4 MB. Even 2 dense epochs of reads (~2.3 GB) cost only ~8 ms at L4 DRAM peak and ~1 ms at A100; caching cannot save the 2.1 s PPO. | **~0–1%** all GPUs. |
| **Distributed/offloaded GAE or reward normalisation** | Reject offload. Both are already on GPU and tiny. CPU offload of 1.2 GB buffer at PCIe bandwidth costs tens of ms each way and adds sync; not worth it. Fusing/compiling GAE+normalizer into fewer kernels can save only their own small share. | GAE/normalizer kernel fusion: **+0.5–2%** (mid ~1%) L4/T4; **+1–3%** A100; offload is negative. |
| **Decoupled policy inference as a separate action-server process (without weight-overlapped rollout)** | Already centralised/batched inline; separate process adds IPC copies of 233 MB fp32 Nexto `kv`/obs per step or requires CUDA IPC zero-copy engineering. Alone no win; only justified as part of R5. | **~0%** alone (+/− IPC cost). |
| **Capturing/merging the 32 per-step launches as one rollout graph** | Env already self-graphs its decode/step/finalize/obs sequence. Whole-step graph blocked by host sync (`truncated.any`), data-dependent opponent slices, dynamic random sampling and changing buffer slice addresses. After R1/R2, remaining gain mostly from removing Python dispatch; L4 measured rollout graph no gain. On A100 more plausible but still behind R5. | **+0–3%** L4, **+0–4%** T4, **+4–12%** A100 if actor+env merged; otherwise ~0. Effort high. |
| **Splitting actors/trainers statically across the 58 SMs or GPU processes** | No literature supports static SM partitioning of a single tiny model as a win by itself; it shrinks each stage's resources. Only dynamic co-scheduling/overlap (R5) fills idle issue slots. Process split for concurrency is an implementation detail of R5. | Static split alone **~0 to −20%**; dynamic overlap captured in R5. |
| **Batching decisions / multi-step actions (action repeat)** | Not supported by the RL-systems literature reviewed; changes the MDP/control latency and action distribution. `ticks=8` already batches physics ticks per decision (1/15 s); making policy decisions every 2nd step would halve policy forwards/GAE length but likely harm dribble/aerial control. Out of scope quality tradeoff. | Potential raw throughput large (+15–35% if policy-forward-bound) but **not recommended without RL-quality study**. |
| **Reducing PPO epochs or critic width as a "systems optimisation"** | Not rejected outright, but not a safe systems win: PPO multiple passes and wide/separate critic are quality-positive in What Matters; Implementation Matters shows such changes alter learning. Move to R9 only. | See R9; quality risk high. |
| **Increasing T (32→64, `--high-vram`) for throughput** | Doubles samples/update and PPO minibatches; per-sample launch/forward cost unchanged. Only amortises per-update fixed costs (randperm, logging, W&B, eval/checkpoint cadence, a few GAE loops) which are ≪1% of update. May improve GAE horizon/quality but doubles memory and update latency. Not a throughput lever. | **~0–2%** e2e; quality-only knob. |
| **Hardware power/vendor setting** | L4 72 W/T4 70 W caps are fixed on Colab; restart boost is state-dependent. Reducing FLOPs/traffic is the only portable way to raise throughput under the cap. | Not a separate code change. |

---

## C. Cumulative estimate: from 0.50M/s toward ≥1.0M/s on L4

### C.1 Stage model (L4, measured baseline)

`R0 = 2.10 s/update`, `P0 = 2.09 s/update`, `T0 = 4.19 s`, rate `0.500M/s`.
For each change, a predicted e2e `g%` is converted to fractional stage
reduction `δ = g% * T0 / stage`. Reductions are applied multiplicatively as
overlap-aware savings on the same stage (not added percentages). `Low` and
`High` use the low/high ends of R1–R4 and R8; `Mid` uses midpoints.

### C.2 Sequential (no async overlap yet) — low-risk stack R1+R2+R3+R4+R8

| Scenario | Rollout after R1,R2,R8 | PPO after R3,R4 | Update time | Predicted e2e rate | Speed-up |
|---|---:|---:|---:|---:|---:|
| Low | 2.10 × (1−.080)(1−.060)(1−.030) = **1.76 s** | 2.09 × (1−.060)(1−0) = **1.97 s** | **3.73 s** | **0.56M/s** | 1.13× |
| Mid | 2.10 × (1−.140)(1−.120)(1−.060) = **1.49 s** | 2.09 × (1−.120)(1−.050) = **1.75 s** | **3.24 s** | **0.65M/s** | 1.29× |
| High | 2.10 × (1−.200)(1−.180)(1−.100) = **1.24 s** | 2.09 × (1−.200)(1−.100) = **1.51 s** | **2.75 s** | **0.76M/s** | 1.53× |

Adding conditional **R7** (env kernel migration, if profile shows env share ≥20%):

| Scenario | Rollout incl. R7 | PPO | Update time | Predicted e2e rate | Speed-up |
|---|---:|---:|---:|---:|---:|
| Low | 1.76 × .90 = **1.59 s** | 1.97 s | **3.55 s** | **0.59M/s** | 1.18× |
| Mid | 1.49 × .82 = **1.22 s** | 1.75 s | **2.97 s** | **0.71M/s** | 1.41× |
| High | 1.24 × .72 = **0.89 s** | 1.51 s | **2.40 s** | **0.88M/s** | 1.75× |

**Conclusion for sequential-only:** even the optimistic sequential stack
reaches only ~0.88M/s and the central case ~0.65–0.71M/s (**~1.3–1.4×**).
Micro-optimising launches, copies and env kernels alone is **not sufficient
for a robust 2×**. This is consistent with the roofline: PPO alone needs ~2.1 s
at ~15 TFLOP/s effective on a 72 W L4; saving 10–20% of it leaves ~1.7 s plus
rollout ~1.2–1.5 s.

### C.3 Recommended stack: add R5 bounded-staleness overlap

Model overlap as hiding a fraction `e` of the shorter improved stage:
`T_overlap = R + P − e * min(R, P)`. Standalone R5 predictions on the equal
split correspond to `e ≈ 0.45 / 0.70 / 0.82` for low/mid/high L4
(`1/(1−e/2) − 1 = +29% / +54% / +70%`). Evidence from APPO/AReaL shows full
decoupling can hide much more across separate workers/GPUs; single-GPU sharing
is why we cap L4 `e` at 0.82 and make mid ~0.70 rather than ~1.0.

| Scenario (with R7) | R improved | P improved | Overlap efficiency `e` | `T = R+P−e·min(R,P)` | Predicted e2e rate | Speed-up vs 0.500M/s |
|---|---:|---:|---:|---:|---:|---:|
| Low | 1.59 s | 1.97 s | 0.45 | 3.56 − 0.72 = **2.84 s** | **0.74M/s** | 1.48× |
| **Mid (central)** | 1.22 s | 1.75 s | **0.70** | 2.97 − 0.86 = **2.11 s** | **0.99–1.00M/s** | **~1.98–2.0×** |
| High | 0.89 s | 1.51 s | 0.82 | 2.40 − 0.73 = **1.67 s** | **1.26M/s** | 2.52× |

Without R7 (if env is not a meaningful share), central intermediate is
`R=1.49 s, P=1.75 s, e=0.70 -> T=2.20 s -> 0.95M/s (~1.9×)`; adding a modest
R4 schedule gain or R9 can recover the missing few percent. With R3/R4 at
their high end and `e=0.75`, even no-R7 gives ~1.2M/s.

**Recommended stack (ordered):**

1. **R1** remove truncation host sync + full-batch terminal value forward.
2. **R2** compile/pack/batch opponents (pool always; Nexto/QM if used).
3. **R3** remove fp16→fp32→bf16 round-trip and graph only static PPO
   minibatch core; verify profitable before enabling.
4. **R7** only after profiling confirms env share: move RL env onto optimized
   hot kernels/graph.
5. **R8** larger N on A100/where VRAM allows; keep T=32.
6. **R5** bounded-staleness rollout/PPO overlap with double-buffered storage,
   separate inference weights, and weight refresh every K minibatches to keep
   policy lag well below one full update if quality drops. Validate KL/clip
   fraction and multi-seed eval curves; add V-trace/IS or staleness-aware
   clipping only if needed.
7. **R4** moderate minibatch/LR tuning and per-epoch GAE recompute as
   quality-gated. **T4:** add **R6 fp16 AMP** before/with the above.
   **R9** (epochs 2→1 or critic slimming) is a reserve lever if overlap
   efficiency lands below ~0.6 on L4; it trades sample efficiency/quality.

**Expected total:** central **~2.0× on L4 (≈1.0M/s, range 0.74–1.26M/s,
~1.5–2.5×)**, conditional on measuring high overlap efficiency from
complementary low-occupancy physics/eager-opponent gaps and saturating PPO
kernels. Sequential-only ceiling ~1.3–1.5× central (~0.65–0.76M/s); overlap is
the make-or-break component. On **A100** the same stack is predicted to exceed
2× with more margin (overhead share larger; overlap more effective; larger N
and graphs pay off). On **T4**, fp16 AMP (R6) is needed to get comparable
relative gains; without it expect ~1.5–1.9× at best and more compute pressure.

### C.4 Validation plan (so estimates become measurements)

1. **Instrument first** (cheap, no code-path change): CUDA events around
   `env.step`, main `act_and_value`, each opponent, `pack_kv`+buffer copies,
   truncation branch, normalizer; and around each PPO sub-phase
   (`profile_train.py` already exists; update its net defaults to current
   `n_blocks=2`/critic=384 and add opponent/normalizer timers). Record GPU clock
   and power (`nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv -l 1`)
   alongside readings to separate restart/DVFS effects from code effects.
2. **Reproduce baseline at matched state:** run ≥3 updates warm-up, report
   mean/min over several updates; ignore "right after restart" values.
3. **A/B each change on L4 first**, using same seed and opponent flags; keep a
   fixed evaluation checkpoint set to compare quality.
4. **Overlap A/B is the critical experiment:** measure actual kernel
   co-execution fraction with `nsys`; sweep `e` indirectly via lag K and
   streams/processes; compare matched-wall-time eval metrics against
   synchronous baseline, not just steps/s.
5. **Only then port to A100/T4:** on T4 validate fp16 AMP stability; on A100
   sweep N=32768/65536/131072 and confirm graph/overlap gains at the larger
   batch where kernels actually fill 108 SMs.

---

## D. Concise answer to the research question

The literature's consistent message is: GPU-native physics (Isaac Gym, Brax,
WarpDrive, Madrona, GPUDrive, MJX) removes CPU simulation and copies; once the
sim is on GPU and fast, the remaining wall-time is (i) residual host syncs,
eager/mismatched sub-batches, copies/casts and launch gaps inside the RL loop,
and (ii) the learner itself. Small nets on a power-capped L4 make PPO a
FLOP/power-bound ~2.1 s stage and rollout a bundle of low-occupancy physics,
tiny MLP launches, an eager opponent sub-batch and a per-step sync. Low-risk
cleanups (R1–R4, R7, R8) recover roughly **1.3–1.5×**, not 2×. Modern
asynchronous RL (APPO/Sample Factory, SEED, AReaL, HybridFlow/verl) shows the
large win comes from decoupling rollout and learning with bounded staleness
and correction. On one GPU that win is bounded by how much of the shorter
stage is non-compute/host/latency-bound, which is why the L4 prediction is
wide (+29–70% standalone) and requires `nsys` validation. Recommended stack:
R1 → R2 → R3 → R7(if measured) → R8 → R5 (+R4 quality-neutral tuning; T4 adds
R6 fp16 AMP; reserve R9). Predicted L4: ~0.74M/s low, **~0.99–1.05M/s central
(~2×)**, ~1.26M/s high; A100 likely ≥2× with overlap/larger N; T4 needs fp16
AMP to join that range.
