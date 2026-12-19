# GPU systems / low-latency ML literature for making the StrikerNet PPO step fast on L4, T4 and A100

Author: gpu-opt-lit (subagent). Date: 2026-12-19. Scope: published papers and authoritative docs + roofline
arithmetic mapped to the exact trainer in `E:\rl-bot\unlabeled` (read-only; branch state as of this date).

**Conventions.** Every number is tagged **MEASURED** (from the user's brief / repo comments / fetched paper) or
**ESTIMATE** (my calculation or judgement, never run on a GPU from this Windows box). All URLs were fetched
during this session (HTTP 200, title checked); the only searched items that could not be verified are listed in
the last section and are deliberately *not* cited.

---

## 0. Executive answer

1. **The "recopy bug" is quantitatively real and large.** `ppo_minibatch_loss` takes the *whole* update's
   buffers (`b_q` 134 MB, `b_kvp` 1,015 MB, `b_act` 16.8 MB, `b_logp/b_adv/b_ret` 8.4 MB each) as graph inputs
   and does the gather `b_q[idx]` *inside* the compiled/graphed region. PyTorch's cudagraph trees copy every
   non-static input into static placeholders on **every replay** (`_copy_inputs_and_remove_from_src` ->
   `torch._foreach_copy_`). That is **1,199.8 MB copied per minibatch -> 2.40 GB DRAM read+write -> >= 8.0 ms
   per 17.3 ms step on a 300 GB/s card -> >= 1.02 s extra per update (L4/T4)** [ESTIMATE from code + PyTorch
   source], which matches the repo's measured 0.63 vs 1.05 M/s e2e regression [MEASURED, repo comment].
   Hoisting `index_select`/cast outside the graph cuts graph inputs to the 18.0 MB gathered minibatch (67x less).
2. **But fixing it does not make CUDA graphs a big L4 win by themselves.** Graphs only remove CPU dispatch and
   inter-kernel bubbles. With ~80-120 kernels per step already queued behind 17.3 ms of GPU work, the ceiling of
   "graphs alone" is the host+launch gap, plausibly **0.3-1.0 ms/step -> +1% to +3% e2e on L4** [ESTIMATE];
   larger on A100 (faster GPU, same CPU: +3% to +11% e2e) [ESTIMATE], negligible on T4's fp32 path.
3. **The dominant L4/A100 levers are kernel efficiency and data movement, not launch count**: (a)
   `max-autotune-no-cudagraphs` / epilogue fusion + Triton GEMM templates (PPO -10..-25% -> e2e +5..+14%);
   (b) fused LayerNorm+Linear / SiLU-epilogue kernels (PPO -5..-13%); (c) optional algorithmic lever: the critic
   is **66.5% of all forward MACs**, shrinking critic width 384->256 cuts PPO FLOPs 34.8% (learning-risk, not free).
4. **T4 is a different machine: fp32 path, no BF16/TF32 Tensor Cores.** Switching T4 to **FP16 autocast +
   GradScaler** lowers the PPO compute floor from 30.4 ms/step (8.1 TFLOPS) to 3.79 ms/step (65 TFLOPS), an 8x
   compute-headroom lever; predicted PPO time -75..-87% -> **e2e +110% to +156% at f_PPO=0.7** [ESTIMATE]. This
   dwarfs every other T4 change. T4 also needs a compile-support check: current Triton main documents
   Compute Capability 8.0+ only, so `torch.compile` may not work on sm_75; run eager FP16 there if so.
5. **L4 2x e2e is not reachable from PPO work alone.** With rollout fixed at 1.978 s/update, even PPO at 100%
   dense-BF16 peak (2.04 ms/step -> 0.261 s) gives only **0.938 M/s (+87%)**. At a realistic 30% of peak
   (6.8 ms/step -> 0.87 s) e2e is ~0.73 M/s (+47%). Reaching 1.0 M/s needs rollout time <= 2.097 s - PPO time,
   i.e. rollout work **and** PPO work. Physics/rollout is another subagent's scope; here we only bound what the
   policy contributes to rollout (its forward+sampling is <= ~6.6% of rollout time on L4 [ESTIMATE]).
6. **PDL is unavailable on all three GPUs** (CUDA guide: "Available starting with devices of compute capability
   9.0"). Conditional graph nodes exist for data-dependent control flow; our PPO loop is static, so they do not
   help. Persistent megakernel results (Ada-MK, Mirage, TK/VDCores) are real on Ada/Hopper but target LLM decode
   with thousands of launches per token; our step is a 16-GEMM MLP, where targeted fusion captures most of it.

---

## 1. Target GPUs and specs (verified)

| Spec | NVIDIA L4 | NVIDIA T4 | NVIDIA A100 40 GB PCIe / SXM | NVIDIA A100 80 GB PCIe / SXM |
|---|---|---|---|---|
| Architecture / CC | Ada AD104, sm_89 | Turing TU104, sm_75 | Ampere GA100, sm_80 | Ampere GA100, sm_80 |
| SMs | 58 (brief) | 40 (derived: 2,560 CUDA cores / 64; datasheet lists cores, not SMs) | 108 (Ampere whitepaper) | 108 |
| Tensor Cores | 4th-gen | 320 (datasheet) | 3rd-gen | 3rd-gen |
| Dense BF16 Tensor | **121 TFLOPS** (242 shown *with sparsity*, half without) | **none** (no native bf16) | **312 TFLOPS** (624 with sparsity) | 312 TFLOPS |
| Dense FP16 Tensor | 121 TFLOPS | **65 TFLOPS** (mixed FP16/FP32 accumulate) | 312 TFLOPS | 312 TFLOPS |
| Dense TF32 | 60 TFLOPS (120 with sparsity) | **none** | 156 TFLOPS | 156 TFLOPS |
| FP32 (SIMT) | 30.3 TFLOPS | 8.1 TFLOPS | 19.5 TFLOPS | 19.5 TFLOPS |
| Memory | 24 GB GDDR6, 300 GB/s | 16 GB GDDR6, 300 GB/s (datasheet) / 320+ GB/s (product page) | 40 GB HBM2, 1,555 GB/s | 80 GB HBM2e, 1,935 GB/s PCIe, 2,039 GB/s SXM |
| L2 | 48 MB (brief) | 4 MB (commonly reported; not printed in the datasheet I fetched - confirm with `torch.cuda.get_device_properties`) | 40 MB (whitepaper) | 80 MB (commonly reported; not in the product brief I fetched - confirm on device) |
| TDP | 72 W | 70 W | 250 W PCIe / 400 W SXM | 300 W PCIe / 400 W SXM |
| Native mixed-precision recipe | bf16 autocast (or fp16) | fp16 autocast + GradScaler | bf16 or fp16 autocast; TF32 for fp32 matmuls | same |

Sources: NVIDIA L4 product page (https://www.nvidia.com/en-us/data-center/l4/), T4 datasheet
(https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet.pdf), T4 page
(https://www.nvidia.com/en-us/data-center/tesla-t4/), A100 datasheet r4
(https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf),
A100 80GB brief (https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/a100-80gb-datasheet-update-nvidia-us-1521051-r2-web.pdf),
Ampere whitepaper (https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf),
PyTorch AMP docs (https://docs.pytorch.org/docs/2.16/amp.html). Note the L4 footnote: values marked * are shown with
sparsity and are one-half without; the dense L4 BF16 peak is 121 TFLOPS, not 242. Colab assigns one of these SKUs
dynamically; the 80 GB SKUs add bandwidth and L2, not Tensor throughput. The 40 GB SKUs are 1555 GB/s whether PCIe or
SXM; only TDP differs.

**Trainer AMP selection as written** (`tools/train_d3_1v1.py:629-637`): sets
`torch.backends.cuda.matmul.allow_tf32 = True` and `cudnn.allow_tf32 = True` unconditionally, then
`amp_dtype = torch.bfloat16` only if `torch.cuda.is_bf16_supported()`. On T4 that call is ambiguous across
versions: PyTorch's implementation (checked in torch 2.15 source `torch/cuda/__init__.py`) returns True if
`major >= 8`, else if `including_emulation=True` (the default) it only checks that a bf16 *tensor* can be
created - which succeeds on Turing via software emulation. `torch.autocast("cuda", dtype=torch.bfloat16)`
also checks the same function and raises only if it returns False. So on T4 the code either runs pure fp32
(if the check returns False on that build) or runs a **non-Tensor-Core emulated bf16** path with extra casts;
in neither case does it use the 65 TFLOPS FP16 Tensor Cores. Either way the T4 recommendation is the same:
pick fp16 explicitly for CC < 8.0 and wrap the loss in GradScaler. `allow_tf32=True` is a harmless no-op on
T4 (no TF32 hardware) and irrelevant to the bf16/fp16 matmuls on L4/A100.

---

## 2. The trainer's compute and traffic model [ESTIMATE arithmetic from `python/rl_arch.py` + trainer]

### 2.1 Parameters and FLOPs

StrikerNet (d_model 256, d_pad 96, 2 actor blocks; critic d_model 384, critic d_pad 96, 2 critic blocks; separate
encoders and heads):

- Parameters: actor 424,762 + critic 840,289 = **1,265,051** (1.258 M linear + 6,784 LayerNorm). fp32 weights
  = 5.06 MB; weights+grads+AdamW(m,v) = 20.24 MB - the optimizer is bandwidth-trivial (see 2.4).
- Forward MACs per row: actor 420,288 (33.5%) + critic 833,856 (**66.5%**) = **1,254,144** = 2.508 MFLOP/row.
- Per 32,768-row minibatch: forward **82.2 GFLOP**; forward+backward at the standard 3x factor = **246.6 GFLOP**.
- Per update: 128 optimizer steps x 246.6 GFLOP = **31.56 TFLOP** of PPO math. Rollout policy forward:
  164.4 GFLOP per 65,536-row step x 32 = 5.26 TFLOP/update. **PPO does 2.0x the FLOPs of the rollout policy**
  (2 epochs x fwd+bwd vs 1x fwd over twice the samples).

The 16 Linear layers (M = 32,768; bf16 input/output bytes; weights are negligible at this M):

| Linear | K -> N | GFLOP / minibatch | in MB | out MB | FLOP/byte (naive) |
|---|---|---|---|---|---|
| actor core_in | 112 -> 256 | 1.88 | 7.34 | 16.78 | 46 |
| actor pad_in | 170 -> 96 | 1.07 | 11.14 | 6.29 | 45 |
| actor fuse | 352 -> 256 | 5.91 | 23.07 | 16.78 | 104 |
| critic core_in | 112 -> 384 | 2.82 | 7.34 | 25.17 | 49 |
| critic pad_in | 170 -> 96 | 1.07 | 11.14 | 6.29 | 45 |
| critic fuse | 480 -> 384 | 12.08 | 31.46 | 25.17 | 148 |
| actor blk{0,1}.fc1 | 256 -> 256 | 4.29 each | 16.78 | 16.78 | 85 |
| actor blk{0,1}.fc2 | 256 -> 256 | 4.29 each | 16.78 | 16.78 | 85 |
| critic blk{0,1}.fc1 | 384 -> 384 | 9.66 each | 25.17 | 25.17 | 128 |
| critic blk{0,1}.fc2 | 384 -> 384 | 9.66 each | 25.17 | 25.17 | 128 |
| actor_head | 256 -> 90 | 1.51 | 16.78 | 5.90 | 53 |
| critic_head | 384 -> 1 | 0.03 | 25.17 | 0.07 | 1 |
| **sum** | | **82.2** | | | |

Plus 12 LayerNorm forward+backward pairs, SiLU/residual pointwise chains, softmax/log-softmax/entropy/ratio/clamp/
MSE/mean reductions on [32768, 90] logits, gather+casts, clip, fused AdamW.

### 2.2 Roofline on the three GPUs

Dense BF16/FP16 peak and ridge point (peak / bandwidth). For PPO: fwd+bwd 246.6 GFLOP/minibatch.

| GPU / path | Compute peak | HBM | Ridge (FLOP/B) | PPO lower bound per minibatch | Per update (x128) |
|---|---|---|---|---|---|
| L4 bf16 Tensor (current) | 121 TFLOPS | 300 GB/s | 403 | **2.04 ms** | 0.261 s |
| L4 fp32 (if AMP off) | 30.3 TFLOPS | 300 GB/s | 101 | 8.14 ms | 1.042 s |
| T4 fp32 SIMT (current effective path) | 8.1 TFLOPS | 300 GB/s | 27 | **30.44 ms** | 3.897 s |
| T4 fp16 Tensor (recommended) | 65 TFLOPS | 300 GB/s | 217 | **3.79 ms** | 0.486 s |
| A100-40GB bf16 Tensor | 312 TFLOPS | 1,555 GB/s | 201 | **0.79 ms** | 0.101 s |
| A100-80GB bf16 (SXM) | 312 TFLOPS | 2,039 GB/s | 153 | 0.79 ms | 0.101 s |

These are *absolute floors* at 100% of dense peak with zero elementwise cost. Two roofline observations:
- **On L4 and A100, every individual GEMM has naive arithmetic intensity 45-148 FLOP/B, below the dense-BF16
  ridge (403 on L4, 201 on A100-40)**. A standalone GEMM that writes its output to HBM and reads the next
  layer's input back is memory-bound at these widths; the only ways to raise intensity are larger N/K (model
  width - algorithmic) or **fewer HBM round-trips (fusion of epilogues / norms / residual adds)**, which keeps
  intermediate tiles in registers/smem/L2. This is why fusion is the main L4/A100 lever, more than launch count.
- **On T4 with fp32, the machine is strongly compute-bound** (intensity 45+ >> ridge 27), and FP32 SIMT peak is
  only 8.1 TFLOPS. FP16 Tensor Cores move the ridge to 217, flipping the same kernels to memory-bound and
  cutting the compute floor 8x.

### 2.3 Decomposition of the measured L4 loop [MEASURED brief + ESTIMATE split]

Brief steady state: rollout 1.06 M/s, e2e 0.50 M/s, batch_steps = 32 x 32768 x 2 = 2,097,152 agent-steps/update.

- Update period = 2,097,152 / 0.50e6 = **4.194 s**.
- Rollout = 2,097,152 / 1.06e6 = **1.978 s** (32 steps -> 61.8 ms/step).
- PPO by difference = **2.216 s** -> 128 optimizer steps -> **17.31 ms per step**.
- PPO at the dense-BF16 floor would be 2.04 ms/step; measured is 8.5x above the floor (11.8% of peak-equivalent).

For T4 and A100 there are no trainer measurements in the brief, so the PPO share of e2e, f = t_PPO / (t_roll + t_PPO),
is assumed: **L4 f = 0.50 (measured); A100 f = 0.50 central (range 0.35-0.65); T4 current fp32 f = 0.70 central
(range 0.5-0.85)** because 3.9 s is already the *floor* for the PPO update on T4 fp32. All e2e percentages below
use `e2e_gain = 1 / ((1 - f) + f * (1 - r)) - 1` where r is the fractional reduction of PPO time. Sensitivity:
for f=0.5, PPO -10/-20/-30/-50% -> e2e +5.3/+11.1/+17.6/+33.3%; for f=0.7 -> +7.5/+16.3/+26.6/+53.8%.

### 2.4 Memory traffic facts [ESTIMATE from tensor shapes; some MEASURED in literature]

Rollout buffers (`RolloutStorage`, T=32, N=32768, 2 seats, fp16 obs): rows/update = 2,097,152.
- `q`: 2,097,152 x 32 x 2 B = **134.2 MB** (128 MiB).
- `kvp`: 2,097,152 x 242 x 2 B = **1,015.0 MB** (968 MiB).
- Obs total **1,149.2 MB**; aux (actions int64 16.8 MB + logp/values/rewards/next_values 4x8.4 MB + flags ~2 MB) ~= 71 MB.
  Total ~1.22 GB, fits L4/T4/A100 easily. Grad allreduce, pinned memory: irrelevant (single GPU, buffers GPU-resident).
- Obs written per rollout step: 65,536 x 274 x 2 B = **35.91 MB/step** (plus reads of fp32 env obs inside `copy_`/`pack_kv`).

Per PPO minibatch:
- Eager gather useful bytes: **17.96 MB** (q 2.10 MB + kvp 15.86 MB), scattered rows from a 1.15 GB buffer.
- **Broken graphed path**: every non-static input is copied into the graph's static placeholders each replay:
  q 134.2 + kvp 1,015.0 + act 16.8 + logp 8.4 + adv 8.4 + ret 8.4 + idx 0.26 = **1,199.8 MB copied per
  minibatch**; at 300 GB/s read+write = 2.40 GB -> **8.0 ms lower bound per minibatch** on L4/T4, 1.54 ms on
  A100-40GB; x128 = **>= 1.024 s per update on L4/T4**, ~0.20 s on A100-40GB. This is 67x more bytes than the
  gathered minibatch and ~46% of the entire 17.3 ms step, i.e. *the* reason graphed PPO was 0.63 vs 1.05 M/s
  e2e [MEASURED repo comment; traffic ESTIMATE]. One caveat: `b_q[idx]` indexing inside the graph also forces
  q/kvp to be graph inputs; hoisting the gather means the graph only sees gathered tensors.
- **Fixed-gather graph**: graph inputs = gathered q 2.10 + kvp 15.86 + act 0.26 + logp/adv/ret 0.39 MB = **18.6 MB**
  fp16 (cast inside the graph); copy-in ~0.12 ms/minibatch on L4 (~15 ms/update, ~0.7% of the current PPO time).
  Manual `torch.cuda.CUDAGraph` with `index_select(..., out=static_buf)` removes even that copy.
- Input cast: fp16 obs -> `.float()` inside `ppo_minibatch_loss` (line 224) -> autocast casts again to bf16 for
  GEMMs. Per minibatch ~18 MB read + 36 MB fp32 write + (maybe fused) 36 MB read + 18 MB bf16 write:
  ~0.12-0.36 ms on L4, i.e. 0.7-2% of the step. Small, not the bottleneck.
- Rollout `_packed_seat_obs` (lines 204-206) eagerly casts fp16 buf -> fp32 before the compiled call:
  35.9 MB read + 71.8 MB write; then compiled autocast reads 71.8 MB fp32 -> writes 35.9 MB bf16 =>
  ~215 MB/step -> **~0.72 ms/step on 300 GB/s cards, ~0.11 ms on A100-40**; out of a 61.8 ms step that is
  ~1.2% of rollout on L4 (~0.6% e2e at f=0.5), ~0.14 ms on A100.
- Pointwise traffic: one 32768x256 bf16 op that reads+writes = 33.6 MB -> 0.112 ms on L4 (0.022 ms A100-40).
  A full training step has on the order of 100+ such tensor touches (activations, grads, LN stats, SiLU saves,
  residual adds, entropy/ratio ops). LayerNorm alone: forward writes sum(widths)=3,392 elems/row x 32768 x 2 B
  = **222.3 MB/minibatch**, plus equal reads -> 445 MB forward -> ~1.5 ms on L4 if HBM-bound, and backward moves
  comparable or more. Fusing those is the real bandwidth lever (section 4).
- Optimizer: fused AdamW touches ~5 x 5.06 MB = 25.3 MB -> **0.084 ms/step** on L4; foreach grad clip ~15 MB ->
  0.05 ms. Together ~0.13 ms of 17.3 ms (~0.8%). `foreach=None` for clip already selects the CUDA foreach
  implementation (PyTorch docs); `fused=True` AdamW is already enabled (line 702). Enlarging the minibatch only
  halves this ~0.8% and the per-step Python overhead; it does not change per-GEMM intensity (M is already 32768).
- Under the 72 W cap, energy matters more than idle-free launch (Joule paper, sec. 3): data movement that is
  latency-hidden still burns energy and depresses sustained clock, so cutting bytes (fusion, no recopy) helps
  L4 more than cutting launch gaps.

---

## 3. Verified reference table

All rows fetched successfully; venue/year from the page or arXiv metadata. "Relevance" is my mapping.

### 3.1 CUDA graphs, launch overhead, compilers/runtimes

| Title | Venue / year | URL | Finding and reported numbers | Relevance to StrikerNet |
|---|---|---|---|---|
| Getting Started with CUDA Graphs (NVIDIA Technical Blog) | NVIDIA blog, 2019 (CUDA 10.1) | https://developer.nvidia.com/blog/cuda-graphs/ | V100 microbenchmark: a short kernel taking 2.9 us to execute costs 9.6 us per launch with per-kernel synchronization; 3.8 us when launches overlap; 3.4 us with a captured graph. Graphs reduce submission overhead, not kernel time. | Basis for "launch overhead is microseconds"; with ~100 kernels/step this is 0.3-1 ms, small beside 17.3 ms L4 compute. |
| Accelerating PyTorch with CUDA Graphs (Vinh Nguyen, Michael Carilli et al., PyTorch blog) | PyTorch blog, 2021 | https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/ | MLPerf training v1.0: up to ~1.7x from graphs; ResNet backbone graphed portion 31 ms -> 6 ms (5x), overall ~1.7x; max-scale BERT 1.12x; recommends largest possible graph, removing CPU-GPU syncs and dynamic shapes. | Graphs help most when the graphed region is CPU-bound and large. Our PPO step is GPU-heavy; Rollout graphs cover a small share. |
| CUDA semantics: CUDA Graphs (PyTorch docs 2.16) | PyTorch docs, accessed 2026 | https://docs.pytorch.org/docs/2.16/notes/cuda.html | "Replaying a graph sacrifices dynamic flexibility ... greatly reduced CPU overhead ... Kernels in a replay also execute slightly faster on the GPU, but eliding CPU overhead is the main benefit." Stream capture, static addresses, data-dependent control via conditional nodes/cudagraphs backend. | Confirms graphs' main benefit is host overhead; static shapes/control flow are graph-safe here. |
| torch.compile API docs (modes, options) | PyTorch docs 2.16, accessed 2026 | https://docs.pytorch.org/docs/2.16/generated/torch.compile.html | Modes: default, reduce-overhead, max-autotune, max-autotune-no-cudagraphs. reduce-overhead reduces Python overhead with CUDA Graphs, "useful for small batches", costs memory (cached workspace), "only ... CUDA graphs which do not mutate inputs", "not guaranteed to work". max-autotune leverages Triton/template matmuls and "enables CUDA graphs by default on GPU". Options `epilogue_fusion` (fuses pointwise ops into templates, requires max_autotune), `max_autotune`, `triton.cudagraphs`. | Explains why the trainer's `mode="reduce-overhead"` only graphs the loss region, why max-autotune-no-cudagraphs is the clean first experiment, and why epilogue fusion needs max-autotune. |
| torch.compiler.cudagraph_mark_step_begin docs | PyTorch docs 2.16, accessed 2026 | https://docs.pytorch.org/docs/2.16/generated/torch.compiler.cudagraph_mark_step_begin.html | Marks a new step so cudagraph trees know the previous outputs are dead and a new recording/replay may begin; link to cudagraph_trees. | Trainer already calls it per minibatch and per rollout step when graphed (trainer lines 266, 364); keep. |
| PyTorch `torch/_inductor/cudagraph_trees.py` (source, v2.15 local) | PyTorch source | https://github.com/pytorch/pytorch/blob/main/torch/_inductor/cudagraph_trees.py | Module docstring: graph trees share pools and track live outputs; function `_copy_inputs_and_remove_from_src` copies non-static new inputs into static placeholders with `torch._foreach_copy_` on every `run(new_inputs)`. | Direct mechanism for the measured recopy regression: every tensor captured as a graph input is copied each replay. Keep minibatch-sized inputs only. |
| PyGraph: Robust Compiler Support for CUDA Graphs in PyTorch (Abhishek Ghosh, Ajay Nayak, Ashish Panwar, Arkaprava Basu) | arXiv:2503.19779v3, 2025 | https://arxiv.org/abs/2503.19779 | ML workloads launch hundreds-thousands of short kernels/iter; CPU launch 5-10 us. PyTorch2 copies parameters into static placeholders each replay; parameter copying = 24% (DALLE2) and 17% (NVIDIA Deep Recommender) of e2e; 25% of 116 graphs degraded performance, dominated by copy latency. PyGraph geomean +29% over PyTorch2-CG (up to 3.36x) on H100 across 25 workloads; up to 3.56x / +75% avg with tensor parallelism on 4 GPUs. DALLE2 example: 743 kernels GPU 3.4 ms vs 14 ms e2e (75% CPU launch delay). | Strongest published evidence that PyTorch-style graph input/param copies can dominate and make graphs slower; our recopy is the same failure mode with 1.2 GB of "parameters". Also shows graphs' upside is huge only in CPU-launch-dominated workloads. |
| Boosting Performance of Iterative Applications on GPUs: Kernel Batching with CUDA Graphs (Jonah Ekelund, Stefano Markidis, Ivy Peng) | PDP 2025; arXiv:2501.09398 | https://arxiv.org/abs/2501.09398 | Groups iteration batches and unrolls into graphs; optimal batch size balances graph creation overhead vs replay gain; >1.4x speed-up in skeleton app and similar in Hotspot, Hotspot3D, FDTD. | Launch-bound iterative solvers gain >1.4x; our per-iteration 17.3 ms GPU work is far above launch cost, so the same batching is not where our time goes. |
| Characterizing CPU-Induced Slowdowns in Multi-GPU LLM Inference (Euijun Chung, Yuxiao Jia, Aaron Jezghani, Hyesoon Kim) | IISWC 2026; arXiv:2603.22774 | https://arxiv.org/abs/2603.22774 | CPU starvation causes delayed launch/communication even with CUDA Graphs; provisioning CPU cores reduces TTFT 1.47-7.11x. | Host CPU budget matters if graphs are used; on A100 (fast GPU, Colab shared CPU) keep per-step Python light. |
| Ada-MK: Adaptive MegaKernel Optimization via Automated DAG-based Search for LLM Inference (Wenxin Dong et al.) | arXiv:2605.11581, 2026 | https://arxiv.org/abs/2605.11581 | Qwen2.5-1.5B under TensorRT-LLM: launch overhead ~14.6% of e2e (1,655,550 launches, ~3.3 s) on Ada L20. Persistent megakernel with compile-time DAG search: single-batch throughput up to +23.6% over TensorRT-LLM and +50.2% over vLLM; 10-50% lower e2e latency across Qwen series; positive gains in all tested scenarios. Ada lacks TMA hardware. | Shows launch overhead can be 14.6% for LLM decode on Ada; megakernel gains real but require bespoke MLIR/PTX pipeline for a decoder; not a drop-in for a 16-GEMM MLP. |
| Understanding GPU Megakernels: Why Residency Can Mislead (Xinwei Qiang, Ziyi Xu, Chang Chen, Zaifeng Pan, Zhongkai Yu, Yue Guan, Yufei Ding) | arXiv:2611.00495, 2026 | https://arxiv.org/abs/2611.00495 | Reconstructed TK and VDCores megakernels on H100: PDL overlap of startup/operand loading reduces decode-step latency 5.7% in TK; persistent CTAs gain from prefetch but ordering costs can outweigh; filling idle SMs helps little once bandwidth is saturated. | Sober ceiling for megakernel/persistent approaches: single-digit % on Hopper decode; bandwidth saturation erases overlap gains. |
| Joule is FLOP: Optimizing Tensor-Core Kernels Beyond Latency Hiding at the GPU Power Wall (Taowen Liu, Zhiwen Mo, Hongxiang Fan, Aaron Zhao) | arXiv:2611.32440, 2026 | https://arxiv.org/abs/2611.32440 | When board power sits at the cap, runtime ~= energy per call / cap; data movement hidden by compute still consumes energy, and cutting traffic can raise sustained clock. Power-aware GEMMs: +4.94%/+6.64%/+2.12% geomean over exhaustive cuBLAS on B200/H100 NVL/RTX PRO 6000 (60 shapes). | Explains why graphs gave no rollout gain on the 72 W L4 (energy-limited, not launch-limited) and why traffic-cutting fusion should beat launch-elision on L4. |
| Hybrid JIT-CUDA Graph Optimization for Low-Latency Large Language Model Inference (Divakar Kumar Yadav, Tian Zhao) | arXiv:2604.23467, 2026 | https://arxiv.org/abs/2604.23467 | Static parts via CUDA Graph replay, dynamic parts JIT; LLaMA-2 7B batch 1: TTFT reduced up to 66%, lower P99 vs TensorRT-LLM for short prompts. | Hybrid static/dynamic split is exactly the "gather outside, graph inside" pattern; LLM-only numbers not transferable. |
| Optimizing Memory Management / vLLM CUDA Graphs design docs | vLLM docs, accessed 2026 | https://docs.vllm.ai/en/latest/design/cuda_graphs.html | Full, piecewise, full-decode-only graphs; default FULL_AND_PIECEWISE gives "the most performant setting, especially for low latency with small models"; piecewise captures exclude attention. | Production serving uses full graphs for small static models; supports capturing as much of the static step as possible once recopy removed. |

### 3.2 Fusion, LayerNorm/Linear, GEMM efficiency, training kernels

| Title | Venue / year | URL | Finding and reported numbers | Relevance |
|---|---|---|---|---|
| Mirage: A Multi-Level Superoptimizer for Tensor Programs (Mengdi Wu, Xinhao Cheng, Shengyu Liu, ... Zhihao Jia) | OSDI 2025; arXiv:2405.05751v3 | https://arxiv.org/abs/2405.05751 | Up to 3.3x over optimized systems; RMSNorm+MatMul fused into a single kernel avoids saving the intermediate to device memory and launch overhead: 1.5x (A100) and 1.9x (H100) vs hand-written kernels in existing systems. SwiGLU-style fused block-graph + post-ops: 1.5x on A100, 2.7-3.3x on H100. End-to-end on four DNNs 0.9-1.9x; all baselines already use CUDA Graphs. | Direct evidence that Norm->MatMul fusion (the dominant pattern in StrikerNet: 12 LayerNorms each feeding a Linear, plus SiLU after fc1) yields 1.5x on A100 at kernel level. Baselines with graphs confirm fusion and graphs are complementary. |
| Liger Kernel: Efficient Triton Kernels for LLM Training (Pin-Lun Hsu et al.) | arXiv:2410.10989v3, 2024/2025 | https://arxiv.org/abs/2410.10989 | Triton kernels fusing RMSNorm/LayerNorm, SwiGLU/GeGLU, fused linear cross-entropy: average +20% training throughput and -60% GPU memory vs HuggingFace implementations; motivation is that eager per-op launches and materializing intermediates for backward waste bandwidth. | Existence proof that fused Triton norm/activation kernels give ~20% training throughput at LLM widths; our widths 96-384 are smaller so overheads matter more, but Inductor may already fuse some pointwise ops. |
| PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation (Jason Ansel, Edward Yang, Horace He, Natalia Gimelshein, Animesh Jain, et al.) | ASPLOS 2024 (PDF on pytorch.org) | https://pytorch.org/assets/pytorch2-2.pdf | TorchDynamo + TorchInductor: **2.27x inference and 1.41x training geometric-mean speedup on A100 across 180+ real-world models**, outperforming six other compilers. Modes default/reduce-overhead/max-autotune. | Quantifies what torch.compile is worth on A100 (already enabled in trainer). Not RL-specific. |
| PyTorch 2.x "get started" benchmark page | PyTorch, 2023 | https://pytorch.org/get-started/pytorch-2.0/ | Across 163 open-source models torch.compile works 93% of the time and trains 43% faster on average on A100 (21% fp32, 51% AMP); caveat: lower speedups on desktop-class GPUs; at 2.0 launch TorchInductor supported CPUs and "NVIDIA Volta and Ampere GPUs" only. | Sets expectation for compile gains; the "Volta and Ampere only" launch statement plus current Triton README (below) is the T4 support warning. |
| PyTorch 2.0 release blog | PyTorch blog, 2023 | https://pytorch.org/blog/pytorch-2-0-release/ | 93% coverage; 20% faster fp32 and 36% faster AMP on average (different model filter than get-started page); notes Dynamic shapes do not work with reduce-overhead/max-autotune. | Confirms mode interactions: keep static shapes for reduce-overhead. |
| Triton README (Compatibility section) | triton-lang/triton main, fetched 2026-12-19 | https://github.com/triton-lang/triton | "Supported Hardware: NVIDIA GPUs (Compute Capability 8.0+)". | Current Triton main drops pre-Ampere (T4 is sm_75). torch.compile/Inductor on Colab T4 may fail or fall back; verify, else use eager FP16. T4's main win does not need compile. |
| AdamW docs (`torch.optim.AdamW`) | PyTorch docs 2.16 | https://docs.pytorch.org/docs/2.16/generated/torch.optim.AdamW.html | `foreach` defaults to foreach on CUDA ("usually significantly more performant"); `fused` uses a fused implementation; `capturable` for graph capture. | Trainer already uses fused=True; `capturable=True` would be needed only if AdamW is put inside a manual graph. |
| clip_grad_norm_ docs | PyTorch docs 2.16 | https://docs.pytorch.org/docs/2.16/generated/torch.nn.utils.clip_grad_norm_.html | `foreach=None` chooses the "faster foreach-based implementation" for CUDA. | Trainer's call already gets foreach; no change needed. |
| AMP docs (`torch.amp`) | PyTorch docs 2.16 | https://docs.pytorch.org/docs/2.16/amp.html | fp16 autocast uses GradScaler; bf16 autocast uses autocast alone. Autocast ops: linear/matmul run in the low-precision type, some ops stay fp32. | T4 fp16 path needs GradScaler; bf16 on L4/A100 does not. |
| torch.cuda.is_bf16_supported docs/source | PyTorch docs 2.16 + torch 2.15 source | https://docs.pytorch.org/docs/2.16/generated/torch.cuda.is_bf16_supported.html | Signature `including_emulation=True`; source: native if CC major >= 8, otherwise returns whether a bf16 tensor can be *emulated* via fp32. | On T4 the trainer's `is_bf16_supported()` check may be True via emulation, so bf16 autocast is not guaranteed to be disabled - it just won't use Tensor Cores. Select fp16 by capability. |

### 3.3 Other systems papers checked (context, not directly transferable)

| Title | Venue / year | URL | Reported numbers | Why it is / is not applicable |
|---|---|---|---|---|
| FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving (Zihao Ye et al.) | MLSys 2025; arXiv:2501.01005 | https://arxiv.org/abs/2501.01005 | 29-69% inter-token-latency reduction vs compiler backends; 28-30% for long context; 13-17% serving speedup with parallel generation; block-sparse KV formats and load-balanced scheduling compatible with CUDAGraph. | Attention/KV-cache specific. StrikerNet has no attention (MLP only); FlashAttention itself is irrelevant here. Value: evidence that CUDAGraph compatibility is a first-class kernel-design constraint. |
| SGLang: Efficient Execution of Structured Language Model Programs (Lianmin Zheng et al.) | arXiv:2312.07104, 2023/2024 | https://arxiv.org/abs/2312.07104 | Up to 6.4x higher throughput vs SOTA serving systems via RadixAttention KV reuse and compressed FSMs. | Prefix-cache and structured-decoding gains; not launch/training. Not transferable to RL MLP. |
| Efficient Memory Management for Large Language Model Serving with PagedAttention (Woosuk Kwon et al.) | SOSP 2023; arXiv:2309.06180 | https://arxiv.org/abs/2309.06180 | vLLM 2-4x throughput at same latency vs FasterTransformer/Orca. | KV-cache memory management; irrelevant to a 1.27M-param MLP. |
| EnvPool: A Highly Parallel Reinforcement Learning Environment Execution Engine (Jiayi Weng et al.) | NeurIPS 2022 D&B; arXiv:2206.10558 | https://arxiv.org/abs/2206.10558 | 1M frames/s Atari, 3M frames/s MuJoCo on a high-end machine; laptop 2.8x vs Python subprocess; environment execution "often the slowest part of the whole system". | RL lesson: environment execution and host-side dispatch dominate end-to-end; here the env is already a GPU kernel, so the analogous risks are host syncs (line 299) and Python loop overhead, not env parallelism. |
| Operator Fusion in XLA: Analysis and Evaluation (Daniel Snider, Ruofan Liang) | Course paper, Univ. of Toronto, 2023; arXiv:2301.13062 | https://arxiv.org/abs/2301.13062 | Studies XLA fusion passes; on Cartpole RL environment, custom fusion strategies up to 10.56x vs baseline implementation. | Low-venue course paper; cite only as an example that fusion choices matter even in small RL nets. |
| FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Re) | NeurIPS 2022; arXiv:2205.14135 | https://arxiv.org/abs/2205.14135 | 15% e2e BERT-large, 3x GPT-2, 2.4x long-range arena training speedups via IO-aware tiling. | Not applicable (no attention); relevant only as the canonical demonstration that minimizing HBM round-trips (not FLOPs or launches) drives speed when arithmetic intensity is low - the same argument as section 2.2. |

**Searched but not verifiable (not cited as sources):** "Taming the Chaos: Megakernels for LLM Inference",
"Hazardous", "Rethinking CUDA graphs", "Will kernel fusion ever ...", DSPy, a specific TensorRT-LLM paper, an
NVIDIA "constant time launch for straight-line CUDA graphs" blog (guessed URLs 404, Bing/DDG unusable here).
TensorRT-LLM appears only as a measured baseline inside the Ada-MK and Hybrid JIT-CUDA-Graph papers.
"Persistent Megakernel" as a standalone title was not verified; the persistent/cooperative-kernel mechanism is
covered by the CUDA programming guide and the megakernel papers above.

### 3.4 CUDA features explicitly assessed on the three GPUs

| Feature | Doc statement (CUDA C++ Programming Guide, CUDA 12.6 archive) | L4 / T4 / A100 verdict |
|---|---|---|
| Programmatic Dependent Launch (PDL) | Sec. 3.2.8.6: "Available starting with devices of compute capability 9.0"; APIs "require at least compute capability 9.0 to provide overlapping execution"; usable in graphs via edge data `cudaGraphDependencyTypeProgrammatic`. | **Unavailable on sm_89 L4, sm_75 T4, sm_80 A100** (Hopper sm_90+ only). 0%. (Understanding GPU Megakernels measured 5.7% decode-step gain from PDL on H100 - not ours to get.) |
| Conditional graph nodes (IF/WHILE) | Sec. 3.2.8.7.8: conditional execution/looping inside a graph, condition evaluated on device; body graphs only kernel/memcpy/empty/child/conditional nodes. | Exists for data-dependent control flow; our PPO loop is static (128 fixed steps), gather shapes fixed, so not needed. PyTorch exposes them only through torch.cond + cudagraphs backend; not a speed lever here. |
| Device graph launch | Sec. 3.2.8.7.7: launch graphs from device for dynamic control flow; requires unified addressing. | Only useful if the host must be removed from a dynamic loop; not our bottleneck, and no verified support statement for Turing/Ada in the fetched guide - do not rely on it. |
| cudaLaunchKernelEx | Extensible launch config (used for clusters/attributes, e.g. PDL attributes on sm_90). | No benefit for plain kernels on these GPUs; Inductor already emits its own launches. |
| Cooperative groups / persistent kernels | Grid-wide sync requires cooperative launch; persistent thread blocks can replace many small kernels. | Feasible on all three (cooperative launch supported), but a persistent megakernel for the whole actor-critic fwd+bwd is an ML-research project (see Ada-MK/Mirage/TK-VDCores effort and single-digit-to-24% gains on LLM decode). Not recommended now. |
| Stream priorities | `cudaStreamCreateWithPriority` gives higher priority to latency-critical work. | Single hot stream in PPO; no independent work to prioritize. In rollout, next-step env depends on policy output. ~0%. |
| `CUDA_MODULE_LOADING` | `LAZY` delays loading until kernel handle needed; `EAGER` loads all at library load. | Startup/cold-start only (module loading); 0% steady-state per-update throughput. `LAZY` is fine. |
| `CUDA_DEVICE_MAX_CONNECTIONS=1` | Default 8; "sets the number of compute and copy engine concurrent connections (work queues) from host to each device". | Documented knob only; no measured evidence for this workload. Optional 0-2% experiment; risk of serializing independent work is small on one stream but keep default if no gain. |
| Torch CUDA caching allocator | PyTorch CUDA notes: caching allocator avoids cudaMalloc per tensor; graph capture uses a private memory pool. | Steady-state allocation is cheap; graphed code uses graph pools. Keep tensors preallocated; do not chase allocator overhead. Not a bottleneck (<1% ESTIMATE). |

---

## 4. What the literature implies for each part of this trainer

### 4.1 Rollout policy (`collect_rollout_fast`, 32 steps/update)
- Policy forward is 5.26 TFLOP/update. At an optimistic 40 TFLOPS effective on L4 that is ~0.13 s = ~6.6% of
  the 1.978 s rollout; even at the 121 TFLOPS dense peak it is 43 ms (2.2%). [ESTIMATE] So graphing or tuning
  the rollout policy has an **e2e ceiling under ~1% on L4**; the repo's observation that graphs "gave no rollout
  gain" on the power-capped L4 is consistent with both (a) rollout being dominated by env physics/host sync and
  (b) energy-limited behavior (Joule). Do not spend main effort here beyond cheap cast cleanup.
- The one explicit host sync in the rollout loop is `bool(out.truncated.any())` at trainer line 299, executed every step
  (32 times/update). It drains the GPU queue and forces CPU re-launch each step. Cost per sync is the exposed
  host enqueue time of policy + env step + copies, plausibly 20-200 us/step -> 0.6-6.4 ms/update on L4
  (0.03-0.3% e2e) but relatively more on A100 where the GPU step is shorter. [ESTIMATE] Removing it is a
  correctness-neutral win only if V(terminal_obs) is still computed for truncated rows (e.g. compute terminal
  values unconditionally if cheap, cache them while `terminal_obs` is unchanged, or keep the branch only every
  k steps with staleness bounds - each needs care). Low priority on L4, medium on A100.
- `_packed_seat_obs` / `_seat_obs` cast fp16->fp32 eagerly before the compiled call. Passing fp16 directly
  (cast fused into the compiled prologue) saves ~0.5-0.7 ms/step on 300 GB/s GPUs: ~0.3-0.6% e2e. Small but
  nearly free; verify logits parity because feature arithmetic (`where`, `vector_norm`, `cat`) would then run in
  fp16 if not explicitly promoted; keeping `.float()` inside the compiled function preserves fp32 features while
  letting Inductor fold conversions.

### 4.2 PPO step (`ppo_update_fast`, 128 optimizer steps/update)
- The step is 8.5x above the L4 dense-BF16 floor and does 31.56 TFLOP/update; GEMM shapes are large in M
  (32768) but thin in K/N (90-480), making every GEMM memory-bound by naive counting on L4/A100 (section 2.2).
  The published evidence that attacks this regime: Inductor templates + epilogue fusion
  (`max-autotune-no-cudagraphs`), Mirage's fused Norm+MatMul (1.5x kernel on A100), Liger's fused Triton
  kernels (+20% throughput LLM training). None of these is a CUDA-Graphs effect; PyGraph/Mirage baselines
  already use graphs, so graphs and fusion are complements, with fusion giving the larger GPU-bound gain.
- `max-autotune` enables CUDA graphs by default (docs). Since the recopy bug makes graphs slower today, the
  immediate experiment is `max-autotune-no-cudagraphs` on the compiled policy/loss methods, with epilogue fusion
  on. Compile cost: autotuning 16 fixed GEMM shapes is a one-time startup/warmup cost (tens of seconds to
  minutes), amortized over thousands of updates and cached to disk; not an e2e throughput cost after warmup.
- Fused norm/linear kernels (Mirage-style) or letting Inductor fuse LN into the fc1 prologue/epilogue are the
  next step after max-autotune profiling shows whether LN/pointwise still move hundreds of MB/minibatch.
- The critic is two-thirds of the forward MACs (833,856 vs 420,288 per row). If value quality tolerates a
  narrower critic (384->256, same 2 blocks: 397,504 MACs/row, total 817,792 = -34.8% FLOPs), PPO time drops at
  least proportionally to math saved; this is an architecture/algorithm change and must be validated on return
  curves, not silently applied as a "speedup".
- Minibatch enlargement: M=32768 already fills 58 SMs (e.g. a 128x128-tiled 256x256 GEMM has 256x2=512 thread
  blocks = 8.8 waves; M=65536 -> 17.7 waves, tail waste falls from ~1.9% to ~0.9%). Optimizer+clip+stats
  overhead is ~0.13-0.3 ms/step, so halving the number of optimizer steps saves ~0.1-0.2% of PPO time plus a
  fraction of launch overhead. Total expected e2e gain 0-1% on L4/A100, while halving optimizer steps per
  rollout changes PPO learning dynamics (and advantage normalization is per-update, unchanged). Not a priority.
- Optimizer: already optimal choices (`fused=True` AdamW, foreach clip via default). If a manual full-step
  CUDA graph is built later, AdamW needs `capturable=True` and static grads; gain over graphed fwd+bwd is
  sub-1% [ESTIMATE].

### 4.3 CUDA graphs on the PPO step after the recopy fix: honest ceiling
- **What is fixed:** gathering `b_q.index_select(0, idx).float()` etc. outside the graphed callable (or into
  static buffers with `out=`) reduces per-replay input copy from 1,199.8 MB to 18.6 MB (or 0 with `out=`
  static buffers). This removes the measured regression and makes `mode="reduce-overhead"` no worse than
  default compile. Recovery relative to the broken graphed run: measured 0.63 -> at least the 1.05 M/s
  reported baseline (+67% e2e) [MEASURED repo comment].
- **What graphs can still win vs the current best (default compile, graphs off):** only the gap between
  back-to-back kernel execution and the compiled C++ launch loop: CPU dispatch of the remaining eager ops
  (`zero_grad`, `backward` entry, `clip_grad_norm_` foreach, `optimizer.step`, stats clone/stack) plus any
  inter-kernel gaps from launch latency. With ~80-120 kernels at ~2-4 us C++ dispatch = 0.2-0.5 ms/step;
  GPU bubbles depend on kernel duration tails. Plausible 0.3-1.0 ms/step total on L4 = 1.7-5.8% of PPO time
  -> **e2e +1% to +3% on L4**. [ESTIMATE] On A100 the GPU time per step is likely 3-8x smaller (roofline
  0.79 ms, realistic 2-4 ms vs 17.3 ms on L4), so the same host gap is a larger fraction of PPO time:
  PPO -5..-20% -> **e2e +2.6% to +11% on A100** (f=0.5). On T4 fp32 the step is compute-bound (>=30 ms floor)
  -> <1% e2e; after T4 fp16 the gap fraction is like L4 -> +1..+3%. Rollout graphs: ceiling ~1% e2e on L4.
- **How to measure the ceiling on L4 before investing:** (1) power/clock: run 128 PPO steps with graphs off,
  time with `torch.cuda.Event` around each sub-phase and `torch.profiler`/nsys to get (a) sum of GPU kernel
  durations, (b) wall time per step, (c) count and sizes of gaps; the gap sum is the hard ceiling of what any
  launch-overhead fix can recover. (2) Compare `--compile` default, `--compile --no-cudagraphs` etc. with the
  hoisted-gather graphed variant, same seed and data, synchronize only at update end; report ms/step and
  e2e M/s over >=50 updates after warmup. (3) ncu/nsys `dram__bytes` for the graphed step to confirm the
  copy-in drops from ~2.4 GB/minibatch to tens of MB. (4) On A100 repeat; expect larger relative graph gain.
  If the measured gap is <0.5 ms/step on L4, graphs are not worth keeping enabled for PPO beyond the fact
  that fixing the gather makes them harmless.

---

## 5. Prioritized change table (predicted improvement per GPU)

**Metric definitions.** "PPO time reduction r" is time saved on `ppo_update_fast`; "rollout reduction" on
`collect_rollout_fast`. e2e % = `1/((1-f)+f(1-r))-1` with **f_PPO: L4 = 0.50 (measured), A100 = 0.50 (assumed
central; 0.35-0.65), T4 = 0.70 (assumed central; 0.5-0.85) for the current fp32 state**. Rows C2-C6 on T4 are
quoted relative to the post-C1 T4 state where PPO is already 4-8x faster and f_T4 falls to roughly 0.4-0.6
(same formula; quoted with f=0.5); C1 is relative to today's T4 fp32 state. All percentages are ESTIMATES
unless marked; ranges are the plausible span, not a confidence interval from measurements.

| # | Change (concrete location) | Evidence / mechanism | Predicted PPO time reduction | Predicted e2e: L4 | Predicted e2e: T4 | Predicted e2e: A100 | Effort | Risk / correctness | Validation on Colab |
|---|---|---|---|---|---|---|---|---|---|
| C1 | **T4 only: FP16 autocast + GradScaler.** In `main` (lines 635-637) choose `fp16` when `get_device_capability()[0] < 8` (do not trust `is_bf16_supported()` default emulation); wrap `ppo_minibatch_loss` autocast dtype fp16 and rollout/eval too; train loop: `scaler.scale(loss).backward(); scaler.unscale_(optimizer); clip_grad_norm_; scaler.step(optimizer); scaler.update()`. Keep fp32 params/AdamW. | T4 datasheet: 8.1 TFLOPS FP32 vs 65 TFLOPS FP16 Tensor (8x); AMP docs: fp16 needs GradScaler; PyTorch's bf16 check can pass via emulation on sm_75 so the current code may not even be on the fast FP32 path. Roofline: 30.44 -> 3.79 ms/step floor. Assume fp32 achieves 35-55% of SIMT peak (55-87 ms/step) and fp16 25-40% of TC peak (9.5-15 ms/step): 4-8x PPO speedup. | **-75% to -87%** (4-8x faster PPO) | 0% (already bf16 native; keep bf16) | **+60% to +156%** (f=0.5: +60..+77%; f=0.7: +110..+156%; central ~+110%) | 0% (already bf16) | Low-Med (~30-60 LoC; mostly dtype plumbing + scaler) | Low numerical risk with GradScaler (overflow skipped); LayerNorm/feature math stays fp32 via `.float()` inputs; fused AdamW supports fp16 grads/fp32 masters; must verify GradScaler unscale ordering with clip. On T4 also check `torch.compile` support (C7). | On Colab T4: assert capability (7,5); run 1-2 updates `--epochs 1`, compare per-step pg/vf/ent/kl vs fp32 baseline over first ~10 steps (expect pf precision differences, no NaN); nsys: confirm HMMA/tensor-core kernels and `gemm` time drop >=3x; check scaler scale doesn't collapse; then compare e2e M/s over >=50 updates. |
| C2 | **Fix graphed PPO recopy (all GPUs).** In `CompiledPolicy.ppo_loss` / `ppo_update_fast`: when graphed, compute `idx_q = b_q.index_select(0, idx)`, `b_kvp.index_select(0, idx)`, `b_act.index_select(0, idx)`, `b_logp.index_select`, `b_adv.index_select`, `b_ret.index_select` **outside** the compiled function; graphed fn takes already-gathered [32768,32]/[32768,242]/[32768] tensors and does casts internally. Option B: manual `torch.cuda.CUDAGraph` with static 32768-row buffers filled via `index_select(..., out=static_buf)`. Enable graphs for PPO only; leave rollout ungraphed. | PyGraph: parameter copy 24%/17% e2e, 25% of graphs slower, geomean +29% over PyTorch2-CG after indirection; PyTorch cudagraph_trees `_copy_inputs_and_remove_from_src` copies every graph input each replay. Our traffic: 1,199.8 MB -> 18.6 MB per replay (2.40 GB -> 0.037 GB R+W). Broken-graph recovery measured 0.63 -> >=1.05 M/s. Versus today's graph-off default, remaining win is only launch/inter-kernel gap: 0.3-1.0 ms/step L4; A100 gap fraction larger; T4 fp32 negligible. | Broken->fixed: removes >=8 ms/minibatch recopy (~46% of current step) + overhead. Versus graph-off: -2% to -6% (L4), -5% to -20% (A100), -1% to -4% (T4 post-fp16). | **+1% to +3%** (vs graph-off); **+67% vs broken graphed 0.63 M/s** [MEASURED direction] | **+0.5% to +2%** post-fp16; ~0-1% on fp32 | **+3% to +11%** (f=0.5; larger if f higher) | Low (~20-40 LoC; keep `cudagraph_mark_step_begin`, stats `.clone()` already present) | Low-Med: dynamic `idx` and perm must stay eager/outside; cudagraph trees re-record if shapes/addresses change; verify no silent fallback (TORCH_LOGS=perf_hints / cudagraph_trees logs); Option B needs static buffers for all 6 arrays and `capturable` if optimizer also graphed; correctness identical math. | nsys `--cuda-graph-trace=node`: shows one graph launch with input-copy copy nodes totaling ~18.6 MB not 1.2 GB; wall ms/step matches GPU kernel sum; compare `pg,vf,ent,kl` and sampled logits against `--no-cudagraphs` run with same seed (expect minor fp reduction-order differences); test 3 consecutive updates to catch graph-pool reuse bugs. |
| C3 | **`max-autotune-no-cudagraphs` for compiled policy and PPO loss + epilogue fusion** (keep `--cudagraphs` off until C2, then combine). Add option to pass `mode="max-autotune-no-cudagraphs"` or `options={"max_autotune": True, "epilogue_fusion": True, "triton.cudagraphs": False}` to the `torch.compile` calls in `CompiledPolicy.__init__`/`ppo_loss`. | PyTorch 2/Inductor: 1.41x training geomean A100; max-autotune profiles Triton/template matmul configs and fuses pointwise epilogues into templates when max_autotune is on (docs). Roofline: L4/A100 GEMMs at 45-148 FLOP/B are below ridge (403/201); fusing SiLU epilogue removes ~0.3-0.5 GB/minibatch forward traffic (each 32768x256 bf16 tensor = 33.6 MB; ~10 SiLU/residual chains => ~0.34 GB read+write), ~1.1 ms L4 (~6% PPO) plus better tile configs. Liger +20% throughput supports magnitude; cp current default Inductor may already fuse some pointwise into Triton epilogues after mm - inspect output code first. | **-10% to -25%** (uncertainty large; if Inductor already fuses most epilogues, lower end is pure GEMM config gain) | **+5% to +14%** | **0%** (Triton main supports CC 8.0+ only; do not rely on Inductor on sm_75; if Colab's torch/triton works, similar +5..+14% on the post-fp16 PPO share ~+3..+8%) | **+5% to +14%** (bandwidth-rich but still below ridge; similar or upper half) | Low (flags/options; ~10-20 LoC) | Medium: compile/autotune startup cost (minutes, cacheable); Triton-template numerics differ slightly from cuBLAS; autotune cache thrashes if shapes change (they are fixed); max-autotune turns graphs on by default - use the `-no-cudagraphs` mode explicitly; ensure eval/snapshot models don't each pay full autotune if not needed. | Compare per-method ms/step over 128 steps after warmup; `TORCH_LOGS=output_code` or Inductor cache inspect to confirm fused epilogue kernels; nsys kernel list: fewer standalone SiLU copies; verify loss/stats parity over 1 update and learning curve over ~100 updates. |
| C4 | **Custom fused kernels for LayerNorm+Linear and SiLU/residual epilogue** (Triton/CUDA extension, or rely on C3 templates first). In `_PreNormResBlock.forward` (`h = F.silu(self.fc1(self.norm(x))); return x + self.fc2(h)`) and encoder `Sequential` blocks. | Mirage: RMSNorm+MatMul single kernel 1.5x A100 / 1.9x H100 vs hand-written fused baselines; Liger Triton fused norm/activation kernels +20% training throughput, -60% memory. Our LN forward writes 222.3 MB/minibatch and reads about as much again (total ~445 MB forward -> ~1.5 ms L4 if HBM-bound), with comparable backward traffic; residual+pointwise add more. Removing 50-70% of this traffic plausibly saves 0.9-2.2 ms/step. | **-5% to -13%** | **+2.6% to +7%** | 0% (custom CUDA could target sm75 but high effort; Triton path unlikely) | **+2.6% to +7%** | High (hundreds of LoC custom kernels + backward + tests; autograd wiring) | Medium-High: numerical parity of LN/SiLU gradients, fp16/bf16 dtype handling, non-contiguous/bias cases, maintaining across torch versions; only worth it if profiling shows LN/pointwise traffic still dominant after C3. | ncu `dram__bytes_read/write` per kernel and `sm__throughput`; nsys total kernel time; gradient check against unfused block; end-to-end PPO stats parity and throughput A/B. |
| C5 | **Rollout cast cleanup.** In `_packed_seat_obs`/`_seat_obs` (trainer lines 194-206) stop eager `.float()`; pass fp16 obs into the compiled `act_and_value`/`value` and move promotion inside compiled code (or store obs as bf16 on L4/A100 so autocast cast is exact/no-op). | Removes ~215 MB/step fp16->fp32->bf16 traffic (~0.72 ms on L4/T4 at 300 GB/s, 0.11 ms A100-40). Policy forward is small share of rollout; this only trims its prologue. | Rollout **-0.5% to -1.2%** (not PPO) | **+0.3% to +0.6%** | **+0.2% to +0.4%** | **+0.2% to +0.5%** | Low (~10-20 LoC) | Low: ensure feature math (`where`, norms, `cat`, LayerNorm) stays fp32/bf16 as intended; logits parity check vs current; fp16 storage already rounds obs identically. | Compare compiled graph input count/dtypes; ms per rollout step with nsys; logits max-abs diff < tolerance; e2e over 50 updates. |
| C6 | **Remove per-step host sync** `bool(out.truncated.any())` (trainer line 299). Options: compute V(terminal_obs) unconditionally for only truncated rows without host branch, cache V(terminal_obs) while terminal_obs unchanged (recompute when `truncated.any()` might be true only via lagged check), or use CUDA conditional node. | PyTorch CUDA docs/PyGraph: CPU-GPU synchronizations prevent overlap and expose launch latency; PyTorch 2 blog lists removing syncs as prerequisite for good graph captures. Here each step drains the queue: exposed host enqueue time 32x/update. Rollout dominated by env physics; on A100 shorter GPU step increases exposure. | Rollout **-0.2% to -1%** L4; **-1% to -4%** A100; **-0.1% to -0.5%** T4 | **+0.1% to +1%** | **0% to +0.5%** | **+0.5% to +2%** | Medium-High (correctness of terminal bootstrap tricky) | Medium: must keep exact V(terminal) for truncated rows; caching can be wrong if terminal_obs mutates per reset; any staleness changes value targets and learning. | Count `torch.cuda.set_sync_debug_mode("warn")` reports per step before/after; nsys gap after each env step; numeric equality of `buf.next_values` and advantages for a recorded update vs baseline. |
| C7 | **T4 compile support check, not a speed feature.** Try `--compile` on Colab T4; if Inductor/Triton errors or warns unsupported, run `--no-compile` with FP16 autocast + GradScaler (eager). Keep manual CUDA graph possible later on eager fwd/bwd if needed. | Triton main README: supported hardware CC 8.0+; PyTorch 2.0 launch page: Inductor supported Volta/Ampere only. Turing sm_75 predates that floor. Eager FP16 still uses FP16 Tensor Cores in cuBLAS. | Speed effect not counted (0% to +/-5% vs compile); prevents failed runs/wrong emulation path. | 0% | safety/correctness; **0% speed counted** (any compile fusion would be a bonus) | 0% | Low (flag test) | Low: verify with `TORCH_LOGS=output_code` errors; eager output is reference. | On T4 run a 1-update smoke test with and without `--compile`; record which path starts; compare M/s and stats; prefer the stable one. |
| C8 | **Minibatch 65536** (halve optimizer steps 128->64 per update; keep epochs=2, T=32, N=32768). Single flag change `--minibatch-size 65536`. | M=32768 already saturates 58/108 SMs; tail-wave waste ~1.9% -> ~0.9% on one GEMM shape; halves ~0.13-0.3 ms/step optimizer+clip+stats and graph launch count. No change in per-GEMM intensity or total FLOPs. | **-0.5% to -2%** | **+0.3% to +1%** | **+0% to +0.5%** | **+0.3% to +1%** | Low (flag exists) | Medium (algorithmic): half as many gradient steps per rollout changes PPO trajectory/learning; advantage normalization per update unchanged but clipping/step-size dynamics differ. | A/B seed-matched training >=100 updates: return/KL/explained-variance curves vs wall-clock; only adopt if learning per env-step is not hurt. |
| C9 | **Critic shrink (algorithmic lever, not systems).** Set `--critic-d-model 256` (already supported by `StrikerNet`, `critic_d_model=0` legacy means shared) or reduce critic blocks 2->1. | Critic is 66.5% of forward MACs (833,856 vs 420,288/row). 384->256 2 blocks: 397,504 MACs/row; total 817,792 = **-34.8% FLOPs**. PPO time should fall roughly proportionally to math+traffic removed (25-35%). 2->1 block at 384: 686,400 MACs/row, -11.8% FLOPs. | **-25% to -35%** (256-wide); ~-10% (one block) | **+14% to +21%** | post-fp16 **+14% to +21%** (f=0.5); current fp32 f=0.7: **+21% to +33%** | **+14% to +21%** | Low (flag/model config) | **High for learning**: value-function capacity drops; may slow or destabilize training and change reward curves. Not a free speedup; must be justified by learning ablation. | Train both archs seed-matched for >=300 updates; compare episodic return, value explained variance, KL, eval goals/min; report env-steps-to-threshold as well as M/s. |
| C10 | **Optional micro: CUDA_DEVICE_MAX_CONNECTIONS=1 / env tuning; stats accumulation without per-step `torch.stack(...).clone()`.** | CUDA guide defines env var; no published measurement for this workload. Stats stack/clone allocates tiny tensors 128x/update (~0.01-0.05 ms/step). | **0% to -2%** (env var, speculative); stats ~-0.1-0.3% | **0% to +1%** | **0% to +1%** | **0% to +1%** | Low | Low; env var may reduce overlap if multiple queues useful (we use one stream); purely empirical. | A/B 50 updates each with env var set/unset, report variance; drop if within noise. |
| C11 | **Not recommended now: megakernel/persistent kernel, PDL, conditional nodes, stream priorities, CUDA_MODULE_LOADING, pinned memory, allreduce.** | PDL sm_90+ only (CUDA guide); conditional nodes = dynamic control flow we don't have; persistent megakernel gains 10-50% on LLM decode (Ada-MK) or 5.7% PDL decode-step in TK study, requiring hundreds-thousands LoC of architecture-specific scheduling for a 16-GEMM MLP; module loading affects startup only; single GPU no collectives; buffers already GPU-resident. | ~0% (beyond C3/C4 fusion), possibly negative ROI | **0%** | **0%** | **0%** | Very high for megakernel | High | Not pursued; revisit only if profiling shows >30% in launch gaps after C2-C4. |

### 5.1 Per-GPU priority ordering (summary)

- **L4 (sm_89, 72 W, bf16 dense 121 TFLOPS, 300 GB/s):** C2 (fix recopy only if graphs kept; otherwise low
  priority) -> C3 max-autotune-no-cudagraphs/epilogue fusion (+5..14% e2e) -> C4 fused norm/linear if profile
  confirms traffic (+2.6..7%) -> C5 rollout cast cleanup (+0.3..0.6%) -> C6 optional -> C8 optional; C9 only
  with learning validation. Expected realistic stack without architecture change: PPO -15..-35% -> e2e
  +8..+21%; with critic shrink potentially +25..+45% but learning risk. Ceiling analysis in sec. 4.3/6.
- **T4 (sm_75, 70 W, 8.1 TFLOPS fp32 / 65 TFLOPS fp16 TC, 300-320 GB/s, 16 GB):** C1 FP16 autocast +
  GradScaler is by far the dominant change (+60..+156% e2e depending on PPO share; +110..+156% at f=0.7).
  C7 verify/disable torch.compile on Turing. Then C2/C5 small; skip C3/C4 (Triton unsupported main, custom
  kernels high effort). T4 rollout may also be slow (FP32 physics on 8.1 TFLOPS/40 SMs vs L4 30.3 TFLOPS/58 SMs);
  another subagent's GPU-variant data should refine f_T4.
- **A100 (sm_80, 108 SMs, 312 TFLOPS dense bf16, 1555-2039 GB/s, 40/80 MB L2, 250-400 W):** C2 graphs
  relative gain largest here because GPU time per step is small (PPO floor 0.79 ms vs 2.04 on L4; same host
  CPU/launch path) -> +3..+11% e2e; C3 fusion +5..+14%; C4 +2.6..7%; C5 small; C6 host sync relatively more
  important; C9 critic shrink also gives large absolute rollback of PPO time (PPO share may be smaller if
  A100 rollout scales more, so compute e2e with measured f_A100). TF32 flag already on is irrelevant under
  bf16 autocast. 40GB vs 80GB SKUs differ only in bandwidth/L2/TDP, not tensor throughput; 80GB SXM reaps
  +31% bandwidth over 40GB PCIe, so memory-bound fusion changes matter slightly less there.

---

## 6. CUDA graphs / fixed-shape graphed PPO update: final assessment and ceiling

1. **Is the recopy bug real and fixable?** Yes. The graphed callable's inputs include the full 1.15 GB obs
   buffers and 30 MB auxiliary buffers; cudagraph trees copies them every replay, turning a 18 MB gather into
   a 1,200 MB device copy (2.40 GB R+W), i.e. >=8.0 ms/minibatch, >=1.02 s/update on L4/T4. Hoisting the six
   `index_select`s and casts outside the graph makes the copy 64x smaller; manual static-buffer graphs make it
   zero. Recovery vs broken graph: back to >= the 1.05 M/s reported baseline (+67% on the 0.63 M/s graphed run)
   [MEASURED repo comment; mechanism verified in PyTorch source and PyGraph's independent 24%/17% e2e copy
   measurements].
2. **Will the fixed graphed PPO update be a big win on L4? No, probably not by itself.** It only removes host
   dispatch and inter-kernel bubbles. The current 17.31 ms/step is dominated by GPU work (11.8% of dense-BF16
   peak-equivalent; GEMMs are memory-bound at these widths; LayerNorm/pointwise traffic is hundreds of MB per
   minibatch). Plausible remaining launch gap 0.3-1.0 ms/step -> PPO -2..-6% -> e2e +1..+3%. It is a cheap,
   principled fix worth landing (with C2 Option A) mainly so that `max-autotune` (which turns graphs on by
   default) and larger-region captures are safe; if measurement shows gap <0.5 ms/step, leave graphs off.
3. **On A100 the graph answer is more positive** (+3..+11% e2e estimate) because the GPU is 2.6x faster at
   bf16 peak and 5.2x higher bandwidth, so the fixed host overhead is a larger fraction; still not a 2x lever.
   **On T4 fp32**, graphs are irrelevant next to the 8x fp16 Tensor Core lever; after fp16 they behave like L4.
4. **Ceiling with current architecture on L4 (rollout unchanged 1.978 s/update, batch 2.097M agent-steps):**

   | PPO ms/step | PPO s/update | e2e M/s | e2e vs 0.50 M/s | Comment |
   |---|---|---|---|---|
   | 17.31 (measured) | 2.216 | 0.50 | 0% | today (default compile, graphs off) |
   | 12.0 | 1.536 | 0.60 | +19% | modest fusion/config gains |
   | 10.0 | 1.280 | 0.64 | +29% | |
   | 8.0 | 1.024 | 0.70 | +40% | |
   | 6.0 | 0.768 | 0.76 | +53% | |
   | 4.1 | 0.525 | 0.84 | +68% | |
   | 2.04 (100% dense peak, unattainable with pointwise cost) | 0.261 | **0.938** | **+87%** | hard compute-floor ceiling from PPO alone |

   At a realistic 30% of dense peak (6.8 ms/step) e2e ~0.73 M/s (+47%). To reach 1.0 M/s e2e total update
   time must be <=2.097 s: with PPO at the 0.261 s floor, rollout must drop to <=1.836 s (**rollout >=1.142 M/s,
   +7.7%**); at PPO 0.87 s (30% efficiency) rollout must be <=1.227 s (**>=1.71 M/s, +61%**). So the 2x goal
   requires rollout improvements (other workstream) and/or the critic-shrink algorithmic lever; PPO systems
   tuning alone is bounded at +87% even at an unreachable perfect-efficiency roof.
5. **What to measure first on L4 (one Colab run, ~15 min):** (a) default compile, graphs off: per-step CUDA
   event timing of gather+cast, fwd, bwd, clip, AdamW, stats; sum of nsys kernel durations vs wall; gap
   fraction. (b) same with C2 hoisted gather + `--cudagraphs`: confirm replay copy nodes ~18.6 MB and gap
   reduction. (c) `max-autotune-no-cudagraphs`: per-step time and whether standalone SiLU/LN kernels shrink.
   This directly turns the 0.3-1.0 ms gap and the 10-25% fusion estimates into measured numbers before more
   engineering.

---

## 7. Explicit caveats

- No GPU was available to this subagent (local box has only GTX 960/970); everything tagged ESTIMATE is
  arithmetic or literature judgement. The only in-repo speed numbers used are the user's brief (rollout
  1.06M/s / e2e 0.50M/s) and the trainer comment recording 0.63 vs 1.05M/s e2e for graphed PPO; they were not
  independently re-measured here and may come from different configuration snapshots.
- The trainer is being actively edited by another agent (`E:\rl-bot\unlabeled`, uncommitted changes); line
  numbers refer to the state read during this research (`tools/train_d3_1v1.py` 1041 lines, `python/rl_arch.py`
  394 lines). The logic referenced (`CompiledPolicy`, `ppo_minibatch_loss`, `ppo_update_fast`, `RolloutStorage`,
  `StrikerNet`, AMP selection at lines 635-637) matched those files at read time.
- NVIDIA L4 specs verified on the product page: dense BF16/FP16 is 121 TFLOPS (242 is with sparsity). T4 L2
  (4 MB) and A100 80GB L2 (80 MB) were not printed in the fetched datasheets; treat as commonly reported and
  query `torch.cuda.get_device_properties` on the actual Colab instances. T4 SM count (40) is derived from
  the datasheet's 2,560 CUDA cores (64 per SM on Turing).
- Colab's assigned SKU (L4, T4, A100 PCIe/SXM 40/80GB) and its PyTorch/Triton versions vary; run the
  validation measurements per assigned GPU. T4 `torch.compile` support is the least certain item (current
  Triton main documents CC 8.0+, whereas older Triton/PyTorch releases supported sm_75); the FP16 recommendation
  holds whether or not compile works.
- Two "big" claims are deliberately separated: (1) fixing the recopy eliminates a measured ~1 s/update
  self-inflicted cost and recovers the broken-graph regression, but graphs' incremental gain over good
  compile-off is small on L4 and moderate on A100; (2) the largest per-GPU lever on T4 is FP16 Tensor Cores
  and on L4/A100 is fusion/bandwidth (plus optionally critic capacity), not launch elision.
