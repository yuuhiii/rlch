# Low-precision numerics and approximations for the 1v1 PPO trainer on L4 (Ada sm_89)

**Research date:** 2026-12-19. **Scope:** `E:\rl-bot\unlabeled\tools\train_d3_1v1.py` and `python/rl_arch.py` (read-only), Colab **NVIDIA L4 (sm_89, 58 SMs, 24 GB, 300 GB/s, 48 MB L2, 72 W TDP)**. No L4 measurement was possible from this machine (local torch is CPU-only); all bot-specific percentages are **model-based ESTIMATES** from the code audit, the saved-tensor/roofline measurements in `trainer-profile.md` / `metrics-and-experiments.md`, and cited published measurements on other GPUs. Hardware/software support and literature claims are verified at the URLs in §9.

---

## 0. Bottom line

1. **L4 really does have 2× BF16 dense Tensor throughput in FP8 and INT8.** NVIDIA's L4 page lists TF32 120, FP16 242, BF16 242, FP8 485 TFLOPS and INT8 485 TOPS **with sparsity** — i.e. **dense 60 / 121 / 121 / 242.5 / 242.5** ([NVIDIA L4](https://www.nvidia.com/en-us/data-center/l4/)). The trainer already uses native BF16 on L4, so **FP16/TF32 cannot speed it up**; only FP8 or INT8 offer a higher Tensor-Core ceiling.
2. **Ada supports FP8 only in the simplest recipe: per-tensor scaling (E4M3 forward / E5M2 backward), with FP32 accumulation and master weights.** Transformer Engine lists **FP8 per-tensor (`DelayedScaling`, `Float8CurrentScaling`) as supported on sm_89**, requiring cuBLASLt ≥ 12.1.3.x; **block scaling, MXFP8 and NVFP4 are not supported on Ada** (Hopper/Blackwell respectively) ([TE support matrix](https://docs.nvidia.com/deeplearning/transformer-engine/support_matrix.html)). Ada/Hopper need a physically transposed FP8 tensor for the backward pass; Blackwell does not ([TE performance](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/performance_considerations/performance_considerations.html)).
3. **FP8/INT8 is a real but modest lever here: predicted +3–18% e2e (central ~+8–12%, i.e. 1.05–1.20×)**, using FP8 on hidden 256/384-wide GEMMs while keeping LayerNorm, softmax/log_softmax, loss, GAE, rewards, AdamW and master weights FP32. **Critic-only FP8** is the low-risk first step (**+2–10% e2e**, central ~+5–7%) because the critic is 66.5% of forward FLOPs and value regression is not coupled to PPO importance ratios. **INT8 mixed-precision training** could reach a similar range but has worse tooling/effort and no peak advantage over FP8 on L4.
4. **7–10× (and 7–9×) is not physically enabled by precision alone.** Even in a hypothetical perfect scaling where all PPO math+activation traffic halved and rollout was untouched, e2e goes from 4.11 s to ~3.04 s = **1.35×** (+35%). Rollout is ~1.98 s and dominated by host/launch gaps (GPU-only lower bound ~0.3–0.45 s), which FP8 does not remove. FP8's nominal 2× peak is also eroded by (a) unchanged 300 GB/s HBM, (b) high-precision GEMM outputs and LN/SiLU/residual tensors that remain BF16/FP32, (c) quantization/transpose/amax overhead on small 256/384-wide layers, and (d) the trainer already being launch/memory-latency bound (~7% of BF16 peak). With the main report's other levers stacked in, FP8 may add roughly ×1.05–1.2 on top of ~2–2.7× — still far short of 7–9×. Reaching 7–9× would require cutting the actual work by ~4–5× (epochs, critic size, batch/update structure, possibly a smaller network) plus near-perfect scheduling; that is an algorithmic/quality trade-off, not low-precision numerics.

---

## 1. What the trainer actually computes and where precision sits

Default network (verified in `rl_arch.py` and `trainer-profile.md` §3.1): `d_model=256`, `d_pad=96`, `n_blocks=2`, separate `critic_d_model=384`, `critic_blocks=2`, 90 discrete actions. `1,254,144` MACs/row forward (2.508 MFLOP/row), `1.262M` fp32 parameters (5.06 MB weights, ~20 MB with grads+AdamW moments — negligible traffic).

### 1.1 Linear layers, FLOP share, and FP8 shape eligibility

| Linear | K→N | MAC/row | Share of fwd MACs | FP8 on Ada? | Recommendation |
|---|---|---:|---:|---|---|
| actor core | 112→256 | 28,672 | 2.3% | K,N multiples of 16 | Keep BF16: raw heterogeneous input features |
| actor pad | 170→96 | 16,320 | 1.3% | K=170 not mult. of 16; would pad to 176 | Keep BF16 |
| actor fuse | 352→256 | 90,112 | 7.2% | yes | FP8 candidate |
| actor blocks fc1/fc2 ×4 | 256→256 | 262,144 | 20.9% | yes | FP8 candidate (largest actor block) |
| actor head | 256→90 | 23,040 | 1.8% | N=90 not mult. of 16; pad to 96 or keep BF16 | **Keep BF16/FP32** (policy logits) |
| critic core | 112→384 | 43,008 | 3.4% | yes | Keep BF16 (input features) |
| critic pad | 170→96 | 16,320 | 1.3% | padding needed | Keep BF16 |
| critic fuse | 480→384 | 184,320 | 14.7% | yes | FP8 candidate |
| critic blocks fc1/fc2 ×4 | 384→384 | 589,824 | 47.0% | yes | **FP8 candidate, biggest single pool** |
| critic head | 384→1 | 384 | 0.03% | N=1 not mult. of 16 | Keep BF16/FP32 (value output) |

- **Hidden block+fuse GEMMs = 1,126,400 / 1,254,144 = 89.8% of forward MACs**, all with K,N divisible by 16. Encoders+heads are only 10.2% of MACs and are the numerically sensitive/raw-feature parts — leaving them BF16 is cheap and safe.
- TE's FP8 Linear requires both dimensions divisible by 16; TorchAO's `_scaled_mm` path notes N and K must be multiples of 16 ([TE FP8 primer](https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html), [torchao/config.py](https://raw.githubusercontent.com/pytorch/ao/main/torchao/float8/config.py)). This matches the table above.
- FLOPs per update: rollout policy forward 5.26 TFLOPs (plus a redundant `model.value(terminal_obs)` ~3.5 TFLOPs when truncations fire); PPO 30.69 TFLOPs full-batch (2 epochs × 64 minibatches of 32,768 rows × 7.316 MFLOP/row), ~24.55 TFLOPs with 20% opponent-masked samples. Current measured e2e ≈0.48–0.51 M agent-steps/s at 0.48–0.51 M/s → 4.11–4.37 s/update, split ≈1.95–2.25 s rollout / ≈2.11–2.19 s PPO.

### 1.2 Current numeric path (code audit)

- **Master weights and optimizer:** all parameters fp32; fused AdamW fp32 with fp32 moments; `clip_grad_norm_` on fp32 grads. Do **not** change these.
- **AMP:** `torch.autocast("cuda", dtype=torch.bfloat16)`. Per PyTorch's autocast op list, `linear/mm/bmm/addmm/matmul` run BF16; `layer_norm`, `log_softmax`, `softmax`, `exp`, `log`, `mse_loss`, reductions explicitly autocast to FP32; unlisted ops run in their input dtype ([PyTorch AMP docs](https://docs.pytorch.org/docs/2.16/amp.html)). In this model LayerNorm and log_softmax are fp32, the linear GEMMs bf16; `_features` (where/flip/sub/vector_norm/cat) runs fp32, then is cast to bf16 for the first Linear.
- **Rollout storage:** `q`, `kvp` stored fp16 (`OBS_DTYPE=torch.float16`, ~1.15 GB at T=32,N=32768); `logp, values, next_values, rewards` fp32; actions int64. PPO gathers then casts `fp16→fp32→bf16` for GEMMs. Rollout `act_and_value` computes `log_softmax(logits.float())`, fp32 Gumbel noise and logp; `value.float()` fp32.
- **PPO loss:** `evaluate_actions_and_value` returns fp32 logp/entropy/value; `log_ratio = new_logp.float() - b_logp`, `ratio=exp(log_ratio)`, clipped surrogate with `clip_eps=0.2`, MSE value loss, entropy bonus, approx-KL all in fp32. **GAE (`compute_gae`), reward stack `PyRewards`, return normalizer, advantage normalization are fp32** and are <0.2–0.5% of time. Leave them untouched.
- **Analyze only the counts:** measured saved activations for backward are **22,308 B/sample in bf16** (vs 42,660 B fp32), 0.731 GB/minibatch at 32,768 rows; with 2 × 128 passes ≈**187 GB/update** HBM traffic. Of these 22,308 B, CPU `saved_tensors_hooks` reproduce the structure: **linear inputs = 9,192 B/sample (41.2%)**; the rest are LayerNorm inputs (5 per trunk), SiLU inputs (4 per trunk), residual/feature/logit tensors that stay BF16/FP32. Hidden block+fuse linear inputs alone = **6,784 B/sample = 30.4%**.

### 1.3 What must stay high precision for PPO, and what can tolerate FP8

| Component | Current | Why | Recommended precision |
|---|---|---|---|
| Rewards, GAE, returns, advantage normalization | fp32 | Error propagates into every policy gradient; tiny cost | **fp32, unchanged** |
| `log_softmax`, entropy, `log_ratio`, `exp(ratio)`, clip, MSE, KL | fp32 | exp/softmax and clipping boundaries are sensitive; ratio noise directly changes PPO gradients | **fp32, unchanged** |
| Actor head logits → sampling (`argmax`, Gumbel), stored `logp` | fp32 softmax on bf16-head logits | Behavior/target logp mismatch distorts importance ratio; entropy term | **Keep actor head and actor path BF16** (safest); never FP8 logits/softmax |
| Critic head value, `critic_norm` | bf16 GEMM + fp32 out | Value target/GSAE bias; only 384 MACs/row so zero speed benefit from FP8 | **BF16/FP32** |
| LayerNorm, SiLU, residual features | fp32 / bf16 | TE docs and FP8 paper both keep non-GEMM ops high precision; residual FP8 without calibration hurt | **Keep high precision** |
| Hidden GEMM inputs/weights (256/384 blocks, fuse) | BF16 | 89.8% of MACs; well-conditioned by preceding LayerNorm | **FP8 per-tensor (E4M3 fwd, E5M2 bwd) candidate** |
| Gradients accumulation, AdamW moments, master weights | fp32 | Small updates vanish if stored BF16/FP8 deterministically; optimizer is cheap | **fp32, unchanged** |
| Rollout `q/kvp` obs buffer | fp16 | Already reduced; heterogenous features; ~25–90 GB/update only | **Keep fp16**; don't lower to FP8 now |

**Policy sensitivity detail.** PPO's `ratio = exp(new_logp - old_logp)` is near 1 at the start of each epoch; clipping activates at ±0.2. Quantizing hidden GEMMs perturbs logits by roughly a fraction of a percent to a few percent of their scale; that changes logp by ~O(δlogit), potentially a few percent of ratio, and flips clip-boundary samples/noise. This is smaller than the clip window but nonzero, and it is **not** zero-mean across the coupled actor/critic. Recent RL-specific work shows why precision mismatch matters:
- **Jet-RL** finds the common "BF16 trainer + FP8 rollout" split causes instability/collapse under long-horizon reasoning tasks because of train/rollout mismatch; using a **unified FP8 precision flow in both training and rollout** restores stable convergence, reporting up to 33% rollout speedup, 41% training-phase speedup and **16% end-to-end** over BF16 with negligible accuracy degradation (arXiv:2601.14243, Jan 2026 preprint).
- **FP8-RL** uses FP8 W8A8 rollout + KV cache with importance-sampling correction for LLM RL, up to 44% rollout throughput, comparable learning to BF16 (arXiv:2601.18150).
- **Towards Full Pipeline FP8 RL** reports full-pipeline FP8 can still cause entropy surges/garbled outputs because compounded quantization noise distorts the importance ratio and pushes negative-advantage samples out of the trust region; their "Calibrated Clipping" fix restores BF16-comparable performance (arXiv:2609.22870, Sep 2026 preprint).

**Implication for this trainer:** for the policy, FP8 in PPO but BF16 in rollout is the mismatch pattern warned about above. Either (a) **apply FP8 to the critic only** (actor/rollout/PPO actor path unchanged BF16 — best risk/reward), or (b) apply FP8 to both actor and critic hidden GEMMs in **both** rollout and PPO, keeping the actor head, `log_softmax`, logp and ratio FP32; note rollout FP8 adds quantization overhead in the latency-bound rollout for little gain. Monitor `approx_kl`, clip fraction and entropy for surges.

---

## 2. Hardware and software support facts (verified)

### 2.1 L4 (Ada sm_89) peak throughput

| Format | Dense peak | With 2:4 sparsity | Notes on L4 |
|---|---:|---:|---|
| FP32 vector | 30.3 TFLOPS | — | Already unused for GEMMs |
| TF32 Tensor Core | 60 TFLOPS | 120 | Half BF16 dense; no speed benefit |
| FP16 Tensor Core | 121 TFLOPS | 242 | Same peak/bytes as BF16; GradScaler needed |
| BF16 Tensor Core | 121 TFLOPS | 242 | Current trainer path |
| FP8 Tensor Core (E4M3/E5M2) | **242.5 TFLOPS** | 485 | Per-tensor scaling only on Ada |
| INT8 Tensor Core | **242.5 TOPS** | 485 | INT32 accumulate; explicit scales/dequant; tooling immature |

All from [NVIDIA L4 product page](https://www.nvidia.com/en-us/data-center/l4/) (page lists 120/242/242/485/485 with footnote "shown with sparsity; one-half lower without"). Memory 24 GB, 300 GB/s, TDP 72 W; L2 48 MB (Ada architecture / prior report). Dense BF16 ridge = 121/0.3 = **403 FLOP/B**; FP8 ridge = 242.5/0.3 = **808 FLOP/B**.

### 2.2 cuBLASLt / Transformer Engine / PyTorch on Ada

- **Transformer Engine (TE):** README: "FP8 training on NVIDIA Hopper, Ada, Blackwell, and Rubin GPUs" ([README](https://raw.githubusercontent.com/NVIDIA/TransformerEngine/main/README.rst)). Support matrix: sm_89 (L4/L40S/RTX 40) supports BF16 and **FP8 per-tensor only** (DelayedScaling and Float8CurrentScaling); **needs cuBLASLt ≥12.1.3.x** on Ada; **no FP8 block scaling, no MXFP8, no NVFP4** ([support matrix](https://docs.nvidia.com/deeplearning/transformer-engine/support_matrix.html)). Default recipe on sm_89 = `DelayedScaling`.
- **TE FP8 recipes:** *Delayed scaling* computes one FP32 scale per tensor from a history of previous amax values (1 tensor read for quantization; clipped outliers if distribution shifts); *current scaling* computes amax on the fly (2 tensor reads; more robust to distribution shift, more overhead). Defaults: E4M3 for forward activations/weights, E5M2 for gradients (range ±448 for E4M3, ±57,344 for E5M2) ([TE delayed scaling](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/fp8_delayed_scaling/fp8_delayed_scaling.html), [TE current scaling](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/fp8_current_scaling/fp8_current_scaling.html), [TE primer](https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html)). For PPO, weights change every minibatch and data shifts with curriculum/opponent mix, so long amax history is a staleness risk; current scaling or short-history delayed scaling should be A/B'd.
- **What TE actually does in FP8 Linear (Ada/Hopper):** forward quantizes input and weight (both rowwise and columnwise copies needed because backward wgrad/dgrad access transposed layouts), runs FP8 GEMM, returns **high-precision (BF16/FP32) output**; backward quantizes output gradient (rowwise and columnwise), runs FP8 dgrad and wgrad GEMMs, returns input grads and **weight grads in high precision**. Linear operations are low precision; attention/LayerNorm/softmax etc. default high precision ([TE introduction](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/introduction/introduction.html)). Transposes/requantization on Ada are real overhead; TE provides fused `LayerNormLinear` to quantize directly out of LN, which suits our pre-norm blocks.
- **Memory caveat from TE:** FP8 does **not** always reduce memory vs BF16. Example single-layer measurement: BF16 after forward 6.00 MB (2 MB weight + 2 MB input saved + 2 MB output) vs FP8 6.02 MB (2 MB high-precision weight + 1 MB FP8 weight copy + 1 MB FP8 input saved + 2 MB output). For deep nets the saved activations dominate over the extra FP8 weight copy, so savings approach the fraction of activations that are quantized linear inputs — not 50% of the whole graph. If both rowwise and columnwise FP8 copies are kept, savings can vanish; `save_original_input=True`/recompute options trade reads for memory ([TE performance considerations](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/performance_considerations/performance_considerations.html)).
- **Accumulation / fast accum:** standard FP8 MMA accumulates in higher precision (FP32) and returns high precision; TorchAO exposes `Float8GemmConfig(use_fast_accum=...)`, documented as "use fast accumulation in lower precision. This can improve performance but may reduce numerical accuracy." Its default `Float8LinearConfig` sets `use_fast_accum=True` for the forward (output) GEMM and **False for grad_input and grad_weight** ([torchao/config.py](https://raw.githubusercontent.com/pytorch/ao/main/torchao/float8/config.py)). There is no FP8 master-weight/optimizer accumulation in TE's default recipe: master weights, optimizer states, gradient accumulation and loss stay FP32/BF16. FP8-resident weights/Adam states are research (CoSR, §4).
- **PyTorch / TorchAO:** `torch.nn.functional.scaled_mm` / `torch._scaled_mm` expose FP8 GEMM with cuBLASLt; TorchAO's `float8` training has recipes `tensorwise` (cuBLAS tensorwise kernel, fastest, default; static per-tensor default dtype E4M3 inputs/weights and E5M2 grad_output), `rowwise` (CUTLASS rowwise kernel, E4M3 everywhere, power-of-2 floor scales) and `rowwise_with_gw_hp` (weight-gradient GEMM in high precision). It notes `_scaled_mm` requires N and K multiples of 16, provides `emulate=True` fallback, and warns for small shapes speedup <1 ([TorchAO training docs](https://docs.pytorch.org/ao/main/workflows/training.html), [float8_ops.py](https://raw.githubusercontent.com/pytorch/ao/main/torchao/float8/float8_ops.py)). **The TorchAO rowwise CUTLASS kernel and TE block-scaling recipes are not confirmed/available on sm_89; on Ada rely on the per-tensor cuBLASLt path.**
- **INT8:** cuBLASLt/Tensor Cores support INT8 GEMMs, but PyTorch has no stable autograd INT8 linear training; TorchAO's INT8 mixed-precision training is a prototype (`torchao/prototype/quantized_training`), supports only **row-wise scaling**, keeps weights in original precision for mixed-precision training, requires explicit fake-quant/STE/dequant and recommends leaving `grad_weight` in high precision if convergence is an issue ([torchao prototype README](https://raw.githubusercontent.com/pytorch/ao/main/torchao/prototype/quantized_training/README.md)). INT8 weight-only quantized training (weights stored int8, upcast to BF16 for matmul) gives **no compute speedup**: their Llama2-1B RTX 4070 Ti SUPER table shows INT8 QT compile 8,700 tok/s vs BF16 compile 9,000 tok/s, with small memory savings. Here weights are only ~5 MB total, so weight-only quantization is pointless.
- **Sparsity:** L4's 2× sparse peak (485 FP8/INT8, 242 BF16) is structured 2:4 sparsity; exploiting it needs sparse training/pruning + cuSPARSELt sparse GEMM kernels, loses accuracy/generality, and does not help a launch/memory-bound MLP. Not recommended.
- **`torch.compile`:** TE/AutogradFunction and TorchAO float8 integrate with compile on H100/B200 per docs, but on L4 must verify graph breaks, transposes and compile startup; the current trainer compiles `ppo_loss` and actor methods. Run the L4 smoke test before trusting any prediction.

---

## 3. Accuracy evidence for FP8/INT8/BF16 training

### 3.1 FP8 (published, mostly supervised LLM/CV)

- **FP8 Formats for Deep Learning (Micikevicius et al., NVIDIA/Arm/Intel, arXiv:2209.05433):** proposes E4M3/E5M2; training experiments were **simulated FP8** (clip inputs of GEMMs to FP8 values, wider arithmetic). Result: FP8 training "matches FP16/BF16 training results" over CNNs, RNNs, Transformers up to GPT-175B with unchanged hyperparameters. Concrete deltas from Tables 2–4: DeiT-small 80.08→80.02; ResNet-50 76.71→76.76; MobileNetV2 71.65→71.04 (noted exception); Transformer-XL Large perplexity 17.80→17.75; GPT-1.3B 10.62→10.66; GPT-175B 6.65→6.68 (75% of training). Scaling matters: casting to FP8 **without per-tensor scaling** made GPT-1.3B perplexity 11.0; even with calibration, quantizing residual connections in addition to GEMM inputs required per-tensor scales (10.29/10.44 vs 10.19 BF16). Recommendation in paper: quantize only inputs to GEMMs; leave outputs/nonlinearities/normalizations high precision ([HTML](https://arxiv.org/html/2209.05433v2)).
- **FP8-LM (arXiv:2310.18313):** FP8 mixed precision including 8-bit gradients, optimizer states and distributed training for GPT-175B on H100: **39% real memory reduction and 75% faster than BF16 Megatron-LM**, surpassing NVIDIA TE by 37%, no hyperparameter changes; claims applicability to instruction tuning and RLHF. This is large-scale H100 evidence, not small-MLP/L4.
- **TorchAO float8 measured e2e:** H100 Llama3-8B (`torch.compile`, FSDP2): BF16 6,150 tok/s; float8 tensorwise+FP8 all-gather **7,689.5 tok/s (+25.0%)**; rowwise+BF16 all-gather 6,768 tok/s (+10.05%). B200 Llama3-8B: tensorwise +25.4%, mxfp8 +20.0%, rowwise +4.0%. Docs: speedups up to 1.5× at 512 GPUs/405B, up to 1.25× at 8 GPUs/8B; "E2E speedups increase as M,K,N increase"; for small shapes speedup <1 due to amax/cast overhead, medium shapes depend on shape/framework ([training docs](https://docs.pytorch.org/ao/main/workflows/training.html)). Our layers have large M (32,768 rows) but small K,N (256–480), so they sit below the shapes where 25% e2e is achieved.
- **NVIDIA TE/L4:** TE supports Ada FP8 per-tensor, but no published TE L4 training speedup/accuracy table for an MLP of this size was found; do not extrapolate H100 LLM speedups (1.25–1.5× e2e) directly to L4.

### 3.2 INT8 / QAT

- **Jacob et al., arXiv:1712.05877:** integer-arithmetic-only quantization with quantization-aware training (fake quant + straight-through estimator), preserves end-to-end accuracy post-quantization on MobileNet/Inception/ResNet for ImageNet/COCO. Foundational for INT8 inference/QAT, not evidence of training throughput gains.
- **LSQ (Esser et al., ICLR 2020, arXiv:1902.08153):** learned step sizes for 2–4 bit QAT; can train 3-bit models to full-precision baseline accuracy on ImageNet. Shows low-bit QAT can preserve accuracy with enough training/step-size tuning; also shows QAT fake-quant overhead and per-layer scale tuning needed — heavier than FP8 mixed precision where weights/optimizer stay high precision.
- **TorchAO AQT/4-bit ResNet (arXiv:2105.03536):** quantization-aware training can act as a regularizer; 4-bit/8-bit quantized ResNets Pareto-dominate BF16 compute-quality at inference. Again inference-oriented; for our goal (faster training) actual INT8 Tensor Core forward/backward is required.
- **TorchAO INT8 mixed-precision prototype (measured on RTX 4090, Ada):** Llama2-1B pretraining on C4, 1.3B tokens: BF16 **~17k tok/s, val loss 2.97**; INT8 mixed-precision (dynamic row-wise quantization, INT8 GEMMs, weights kept high precision) **~29k tok/s (~1.7×), val loss 2.90**, peak memory unchanged 19.47 GB ([README](https://raw.githubusercontent.com/pytorch/ao/main/torchao/prototype/quantized_training/README.md)). This is the strongest direct Ada evidence that INT8 Tensor Cores work and can be ~1.7× faster on a small/medium transformer with no loss; still requires prototype stack and row-wise quant.
- **Weight quantized training (INT8 weights stored, upcast):** no speedup (8,700 vs 9,000 tok/s) — avoid.
- **Master weights BF16 / FP8 / stochastic rounding:** TE introduction explains weights must stay high precision because small updates round away when stored low precision. CoSR (arXiv:2612.10972, Dec 2026 preprint) studies **FP8-resident online actor-critic RL** on DeepMind Control Suite and Meta-World: deterministic writeback in FP8 suppresses updates below a quantization step; independent stochastic rounding is insufficient because rounding errors interact across forward/backward GEMMs and Adam moments; their operator-aware joint stochastic rounding matches high-precision performance while reducing training-state and peak memory by **73.7% / 62.8%** ([CoSR](https://arxiv.org/abs/2612.10972)). This supports stochastic rounding only if one goes to FP8-resident weights/Adam (a memory play, research-grade, not needed for speed here).

### 3.3 RL-specific evidence

- **Jet-RL (arXiv:2601.14243):** BF16-train+FP8-rollout unstable; unified FP8 training+rollout gives up to +33% rollout, +41% training phase, **+16% e2e**, stable convergence, negligible degradation (LLM RL, preprints).
- **FP8-RL (arXiv:2601.18150):** FP8 W8A8 linear rollout + FP8 KV cache + TIS/MIS correction, up to **+44% rollout throughput** with BF16-comparable learning (LLM RL).
- **Calibrated Clipping (arXiv:2609.22870):** full-pipeline FP8 RL can show mid-training entropy surges because compounded quantization noise distorts importance ratios and zeroes gradients for negative-advantage tokens; calibrated clipping restores BF16-comparable performance across GRPO/DAPO, 8B–32B models. Caution for policy-side FP8.
- **CoSR (arXiv:2612.10972):** FP8-resident actor-critic online RL on DMC/Meta-World, comparable performance with joint SR; shows small-MLP RL can tolerate FP8 with the right rounding/optimizer treatment, but the main benefit reported is memory.
- **QuRL (ICLR 2026, arXiv:2602.13953):** quantized actor for rollout only (INT8/FP8), adaptive clipping + invariant scaling; reports 20–80% faster rollout and mitigates long-term collapse. (From arXiv API abstract; not separately fetched.)

**Gap:** no peer-reviewed study measures FP8/INT8 Tensor Core training of this StrikerNet/PPO bot or an MLP of this exact size in Rocket League-like control. Accuracy claims for the bot must therefore be established by the A/B gates in §6.

---

## 4. Bot-specific error tolerance and expected memory/compute savings

### 4.1 Activation-memory saving: the "187 GB → 94 GB" assumption is too optimistic

- Saved activations 22,308 B/sample bf16 → 0.731 GB/minibatch → ~187 GB PPO HBM traffic/update.
- Of that, only **GEMM inputs** become FP8 under TE/TorchAO; GEMM outputs, LN inputs/outputs, SiLU inputs, residual stream, logits/softmax stay BF16/FP32.
- Linear inputs = 9,192 B/sample (41.2%); hidden block+fuse linear inputs = 6,784 B/sample (30.4%).
- **Hidden GEMMs only:** saving one FP8 copy instead of BF16 for those inputs → 22,308 − 6,784/2 = **18,916 B/sample (−15.2%)**, PPO traffic ≈ **158.6 GB/update** (not 94 GB).
- **All 16 linear inputs (including encoders/heads):** 22,308 − 9,192/2 = **17,712 B/sample (−20.6%)** → ≈**148.5 GB/update**. Heads should stay BF16 anyway.
- **Every saved tensor FP8 (including LN/SiLU/residual/logits)** would be needed to approach ~94 GB (≈11–12 KB/sample). That contradicts TE/PyTorch/FP8-paper guidance to keep non-GEMM ops high precision and would likely hurt PPO; plus if rowwise and columnwise FP8 copies are both cached on Ada, bytes double and the saving vanishes (TE performance doc). Recomputing columnwise in backward or `save_original_input` trades memory for extra reads.
- Max theoretical HBM-time saving from hidden FP8: ~28 GB/update / 300 GB/s ≈ **0.09–0.10 s** at 100% peak; realistic ~0.05–0.10 s. Compare to PPO 2.13 s and e2e 4.11 s.

### 4.2 Compute floor and GEMM efficiency

- BF16 FLOP floors at 121 TF: rollout forward 5.26 TF → 43.5 ms/update; PPO 30.69 TF → **253.6 ms/update**. Total compute floor ≈0.297 s.
- FP8 on ~89.8% hidden MACs at 242.5 TF: PPO compute floor 30.69×(0.102/121 + 0.898/242.5) ≈ **139.5 ms** (−114 ms); with all GEMMs FP8 ~126.6 ms. FP8 peak is 2× BF16 only on the GEMM math; actual time saved is at most this floor difference.
- **Still memory-bound even in FP8:** with FP8 operands (1 byte) and BF16 output (2 bytes), a 256×256 layer's effective AI is ~171 FLOP/B (vs 128 BF16) and a 384×384 layer ~256 FLOP/B (vs 192), both far below FP8 ridge ~808 and even below achievable-BW BF16 ridge ~280–400. FP8 GEMMs do not become compute-bound; they save at most ~1.33× bytes for a square layer (input half, output unchanged) before quantization overhead.
- **Quantization overhead is material at N,K=256–384:** TorchAO docs state FP8 linear adds amax/cast work; speedup <1 for small shapes, approaches 2× only for large M,K,N. Delayed scaling needs one extra read of each quantized tensor; current scaling needs two; on Ada/Hopper backward also needs a transposed FP8 copy. Fusing LN+quantization (TE `LayerNormLinear`) or compile epilogues can recover some, but SiLU between fc1/fc2 still needs a separate quantize.
- **Roofline decomposition of observed PPO 2.13 s:** activation-memory floor ~0.62 s (187 GB/300), compute floor ~0.25 s; the remaining ~1.5 s is non-GEMM elementwise/LN/SiLU/softmax, gathers/casts, optimizer/clip/stats, launch/Python/host gaps. FP8 leaves most of that untouched and adds quant/transpose overhead. Rollout 1.98 s is even more latency-bound: GPU-only lower bound 0.3–0.45 s; host/launch gaps ~1.5–1.7 s; FP8 affects only part of rollout forward math/memory.

### 4.3 Predicted end-to-end speedups (first-order estimates, L4)

Baseline t_e2e ≈ 4.11 s (fresh) to 4.37 s (settled); t_roll ≈1.95–2.25 s; t_ppo ≈2.11–2.19 s. Two models bracket the estimate:

- **Proportional/roofline model:** suppose the GEMM+activation-traffic component of PPO (bounded by ~0.62 s memory + ~0.25 s compute, overlapping; realistically ~0.6–1.1 s of the 2.13 s) speeds up 1.3–1.8×, while the remaining ~1.0–1.5 s is unchanged and quantization/transpose adds 0.05–0.2 s. PPO becomes ~1.55–1.95 s → e2e 3.5–4.1 s → **1.02–1.18×**. If only critic is FP8 (~2/3 of GEMM work), PPO ~1.75–2.05 s → e2e +2–10%.
- **Published analogy:** TorchAO's H100 Llama3-8B tensorwise e2e gain +25%, B200 +25%, rowwise H100 +10%; scaled down for (a) small K,N and more relative overhead, (b) rollout host-bound untouched, (c) only ~90% hidden GEMMs in FP8, (d) Ada transposes, gives **+5–20% e2e (central ~+10%, 1.10×) for both trunks**, **+2–10% (central ~+5–7%) for critic-only**.

**Hard Amdahl cap:** even if all PPO time after accounting for non-GEMM ops is halved (PPO 2.13→1.065 s) with rollout unchanged (1.98 s), e2e = 3.045 s → **1.35×** (+35%). If rollout GPU work also improved by 0.1–0.15 s, ~1.40×. 7–9× (0.46–0.59 s/update) is impossible from precision: the FP8 ideal PPO floor alone is ~0.31–0.53 s plus rollout GPU-only lower bound 0.3–0.45 s, before host/launch/non-GEMM work.

---

## 5. Master table of precision/approximation changes on L4

Percentages are **throughput gain vs current trainer on L4 (ESTIMATE unless marked measured on other GPUs)**. Effort: S/M/H. "Risk" is learning-quality correctness risk.

| # | Change (specific to trainer) | Predicted L4 e2e | Accuracy risk | Effort | Hardware/support caveat | Validation |
|---|---|---|---|---|---|---|
| P1 | **FP8 per-tensor (E4M3 fwd/E5M2 bwd) on hidden block+fuse GEMMs of both actor and critic**, in rollout and PPO; keep actor/critic heads, encoders, LN, log_softmax, loss, GAE, AdamW FP32/BF16; FP32 master; `use_fast_accum=False` for backward (ideally all) | **+5–20% (1.05–1.20×), central ~+10%**; PPO phase −15–30%, rollout ~−2–8% | **Medium** (policy logit/ratio noise, clip-boundary flips, entropy/KL drift; need unified precision or actor BF16) | H | TE per-tensor only on sm_89; cuBLASLt≥12.1.3; shapes 256/384 divisible by 16; transpose/quant overhead; requires TE Linear integration + checkpoint compatibility + compile check | Fixed-batch logit/value deltas, policy KL, grad cosine; paired 600-update A/B eval Elo/goals vs Nexto at matched steps and wall time; watch approx_kl/clip/entropy |
| P2 | **FP8 critic trunk only** (critic fuse+blocks; actor fully BF16; value head FP32/BF16) | **+2–10%, central ~+5–7%** | **Low–Medium** (value bias/variance; GAE/advantages slightly noisier; policy path untouched) | M–H | Same TE/Ada caveats but only one trunk; critic 66.5% fwd FLOPs; easier to isolate | Value explained variance, vf_loss/MSE, return error, GAE stats; policy KL/clip should be unchanged; matched Elo |
| P3 | **FP8 only on PPO learner, rollout stays BF16** | Similar P1 PPO gain (~+3–12%) | **Medium–High**: old/new logp mismatch (BF16 behavior vs FP8 learner) distorts ratio; Jet-RL/Calibrated-Clipping warn | M | Same as P1 | Check epoch-start log_ratio bias/std; if >~0.02–0.05 or KL/entropy drift, use unified or critic-only |
| P4 | **FP8 with `use_fast_accum=True` on forward/backward** | +0–3% extra over P1 | Higher (lower-precision accumulation) | S | torchao fast accum documented as accuracy-reducing; not recommended for backward | Compare loss curves/grad cosine; reject if drift |
| P5 | **FP8 only for saved activations** (custom autograd: quantize stored linear inputs to FP8, dequantize to BF16 for BF16 GEMMs) | **+1–5%** (saves ~28–39 GB/update ≈0.09–0.13 s floor; adds quant/dequant kernels; compute unchanged) | Low–Medium (quantization error into dgrad/wgrad; no fast GEMM benefit) | M–H | Needs custom kernels/fake-quant; TE doesn't do this without FP8 GEMMs | Same as P1; measure kernel time; likely not worth standalone |
| P6 | **INT8 mixed-precision training** (row-wise dynamic A/W quant, INT32 accum, FP32 master; start with output+dgrad, grad_weight BF16; or critic-only) | **+5–20%, central ~+8–12%** (same peak as FP8; TorchAO Ada RTX4090 measured 1.7× tok/s on Llama2-1B, val loss 2.97→2.90) | Medium (coarse fixed-point, row scales/outliers; policy more sensitive; prototype) | H | TorchAO prototype only; no stable autograd; row-wise scaling; keep grad_weight HP if convergence issue | Per-row scale sanity, outliers, grad cosine, PPO KL/clip/entropy, paired Elo |
| P7 | **INT8 weight-only quantized training** (weights int8, upcast for GEMM) | **0 to −3%** | Low–Medium (update rounding unless SR; mostly memory) | M | TorchAO README measured 8,700 vs 9,000 tok/s; weights here only 5 MB | Not worth for speed; memory tests only |
| P8 | **QAT fake-quant/STE only** (no INT8/FP8 GEMM) | **−5 to 0%** during training (extra fake-quant ops) | Low (with QAT) | M | Only useful for deployment INT8/4-bit inference or combined with real low-precision GEMMs | Accuracy of converted model; not a speed lever |
| P9 | **BF16 master weights / FP8-resident weights+Adam (with stochastic rounding)** | ~0% compute speed; memory only | Medium–High (update swallowing; CoSR shows joint SR needed) | H | Research-grade; TE keeps FP32 master; CoSR DMC/Meta-World result | Track small-update statistics, weight-error, matched Elo |
| P10 | **FP16 autocast + GradScaler instead of BF16** | **0% on L4** (both 121 TF, 2 bytes); mandatory only for T4 | Low–Medium (range; loss scaling overhead; better mantissa) | M | Same GEMM throughput; no reason to switch on L4 | Only T4 migration |
| P11 | **TF32 GEMMs (`--no-bf16` or TF32 autocast)** | **0 to negative** (60 vs 121 TF; fp32-sized saved activations) | Medium (10-bit mantissa vs BF16 7-bit, but slower) | S | Already BF16 | No perf rationale |
| P12 | **2:4 structured sparsity / pruning** | **0 to negative** on this latency/memory-bound MLP; peak 2× only theoretical | Medium–High (pruning loss; sparse training) | H | Needs cuSPARSELt sparse kernels + sparse-aware training; not supported by plain Linear | Accuracy and kernel benchmark; not recommended |
| P13 | **Quantize/drop gradients** (top-k, threshold, BF16 grad accum, FP8 optimizer states) | **0% compute** (dense GEMMs unchanged); possible −1–3% from extra kernels; grad buffers only ~5 MB | Medium–High in RL (policy gradient noise, bias) | M | FP8 GEMM grads already in P1; no bandwidth bottleneck in grad buffers | Grad cosine, reward/Elo; not recommended |
| P14 | **FP8 obs buffers (`q/kvp`, 1.15 GB→0.58 GB)** | **+0–3%** (rollout buffer traffic ~25–90 GB/update) | Medium (heterogeneous features/outliers; raw inputs before LN) | M | First-layer input quant; per-feature scaling not per-tensor; shapes K=112/170 issues | Feature error analysis, policy KL, matched Elo; keep FP16 obs |
| P15 | **FP16/BF16 physics / reduced tick count** (`--ticks`) | **0 to +2% theoretical** (physics ~2% e2e, ≤6% rollout); reduced ticks changes MDP | **High** (breaks bit-exact FP32 oracle; contact/dynamics drift; changed control granularity) | H | Device code float-only; not a precision win | Parity tests would fail by design; quality A/B; not recommended |
| P16 | **Rewards/GAE/advantage in BF16/FP8** | **<0.5%** (prelude ~2–5 ms) | High (advantage noise drives all PPO gradients) | S | — | Not recommended; keep FP32 |
| P17 | **Lower-precision `log_softmax`/exp/ratio/loss** | **0 to +1%** (softmax/output elementwise is small bandwidth relative to GEMMs) | **High** (PPO ratio, clipping, entropy, KL) | S | PyTorch autocast deliberately keeps these FP32 | Not recommended; keep FP32 |
| P18 | **Algorithmic work cuts + scheduling** (epochs 2→1, critic 384→256, async overlap, fixed graphs/compile) — outside precision but needed for multi-x | **~2–2.7×** from main report; FP8 may stack ×1.05–1.2 on top → ~2.1–3.2×, not 7–9× | Medium–High (A1/A2); scheduling Medium | M–H | See `GPU_THROUGHPUT_RESEARCH.md` | Matched-step and matched-wall-time Elo |

**What is physically enabled:** FP8/INT8 Tensor Cores on L4 (2× dense BF16 peak, per-tensor FP8 or row-wise INT8), TF32/FP16 (no advantage), 2:4 sparsity (not useful). **What cannot give 7–10×:** precision alone; on this workload FP8 touches a fraction of a launch/host-bound loop and at best caps around ~1.35× even under perfect halving of PPO. 7–9× requires ~4–5× less actual work plus overhead elimination/overlap, which is an algorithmic redesign with quality risk, not a numeric-format change.

---

## 6. Recommended implementation and validation path

1. **Measure before integrating:** on L4, run a microbenchmark of `torch.nn.functional.scaled_mm` / TE `DelayedScaling` / `torchao.float8` tensorwise on the exact shapes `32768×256×256`, `32768×384×384`, `32768×480×384`, `32768×352×256`, with `use_fast_accum=False`, plus quantization/transpose overhead, and compare against BF16 cuBLAS. Check PyTorch/TE/cuBLASLt versions (`cuBLASLt≥12.1.3` on Ada), compile compatibility and whether `_scaled_mm` actually dispatches to FP8 on sm_89. If per-GEMM speedup is <1.2× or compile breaks, expected e2e gain shrinks toward +5%.
2. **Low-risk first production trial — critic-only FP8 (P2):** convert only `critic_blocks` fc1/fc2 and `critic_fuse` to TE/TorchAO FP8 per-tensor linear; keep `critic_core_in`, `critic_pad_in`, `critic_norm`, `critic_head`, actor entirely BF16/FP32. Accumulate grads fp32, AdamW fp32, `use_fast_accum=False` for grad GEMMs. This leaves policy ratios/sampling untouched and can yield roughly half the total FP8 benefit.
3. **If critic-only passes, trial both trunks (P1):** prefer applying FP8 to actor hidden blocks+fuse in **rollout and PPO together** (or accept keeping actor BF16 if rollout overhead/complexity is not worth ~2–5% e2e). Pad actor head N=90 only if you insist on FP8 head — don't; keep heads BF16. Use short amax history or current scaling because PPO weights/data shift each minibatch and curriculum stage. Guard NaN/Inf (E4M3 has no infinities; values saturate) and checkpoint state (amax history/scale if delayed).
4. **Validation gates (must be measured, not assumed):**
   - *Numerical:* on fixed checkpoint/minibatch compare BF16 vs FP8: mean/max |Δlogits|, |Δvalue|, policy KL between FP8 and BF16 distributions (target <1e-3–1e-2 nats/step), epoch-start `log_ratio` mean≈0 and std ≪ clip_eps (target ≲0.02–0.05), explained variance, gradient cosine per layer (>0.99 suggested), grad norm ratio, entropy. Compare a few minibatches across curriculum stages and with opponents.
   - *Learning:* paired 600-update runs from same checkpoint/seed (and ideally shared rollout seeds where possible) BF16 vs FP8; compare eval Elo/goals/scoring metrics vs Nexto, approx_kl, clip fraction, entropy, value explained variance at **matched environment steps and matched wall time**; require quality within run-to-run noise (e.g. no >5–10% matched-step degradation) and no entropy/KL drift/NaN. Because eval is noisy single-seed, run at least 2 seeds before declaring "no quality loss."
   - *Systems:* per-phase CUDA events (`t_roll`, `t_ppo`, per-GEMM), `ncu`/DRAM bytes, actual saved-activation memory, and end-to-end check that quantize/transpose overhead doesn't erase GEMM gains.
5. **Stack with the main report's levers, not alone:** fixed graph boundary, compile/epilogue fusion, terminal-bootstrap sync fix, snapshot/Nexto optimization, larger minibatch; then quality-gated epochs=1/critic-256 and bounded-staleness overlap. Expect ~1.05–1.2× on top of that stack; do not promise 7–9× from precision.

---

## 7. Direct answers to the lead's questions

- **L4 Tensor Core peaks (verified):** dense FP16 121, BF16 121, TF32 60, FP8 E4M3/E5M2 242.5, INT8 242.5 TFLOPS/TOPS; 2:4 sparse doubles each (242/242/120/485/485). HBM 300 GB/s, 48 MB L2, 24 GB, 72 W.
- **cuBLASLt/PyTorch/TE on Ada:** TE supports FP8 **per-tensor** DelayedScaling/Float8CurrentScaling on sm_89 (cuBLASLt≥12.1.3.x); torch `_scaled_mm`/`torch.nn.functional.scaled_mm` and TorchAO float8 tensorwise expose it; INT8 training is prototype TorchAO only. Hopper-only: FP8 block scaling, and MXFP8/NVFP4 are Blackwell-only. Ada backward GPUs need physical FP8 transposes.
- **FP8 accumulation/grads:** hardware FP8 MMA accumulates in higher precision (FP32) by default; `use_fast_accum` sacrifices accuracy; weight gradients and master weights stay high precision (BF16/FP32 output, FP32 optimizer); no FP8 accumulator in the optimizer. FP32 master weights are mandatory because low-precision master weights swallow updates.
- **FP8 vs BF16:** nominal 2× dense peak, but L4 stays 300 GB/s, making the FP8 ridge 808 FLOP/B; this MLP's layers remain memory-bound, only input/weight bytes halve while outputs/non-GEMMs stay high precision; measured big-model e2e gains are ~10–25% on H100/B200, not 2×, and small shapes can be slower.
- **Activation-memory saving:** 187 GB → **~149–159 GB** (−15 to −21%) realistically (hidden GEMMs only: ~158.6 GB; all linear inputs: ~148.5 GB), **not 94 GB**, because LN/SiLU/residual/logits stay BF16/FP32. Full 94 GB would require quantizing non-GEMM tensors (risky) or double FP8 copies may eliminate savings.
- **Accuracy tolerance:** FP32 rewards/GAE/advantage norm, log_softmax/ratio/clip/loss, AdamW; BF16 heads/encoders; LN/SiLU high precision; FP8 only hidden GEMMs per-tensor. Expect ~1–3% relative hidden activation perturbations, small logit/value shifts; acceptable study target is policy KL <1e-3–1e-2 nats, ratio shift well inside clip_eps=0.2, no entropy/KL drift, matched Elo within noise. There is no published tolerance for this bot; validation is empirical.
- **Other approximations:** FP16 physics/BF16 physics breaks bit-exact oracle and max theoretical e2e gain ≤2% (physics ~2%, <6% rollout) — not worth it; reduced ticks changes control/dynamics; quantized obs (FP16 already) to FP8 ≤3%; rewards/GAE/gradients quantized <1% gain and higher RL risk; BF16 master weights/FP8-resident weights+SR is memory-focused, research-grade; pruning/distillation/2:4 sparsity do not help this launch/memory-bound MLP.
- **7–10× / 7–9×?** Not physically enabled on L4 by precision/quantization. FP8/INT8 is a ~1.05–1.20× e2e lever here; even perfect halving of PPO is ~1.35× e2e. Realistic stacked plan (main report levers + FP8) ~2–3×; 7–9× would require cutting actual work several-fold plus ideal scheduling, at quality risk.

---

## 8. Uncertainties / falsification

- No L4 was available locally; expected FP8 gains are first-order model estimates. The decisive unknown is the **actual per-GEMM speedup of FP8 per-tensor on L4 for M=32768, K,N=256–480**, including quantization and Ada transpose costs. If FP8 GEMMs are <1.2× faster or quantization overhead exceeds savings (TorchAO docs say small shapes can be <1×), the e2e gain could be near 0–5%.
- The 22,308 B/sample saved-activation measurement in `metrics-and-experiments.md` is from CUDA autograd hooks; CPU hook reproduction (21,936 B, excluding weights) confirms the breakdown (linear inputs ≈9.2 KB, LN/SiLU inputs the remainder), but real CUDA saved tensors under `torch.compile` may fuse/delete some saved tensors and shift the fractions.
- FP8 accuracy evidence is overwhelmingly supervised LLM/CV; RL-specific evidence is recent 2026 LLM-RL preprints plus CoSR (DMC/Meta-World). Behavior on PPO with discrete Gumbel sampling, clipping and nonstationary opponents is not directly measured; full policy+rollout FP8 could reveal instability (Jet-RL/Calibrated Clipping) that critic-only avoids.
- TE/TorchAO versions on Colab and `torch.compile` compatibility with TE modules are unverified; test the actual wheel and `cuBLASLt` version. PyTorch docs fetched are 2.16; local torch is 2.15 but no Colab environment was inspected in this subtask.

---

## 9. Sources (all fetched/verified)

**NVIDIA hardware/software**
- NVIDIA L4 Tensor Core GPU product page, specifications (FP32 30.3, TF32 120, FP16/BF16 242, FP8 485 TFLOPS, INT8 485 TOPS shown with sparsity = half dense; 24 GB, 300 GB/s, 72 W): https://www.nvidia.com/en-us/data-center/l4/
- NVIDIA Transformer Engine README (FP8 training on Hopper, Ada, Blackwell, Rubin): https://raw.githubusercontent.com/NVIDIA/TransformerEngine/main/README.rst
- TE datatype and hardware support matrix (sm_89 FP8 per-tensor yes, cuBLASLt≥12.1.3.x; block/MXFP8/NVFP4 no): https://docs.nvidia.com/deeplearning/transformer-engine/support_matrix.html
- TE low precision introduction (master weights, FP32/BF16/FP16, high-precision non-linear ops): https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/introduction/introduction.html
- TE FP8 delayed scaling (amax history, one read, clipping): https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/fp8_delayed_scaling/fp8_delayed_scaling.html
- TE FP8 current scaling (two reads, FP32 per-tensor scale, Ada transpose): https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/fp8_current_scaling/fp8_current_scaling.html
- TE performance considerations (transposes, FP8 memory not always lower, single-layer 6.00 vs 6.02 MB example): https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/performance_considerations/performance_considerations.html
- TE FP8 primer (E4M3/E5M2 ranges, shape divisibility by 16, delayed scaling): https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html
- cuBLAS 13.5 docs (narrow precision usage; general reference): https://docs.nvidia.com/cuda/cublas/index.html

**PyTorch / TorchAO**
- PyTorch AMP docs (autocast FP32 op list, GradScaler, FP16 underflow): https://docs.pytorch.org/docs/2.16/amp.html
- `torch.nn.functional.scaled_mm` docs (FP8 scaled matmul, output dtype/accumulation): https://docs.pytorch.org/docs/2.16/generated/torch.nn.functional.scaled_mm.html
- TorchAO quantized training docs (recipes tensorwise/rowwise/rowwise_with_gw_hp; H100 Llama3-8B +25.03%/+10.05%; B200 +25.4%/+4.0%; small shapes <1; 1.5× at 405B): https://docs.pytorch.org/ao/main/workflows/training.html
- TorchAO float8 config source (defaults E4M3 inputs/weights/E5M2 grad_output, use_fast_accum True forward/False backward, shape divisible by 16): https://raw.githubusercontent.com/pytorch/ao/main/torchao/float8/config.py
- TorchAO float8 ops source (`_scaled_mm`, rowwise kernel, output handling): https://raw.githubusercontent.com/pytorch/ao/main/torchao/float8/float8_ops.py
- TorchAO quantized training prototype README (INT8 mixed precision RTX 4090 Llama2-1B 17k→29k tok/s, val loss 2.97→2.90; weight-only QT 8,700 vs 9,000 tok/s; row-wise scaling; stochastic rounding): https://raw.githubusercontent.com/pytorch/ao/main/torchao/prototype/quantized_training/README.md

**Papers / preprints**
- Micikevicius et al., FP8 Formats for Deep Learning, arXiv:2209.05433 (HTML tables and scaling discussion): https://arxiv.org/abs/2209.05433 and https://arxiv.org/html/2209.05433v2
- Peng et al., FP8-LM: Training FP8 Large Language Models, arXiv:2310.18313: https://arxiv.org/abs/2310.18313
- Jacob et al., Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference, arXiv:1712.05877: https://arxiv.org/abs/1712.05877
- Esser et al., Learned Step Size Quantization, arXiv:1902.08153: https://arxiv.org/abs/1902.08153
- Abdolrashidi et al., Pareto-Optimal Quantized ResNet Is Mostly 4-bit (AQT), arXiv:2105.03536: https://arxiv.org/abs/2105.03536
- Xi et al., Jet-RL: Enabling On-Policy FP8 Reinforcement Learning with Unified Training and Rollout Precision Flow, arXiv:2601.14243 (preprint): https://arxiv.org/abs/2601.14243
- Qiu et al., FP8-RL: A Practical and Stable Low-Precision Stack for LLM Reinforcement Learning, arXiv:2601.18150 (preprint): https://arxiv.org/abs/2601.18150
- Chen et al., Towards Full Pipeline FP8 Reinforcement Learning for LLMs (Calibrated Clipping), arXiv:2609.22870 (preprint): https://arxiv.org/abs/2609.22870
- Cai et al., CoSR: Memory-Efficient FP8 Training for Multitask Reinforcement Learning, arXiv:2612.10972 (preprint): https://arxiv.org/abs/2612.10972
- Li et al., QuRL: Efficient Reinforcement Learning with Quantized Rollout, arXiv:2602.13953 (ICLR 2026; abstract from arXiv API): https://arxiv.org/abs/2602.13953

**Internal (read-only)**
- `GPU_THROUGHPUT_RESEARCH.md`, `trainer-profile.md`, `metrics-and-experiments.md`, `E:\rl-bot\unlabeled\tools\train_d3_1v1.py`, `E:\rl-bot\unlabeled\python\rl_arch.py`.
