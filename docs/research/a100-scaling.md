# NVIDIA A100 scaling analysis for the Diamond 3 1v1 PPO trainer

Scope: read-only analysis of `E:\rl-bot\unlabeled\tools\train_d3_1v1.py`
(`collect_rollout_fast`, `ppo_update_fast`, `RolloutStorage`, `CompiledPolicy`,
`PyRewards`, `evaluate_policy`), `python/rl_arch.py` (`StrikerNet`),
`python/train_tools.py` (`OpponentPool`, `ReturnNormalizer`),
`python/nexto_opponent.py`, `python/rewards/stack.py`,
`python/d3_dribble_profile.py`, the extension wrapper
`.worktrees/research/python/rl_trainer.py`, and the prior L4 profiles in
`PROFILE_REPORT.md` / `docs/research/ppo-algo.md` / `docs/research/power-dvfs.md`.
No A100 was available in this environment, and `unlabeled` was not modified.

**Evidence labels.** **MEASURED** = user-supplied L4 trainer log or prior
internal L4 profile. **DERIVED** = exact arithmetic from code constants or from
MEASURED numbers. **ESTIMATE** = A100 projection or modeling assumption, not a
measurement. **VENDOR/VERIFIED** = NVIDIA datasheet/whitepaper or a paper
fetched during this study.

## 0. Bottom line

1. **A100 is not expected to make this trainer 2x faster by itself.**
   The policy is a tiny MLP (static GEMMs with widths 256/384) driven by a
   host-heavy 32-tick Python loop. A100's dense BF16 Tensor peak is 2.58x L4
   (312 vs 121 TFLOPS) and HBM is 5.2-6.8x faster, so GEMM phases and
   memory-bound cold physics speed up; Python dispatch, per-tick syncs, eager
   TorchScript/vmap opponents, optimizer loop iterations and unsafe hot-physics
   FP32 work barely move. **ESTIMATE: baseline A100 40 GB PCIe at the same
   defaults is ~0.65-1.15M agent-steps/s e2e (central ~0.87M/s, 1.4-1.8x L4),
   with rollout ~58-70% of update time** (rollout ~0.9-2.1M/s, PPO ~0.78-1.0 s
   per update).
2. **VRAM is not the limiting resource on 40 GB or 80 GB.** Full
   `RolloutStorage` is 1,146 MiB at N=32768, T=32 and 2,292 MiB at T=64
   (DERIVED). Even N=131,072, T=64 is ~9 GiB of rollout buffers plus ~2 GiB
   env obs; 40 GB fits N=131k/T=64 with margin around transients/graph pools.
   80 GB fits one more doubling (N=262k/T=64 ~18 GiB buffers) at quality and
   runtime risk, not memory risk.
3. **Largest A100 e2e levers, in order (ESTIMATE, each relative to the
   estimated A100 baseline):**
   - async rollout/PPO overlap with one-update lag + V-trace/IS correction:
     **+12-34% (central ~+20%)**;
   - `--epochs 2 -> 1`: **+18-27% (central ~+23%)**, medium learning risk;
   - critic 384x2 -> 256x2: **+12-18% (central ~+15%)**, medium-high learning risk;
   - remove per-step sync + terminal-value subset only (C12):
     **+6-18% (central ~+11%)**;
   - 4x larger N (32768 -> 131072, T=32) or equivalent 4x fewer ticks per row:
     **+11-30% (central ~+20%)**;
   - fixed full-step graph / fixed PPO graph path: **+5-17% (central ~+10%)**;
   - compiled actor-only snapshot (C11), optimized Nexto/QM (C13), multi-stream
     opponent||learner: each **+1-7%**;
   - physics hot-kernel occupancy/local-memory work: only **+0.6-2%** of
     trainer e2e because standalone physics is ~3-8% of rollout time on A100;
   - power/clock knobs: **0-2% (central 0%)**; FP8 is unavailable on A100;
     TF32 flags are irrelevant under BF16 AMP; fused AdamW is already enabled;
     CUDA MPS is not a single-job speedup; MIG slices are a large regression and
     must be avoided.
4. **Same-update, quality-preserving rollout plan on A100 (C12 + N=131k +
   fixed graphs + C10/C11/C13 + multi-stream) gives ~1.3-1.65x (central
   ~1.45x, ~1.25M/s).** Adding `epochs=1` + critic 256x2 gives ~2.0-2.7x
   (~1.8-2.4M/s). Without touching PPO algorithm/capacity, async overlap plus
   strong rollout reduction is what reaches ~2x on A100 itself. Reaching the
   user's absolute target of >=1.0M/s **on A100** needs only ~1.15-1.3x over
   A100 baseline and is achievable with the low-risk rollout fixes.

---

## 1. Hardware: verified A100 SKUs and what changes vs L4

### 1.1 Verified table

| Spec | A100 40 GB PCIe | A100 40 GB SXM4 | A100 80 GB PCIe | A100 80 GB SXM | Source |
|---|---|---|---|---|---|
| Architecture / CC | Ampere GA100, `sm_80` | same | same | same | NVIDIA A100 whitepaper [S3] |
| SMs | 108 (128-SM full die, 108 enabled) | 108 | 108 | 108 | [S3] "108 SMs" |
| L2 / shared per SM | 40 MB L2; 192 KB combined L1/shared, up to 164 KB shared | same | same | same | [S3] |
| Dense BF16/FP16 Tensor | 312 TFLOPS | 312 | 312 | 312 | [S1][S2][S3] |
| Sparse BF16/FP16 (2:4) | 624 TFLOPS | 624 | 624 | 624 | [S2][S3] |
| TF32 Tensor (dense / sparse) | 156 / 312 TFLOPS | same | same | same | [S1][S2] |
| FP32 (non-Tensor) | 19.5 TFLOPS | 19.5 | 19.5 | 19.5 | [S2][S3] |
| HBM2/HBM2e capacity, bandwidth | 40 GB HBM2, 1,555 GB/s | 40 GB HBM2, 1,555 GB/s | 80 GB HBM2e, 1,935 GB/s | 80 GB HBM2e, 2,039 GB/s | [S1][S2][S3] |
| Max TDP | 250 W | 400 W | 300 W | 400 W | [S2] datasheet table |
| Max graphics clock in testbed | 1,410 MHz (step 15; range 210-1,410) | same | same | same | GROMACS paper Table 2 [S5] |
| MIG | up to 7 instances @ 5 GB | up to 7 @ 5 GB | up to 7 @ 10 GB | up to 7 @ 10 GB | [S1][S2] |

- [S1] NVIDIA A100 product page: <https://www.nvidia.com/en-us/data-center/a100/>
  (fetched; lists 312 TFLOPS BF16/FP16 dense, 624 sparse, 1,935 GB/s on 80 GB
  PCIe, 2,039 GB/s on 80 GB SXM, 300 W/400 W, up to 7 MIGs).
- [S2] NVIDIA A100 datasheet (PDF):
  <https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf>
  (40 GB PCIe 250 W, 80 GB PCIe 300 W, 40 GB SXM 400 W, 80 GB SXM 400 W;
  bandwidths 1,555 / 1,935 / 1,555 / 2,039 GB/s; 312 TFLOPS dense, 624 sparse).
- [S3] NVIDIA A100 Tensor Core GPU Architecture whitepaper:
  <https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf>
  (fetched; 108 SMs, 432 Tensor Cores, 40 MB L2, 192 KB L1/shared per SM, up to
  164 KB shared/SM, 1,555 GB/s at 1,215 MHz HBM2 for 40 GB).
- [S5] Afzal, Kahler, Hager, Wellein, *GROMACS Unplugged: How Power Capping and
  Frequency Shapes Performance on GPUs*, arXiv:2510.06902v1,
  <https://arxiv.org/abs/2510.06902> and <https://arxiv.org/html/2510.06902v1>
  (fetched; Table 2 clock ranges 210-1,410 MHz for A100, 210-2,040 MHz for L4;
  testbed A100 is 400 W with 100-400 W caps; "on the A100, around 150 W for
  small benchmarks and 250 W for larger ones"; A100 reaches near-peak at
  moderate caps).
- [S4] NVIDIA MIG User Guide: <https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/>
  (fetched; A100 supports MIG partitioning into isolated compute/memory
  instances).
- Colab's FAQ (<https://research.google.com/colaboratory/faq.html>, fetched)
  states GPU types and availability vary over time and are not guaranteed; it
  publishes no per-tier GPU guarantees, so a Colab "A100" runtime must be
  checked at startup with `nvidia-smi -L` and
  `torch.cuda.get_device_properties(0)` (device name, `multi_processor_count`,
  total memory).

### 1.2 Roofline: what speeds up vs what does not (ESTIMATE ratios vs L4)

| Resource | L4 | A100 | Ratio A100/L4 | Workload consequence |
|---|---:|---:|---:|---|
| Dense BF16 Tensor | ~121 TFLOPS (58 SMs, ~2.5 GHz boost) | 312 TFLOPS | **2.58x** | PPO fwd+bwd GEMMs, rollout learner/snapshot forward: 2.0-2.6x faster when GEMM/loss dominates. |
| HBM bandwidth | ~300 GB/s GDDR6, 48 MB L2 | 1,555-2,039 GB/s, 40 MB L2 | **5.2-6.8x** | Elementwise LN/SiLU/softmax, casts, buffer copies, cold/wall physics: much bandwidth-cheaper; but L2 is slightly smaller (40 vs 48 MB) so L2-resident assumptions do not improve. |
| FP32 CUDA cores | 30.3 TFLOPS | 19.5 TFLOPS | **0.64x** | Hot physics solver, Python-side scalar math, any fp32 fallback: A100 is *slower* per-cycle peak. |
| SM clock | up to ~2.5 GHz boost (GROMACS max graphics 2,040 MHz) | 1.41 GHz max | ~0.6-0.7x | Launch-gap / latency-bound host work not helped; per-kernel fixed latency hides better with more SMs. |
| SMs | 58 | 108 | **1.86x** | Wider grids (large N) fill better; small-N waves and tiny eager launches leave SMs idle. |
| Shared memory per SM | 100 KB (10 blocks/SM for 8.8 KB hot kernel) | 164 KB max (register limit ~16 blocks/SM for 127-reg hot kernel) | ~1.6x warps | Hot kernel occupancy could rise from 10 to ~16 warps/SM (registers, not smem, then bind); lower FP32 lanes/SM and clock largely cancel it. |
| BF16 support | native (`sm_89`) | native (`sm_80`) | same code path | `torch.cuda.is_bf16_supported()` is True, so `amp_dtype=bfloat16` (lines 635-637). No T4-style FP32 fallback. |
| FP8 Tensor | available (Ada, 4th-gen) | **not available** (Ampere lists BF16/FP16/TF32/INT8/INT4-sparse) | n/a | No FP8 optimizer/loss speedup exists on A100; do not budget for it. |
| TF32 | 60 TFLOPS | 156 TFLOPS | 2.6x | Code sets `allow_tf32=True` (lines 629-630), but under BF16 autocast the Linear layers take the BF16 Tensor path; TF32 only affects fp32 matmuls (not on the hot path). Zero extra gain. |

**MEASURED L4 physics baseline** (PROFILE_REPORT §3, `bench_colab.py`, 1v1,
N=32768, T=8 ticks): 37.67M agent-steps/s, 1,740 us/step. At the trainer's
2,097,152 agent-steps/update, standalone physics would take ~56 ms/update.
The trainer's rollout takes ~2.0 s/update (MEASURED from user logs). Physics
is therefore ~2.8% of the rollout / ~1.4% of the update on L4. On A100, hot
kernel (~82-85% of 1v1 physics time) is occupancy/latency-bound with 19-20%
occupancy and only 5.5-11% DRAM; cold kernel is DRAM/local-memory bound
(78% DRAM at N=131k); wall kernel has indirect scatter stores. A100's HBM
helps cold/wall ~2-5x but its FP32 peak is lower and hot physics is mostly
throughput-independent; **net physics speedup on A100 likely only ~1.0-1.5x
(conservative range 0.8-1.8x), leaving physics ~3-8% of rollout**. Physics
optimizations are not the route to trainer 2x.

### 1.3 Measured facts vs estimates at the phase level

- **MEASURED (L4 logs):** at defaults N=32768, T=32, epochs=2, mb=32768,
  rollout ~1.05M agent-steps/s, e2e ~0.51M/s. Batch = 32*32768*2 =
  2,097,152. Rollout time = 2.097152/1.05 = **1.997 s**; e2e time =
  2.097152/0.51 = **4.112 s**; PPO time = **2.115 s** (51.4% of update).
- **DERIVED (exact architecture arithmetic from `rl_arch.py`):** actor
  424,762 params / 420,288 MACs per row (0.841 MFLOPs); critic 840,289 params
  / 833,856 MACs per row (1.668 MFLOPs); total 1,265,051 params, 2.508 MFLOPs
  per forward row. Forward+backward is ~3x forward = 7.52 MFLOPs/row.
  At N=32768, T=32: rollout learner forward covers 2,097,152 rows = 5.26 TFLOPs;
  an extra terminal-obs `model.value` forward on all rows is another 5.26 TFLOPs;
  snapshot pool (n_pool=6,554 rows) = 0.53 TFLOPs/update; final bootstrap
  65,536 rows = 0.16 TFLOPs. PPO with pool-only valid rows: n_samples =
  32*(32768+0.8*32768)=1,887,424 per epoch, 57 minibatches of 32768 per epoch
  (tail 19,648 rows/epoch silently dropped by line 360), 114 optimizer steps,
  2 epochs = 3,774,848 row-passes * 7.525 MFLOPs = **28.4 TFLOPs/update**.
  With `--nexto --qm` (0.1+0.1+0.2 opponents): valid=52,428 rows/step,
  1,677,696 samples/update, 51 minibatches/epoch, 102 optimizer steps,
  **25.3 TFLOPs/update**.
- **DERIVED effective throughput:** L4 PPO achieves 28.4/2.115 = **13.4 TFLOPS**
  end-to-end (~11% of 121 TFLOPS dense BF16 peak). L4 rollout learner forward
  (164.4 GFLOPs/tick, 32 ticks) at a similar 13 TFLOPS would be ~0.40 s of the
  2.0 s rollout; the rest is terminal-value/snapshot/opponent/eager/host work
  (see §2). This is consistent with the prior model in `speedup_model.py`
  (L4: rollout 2.05 s, PPO 2.15 s; A100 central 2.33 s total).
- **ESTIMATE A100 PPO:** the same 28.4 TFLOPs at ~28-35 TFLOPS effective
  (9-11% of 312 TFLOPS, same style of small GEMMs + fused elementwise + loss +
  optimizer) gives **0.80-1.02 s/update** (central 0.90 s; 2.1-2.6x faster than
  L4). This is the single best-anchored A100 number: PPO is almost purely a
  function of valid_samples * epochs * per-row FLOPs, with bandwidth-bound
  casts/LN/AdamW parts 5-6x cheaper on A100.

---

## 2. A100 phase/time model and where time goes

### 2.1 Rollout breakdown (seconds per update at defaults N=32768, T=32)

The rollout loop `collect_rollout_fast` (lines 244-310) is a Python `for t in
range(T)` (32 iterations). Per tick it does: two obs copies (`buf.q[t].copy_`,
`buf.kvp[t].copy_(pack_kv(cur_obs["kv"]))`), a `.float()` materialization of
`[2N, 32]` and `[2N, 242]` in `_packed_seat_obs`, compiled `act_and_value`,
opponent forwards over slices, row copies into storage buffers, `env.step`
(which itself already caches CUDA graphs in the C++ binding for `(ticks,
actions dtype)`), `PyRewards` if enabled, another sync/branch at
`bool(out.truncated.any())`, optional full `model.value` on all 65,536 rows,
and opponent `reset_where`. One `bool(...)` is a device-to-host sync **every
tick**.

| Component (per update) | L4 time (s) MEASURED/DERIVED/EST | A100 speed factor (EST) | A100 time (s) EST | Notes |
|---|---:|---:|---:|---|
| Learner forward, compiled `act_and_value` on 2N x T = 2.097M rows (5.26 TFLOPs) | 0.20-0.35 (central 0.27) | 2.0-2.6x | 0.09-0.16 (central 0.12) | BF16 Tensor cores; ~27-52 TFLOPS on L4 forward? It is a small MLP with LN/SiLU/softmax memory passes; A100 helps both GEMM and HBM. |
| Terminal-value branch: 32 per-tick `bool(any())` syncs + up to a second full `model.value` forward (5.26 TFLOPs) | 0.35-0.65 (central 0.50) | 1.3-2.2x (extra forward 2-2.6x faster, sync/launch floor unchanged) | 0.18-0.42 (central 0.28) | Forward runs if *any* arena truncates that tick; likely most ticks at N=32k. Even if truncation is rare, the sync stays. |
| Snapshot pool opponent: 6,554 rows/tick (0.53 TFLOPs/update) through eager, uncompiled `SnapshotActor.act` with full unpacked kv and actor+critic+Gumbel | 0.10-0.40 (central 0.23) | 1.4-2.2x | 0.05-0.25 (central 0.12) | `act` calls raw `model.act_and_value({"q": q.float(), "kv": kv.float()})` (lines 140-143); ~50-80 Python/dispatched ops per tick; launch part does not shrink. |
| Nexto TorchScript + QM vmap opponents (only with `--nexto` / `--qm`; default off) | 0.05-0.35 (central 0.16) | 1.0-1.8x | 0.04-0.30 (central 0.12) | Nexto builds a zero mask and casts q/kv each call (nexto_opponent.py 56-61); QM runs vmap(OnnxTorch) plus a [M,624,8] argmin. Launch/TorchScript-bound; A100 barely helps. If disabled, both columns are 0. |
| Physics `env.step` + obs/reward export + final bootstrap | 0.08-0.22 (central 0.14) | 0.9-1.5x | 0.06-0.20 (central 0.11) | 56 ms standalone physics on L4; hot kernel is FP32/latency-bound; cold/wall DRAM-bound. |
| Copies, `pack_kv` (index_select + cat, fp32), redundant fp16->fp32 `.float()` casts, Python dispatch/launch gaps serialized by the per-tick sync | 0.60-1.10 (central 0.70) | 1.0-1.25x (mostly host CPU; GPU copy bytes ~5x cheaper) | 0.55-0.95 (central 0.72) | Per tick: pack/cat/two casts touch ~340 MB (DERIVED: 12.6 MB q copy + ~222 MB pack_kv+cast + ~108 MB float materialization), 11 GB/update; at A100 1.9 TB/s this is ~6 ms/update, so the rest is CPU launch + serialization bubbles. |
| **Rollout total** | **1.38-3.07 (central 2.00, matches MEASURED 2.0)** | **~1.0-2.1x** | **0.97-2.28 (central 1.47)** | **A100 rollout throughput ~0.9-2.2M/s (central 1.43M/s)** |

Storage traffic check (DERIVED): 573 bytes written per agent-row (q 64 B fp16,
kvp 484 B fp16, actions 8 B int64, four fp32 vectors 16 B, 1 B flags) *
2,097,152 rows = **1.20 GB/update**. At L4 ~300 GB/s that is ~4 ms; at A100
~1.9 TB/s ~0.6 ms. Rollout buffer writes and obs export are <0.3% of update
time on either GPU, even if uncoalesced by 5x. They are a VRAM planning item,
not a throughput lever. The expensive memory traffic is the repeated
fp16->fp32 materialization, `pack_kv` temp buffers and intermediate
activations, plus the host stalls.

### 2.2 A100 baseline totals (ESTIMATE)

| Metric | Low | Central | High |
|---|---:|---:|---:|
| Rollout time (s/update) | 0.97 | 1.47 | 2.28 |
| PPO time (s/update) | 0.80 | 0.90 | 1.02 |
| Total time (s/update) | 1.77 | 2.37 | 3.30 |
| e2e agent-steps/s (M/s) | 1.18 | 0.885 | 0.64 |
| Rollout agent-steps/s (M/s) | 2.16 | 1.43 | 0.92 |
| PPO share of time | 45% | 38% | 31% |
| Speedup vs L4 0.51M/s | 2.3x | 1.74x | 1.25x |

Prior model `speedup_model.py` gives A100 central 0.90M/s (total 2.33 s), in
good agreement. Use **0.65-1.15M/s (central ~0.87), rollout share 55-70%** as
the planning range. The large uncertainty is how much of L4's rollout time is
host/launch/sync overhead versus GPU kernels; the per-tick sync in line 299
serializes CPU dispatch with GPU execution, so on L4 tick time ≈ CPU launch
time + GPU time. On A100 the GPU term shrinks 2-3x but the CPU term does not,
which is why rollout only improves ~1.0-2.1x.

### 2.3 What stays CPU/launch/sync-bound on A100

1. **Python loop over T ticks** in `collect_rollout_fast` (32 or 64 sequential
   iterations, 32 sequential decision dependencies env.step -> policy ->
   env.step). More SMs cannot parallelize across time; A100 clock is lower, so
   pure-Python/guard/launch cost per tick does not drop at all.
2. **`bool(out.truncated.any())` per tick** (line 299): device-to-host sync,
   forces the CPU to wait for all queued work each tick and kills CPU/GPU
   pipelining. A100 does not shorten this round trip; it only shortens the GPU
   work being waited on. Also note `raw_rew_mean = buf.rewards.mean().item()`
   right after rollout, `normalizer` stats, `buf.rewards.mean().item()`,
   `loss_mask(...).mean().item()` and final `stack(...).tolist()` are once per
   update, not per tick.
3. **`pack_kv` + `.float()` materialization per tick** (lines 262-263, 204-206,
   `_seat_obs`): each returns new tensors, forcing allocator/caching work and
   extra launches; the fp32 copy is immediately autocast-cast to bf16 inside
   the compiled forward. A100 bandwidth makes bytes cheap but does not remove
   dispatch/allocator cost.
4. **Nexto TorchScript** (`nexto_opponent.py`): Python wrapper rebuilds zero
   mask and casts q/kv each tick; traced graph contains many small ops
   (launch-bound).
5. **QM opponent** (`qm_opponent.py`, invoked from `collect_rollout_fast`):
   vmap(OnnxTorch graph) plus table ops and argmin over broadcast [M,624,8];
   launch/CPU-bound.
6. **Reward stack** (`PyRewards`, `RewardStack` with `compile()` if `--rewards`):
   tensor->float casts, `torch.where`, stage ops; compiled regions still have
   dispatch overhead per tick; extra state outputs duplicate obs traffic.
7. **PPO optimizer iterations**: 114 iterations/update at defaults (102 with
   Nexto+QM), each executing `optimizer.zero_grad(set_to_none=True)`, graph
   replay for loss/backward, `clip_grad_norm_`, fused AdamW, `stats.append(...)`
   and Python overhead. `AdamW(fused=True)` is already set (lines 701-703);
   no foreach/fused gain remains. A100 makes the small parameter update kernel
   faster but the per-iteration host/dispatch floor and the 114 iterations do
   not shrink.
8. **Torch.compile guards / compiled wrapper calls**: `CompiledPolicy`
   compiles `act_and_value`, `value`, `evaluate_actions_and_value`, and
   lazily `ppo_loss`; the Python-side guard check and graph re-entry happen per
   tick / per minibatch and are not faster on A100. CUDA graphs (if enabled)
   can cut this, but see §4 caution about the current graphed PPO path.
9. **Final bootstrap `model.value` on 2N rows** and GAE/normalizer: tiny
   (<1-2% of update), but still Python/launch overhead not GPU-bound.

---

## 3. Memory budget and scaling (VRAM)

### 3.1 `RolloutStorage` exact bytes (DERIVED from `RolloutStorage.__init__`)

Per agent-row (fp16 obs):
- `q`: 32 fp16 = 64 B
- `kvp`: `PACKED_KV_DIM = 3*24 + 34*5 = 242` fp16 = 484 B
- `actions`: int64 = 8 B
- `logp`, `values`, `rewards`, `next_values`: 4 fp32 = 16 B
- `terminated`, `truncated`: 2 uint8 per arena (N) per step = 1 B per agent-row
- **Total: 573 B/agent-row** (rows = T*N*2)

| N | T | Rows | q (MiB) | kvp (MiB) | actions (MiB) | 4 fp32 vecs (MiB) | flags (MiB) | **Total (MiB / GiB)** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32,768 | 32 | 2.10M | 128 | 968 | 16 | 32 | 2 | **1,146 / 1.12** |
| 32,768 | 64 | 4.19M | 256 | 1,936 | 32 | 64 | 4 | **2,292 / 2.24** |
| 65,536 | 32 | 4.19M | 256 | 1,936 | 32 | 64 | 4 | **2,292 / 2.24** |
| 65,536 | 64 | 8.39M | 512 | 3,872 | 64 | 128 | 8 | **4,584 / 4.48** |
| 131,072 | 32 | 8.39M | 512 | 3,872 | 64 | 128 | 8 | **4,584 / 4.48** |
| 131,072 | 64 | 16.78M | 1,024 | 7,744 | 128 | 256 | 16 | **9,168 / 8.95** |
| 131,072 | 128 | 33.55M | 2,048 | 15,488 | 256 | 512 | 32 | **18,336 / 17.91** |
| 262,144 | 64 | 33.55M | 2,048 | 15,488 | 256 | 512 | 32 | **18,336 / 17.91** |

Note the two default (`T=32`) and `--high-vram` (`T=64`) cases match the
comment in `parse_args` ("64-step rollouts add ~1.2 GB more buffers at N=32k",
line 590-592: 2.24−1.12 = 1.12 GiB ≈ 1.2 GB DERIVED).

### 3.2 Other GPU memory items

| Item | Bytes / formula | N=32768,T=32 | N=131072,T=32 | N=131072,T=64 | Notes |
|---|---|---:|---:|---:|---|
| Env `obs` (fp32 q [N,2,32] + kv [N,2,37,24] = 920 floats per seat) | N*2*920*4 B = 7,360 B/arena | 230 MiB | 920 MiB | 920 MiB | Persistent extension view (`RLTrainEnv.obs`). |
| Env `terminal_obs` (collect_final_obs=True, same size) | same | 230 MiB | 920 MiB | 920 MiB | Persistent duplicate for bootstrap. |
| Physics SoaBuffer (L4 profile: 816 B/arena) | 816*N | 25.5 MiB | 102 MiB | 102 MiB | Plus reward/reset state, small. |
| `valid_idx` int64 (pool default, 1.8*T*N rows) | 14.4 B per allocated agent-row | 14 MiB | 55 MiB | 110 MiB | Plus temporary idx/keep (~16-64 MiB) in `exclude_orange`. |
| GAE temporaries `advantages`, `returns`, `b_adv` normalized copies | ~3-5 float32 tensors [T,N,2] | 24-40 MiB | 96-160 MiB | 192-320 MiB | Short-lived. |
| Model + grads + AdamW states (1,265,051 params) | (1+1+2)*4 B/param | 20 MiB | 20 MiB | 20 MiB | Tiny. |
| Opponent pool snapshots | 1,265,051*4 B = 5.06 MB each, plus prev_snapshot | 8 -> 40 MiB (high-vram 32 -> 162 MiB) | same | same | `copy.deepcopy` per eval too. |
| Nexto actor TorchScript | few MB (model is a small MLP; exact size not measured) | <20 MiB | <20 MiB | <20 MiB | Loaded once. |
| Eval env (count=256) | 4.6 MiB obs + tiny physics | ~10 MiB | ~10 MiB | ~10 MiB | Separate `RLTrainEnv`. |
| Per-tick fp32 obs materialization (`_packed_seat_obs.float()`) | [2N, 32+242] fp32 = 2N*274*4 = 2,192 B/arena | 68.5 MiB | 274 MiB | 274 MiB | Transient, cached allocator. |
| PPO minibatch activations + compiled graph workspace (mb=32768) | autograd saved tensors + Inductor/CUDA graph pools | ~0.5-1.5 GiB (EST) | ~0.5-1.5 GiB | ~0.5-1.5 GiB | Scales with minibatch not N; ESTIMATE only, measure with `torch.cuda.max_memory_allocated`. Full-step graphs may add another ~0.5-1.5 GiB. |
| Checkpoint size (outside GPU, host/disk) | params + optimizer + pool state | ~60-75 MB (8 snapshots) | same | same | high-vram 32 snapshots ~180-195 MB. |

Totals (DERIVED for tensor items + ESTIMATE 0.5-2 GiB workspace):
- N=32768, T=32: ~1.15 GiB buffers + 0.46 GiB env obs + 0.2-2 GiB workspace ≈ **1.8-3.6 GiB**.
- N=131072, T=32: ~4.5 GiB buffers + 1.85 GiB env obs + 0.3-2 GiB ≈ **6.6-8.4 GiB**.
- N=131072, T=64: ~9.0 GiB + 1.85 + 0.3-2 ≈ **11-13 GiB**.
- N=131072, T=128: ~17.9 GiB + 1.85 + 0.3-2.5 ≈ **20-22 GiB**.
- N=262144, T=64: ~17.9 GiB + 3.7 GiB env obs + 0.3-2.5 ≈ **22-24 GiB**.

### 3.3 How far N and T can go

| Config | Fits 40 GB? | Fits 80 GB? | Throughput vs baseline (EST, T=32 baseline) | Caveats |
|---|---|---|---|---|
| N=32768, T=32 (baseline) | yes, easily | yes | 1.0x | Host/sync-bound on A100. |
| N=32768, T=64 (`--high-vram`) | yes (~4-6 GiB) | yes | **+0-4%** (central ~+1.5%) | Doubles rows/update AND ticks/update; per-row host overhead unchanged; only per-update final bootstrap/GAE fixed costs amortize. More open-play ticks per update slightly increases wall/cold physics fraction. Also changes batch stats/age. |
| N=65536, T=32 | yes (~4-6 GiB) | yes | **+5-14%** e2e (central ~+9%) | Amortizes per-tick host over 2x rows; batch/update doubles; 228 optimizer steps if mb fixed (or retune mb to 65536 to keep 114). |
| N=131072, T=32 | yes (~7-8 GiB) | yes | **+11-30%** e2e (central ~+20%) | Preferred throughput-scaled config. 4x batch/update (8.39M rows); retune lr/epochs/minibatch; eval cost unchanged per event but fewer steps/s of training per wall-second? Eval frequency in updates should be reconsidered. |
| N=131072, T=64 | yes (~11-13 GiB) with margin | yes | **+10-30%** (no better than T=32; roughly same amortization) | 16.8M rows/update; PPO per update 4x baseline (~3.6 s); rollout ~4x rows at 2x host amortization. `--high-vram` pool 32 adds 0.16 GiB. |
| N=131072, T=128 | borderline on 40 GB (tensors ~20 GiB + graph pool/transients maybe 25-30 GiB) | yes | no gain over T=32/64; more VRAM | T is not a throughput lever once host is the bottleneck; only longer GAE horizon / larger batch. |
| N=262144, T=32 | borderline (~14-16 GiB + transients; possible OOM with full-step graphs + large PPO workspace) | yes (~15-17 GiB) | **+12-32%** over baseline after saturation (host amortized ~8x; diminishing beyond N=131k) | 16.8M rows/update; quality/lr retune; batched opponent/Nexto slices fine; Python loop count unchanged. |
| N=262144, T=64 | **no/risky** (~22-24 GiB tensors + 1-3 GiB graph workspace; 40 GB might OOM if caching allocator fragments) | yes (~22-25 GiB) | same +~0-3% over T=32 | 80 GB only. |

- **Where GPU work per step grows linearly:** for N >= ~8-16k each physics
  kernel launch already fills 108 SMs (grid = N blocks of 32-64 threads), and
  the compiled forward is a dense GEMM over 2N rows; GPU time per tick is
  linear in N, GPU time per update linear in N*T. Below N~4k, A100 108 SMs are
  wave-quantization limited; above N~16k linear. PPO time is linear in valid
  rows * epochs for all N. Host launch/sync time per update is linear in T but
  independent of N. Therefore `throughput = 2NT / (T*(a*N + h) + b*N*T)`:
  raising N drives `h` (host per tick) toward zero relative to `a*N` and
  throughput rises to the GPU roofline `2/(a+b)`; raising T at fixed N leaves
  `h/(a*N)` unchanged and gives essentially no throughput gain.
- **Quantify host amortization (ESTIMATE):** at N=32768, A100 roll time
  ~1.47 s / 32 ticks = 46 ms/tick, split into GPU work per tick ~12-25 ms and
  host/sync/launch floor ~22-34 ms (per §2 table). With host h=20-30 ms and
  GPU g=15-25 ms, tick time is 40-50 ms:
  - N x2: tick = h+2g -> throughput gain 22-39%;
  - N x4: tick = h+4g -> gain 33-71%;
  - N x8: tick = h+8g -> gain 39-95%.
  Applying these to the rollout fraction (0.625 of baseline A100 time) gives
  the e2e gains in the table (+5-14% at x2, +11-30% at x4). The *same* e2e
  amortization can be achieved at fixed rows/update by N x4 with T=8
  (32768*32 = 131072*8), i.e. 4x fewer ticks per batch: +11-30% e2e with no
  increase in PPO FLOPs or VRAM, but GAE horizon 32 -> 8 (credit-assignment
  and sample-efficiency risk; only pursue if T=8 A/B passes). 2.5M+ messages:
  the asymptote is GPU work per row; A100 is ~2.6x faster on BF16 GEMM and
  ~5-6x on bandwidth, so the A100 GPU roofline for this code is roughly
  2.5-3.2x the A100 baseline rollout throughput once host overhead is removed.
- **Caveats:** wall/cold physics fractions are policy- and reset-dependent,
  not N-dependent, so they do not grow systematically with N; however longer T
  (T=64/128) spends fewer ticks near post-kickoff hot states and more in open
  play with wall/cold contacts, shifting physics toward the DRAM/scatter-bound
  kernels (which A100 handles much better than L4, so this is a modest effect
  on A100). Mixed opponent modes (pool 20% vs Nexto+QM+pool 40%) change valid
  fraction 90% -> 80% and snapshot/Nexto cost; A100 benefits more when
  opponents are compiled/packed and less when Nexto/QM eager code dominates.
  Larger N increases per-update batch size (32768 -> 131072 gives 8.39M
  agent-steps/update, 4x); learning-rate/batch-size interaction is real
  (McCandlish et al.; Andrychowicz et al.) and must be tuned, not assumed free.

---

## 4. Per-change predicted e2e % on A100

Model: baseline A100 update `T0 = R + P = 1.5 + 0.9 = 2.4 s` (R rollout 1.5 s,
P PPO 0.9 s; p = P/T0 = 0.375, r = 0.625). If a change removes fraction `s_r`
of rollout time and `s_p` of PPO time, new time is `R(1-s_r)+P(1-s_p)` and
`e2e gain = T0 / new_time - 1`. Each low/mid/high below is evaluated at the
stated s_r/s_p corners. "Low" = conservative efficiency, "high" = optimistic.

| ID | A100-specific change (code location) | s_r / s_p assumed | **Predicted e2e gain on A100** (low/mid/high) | Effort | Correctness/learning risk | Validation on A100 |
|---|---|---|---|---|---:|---|
| A1 (C12) | **Remove per-tick sync + full terminal forward.** In `collect_rollout_fast` lines 298-302, replace `bool(out.truncated.any())` + `model.value(_seat_obs(env.terminal_obs))` on all 65,536 rows with a device-side compact index (e.g. `trunc = out.truncated.bool()`; gather `idx = trunc.nonzero()` on device) and a critic-only `value_only(terminal_obs[idx])` on the few truncated rows; keep exact `V(terminal_obs)` for truncated rows, zero otherwise. Alternatively compute value-only on all rows inside the already-compiled step without a host sync or branchless masked gather. Removes 32 sync stalls per update and up to 5.26 TFLOPs/update of wasted actor+critic work. | s_r 0.10 / 0.17 / 0.25; s_p 0 | **+6.7 / +11.9 / +18.5%** | Medium (localized, needs index handling) | Low-medium: exact value semantics must be preserved for truncated rows (Time Limits, Pardo et al. arXiv:1712.00378); skip actor head on value path is exact. Verify `next_values`, GAE, returns against old implementation on forced truncations; assert host sync count drops; compare 100-200 update curve. | nsys timeline sync count; CUDA event timings for terminal branch; parity test with forced truncation mask; `torch.cuda.set_sync_debug_mode` check. |
| A2 | **Scale arenas N: 32768 -> 65536 at T=32** (`--count 65536`, retune `--minibatch-size`/lr). Amortizes per-tick Python/launch overhead over 2x rows; GPU work per row unchanged. | s_r 0.08 / 0.13 / 0.18; s_p 0 / 0.01 / 0.02 | **+5.3 / +9.3 / +13.6%** | Low (CLI) + tuning | Medium: effective batch doubles (4.19M agent-steps/update); lr may need increase; time-based eval/save frequency shifts. Learning-quality A/B required. | A/B 100-200 updates from same checkpoint vs baseline at fixed env steps and matched wall time; record `roll_sps`, `e2e_sps`, `torch.cuda.max_memory_allocated`; check GAE/PPO stats (KL, clip fraction, value EV); on 40 GB fine (~4-6 GiB). |
| A3 | **Scale arenas N: 32768 -> 131072 at T=32** (`--count 131072`, `--minibatch-size 65536` or 131072 to keep optimizer steps/update; retune lr). 4x rows/update, 4x fewer host ms per row. | s_r 0.15 / 0.25 / 0.35; s_p 0.01 / 0.02 / 0.03 | **+10.8 / +19.6 / +29.9%** | Low (CLI) + tuning | Medium-high: 8.39M agent-steps/update, 4x baseline; lr/batch scaling and within-batch GAE horizon interactions; evaluation wall time per event grows (eval env unchanged 256 arenas, so eval cost per training update is unchanged but training steps/update 4x). | Same A/B as A2; also compare matched *wall-clock* learning curve. On 40 GB ~7-8 GiB total; add `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` if fragmented; check no compile re-specialization on shape change. |
| A4 | **`T=64` alone (`--high-vram`)** at fixed N=32768. Doubles rows and ticks per update; only per-update fixed costs amortize; per-row host cost unchanged. | s_r 0 / 0.02 / 0.04; s_p 0 / 0.01 / 0.02 | **+0.0 / +1.7 / +3.4%** | Low (flag) | Low-medium: longer GAE horizon, 2x batch/update, +1.2 GiB VRAM, pool 32 snapshots. Not a throughput lever by itself. | Compare to T=32 at same N with `--pool-size 8` fixed to isolate T; 100-update A/B. |
| A5 | **Full-step CUDA graphs / fixed PPO graph and `torch.compile` mode.** The env step itself is already CUDA-graph cached in the C++ binding; Python loop, `pack_kv`, casts, and learner/opponent calls are not. First fix the `ppo_update_fast` graphed path: measured L4 comment says `--cudagraphs` graphed PPO loss re-copies the whole advantage buffer per minibatch and got 0.63 vs 1.05M/s e2e, and graphs gave no rollout gain on L4. On A100, capture the whole tick (copy+pack+forward+buffer copies, no sync inside) with static input/output buffers and `torch.compiler.cudagraph_mark_step_begin()`; pass minibatch indices via `.copy_` into static input tensors instead of indexing/copying whole buffers. Also try `torch.compile(..., mode="max-autotune-no-cudagraphs")` or `max-autotune` for the compiled PPO region. | s_r 0.08 / 0.13 / 0.20; s_p 0 / 0.02 / 0.05 | **+5.3 / +9.7 / +16.8%** | Medium-high | Medium: graph replay memory pool, guard/re-capture, RNG (`torch.rand_like` inside act_and_value), dynamic shapes from opponent slices; current `--cudagraphs` is negative if PPO path unfixed. Verify exact outputs/seed parity; do not enable globally before fixing PPO copy. | A/B with `--compile --cuda-graphs` after fix vs `--compile` only, fixed seed; nsys GPU gaps and launch counts; check no recompiles (`TORCH_LOGS=recompiles`), compare `max_memory_allocated`. |
| A6 | **`max-autotune` compile only (PPO/GEMM kernel selection).** cuBLAS/Triton autotuning for shapes M=32768, K/N=256-384 on A100. | s_r 0; s_p 0.02 / 0.04 / 0.06 | **+0.8 / +1.5 / +2.3%** | Low-medium | Low: numerics within tolerance; long compile time; may conflict with CUDA graphs. | Compare per-minibatch PPO timing after warm-up (50 updates); ensure no regression vs default `torch.compile`. |
| A7 | **Async rollout/PPO overlap with one-update lag + off-policy correction.** Double-buffer `RolloutStorage` and model weights; rollout worker on buffer B (old weights) while learner runs PPO on buffer A on separate streams/process; sync weights after update; correct with V-trace/IS ratios or clip by behavior-vs-target ratio (IMPALA arXiv:1802.01561; Sample Factory/APPO arXiv:2006.11751 show large single-GPU throughput gains with correction). A100 has ample power headroom (250 W+) unlike L4's 72 W cap, so power contention is unlikely; contention is SM sharing and Python GIL (use two processes or C++ threads). | Hides η = 0.3 / 0.45 / 0.6 of PPO time under rollout: gain = 1/(1-η·p)-1 with p=0.375 (range +10-34% over p=0.30-0.42, η=0.3-0.6) | **+12.7 / +20.3 / +29.0%** | High | Medium-high: one-update policy staleness changes the optimization problem; without V-trace/IS or lag control, sample efficiency/Elo can degrade; requires double VRAM (2.2 GiB at base, ~9 GiB at N=131k/T=32). | First measure pure concurrency with dummy PPO to estimate η; then add V-trace/IS and monitor approx_kl, clip fraction, importance ratios, Elo vs Nexto/pool at matched env steps and wall time; compare to sync baseline over >=200 updates. |
| A8 | **Multi-stream overlap of opponent forwards with learner forward inside one tick.** Snapshot pool, Nexto, QM orange-seat forwards are independent of the learner forward for the same tick. Run learner on stream A, opponents on stream B with events; gather actions before `env.step`. | s_r 0.03 / 0.06 / 0.10; s_p 0 | **+1.9 / +3.9 / +6.7%** | Medium | Low-medium: stream/event sync, RNG generators per stream, deterministic parity if sampling; snapshot is argmax/deterministic generally, Gumbel inside `act_and_value` uses global RNG (use per-stream generators). | Action parity check vs sequential on same seed; nsys concurrency timeline (overlap of kernels from both streams); A/B rollout timing when pool-only and with `--nexto/-qm`. |
| A9 (C10) | **Skip learner forward on opponent-controlled orange rows in rollout.** `collect_rollout_fast` currently forwards all 2N rows through `act_and_value`; orange seats for Nexto/QM/pool (10-20% of rows at defaults) are overwritten. Gather only learner-controlled rows (same trick as PPO `valid_idx`), scatter actions/logp/values back. | s_r 0.015 / 0.03 / 0.05; s_p 0 | **+0.9 / +1.9 / +3.2%** | Medium | Low: exact same math on valid rows; must preserve seat-major order, fp16 rounding and opponent action inputs. | Gradient/action parity on one rollout vs old path; verify excluded rows never influence GAE/returns; assert row counts (valid 90% pool-only, 80% with Nexto+QM+pool). |
| A10 (C11) | **Compile snapshot opponent into actor-only packed-kv forward.** `SnapshotActor.act` (lines 140-143) runs raw eager `StrikerNet.act_and_value` on unpacked full kv [N,2,37,24] every tick, computing a useless critic and value; compile an `act_only` packed-kv path (even deterministic argmax if behavioral parity accepted). | s_r 0.03 / 0.06 / 0.10; s_p 0 | **+1.9 / +3.9 / +6.7%** | Medium | Low-medium: frozen snapshot only needs action logits/action; if preserving stochastic Gumbel sampling, match RNG semantics; actor-only is exact for logits. | Compare actions/logits vs old `act_and_value` on 1-10k states (argmax agreement 100%, stochastic KL/agreement); measure snapshot phase time with CUDA events before/after; 100-200 update pool Elo check. |
| A11 (C13) | **Optimize Nexto TorchScript + QM opponent wrappers.** Cache zero mask/reshape, avoid per-tick `.float()` casts in `NextoOpponent.logits` (lines 56-61), compile/cudagraph Nexto actor or fuse small ops; compile QM OnnxTorch vmap graph and replace [M,624,8] broadcast argmin with a fused/segmented reduction if numerically identical. | s_r 0.02 / 0.05 / 0.08 (only when opponents enabled; 0 if pool-only); s_p 0 | **+1.3 / +3.2 / +5.3%** | Medium-high | Medium: exact deterministic argmax parity (ties/near-ties), TorchScript tracing limitations; QM mapping must be identical. | Action parity on 10k states vs current wrappers; per-opponent CUDA event timers; A/B eval win rates vs Nexto/QM; test NaN/edge cases. |
| A12 | **`--epochs 2 -> 1`.** Removes one full forward+backward pass per sample (PPO work halves, minus ~5-10% fixed per-update). | s_r 0; s_p 0.45 / 0.50 / 0.50 | **+20.3 / +23.1 / +23.1%** (p range 0.30-0.42 -> +17.6 to +26.6%) | Low (CLI) | Medium: halves gradient steps per env step; quality/time-to-quality must be A/B'd; literature cited in `ppo-algo.md` (Optimize Wider, Not Deeper arXiv:2603.12596; Song & Wu arXiv:1801.05566; PPO implementation details) shows extra epochs have diminishing signal and growing waste, but 1-epoch PPO is closer to A2C/REINFORCE with baseline and may need lr retuning. | Paired 600-update runs from same resume checkpoint on A100: compare Elo vs Nexto/pool, goals/min, win rates at matched env steps and matched wall time; log approx_kl, clip fraction, entropy, value EV. Abort if matched-step learning lags >10-15% without catching up. |
| A13 | **Critic capacity 384x2 -> 256x2** (`--critic-d-model 256 --critic-blocks 2`). Reduces total per-row MACs 1,254,144 -> ~817,792 (-34.8%) and all rollout learner forwards similarly (-35%). | s_r 0.03 / 0.05 / 0.06; s_p 0.25 / 0.29 / 0.33 | **+12.7 / +16.3 / +19.2%** | Low (CLI) | Medium-high: literature finds wider value functions help; weaker critic -> noisier advantages/returns. Not quality-preserving by default; needs A/B. | Track value explained variance, vf_loss, return correlation, Elo/Elo vs Nexto at matched steps and wall time; lr/batch ablation. Keep separate critic (no shared encoder) unless separately validated. |
| A14 | **Minibatch 32768 -> 65536 or 131072 + loop tail fix.** Change `range(0, n_samples - minibatch_size + 1, minibatch_size)` to cover the tail; fewer optimizer/clip/zero/stats iterations per epoch. Does not reduce per-sample fwd+bwd FLOPs. | s_r 0; s_p 0.01 / 0.025 / 0.04 | **+0.4 / +0.9 / +1.5%** | Low-medium | Medium: fewer optimizer steps per epoch; batch-size/lr interaction; current code silently drops tail (1.0% pool-only, 6.3% at mb=131072) and crashes if n_samples < mb. | Sweep mb {32768, 65536, 131072} x epochs {1,2} with lr tuned around 3e-4; unit-test sample coverage per epoch. |
| A15 | **Fused/foreach AdamW.** `AdamW(..., fused=device.type == "cuda")` already uses the fused CUDA kernel (lines 701-703). `foreach` adds nothing over fused; params are 1.265M so optimizer kernel is already tiny. | 0 | **0%** | None | None | Confirm in profiler that `_fused_adamw_` runs; do not spend effort here. |
| A16 | **FP8 / TF32 / lower precision.** A100 has no FP8 Tensor Cores; BF16 autocast already uses the full BF16 Tensor path. `allow_tf32` only affects fp32 matmuls and is already True; no fp32 GEMM dominates. | n/a | **0% (FP8 unavailable; TF32 no-op)** | n/a | FP8 would need Hopper/Ada; software fp8 emulation would be slower/less stable. | Confirm `amp_dtype=torch.bfloat16`, and nsys shows BF16 Tensor Core GEMM kernels (not fp32/TF32) on A100. |
| A17 | **Obs/copy/pack trimming and reward stack.** Avoid `pack_kv` fp32 temp + `_packed_seat_obs.float()` redundant cast per tick: keep fp16/bf16 buffers and feed bf16 directly (AMP already casts to bf16), fuse obs export if extension allows; skip zero-weight reward terms in `PyRewards`. | s_r 0.01 / 0.025 / 0.04; s_p 0 | **+0.6 / +1.6 / +2.6%** | Low-medium | Low: dtype rounding changes obs fed to policy (keep rounding consistent with stored fp16 obs to preserve ratios); reward-term skipping exact when weight 0. | Bitwise/ulp comparison of buffer contents & logp; nsys kernel count/bytes; compare per-tick time at N=32k and N=131k. |
| A18 | **Physics hot-kernel occupancy/local-memory work** (shrink `smem_cars` / remove `WheelFrames` local-memory traffic, wall fast-path; per PROFILE_REPORT top optimizations). Hot kernel is ~82-85% of 1v1 physics but physics is only ~3-8% of rollout on A100; even +30-45% hot kernel speed saves ~1-3% of rollout. | s_r 0.01 / 0.02 / 0.03; s_p 0 | **+0.6 / +1.3 / +1.9%** | Medium-high (CUDA kernel, parity) | Low-medium (float order exactness vs CPU oracle), but payoff for trainer throughput is small. | Standalone `bench_colab.py` throughput and nsys/ncu kernel time; trainer A/B only if standalone gain >25%; parity tests `test_car`/`hot_soa`. |
| A19 | **Power/clock/persistence knobs** on A100 (restore default limit, persistence mode, `-lgc`). Workload likely far below 250 W cap; GROMACS shows A100 near-peak down to ~150-250 W; tiny MLP rollout is host-bound with idle Tensor cores. | s_r 0 / 0.005 / 0.015; s_p 0 / 0.005 / 0.015 | **+0.0 / +0.5 / +1.5%** | Low (mostly query; root for `-pl/-lgc`) | Low; do not leave non-default caps; never chase throughput by lowering caps. | `nvidia-smi -q -d POWER,CLOCK,PERFORMANCE` telemetry during updates: `power.draw` vs `power.limit`, `SW Power Cap` active bit, `clocks.sm`; if power << limit and no cap bit, 72/250 W style cap is not binding. |
| A20 | **A100 MIG partition avoidance.** If Colab assigns a MIG slice (e.g. 1g.5gb: ~1/7 of SMs, 5 GB), throughput falls ~4-7x and N=131k OOMs. Full A100 108 SMs is needed. | n/a | **0% to large negative (-75-85% in 1g slice)** | Low (detect and request full GPU) | n/a | Startup check: `nvidia-smi -L`; `torch.cuda.get_device_properties(0).multi_processor_count == 108` and total memory ~40/80 GB; log it. Abort/fallback if MIG. |
| A21 | **CUDA MPS** (Multi-Process Service) for single job. MPS shares SMs between processes; here only one trainer process uses the GPU. It does not change arithmetic or clocks; no speedup. Only relevant if later running separate rollout and PPO *processes* concurrently, where MPS can reduce context-switch overhead versus time-slicing if the GPU is not in exclusive mode. | 0 | **0% (single process)**; optional small scheduling help for multi-process overlap | Low | Low | `nvidia-smi -q | grep -i MPS`; only A/B after async overlap prototype exists. |

### 4.1 Biggest A100 lever, ranked

1. **Batch-size / tick amortization + eliminating the sync branch (A1+A3/A2 + A5)** — these attack the 55-70% rollout share that is partly host/launch-bound, cost low-to-medium effort, and preserve learning semantics (A3 only needs lr/batch tuning; A1/A5 preserve math). Together they are the highest expected-value first step on A100: roughly +20-45% e2e with no algorithm change.
2. **PPO compute cuts (A12 epochs=1, A13 critic 256x2)** — largest single percentage effects (+20-25% and +12-19%) because PPO is 31-45% of A100 time and pure compute; medium/high learning-quality risk, so require paired A/B.
3. **Async rollout/PPO overlap (A7)** — biggest remaining architectural gain (+13-29%), necessary if the target is >=2x over A100's own baseline without cutting PPO quality; high effort and needs off-policy correction.
4. **Opponent-side cleanups (A8, A10, A11, A9)** — +3-11% cumulative depending on which opponents are enabled; low/medium risk, especially valuable with `--nexto`/`--qm`.
5. **Physics kernel work and power tuning** — <2% each for this trainer; significant only for standalone physics benchmarks (and standalone hot/cold kernels are useful for a different RL harness). Not the path to 2x.

### 4.2 Cumulative scenarios (ESTIMATE, relative to A100 baseline 2.40 s / 0.87M/s)

| Plan | Rollout cut `s_r_total` | PPO factor | Total time (s) | Speedup | e2e M/s |
|---|---:|---:|---:|---:|---:|
| A1+A3+A5+A8+A9+A10+A11 (quality-preserving same-update; low/mid/high) | 35% / 50% / 62% | 1.0 / 0.98 / 0.97 | 1.88 / 1.63 / 1.44 | **1.28x / 1.47x / 1.66x** (+28/+47/+66%) | 1.12 / 1.29 / 1.45 |
| Above + A12 (epochs=1) + A13 (critic 256x2) | 45% / 55% / 64% | 0.355 | 1.14 / 0.99 / 0.86 | **2.10x / 2.41x / 2.79x** (+110/+141/+179%) | 1.83 / 2.11 / 2.44 |
| Above + A7 async overlap (η=0.45 of remaining P) | 45% / 55% / 64% | 0.355, overlap | 1.00 / 0.85 / 0.72 | **2.40x / 2.82x / 3.35x** | 2.10 / 2.47 / 2.93 |

Even the conservative same-update plan exceeds 1.0M/s on A100. The optimistic
plans include PPO compute cuts whose learning impact is not yet verified.

---

## 5. Power: is A100 power-limited for this trainer?

- **VENDOR/PAPER:** A100 40 GB PCIe max TDP 250 W; 80 GB PCIe 300 W; SXM
  40/80 GB 400 W (W draw under full load; [S2]). GROMACS study [S5] on a 400 W
  A100: performance stays at near-peak under reduced caps until workload-specific
  thresholds, "around 150 W for small benchmarks and 250 W for larger ones";
  A100 is largely insensitive to graphics frequency due to ample compute and
  memory headroom. It also notes the L4 saturates quickly and is frequency
  sensitive, opposite of A100.
- **DERIVED/ESTIMATE for this trainer:** per-tick work is a 164 GFLOP learner
  forward (0.53 ms at 312 TFLOPS roofline; ~5-10 ms at realistic efficiency),
  plus 0.1-5 ms physics on a handful of SMs, plus a long host/sync tail where
  the GPU is idle; PPO bursts 28.4 TFLOPs over ~0.9 s (92 ms roofline at peak,
  ~10% Tensor utilization). Average power over a multi-second update is
  therefore likely far below 250 W, with brief bursts during compiled MLP
  replays. The GROMACS thresholds suggest an A100 running this light,
  partially idle workload would be near-max performance even at ~150 W, and
  the user's Colab A100 is at 250 W (40 GB PCIe) or higher.
- **Predicted gain from power/clock-only interventions:** **+0-2% e2e
  (central 0%)**. Raising cap is impossible above SKU max and default is
  usually already max; lowering caps trades throughput for energy and is not
  a speedup; `-lgc`/persistence mode affect only startup/transients at best.
  There is no published evidence that wattage limits this workload; the
  observed L4 restart decay is rollout-specific and better explained by policy
  drift/host contention (see `power-dvfs.md`). **Do not attribute the 0.5M/s
  ceiling to A100 wattage; first run `nvidia-smi` telemetry on an A100 to
  confirm power draw is well below the cap and `SW Power Cap` is inactive.**

---

## 6. Is 2x on A100 achievable with the same changes as L4? What extra is needed?

- **Meaning 1: reach >=1.0M/s e2e (the user's stated target) on a Colab A100.**
  Yes, comfortably. A100 baseline is already ~0.65-1.15M/s (central ~0.87);
  the quality-preserving rollout plan (A1 sync/terminal + A2/A3 larger N + A5
  fixed graphs + A8/A9/A10/A11) adds ~+25-65% e2e on A100, landing around
  **1.1-1.5M/s**.
- **Meaning 2: 2x throughput on A100 itself (>=~1.7-1.8M/s from ~0.87M/s).**
  The same *quality-preserving* changes as L4 are **not reliably sufficient**:
  they mainly shrink rollout (already the larger A100 phase) and leave PPO at
  ~0.8-0.9 s/update, capping the combined gain around 1.3-1.7x. To clear 2x on
  A100 you need at least one of:
  1. **Algorithmic PPO compute cuts** (epochs 2->1 and/or critic 384x2 ->
     256x2), which alone add +12-25% and, combined with the rollout plan, give
      ~2.0-2.8x — at the cost of learning-quality A/B risk; or
  2. **Async rollout/PPO overlap with one-update lag and V-trace/IS
     correction** (+13-29% on top of the rollout plan), which keeps PPO math
     and critic capacity unchanged and is the best fit for A100's power/SM
     headroom; or
  3. **Much stronger host-overhead elimination + larger N** (full-step CUDA
     graphs, pre-packed fp16/bf16 buffers eliminating per-tick casts, N=131k
     or 262k, C10/C11/C13) to push A100 rollout close to its GPU roofline;
     on its own this tops out around +30-50% e2e unless PPO is also
     overlapped/cut.
- **How A100 differs from L4 in which levers matter:** A100 has 2.58x BF16
  Tensor and 5-6.8x HBM, so compute/bandwidth-bound work (PPO, compiled
  learner forward, cold physics, copies) shrinks more on A100 than L4; but
  host/launch/sync-bound work is an unchanged wall-clock floor, so **PPO
  reductions matter relatively less on A100 (31-45% share) than on L4 (~51%),
  and each *percentage point of rollout saved* yields about as much e2e as on
  L4; async overlap hides a smaller PPO phase, so its relative payoff is
  moderate but still the key missing piece for 2x.** The physics-specific
  changes recommended for standalone kernels matter less to trainer e2e on
  A100 than on L4 because A100 already makes memory-bound physics cheap and
  physics is a small fraction of the rollout.

---

## 7. Real wall-clock beyond printed `roll=`/`e2e=` (eval + checkpointing)

The printed e2e window runs from before `collect_rollout_fast` to after
`ppo_update_fast` (`t0` to `t1`) and excludes evaluation and saving, which
still consume real Colab wall-clock and can dominate on a fast A100.

- **Eval cost (ESTIMATE):** `do_eval` every `--eval-interval 25` updates.
  `evaluate_policy` runs up to 4 evaluations per event: policy vs
  `prev_snapshot`, plus vs `nexto` (if `--nexto`), vs `qm` (if `--qm`), vs a
  pool snapshot (if pool non-empty). Each runs `--eval-steps 450` steps on
  `--eval-count 256` arenas (2*256=512 rows/step). The Python loop calls
  `_extract_nexto_kinematics` (atan2, cos, sin, norms, many elementwise ops)
  and repeatedly does `int(tensor.sum().item())` (5-6 host syncs per step) —
  host/sync-bound. At roughly 5-20 ms/step on A100, each 450-step eval is
  ~2.3-9 s, times 3-4 evals = **7-36 s every 25 updates = 0.3-1.4 s/update
  amortized**, which is **12-40% of an A100 2.4 s update** and is *not* in
  the logged e2e. Larger N does not change eval cost per event, but training
  time per update grows ~linearly with N, so at N=131k eval/checkpoint
  amortizes over ~4x more agent-steps; wall-clock per eval event is unchanged.
- **Checkpointing cost (ESTIMATE):** every `--save-interval 25` updates,
  `_save_checkpoint` writes `latest.pt` containing model (5 MB), AdamW state
  (~10 MB), and `pool.state_dict()` snapshots (8 x 5.06 MB = ~40 MB typical;
  `--high-vram` pool 32 -> ~162 MB), plus optimizer/config; ~60-75 MB typical,
  ~180-200 MB high-vram. `_atomic_save` writes a tmp file then `os.replace`.
  On Colab with checkpoint dir on mounted Google Drive (or any network FS),
  serialization + upload can take ~1-20 s per save depending on bandwidth
  (~180 MB is slow on Drive). Also every eval does `copy.deepcopy(raw_m)` for
  `prev_snapshot` and `pool.add` every 50 updates does another deepcopy
  (~milliseconds on GPU, small).
- **Mitigations:** set `--eval-interval` and `--save-interval` to 100 or
  derive them from elapsed training steps rather than update count when N is
  scaled; shorten `--eval-steps` for intermediate evals or run full 450-step
  eval less often; store pool snapshots in fp16 or exclude them from routine
  saves (keep them in a separate file written when `pool_every` fires); write
  checkpoints to local disk first and copy asynchronously to Drive; avoid
  `prev_snapshot` deepcopy by reusing a frozen state dict; vectorize
  `evaluate_policy` metric accumulation on GPU without `.item()` syncs per
  step. Expected recovery on real wall-clock: **+5-25% sustained** on A100
  training runs, larger when pool size is 32 or Drive upload is slow. These
  are outside the user-supplied `e2e` metric but matter for 2x wall-clock
  training progress.

---

## 8. Risks and validation protocol

**Risks specific to A100/Colab.**
1. **No local A100 measurement.** Every A100 number here is an ESTIMATE
   calibrated on L4. The split between host/launch/sync and GPU work in
   rollout is the largest uncertainty; if host overhead is only ~30% of
   rollout (not ~48%), A100 baseline e2e is higher (~1.1M/s) and N-scaling
   gains shrink; if host is ~60%, A100 baseline is lower (~0.65M/s) and N/
   graph/sync changes are worth more.
2. **CUDA extension architecture.** `rocketsim_cuda` is developed/tested for
   `sm_89` (L4) with float-only device code; A100 is `sm_80`. The build uses
   `TORCH_CUDA_ARCH_LIST` from the visible GPU, so verify the build produces
   `sm_80` cubins (set `TORCH_CUDA_ARCH_LIST=8.0` explicitly), watch for any
   sm_89-only PTX/instructions (none expected in scalar float physics), run
   `bench_colab.py` and parity tests on A100.
3. **PyTorch/Triton/Inductor version on Colab A100** may differ from L4
   runtime; `torch.compile` modes, CUDA graph trees, `fused=True` AdamW, and
   BF16 autocast must be verified (`torch.cuda.is_bf16_supported()` True).
4. **MIG / partial GPU:** if Colab gives a MIG instance, SM count and memory
   drop dramatically; detect at startup and abort or reduce N/T.
5. **Batch-size/learning dynamics:** N=65k/131k change batch size, minibatch
   count, GAE within-batch context and eval cadence; PPO `epochs=1` and critic
   width cut change optimization. Separate throughput from sample efficiency:
   run paired A/B learning curves from a common resume checkpoint.
6. **CUDA graphs with dynamic control flow:** current rollout has a host
   branch `bool(out.truncated.any())` and shape-varying opponent slices;
   remove sync/subset first, use static shapes/indices, keep RNG deterministic;
   graph pools add VRAM, and unfixed graphed PPO path is measured slower on L4.
7. **Async staleness:** uncorrected one-update lag can hurt Elo/sample
   efficiency; need V-trace/IS and KL/ratio monitoring.
8. **Wall-clock overhead not in e2e:** eval syncs and Drive checkpoints can
   erase a large fraction of throughput gains at scale.

**Stage 0 — measure on A100 before committing (1-2 h Colab time, no learning
change).**
- Record environment: `nvidia-smi -L`, `nvidia-smi -q -d POWER,CLOCK,
  PERFORMANCE,TEMPERATURE`, `torch.cuda.get_device_properties(0)`,
  `torch.__version__`, `torch.version.cuda`, `torch.cuda.is_bf16_supported()`,
  SM count (expect 108), memory 40/80 GB; rule out MIG.
- Instrument the existing trainer with CUDA events / `torch.profiler` per
  phase (do not change math): per-tick `pack_kv`/copy, learner forward,
  terminal branch sync wait and optional `model.value`, snapshot forward,
  Nexto, QM, `env.step`, `PyRewards`; PPO: `compute_gae`, advantage
  normalization, per-minibatch gather/cast, forward, backward, clip, fused
  AdamW, stats; and wall time of `do_eval` and `do_save` separately from
  printed e2e. Run 30-50 updates with `--eval-interval 100000
  --save-interval 100000` for the core loop and separately with defaults to
  measure overhead. Use `torch.cuda.max_memory_allocated()` and
  `torch.cuda.memory_reserved()` in each phase.
- Log derived phase effective TFLOPS and `roll_sps`/`e2e_sps`; compare with
  this report's A100 estimates; update §2 ranges.

**Stage 1 — low-risk quality-preserving changes, validate each.**
A1 (sync+terminal subset), A10 (compiled snapshot), A3/A2 (larger N), A5
(fixed graphs), A8 (multi-stream), A9 (skip opponent orange rows), A11
(Nexto/QM). Recommended order: A1 → A10 → A3 (with checkpoint/eval cadence
fixed) → A5 → A8/A9/A11. For each: parity tests (action/logit/logp/value/GAE
equality where math should be identical), profiler confirmation of expected
phase shrink, then a 100-200 update A/B throughput run and a short learning
check (same resume checkpoint, same env steps, compare KL/clip/entropy/value
EV and eval metrics). Expected cumulative on A100: ~+25-65% e2e; if measured
rollout host fraction differs from §2, rescale.

**Stage 2 — PPO compute/optimizer changes and async overlap.**
A12/A13/A14: one change at a time, paired 600-update A/B from resuming the
same checkpoint; preference order epochs=1 (large, straightforward) → critic
256x2 (capacity/learning risk) → minibatch. A7 async: first prototype
concurrency with dummy/stale learner to measure η and GPU overlap with nsys;
then add one-update-lag V-trace/IS correction; compare learning curves vs sync
baseline over ≥200 updates and multiple seeds; monitor KL, clip fraction,
importance ratio percentiles, eval Elo vs Nexto/pool. Target: >=2x on A100
with no sustained learning-quality loss.

**Stage 3 — wall-clock hygiene and physics (optional).**
Tune eval/save frequency and checkpoint contents (A100 real wall-clock
recovery +5-25%); only then consider physics kernel work (A18) if standalone
benchmarks are a deliverable.

---

## 9. References

- [S1] NVIDIA, *NVIDIA A100 Tensor Core GPU* product page,
  <https://www.nvidia.com/en-us/data-center/a100/> (fetched).
- [S2] NVIDIA, *NVIDIA A100 Tensor Core GPU datasheet*,
  <https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf>
  (PDF; fetched content cached and read: 40 GB PCIe 250 W, 80 GB PCIe 300 W,
  40/80 GB SXM 400 W; 1,555/1,935/2,039 GB/s; 312 TFLOPS dense).
- [S3] NVIDIA, *NVIDIA A100 Tensor Core GPU Architecture* whitepaper V1.0,
  <https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf>
  (fetched; 108 SMs, 40 MB L2, 192 KB L1/shared, 164 KB shared max, 312 TFLOPS
  BF16 dense / 624 sparse).
- [S4] NVIDIA, *MIG User Guide*,
  <https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/> (fetched).
- [S5] Afzal, Kahler, Hager, Wellein, *GROMACS Unplugged: How Power Capping
  and Frequency Shapes Performance on GPUs*, arXiv:2510.06902v1,
  <https://arxiv.org/abs/2510.06902> (fetched abstract and HTML; Table 2 clock
  ranges, §4.1 A100 power-cap thresholds ~150 W small / ~250 W larger).
- [S6] Google Colab FAQ, <https://research.google.com/colaboratory/faq.html>
  (fetched; GPU types/availability vary over time and are not guaranteed).
- [S7] Petrenko, Huang, Kumar, Sukhatme, Koltun, *Sample Factory: Egocentric
  3D Control from Pixels at 100000 FPS with Asynchronous Reinforcement
  Learning*, ICML 2020, arXiv:2006.11751, <https://arxiv.org/abs/2006.11751>
  (fetched; asynchronous GPU sampler + off-policy correction, no sacrifice in
  sample efficiency).
- [S8] Espeholt et al., *IMPALA: Scalable Distributed Deep-RL with Importance
  Weighted Actor-Learner Architectures*, arXiv:1802.01561,
  <https://arxiv.org/abs/1802.01561> (fetched; V-trace off-policy correction
  for decoupled acting/learning).
- [S9] PyTorch documentation, *CUDA semantics* / CUDA graphs notes,
  <https://docs.pytorch.org/docs/2.16/notes/cuda.html> (fetched; graph capture
  and replay semantics).
- [S10] Pardo, Tavakoli, Levdik, Kormushev, *Time Limits in Reinforcement
  Learning*, ICML 2018, arXiv:1712.00378, <https://arxiv.org/abs/1712.00378>
  (bootstrapping from terminal observation at truncation; cited for preserving
  `V(terminal_obs)` semantics in A1).
- [S11] Huang, Dossa, Raffin, Kanervisto, Wang, *The 37 Implementation Details
  of Proximal Policy Optimization*, ICLR Blog Track 2022,
  <https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/>
  (PPO implementation details and optimizer config; cited qualitatively for
  epochs/minibatch tuning risk).
- Internal prior artifacts (MEASURED/DERIVED L4 basis): `PROFILE_REPORT.md`
  (L4 `ncu`/`nsys` physics and obs-kernel measurements),
  `.worktrees/research/docs/research/ppo-algo.md`,
  `.worktrees/research/docs/research/power-dvfs.md`,
  `.worktrees/research/docs/research/speedup_model.py`.
