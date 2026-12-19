# Shared brief: why is the 1v1 RL trainer at ~0.5M end-to-end agent-steps/s on Colab L4?

## User's ask
User reports throughput ~0.5M/s end-to-end and believes "GPU wattage limits the
throughput". They want genuine research (arXiv / published papers), and a
predicted improvement % for EVERY proposed change. Goal: at least 2x (>=1.0M/s
e2e). They explicitly asked for heavy use of subagents.

## Status readings supplied by the user (verbatim)
Update 335: rollout 1.06M/s, e2e 0.51M/s, right after the 14:43 restart
Update 380: rollout 0.93M/s, e2e 0.48M/s
Update 430: rollout 1.08M/s, e2e 0.51M/s, right after a restart
Update 445-470: rollout 0.95-0.96M/s, e2e 0.48M/s
Update 530: rollout 1.06M/s, e2e 0.51M/s, right after a restart
Update 540: rollout 0.96M/s, e2e 0.48M/s
Update 600-605: rollout 0.97-1.00M/s, e2e 0.49M/s, last reading before the 15:44 restart

Observations: e2e is ~0.5x rollout in every row. Right after a restart both are
~5-10% faster, then settle. Pattern repeats.

## Where the code lives
- ACTIVE training overlay repo (do NOT modify anything here; another agent is
  editing it): `E:\rl-bot\unlabeled` (git branch-based, uncommitted edits present).
  - `tools/train_d3_1v1.py` is the PPO trainer, prints
    `roll=..M/s e2e=..M/s`. Rollout = `collect_rollout_fast`, PPO =
    `ppo_update_fast`, e2e covers both. Reads `roll_sps = batch_steps/(t_roll-t0)`
    and `total_sps = batch_steps/(t1-t0)` where t0 is before rollout, t_roll after
    rollout sync, t1 after PPO sync. batch_steps = T * N * 2.
  - Defaults: count=32768 arenas, T=32 (64 with --high-vram), epochs=2,
    minibatch_size=32768, ticks=8, d_model=256, d_pad=96, n_blocks=2,
    critic_d_model=384, critic_blocks=2, bf16 AMP, torch.compile default on,
    CUDA graphs default off. Comment in parse_args: "on the power-capped L4
    graphs gave no rollout gain and the graphed PPO loss re-copies the whole
    advantage buffer per minibatch (0.63 vs 1.05M/s e2e)".
  - Also `python/rl_arch.py` (StrikerNet), `python/rl_trainer.py` (RLTrainEnv),
    `python/train_tools.py`, `python/nexto_opponent.py`, `python/qm_opponent.py`,
    `python/rewards/` (RewardStack), `python/d3_dribble_profile.py`,
    `tools/profile_train.py`, `tools/profile_rollout.py`.
  - Use `git -C E:\rl-bot\unlabeled log` and `git show` to read history (comments
    often record measured speeds on L4).
- GPU physics extension: `E:\rl-bot\rocketsim_cuda` (main worktree, branch
  perf/core-rewrite @5cf80e9) and the RL branch in
  `E:\rl-bot\rocketsim_cuda\.worktrees\rl` (another agent's active worktree,
  also do NOT modify). My own isolated worktree/branch is
  `E:\rl-bot\rocketsim_cuda\.worktrees\research` (branch research/gpu-throughput).
- `E:\rl-bot\PROFILE_REPORT.md` and `PROFILE_TASK.md`: prior nsys/ncu profile of
  the physics kernels on Colab NVIDIA L4 (sm_89, 58 SMs, 48 MB L2, ~300 GB/s,
  100 KB smem/SM, 2.5 MB? shared per SM etc.). Numbers in there: 1v1 physics
  38M agent-steps/s standalone at large N, RL-loop variants etc. Read it, but
  note it profiles the older `rlch` harness, not necessarily the current
  `unlabeled` PPO trainer.

## Hardware
USER UPDATE: research must specifically cover the NVIDIA L4, T4 and A100 (the
Colab GPU tiers), not just the L4. For each recommendation, say how the
predicted improvement differs on L4 vs T4 vs A100 (and why).

Known targets (verify specs against NVIDIA datasheets / authoritative sources):
- L4 (Ada, AD104, sm_89, 58 SMs, 72 W TDP hard cap, 24 GB GDDR6, ~300 GB/s,
  48 MB L2, bf16 + fp16 + TF32 + fp8 tensor cores, 4th-gen, ~2.5 GHz boost).
- T4 (Turing, TU104, sm_75, 40 SMs, 70 W TDP, 16 GB GDDR6, ~320 GB/s, 4 MB L2,
  fp16 tensor cores, NO bf16, NO TF32, no async copy/thread-block clusters,
  ~1.6 GHz boost; 2:4 sparsity only; low FP32).
- A100 (Ampere, GA100, sm_80, 108 SMs, 40 GB or 80 GB HBM2, 250 W (40GB PCIe),
  300 W (80GB PCIe) / 400 W SXM, ~1555 GB/s (40GB) / ~2039 GB/s (80GB), 40 MB L2,
  bf16/fp16/TF32 tensor cores, ~1.41 GHz boost, MIG capable).
The trainer defaults bf16 autocast when supported, so T4 falls back to fp32
unless --no-bf16 / fp16 is considered. `torch.compile`, CUDA graphs, bf16,
occupancy, memory-bound vs compute-bound, and power-cap behaviour all differ per
GPU. The throughput goal (0.5M -> >=1.0M e2e agent-steps/s) is reported on L4.

Local Windows box only has GTX 960/970 (not usable for these GPUs), so
recommendations must be grounded in code reading, documented measurements,
roofline math, and literature.

## Output rules for subagents
- Write your report to a distinct file under
  `E:\rl-bot\rocketsim_cuda\.worktrees\research\docs\research\` (name given in
  your prompt). Do not touch any other repo/worktree.
- Be quantitative: show the calculation/evidence behind every predicted % gain.
  Label estimates as ESTIMATE and separate them from MEASURED facts.
- Cite real sources with URLs (arXiv abs links, DOI, vendor docs). Verify the
  paper title/authors/claims by fetching, do not hallucinate.
- Ideas must be specific to THIS code (file/function/launch), not generic advice.
- Every change needs: predicted improvement % (range), on what metric, effort,
  risk/correctness impact, and how to validate on L4.
