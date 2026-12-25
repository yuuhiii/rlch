#include <cub/cub.cuh>

#include "cold_retire.cuh"
#include "env_kernel.h"
#include "rl_kernel.h"
#include "rsc/rl_device.h"

namespace rsc::rl {

namespace {

constexpr int32_t kBlockSize = 64;
constexpr int32_t kWarpsPerBlock = kBlockSize / 32;
constexpr int32_t kColdBlocksPerSm = 8;

int32_t blocks_for(int32_t count) {
  return (count + kBlockSize - 1) / kBlockSize;
}

__device__ inline uint32_t rl_next_seed(uint32_t stored) {
  uint32_t state = stored != 0u ? stored : 1u;
  const uint32_t next = env::xorshift32(state);
  return next != 0u ? next : 1u;
}

__device__ inline void rl_load_next_action(const float* controls, int32_t arena,
                                           float next_action[2][8]) {
  const float* base = controls + arena * (2 * env::kControlWidth);
  for (int32_t player = 0; player < 2; ++player) {
    for (int32_t c = 0; c < env::kControlWidth; ++c) {
      next_action[player][c] = base[player * env::kControlWidth + c];
    }
  }
}

__device__ inline void rl_reset_after_done(
    env::Arena1v1Soa state, env::RlStateSoa& rl_state,
    const env::RlStateSoaView& view, int32_t arena,
    const reset::ResetConfig* reset_cfg,
    const reset::DeviceResetParams* reset_params,
    env::Arena1v1* terminal_state) {
  env::Arena1v1Raw raw;
  env::Arena1v1& a = env::raw_arena(raw);
  env::load_arena1v1(state, arena, a);
  if (terminal_state != nullptr) terminal_state[arena] = a;
  const uint32_t next_seed = rl_next_seed(view.rng_state());
  const uint32_t episodes = view.episode_count() + 1u;
  reset::reset_arena(a, *reset_cfg, *reset_params, next_seed, false);
  env::store_arena1v1(state, arena, a);
  initialize_history_from_state_soa(rl_state, arena, state, arena);
  env::RlStateSoaView next_view = env::rl_state_view(rl_state, arena);
  next_view.set_rng_state(next_seed);
  next_view.set_episode_count(episodes);
}

__device__ inline void rl_snapshot_terminal_state(
    env::RlStateSoa terminal_rl_state, const env::RlStateSoaView& view,
    int32_t i) {
  if (terminal_rl_state.words == nullptr) return;
  env::RlStateSoaView terminal = env::rl_state_view(terminal_rl_state, i);
  for (int32_t w = 0; w < env::soa::kRlStateWords; ++w) {
    terminal.set_word(w, view.get_word(w));
  }
}

#if defined(RSC_CUDA_STUB_HOST) && !defined(RSC_CUDA_STUB_WARP_STATS)
__device__ inline void rl_record_finalize_stats(unsigned long long* stats,
                                                bool valid, uint8_t term,
                                                uint8_t trunc, uint8_t is_done,
                                                unsigned long long ticks) {
  if (!valid || stats == nullptr) return;
  atomicAdd(stats + kRlStatSteps, 1ull);
  if (term != 0u) atomicAdd(stats + kRlStatTerminated, 1ull);
  if (trunc != 0u) atomicAdd(stats + kRlStatTruncated, 1ull);
  if (is_done != 0u) atomicAdd(stats + kRlStatResets, 1ull);
  if (ticks > 0ull) atomicAdd(stats + kRlStatTicks, ticks);
}
#else
__device__ inline void rl_record_finalize_stats(unsigned long long* stats,
                                                bool valid, uint8_t term,
                                                uint8_t trunc, uint8_t is_done,
                                                unsigned long long ticks) {
  if (stats == nullptr) return;
  constexpr unsigned int kFullMask = 0xffffffffu;
  const unsigned int valid_mask = __ballot_sync(kFullMask, valid ? 1 : 0);
  const unsigned int term_mask =
      __ballot_sync(kFullMask, valid && term != 0u ? 1 : 0);
  const unsigned int trunc_mask =
      __ballot_sync(kFullMask, valid && trunc != 0u ? 1 : 0);
  const unsigned int reset_mask =
      __ballot_sync(kFullMask, valid && is_done != 0u ? 1 : 0);
  unsigned long long tick_sum = valid ? ticks : 0ull;
  for (int offset = 16; offset > 0; offset >>= 1) {
    tick_sum += __shfl_down_sync(kFullMask, tick_sum,
                                 static_cast<unsigned int>(offset));
  }
  if ((threadIdx.x & 31u) != 0u) return;
  if (valid_mask != 0u) {
    atomicAdd(stats + kRlStatSteps,
              static_cast<unsigned long long>(__popc(valid_mask)));
  }
  if (term_mask != 0u) {
    atomicAdd(stats + kRlStatTerminated,
              static_cast<unsigned long long>(__popc(term_mask)));
  }
  if (trunc_mask != 0u) {
    atomicAdd(stats + kRlStatTruncated,
              static_cast<unsigned long long>(__popc(trunc_mask)));
  }
  if (reset_mask != 0u) {
    atomicAdd(stats + kRlStatResets,
              static_cast<unsigned long long>(__popc(reset_mask)));
  }
  if (tick_sum != 0ull) atomicAdd(stats + kRlStatTicks, tick_sum);
}
#endif

__device__ inline int32_t rl_make_obs_views(
    obs::ObsOutputView views[obs::kObsMaxOutputs],
    const RlObsOutputDesc* outputs, int32_t output_count,
    const int64_t* output_env_offsets, float* obs_base, int32_t arena,
    int32_t count) {
  int32_t n = output_count;
  if (n < 0) n = 0;
  if (n > obs::kObsMaxOutputs) n = obs::kObsMaxOutputs;
  int64_t running = 0;
  for (int32_t o = 0; o < n; ++o) {
    const RlObsOutputDesc desc =
        outputs != nullptr ? outputs[o] : RlObsOutputDesc{};
    const int64_t offset =
        output_env_offsets != nullptr ? output_env_offsets[o] : running;
    views[o].data = nullptr;
    views[o].width = 0;
    views[o].player_stride = 0;
    if (outputs != nullptr && obs_base != nullptr) {
      const int32_t width = static_cast<int32_t>(desc.per_player_elements);
      views[o].data =
          obs_base + offset + static_cast<int64_t>(arena) * desc.env_elements;
      views[o].width = width;
      views[o].player_stride = desc.scope_players == 2 ? width : 0;
    }
    running += static_cast<int64_t>(count) * desc.env_elements;
  }
  return n;
}

template <typename IndexT>
__device__ inline void rl_decode_actions_impl(const IndexT* action_indices,
                                              const float* action_table,
                                              float* controls, int32_t rows,
                                              int32_t count) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const IndexT row_limit = static_cast<IndexT>(rows);
  for (int32_t player = 0; player < 2; ++player) {
    const IndexT index = action_indices[i * 2 + player];
    const bool valid =
        action_table != nullptr && index >= static_cast<IndexT>(0) &&
        index < row_limit;
    float* out = controls + (i * 2 + player) * env::kControlWidth;
    for (int32_t c = 0; c < env::kControlWidth; ++c) {
      out[c] = valid
                   ? action_table[static_cast<int64_t>(index) *
                                      env::kControlWidth +
                                  c]
                   : 0.f;
    }
  }
}

__global__ void rl_decode_actions_kernel(const int32_t* action_indices,
                                         const float* action_table,
                                         float* controls, int32_t rows,
                                         int32_t count) {
  rl_decode_actions_impl<int32_t>(action_indices, action_table, controls, rows,
                                  count);
}

__global__ void rl_decode_actions_i64_kernel(const int64_t* action_indices,
                                             const float* action_table,
                                             float* controls, int32_t rows,
                                             int32_t count) {
  rl_decode_actions_impl<int64_t>(action_indices, action_table, controls, rows,
                                  count);
}

__global__ void rl_reset_kernel(env::Arena1v1Soa state,
                                env::RlStateSoa rl_state,
                                const reset::ResetConfig* cfg,
                                const reset::DeviceResetParams* params,
                                uint32_t seed, const uint8_t* mask,
                                int32_t count) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  if (mask != nullptr && mask[i] == 0) return;
  uint32_t mixed = seed ^ (static_cast<uint32_t>(i + 1) * 0x9e3779b9u);
  if (mixed == 0u) mixed = 1u;
  env::Arena1v1Raw raw;
  env::Arena1v1& a = env::raw_arena(raw);
  reset::reset_arena(a, *cfg, *params, mixed, false);
  env::store_arena1v1(state, i, a);
  env::RlStateSoaView view = env::rl_state_view(rl_state, i);
  view.clear();
  initialize_history_from_state_soa(rl_state, i, state, i);
  view.set_rng_state(mixed);
  view.set_episode_count(0u);
}

__global__ void rl_init_history_kernel(env::Arena1v1Soa state,
                                       env::RlStateSoa rl_state,
                                       int32_t count) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  env::RlStateSoaView view = env::rl_state_view(rl_state, i);
  view.clear();
  initialize_history_from_state_soa(rl_state, i, state, i);
}

__global__ void __launch_bounds__(kBlockSize, 8)
    rl_step_hot_kernel(env::Arena1v1Soa state, const float* controls,
                       const __grid_constant__ env::Shared shared,
                       StepAccum* accum, int32_t* flags, uint8_t* remaining,
                       int32_t count, int32_t ticks) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  env::Arena1v1Raw raw;
  env::Arena1v1& a = env::raw_arena(raw);
  env::load_arena1v1(state, i, a);
  const float* base = controls + i * (2 * env::kControlWidth);
  const car::Controls ctrls[2] = {
      env::decode_controls(base),
      env::decode_controls(base + env::kControlWidth)};
  StepAccum acc;
  const int32_t done = step_hot_progress_rl(a, ctrls, shared, ticks, acc);
  env::store_arena1v1(state, i, a);
  accum[i] = acc;
  const bool finished = done == ticks || a.goal != 0;
  flags[i] = finished ? 0 : 1;
  const int32_t left = ticks - done;
  remaining[i] = (finished || ticks > 255 || left > 255 || left < 0)
                     ? 0
                     : static_cast<uint8_t>(left);
}

__global__ void rl_scatter_active_kernel(const int32_t* flags,
                                         const int32_t* offsets,
                                         int32_t* active, int32_t count) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  if (flags[i] != 0) active[offsets[i] - 1] = i;
}

__device__ inline void rl_step_cold_arena(const env::Arena1v1Soa& state,
                                          const float* controls,
                                          const env::Shared& shared,
                                          StepAccum* accum,
                                          const uint8_t* remaining, int32_t idx,
                                          int32_t ticks) {
  env::Arena1v1Raw raw;
  env::Arena1v1& a = env::raw_arena(raw);
  env::load_arena1v1(state, idx, a);
  const float* base = controls + idx * (2 * env::kControlWidth);
  const car::Controls ctrls[2] = {
      env::decode_controls(base),
      env::decode_controls(base + env::kControlWidth)};
  const int32_t saved = static_cast<int32_t>(remaining[idx]);
  const int32_t rem = saved == 0 ? ticks : saved;
  StepAccum acc = accum[idx];
  step_cold_progress(a, ctrls, shared, rem, acc);
  env::store_arena1v1(state, idx, a);
  accum[idx] = acc;
}

__global__ void __launch_bounds__(kBlockSize, kColdBlocksPerSm)
    rl_step_cold_kernel(env::Arena1v1Soa state, const float* controls,
                        const __grid_constant__ env::Shared shared,
                        StepAccum* accum, const int32_t* active,
                        const int32_t* offsets, const uint8_t* remaining,
                        int32_t count, int32_t ticks) {
  const int32_t total_warps = gridDim.x * kWarpsPerBlock;
  const int32_t warp = blockIdx.x * kWarpsPerBlock + threadIdx.x / 32;
  const int32_t lane = threadIdx.x & 31;
  const int32_t queued = offsets[count - 1];
  const int32_t lanes = env::queue_lanes(queued, total_warps, 32);
  if (lane >= lanes) return;
  for (int32_t i = warp * lanes + lane; i < queued; i += total_warps * lanes) {
    rl_step_cold_arena(state, controls, shared, accum, remaining, active[i],
                       ticks);
  }
}

__global__ void rl_finalize_kernel(
    env::Arena1v1Soa state, env::RlStateSoa rl_state,
    env::RlStateSoa terminal_rl_state, const StepAccum* accum,
    const float* controls, const reward::RewardConfig* reward_cfg,
    const reset::ResetConfig* reset_cfg,
    const reset::DeviceResetParams* reset_params, float* reward_out,
    uint8_t* terminated, uint8_t* truncated, uint8_t* done,
    env::Arena1v1* terminal_state, uint8_t* reset_mask,
    unsigned long long* stats, int32_t count) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const bool valid = i < count;
  uint8_t term = 0u;
  uint8_t trunc = 0u;
  uint8_t is_done = 0u;
  unsigned long long ticks = 0ull;
  if (valid) {
    const env::RlStateSoaView view = env::rl_state_view(rl_state, i);
    const StepAccum* acc_i = accum != nullptr ? accum + i : nullptr;
    reward::RewardSnapshot snapshot{};
    fill_reward_snapshot_soa_device(state, acc_i, &rl_state, i,
                                    view.episode_steps(),
                                    view.steps_since_touch(), snapshot);
    float rew[2] = {0.f, 0.f};
    reward::evaluate_reward(*reward_cfg, snapshot, rew);
    reward_out[i * 2 + 0] = rew[0];
    reward_out[i * 2 + 1] = rew[1];
    float next_action[2][env::kControlWidth];
    rl_load_next_action(controls, i, next_action);
    reward::RlHistory next_history{};
    const reward::RlRewardStepStatus status = reward::update_reward_history(
        *reward_cfg, snapshot, next_action, next_history);
    term = status.terminated != 0u ? 1u : 0u;
    trunc = status.truncated != 0u ? 1u : 0u;
    is_done = (term != 0u || trunc != 0u) ? 1u : 0u;
    terminated[i] = term;
    truncated[i] = trunc;
    done[i] = is_done;
    if (reset_mask != nullptr) reset_mask[i] = is_done;
    if (is_done != 0u) {
      rl_snapshot_terminal_state(terminal_rl_state, view, i);
      rl_reset_after_done(state, rl_state, view, i, reset_cfg, reset_params,
                          terminal_state);
    } else {
      store_reward_history_soa(rl_state, i, next_history);
    }
    if (acc_i != nullptr && acc_i->ticks_run > 0) {
      ticks = static_cast<unsigned long long>(acc_i->ticks_run);
    }
  }
  rl_record_finalize_stats(stats, valid, term, trunc, is_done, ticks);
}

__global__ void rl_obs_kernel(env::Arena1v1Soa state, env::RlStateSoa rl_state,
                              obs::ObsSectionList sections,
                              const RlObsOutputDesc* outputs,
                              int32_t output_count,
                              const int64_t* output_env_offsets,
                              const int32_t* total_steps, float* obs_base,
                              int32_t count) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const env::RlStateSoaView view = env::rl_state_view(rl_state, i);
  const env::Arena1v1SoaView arena = env::arena1v1_view(state, i);
  const int32_t total = total_steps != nullptr
                            ? total_steps[i]
                            : static_cast<int32_t>(arena.tick());
  obs::ObsSnapshot snapshot;
  fill_obs_snapshot_soa_device(state, &rl_state, i, view.episode_steps(), total,
                               snapshot);
  obs::ObsOutputView views[obs::kObsMaxOutputs];
  const int32_t n = rl_make_obs_views(views, outputs, output_count,
                                      output_env_offsets, obs_base, i, count);
  obs::evaluate_obs_spec(sections, snapshot, views, n);
}

__global__ void rl_obs_terminal_kernel(
    const env::Arena1v1* terminal_states, const uint8_t* mask,
    env::RlStateSoa rl_state, obs::ObsSectionList sections,
    const RlObsOutputDesc* outputs, int32_t output_count,
    const int64_t* output_env_offsets, const int32_t* total_steps,
    float* obs_base, int32_t count) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  if (mask != nullptr && mask[i] == 0) return;
  const env::Arena1v1& a = terminal_states[i];
  const env::RlStateSoaView view = env::rl_state_view(rl_state, i);
  const int32_t total =
      total_steps != nullptr ? total_steps[i] : static_cast<int32_t>(a.tick);
  obs::ObsSnapshot snapshot;
  fill_obs_snapshot_device(a, &rl_state, i, view.episode_steps(), total,
                           snapshot);
  obs::ObsOutputView views[obs::kObsMaxOutputs];
  const int32_t n = rl_make_obs_views(views, outputs, output_count,
                                      output_env_offsets, obs_base, i, count);
  obs::evaluate_obs_spec(sections, snapshot, views, n);
}

}  // namespace

size_t rl_scan_workspace_bytes(int32_t count) {
  if (count <= 0) return 0;
  size_t bytes = 0;
  int32_t* dummy = nullptr;
  cub::DeviceScan::InclusiveSum(nullptr, bytes, dummy, dummy, count);
  return bytes;
}

cudaError_t launch_rl_decode_actions(const int32_t* action_indices,
                                     const float* action_table, float* controls,
                                     int32_t rows, int32_t count,
                                     cudaStream_t stream) {
  if (count <= 0) return cudaSuccess;
  rl_decode_actions_kernel<<<blocks_for(count), kBlockSize, 0, stream>>>(
      action_indices, action_table, controls, rows, count);
  return cudaGetLastError();
}

cudaError_t launch_rl_decode_actions_i64(const int64_t* action_indices,
                                         const float* action_table,
                                         float* controls, int32_t rows,
                                         int32_t count, cudaStream_t stream) {
  if (count <= 0) return cudaSuccess;
  rl_decode_actions_i64_kernel<<<blocks_for(count), kBlockSize, 0, stream>>>(
      action_indices, action_table, controls, rows, count);
  return cudaGetLastError();
}

cudaError_t launch_rl_reset(env::Arena1v1Soa state, env::RlStateSoa rl_state,
                            const reset::ResetConfig* cfg,
                            const reset::DeviceResetParams* params,
                            uint32_t seed, const uint8_t* mask, int32_t count,
                            cudaStream_t stream) {
  if (count <= 0) return cudaSuccess;
  rl_reset_kernel<<<blocks_for(count), kBlockSize, 0, stream>>>(
      state, rl_state, cfg, params, seed, mask, count);
  return cudaGetLastError();
}

cudaError_t launch_rl_init_history(env::Arena1v1Soa state,
                                   env::RlStateSoa rl_state, int32_t count,
                                   cudaStream_t stream) {
  if (count <= 0) return cudaSuccess;
  rl_init_history_kernel<<<blocks_for(count), kBlockSize, 0, stream>>>(
      state, rl_state, count);
  return cudaGetLastError();
}

cudaError_t launch_rl_step(env::Arena1v1Soa state, const float* controls,
                           const env::Shared& shared, StepAccum* accum,
                           const RlStepScratch& scratch, int32_t count,
                           int32_t ticks, cudaStream_t stream) {
  if (count <= 0) return cudaSuccess;
  const int32_t blocks = blocks_for(count);
  rl_step_hot_kernel<<<blocks, kBlockSize, 0, stream>>>(
      state, controls, shared, accum, scratch.flags, scratch.remaining, count,
      ticks);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  size_t temp_bytes = scratch.scan_temp_bytes;
  err = cub::DeviceScan::InclusiveSum(scratch.scan_temp, temp_bytes,
                                      scratch.flags, scratch.offsets, count,
                                      stream);
  if (err != cudaSuccess) return err;
  rl_scatter_active_kernel<<<blocks, kBlockSize, 0, stream>>>(
      scratch.flags, scratch.offsets, scratch.active, count);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  const int32_t cold_blocks = env::capped_blocks(
      (count + kWarpsPerBlock - 1) / kWarpsPerBlock, kColdBlocksPerSm,
      env::sm_count());
  rl_step_cold_kernel<<<cold_blocks, kBlockSize, 0, stream>>>(
      state, controls, shared, accum, scratch.active, scratch.offsets,
      scratch.remaining, count, ticks);
  return cudaGetLastError();
}

cudaError_t launch_rl_finalize(env::Arena1v1Soa state, env::RlStateSoa rl_state,
                               env::RlStateSoa terminal_rl_state,
                               const StepAccum* accum, const float* controls,
                               const reward::RewardConfig* reward_cfg,
                               const reset::ResetConfig* reset_cfg,
                               const reset::DeviceResetParams* reset_params,
                               float* reward_out, uint8_t* terminated,
                               uint8_t* truncated, uint8_t* done,
                               env::Arena1v1* terminal_state,
                               uint8_t* reset_mask, unsigned long long* stats,
                               int32_t count, cudaStream_t stream) {
  if (count <= 0) return cudaSuccess;
  rl_finalize_kernel<<<blocks_for(count), kBlockSize, 0, stream>>>(
      state, rl_state, terminal_rl_state, accum, controls, reward_cfg,
      reset_cfg, reset_params, reward_out, terminated, truncated, done,
      terminal_state, reset_mask, stats, count);
  return cudaGetLastError();
}

cudaError_t launch_rl_obs(env::Arena1v1Soa state, env::RlStateSoa rl_state,
                          obs::ObsSectionList sections,
                          const RlObsOutputDesc* outputs, int32_t output_count,
                          const int64_t* output_env_offsets,
                          const int32_t* total_steps, float* obs_base,
                          int32_t count, cudaStream_t stream) {
  if (count <= 0 || output_count <= 0 || obs_base == nullptr) {
    return cudaSuccess;
  }
  rl_obs_kernel<<<blocks_for(count), kBlockSize, 0, stream>>>(
      state, rl_state, sections, outputs, output_count, output_env_offsets,
      total_steps, obs_base, count);
  return cudaGetLastError();
}

cudaError_t launch_rl_obs_terminal(
    const env::Arena1v1* terminal_states, const uint8_t* mask,
    env::RlStateSoa rl_state, obs::ObsSectionList sections,
    const RlObsOutputDesc* outputs, int32_t output_count,
    const int64_t* output_env_offsets, const int32_t* total_steps,
    float* obs_base, int32_t count, cudaStream_t stream) {
  if (count <= 0 || output_count <= 0 || obs_base == nullptr ||
      terminal_states == nullptr) {
    return cudaSuccess;
  }
  rl_obs_terminal_kernel<<<blocks_for(count), kBlockSize, 0, stream>>>(
      terminal_states, mask, rl_state, sections, outputs, output_count,
      output_env_offsets, total_steps, obs_base, count);
  return cudaGetLastError();
}

}  // namespace rsc::rl
