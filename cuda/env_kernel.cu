#include "cold_retire.cuh"
#include "match_dispatch.h"
#include "rsc/env_step.h"

namespace rsc::env {

namespace {

constexpr int32_t kMatchBlockSize = 32;

__device__ inline void compact_push(bool need, int32_t idx,
                                    int32_t *active_count, int32_t *active) {
  const unsigned mask = __activemask();
  const unsigned cold_mask = __ballot_sync(mask, need);
  if (cold_mask == 0u)
    return;
  const int32_t leader = __ffs(static_cast<int32_t>(cold_mask)) - 1;
  const int32_t total = __popc(cold_mask);
  int32_t base = 0;
  if (static_cast<int32_t>(threadIdx.x & 31) == leader) {
    base = atomicAdd(active_count, total);
  }
  base = __shfl_sync(mask, base, leader);
  if (need) {
    const unsigned lane = static_cast<unsigned>(threadIdx.x & 31);
    const unsigned prefix = cold_mask & ((1u << lane) - 1u);
    active[base + __popc(prefix)] = idx;
  }
}

__device__ inline uint8_t encode_remaining(int32_t left) {
  return left > 255 ? 0 : static_cast<uint8_t>(left);
}

inline int32_t match_blocks_for(int32_t count) {
  return (count + kMatchBlockSize - 1) / kMatchBlockSize;
}

#ifndef RSC_RL_ONLY
__global__ void __launch_bounds__(kMatchBlockSize, 18)
    step_1v0_hot_kernel(ArenaSoa state, const float *controls,
                        const __grid_constant__ Shared shared,
                        int32_t *active_count, int32_t *active,
                        uint8_t *remaining, int32_t count, int32_t ticks) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  ArenaRaw raw;
  Arena &a = raw_arena(raw);
  load_arena(state, i, a);
  const car::Controls c = decode_controls(controls + i * kControlWidth);
  const int32_t done = step_1v0_hot_progress(a, c, shared, ticks);
  const bool need_cold = (done < ticks);
  if (done == ticks || done > 0)
    store_arena(state, i, a);
  if (need_cold)
    remaining[i] = encode_remaining(ticks - done);
  compact_push(need_cold, i, active_count, active);
}

constexpr int32_t k1v0ColdBlocksPerSm = 16;

__device__ inline void cold_1v0_arena(ArenaSoa state, const float *controls,
                                      const Shared &shared, int32_t idx,
                                      const uint8_t *remaining, int32_t ticks) {
  ArenaRaw raw;
  Arena &a = raw_arena(raw);
  load_arena(state, idx, a);
  const car::Controls c = decode_controls(controls + idx * kControlWidth);
  const uint8_t saved = remaining[idx];
  const int32_t rem = saved == 0 ? ticks : static_cast<int32_t>(saved);
  step_arena(a, c, shared, rem);
  store_arena(state, idx, a);
}

__global__ void __launch_bounds__(kMatchBlockSize, k1v0ColdBlocksPerSm)
    step_1v0_cold_kernel(ArenaSoa state, const float *controls,
                         const __grid_constant__ Shared shared,
                         int32_t *active_count, const int32_t *active,
                         const uint8_t *remaining, int32_t ticks) {
  const int32_t count = active_count[kColdCountSlot];
  const int32_t stride = gridDim.x * blockDim.x;
  for (int32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += stride) {
    cold_1v0_arena(state, controls, shared, active[i], remaining, ticks);
  }
  retire_cold_warp(active_count, stride / 32);
}
#endif

__global__ void export_1v0_kernel(const ArenaSoa state, float *out,
                                  int32_t count) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  ArenaRaw raw;
  Arena &a = raw_arena(raw);
  load_arena(state, i, a);
  export_state(a, out + i * kExportWidth);
}

} // namespace

cudaError_t launch_step_1v0(ArenaSoa state, const float *controls,
                            const Shared &shared, const StepScratch &scratch,
                            int32_t count, int32_t ticks, cudaStream_t stream) {
#ifndef RSC_RL_ONLY
  if (count <= 0)
    return cudaSuccess;
  const int32_t blocks = match_blocks_for(count);
  step_1v0_hot_kernel<<<blocks, kMatchBlockSize, 0, stream>>>(
      state, controls, shared, scratch.active_count, scratch.active,
      scratch.remaining, count, ticks);
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess)
    return err;
  const int32_t cold_blocks =
      capped_blocks(blocks, k1v0ColdBlocksPerSm, sm_count());
  step_1v0_cold_kernel<<<cold_blocks, kMatchBlockSize, 0, stream>>>(
      state, controls, shared, scratch.active_count, scratch.active,
      scratch.remaining, ticks);
  return cudaGetLastError();
#else
  return cudaErrorNotSupported;
#endif
}

cudaError_t launch_export_1v0(const ArenaSoa state, float *out, int32_t count,
                              cudaStream_t stream) {
  if (count <= 0)
    return cudaSuccess;
  export_1v0_kernel<<<match_blocks_for(count), kMatchBlockSize, 0, stream>>>(
      state, out, count);
  return cudaGetLastError();
}

cudaError_t launch_reset_match(SoaBuffer state, const uint8_t *mask,
                               const uint32_t *modes, uint32_t seed,
                               int32_t num_blue, int32_t num_cars,
                               int32_t count, cudaStream_t stream) {
  switch (match_bucket_cap(num_cars)) {
  case 2:
    return launch_match_reset_t<2>(state, mask, modes, seed, num_blue, num_cars,
                                   count, stream);
#ifndef RSC_RL_ONLY
  case 4:
    return launch_match_reset_t<4>(state, mask, modes, seed, num_blue, num_cars,
                                   count, stream);
  default:
    return launch_match_reset_t<6>(state, mask, modes, seed, num_blue, num_cars,
                                   count, stream);
#else
  default:
    return cudaErrorNotSupported;
#endif
  }
}

cudaError_t launch_set_state_match(SoaBuffer state, const float *ball_in,
                                   const float *cars_in,
                                   const int32_t *flags_in,
                                   const float *pads_in, const uint8_t *mask,
                                   int32_t num_cars, int32_t count,
                                   cudaStream_t stream) {
  switch (match_bucket_cap(num_cars)) {
  case 2:
    return launch_match_set_state_t<2>(state, ball_in, cars_in, flags_in,
                                       pads_in, mask, num_cars, count, stream);
#ifndef RSC_RL_ONLY
  case 4:
    return launch_match_set_state_t<4>(state, ball_in, cars_in, flags_in,
                                       pads_in, mask, num_cars, count, stream);
  default:
    return launch_match_set_state_t<6>(state, ball_in, cars_in, flags_in,
                                       pads_in, mask, num_cars, count, stream);
#else
  default:
    return cudaErrorNotSupported;
#endif
  }
}

cudaError_t launch_step_match(SoaBuffer state, const float *controls,
                              const Shared &shared, unsigned long long *stats,
                              const StepScratch &scratch, int32_t num_cars,
                              int32_t count, int32_t ticks, cudaStream_t stream,
                              float *obs_out, uint16_t *obs_out_f16) {
  switch (match_bucket_cap(num_cars)) {
#ifndef RSC_RL_ONLY
  case 2:
    return launch_match_step_t<2>(state, controls, shared, stats, scratch,
                                  num_cars, count, ticks, stream, obs_out,
                                  obs_out_f16);
  case 4:
    return launch_match_step_t<4>(state, controls, shared, stats, scratch,
                                  num_cars, count, ticks, stream, obs_out,
                                  obs_out_f16);
  default:
    return launch_match_step_t<6>(state, controls, shared, stats, scratch,
                                  num_cars, count, ticks, stream, obs_out,
                                  obs_out_f16);
#else
  default:
    return cudaErrorNotSupported;
#endif
  }
}

cudaError_t launch_export_match(const SoaBuffer state, int32_t num_cars,
                                float *ball_out, float *cars_out,
                                int32_t *flags_out, float *pads_out,
                                int32_t *events_out, int32_t count,
                                cudaStream_t stream) {
  switch (match_bucket_cap(num_cars)) {
  case 2:
    return launch_match_export_t<2>(state, num_cars, ball_out, cars_out,
                                    flags_out, pads_out, events_out, count,
                                    stream);
#ifndef RSC_RL_ONLY
  case 4:
    return launch_match_export_t<4>(state, num_cars, ball_out, cars_out,
                                    flags_out, pads_out, events_out, count,
                                    stream);
  default:
    return launch_match_export_t<6>(state, num_cars, ball_out, cars_out,
                                    flags_out, pads_out, events_out, count,
                                    stream);
#else
  default:
    return cudaErrorNotSupported;
#endif
  }
}

cudaError_t launch_export_obs(const SoaBuffer state, int32_t num_cars,
                              float *obs_out, int32_t count,
                              cudaStream_t stream) {
  switch (match_bucket_cap(num_cars)) {
  case 2:
    return launch_match_obs_t<2>(state, num_cars, obs_out, count, stream);
#ifndef RSC_RL_ONLY
  case 4:
    return launch_match_obs_t<4>(state, num_cars, obs_out, count, stream);
  default:
    return launch_match_obs_t<6>(state, num_cars, obs_out, count, stream);
#else
  default:
    return cudaErrorNotSupported;
#endif
  }
}

cudaError_t launch_reset_1v1(Arena1v1Soa state, const uint8_t *mask,
                             uint32_t seed, int32_t count,
                             cudaStream_t stream) {
  return launch_match_reset_t<2>(state, mask, nullptr, seed, 1, 2, count,
                                 stream);
}

cudaError_t launch_set_state_1v1(Arena1v1Soa state, const float *ball_in,
                                 const float *cars_in, const int32_t *flags_in,
                                 const float *pads_in, const uint8_t *mask,
                                 int32_t count, cudaStream_t stream) {
  return launch_match_set_state_t<2>(state, ball_in, cars_in, flags_in, pads_in,
                                     mask, 2, count, stream);
}

cudaError_t launch_step_1v1(Arena1v1Soa state, const float *controls,
                            const Shared &shared, unsigned long long *stats,
                            const StepScratch &scratch, int32_t count,
                            int32_t ticks, cudaStream_t stream) {
#ifndef RSC_RL_ONLY
  return launch_match_step_t<2>(state, controls, shared, stats, scratch, 2,
                                count, ticks, stream);
#else
  return cudaErrorNotSupported;
#endif
}

cudaError_t launch_export_1v1(const Arena1v1Soa state, float *ball_out,
                              float *cars_out, int32_t *flags_out,
                              float *pads_out, int32_t *events_out,
                              int32_t count, cudaStream_t stream) {
  return launch_match_export_t<2>(state, 2, ball_out, cars_out, flags_out,
                                  pads_out, events_out, count, stream);
}

} // namespace rsc::env
