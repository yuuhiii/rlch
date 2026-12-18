#include "env_kernel.h"
#include "rsc/env_step.h"

namespace rsc::env {

namespace {

constexpr int32_t kBlockSize = 64;
constexpr int32_t kFusedMaxCount = 4096;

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

__device__ inline void accumulate_stats(const Arena1v1 &a,
                                        unsigned long long *stats) {
  if (stats == nullptr)
    return;
  if (a.goal > 0)
    atomicAdd(stats + kStatGoalsBlue, 1ull);
  if (a.goal < 0)
    atomicAdd(stats + kStatGoalsOrange, 1ull);
  if (a.touch[0] != 0)
    atomicAdd(stats + kStatTouchesBlue,
              static_cast<unsigned long long>(a.touch[0]));
  if (a.touch[1] != 0)
    atomicAdd(stats + kStatTouchesOrange,
              static_cast<unsigned long long>(a.touch[1]));
  if (a.bump[0] != 0)
    atomicAdd(stats + kStatBumpsBlue,
              static_cast<unsigned long long>(a.bump[0]));
  if (a.bump[1] != 0)
    atomicAdd(stats + kStatBumpsOrange,
              static_cast<unsigned long long>(a.bump[1]));
  if (a.demo[0] != 0)
    atomicAdd(stats + kStatDemosBlue,
              static_cast<unsigned long long>(a.demo[0]));
  if (a.demo[1] != 0)
    atomicAdd(stats + kStatDemosOrange,
              static_cast<unsigned long long>(a.demo[1]));
  if (a.pickup[0] != 0)
    atomicAdd(stats + kStatPickupsBlue,
              static_cast<unsigned long long>(a.pickup[0]));
  if (a.pickup[1] != 0)
    atomicAdd(stats + kStatPickupsOrange,
              static_cast<unsigned long long>(a.pickup[1]));
}

__global__ void __launch_bounds__(kBlockSize, 8)
    step_1v0_fused_kernel(ArenaSoa state, const float *controls,
                          const __grid_constant__ Shared shared, int32_t count,
                          int32_t ticks) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  ArenaRaw raw;
  Arena &a = raw_arena(raw);
  load_arena(state, i, a);
  const car::Controls c = decode_controls(controls + i * kControlWidth);
  const int32_t done = step_1v0_hot_progress(a, c, shared, ticks);
  if (done < ticks)
    step_arena(a, c, shared, ticks - done);
  store_arena(state, i, a);
}

__global__ void __launch_bounds__(kBlockSize, 10)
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

__global__ void __launch_bounds__(kBlockSize, 8)
    step_1v0_cold_kernel(ArenaSoa state, const float *controls,
                         const __grid_constant__ Shared shared,
                         const int32_t *active_count, const int32_t *active,
                         const uint8_t *remaining, int32_t ticks) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= *active_count)
    return;
  const int32_t idx = active[i];
  ArenaRaw raw;
  Arena &a = raw_arena(raw);
  load_arena(state, idx, a);
  const car::Controls c = decode_controls(controls + idx * kControlWidth);
  const uint8_t saved = remaining[idx];
  const int32_t rem = saved == 0 ? ticks : static_cast<int32_t>(saved);
  step_arena(a, c, shared, rem);
  store_arena(state, idx, a);
}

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

__global__ void reset_1v1_kernel(Arena1v1Soa state, const uint8_t *mask,
                                 uint32_t seed, int32_t count) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  if (mask != nullptr && mask[i] == 0)
    return;
  const uint32_t mixed = seed ^ (static_cast<uint32_t>(i + 1) * 0x9e3779b9u);
  Arena1v1 a;
  reset_1v1_kickoff(a, mixed);
  store_arena1v1(state, i, a);
}

__global__ void set_state_1v1_kernel(Arena1v1Soa state, const float *ball_in,
                                     const float *cars_in,
                                     const int32_t *flags_in,
                                     const float *pads_in, const uint8_t *mask,
                                     int32_t count) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  if (mask != nullptr && mask[i] == 0)
    return;
  Arena1v1Raw raw;
  Arena1v1 &a = raw_arena(raw);
  load_arena1v1(state, i, a);
  const float *b = ball_in + i * kExport1v1BallWidth;
  a.ball =
      ball::from_uu({b[0], b[1], b[2]}, {b[3], b[4], b[5]}, {b[6], b[7], b[8]});
  for (int32_t k = 0; k < 2; ++k) {
    const float *ci = cars_in + (i * 2 + k) * kExport1v1CarWidth;
    car::State s;
    s.pos = Vec3{ci[0], ci[1], ci[2]} * kUuToBt;
    s.vel = Vec3{ci[3], ci[4], ci[5]} * kUuToBt;
    s.ang_vel = Vec3{ci[6], ci[7], ci[8]};
    s.basis = {{ci[9], ci[10], ci[11]},
               {ci[12], ci[13], ci[14]},
               {ci[15], ci[16], ci[17]}};
    s.boost = ci[18];
    s.demo_respawn_timer = ci[19];
    if (flags_in != nullptr) {
      const int32_t f = flags_in[i * 2 + k];
      s.is_on_ground = (f & kFlagOnGround) != 0;
      s.has_jumped = (f & kFlagHasJumped) != 0;
      s.has_double_jumped = (f & kFlagHasDoubleJumped) != 0;
      s.has_flipped = (f & kFlagHasFlipped) != 0;
      s.is_flipping = (f & kFlagIsFlipping) != 0;
      s.is_jumping = (f & kFlagIsJumping) != 0;
      s.is_supersonic = (f & kFlagIsSupersonic) != 0;
      s.is_demoed = (f & kFlagIsDemoed) != 0;
      s.world_contact = (f & kFlagWorldContact) != 0;
    } else {
      s.is_supersonic =
          length2(s.vel) >= (2200.f * kUuToBt) * (2200.f * kUuToBt);
    }
    a.cars[k] = s;
  }
  if (pads_in != nullptr) {
    const float *p = pads_in + i * pads::kNumPads;
    for (int32_t j = 0; j < pads::kNumPads; ++j) {
      a.pads.cooldown[j] = p[j];
      a.pads.prev_locked[j] = 0;
    }
  }
  clear_1v1_events(a);
  store_arena1v1(state, i, a);
}

__global__ void __launch_bounds__(kBlockSize, 8)
    step_1v1_fused_kernel(Arena1v1Soa state, const float *controls,
                          const __grid_constant__ Shared shared,
                          unsigned long long *stats, int32_t count,
                          int32_t ticks) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  Arena1v1Raw raw;
  Arena1v1 &a = raw_arena(raw);
  load_arena1v1(state, i, a);
  const float *base = controls + i * (2 * kControlWidth);
  const car::Controls ctrls[2] = {decode_controls(base),
                                  decode_controls(base + kControlWidth)};
  const int32_t done = step_1v1_hot_progress(a, ctrls, shared, ticks);
  if (done < ticks)
    step_1v1_ticks(a, ctrls, shared, ticks - done);
  store_arena1v1(state, i, a);
  accumulate_stats(a, stats);
}

__global__ void __launch_bounds__(kBlockSize, 10)
    step_1v1_hot_kernel(Arena1v1Soa state, const float *controls,
                        const __grid_constant__ Shared shared,
                        unsigned long long *stats, int32_t *active_count,
                        int32_t *active, uint8_t *remaining, int32_t count,
                        int32_t ticks) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  Arena1v1Raw raw;
  Arena1v1 &a = raw_arena(raw);
  load_arena1v1(state, i, a);
  const float *base = controls + i * (2 * kControlWidth);
  const car::Controls ctrls[2] = {decode_controls(base),
                                  decode_controls(base + kControlWidth)};
  const int32_t done = step_1v1_hot_progress(a, ctrls, shared, ticks);
  const bool need_cold = (done < ticks);
  if (done == ticks) {
    store_arena1v1(state, i, a);
    accumulate_stats(a, stats);
  } else {
    if (done > 0)
      store_arena1v1(state, i, a);
    remaining[i] = encode_remaining(ticks - done);
  }
  compact_push(need_cold, i, active_count, active);
}

__global__ void __launch_bounds__(kBlockSize, 8)
    step_1v1_cold_kernel(Arena1v1Soa state, const float *controls,
                         const __grid_constant__ Shared shared,
                         unsigned long long *stats, const int32_t *active_count,
                         const int32_t *active, const uint8_t *remaining,
                         int32_t ticks) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= *active_count)
    return;
  const int32_t idx = active[i];
  Arena1v1Raw raw;
  Arena1v1 &a = raw_arena(raw);
  load_arena1v1(state, idx, a);
  const float *base = controls + idx * (2 * kControlWidth);
  const car::Controls ctrls[2] = {decode_controls(base),
                                  decode_controls(base + kControlWidth)};
  const uint8_t saved = remaining[idx];
  const int32_t rem = saved == 0 ? ticks : static_cast<int32_t>(saved);
  if (rem == ticks)
    clear_1v1_events(a);
  step_1v1_ticks(a, ctrls, shared, rem);
  store_arena1v1(state, idx, a);
  accumulate_stats(a, stats);
}

__global__ void export_1v1_kernel(Arena1v1Soa state, float *ball_out,
                                  float *cars_out, int32_t *flags_out,
                                  float *pads_out, int32_t *events_out,
                                  int32_t count) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  Arena1v1Raw raw;
  Arena1v1 &a = raw_arena(raw);
  load_arena1v1(state, i, a);
  export_1v1_state(a, ball_out + i * kExport1v1BallWidth,
                   cars_out + i * 2 * kExport1v1CarWidth, flags_out + i * 2,
                   pads_out + i * pads::kNumPads,
                   events_out + i * kExport1v1EventWidth);
}

int32_t blocks_for(int32_t count) {
  return (count + kBlockSize - 1) / kBlockSize;
}

} // namespace

cudaError_t launch_step_1v0(ArenaSoa state, const float *controls,
                            const Shared &shared, const StepScratch &scratch,
                            int32_t count, int32_t ticks, cudaStream_t stream) {
  if (count <= 0)
    return cudaSuccess;
  const int32_t blocks = blocks_for(count);
  if (count <= kFusedMaxCount) {
    step_1v0_fused_kernel<<<blocks, kBlockSize, 0, stream>>>(
        state, controls, shared, count, ticks);
    return cudaGetLastError();
  }
  cudaError_t err =
      cudaMemsetAsync(scratch.active_count, 0, sizeof(int32_t), stream);
  if (err != cudaSuccess)
    return err;
  step_1v0_hot_kernel<<<blocks, kBlockSize, 0, stream>>>(
      state, controls, shared, scratch.active_count, scratch.active,
      scratch.remaining, count, ticks);
  err = cudaGetLastError();
  if (err != cudaSuccess)
    return err;
  step_1v0_cold_kernel<<<blocks, kBlockSize, 0, stream>>>(
      state, controls, shared, scratch.active_count, scratch.active,
      scratch.remaining, ticks);
  return cudaGetLastError();
}

cudaError_t launch_export_1v0(const ArenaSoa state, float *out, int32_t count,
                              cudaStream_t stream) {
  if (count <= 0)
    return cudaSuccess;
  export_1v0_kernel<<<blocks_for(count), kBlockSize, 0, stream>>>(state, out,
                                                                  count);
  return cudaGetLastError();
}

cudaError_t launch_reset_1v1(Arena1v1Soa state, const uint8_t *mask,
                             uint32_t seed, int32_t count,
                             cudaStream_t stream) {
  if (count <= 0)
    return cudaSuccess;
  reset_1v1_kernel<<<blocks_for(count), kBlockSize, 0, stream>>>(state, mask,
                                                                 seed, count);
  return cudaGetLastError();
}

cudaError_t launch_set_state_1v1(Arena1v1Soa state, const float *ball_in,
                                 const float *cars_in, const int32_t *flags_in,
                                 const float *pads_in, const uint8_t *mask,
                                 int32_t count, cudaStream_t stream) {
  if (count <= 0)
    return cudaSuccess;
  set_state_1v1_kernel<<<blocks_for(count), kBlockSize, 0, stream>>>(
      state, ball_in, cars_in, flags_in, pads_in, mask, count);
  return cudaGetLastError();
}

cudaError_t launch_step_1v1(Arena1v1Soa state, const float *controls,
                            const Shared &shared, unsigned long long *stats,
                            const StepScratch &scratch, int32_t count,
                            int32_t ticks, cudaStream_t stream) {
  if (count <= 0)
    return cudaSuccess;
  const int32_t blocks = blocks_for(count);
  if (count <= kFusedMaxCount) {
    step_1v1_fused_kernel<<<blocks, kBlockSize, 0, stream>>>(
        state, controls, shared, stats, count, ticks);
    return cudaGetLastError();
  }
  cudaError_t err =
      cudaMemsetAsync(scratch.active_count, 0, sizeof(int32_t), stream);
  if (err != cudaSuccess)
    return err;
  step_1v1_hot_kernel<<<blocks, kBlockSize, 0, stream>>>(
      state, controls, shared, stats, scratch.active_count, scratch.active,
      scratch.remaining, count, ticks);
  err = cudaGetLastError();
  if (err != cudaSuccess)
    return err;
  step_1v1_cold_kernel<<<blocks, kBlockSize, 0, stream>>>(
      state, controls, shared, stats, scratch.active_count, scratch.active,
      scratch.remaining, ticks);
  return cudaGetLastError();
}

cudaError_t launch_export_1v1(const Arena1v1Soa state, float *ball_out,
                              float *cars_out, int32_t *flags_out,
                              float *pads_out, int32_t *events_out,
                              int32_t count, cudaStream_t stream) {
  if (count <= 0)
    return cudaSuccess;
  export_1v1_kernel<<<blocks_for(count), kBlockSize, 0, stream>>>(
      state, ball_out, cars_out, flags_out, pads_out, events_out, count);
  return cudaGetLastError();
}

} // namespace rsc::env
