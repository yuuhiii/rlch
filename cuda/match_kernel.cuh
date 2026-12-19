#pragma once

#include <cstddef>

#include "env_kernel.h"
#include "match_cold_warp.cuh"
#include "rsc/env_step.h"

namespace rsc::env {

constexpr int32_t kMatchBlockSize = 64;
constexpr int32_t kColdBlocksPerSm = 8;
constexpr int32_t kMatchExportBlockSize = 128;
constexpr int32_t kObsWarpsPerBlock = 2;
constexpr int32_t kObsBlockSize = kObsWarpsPerBlock * 32;

__device__ inline float load_soa_f32(const SoaBuffer &state, int32_t idx,
                                     size_t byte_off) {
  const size_t word_off = byte_off >> 2;
  const uint32_t w =
      state.words[word_off * static_cast<size_t>(state.capacity) + idx];
  return __uint_as_float(w);
}

__device__ inline void copy_soa_vec3_scaled(const SoaBuffer &state, int32_t idx,
                                            size_t byte_off, float scale,
                                            float *out) {
  out[0] = load_soa_f32(state, idx, byte_off) * scale;
  out[1] = load_soa_f32(state, idx, byte_off + 4) * scale;
  out[2] = load_soa_f32(state, idx, byte_off + 8) * scale;
}

struct SoaWordLoader {
  const SoaBuffer &state;
  int32_t idx;

  RSC_HD uint32_t word(size_t byte_off) const {
    return state
        .words[(byte_off >> 2) * static_cast<size_t>(state.capacity) + idx];
  }
};

__device__ inline car::Controls decode_controls_vec(const float *v) {
  const float4 lo = *reinterpret_cast<const float4 *>(v);
  const float4 hi = *reinterpret_cast<const float4 *>(v + 4);
  car::Controls c;
  c.throttle = lo.x;
  c.steer = lo.y;
  c.pitch = lo.z;
  c.yaw = lo.w;
  c.roll = hi.x;
  c.jump = hi.y > 0.5f;
  c.boost = hi.z > 0.5f;
  c.handbrake = hi.w > 0.5f;
  return c;
}

template <int32_t C>
__device__ inline uint32_t load_arena_mode(const SoaBuffer &state,
                                           int32_t idx) {
  constexpr size_t kModeWord = offsetof(ArenaMatch<C>, mode) >> 2;
  return state.words[kModeWord * static_cast<size_t>(state.capacity) + idx];
}

template <int32_t C>
__device__ inline void load_match_controls(const float *controls, int32_t idx,
                                           int32_t stride, int32_t num_cars,
                                           car::Controls (&out)[C]) {
  static_assert(kControlWidth == 8);
  const bool aligned = (reinterpret_cast<uintptr_t>(controls) & 15u) == 0u;
  const float *base = controls + static_cast<size_t>(idx) *
                                     static_cast<size_t>(stride) *
                                     kControlWidth;
  for (int32_t k = 0; k < num_cars; ++k) {
    const float *v = base + k * kControlWidth;
    out[k] = aligned ? decode_controls_vec(v) : decode_controls(v);
  }
}

__device__ inline void compact_push(bool need, int32_t idx,
                                    int32_t *active_count, int32_t *active) {
  static_assert((kMatchBlockSize & 31) == 0);
  const unsigned cold_mask = __ballot_sync(0xffffffffu, need);
  if (cold_mask == 0u)
    return;
  const int32_t leader = __ffs(static_cast<int32_t>(cold_mask)) - 1;
  const int32_t total = __popc(cold_mask);
  int32_t base = 0;
  if (static_cast<int32_t>(threadIdx.x & 31) == leader) {
    base = atomicAdd(active_count, total);
  }
  base = __shfl_sync(0xffffffffu, base, leader);
  if (need) {
    const unsigned lane = static_cast<unsigned>(threadIdx.x & 31);
    const unsigned prefix = cold_mask & ((1u << lane) - 1u);
    active[base + __popc(prefix)] = idx;
  }
}

__device__ inline uint8_t encode_remaining(int32_t left) {
  return left > 255 ? 0 : static_cast<uint8_t>(left);
}

template <int32_t C>
__device__ inline void
accumulate_match_stats(const ArenaMatch<C> &a, int32_t num_blue,
                       int32_t num_cars, unsigned long long *stats) {
  if (stats == nullptr)
    return;
  if (a.goal > 0)
    atomicAdd(stats + kStatGoalsBlue, 1ull);
  if (a.goal < 0)
    atomicAdd(stats + kStatGoalsOrange, 1ull);
  for (int32_t k = 0; k < num_cars; ++k) {
    const int32_t off = k < num_blue ? 0 : 1;
    if (a.touch[k] != 0)
      atomicAdd(stats + kStatTouchesBlue + off,
                static_cast<unsigned long long>(a.touch[k]));
    if (a.bump[k] != 0)
      atomicAdd(stats + kStatBumpsBlue + off,
                static_cast<unsigned long long>(a.bump[k]));
    if (a.demo[k] != 0)
      atomicAdd(stats + kStatDemosBlue + off,
                static_cast<unsigned long long>(a.demo[k]));
    if (a.pickup[k] != 0)
      atomicAdd(stats + kStatPickupsBlue + off,
                static_cast<unsigned long long>(a.pickup[k]));
  }
}

template <int32_t C>
__global__ void reset_match_kernel(SoaBuffer state, const uint8_t *mask,
                                   const uint32_t *modes, uint32_t seed,
                                   int32_t num_blue, int32_t num_cars,
                                   int32_t count) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  if (mask != nullptr && mask[i] == 0)
    return;
  if (modes != nullptr) {
    num_blue = mode_num_blue(modes[i]);
    num_cars = mode_num_cars(modes[i]);
  }
  const uint32_t mixed = seed ^ (static_cast<uint32_t>(i + 1) * 0x9e3779b9u);
  ArenaMatch<C> a;
  reset_match_kickoff<C>(a, mixed, num_blue, num_cars);
  store_soa(state, i, a);
}

template <int32_t C>
__global__ void
set_state_match_kernel(SoaBuffer state, const float *ball_in,
                       const float *cars_in, const int32_t *flags_in,
                       const float *pads_in, const uint8_t *mask,
                       int32_t stride, int32_t count) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  if (mask != nullptr && mask[i] == 0)
    return;
  ArenaMatchRaw<C> raw;
  ArenaMatch<C> &a = raw_match<C>(raw);
  load_soa(state, i, a);
  const int32_t num_cars = mode_num_cars(a.mode);
  const float *b = ball_in + i * kExport1v1BallWidth;
  a.ball =
      ball::from_uu({b[0], b[1], b[2]}, {b[3], b[4], b[5]}, {b[6], b[7], b[8]});
  for (int32_t k = 0; k < num_cars; ++k) {
    const float *ci = cars_in + (i * stride + k) * kExport1v1CarWidth;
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
      const int32_t f = flags_in[i * stride + k];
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
  if (pads_in != nullptr)
    pads::set_cooldowns(a.pads, pads_in + i * pads::kNumPads);
  clear_match_events<C>(a, num_cars);
  store_soa(state, i, a);
}

template <int32_t C, int32_t HotBlocks>
__global__ void __launch_bounds__(kMatchBlockSize, HotBlocks)
    step_match_hot_kernel(SoaBuffer state, const float *controls,
                          const __grid_constant__ Shared shared,
                          unsigned long long *stats, int32_t *active_count,
                          int32_t *active, uint8_t *remaining, int32_t stride,
                          int32_t count, int32_t ticks) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const bool valid = (i < count);
  bool need_cold = false;
  if (valid) {
    const uint32_t mode = load_arena_mode<C>(state, i);
    const int32_t num_blue = mode_num_blue(mode);
    const int32_t num_cars = mode_num_cars(mode);
    const SoaWordLoader loader{state, i};
    const bool eligible =
        ticks <= 255 && hot_probe_eligible_match<C>(loader, shared, num_cars);
    if (!eligible) {
      need_cold = true;
      remaining[i] = encode_remaining(ticks);
    } else {
      ArenaMatchRaw<C> raw;
      ArenaMatch<C> &a = raw_match<C>(raw);
      load_soa(state, i, a);
      car::Controls ctrls[C];
      load_match_controls<C>(controls, i, stride, num_cars, ctrls);
      const int32_t done =
          step_match_hot_progress<C>(a, ctrls, shared, ticks, num_cars, true);
      need_cold = (done < ticks);
      if (done == ticks) {
        store_soa(state, i, a);
        accumulate_match_stats<C>(a, num_blue, num_cars, stats);
      } else {
        if (done > 0)
          store_soa(state, i, a);
        remaining[i] = encode_remaining(ticks - done);
      }
    }
  }
  compact_push(need_cold, i, active_count, active);
}

template <int32_t C>
__device__ inline void
cold_match_arena(SoaBuffer state, const float *controls, const Shared &shared,
                 unsigned long long *stats, int32_t idx,
                 const uint8_t *remaining, int32_t stride, int32_t ticks) {
  ArenaMatchRaw<C> raw;
  ArenaMatch<C> &a = raw_match<C>(raw);
  load_soa(state, idx, a);
  const int32_t num_blue = mode_num_blue(a.mode);
  const int32_t num_cars = mode_num_cars(a.mode);
  car::Controls ctrls[C];
  load_match_controls<C>(controls, idx, stride, num_cars, ctrls);
  const uint8_t saved = remaining[idx];
  const int32_t rem = saved == 0 ? ticks : static_cast<int32_t>(saved);
  if (rem == ticks)
    clear_match_events<C>(a, num_cars);
  step_match_ticks<C>(a, ctrls, shared, rem, num_blue, num_cars);
  store_soa(state, idx, a);
  accumulate_match_stats<C>(a, num_blue, num_cars, stats);
}

template <int32_t C>
__global__ void __launch_bounds__(kMatchBlockSize, kColdBlocksPerSm)
    step_match_cold_kernel(SoaBuffer state, const float *controls,
                           const __grid_constant__ Shared shared,
                           unsigned long long *stats, int32_t *active_count,
                           const int32_t *active, const uint8_t *remaining,
                           int32_t stride, int32_t ticks) {
  const int32_t count = active_count[kColdCountSlot];
  const int32_t threads = gridDim.x * blockDim.x;
  for (int32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += threads) {
    cold_match_arena<C>(state, controls, shared, stats, active[i], remaining,
                        stride, ticks);
  }
  retire_cold_warp(active_count, threads / 32);
}

template <int32_t C>
__global__ void export_match_kernel(const SoaBuffer state, int32_t stride,
                                    float *ball_out, float *cars_out,
                                    int32_t *flags_out, float *pads_out,
                                    int32_t *events_out, int32_t count) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  ArenaMatchRaw<C> raw;
  ArenaMatch<C> &a = raw_match<C>(raw);
  load_soa(state, i, a);
  export_match_padded<C>(a, stride, ball_out + i * kExport1v1BallWidth,
                         cars_out + i * stride * kExport1v1CarWidth,
                         flags_out + i * stride, pads_out + i * pads::kNumPads,
                         events_out + i * match_event_width(stride));
}

template <int32_t C>
__device__ inline void fill_obs_ball(const SoaBuffer &state, int32_t i,
                                     float *dst) {
  const size_t ball_off = offsetof(ArenaMatch<C>, ball);
  copy_soa_vec3_scaled(state, i, ball_off + offsetof(ball::BallState, pos),
                       kBtToUu, dst);
  copy_soa_vec3_scaled(state, i, ball_off + offsetof(ball::BallState, vel),
                       kBtToUu, dst + 3);
  copy_soa_vec3_scaled(state, i, ball_off + offsetof(ball::BallState, ang_vel),
                       1.f, dst + 6);
}

template <int32_t C>
__device__ inline void fill_obs_car(const SoaBuffer &state, int32_t i,
                                    int32_t k, float *dst) {
  static_assert(sizeof(Vec3) == 12);
  static_assert(sizeof(car::Mat3) == 36);
  const size_t car_off = offsetof(ArenaMatch<C>, cars) +
                         static_cast<size_t>(k) * sizeof(car::State);
  copy_soa_vec3_scaled(state, i, car_off + offsetof(car::State, pos), kBtToUu,
                       dst);
  copy_soa_vec3_scaled(state, i, car_off + offsetof(car::State, vel), kBtToUu,
                       dst + 3);
  copy_soa_vec3_scaled(state, i, car_off + offsetof(car::State, ang_vel), 1.f,
                       dst + 6);
  const size_t basis_off = car_off + offsetof(car::State, basis);
  for (int32_t j = 0; j < 9; ++j)
    dst[9 + j] = load_soa_f32(state, i, basis_off + static_cast<size_t>(j) * 4);
  dst[18] = load_soa_f32(state, i, car_off + offsetof(car::State, boost));
}

__device__ inline void zero_obs_car(float *dst) {
  for (int32_t j = 0; j < kExportObsCarWidth; ++j)
    dst[j] = 0.f;
}

template <int32_t C>
__device__ inline void fill_obs_pads(const SoaBuffer &state, int32_t i,
                                     float *dst) {
  const size_t pads_off =
      offsetof(ArenaMatch<C>, pads) + offsetof(pads::PadState, cooldown);
  for (int32_t p = 0; p < pads::kNumPads; ++p)
    dst[p] = load_soa_f32(state, i, pads_off + static_cast<size_t>(p) * 4);
}

template <int32_t C>
__global__ void __launch_bounds__(kObsBlockSize)
    export_obs_kernel(const SoaBuffer state, int32_t stride, float *obs_out,
                      int32_t count) {
  const int32_t i = blockIdx.x * kObsBlockSize + threadIdx.x;
  if (i >= count)
    return;
  const int32_t num_cars = mode_num_cars(load_arena_mode<C>(state, i));
  float *dst = obs_out + static_cast<size_t>(i) * match_obs_width(stride);
  fill_obs_ball<C>(state, i, dst);
  dst += kExport1v1BallWidth;
  for (int32_t k = 0; k < stride; ++k) {
    if (k < num_cars)
      fill_obs_car<C>(state, i, k, dst);
    else
      zero_obs_car(dst);
    dst += kExportObsCarWidth;
  }
  fill_obs_pads<C>(state, i, dst);
}

template <int32_t SegWidth>
__device__ inline void flush_obs_segment(const float *rows, float *out,
                                         int32_t width, int32_t n_rows,
                                         int32_t lane) {
  __syncwarp();
  for (int32_t t = lane; t < n_rows * SegWidth; t += 32) {
    const int32_t r = t / SegWidth;
    out[static_cast<size_t>(r) * width + (t - r * SegWidth)] = rows[t];
  }
  __syncwarp();
}

template <int32_t C>
__global__ void __launch_bounds__(kObsBlockSize)
    export_obs_staged_kernel(const SoaBuffer state, int32_t stride,
                             float *obs_out, int32_t count) {
  static_assert(pads::kNumPads >= kExportObsCarWidth &&
                pads::kNumPads >= kExport1v1BallWidth);
  __shared__ float tile[kObsWarpsPerBlock][32 * pads::kNumPads];
  const int32_t lane = threadIdx.x & 31;
  const int32_t first = blockIdx.x * kObsBlockSize + (threadIdx.x & ~31);
  const int32_t n_rows = min(count - first, 32);
  if (n_rows <= 0)
    return;
  const int32_t i = first + lane;
  const bool live = lane < n_rows;
  const int32_t num_cars =
      live ? mode_num_cars(load_arena_mode<C>(state, i)) : 0;
  const int32_t width = match_obs_width(stride);
  float *rows = tile[threadIdx.x >> 5];
  float *out = obs_out + static_cast<size_t>(first) * width;
  if (live)
    fill_obs_ball<C>(state, i, rows + lane * kExport1v1BallWidth);
  flush_obs_segment<kExport1v1BallWidth>(rows, out, width, n_rows, lane);
  out += kExport1v1BallWidth;
  for (int32_t k = 0; k < stride; ++k) {
    if (k < num_cars)
      fill_obs_car<C>(state, i, k, rows + lane * kExportObsCarWidth);
    else if (live)
      zero_obs_car(rows + lane * kExportObsCarWidth);
    flush_obs_segment<kExportObsCarWidth>(rows, out, width, n_rows, lane);
    out += kExportObsCarWidth;
  }
  if (live)
    fill_obs_pads<C>(state, i, rows + lane * pads::kNumPads);
  flush_obs_segment<pads::kNumPads>(rows, out, width, n_rows, lane);
}

inline int32_t match_blocks_for(int32_t count) {
  return (count + kMatchBlockSize - 1) / kMatchBlockSize;
}

inline int32_t match_obs_blocks_for(int32_t count) {
  return (count + kObsBlockSize - 1) / kObsBlockSize;
}

inline int32_t match_export_blocks_for(int32_t count) {
  return (count + kMatchExportBlockSize - 1) / kMatchExportBlockSize;
}

template <int32_t C>
cudaError_t launch_match_reset_t(SoaBuffer state, const uint8_t *mask,
                                 const uint32_t *modes, uint32_t seed,
                                 int32_t num_blue, int32_t num_cars,
                                 int32_t count, cudaStream_t stream) {
  if (count <= 0)
    return cudaSuccess;
  reset_match_kernel<C>
      <<<match_export_blocks_for(count), kMatchExportBlockSize, 0, stream>>>(
          state, mask, modes, seed, num_blue, num_cars, count);
  return cudaGetLastError();
}

template <int32_t C>
cudaError_t
launch_match_set_state_t(SoaBuffer state, const float *ball_in,
                         const float *cars_in, const int32_t *flags_in,
                         const float *pads_in, const uint8_t *mask,
                         int32_t num_cars, int32_t count, cudaStream_t stream) {
  if (count <= 0)
    return cudaSuccess;
  set_state_match_kernel<C>
      <<<match_export_blocks_for(count), kMatchExportBlockSize, 0, stream>>>(
          state, ball_in, cars_in, flags_in, pads_in, mask, num_cars, count);
  return cudaGetLastError();
}

template <int32_t C>
cudaError_t launch_match_step_t(SoaBuffer state, const float *controls,
                                const Shared &shared, unsigned long long *stats,
                                const StepScratch &scratch, int32_t num_cars,
                                int32_t count, int32_t ticks,
                                cudaStream_t stream) {
  if (count <= 0)
    return cudaSuccess;
  const int32_t blocks = match_blocks_for(count);
  constexpr int32_t kHotBlocks = C <= 2 ? 10 : 8;
  step_match_hot_kernel<C, kHotBlocks><<<blocks, kMatchBlockSize, 0, stream>>>(
      state, controls, shared, stats, scratch.active_count, scratch.active,
      scratch.remaining, num_cars, count, ticks);
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess)
    return err;
  const int32_t sms = sm_count();
  if (count <= warp_cold_max_count()) {
    constexpr int32_t W = kColdWarpsPerBlock<C>;
    const int32_t cold_blocks =
        capped_blocks((count + W - 1) / W, kColdWarpBlocksPerSm<C>, sms);
    step_match_cold_warp_kernel<C><<<cold_blocks, W * 32, 0, stream>>>(
        state, controls, shared, stats, scratch.active_count, scratch.active,
        scratch.remaining, num_cars, ticks);
  } else {
    const int32_t cold_blocks = capped_blocks(blocks, kColdBlocksPerSm, sms);
    step_match_cold_kernel<C><<<cold_blocks, kMatchBlockSize, 0, stream>>>(
        state, controls, shared, stats, scratch.active_count, scratch.active,
        scratch.remaining, num_cars, ticks);
  }
  return cudaGetLastError();
}

template <int32_t C>
cudaError_t
launch_match_export_t(const SoaBuffer state, int32_t num_cars, float *ball_out,
                      float *cars_out, int32_t *flags_out, float *pads_out,
                      int32_t *events_out, int32_t count, cudaStream_t stream) {
  if (count <= 0)
    return cudaSuccess;
  export_match_kernel<C>
      <<<match_export_blocks_for(count), kMatchExportBlockSize, 0, stream>>>(
          state, num_cars, ball_out, cars_out, flags_out, pads_out, events_out,
          count);
  return cudaGetLastError();
}

template <int32_t C>
cudaError_t launch_match_obs_t(const SoaBuffer state, int32_t num_cars,
                               float *obs_out, int32_t count,
                               cudaStream_t stream) {
  if (count <= 0)
    return cudaSuccess;
  const int32_t blocks = match_obs_blocks_for(count);
  if (obs_staged()) {
    export_obs_staged_kernel<C>
        <<<blocks, kObsBlockSize, 0, stream>>>(state, num_cars, obs_out, count);
  } else {
    export_obs_kernel<C>
        <<<blocks, kObsBlockSize, 0, stream>>>(state, num_cars, obs_out, count);
  }
  return cudaGetLastError();
}

} // namespace rsc::env
