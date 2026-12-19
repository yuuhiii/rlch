#pragma once

#include <cstddef>

#include "env_kernel.h"
#include "match_cold_warp.cuh"
#include "match_hot_subwarp.cuh"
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
      s.set_double_jumped((f & kFlagHasDoubleJumped) != 0);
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

template <int32_t C>
__device__ inline car::Controls load_car_control(const float *controls,
                                                 int32_t idx, int32_t stride,
                                                 int32_t k) {
  static_assert(kControlWidth == 8);
  const bool aligned = (reinterpret_cast<uintptr_t>(controls) & 15u) == 0u;
  const float *v =
      controls + (static_cast<size_t>(idx) * static_cast<size_t>(stride) + k) *
                     kControlWidth;
  return aligned ? decode_controls_vec(v) : decode_controls(v);
}

template <int32_t C>
__device__ inline int32_t
subwarp_run_hot_ticks(const SoaBuffer &state, int32_t idx, const Shared &shared,
                      car::HotCar &my_car, float &af_timer,
                      const car::Controls &my_ctrl, ball::BallState &ball,
                      HotArenaScalars &h, int32_t &my_pickup, int32_t num_cars,
                      int32_t ticks, int32_t sub_lane, int32_t sub_base,
                      unsigned sub_mask, HotProbe &bail_reason) {
  int32_t done = 0;
  bail_reason = kHotFree;
  for (; done < ticks; ++done) {
    if (done > 0) {
      bool wf = true;
      const HotProbe p = subwarp_hot_classify_ext<C>(
          my_car, false, ball, shared, num_cars, sub_lane, sub_base, sub_mask,
          wf);
      if (p != kHotFree) {
        bail_reason = p;
        break;
      }
    }
    if (sub_lane == 0) {
      soa_pads_pre_tick<C>(state, idx, h.active_bits);
      h.rng_state = xorshift32(h.rng_state);
    }
    const float pre_boost = my_car.boost;
    if (sub_lane < num_cars) {
      Vec3 wn{};
      if (done == 0 && my_car.world_contact) {
        wn = load_soa_vec3_at(state, idx,
                              soa_car_base<C>(sub_lane) +
                                  offsetof(car::State, world_normal));
      }
      hot_car_tick_fast(my_car, my_ctrl, shared, wn, af_timer);
    }
    if (sub_lane == 0)
      hot_ball_tick(ball, h.goal, shared);
    const uint64_t llo =
        __shfl_sync(sub_mask, static_cast<uint32_t>(h.locked_bits), sub_base);
    const uint64_t lhi = __shfl_sync(
        sub_mask, static_cast<uint32_t>(h.locked_bits >> 32), sub_base);
    const uint64_t my_mask =
        sub_lane < num_cars
            ? soa_pads_check_car_active<C>(state, idx, my_car, shared, sub_lane,
                                           llo | (lhi << 32))
            : 0u;
    const uint32_t mlo = static_cast<uint32_t>(my_mask);
    const uint32_t mhi = static_cast<uint32_t>(my_mask >> 32);
    const uint32_t lock_nz =
        __shfl_sync(sub_mask, h.locked_bits != 0u ? 1u : 0u, sub_base);
    if (__any_sync(sub_mask, (mlo | mhi) != 0u) || lock_nz != 0u) {
      HotArenaScalars h_tmp = h;
      subwarp_pads_post_tick<C>(state, idx, my_car.boost, my_mask, h_tmp,
                                num_cars, sub_lane, sub_base, sub_mask);
      h = h_tmp;
    }
    if (sub_lane < num_cars && my_car.boost > pre_boost)
      ++my_pickup;
    if (sub_lane == 0)
      ++h.tick;
  }
  return done;
}

template <int32_t C, int32_t HotBlocks>
__global__ void __launch_bounds__(kHotSubwarpBlockSize, HotBlocks)
    step_match_hot_kernel(SoaBuffer state, const float *controls,
                          const __grid_constant__ Shared shared,
                          unsigned long long *stats, int32_t *active_count,
                          int32_t *active, int32_t *wall_active,
                          uint8_t *remaining, int32_t stride, int32_t count,
                          int32_t ticks, float *obs_out,
                          uint16_t *obs_out_f16) {
  static_assert(alignof(car::HotCar) <= 4);
  static_assert((kHotSubwarpBlockSize & 31) == 0);
  __shared__ uint32_t smem_cars[kHotSubwarpBlockSize][kHotCarStrideWords];
  constexpr int32_t L = kHotLanes<C>;
  const int32_t tid = blockIdx.x * kHotSubwarpBlockSize + threadIdx.x;
  const int32_t env_idx = tid / L;
  const int32_t lane = threadIdx.x & 31;
  const int32_t sub_lane = lane & (L - 1);
  const int32_t sub_base = lane & ~(L - 1);
  const unsigned sub_mask = ((1u << L) - 1u) << sub_base;
  const bool valid = env_idx < count;
  bool need_wall = false;
  bool need_cold = false;
  if (valid) {
    uint32_t mode0 = sub_lane == 0 ? load_arena_mode<C>(state, env_idx) : 0u;
    const uint32_t mode = __shfl_sync(sub_mask, mode0, sub_base);
    const int32_t num_blue = mode_num_blue(mode);
    const int32_t num_cars = mode_num_cars(mode);
    ball::BallState ball{};
    car::HotCar &my_car = *reinterpret_cast<car::HotCar *>(smem_cars[threadIdx.x]);
    bool wf = true;
    const HotProbe probe =
        ticks <= 255 ? subwarp_probe_classify_hot<C>(state, env_idx, shared,
                                                     num_cars, sub_lane,
                                                     sub_base, sub_mask, ball,
                                                     my_car, wf)
                     : kHotCold;
    if (probe != kHotFree) {
      if (sub_lane == 0) {
        need_wall = (probe == kHotWall);
        need_cold = (probe == kHotCold);
        remaining[env_idx] = encode_remaining(ticks);
      }
    } else {
      car::Controls my_ctrl{};
      uint32_t load_conds = 0u;
      float af_timer = 0.f;
      if (sub_lane < num_cars) {
        load_conds =
            load_soa_hot_car<C>(state, env_idx, sub_lane, my_car, af_timer);
        my_ctrl = load_car_control<C>(controls, env_idx, stride, sub_lane);
      }
      HotArenaScalars h;
      if (sub_lane == 0)
        h = load_hot_arena<C>(state, env_idx);
      int32_t my_pickup = 0;
      HotProbe bail = kHotFree;
      const int32_t done = subwarp_run_hot_ticks<C>(
          state, env_idx, shared, my_car, af_timer, my_ctrl, ball, h, my_pickup,
          num_cars, ticks, sub_lane, sub_base, sub_mask, bail);
      if (done > 0) {
        const uint32_t store_conds =
            sub_lane < num_cars ? (load_conds | hot_cond_bits(my_car)) : 0u;
        subwarp_commit_state_hot<C>(state, env_idx, num_cars, ball, my_car,
                                    af_timer, store_conds, done, h, my_pickup,
                                    sub_lane);
      }
      if (done == ticks) {
        subwarp_accumulate_stats<C>(h.goal, my_pickup, num_blue, num_cars,
                                    sub_lane, stats);
        if (obs_out != nullptr || obs_out_f16 != nullptr) {
          subwarp_write_obs<C>(state, env_idx, stride, num_cars, ball, my_car,
                               h.active_bits, sub_lane, sub_base, sub_mask,
                               obs_out, obs_out_f16);
        }
      } else if (sub_lane == 0) {
        need_wall = (bail == kHotWall);
        need_cold = (bail == kHotCold);
        remaining[env_idx] = encode_remaining(ticks - done);
      }
    }
  }
  compact_push(need_wall, env_idx, active_count + kWallCountSlot, wall_active);
  compact_push(need_cold, env_idx, active_count + kColdCountSlot, active);
}

constexpr int32_t kWallBlocksPerSm = 8;

template <int32_t C>
__device__ inline int32_t subwarp_run_wall_ticks(
    const SoaBuffer &state, int32_t idx, const Shared &shared,
    car::State &my_car, const car::Controls &my_ctrl, ball::BallState &ball,
    HotArenaScalars &h, int32_t &my_pickup, int32_t num_cars, int32_t rem,
    int32_t sub_lane, int32_t sub_base, unsigned sub_mask) {
  int32_t done = 0;
  for (; done < rem; ++done) {
    bool car_world_free = true;
    const HotProbe p =
        subwarp_hot_classify<C>(my_car, ball, shared, num_cars, sub_lane,
                                sub_base, sub_mask, car_world_free);
    if (p == kHotCold)
      break;
    if (sub_lane == 0) {
      soa_pads_pre_tick<C>(state, idx, h.active_bits);
      h.rng_state = xorshift32(h.rng_state);
    }
    const float pre_boost = my_car.boost;
    if (sub_lane < num_cars) {
      car::Forces f;
      car::pre_tick(my_car, my_ctrl, shared.cfg, shared.arena, kDt, f, nullptr,
                    nullptr, -1, 0);
      if (car_world_free)
        car::integrate_free(my_car, shared.cfg, f, kDt);
      else
        step_car_world_slow(my_car, f, shared, kDt);
    }
    if (sub_lane == 0)
      hot_ball_tick(ball, h.goal, shared);
    const uint64_t llo =
        __shfl_sync(sub_mask, static_cast<uint32_t>(h.locked_bits), sub_base);
    const uint64_t lhi = __shfl_sync(
        sub_mask, static_cast<uint32_t>(h.locked_bits >> 32), sub_base);
    const uint64_t my_mask =
        sub_lane < num_cars ? soa_pads_check_car<C>(state, idx, my_car, shared,
                                                    sub_lane, llo | (lhi << 32))
                            : 0u;
    const uint32_t mlo = static_cast<uint32_t>(my_mask);
    const uint32_t mhi = static_cast<uint32_t>(my_mask >> 32);
    const uint32_t lock_nz =
        __shfl_sync(sub_mask, h.locked_bits != 0u ? 1u : 0u, sub_base);
    if (__any_sync(sub_mask, (mlo | mhi) != 0u) || lock_nz != 0u) {
      HotArenaScalars h_tmp = h;
      subwarp_pads_post_tick<C>(state, idx, my_car.boost, my_mask, h_tmp,
                                num_cars, sub_lane, sub_base, sub_mask);
      h = h_tmp;
    }
    if (sub_lane < num_cars && my_car.boost > pre_boost)
      ++my_pickup;
    if (sub_lane == 0)
      ++h.tick;
  }
  return done;
}

template <int32_t C>
__global__ void __launch_bounds__(kWallSubwarpBlockSize, kWallBlocksPerSm)
    step_match_wall_kernel(SoaBuffer state, const float *controls,
                           const __grid_constant__ Shared shared,
                           unsigned long long *stats, int32_t *active_count,
                           const int32_t *wall_active, int32_t *active,
                           uint8_t *remaining, int32_t stride, int32_t ticks,
                           float *obs_out, uint16_t *obs_out_f16) {
  static_assert(alignof(car::State) <= 4);
  static_assert((kWallSubwarpBlockSize & 31) == 0);
  __shared__ uint32_t smem_cars[kWallSubwarpBlockSize][kWallCarStrideWords];
  constexpr int32_t L = kHotLanes<C>;
  constexpr int32_t kEnvsPerWarp = 32 / L;
  const int32_t wall_count = active_count[kWallCountSlot];
  const int32_t total_warps = gridDim.x;
  const int32_t total_batches = (wall_count + kEnvsPerWarp - 1) / kEnvsPerWarp;
  const int32_t lane = threadIdx.x & 31;
  const int32_t sub_lane = lane & (L - 1);
  const int32_t sub_base = lane & ~(L - 1);
  const unsigned sub_mask = ((1u << L) - 1u) << sub_base;
  const int32_t env_in_warp = lane / L;
  car::State &my_car = *reinterpret_cast<car::State *>(smem_cars[lane]);
  for (int32_t batch = blockIdx.x; batch < total_batches;
       batch += total_warps) {
    const int32_t slot = batch * kEnvsPerWarp + env_in_warp;
    const bool valid = slot < wall_count;
    const int32_t env_idx = valid ? wall_active[slot] : 0;
    bool need_cold = false;
    if (valid) {
      uint32_t mode0 = sub_lane == 0 ? load_arena_mode<C>(state, env_idx) : 0u;
      const uint32_t mode = __shfl_sync(sub_mask, mode0, sub_base);
      const int32_t num_blue = mode_num_blue(mode);
      const int32_t num_cars = mode_num_cars(mode);
      int32_t rem0 = 0;
      if (sub_lane == 0) {
        const uint8_t saved = remaining[env_idx];
        rem0 = saved == 0 ? ticks : static_cast<int32_t>(saved);
      }
      const int32_t rem = __shfl_sync(sub_mask, rem0, sub_base);
      ball::BallState ball{};
      if (sub_lane == 0)
        ball = load_soa_ball<C>(state, env_idx);
      car::Controls my_ctrl{};
      uint32_t load_conds = 0u;
      int32_t my_pickup = 0;
      if (sub_lane < num_cars) {
        load_soa_car_probe<C>(state, env_idx, sub_lane, my_car);
        load_conds = load_soa_car_hot<C>(state, env_idx, sub_lane, my_car);
        my_ctrl = load_car_control<C>(controls, env_idx, stride, sub_lane);
        if (rem < ticks) {
          my_pickup = static_cast<int32_t>(
              load_soa_u32_at(state, env_idx,
                              offsetof(ArenaMatch<C>, pickup) +
                                  static_cast<size_t>(sub_lane) * 4));
        }
      }
      HotArenaScalars h;
      if (sub_lane == 0) {
        h = load_hot_arena<C>(state, env_idx);
        if (rem < ticks) {
          h.goal = static_cast<int32_t>(
              load_soa_u32_at(state, env_idx, offsetof(ArenaMatch<C>, goal)));
        }
      }
      const int32_t done = subwarp_run_wall_ticks<C>(
          state, env_idx, shared, my_car, my_ctrl, ball, h, my_pickup, num_cars,
          rem, sub_lane, sub_base, sub_mask);
      if (done > 0) {
        const uint32_t store_conds =
            sub_lane < num_cars ? (load_conds | hot_cond_bits(my_car)) : 0u;
        subwarp_commit_state<C>(state, env_idx, num_cars, ball, my_car,
                                store_conds, h, my_pickup, sub_lane);
      }
      if (done == rem) {
        subwarp_accumulate_stats<C>(h.goal, my_pickup, num_blue, num_cars,
                                    sub_lane, stats);
        if (obs_out != nullptr || obs_out_f16 != nullptr) {
          subwarp_write_obs<C>(state, env_idx, stride, num_cars, ball, my_car,
                               h.active_bits, sub_lane, sub_base, sub_mask,
                               obs_out, obs_out_f16);
        }
      } else if (sub_lane == 0) {
        need_cold = true;
        remaining[env_idx] = encode_remaining(rem - done);
      }
    }
    compact_push(need_cold, env_idx, active_count + kColdCountSlot, active);
  }
  retire_cold_warp(active_count, total_warps, kWallCountSlot, kWallRetiredSlot);
}

template <int32_t C>
__device__ inline void
cold_match_write_obs(const ArenaMatch<C> &a, int32_t idx, int32_t stride,
                     int32_t num_cars, float *obs_out, uint16_t *obs_out_f16) {
  const size_t row = static_cast<size_t>(idx) * match_obs_width(stride);
  write_obs_ball_any(a.ball, obs_out, obs_out_f16, row);
  size_t off = row + kExport1v1BallWidth;
  for (int32_t k = 0; k < stride; ++k) {
    if (k < num_cars)
      write_obs_car_any(a.cars[k], obs_out, obs_out_f16, off);
    else
      zero_obs_car_any(obs_out, obs_out_f16, off);
    off += kExportObsCarWidth;
  }
  for (int32_t p = 0; p < pads::kNumPads; ++p)
    write_obs_scalar(obs_out, obs_out_f16, off + p, a.pads.cooldown[p]);
}

template <int32_t C>
__device__ inline void
cold_match_arena(SoaBuffer state, const float *controls, const Shared &shared,
                 unsigned long long *stats, int32_t idx,
                 const uint8_t *remaining, int32_t stride, int32_t ticks,
                 float *obs_out, uint16_t *obs_out_f16) {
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
  if (obs_out != nullptr || obs_out_f16 != nullptr)
    cold_match_write_obs<C>(a, idx, stride, num_cars, obs_out, obs_out_f16);
  accumulate_match_stats<C>(a, num_blue, num_cars, stats);
}

template <int32_t C>
__global__ void __launch_bounds__(kMatchBlockSize, kColdBlocksPerSm)
    step_match_cold_kernel(SoaBuffer state, const float *controls,
                           const __grid_constant__ Shared shared,
                           unsigned long long *stats, int32_t *active_count,
                           const int32_t *active, const uint8_t *remaining,
                           int32_t stride, int32_t ticks, float *obs_out,
                           uint16_t *obs_out_f16) {
  const int32_t count = active_count[kColdCountSlot];
  const int32_t threads = gridDim.x * blockDim.x;
  for (int32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += threads) {
    cold_match_arena<C>(state, controls, shared, stats, active[i], remaining,
                        stride, ticks, obs_out, obs_out_f16);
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
  constexpr size_t kActOff =
      offsetof(ArenaMatch<C>, pads) + offsetof(pads::PadState, active_bits);
  const uint64_t active = load_soa_u64_at(state, i, kActOff);
  const size_t pads_off =
      offsetof(ArenaMatch<C>, pads) + offsetof(pads::PadState, cooldown);
  for (int32_t p = 0; p < pads::kNumPads; ++p) {
    dst[p] =
        ((active >> p) & 1ull) != 0ull
            ? 0.f
            : load_soa_f32(state, i, pads_off + static_cast<size_t>(p) * 4);
  }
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
                                cudaStream_t stream, float *obs_out,
                                uint16_t *obs_out_f16) {
  if (count <= 0)
    return cudaSuccess;
  constexpr int32_t L = kHotLanes<C>;
  const int32_t hot_blocks =
      (count * L + kHotSubwarpBlockSize - 1) / kHotSubwarpBlockSize;
  constexpr int32_t kHotBlocks = 4;
  static bool carveout_set = false;
  if (!carveout_set) {
    cudaFuncSetAttribute(step_match_hot_kernel<C, kHotBlocks>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(step_match_wall_kernel<C>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(step_match_cold_warp_kernel<C>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    carveout_set = true;
  }
  step_match_hot_kernel<C, kHotBlocks>
      <<<hot_blocks, kHotSubwarpBlockSize, 0, stream>>>(
          state, controls, shared, stats, scratch.active_count, scratch.active,
          scratch.wall_active, scratch.remaining, num_cars, count, ticks,
          obs_out, obs_out_f16);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess)
    return err;
  const int32_t sms = sm_count();
  const int32_t wall_work =
      (count * L + kWallSubwarpBlockSize - 1) / kWallSubwarpBlockSize;
  const int32_t wall_blocks = capped_blocks(wall_work, kWallBlocksPerSm, sms);
  step_match_wall_kernel<C><<<wall_blocks, kWallSubwarpBlockSize, 0, stream>>>(
      state, controls, shared, stats, scratch.active_count, scratch.wall_active,
      scratch.active, scratch.remaining, num_cars, ticks, obs_out, obs_out_f16);
  err = cudaGetLastError();
  if (err != cudaSuccess)
    return err;
  if (count <= effective_warp_cold_max_count<C>()) {
    constexpr int32_t W = kColdWarpsPerBlock<C>;
    const int32_t cold_blocks =
        capped_blocks((count + W - 1) / W, kColdWarpBlocksPerSm<C>, sms);
    step_match_cold_warp_kernel<C><<<cold_blocks, W * 32, 0, stream>>>(
        state, controls, shared, stats, scratch.active_count, scratch.active,
        scratch.remaining, num_cars, ticks, obs_out, obs_out_f16);
  } else {
    const int32_t blocks = match_blocks_for(count);
    const int32_t cold_blocks = capped_blocks(blocks, kColdBlocksPerSm, sms);
    step_match_cold_kernel<C><<<cold_blocks, kMatchBlockSize, 0, stream>>>(
        state, controls, shared, stats, scratch.active_count, scratch.active,
        scratch.remaining, num_cars, ticks, obs_out, obs_out_f16);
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
