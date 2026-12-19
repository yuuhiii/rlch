#pragma once

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

#include "env_kernel.h"
#include "rsc/env_step.h"
#include "rsc/hot_soa.h"

namespace rsc::env {

template <int32_t C>
constexpr int32_t kHotLanes = C <= 2 ? 2 : (C <= 4 ? 4 : 8);

constexpr int32_t kHotSubwarpBlockSize = 128;
constexpr int32_t kWallSubwarpBlockSize = 32;
constexpr int32_t kHotCarStrideWords = kStructWords<car::HotCar> | 1;
constexpr int32_t kWallCarStrideWords = kStructWords<car::State> | 1;

__device__ inline Vec3 shfl_vec3(unsigned mask, Vec3 v, int32_t src_lane) {
  return {__shfl_sync(mask, v.x, src_lane), __shfl_sync(mask, v.y, src_lane),
          __shfl_sync(mask, v.z, src_lane)};
}

__device__ inline void write_obs_scalar(float *f32_out, uint16_t *f16_out,
                                        size_t off, float v) {
  if (f32_out != nullptr)
    f32_out[off] = v;
  if (f16_out != nullptr)
    f16_out[off] = __half_as_ushort(__float2half(v));
}

__device__ inline void write_obs_ball_any(const ball::BallState &b,
                                          float *f32_out, uint16_t *f16_out,
                                          size_t base) {
  const Vec3 bp = b.pos * kBtToUu;
  const Vec3 bv = b.vel * kBtToUu;
  write_obs_scalar(f32_out, f16_out, base + 0, bp.x);
  write_obs_scalar(f32_out, f16_out, base + 1, bp.y);
  write_obs_scalar(f32_out, f16_out, base + 2, bp.z);
  write_obs_scalar(f32_out, f16_out, base + 3, bv.x);
  write_obs_scalar(f32_out, f16_out, base + 4, bv.y);
  write_obs_scalar(f32_out, f16_out, base + 5, bv.z);
  write_obs_scalar(f32_out, f16_out, base + 6, b.ang_vel.x);
  write_obs_scalar(f32_out, f16_out, base + 7, b.ang_vel.y);
  write_obs_scalar(f32_out, f16_out, base + 8, b.ang_vel.z);
}

template <class Car>
__device__ inline void write_obs_car_any(const Car &c, float *f32_out,
                                         uint16_t *f16_out, size_t base) {
  const Vec3 cp = c.pos * kBtToUu;
  const Vec3 cv = c.vel * kBtToUu;
  write_obs_scalar(f32_out, f16_out, base + 0, cp.x);
  write_obs_scalar(f32_out, f16_out, base + 1, cp.y);
  write_obs_scalar(f32_out, f16_out, base + 2, cp.z);
  write_obs_scalar(f32_out, f16_out, base + 3, cv.x);
  write_obs_scalar(f32_out, f16_out, base + 4, cv.y);
  write_obs_scalar(f32_out, f16_out, base + 5, cv.z);
  write_obs_scalar(f32_out, f16_out, base + 6, c.ang_vel.x);
  write_obs_scalar(f32_out, f16_out, base + 7, c.ang_vel.y);
  write_obs_scalar(f32_out, f16_out, base + 8, c.ang_vel.z);
  write_obs_scalar(f32_out, f16_out, base + 9, c.basis.c0.x);
  write_obs_scalar(f32_out, f16_out, base + 10, c.basis.c0.y);
  write_obs_scalar(f32_out, f16_out, base + 11, c.basis.c0.z);
  write_obs_scalar(f32_out, f16_out, base + 12, c.basis.c1.x);
  write_obs_scalar(f32_out, f16_out, base + 13, c.basis.c1.y);
  write_obs_scalar(f32_out, f16_out, base + 14, c.basis.c1.z);
  write_obs_scalar(f32_out, f16_out, base + 15, c.basis.c2.x);
  write_obs_scalar(f32_out, f16_out, base + 16, c.basis.c2.y);
  write_obs_scalar(f32_out, f16_out, base + 17, c.basis.c2.z);
  write_obs_scalar(f32_out, f16_out, base + 18, c.boost);
}

__device__ inline void zero_obs_car_any(float *f32_out, uint16_t *f16_out,
                                        size_t base) {
  for (int32_t j = 0; j < kExportObsCarWidth; ++j)
    write_obs_scalar(f32_out, f16_out, base + j, 0.f);
}

enum HotProbe : int32_t {
  kHotFree = 0,
  kHotWall = 1,
  kHotCold = 2,
};

template <int32_t C, class Car>
__device__ inline HotProbe
subwarp_hot_classify_ext(const Car &my_car, bool my_demoed,
                         const ball::BallState &ball, const Shared &sh,
                         int32_t num_cars, int32_t sub_lane, int32_t sub_base,
                         unsigned sub_mask, bool &car_world_free) {
  const Vec3 ball_pos = shfl_vec3(sub_mask, ball.pos, sub_base);
  const car::BoxDims dims = car::box_dims(sh.cfg);
  const float ball_reach = ball::kRadius + dims.margin + length(dims.core) +
                           ball::breaking_threshold() + 0.4f;
  Vec3 lo{};
  Vec3 hi{};
  bool ok = true;
  if (sub_lane < num_cars) {
    ball::BallState bpos;
    bpos.pos = ball_pos;
    ok = hot_car_decoupled_ext(my_car, my_demoed, bpos, ball_reach, sh.cfg, lo,
                               hi);
  }
  if (sub_lane == 0 && ok)
    ok = hot_ball_free(ball, sh);
  if (!__all_sync(sub_mask, ok))
    return kHotCold;
  const Vec3 pad = {0.4f, 0.4f, 0.4f};
  bool pair_ok = true;
  for (int32_t j = 0; j < num_cars; ++j) {
    const Vec3 olo = shfl_vec3(sub_mask, lo, sub_base + j);
    const Vec3 ohi = shfl_vec3(sub_mask, hi, sub_base + j);
    if (sub_lane < j && sub_lane < num_cars) {
      if (boxes_overlap(lo - pad, hi + pad, olo - pad, ohi + pad))
        pair_ok = false;
    }
  }
  if (!__all_sync(sub_mask, pair_ok))
    return kHotCold;
  car_world_free =
      sub_lane < num_cars ? car_world_free_with_aabb(my_car, lo, hi, sh) : true;
  return __all_sync(sub_mask, car_world_free) ? kHotFree : kHotWall;
}

template <int32_t C>
__device__ inline HotProbe
subwarp_hot_classify(const car::State &my_car, const ball::BallState &ball,
                     const Shared &sh, int32_t num_cars, int32_t sub_lane,
                     int32_t sub_base, unsigned sub_mask,
                     bool &car_world_free) {
  return subwarp_hot_classify_ext<C>(my_car, my_car.is_demoed, ball, sh,
                                     num_cars, sub_lane, sub_base, sub_mask,
                                     car_world_free);
}

template <int32_t C>
__device__ inline HotProbe
subwarp_probe_classify_hot(const SoaBuffer &state, int32_t idx,
                           const Shared &sh, int32_t num_cars, int32_t sub_lane,
                           int32_t sub_base, unsigned sub_mask,
                           ball::BallState &ball_out, car::HotCar &car_out,
                           bool &car_world_free) {
  bool demoed = false;
  if (sub_lane == 0)
    ball_out = load_soa_ball<C>(state, idx);
  if (sub_lane < num_cars)
    load_soa_hot_car_probe<C>(state, idx, sub_lane, car_out, demoed);
  return subwarp_hot_classify_ext<C>(car_out, demoed, ball_out, sh, num_cars,
                                     sub_lane, sub_base, sub_mask,
                                     car_world_free);
}

template <int32_t C>
__device__ __noinline__ void
subwarp_pads_post_tick(const SoaBuffer &state, int32_t idx, float &my_boost,
                       uint64_t my_mask, HotArenaScalars &h, int32_t num_cars,
                       int32_t sub_lane, int32_t sub_base, unsigned sub_mask) {
  const uint32_t lo = static_cast<uint32_t>(my_mask);
  const uint32_t hi = static_cast<uint32_t>(my_mask >> 32);
  uint64_t masks[C] = {};
  for (int32_t c = 0; c < num_cars; ++c) {
    const uint64_t clo = __shfl_sync(sub_mask, lo, sub_base + c);
    const uint64_t chi = __shfl_sync(sub_mask, hi, sub_base + c);
    masks[c] = clo | (chi << 32);
  }
  float add_boost[C] = {};
  if (sub_lane == 0)
    soa_pads_resolve<C>(state, idx, masks, num_cars, h, add_boost);
  float my_add = 0.f;
  for (int32_t c = 0; c < num_cars; ++c) {
    const float v = __shfl_sync(sub_mask, add_boost[c], sub_base);
    my_add = sub_lane == c ? v : my_add;
  }
  if (sub_lane < num_cars && my_add > 0.f) {
    const float sum = my_boost + my_add;
    my_boost = sum < pads::kBoostMax ? sum : pads::kBoostMax;
  }
}

template <int32_t C, class Car>
__device__ __noinline__ void
subwarp_write_obs(const SoaBuffer &state, int32_t idx, int32_t stride,
                  int32_t num_cars, ball::BallState ball, const Car &my_car,
                  uint64_t active_bits, int32_t sub_lane, int32_t sub_base,
                  unsigned sub_mask, float *obs_out, uint16_t *obs_out_f16) {
  constexpr int32_t L = kHotLanes<C>;
  const size_t row = static_cast<size_t>(idx) * match_obs_width(stride);
  if (sub_lane == 0)
    write_obs_ball_any(ball, obs_out, obs_out_f16, row);
  if (sub_lane < stride) {
    const size_t car_base = row + kExport1v1BallWidth +
                            static_cast<size_t>(sub_lane) * kExportObsCarWidth;
    if (sub_lane < num_cars)
      write_obs_car_any(my_car, obs_out, obs_out_f16, car_base);
    else
      zero_obs_car_any(obs_out, obs_out_f16, car_base);
  }
  const uint32_t a_lo =
      __shfl_sync(sub_mask, static_cast<uint32_t>(active_bits), sub_base);
  const uint32_t a_hi =
      __shfl_sync(sub_mask, static_cast<uint32_t>(active_bits >> 32), sub_base);
  const uint64_t act =
      static_cast<uint64_t>(a_lo) | (static_cast<uint64_t>(a_hi) << 32);
  constexpr size_t kCdOff =
      offsetof(ArenaMatch<C>, pads) + offsetof(pads::PadState, cooldown);
  const size_t pads_base = row + kExport1v1BallWidth +
                           static_cast<size_t>(stride) * kExportObsCarWidth;
  for (int32_t p = sub_lane; p < pads::kNumPads; p += L) {
    const float cd =
        ((act >> p) & 1ull) != 0ull
            ? 0.f
            : load_soa_f32_at(state, idx, kCdOff + static_cast<size_t>(p) * 4);
    write_obs_scalar(obs_out, obs_out_f16, pads_base + p, cd);
  }
}

template <int32_t C>
__device__ inline void
subwarp_commit_state(const SoaBuffer &state, int32_t idx, int32_t num_cars,
                     const ball::BallState &ball, const car::State &my_car,
                     uint32_t conds, const HotArenaScalars &h,
                     int32_t my_pickup, int32_t sub_lane) {
  if (sub_lane < num_cars)
    store_hot_car<C>(state, idx, sub_lane, my_car, conds, my_pickup);
  if (sub_lane == 0)
    store_hot_arena<C>(state, idx, ball, h);
}

template <int32_t C>
__device__ inline void
subwarp_commit_state_hot(const SoaBuffer &state, int32_t idx, int32_t num_cars,
                         const ball::BallState &ball, const car::HotCar &my_car,
                         float af_timer, uint32_t conds, int32_t done,
                         const HotArenaScalars &h, int32_t my_pickup,
                         int32_t sub_lane) {
  if (sub_lane < num_cars) {
    store_hot_car_fast<C>(state, idx, sub_lane, my_car, af_timer, conds, done,
                          my_pickup);
  }
  if (sub_lane == 0)
    store_hot_arena<C>(state, idx, ball, h);
}

template <int32_t C>
__device__ inline void
subwarp_accumulate_stats(int32_t goal, int32_t my_pickup, int32_t num_blue,
                         int32_t num_cars, int32_t sub_lane,
                         unsigned long long *stats) {
  if (stats == nullptr)
    return;
  if (sub_lane == 0) {
    if (goal > 0)
      atomicAdd(stats + kStatGoalsBlue, 1ull);
    if (goal < 0)
      atomicAdd(stats + kStatGoalsOrange, 1ull);
  }
  if (sub_lane < num_cars && my_pickup != 0) {
    const int32_t off = sub_lane < num_blue ? 0 : 1;
    atomicAdd(stats + kStatPickupsBlue + off,
              static_cast<unsigned long long>(my_pickup));
  }
}

} // namespace rsc::env
