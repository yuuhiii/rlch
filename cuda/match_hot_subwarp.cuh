#pragma once

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

#include "env_kernel.h"
#include "rsc/env_step.h"

namespace rsc::env {

template <int32_t C>
constexpr int32_t kHotLanes = C <= 2 ? 2 : (C <= 4 ? 4 : 8);

constexpr int32_t kHotSubwarpBlockSize = 64;

__device__ inline float load_soa_f32_at(const SoaBuffer &state, int32_t idx,
                                        size_t byte_off) {
  const size_t word_off = byte_off >> 2;
  const uint32_t w =
      state.words[word_off * static_cast<size_t>(state.capacity) + idx];
  return __uint_as_float(w);
}

__device__ inline void store_soa_f32_at(const SoaBuffer &state, int32_t idx,
                                        size_t byte_off, float v) {
  const size_t word_off = byte_off >> 2;
  state.words[word_off * static_cast<size_t>(state.capacity) + idx] =
      __float_as_uint(v);
}

__device__ inline uint32_t load_soa_u32_at(const SoaBuffer &state, int32_t idx,
                                           size_t byte_off) {
  const size_t word_off = byte_off >> 2;
  return state.words[word_off * static_cast<size_t>(state.capacity) + idx];
}

__device__ inline void store_soa_u32_at(const SoaBuffer &state, int32_t idx,
                                        size_t byte_off, uint32_t v) {
  const size_t word_off = byte_off >> 2;
  state.words[word_off * static_cast<size_t>(state.capacity) + idx] = v;
}

__device__ inline Vec3 load_soa_vec3_at(const SoaBuffer &state, int32_t idx,
                                        size_t byte_off) {
  return {load_soa_f32_at(state, idx, byte_off),
          load_soa_f32_at(state, idx, byte_off + 4),
          load_soa_f32_at(state, idx, byte_off + 8)};
}

__device__ inline void store_soa_vec3_at(const SoaBuffer &state, int32_t idx,
                                         size_t byte_off, Vec3 v) {
  store_soa_f32_at(state, idx, byte_off, v.x);
  store_soa_f32_at(state, idx, byte_off + 4, v.y);
  store_soa_f32_at(state, idx, byte_off + 8, v.z);
}

__device__ inline uint64_t load_soa_u64_at(const SoaBuffer &state, int32_t idx,
                                           size_t byte_off) {
  const uint32_t lo = load_soa_u32_at(state, idx, byte_off);
  const uint32_t hi = load_soa_u32_at(state, idx, byte_off + 4);
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

__device__ inline void store_soa_u64_at(const SoaBuffer &state, int32_t idx,
                                        size_t byte_off, uint64_t v) {
  store_soa_u32_at(state, idx, byte_off, static_cast<uint32_t>(v));
  store_soa_u32_at(state, idx, byte_off + 4, static_cast<uint32_t>(v >> 32));
}

__device__ inline uint8_t load_soa_u8_at(const SoaBuffer &state, int32_t idx,
                                         size_t byte_off) {
  const uint32_t w = load_soa_u32_at(state, idx, byte_off & ~size_t{3});
  const uint32_t shift = static_cast<uint32_t>(byte_off & 3u) * 8u;
  return static_cast<uint8_t>((w >> shift) & 0xFFu);
}

__device__ inline void store_soa_u8_at(const SoaBuffer &state, int32_t idx,
                                       size_t byte_off, uint8_t v) {
  const size_t word_off = byte_off >> 2;
  const size_t slot = word_off * static_cast<size_t>(state.capacity) + idx;
  const uint32_t shift = static_cast<uint32_t>(byte_off & 3u) * 8u;
  uint32_t w = state.words[slot];
  w = (w & ~(0xFFu << shift)) | (static_cast<uint32_t>(v) << shift);
  state.words[slot] = w;
}

__device__ inline void sync_car_wheel_dups(car::State &c) {
  c.wheels[1].steer_angle = c.wheels[0].steer_angle;
  c.wheels[2].steer_angle = 0.f;
  c.wheels[3].steer_angle = 0.f;
  const float eng = c.wheels[0].engine_force;
  const float brk = c.wheels[0].brake;
  for (int32_t i = 1; i < 4; ++i) {
    c.wheels[i].engine_force = eng;
    c.wheels[i].brake = brk;
  }
}

template <int32_t C>
__device__ inline void load_soa_car_hot(const SoaBuffer &state, int32_t idx,
                                        int32_t k, car::State &out) {
  static_assert(offsetof(car::State, is_on_ground) == 72);
  static_assert(offsetof(car::State, world_contact) == 81);
  const size_t base = offsetof(ArenaMatch<C>, cars) +
                      static_cast<size_t>(k) * sizeof(car::State);
  out.vel = load_soa_vec3_at(state, idx, base + offsetof(car::State, vel));
  out.ang_vel =
      load_soa_vec3_at(state, idx, base + offsetof(car::State, ang_vel));
  const uint32_t f0 = load_soa_u32_at(state, idx, base + 72);
  const uint32_t f1 = load_soa_u32_at(state, idx, base + 76);
  const uint32_t f2 = load_soa_u32_at(state, idx, base + 80);
  out.is_on_ground = (f0 & 0xFFu) != 0u;
  out.has_jumped = ((f0 >> 8) & 0xFFu) != 0u;
  out.has_double_jumped = ((f0 >> 16) & 0xFFu) != 0u;
  out.has_flipped = ((f0 >> 24) & 0xFFu) != 0u;
  out.is_flipping = (f1 & 0xFFu) != 0u;
  out.is_jumping = ((f1 >> 8) & 0xFFu) != 0u;
  out.is_boosting = ((f1 >> 16) & 0xFFu) != 0u;
  out.is_supersonic = ((f1 >> 24) & 0xFFu) != 0u;
  out.is_auto_flipping = (f2 & 0xFFu) != 0u;
  out.world_contact = ((f2 >> 8) & 0xFFu) != 0u;
  if (out.world_contact) {
    out.world_normal =
        load_soa_vec3_at(state, idx, base + offsetof(car::State, world_normal));
  }
  if (out.is_auto_flipping) {
    out.auto_flip_timer = load_soa_f32_at(
        state, idx, base + offsetof(car::State, auto_flip_timer));
    out.auto_flip_torque_scale = load_soa_f32_at(
        state, idx, base + offsetof(car::State, auto_flip_torque_scale));
  }
  out.last_jump =
      load_soa_u8_at(state, idx, base + offsetof(car::State, last_jump)) != 0;
  if (out.is_flipping) {
    out.flip_rel_torque = load_soa_vec3_at(
        state, idx, base + offsetof(car::State, flip_rel_torque));
  }
  out.jump_time =
      load_soa_f32_at(state, idx, base + offsetof(car::State, jump_time));
  out.flip_time =
      load_soa_f32_at(state, idx, base + offsetof(car::State, flip_time));
  out.air_time =
      load_soa_f32_at(state, idx, base + offsetof(car::State, air_time));
  out.air_time_since_jump = load_soa_f32_at(
      state, idx, base + offsetof(car::State, air_time_since_jump));
  out.boost = load_soa_f32_at(state, idx, base + offsetof(car::State, boost));
  out.time_since_boosted = load_soa_f32_at(
      state, idx, base + offsetof(car::State, time_since_boosted));
  out.boosting_time =
      load_soa_f32_at(state, idx, base + offsetof(car::State, boosting_time));
  out.supersonic_time =
      load_soa_f32_at(state, idx, base + offsetof(car::State, supersonic_time));
  out.handbrake_val =
      load_soa_f32_at(state, idx, base + offsetof(car::State, handbrake_val));
  out.car_contact_cooldown = load_soa_f32_at(
      state, idx, base + offsetof(car::State, car_contact_cooldown));
  const size_t w0 = base + offsetof(car::State, wheels);
  out.wheels[0].steer_angle =
      load_soa_f32_at(state, idx, w0 + offsetof(car::Wheel, steer_angle));
  out.wheels[0].engine_force =
      load_soa_f32_at(state, idx, w0 + offsetof(car::Wheel, engine_force));
  out.wheels[0].brake =
      load_soa_f32_at(state, idx, w0 + offsetof(car::Wheel, brake));
  sync_car_wheel_dups(out);
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    const size_t wi = w0 + static_cast<size_t>(i) * sizeof(car::Wheel);
    out.wheels[i].lat_friction =
        load_soa_f32_at(state, idx, wi + offsetof(car::Wheel, lat_friction));
    out.wheels[i].long_friction =
        load_soa_f32_at(state, idx, wi + offsetof(car::Wheel, long_friction));
    out.wheels[i].extra_pushback =
        load_soa_f32_at(state, idx, wi + offsetof(car::Wheel, extra_pushback));
  }
}

template <int32_t C>
__device__ inline void
store_soa_car_hot(const SoaBuffer &state, int32_t idx, int32_t k,
                  const car::State &in, bool store_flip, bool store_auto_flip) {
  const size_t base = offsetof(ArenaMatch<C>, cars) +
                      static_cast<size_t>(k) * sizeof(car::State);
  store_soa_vec3_at(state, idx, base + offsetof(car::State, pos), in.pos);
  store_soa_vec3_at(state, idx, base + offsetof(car::State, vel), in.vel);
  store_soa_vec3_at(state, idx, base + offsetof(car::State, ang_vel),
                    in.ang_vel);
  const size_t boff = base + offsetof(car::State, basis);
  store_soa_vec3_at(state, idx, boff, in.basis.c0);
  store_soa_vec3_at(state, idx, boff + 12, in.basis.c1);
  store_soa_vec3_at(state, idx, boff + 24, in.basis.c2);
  const uint32_t f0 = static_cast<uint32_t>(in.is_on_ground) |
                      (static_cast<uint32_t>(in.has_jumped) << 8) |
                      (static_cast<uint32_t>(in.has_double_jumped) << 16) |
                      (static_cast<uint32_t>(in.has_flipped) << 24);
  const uint32_t f1 = static_cast<uint32_t>(in.is_flipping) |
                      (static_cast<uint32_t>(in.is_jumping) << 8) |
                      (static_cast<uint32_t>(in.is_boosting) << 16) |
                      (static_cast<uint32_t>(in.is_supersonic) << 24);
  const uint32_t f2 = static_cast<uint32_t>(in.is_auto_flipping) |
                      (static_cast<uint32_t>(in.world_contact) << 8);
  store_soa_u32_at(state, idx, base + 72, f0);
  store_soa_u32_at(state, idx, base + 76, f1);
  store_soa_u32_at(state, idx, base + 80, f2);
  if (store_auto_flip) {
    store_soa_f32_at(state, idx, base + offsetof(car::State, auto_flip_timer),
                     in.auto_flip_timer);
    store_soa_f32_at(state, idx,
                     base + offsetof(car::State, auto_flip_torque_scale),
                     in.auto_flip_torque_scale);
  }
  static_assert((offsetof(car::State, last_jump) & 3u) == 0u);
  static_assert(offsetof(car::State, flip_rel_torque) ==
                offsetof(car::State, last_jump) + 4);
  store_soa_u32_at(state, idx, base + offsetof(car::State, last_jump),
                   static_cast<uint32_t>(in.last_jump));
  if (store_flip) {
    store_soa_vec3_at(state, idx, base + offsetof(car::State, flip_rel_torque),
                      in.flip_rel_torque);
  }
  store_soa_f32_at(state, idx, base + offsetof(car::State, jump_time),
                   in.jump_time);
  store_soa_f32_at(state, idx, base + offsetof(car::State, flip_time),
                   in.flip_time);
  store_soa_f32_at(state, idx, base + offsetof(car::State, air_time),
                   in.air_time);
  store_soa_f32_at(state, idx, base + offsetof(car::State, air_time_since_jump),
                   in.air_time_since_jump);
  store_soa_f32_at(state, idx, base + offsetof(car::State, boost), in.boost);
  store_soa_f32_at(state, idx, base + offsetof(car::State, time_since_boosted),
                   in.time_since_boosted);
  store_soa_f32_at(state, idx, base + offsetof(car::State, boosting_time),
                   in.boosting_time);
  store_soa_f32_at(state, idx, base + offsetof(car::State, supersonic_time),
                   in.supersonic_time);
  store_soa_f32_at(state, idx, base + offsetof(car::State, handbrake_val),
                   in.handbrake_val);
  store_soa_f32_at(state, idx,
                   base + offsetof(car::State, car_contact_cooldown),
                   in.car_contact_cooldown);
  const size_t w0 = base + offsetof(car::State, wheels);
  store_soa_f32_at(state, idx, w0 + offsetof(car::Wheel, steer_angle),
                   in.wheels[0].steer_angle);
  store_soa_f32_at(state, idx, w0 + offsetof(car::Wheel, engine_force),
                   in.wheels[0].engine_force);
  store_soa_f32_at(state, idx, w0 + offsetof(car::Wheel, brake),
                   in.wheels[0].brake);
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    const size_t wi = w0 + static_cast<size_t>(i) * sizeof(car::Wheel);
    store_soa_f32_at(state, idx, wi + offsetof(car::Wheel, lat_friction),
                     in.wheels[i].lat_friction);
    store_soa_f32_at(state, idx, wi + offsetof(car::Wheel, long_friction),
                     in.wheels[i].long_friction);
    store_soa_f32_at(state, idx, wi + offsetof(car::Wheel, extra_pushback),
                     in.wheels[i].extra_pushback);
  }
}

template <int32_t C>
__device__ inline ball::BallState load_soa_ball(const SoaBuffer &state,
                                                int32_t idx) {
  constexpr size_t kBall = offsetof(ArenaMatch<C>, ball);
  ball::BallState b;
  b.pos = load_soa_vec3_at(state, idx, kBall + offsetof(ball::BallState, pos));
  b.vel = load_soa_vec3_at(state, idx, kBall + offsetof(ball::BallState, vel));
  b.ang_vel =
      load_soa_vec3_at(state, idx, kBall + offsetof(ball::BallState, ang_vel));
  return b;
}

template <int32_t C>
__device__ inline void store_soa_ball(const SoaBuffer &state, int32_t idx,
                                      const ball::BallState &b) {
  constexpr size_t kBall = offsetof(ArenaMatch<C>, ball);
  store_soa_vec3_at(state, idx, kBall + offsetof(ball::BallState, pos), b.pos);
  store_soa_vec3_at(state, idx, kBall + offsetof(ball::BallState, vel), b.vel);
  store_soa_vec3_at(state, idx, kBall + offsetof(ball::BallState, ang_vel),
                    b.ang_vel);
}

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

__device__ inline void write_obs_car_any(const car::State &c, float *f32_out,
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

template <int32_t C>
__device__ inline bool
subwarp_hot_eligible(const car::State &my_car, const ball::BallState &ball,
                     const Shared &sh, int32_t num_cars, int32_t sub_lane,
                     int32_t sub_base, unsigned sub_mask) {
  const Vec3 ball_pos = shfl_vec3(sub_mask, ball.pos, sub_base);
  const car::BoxDims dims = car::box_dims(sh.cfg);
  const float car_thresh = dims.margin + 0.04f;
  const float ball_reach = ball::kRadius + dims.margin + length(dims.core) +
                           ball::breaking_threshold() + 0.4f;
  Vec3 lo{};
  Vec3 hi{};
  bool ok = true;
  if (sub_lane < num_cars) {
    ball::BallState bpos;
    bpos.pos = ball_pos;
    ok = hot_car_eligible(my_car, bpos, ball_reach, car_thresh, sh.cfg, sh, lo,
                          hi);
  }
  if (sub_lane == 0 && ok)
    ok = hot_ball_free(ball, sh);
  if (!__all_sync(sub_mask, ok))
    return false;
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
  return __all_sync(sub_mask, pair_ok);
}

template <int32_t C>
__device__ inline bool
subwarp_probe_eligible(const SoaBuffer &state, int32_t idx, const Shared &sh,
                       int32_t num_cars, int32_t sub_lane, int32_t sub_base,
                       unsigned sub_mask, ball::BallState &ball_out,
                       car::State &car_out) {
  if (sub_lane == 0)
    ball_out = load_soa_ball<C>(state, idx);
  if (sub_lane < num_cars) {
    const size_t off = offsetof(ArenaMatch<C>, cars) +
                       static_cast<size_t>(sub_lane) * sizeof(car::State);
    car_out.pos = load_soa_vec3_at(state, idx, off + offsetof(car::State, pos));
    const size_t boff = off + offsetof(car::State, basis);
    car_out.basis = {load_soa_vec3_at(state, idx, boff),
                     load_soa_vec3_at(state, idx, boff + 12),
                     load_soa_vec3_at(state, idx, boff + 24)};
    car_out.is_demoed =
        load_soa_u8_at(state, idx, off + offsetof(car::State, is_demoed)) != 0;
  }
  return subwarp_hot_eligible<C>(car_out, ball_out, sh, num_cars, sub_lane,
                                 sub_base, sub_mask);
}

template <int32_t C>
__device__ inline void subwarp_pads_pre_tick(const SoaBuffer &state,
                                             int32_t idx,
                                             uint64_t &active_bits) {
  constexpr size_t kCdOff =
      offsetof(ArenaMatch<C>, pads) + offsetof(pads::PadState, cooldown);
  for (uint64_t cooling = ~active_bits & pads::kAllPadsMask; cooling != 0;
       cooling &= cooling - 1) {
    const int32_t i = pads::lowest_bit(cooling);
    float cd = load_soa_f32_at(state, idx, kCdOff + static_cast<size_t>(i) * 4);
    if (cd > 0.f) {
      const float next = cd - kDt;
      cd = next > 0.f ? next : 0.f;
      store_soa_f32_at(state, idx, kCdOff + static_cast<size_t>(i) * 4, cd);
    }
    if (cd == 0.f)
      active_bits |= (uint64_t{1} << i);
  }
}

template <int32_t C>
__device__ inline uint64_t
subwarp_pads_check_car(const SoaBuffer &state, int32_t idx,
                       const car::State &my_car, const Shared &sh,
                       int32_t car_index, uint64_t locked_bits) {
  if (my_car.is_demoed || my_car.boost >= pads::kBoostMax)
    return 0ull;
  const Vec3 p = my_car.pos * kBtToUu;
  if (p.z > pads::kGridExtentZ)
    return 0ull;
  const int32_t ix = pads::grid_index(p.x, pads::kCellSizeX, pads::kGridX);
  const int32_t iy = pads::grid_index(p.y, pads::kCellSizeY, pads::kGridY);
  const int32_t x0 = ix - 1 > 0 ? ix - 1 : 0;
  const int32_t x1 = ix + 1 < pads::kGridX - 1 ? ix + 1 : pads::kGridX - 1;
  const int32_t y0 = iy - 1 > 0 ? iy - 1 : 0;
  const int32_t y1 = iy + 1 < pads::kGridY - 1 ? iy + 1 : pads::kGridY - 1;
  constexpr size_t kPrevOff =
      offsetof(ArenaMatch<C>, pads) + offsetof(pads::PadState, prev_locked);
  const uint8_t car_id = static_cast<uint8_t>(car_index + 1);
  uint64_t mask = 0ull;
  for (int32_t i = x0; i <= x1; ++i) {
    for (int32_t j = y0; j <= y1; ++j) {
      const int32_t pad = sh.layout->grid[i * pads::kGridY + j];
      if (pad < 0)
        continue;
      const uint64_t bit = uint64_t{1} << pad;
      bool colliding;
      if ((locked_bits & bit) != 0ull &&
          load_soa_u8_at(state, idx, kPrevOff + pad) == car_id) {
        Vec3 lo, hi;
        car::aabb(my_car, sh.cfg, lo, hi);
        colliding = pads::overlaps_box(*sh.layout, pad, lo, hi);
      } else {
        colliding = pads::in_cylinder(*sh.layout, pad, my_car.pos);
      }
      if (colliding)
        mask |= bit;
    }
  }
  return mask;
}

template <int32_t C>
__device__ inline void
subwarp_pads_post_tick(const SoaBuffer &state, int32_t idx, car::State &my_car,
                       uint64_t my_mask, uint64_t &active_bits,
                       uint64_t &locked_bits, int32_t num_cars,
                       int32_t sub_lane, int32_t sub_base, unsigned sub_mask) {
  const uint32_t lo = static_cast<uint32_t>(my_mask);
  const uint32_t hi = static_cast<uint32_t>(my_mask >> 32);
  const uint32_t lock_nz =
      __shfl_sync(sub_mask, locked_bits != 0ull ? 1u : 0u, sub_base);
  if (!__any_sync(sub_mask, (lo | hi) != 0u) && lock_nz == 0u)
    return;
  uint64_t masks[C];
  uint64_t claimed = 0ull;
  for (int32_t c = 0; c < num_cars; ++c) {
    const uint32_t clo = __shfl_sync(sub_mask, lo, sub_base + c);
    const uint32_t chi = __shfl_sync(sub_mask, hi, sub_base + c);
    masks[c] = static_cast<uint64_t>(clo) | (static_cast<uint64_t>(chi) << 32);
    claimed |= masks[c];
  }
  float add_boost[C];
  for (int32_t c = 0; c < C; ++c)
    add_boost[c] = 0.f;
  if (sub_lane == 0) {
    constexpr size_t kCdOff =
        offsetof(ArenaMatch<C>, pads) + offsetof(pads::PadState, cooldown);
    constexpr size_t kPrevOff =
        offsetof(ArenaMatch<C>, pads) + offsetof(pads::PadState, prev_locked);
    uint64_t new_locked = 0ull;
    for (uint64_t todo = claimed | locked_bits; todo != 0ull;
         todo &= todo - 1) {
      const int32_t i = pads::lowest_bit(todo);
      const uint64_t bit = uint64_t{1} << i;
      int32_t winner = -1;
      for (int32_t c = 0; c < num_cars; ++c) {
        if ((masks[c] & bit) != 0ull)
          winner = c;
      }
      uint8_t locked_id = 0;
      if (winner >= 0) {
        locked_id = static_cast<uint8_t>(winner + 1);
        if ((active_bits & bit) != 0ull) {
          const bool big = pads::is_big(i);
          add_boost[winner] += big ? pads::kAmountBig : pads::kAmountSmall;
          active_bits &= ~bit;
          store_soa_f32_at(state, idx, kCdOff + static_cast<size_t>(i) * 4,
                           big ? pads::kCooldownBig : pads::kCooldownSmall);
        }
        new_locked |= bit;
      }
      store_soa_u8_at(state, idx, kPrevOff + i, locked_id);
    }
    locked_bits = new_locked;
  }
  float my_add = 0.f;
  for (int32_t c = 0; c < num_cars; ++c) {
    const float v = __shfl_sync(sub_mask, add_boost[c], sub_base);
    if (sub_lane == c)
      my_add = v;
  }
  if (sub_lane < num_cars && my_add > 0.f) {
    const float sum = my_car.boost + my_add;
    my_car.boost = sum < pads::kBoostMax ? sum : pads::kBoostMax;
  }
}

template <int32_t C>
__device__ inline void
subwarp_write_obs(const SoaBuffer &state, int32_t idx, int32_t stride,
                  int32_t num_cars, const ball::BallState &ball,
                  const car::State &my_car, uint64_t active_bits,
                  int32_t sub_lane, int32_t sub_base, unsigned sub_mask,
                  float *obs_out, uint16_t *obs_out_f16) {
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
                     bool store_flip, bool store_auto_flip,
                     uint64_t active_bits, uint64_t locked_bits, uint32_t tick,
                     uint32_t rng_state, int32_t goal, int32_t my_pickup,
                     int32_t sub_lane) {
  if (sub_lane < num_cars) {
    store_soa_car_hot<C>(state, idx, sub_lane, my_car, store_flip,
                         store_auto_flip);
    const size_t k = static_cast<size_t>(sub_lane) * 4;
    store_soa_u32_at(state, idx, offsetof(ArenaMatch<C>, touch) + k, 0u);
    store_soa_u32_at(state, idx, offsetof(ArenaMatch<C>, bump) + k, 0u);
    store_soa_u32_at(state, idx, offsetof(ArenaMatch<C>, demo) + k, 0u);
    store_soa_u32_at(state, idx, offsetof(ArenaMatch<C>, pickup) + k,
                     static_cast<uint32_t>(my_pickup));
  }
  if (sub_lane == 0) {
    store_soa_ball<C>(state, idx, ball);
    constexpr size_t kActOff =
        offsetof(ArenaMatch<C>, pads) + offsetof(pads::PadState, active_bits);
    constexpr size_t kLockOff =
        offsetof(ArenaMatch<C>, pads) + offsetof(pads::PadState, locked_bits);
    store_soa_u64_at(state, idx, kActOff, active_bits);
    store_soa_u64_at(state, idx, kLockOff, locked_bits);
    store_soa_u32_at(state, idx, offsetof(ArenaMatch<C>, tick), tick);
    store_soa_u32_at(state, idx, offsetof(ArenaMatch<C>, rng_state), rng_state);
    store_soa_u32_at(state, idx, offsetof(ArenaMatch<C>, goal),
                     static_cast<uint32_t>(goal));
  }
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
