#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "rsc/env_step.h"

namespace rsc::env {

RSC_HD inline size_t soa_slot(const SoaBuffer &s, int32_t idx,
                              size_t byte_off) {
  return (byte_off >> 2) * static_cast<size_t>(s.capacity) +
         static_cast<size_t>(idx);
}

RSC_HD inline uint32_t load_soa_u32_at(const SoaBuffer &s, int32_t idx,
                                       size_t byte_off) {
  return s.words[soa_slot(s, idx, byte_off)];
}

RSC_HD inline void store_soa_u32_at(const SoaBuffer &s, int32_t idx,
                                    size_t byte_off, uint32_t v) {
  s.words[soa_slot(s, idx, byte_off)] = v;
}

RSC_HD inline float load_soa_f32_at(const SoaBuffer &s, int32_t idx,
                                    size_t byte_off) {
  const uint32_t w = load_soa_u32_at(s, idx, byte_off);
  float f;
  std::memcpy(&f, &w, sizeof(f));
  return f;
}

RSC_HD inline void store_soa_f32_at(const SoaBuffer &s, int32_t idx,
                                    size_t byte_off, float v) {
  uint32_t w;
  std::memcpy(&w, &v, sizeof(w));
  store_soa_u32_at(s, idx, byte_off, w);
}

RSC_HD inline Vec3 load_soa_vec3_at(const SoaBuffer &s, int32_t idx,
                                    size_t byte_off) {
  return {load_soa_f32_at(s, idx, byte_off),
          load_soa_f32_at(s, idx, byte_off + 4),
          load_soa_f32_at(s, idx, byte_off + 8)};
}

RSC_HD inline void store_soa_vec3_at(const SoaBuffer &s, int32_t idx,
                                     size_t byte_off, Vec3 v) {
  store_soa_f32_at(s, idx, byte_off, v.x);
  store_soa_f32_at(s, idx, byte_off + 4, v.y);
  store_soa_f32_at(s, idx, byte_off + 8, v.z);
}

RSC_HD inline uint64_t load_soa_u64_at(const SoaBuffer &s, int32_t idx,
                                       size_t byte_off) {
  const uint64_t lo = load_soa_u32_at(s, idx, byte_off);
  const uint64_t hi = load_soa_u32_at(s, idx, byte_off + 4);
  return lo | (hi << 32);
}

RSC_HD inline void store_soa_u64_at(const SoaBuffer &s, int32_t idx,
                                    size_t byte_off, uint64_t v) {
  store_soa_u32_at(s, idx, byte_off, static_cast<uint32_t>(v));
  store_soa_u32_at(s, idx, byte_off + 4, static_cast<uint32_t>(v >> 32));
}

RSC_HD inline uint8_t load_soa_u8_at(const SoaBuffer &s, int32_t idx,
                                     size_t byte_off) {
  const uint32_t w = load_soa_u32_at(s, idx, byte_off & ~size_t{3});
  const uint32_t shift = static_cast<uint32_t>(byte_off & 3u) * 8u;
  return static_cast<uint8_t>((w >> shift) & 0xFFu);
}

RSC_HD inline void store_soa_u8_at(const SoaBuffer &s, int32_t idx,
                                   size_t byte_off, uint8_t v) {
  const size_t slot = soa_slot(s, idx, byte_off);
  const uint32_t shift = static_cast<uint32_t>(byte_off & 3u) * 8u;
  s.words[slot] =
      (s.words[slot] & ~(0xFFu << shift)) | (static_cast<uint32_t>(v) << shift);
}

// Which car::State bytes the hot path moves between SoA and registers. Spans
// copy raw words; a conditional span is only live while its flag is set.
enum HotCond : uint32_t {
  kHotAlways = 0,
  kHotWorldContact = 1,
  kHotAutoFlip = 2,
  kHotFlipping = 3,
};

struct HotSpan {
  uint32_t off;
  uint32_t bytes;
  HotCond cond;
  bool load;
};

constexpr int32_t kHotSpanCount = 8;

struct HotSpanTable {
  HotSpan s[kHotSpanCount];
};

RSC_HD constexpr uint32_t car_wheel_off(int32_t i, size_t field) {
  return static_cast<uint32_t>(offsetof(car::State, wheels) +
                               static_cast<size_t>(i) * sizeof(car::Wheel) +
                               field);
}

RSC_HD constexpr HotSpanTable hot_spans() {
  using S = car::State;
  return {{
      {offsetof(S, pos), sizeof(Vec3), kHotAlways, false},
      {offsetof(S, vel), offsetof(S, basis) - offsetof(S, vel), kHotAlways,
       true},
      {offsetof(S, basis), sizeof(car::Mat3), kHotAlways, false},
      {offsetof(S, jump_time),
       offsetof(S, flip_rel_torque) - offsetof(S, jump_time), kHotAlways, true},
      {offsetof(S, flip_rel_torque), sizeof(Vec3), kHotFlipping, true},
      {offsetof(S, world_normal), sizeof(Vec3), kHotWorldContact, true},
      {offsetof(S, auto_flip_timer), sizeof(float), kHotAutoFlip, true},
      {offsetof(S, car_contact_cooldown), sizeof(float), kHotAlways, true},
  }};
}

template <class Car>
RSC_HD inline uint32_t hot_cond_bits(const Car &c) {
  return (1u << kHotAlways) | (c.world_contact ? 1u << kHotWorldContact : 0u) |
         (c.is_auto_flipping() ? 1u << kHotAutoFlip : 0u) |
         (c.is_flipping ? 1u << kHotFlipping : 0u);
}

template <int32_t C> RSC_HD constexpr size_t soa_car_base(int32_t k) {
  return offsetof(ArenaMatch<C>, cars) +
         static_cast<size_t>(k) * sizeof(car::State);
}

template <class Car>
RSC_HD inline void load_hot_span(const SoaBuffer &s, int32_t idx, size_t base,
                                 const HotSpan &sp, Car &c) {
  uint32_t *dst = reinterpret_cast<uint32_t *>(&c) + (sp.off >> 2);
  for (uint32_t w = 0; w < (sp.bytes >> 2); ++w)
    dst[w] = load_soa_u32_at(s, idx, base + sp.off + 4u * w);
}

template <class Car>
RSC_HD inline void store_hot_span(const SoaBuffer &s, int32_t idx, size_t base,
                                  const HotSpan &sp, const Car &c) {
  const uint32_t *src = reinterpret_cast<const uint32_t *>(&c) + (sp.off >> 2);
  for (uint32_t w = 0; w < (sp.bytes >> 2); ++w)
    store_soa_u32_at(s, idx, base + sp.off + 4u * w, src[w]);
}

template <int32_t C>
RSC_HD inline void load_soa_car_probe(const SoaBuffer &s, int32_t idx,
                                      int32_t k, car::State &out) {
  const size_t base = soa_car_base<C>(k);
  out.pos = load_soa_vec3_at(s, idx, base + offsetof(car::State, pos));
  const size_t b = base + offsetof(car::State, basis);
  out.basis = {load_soa_vec3_at(s, idx, b), load_soa_vec3_at(s, idx, b + 12),
               load_soa_vec3_at(s, idx, b + 24)};
  out.is_demoed =
      load_soa_u8_at(s, idx, base + offsetof(car::State, is_demoed)) != 0;
}

template <int32_t C>
RSC_HD inline void load_soa_hot_car_probe(const SoaBuffer &s, int32_t idx,
                                          int32_t k, car::HotCar &out,
                                          bool &is_demoed) {
  const size_t base = soa_car_base<C>(k);
  out.pos = load_soa_vec3_at(s, idx, base + offsetof(car::State, pos));
  const size_t b = base + offsetof(car::State, basis);
  out.basis = {load_soa_vec3_at(s, idx, b), load_soa_vec3_at(s, idx, b + 12),
               load_soa_vec3_at(s, idx, b + 24)};
  is_demoed =
      load_soa_u8_at(s, idx, base + offsetof(car::State, is_demoed)) != 0;
}

// Loads the hot fields on top of a probed car and returns the live
// conditions, which the commit must store again.
template <int32_t C>
RSC_HD inline uint32_t load_soa_car_hot(const SoaBuffer &s, int32_t idx,
                                        int32_t k, car::State &out) {
  constexpr HotSpanTable t = hot_spans();
  const size_t base = soa_car_base<C>(k);
  for (int32_t i = 0; i < kHotSpanCount; ++i) {
    if (t.s[i].load && t.s[i].cond == kHotAlways)
      load_hot_span(s, idx, base, t.s[i], out);
  }
  const uint32_t conds = hot_cond_bits(out);
  if (!out.world_contact)
    out.world_normal = {};
  if (!out.is_auto_flipping())
    out.auto_flip_timer = 0.f;
  if (!out.is_flipping)
    out.flip_rel_torque = {};
  for (int32_t i = 0; i < kHotSpanCount; ++i) {
    if (t.s[i].cond != kHotAlways && ((conds >> t.s[i].cond) & 1u) != 0u)
      load_hot_span(s, idx, base, t.s[i], out);
  }
  return conds;
}

template <int32_t C>
RSC_HD inline uint32_t load_soa_hot_car(const SoaBuffer &s, int32_t idx,
                                        int32_t k, car::HotCar &out,
                                        float &auto_flip_timer) {
  constexpr HotSpanTable t = hot_spans();
  const size_t base = soa_car_base<C>(k);
  for (int32_t i = 0; i < kHotSpanCount; ++i) {
    if (t.s[i].load && t.s[i].cond == kHotAlways &&
        t.s[i].off + t.s[i].bytes <= sizeof(car::HotCar)) {
      load_hot_span(s, idx, base, t.s[i], out);
    }
  }
  const uint32_t conds = hot_cond_bits(out);
  if (out.is_flipping) {
    load_hot_span(s, idx, base, t.s[4], out);
  } else {
    out.flip_rel_torque = {};
  }
  auto_flip_timer =
      out.is_auto_flipping()
          ? load_soa_f32_at(s, idx,
                            base + offsetof(car::State, auto_flip_timer))
          : 0.f;
  return conds;
}

template <int32_t C>
RSC_HD inline void store_soa_car_hot(const SoaBuffer &s, int32_t idx, int32_t k,
                                     const car::State &in, uint32_t conds) {
  constexpr HotSpanTable t = hot_spans();
  const size_t base = soa_car_base<C>(k);
  for (int32_t i = 0; i < kHotSpanCount; ++i) {
    if (((conds >> t.s[i].cond) & 1u) != 0u)
      store_hot_span(s, idx, base, t.s[i], in);
  }
}

template <int32_t C>
RSC_HD inline void store_soa_hot_car(const SoaBuffer &s, int32_t idx, int32_t k,
                                     const car::HotCar &in,
                                     float auto_flip_timer, uint32_t conds,
                                     int32_t done) {
  constexpr HotSpanTable t = hot_spans();
  const size_t base = soa_car_base<C>(k);
  for (int32_t i = 0; i < kHotSpanCount; ++i) {
    if (t.s[i].off + t.s[i].bytes <= sizeof(car::HotCar) &&
        ((conds >> t.s[i].cond) & 1u) != 0u) {
      store_hot_span(s, idx, base, t.s[i], in);
    }
  }
  if (((conds >> kHotAutoFlip) & 1u) != 0u) {
    store_soa_f32_at(s, idx, base + offsetof(car::State, auto_flip_timer),
                     auto_flip_timer);
  }
  const size_t cd_off = base + offsetof(car::State, car_contact_cooldown);
  float cd = load_soa_f32_at(s, idx, cd_off);
  if (cd > 0.f) {
    for (int32_t step = 0; step < done && cd > 0.f; ++step)
      cd = cd > kDt ? cd - kDt : 0.f;
    store_soa_f32_at(s, idx, cd_off, cd);
  }
}

template <int32_t C>
RSC_HD inline ball::BallState load_soa_ball(const SoaBuffer &s, int32_t idx) {
  constexpr size_t kBall = offsetof(ArenaMatch<C>, ball);
  ball::BallState b;
  b.pos = load_soa_vec3_at(s, idx, kBall + offsetof(ball::BallState, pos));
  b.vel = load_soa_vec3_at(s, idx, kBall + offsetof(ball::BallState, vel));
  b.ang_vel =
      load_soa_vec3_at(s, idx, kBall + offsetof(ball::BallState, ang_vel));
  return b;
}

template <int32_t C>
RSC_HD inline void store_soa_ball(const SoaBuffer &s, int32_t idx,
                                  const ball::BallState &b) {
  constexpr size_t kBall = offsetof(ArenaMatch<C>, ball);
  store_soa_vec3_at(s, idx, kBall + offsetof(ball::BallState, pos), b.pos);
  store_soa_vec3_at(s, idx, kBall + offsetof(ball::BallState, vel), b.vel);
  store_soa_vec3_at(s, idx, kBall + offsetof(ball::BallState, ang_vel),
                    b.ang_vel);
}

template <int32_t C> RSC_HD constexpr size_t soa_pads_off(size_t field) {
  return offsetof(ArenaMatch<C>, pads) + field;
}

struct HotArenaScalars {
  uint64_t active_bits = 0;
  uint64_t locked_bits = 0;
  uint32_t tick = 0;
  uint32_t rng_state = 1;
  int32_t goal = 0;
};

template <int32_t C>
RSC_HD inline HotArenaScalars load_hot_arena(const SoaBuffer &s, int32_t idx) {
  HotArenaScalars h;
  h.active_bits = load_soa_u64_at(
      s, idx, soa_pads_off<C>(offsetof(pads::PadState, active_bits)));
  h.locked_bits = load_soa_u64_at(
      s, idx, soa_pads_off<C>(offsetof(pads::PadState, locked_bits)));
  h.tick = load_soa_u32_at(s, idx, offsetof(ArenaMatch<C>, tick));
  h.rng_state = load_soa_u32_at(s, idx, offsetof(ArenaMatch<C>, rng_state));
  return h;
}

template <int32_t C>
RSC_HD inline void store_hot_arena(const SoaBuffer &s, int32_t idx,
                                   const ball::BallState &b,
                                   const HotArenaScalars &h) {
  store_soa_ball<C>(s, idx, b);
  store_soa_u64_at(s, idx,
                   soa_pads_off<C>(offsetof(pads::PadState, active_bits)),
                   h.active_bits);
  store_soa_u64_at(s, idx,
                   soa_pads_off<C>(offsetof(pads::PadState, locked_bits)),
                   h.locked_bits);
  store_soa_u32_at(s, idx, offsetof(ArenaMatch<C>, tick), h.tick);
  store_soa_u32_at(s, idx, offsetof(ArenaMatch<C>, rng_state), h.rng_state);
  store_soa_u32_at(s, idx, offsetof(ArenaMatch<C>, goal),
                   static_cast<uint32_t>(h.goal));
}

template <int32_t C>
RSC_HD inline void store_hot_car(const SoaBuffer &s, int32_t idx, int32_t k,
                                 const car::State &c, uint32_t conds,
                                 int32_t pickup) {
  store_soa_car_hot<C>(s, idx, k, c, conds);
  const size_t off = static_cast<size_t>(k) * 4;
  store_soa_u32_at(s, idx, offsetof(ArenaMatch<C>, touch) + off, 0u);
  store_soa_u32_at(s, idx, offsetof(ArenaMatch<C>, bump) + off, 0u);
  store_soa_u32_at(s, idx, offsetof(ArenaMatch<C>, demo) + off, 0u);
  store_soa_u32_at(s, idx, offsetof(ArenaMatch<C>, pickup) + off,
                   static_cast<uint32_t>(pickup));
}

template <int32_t C>
RSC_HD inline void store_hot_car_fast(const SoaBuffer &s, int32_t idx,
                                      int32_t k, const car::HotCar &c,
                                      float auto_flip_timer, uint32_t conds,
                                      int32_t done, int32_t pickup) {
  store_soa_hot_car<C>(s, idx, k, c, auto_flip_timer, conds, done);
  const size_t off = static_cast<size_t>(k) * 4;
  store_soa_u32_at(s, idx, offsetof(ArenaMatch<C>, touch) + off, 0u);
  store_soa_u32_at(s, idx, offsetof(ArenaMatch<C>, bump) + off, 0u);
  store_soa_u32_at(s, idx, offsetof(ArenaMatch<C>, demo) + off, 0u);
  store_soa_u32_at(s, idx, offsetof(ArenaMatch<C>, pickup) + off,
                   static_cast<uint32_t>(pickup));
}

RSC_HD inline void hot_car_tick(car::State &c, const car::Controls &ctrl,
                                const Shared &sh) {
  car::Forces f;
  car::pre_tick(c, ctrl, sh.cfg, sh.arena, kDt, f, nullptr, nullptr, -1, 0);
  car::integrate_free(c, sh.cfg, f, kDt);
}

RSC_HD inline void hot_car_tick_fast(car::HotCar &c, const car::Controls &ctrl,
                                     const Shared &sh, Vec3 world_normal,
                                     float &auto_flip_timer) {
  car::Forces f;
  car::pre_tick_body(c, ctrl, sh.cfg, sh.arena, kDt, f, world_normal,
                     auto_flip_timer, nullptr, nullptr, -1, 0);
  car::integrate_free(c, sh.cfg, f, kDt);
}

RSC_HD inline void hot_ball_tick(ball::BallState &b, int32_t &goal,
                                 const Shared &sh) {
  hot_ball_step(b, sh);
  const int32_t g = check_goal_1v1(b);
  if (goal == 0 && g != 0)
    goal = g;
}

template <int32_t C>
RSC_HD inline void soa_pads_pre_tick(const SoaBuffer &s, int32_t idx,
                                     uint64_t &active_bits) {
  constexpr size_t kCd = soa_pads_off<C>(offsetof(pads::PadState, cooldown));
  for (uint64_t cooling = ~active_bits & pads::kAllPadsMask; cooling != 0;
       cooling &= cooling - 1) {
    const int32_t i = pads::lowest_bit(cooling);
    const size_t off = kCd + static_cast<size_t>(i) * 4;
    float cd = load_soa_f32_at(s, idx, off);
    if (cd > 0.f) {
      const float next = cd - kDt;
      cd = next > 0.f ? next : 0.f;
      store_soa_f32_at(s, idx, off, cd);
    }
    if (cd == 0.f)
      active_bits |= uint64_t{1} << i;
  }
}

template <int32_t C, class Car>
RSC_HD inline bool soa_pad_colliding(const SoaBuffer &s, int32_t idx,
                                     const Car &c, const Shared &sh,
                                     int32_t pad, uint8_t car_id,
                                     uint64_t locked_bits) {
  constexpr size_t kPrev =
      soa_pads_off<C>(offsetof(pads::PadState, prev_locked));
  if ((locked_bits & (uint64_t{1} << pad)) != 0u &&
      load_soa_u8_at(s, idx, kPrev + static_cast<size_t>(pad)) == car_id) {
    Vec3 lo, hi;
    car::aabb(c, sh.cfg, lo, hi);
    return pads::overlaps_box(*sh.layout, pad, lo, hi);
  }
  return pads::in_cylinder(*sh.layout, pad, c.pos);
}

template <int32_t C, class Car>
RSC_HD inline uint64_t
soa_pads_check_car_active(const SoaBuffer &s, int32_t idx, const Car &c,
                          const Shared &sh, int32_t car_index,
                          uint64_t locked_bits) {
  if (c.boost >= pads::kBoostMax)
    return 0;
  const Vec3 p = c.pos * kBtToUu;
  if (p.z > pads::kGridExtentZ)
    return 0;
  const int32_t ix = pads::grid_index(p.x, pads::kCellSizeX, pads::kGridX);
  const int32_t iy = pads::grid_index(p.y, pads::kCellSizeY, pads::kGridY);
  const int32_t x0 = ix - 1 > 0 ? ix - 1 : 0;
  const int32_t x1 = ix + 1 < pads::kGridX - 1 ? ix + 1 : pads::kGridX - 1;
  const int32_t y0 = iy - 1 > 0 ? iy - 1 : 0;
  const int32_t y1 = iy + 1 < pads::kGridY - 1 ? iy + 1 : pads::kGridY - 1;
  const uint8_t car_id = static_cast<uint8_t>(car_index + 1);
  uint64_t mask = 0;
  for (int32_t i = x0; i <= x1; ++i) {
    for (int32_t j = y0; j <= y1; ++j) {
      const int32_t pad = sh.layout->grid[i * pads::kGridY + j];
      if (pad >= 0 &&
          soa_pad_colliding<C>(s, idx, c, sh, pad, car_id, locked_bits))
        mask |= uint64_t{1} << pad;
    }
  }
  return mask;
}

template <int32_t C>
RSC_HD inline uint64_t
soa_pads_check_car(const SoaBuffer &s, int32_t idx, const car::State &c,
                   const Shared &sh, int32_t car_index, uint64_t locked_bits) {
  if (c.is_demoed)
    return 0;
  return soa_pads_check_car_active<C>(s, idx, c, sh, car_index, locked_bits);
}

// Gives each claimed pad to the highest-index colliding car, as
// pads::check_pad does, and returns the boost each car gains in add_boost.
template <int32_t C>
RSC_HD inline void
soa_pads_resolve(const SoaBuffer &s, int32_t idx, const uint64_t (&masks)[C],
                 int32_t num_cars, HotArenaScalars &h, float (&add_boost)[C]) {
  constexpr size_t kCd = soa_pads_off<C>(offsetof(pads::PadState, cooldown));
  constexpr size_t kPrev =
      soa_pads_off<C>(offsetof(pads::PadState, prev_locked));
  uint64_t claimed = 0;
  for (int32_t c = 0; c < num_cars; ++c)
    claimed |= masks[c];
  uint64_t new_locked = 0;
  for (uint64_t todo = claimed | h.locked_bits; todo != 0; todo &= todo - 1) {
    const int32_t i = pads::lowest_bit(todo);
    const uint64_t bit = uint64_t{1} << i;
    int32_t winner = -1;
    for (int32_t c = 0; c < num_cars; ++c)
      winner = (masks[c] & bit) != 0u ? c : winner;
    if (winner >= 0 && (h.active_bits & bit) != 0u) {
      const bool big = pads::is_big(i);
      add_boost[winner] += big ? pads::kAmountBig : pads::kAmountSmall;
      h.active_bits &= ~bit;
      store_soa_f32_at(s, idx, kCd + static_cast<size_t>(i) * 4,
                       big ? pads::kCooldownBig : pads::kCooldownSmall);
    }
    new_locked |= winner >= 0 ? bit : 0u;
    store_soa_u8_at(s, idx, kPrev + static_cast<size_t>(i),
                    static_cast<uint8_t>(winner + 1));
  }
  h.locked_bits = new_locked;
}

template <class Car>
RSC_HD inline void apply_pad_boost(Car &c, float add) {
  if (add > 0.f) {
    const float sum = c.boost + add;
    c.boost = sum < pads::kBoostMax ? sum : pads::kBoostMax;
  }
}

} // namespace rsc::env

#include "rsc/hot_soa_check.h"
