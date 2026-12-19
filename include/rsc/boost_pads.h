#pragma once

#include <bit>
#include <cstdint>

#include "rsc/car_hitbox.h"

namespace rsc::pads {

constexpr int32_t kNumPads = 34;
constexpr int32_t kNumBig = 6;
constexpr int32_t kGridX = 8;
constexpr int32_t kGridY = 10;
constexpr int32_t kCellSizeX = 1024;
constexpr int32_t kCellSizeY = 1024;
constexpr float kCylHeight = 95.f;
constexpr float kCylRadBig = 208.f;
constexpr float kCylRadSmall = 144.f;
constexpr float kBoxHeight = 64.f;
constexpr float kBoxRadBig = 160.f;
constexpr float kBoxRadSmall = 120.f;
constexpr float kGridExtentZ = kCylHeight + 250.f;
constexpr float kAmountBig = 100.f;
constexpr float kAmountSmall = 12.f;
constexpr float kCooldownBig = 10.f;
constexpr float kCooldownSmall = 4.f;
constexpr float kBoostMax = 100.f;

struct PadLayout {
  Vec3 pos_uu[kNumPads];
  int8_t grid[kGridX * kGridY];
};

constexpr uint64_t kAllPadsMask = (uint64_t{1} << kNumPads) - 1u;

struct PadState {
  float cooldown[kNumPads] = {};
  uint8_t prev_locked[kNumPads] = {};
  uint16_t pad_ = 0u;
  uint32_t active_bits[2] = {static_cast<uint32_t>(kAllPadsMask),
                             static_cast<uint32_t>(kAllPadsMask >> 32)};
  uint32_t locked_bits[2] = {};
};

RSC_HD inline uint64_t get_mask(const uint32_t (&w)[2]) {
  return static_cast<uint64_t>(w[0]) | (static_cast<uint64_t>(w[1]) << 32);
}

RSC_HD inline void put_mask(uint32_t (&w)[2], uint64_t m) {
  w[0] = static_cast<uint32_t>(m);
  w[1] = static_cast<uint32_t>(m >> 32);
}

RSC_HD inline int32_t lowest_bit(uint64_t m) {
#if defined(__CUDA_ARCH__)
  return __ffsll(static_cast<long long>(m)) - 1;
#else
  return std::countr_zero(m);
#endif
}

RSC_HD inline void set_cooldowns(PadState &st, const float *cd) {
  uint64_t active = 0;
  for (int32_t i = 0; i < kNumPads; ++i) {
    st.cooldown[i] = cd[i];
    st.prev_locked[i] = 0;
    if (cd[i] == 0.f)
      active |= uint64_t{1} << i;
  }
  put_mask(st.active_bits, active);
  put_mask(st.locked_bits, 0);
}

template <int32_t MaxC = 2> struct PadLocksT {
  uint64_t mask[MaxC] = {};
  uint64_t active = 0;
};

using PadLocks = PadLocksT<2>;

struct CarRef {
  car::State *state = nullptr;
  uint32_t id = 0;
  bool demoed = false;
};

RSC_HD inline PadLayout make_pad_layout() {
  const Vec3 big[kNumBig] = {{-3584.f, 0.f, 73.f},     {3584.f, 0.f, 73.f},
                             {-3072.f, 4096.f, 73.f},  {3072.f, 4096.f, 73.f},
                             {-3072.f, -4096.f, 73.f}, {3072.f, -4096.f, 73.f}};
  const Vec3 small[kNumPads - kNumBig] = {
      {0.f, -4240.f, 70.f},     {-1792.f, -4184.f, 70.f},
      {1792.f, -4184.f, 70.f},  {-940.f, -3308.f, 70.f},
      {940.f, -3308.f, 70.f},   {0.f, -2816.f, 70.f},
      {-3584.f, -2484.f, 70.f}, {3584.f, -2484.f, 70.f},
      {-1788.f, -2300.f, 70.f}, {1788.f, -2300.f, 70.f},
      {-2048.f, -1036.f, 70.f}, {0.f, -1024.f, 70.f},
      {2048.f, -1036.f, 70.f},  {-1024.f, 0.f, 70.f},
      {1024.f, 0.f, 70.f},      {-2048.f, 1036.f, 70.f},
      {0.f, 1024.f, 70.f},      {2048.f, 1036.f, 70.f},
      {-1788.f, 2300.f, 70.f},  {1788.f, 2300.f, 70.f},
      {-3584.f, 2484.f, 70.f},  {3584.f, 2484.f, 70.f},
      {0.f, 2816.f, 70.f},      {-940.f, 3308.f, 70.f},
      {940.f, 3308.f, 70.f},    {-1792.f, 4184.f, 70.f},
      {1792.f, 4184.f, 70.f},   {0.f, 4240.f, 70.f}};
  PadLayout l;
  for (int32_t i = 0; i < kGridX * kGridY; ++i)
    l.grid[i] = -1;
  for (int32_t i = 0; i < kNumPads; ++i) {
    l.pos_uu[i] = i < kNumBig ? big[i] : small[i - kNumBig];
    const int32_t ix = static_cast<int32_t>(
        l.pos_uu[i].x / static_cast<float>(kCellSizeX) + (kGridX / 2));
    const int32_t iy = static_cast<int32_t>(
        l.pos_uu[i].y / static_cast<float>(kCellSizeY) + (kGridY / 2));
    l.grid[ix * kGridY + iy] = static_cast<int8_t>(i);
  }
  return l;
}

RSC_HD inline bool is_big(int32_t i) { return i < kNumBig; }

RSC_HD inline int32_t grid_index(float v, int32_t cell, int32_t cells) {
  return static_cast<int32_t>(v / static_cast<float>(cell) +
                              static_cast<float>(cells / 2));
}

RSC_HD inline Vec3 pad_pos_bt(const PadLayout &l, int32_t i) {
  return l.pos_uu[i] * kUuToBt;
}

RSC_HD inline bool pad_active(const PadState &st, int32_t i) {
  return st.cooldown[i] == 0.f;
}

template <int32_t MaxC>
RSC_HD inline void pre_tick(PadState &st, PadLocksT<MaxC> &locks, float dt) {
  locks = PadLocksT<MaxC>{};
  uint64_t active = get_mask(st.active_bits);
  for (uint64_t cooling = ~active & kAllPadsMask; cooling != 0;
       cooling &= cooling - 1) {
    const int32_t i = lowest_bit(cooling);
    if (st.cooldown[i] > 0.f) {
      const float next = st.cooldown[i] - dt;
      st.cooldown[i] = next > 0.f ? next : 0.f;
    }
    if (st.cooldown[i] == 0.f)
      active |= (uint64_t{1} << i);
  }
  put_mask(st.active_bits, active);
  locks.active = active;
}

RSC_HD inline bool overlaps_box(const PadLayout &l, int32_t i, Vec3 car_lo,
                                Vec3 car_hi) {
  const float rad = (is_big(i) ? kBoxRadBig : kBoxRadSmall) * kUuToBt;
  const Vec3 pos = pad_pos_bt(l, i);
  const Vec3 box_min = pos - Vec3{rad, rad, 0.f};
  const Vec3 box_max = pos + Vec3{rad, rad, kBoxHeight * kUuToBt};
  return box_max.x > car_lo.x && box_max.y > car_lo.y && box_max.z > car_lo.z &&
         box_min.x < car_hi.x && box_min.y < car_hi.y && box_min.z < car_hi.z;
}

RSC_HD inline bool in_cylinder(const PadLayout &l, int32_t i, Vec3 car_pos) {
  const float rad = (is_big(i) ? kCylRadBig : kCylRadSmall) * kUuToBt;
  const Vec3 pos = pad_pos_bt(l, i);
  const float dx = car_pos.x - pos.x;
  const float dy = car_pos.y - pos.y;
  if (!(dx * dx + dy * dy < rad * rad))
    return false;
  return car::abs_f(car_pos.z - pos.z) < kCylHeight * kUuToBt;
}

template <int32_t MaxC>
RSC_HD inline void check_pad(const PadLayout &l, const PadState &st,
                             PadLocksT<MaxC> &locks, int32_t pad,
                             int32_t car_index, const CarRef &car,
                             const car::Config &cfg) {
  bool colliding;
  if (st.prev_locked[pad] == car.id) {
    Vec3 lo, hi;
    car::aabb(*car.state, cfg, lo, hi);
    colliding = overlaps_box(l, pad, lo, hi);
  } else {
    colliding = in_cylinder(l, pad, car.state->pos);
  }
  if (!colliding)
    return;
  const uint64_t bit = uint64_t{1} << pad;
  for (int32_t c = 0; c < MaxC; ++c)
    locks.mask[c] &= ~bit;
  locks.mask[car_index] |= bit;
}

template <int32_t MaxC>
RSC_HD inline void check_car(const PadLayout &l, const PadState &st,
                             PadLocksT<MaxC> &locks, int32_t car_index,
                             const CarRef &car, const car::Config &cfg) {
  if (car.demoed || car.state->boost >= kBoostMax)
    return;
  const Vec3 p = car.state->pos * kBtToUu;
  if (p.z > kGridExtentZ)
    return;
  const int32_t ix = grid_index(p.x, kCellSizeX, kGridX);
  const int32_t iy = grid_index(p.y, kCellSizeY, kGridY);
  const int32_t x0 = ix - 1 > 0 ? ix - 1 : 0;
  const int32_t x1 = ix + 1 < kGridX - 1 ? ix + 1 : kGridX - 1;
  const int32_t y0 = iy - 1 > 0 ? iy - 1 : 0;
  const int32_t y1 = iy + 1 < kGridY - 1 ? iy + 1 : kGridY - 1;
  for (int32_t i = x0; i <= x1; ++i) {
    for (int32_t j = y0; j <= y1; ++j) {
      const int32_t pad = l.grid[i * kGridY + j];
      if (pad >= 0)
        check_pad(l, st, locks, pad, car_index, car, cfg);
    }
  }
}

template <int32_t MaxC>
RSC_HD inline uint8_t claim_pad(PadState &st, PadLocksT<MaxC> &locks,
                                const CarRef *cars, int32_t num_cars,
                                int32_t i) {
  const uint64_t bit = uint64_t{1} << i;
  uint32_t locked_id = 0;
  for (int32_t c = 0; c < num_cars; ++c) {
    if ((locks.mask[c] & bit) == 0)
      continue;
    locked_id = cars[c].id;
    if ((locks.active & bit) == 0)
      continue;
    float &boost = cars[c].state->boost;
    const float sum = boost + (is_big(i) ? kAmountBig : kAmountSmall);
    boost = sum < kBoostMax ? sum : kBoostMax;
    locks.active &= ~bit;
    st.cooldown[i] = is_big(i) ? kCooldownBig : kCooldownSmall;
  }
  return static_cast<uint8_t>(locked_id);
}

template <int32_t MaxC>
RSC_HD inline void post_tick(PadState &st, PadLocksT<MaxC> &locks,
                             const CarRef *cars, int32_t num_cars) {
  uint64_t claimed = 0;
  for (int32_t c = 0; c < num_cars; ++c)
    claimed |= locks.mask[c];
  uint64_t locked = 0;
  for (uint64_t todo = claimed | get_mask(st.locked_bits); todo != 0;
       todo &= todo - 1) {
    const int32_t i = lowest_bit(todo);
    const uint8_t id = claim_pad(st, locks, cars, num_cars, i);
    st.prev_locked[i] = id;
    if (id != 0)
      locked |= uint64_t{1} << i;
  }
  put_mask(st.locked_bits, locked);
  put_mask(st.active_bits, locks.active);
}

} // namespace rsc::pads
