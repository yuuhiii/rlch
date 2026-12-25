#pragma once

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "rsc/hd.h"
#include "rsc/units.h"
#include "rsc/vec3.h"

namespace rsc::car {

constexpr float kMass = 180.f;
constexpr float kInvMass = 1.f / kMass;
constexpr float kGravityZ = -650.f;
constexpr float kMaxSpeed = 2300.f;
constexpr float kMaxAngSpeed = 5.5f;
constexpr float kHalfPi = 1.57079632679489661923f;
constexpr float kAngularMotionThreshold = 0.5f * kHalfPi;

struct Mat3 {
  Vec3 c0 = {1.f, 0.f, 0.f};
  Vec3 c1 = {0.f, 1.f, 0.f};
  Vec3 c2 = {0.f, 0.f, 1.f};
};

struct Controls {
  float throttle = 0.f;
  float steer = 0.f;
  float pitch = 0.f;
  float yaw = 0.f;
  float roll = 0.f;
  bool jump = false;
  bool boost = false;
  bool handbrake = false;
};

struct WheelSpec {
  Vec3 connection;
  float radius = 0.f;
  float rest_length = 0.f;
  float extra_reach = 0.f;
  float force_scale = 0.f;
};

struct WheelSet {
  WheelSpec w[4];
};

RSC_HD inline WheelSet octane_wheels() {
  constexpr float kTravel = 12.f;
  constexpr float kFrontRest = 38.755f - kTravel;
  constexpr float kBackRest = 37.055f - kTravel;
  const Vec3 front = {51.25f, 25.90f, 20.755f};
  const Vec3 back = {-33.75f, 29.50f, 20.755f};
  WheelSet s;
  for (int i = 0; i < 4; ++i) {
    const bool is_front = i < 2;
    Vec3 c = is_front ? front : back;
    if (i % 2 == 1) c.y = -c.y;
    s.w[i].connection = c * kUuToBt;
    s.w[i].radius = (is_front ? 12.5f : 15.f) * kUuToBt;
    s.w[i].rest_length = (is_front ? kFrontRest : kBackRest) * kUuToBt;
    s.w[i].force_scale =
        is_front ? 36.f - 1.f / 4.f : 54.f + 1.f / 4.f + 1.5f / 100.f;
  }
  return s;
}

struct Config {
  Vec3 hitbox_size = {120.507f, 86.6994f, 38.6591f};
  Vec3 hitbox_offset = {13.8757f, 0.f, 20.755f};
  float dodge_deadzone = 0.5f;
  bool real_game = false;
  WheelSet wheels = octane_wheels();
};

constexpr float kRealWheelExtraReach = 2.5f * kUuToBt;

inline void enable_real_game(Config &cfg) {
  cfg.real_game = true;
  for (WheelSpec &spec : cfg.wheels.w)
    spec.extra_reach = kRealWheelExtraReach;
}

struct Wheel {
  float lat_friction = 0.f;
  float long_friction = 0.f;
  float extra_pushback = 0.f;
};

constexpr uint8_t kCarAuxDoubleJumped = 1u << 0;
constexpr uint8_t kCarAuxBoosting = 1u << 1;
constexpr uint8_t kCarAuxLastJump = 1u << 2;
constexpr uint8_t kCarAuxAutoFlipPos = 1u << 3;
constexpr uint8_t kCarAuxAutoFlipNeg = 1u << 4;
constexpr uint8_t kCarAuxAutoFlipMask = kCarAuxAutoFlipPos | kCarAuxAutoFlipNeg;

struct WheelFrame {
  bool contact = false;
  bool on_arena = false;
  bool hit_other = false;
  bool hit_ball = false;
  Vec3 hard_point;
  Vec3 contact_point;
  Vec3 contact_normal;
  Vec3 lateral_dir;
  Vec3 impulse;
  float suspension_length = 0.f;
  float relative_vel = 0.f;
  float clipped_inv = 1.f;
};

struct WheelFrames {
  WheelFrame f[4];
};

struct HotCar {
  Vec3 pos;
  Vec3 vel;
  Vec3 ang_vel;
  Mat3 basis;
  float jump_time = 0.f;
  float flip_time = 0.f;
  float air_time = 0.f;
  float air_time_since_jump = 0.f;
  float boost = 100.f / 3.f;
  float time_since_boosted = 0.f;
  float boosting_time = 0.f;
  float supersonic_time = 0.f;
  float handbrake_val = 0.f;
  float steer_angle = 0.f;
  float engine_force = 0.f;
  float brake = 0.f;
  Wheel wheels[4];
  bool is_on_ground = false;
  bool has_jumped = false;
  bool has_flipped = false;
  bool is_flipping = false;
  bool is_jumping = false;
  bool is_supersonic = false;
  bool world_contact = false;
  uint8_t aux_flags = 0u;
  Vec3 flip_rel_torque;

  RSC_HD bool has_double_jumped() const {
    return (aux_flags & kCarAuxDoubleJumped) != 0u;
  }
  RSC_HD void set_double_jumped(bool v) {
    aux_flags = v ? static_cast<uint8_t>(aux_flags | kCarAuxDoubleJumped)
                  : static_cast<uint8_t>(aux_flags & ~kCarAuxDoubleJumped);
  }
  RSC_HD bool is_boosting() const {
    return (aux_flags & kCarAuxBoosting) != 0u;
  }
  RSC_HD void set_boosting(bool v) {
    aux_flags = v ? static_cast<uint8_t>(aux_flags | kCarAuxBoosting)
                  : static_cast<uint8_t>(aux_flags & ~kCarAuxBoosting);
  }
  RSC_HD bool last_jump() const { return (aux_flags & kCarAuxLastJump) != 0u; }
  RSC_HD void set_last_jump(bool v) {
    aux_flags = v ? static_cast<uint8_t>(aux_flags | kCarAuxLastJump)
                  : static_cast<uint8_t>(aux_flags & ~kCarAuxLastJump);
  }
  RSC_HD bool is_auto_flipping() const {
    return (aux_flags & kCarAuxAutoFlipMask) != 0u;
  }
  RSC_HD float auto_flip_torque_scale() const {
    if ((aux_flags & kCarAuxAutoFlipPos) != 0u)
      return 1.f;
    if ((aux_flags & kCarAuxAutoFlipNeg) != 0u)
      return -1.f;
    return 0.f;
  }
  RSC_HD void set_auto_flip(int8_t dir) {
    const uint8_t base = static_cast<uint8_t>(aux_flags & ~kCarAuxAutoFlipMask);
    aux_flags = dir > 0 ? static_cast<uint8_t>(base | kCarAuxAutoFlipPos)
                        : (dir < 0 ? static_cast<uint8_t>(base | kCarAuxAutoFlipNeg)
                                   : base);
  }
};

struct State {
  Vec3 pos;
  Vec3 vel;
  Vec3 ang_vel;
  Mat3 basis;
  float jump_time = 0.f;
  float flip_time = 0.f;
  float air_time = 0.f;
  float air_time_since_jump = 0.f;
  float boost = 100.f / 3.f;
  float time_since_boosted = 0.f;
  float boosting_time = 0.f;
  float supersonic_time = 0.f;
  float handbrake_val = 0.f;
  float steer_angle = 0.f;
  float engine_force = 0.f;
  float brake = 0.f;
  Wheel wheels[4];
  bool is_on_ground = false;
  bool has_jumped = false;
  bool has_flipped = false;
  bool is_flipping = false;
  bool is_jumping = false;
  bool is_supersonic = false;
  bool world_contact = false;
  uint8_t aux_flags = 0u;
  Vec3 flip_rel_torque;
  Vec3 world_normal;
  float auto_flip_timer = 0.f;
  float car_contact_cooldown = 0.f;
  uint32_t last_extra_tick = 0xFFFFFFFFu;
  float demo_respawn_timer = 0.f;
  bool is_demoed = false;
  int8_t car_contact_id = -1;
  uint16_t pad_ = 0u;

  RSC_HD bool has_double_jumped() const {
    return (aux_flags & kCarAuxDoubleJumped) != 0u;
  }
  RSC_HD void set_double_jumped(bool v) {
    aux_flags = v ? static_cast<uint8_t>(aux_flags | kCarAuxDoubleJumped)
                  : static_cast<uint8_t>(aux_flags & ~kCarAuxDoubleJumped);
  }
  RSC_HD bool is_boosting() const {
    return (aux_flags & kCarAuxBoosting) != 0u;
  }
  RSC_HD void set_boosting(bool v) {
    aux_flags = v ? static_cast<uint8_t>(aux_flags | kCarAuxBoosting)
                  : static_cast<uint8_t>(aux_flags & ~kCarAuxBoosting);
  }
  RSC_HD bool last_jump() const { return (aux_flags & kCarAuxLastJump) != 0u; }
  RSC_HD void set_last_jump(bool v) {
    aux_flags = v ? static_cast<uint8_t>(aux_flags | kCarAuxLastJump)
                  : static_cast<uint8_t>(aux_flags & ~kCarAuxLastJump);
  }
  RSC_HD bool is_auto_flipping() const {
    return (aux_flags & kCarAuxAutoFlipMask) != 0u;
  }
  RSC_HD float auto_flip_torque_scale() const {
    if ((aux_flags & kCarAuxAutoFlipPos) != 0u)
      return 1.f;
    if ((aux_flags & kCarAuxAutoFlipNeg) != 0u)
      return -1.f;
    return 0.f;
  }
  RSC_HD void set_auto_flip(int8_t dir) {
    const uint8_t base = static_cast<uint8_t>(aux_flags & ~kCarAuxAutoFlipMask);
    aux_flags = dir > 0 ? static_cast<uint8_t>(base | kCarAuxAutoFlipPos)
                        : (dir < 0 ? static_cast<uint8_t>(base | kCarAuxAutoFlipNeg)
                                   : base);
  }
};

static_assert(sizeof(HotCar) == 188, "car::HotCar must stay 47 words (188 B)");
static_assert(sizeof(State) == 220, "car::State must stay 55 words (220 B)");
static_assert(offsetof(State, world_normal) == sizeof(HotCar),
              "HotCar must match the exact prefix of car::State");
static_assert(offsetof(HotCar, flip_rel_torque) ==
                  offsetof(State, flip_rel_torque),
              "HotCar layout must match car::State prefix");
static_assert(offsetof(HotCar, aux_flags) == offsetof(State, aux_flags),
              "HotCar layout must match car::State prefix");

struct Forces {
  Vec3 force;
  Vec3 torque;
};

RSC_HD inline float clamp1(float v) {
  return v < -1.f ? -1.f : (v > 1.f ? 1.f : v);
}

RSC_HD inline float abs_f(float v) { return v < 0.f ? -v : v; }

RSC_HD inline float sgn(float v) {
  return v > 0.f ? 1.f : (v < 0.f ? -1.f : 0.f);
}

RSC_HD inline Vec3 apply(const Mat3& m, Vec3 v) {
  return m.c0 * v.x + m.c1 * v.y + m.c2 * v.z;
}

RSC_HD inline Vec3 apply_transposed(const Mat3& m, Vec3 v) {
  return {dot(m.c0, v), dot(m.c1, v), dot(m.c2, v)};
}

RSC_HD inline float at(const Mat3& m, int r, int c) {
  return component(c == 0 ? m.c0 : (c == 1 ? m.c1 : m.c2), r);
}

RSC_HD inline Mat3 mat_from_quat(Quat q) {
  const float d = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
  const float s = 2.f / d;
  const float xs = q.x * s, ys = q.y * s, zs = q.z * s;
  const float wx = q.w * xs, wy = q.w * ys, wz = q.w * zs;
  const float xx = q.x * xs, xy = q.x * ys, xz = q.x * zs;
  const float yy = q.y * ys, yz = q.y * zs, zz = q.z * zs;
  Mat3 m;
  m.c0 = {1.f - (yy + zz), xy + wz, xz - wy};
  m.c1 = {xy - wz, 1.f - (xx + zz), yz + wx};
  m.c2 = {xz + wy, yz - wx, 1.f - (xx + yy)};
  return m;
}

RSC_HD inline Quat quat_from_mat(const Mat3& m) {
  const float trace = at(m, 0, 0) + at(m, 1, 1) + at(m, 2, 2);
  if (trace > 0.f) {
    float s = std::sqrt(trace + 1.f);
    const float w = s * 0.5f;
    s = 0.5f / s;
    return {(at(m, 2, 1) - at(m, 1, 2)) * s, (at(m, 0, 2) - at(m, 2, 0)) * s,
            (at(m, 1, 0) - at(m, 0, 1)) * s, w};
  }
  const int i = at(m, 0, 0) < at(m, 1, 1)
                    ? (at(m, 1, 1) < at(m, 2, 2) ? 2 : 1)
                    : (at(m, 0, 0) < at(m, 2, 2) ? 2 : 0);
  if (i == 0) {
    float s = std::sqrt(at(m, 0, 0) - at(m, 1, 1) - at(m, 2, 2) + 1.f);
    const float x = s * 0.5f;
    s = 0.5f / s;
    return {x, (at(m, 1, 0) + at(m, 0, 1)) * s, (at(m, 2, 0) + at(m, 0, 2)) * s,
            (at(m, 2, 1) - at(m, 1, 2)) * s};
  }
  if (i == 1) {
    float s = std::sqrt(at(m, 1, 1) - at(m, 2, 2) - at(m, 0, 0) + 1.f);
    const float y = s * 0.5f;
    s = 0.5f / s;
    return {(at(m, 0, 1) + at(m, 1, 0)) * s, y, (at(m, 2, 1) + at(m, 1, 2)) * s,
            (at(m, 0, 2) - at(m, 2, 0)) * s};
  }
  float s = std::sqrt(at(m, 2, 2) - at(m, 0, 0) - at(m, 1, 1) + 1.f);
  const float z = s * 0.5f;
  s = 0.5f / s;
  return {(at(m, 0, 2) + at(m, 2, 0)) * s, (at(m, 1, 2) + at(m, 2, 1)) * s, z,
          (at(m, 1, 0) - at(m, 0, 1)) * s};
}

struct BoxDims {
  Vec3 core;
  float margin = 0.f;
};

RSC_HD inline BoxDims box_dims(const Config& cfg) {
  constexpr float kDefaultMargin = 0.04f;
  const Vec3 half = (cfg.hitbox_size * kUuToBt) / 2.f;
  const float min_dim = half.x < half.y ? (half.x < half.z ? half.x : half.z)
                                        : (half.y < half.z ? half.y : half.z);
  const float safe = 0.1f * min_dim;
  BoxDims d;
  d.core = half - Vec3{kDefaultMargin, kDefaultMargin, kDefaultMargin};
  d.margin = safe < kDefaultMargin ? safe : kDefaultMargin;
  return d;
}

RSC_HD inline Vec3 local_inertia(const Config& cfg) {
  const BoxDims d = box_dims(cfg);
  const Vec3 e = d.core + Vec3{d.margin, d.margin, d.margin};
  const float lx = 2.f * e.x, ly = 2.f * e.y, lz = 2.f * e.z;
  const float k = kMass / 12.f;
  return {k * (ly * ly + lz * lz), k * (lx * lx + lz * lz),
          k * (lx * lx + ly * ly)};
}

RSC_HD inline Vec3 world_inertia_apply(const Mat3& b, Vec3 inertia, Vec3 v) {
  const Vec3 local = apply_transposed(b, v);
  return apply(b, mul(local, inertia));
}

RSC_HD inline Vec3 world_inv_inertia_apply(const Mat3& b, Vec3 inertia,
                                           Vec3 v) {
  const Vec3 local = apply_transposed(b, v);
  return apply(b,
               {local.x / inertia.x, local.y / inertia.y, local.z / inertia.z});
}

template <class Car> RSC_HD inline Vec3 forward(const Car& s) {
  return s.basis.c0;
}
template <class Car> RSC_HD inline Vec3 right(const Car& s) {
  return s.basis.c1;
}
template <class Car> RSC_HD inline Vec3 up(const Car& s) { return s.basis.c2; }

}  // namespace rsc::car
