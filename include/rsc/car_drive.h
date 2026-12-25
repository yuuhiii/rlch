#pragma once

#include "rsc/car_air.h"
#include "rsc/car_wheels.h"

namespace rsc::car {

constexpr float kThrottleTorque = kMass * 400.f;
constexpr float kBrakeTorque = kMass * (14.25f + (1.f / 3.f));
constexpr float kStoppingForwardVel = 25.f;
constexpr float kCoastingBrake = 0.15f;
constexpr float kBrakingNoThrottleSpeed = 0.01f;
constexpr float kThrottleDeadzone = 0.001f;
constexpr float kAutoRollForce = 100.f;
constexpr float kAutoRollTorque = 80.f;

struct CurvePoint {
  float x;
  float y;
};

template <int N>
RSC_HD inline float eval_curve(const CurvePoint (&pts)[N], float input) {
  CurvePoint a = pts[N - 2];
  CurvePoint b = pts[N - 1];
#if defined(__CUDACC__)
#pragma unroll
#endif
  for (int i = N - 2; i >= 1; --i) {
    const bool below = input < pts[i].x;
    a = below ? pts[i - 1] : a;
    b = below ? pts[i] : b;
  }
  const float seg = a.y + (b.y - a.y) * ((input - a.x) / (b.x - a.x));
  const float tail = input < pts[N - 1].x ? seg : pts[N - 1].y;
  return input <= pts[0].x ? pts[0].y : tail;
}

RSC_HD inline float steer_angle(float speed) {
  const CurvePoint c[] = {{0.f, 0.53356f},    {500.f, 0.31930f},
                          {1000.f, 0.18203f}, {1500.f, 0.10570f},
                          {1750.f, 0.08507f}, {3000.f, 0.03454f}};
  return eval_curve(c, speed);
}

RSC_HD inline float powerslide_steer_angle(float speed) {
  const CurvePoint c[] = {{0.f, 0.39235f}, {2500.f, 0.12610f}};
  return eval_curve(c, speed);
}

template <class Car>
RSC_HD inline void update_drive_forces(Car &s, const Controls &c,
                                       float real_throttle, int contacts,
                                       float fwd_uu) {
  const float abs_fwd = abs_f(fwd_uu);
  const CurvePoint torque_curve[] = {{0.f, 1.f}, {1400.f, 0.1f}, {1410.f, 0.f}};
  float speed_scale = eval_curve(torque_curve, abs_fwd);
  float engine = real_throttle;
  float brake = 0.f;
  if (!c.handbrake) {
    if (abs_f(real_throttle) >= kThrottleDeadzone) {
      if (abs_fwd > kStoppingForwardVel && sgn(real_throttle) != sgn(fwd_uu)) {
        brake = 1.f;
        if (abs_fwd > kBrakingNoThrottleSpeed)
          engine = 0.f;
      }
    } else {
      engine = 0.f;
      brake = abs_fwd < kStoppingForwardVel ? 1.f : kCoastingBrake;
    }
  }
  if (contacts < 3)
    speed_scale /= 4.f;
  s.engine_force = engine * (kThrottleTorque * kUuToBt) * speed_scale;
  s.brake = brake * (kBrakeTorque * kUuToBt);
}

template <class Car>
RSC_HD inline void update_steering(Car &s, const Controls &c, float abs_fwd) {
  float angle = steer_angle(abs_fwd);
  if (s.handbrake_val != 0.f) {
    angle += (powerslide_steer_angle(abs_fwd) - angle) * s.handbrake_val;
  }
  s.steer_angle = angle * c.steer;
}

template <class Car>
RSC_HD inline void
update_single_wheel_friction(const Car &s, Wheel &w, const WheelFrame &fr,
                             float real_throttle) {
  const CurvePoint lat_curve[] = {{0.f, 1.f}, {1.f, 0.2f}};
  const CurvePoint hb_long[] = {{0.f, 0.5f}, {1.f, 0.9f}};
  const CurvePoint sticky[] = {{0.f, 0.1f}, {0.7075f, 0.5f}, {1.f, 1.f}};
  const Vec3 lat_dir = fr.lateral_dir;
  const Vec3 long_dir = cross(lat_dir, fr.contact_normal);
  const Vec3 delta = fr.hard_point - s.pos;
  const Vec3 cross_vec = (cross(s.ang_vel, delta) + s.vel) * kBtToUu;
  const float base = abs_f(dot(cross_vec, lat_dir));
  float input = 0.f;
  if (base > 5.f)
    input = base / (abs_f(dot(cross_vec, long_dir)) + base);
  float lat = eval_curve(lat_curve, input);
  float lng = 1.f;
  if (s.handbrake_val != 0.f) {
    lat *= (0.1f - 1.f) * s.handbrake_val + 1.f;
    lng *= (eval_curve(hb_long, input) - 1.f) * s.handbrake_val + 1.f;
  }
  if (real_throttle == 0.f) {
    const float scale = eval_curve(sticky, fr.contact_normal.z);
    lat *= scale;
    lng *= scale;
  }
  w.lat_friction = lat;
  w.long_friction = lng;
}

RSC_HD inline void update_wheel_friction(State &s, const WheelFrames &fs,
                                         float real_throttle) {
#if defined(__CUDACC__)
#pragma unroll 1
#endif
  for (int i = 0; i < 4; ++i) {
    if (fs.f[i].contact)
      update_single_wheel_friction(s, s.wheels[i], fs.f[i], real_throttle);
  }
}

RSC_HD inline Vec3 upwards_from_contacts(const State &s,
                                         const WheelFrames &fs) {
  Vec3 sum;
  for (int i = 0; i < 4; ++i) {
    if (fs.f[i].contact)
      sum += fs.f[i].contact_normal;
  }
  return is_zero(sum) ? up(s) : safe_normalized(sum);
}

RSC_HD inline bool touches_arena(const WheelFrames &fs) {
  return fs.f[0].on_arena || fs.f[1].on_arena || fs.f[2].on_arena ||
         fs.f[3].on_arena;
}

RSC_HD inline void apply_sticky_force(Vec3 up_dir, float real_throttle,
                                      float fwd_uu, Forces &f) {
  const bool full_stick =
      real_throttle != 0.f || abs_f(fwd_uu) > kStoppingForwardVel;
  float scale = 0.5f;
  if (full_stick)
    scale += 1.f - abs_f(up_dir.z);
  f.force += up_dir * scale * (kGravityZ * kUuToBt) * kMass;
}

template <class Car>
RSC_HD inline float wheel_throttle(const Car &s, const Controls &c) {
  return (c.boost && s.boost > 0.f) ? 1.f : c.throttle;
}

template <class Car>
RSC_HD inline void drive_before_wheels(Car &s, const Controls &c,
                                       const Config &cfg, float dt) {
  if (!cfg.real_game)
    return;
  const float fwd_uu = dot(s.vel, forward(s)) * kBtToUu;
  update_handbrake(s, c, dt);
  update_drive_forces(s, c, wheel_throttle(s, c), s.is_on_ground ? 4 : 0,
                      fwd_uu);
  update_steering(s, c, abs_f(fwd_uu));
}

RSC_HD inline void update_wheels(State &s, const WheelFrames &fs,
                                 const Controls &c, const Config &cfg, float dt,
                                 int contacts, float fwd_uu, Forces &f) {
  const float real_throttle = wheel_throttle(s, c);
  if (!cfg.real_game) {
    update_handbrake(s, c, dt);
    update_drive_forces(s, c, real_throttle, contacts, fwd_uu);
    update_steering(s, c, abs_f(fwd_uu));
    update_wheel_friction(s, fs, real_throttle);
  }
  if (!touches_arena(fs))
    return;
  apply_sticky_force(upwards_from_contacts(s, fs), real_throttle, fwd_uu, f);
}

template <class Car>
RSC_HD inline void update_auto_roll_dir(const Car &s, Vec3 ground_up,
                                        Vec3 inertia, Forces &f) {
  const Vec3 ground_down = -ground_up;
  const Vec3 fwd = forward(s), rgt = right(s);
  const Vec3 cross_right = cross(ground_up, fwd);
  const Vec3 cross_forward = cross(ground_down, cross_right);
  const float rd = dot(rgt, cross_right);
  const float fd = dot(fwd, cross_forward);
  const float right_factor = 1.f - (rd < 0.f ? 0.f : (rd > 1.f ? 1.f : rd));
  const float fwd_factor = 1.f - (fd < 0.f ? 0.f : (fd > 1.f ? 1.f : fd));
  const Vec3 dir_right = fwd * (dot(rgt, ground_up) >= 0.f ? -1.f : 1.f);
  const Vec3 dir_forward = rgt * (dot(fwd, ground_up) >= 0.f ? 1.f : -1.f);
  const Vec3 torque = dir_forward * fwd_factor + dir_right * right_factor;
  f.force += ground_down * kAutoRollForce * kUuToBt * kMass;
  f.torque += world_inertia_apply(s.basis, inertia, torque) * kAutoRollTorque;
}

RSC_HD inline void update_auto_roll(const State &s, const WheelFrames &fs,
                                    Vec3 inertia, Forces &f, int contacts) {
  const Vec3 ground_up =
      contacts > 0 ? upwards_from_contacts(s, fs) : s.world_normal;
  update_auto_roll_dir(s, ground_up, inertia, f);
}

RSC_HD inline float euler_roll(const Mat3 &m) {
  const float pitch = std::asin(-at(m, 2, 0));
  float roll = std::atan2(at(m, 2, 1), at(m, 2, 2));
  if (abs_f(pitch) == kHalfPi)
    roll = roll > 0.f ? roll - kPi : roll + kPi;
  return -roll;
}

template <class Car>
RSC_HD inline void update_auto_flip_ext(Car &s, Vec3 world_normal,
                                        float &auto_flip_timer, bool pressed,
                                        float dt) {
  if (pressed && s.world_contact && world_normal.z > kAutoFlipNormalZ) {
    const float roll = euler_roll(s.basis);
    const float abs_roll = abs_f(roll);
    if (abs_roll > kAutoFlipRollThreshold) {
      auto_flip_timer = kAutoFlipTime * (abs_roll / kPi);
      s.set_auto_flip(roll > 0.f ? 1 : -1);
      s.vel += (-up(s)) * kAutoFlipImpulse * kUuToBt * kMass * kInvMass;
    }
  }
  if (!s.is_auto_flipping())
    return;
  if (auto_flip_timer <= 0.f) {
    s.set_auto_flip(0);
    auto_flip_timer = 0.f;
    return;
  }
  s.ang_vel += forward(s) * kAutoFlipTorque * s.auto_flip_torque_scale() * dt;
  auto_flip_timer -= dt;
}

struct WheelTouch {
  int contacts = 0;
  bool on_arena = false;
  bool just_left = false;
};

template <class Car>
RSC_HD inline bool just_left_ground(const Car &s, const Config &cfg,
                                    int contacts) {
  return cfg.real_game && s.is_on_ground && contacts < 3;
}

template <class Car>
RSC_HD inline void
update_jump_and_air(Car &s, const Controls &c, Vec3 inertia, const Config &cfg,
                    WheelTouch touch, bool pressed, float fwd_uu,
                    Vec3 world_normal, float &auto_flip_timer, float dt,
                    Forces &f) {
  const bool airborne = touch.contacts < 3;
  const bool full_control = touch.contacts == 0;
  if (!airborne)
    s.is_flipping = false;
  else if (!cfg.real_game)
    update_air_torque(s, c, inertia, full_control, false, f);
  update_jump(s, c, pressed, dt, cfg.real_game, f);
  update_auto_flip_ext(s, world_normal, auto_flip_timer, pressed, dt);
  update_double_jump_or_flip(s, c, cfg, pressed, fwd_uu, dt);
  if (!cfg.real_game)
    return;
  if (airborne && !touch.just_left)
    update_air_torque(s, c, inertia, full_control, true, f);
  else if (!touch.on_arena)
    apply_sticky_force(up(s), c.throttle, fwd_uu, f);
}

RSC_HD inline int count_contacts(const WheelFrames &fs) {
  int n = 0;
  for (int i = 0; i < 4; ++i)
    n += fs.f[i].contact ? 1 : 0;
  return n;
}

RSC_HD inline Controls clamp_controls(Controls c) {
  c.throttle = clamp1(c.throttle);
  c.steer = clamp1(c.steer);
  c.pitch = clamp1(c.pitch);
  c.yaw = clamp1(c.yaw);
  c.roll = clamp1(c.roll);
  return c;
}

RSC_HD inline void pre_tick_after_wheels(State &s, Controls in,
                                         const Config &cfg,
                                         const WheelFrames &fs, float dt,
                                         Forces &f) {
  const Controls c = clamp_controls(in);
  const Vec3 inertia = local_inertia(cfg);
  const bool pressed = c.jump && !s.last_jump();
  const int contacts = count_contacts(fs);
  const bool just_left = just_left_ground(s, cfg, contacts);
  s.is_on_ground = contacts >= 3;
  const float fwd_uu = dot(s.vel, forward(s)) * kBtToUu;
  update_wheels(s, fs, c, cfg, dt, contacts, fwd_uu, f);
  update_jump_and_air(s, c, inertia, cfg,
                      {contacts, touches_arena(fs), just_left}, pressed,
                      fwd_uu, s.world_normal, s.auto_flip_timer, dt, f);
  if (c.throttle != 0.f &&
      ((contacts > 0 && contacts < 4) || s.world_contact)) {
    update_auto_roll(s, fs, inertia, f, contacts);
  }
  s.world_contact = false;
  update_suspension(s, cfg, fs, dt);
  apply_friction_impulses(s, cfg, fs, dt);
  update_boost(s, c, dt, s.is_on_ground || just_left, f);
  if (s.car_contact_cooldown > 0.f) {
    s.car_contact_cooldown =
        s.car_contact_cooldown > dt ? s.car_contact_cooldown - dt : 0.f;
  }
  s.set_last_jump(c.jump);
}

struct DriveInput {
  Controls c;
  Vec3 inertia;
  float front_c = 1.f;
  float front_s = 0.f;
  float fwd_uu = 0.f;
  float throttle = 0.f;
};

struct WheelSums {
  int contacts = 0;
  bool on_arena = false;
  Vec3 normal;
  Vec3 susp_dvel;
  Vec3 susp_dang;
  Vec3 fric_dvel;
  Vec3 fric_dang;
};

struct RayTargets {
  const ball::BallState *ground_ball = nullptr;
  const State *cars = nullptr;
  int32_t self_idx = -1;
  int32_t num_cars = 0;
};

template <class Car>
RSC_HD inline DriveInput begin_drive(Car &s, Controls in, const Config &cfg,
                                     float dt) {
  DriveInput d;
  d.c = clamp_controls(in);
  d.inertia = local_inertia(cfg);
  drive_before_wheels(s, d.c, cfg, dt);
  d.front_c = std::cos(s.steer_angle);
  d.front_s = std::sin(s.steer_angle);
  d.fwd_uu = dot(s.vel, forward(s)) * kBtToUu;
  if (!cfg.real_game)
    update_handbrake(s, d.c, dt);
  d.throttle = wheel_throttle(s, d.c);
  return d;
}

template <class Car>
RSC_HD inline void add_wheel_impulses(const Car &s, Vec3 inertia,
                                      const WheelSpec &spec, const Wheel &w,
                                      const WheelFrame &fr, float dt,
                                      WheelSums &sums) {
  const float spring = (spec.rest_length - fr.suspension_length) *
                       kSuspensionStiffness * fr.clipped_inv;
  const float damp =
      fr.relative_vel < 0.f ? kDampingCompression : kDampingRelaxation;
  const float sf = (spring - damp * fr.relative_vel) * spec.force_scale;
  if (sf > 0.f) {
    const Vec3 rel = fr.contact_point - s.pos;
    const Vec3 imp = fr.contact_normal * (sf * dt + w.extra_pushback);
    sums.susp_dvel += imp * kInvMass;
    sums.susp_dang +=
        world_inv_inertia_apply(s.basis, inertia, cross(rel, imp));
  }
  if (!is_zero(fr.impulse)) {
    const Vec3 up_dir = up(s);
    const Vec3 offset = fr.contact_point - s.pos;
    const Vec3 rel = offset - up_dir * dot(up_dir, offset);
    const Vec3 imp = fr.impulse * dt;
    sums.fric_dvel += imp * kInvMass;
    sums.fric_dang +=
        world_inv_inertia_apply(s.basis, inertia, cross(rel, imp));
  }
}

template <class Car>
RSC_HD inline void drive_wheel(const Car &s, const DriveInput &d,
                               const Config &cfg, const ArenaView &arena,
                               int i, float dt, const RayTargets &targets,
                               const StaticRay *ray, Wheel &w,
                               WheelSums &sums) {
  const WheelSpec &spec = cfg.wheels.w[i];
  WheelFrame fr;
  int8_t hit_car = -1;
  wheel_frame(s, spec, i < 2 ? d.front_c : 1.f, i < 2 ? d.front_s : 0.f, fr);
  raycast_wheel(
      s, cfg, i, arena, w, fr,
      targets.ground_ball != nullptr ? &targets.ground_ball->pos : nullptr,
      targets.cars, targets.self_idx, targets.num_cars, &hit_car, ray);
  const State *dyn = nullptr;
  if (targets.cars != nullptr && hit_car >= 0)
    dyn = targets.num_cars == 1 ? targets.cars : &targets.cars[hit_car];
  if (cfg.real_game && fr.contact)
    update_single_wheel_friction(s, w, fr, d.throttle);
  calc_friction_impulse(s, d.inertia, w, fr, dyn, targets.ground_ball);
  if (!fr.contact)
    return;
  ++sums.contacts;
  sums.on_arena |= fr.on_arena;
  sums.normal += fr.contact_normal;
  if (!cfg.real_game)
    update_single_wheel_friction(s, w, fr, d.throttle);
  add_wheel_impulses(s, d.inertia, spec, w, fr, dt, sums);
}

template <class Car>
RSC_HD inline void finish_drive(Car &s, const DriveInput &d, const Config &cfg,
                                float dt, const WheelSums &sums,
                                Vec3 world_normal, float &auto_flip_timer,
                                Forces &f) {
  const Controls &c = d.c;
  const int contacts = sums.contacts;
  const bool pressed = c.jump && !s.last_jump();
  const bool just_left = just_left_ground(s, cfg, contacts);
  s.is_on_ground = contacts >= 3;
  if (!cfg.real_game) {
    update_drive_forces(s, c, d.throttle, contacts, d.fwd_uu);
    update_steering(s, c, abs_f(d.fwd_uu));
  }
  const Vec3 up_dir =
      is_zero(sums.normal) ? up(s) : safe_normalized(sums.normal);
  if (sums.on_arena)
    apply_sticky_force(up_dir, d.throttle, d.fwd_uu, f);
  update_jump_and_air(s, c, d.inertia, cfg,
                      {contacts, sums.on_arena, just_left}, pressed, d.fwd_uu,
                      world_normal, auto_flip_timer, dt, f);
  if (c.throttle != 0.f &&
      ((contacts > 0 && contacts < 4) || s.world_contact)) {
    update_auto_roll_dir(s, contacts > 0 ? up_dir : world_normal, d.inertia, f);
  }
  s.world_contact = false;
  s.vel += sums.susp_dvel;
  s.ang_vel += sums.susp_dang;
  s.vel += sums.fric_dvel;
  s.ang_vel += sums.fric_dang;
  update_boost(s, c, dt, s.is_on_ground || just_left, f);
  s.set_last_jump(c.jump);
}

template <class Car>
RSC_HD inline void
pre_tick_body(Car &s, Controls in, const Config &cfg, const ArenaView &arena,
              float dt, Forces &f, Vec3 world_normal, float &auto_flip_timer,
              const ball::BallState *ground_ball = nullptr,
              const State *cars = nullptr, int32_t self_idx = -1,
              int32_t num_cars = 0, const StaticRay *rays = nullptr) {
  const DriveInput d = begin_drive(s, in, cfg, dt);
  const RayTargets targets = {ground_ball, cars, self_idx, num_cars};
  WheelSums sums;
  RSC_NO_UNROLL
  for (int i = 0; i < 4; ++i) {
    drive_wheel(s, d, cfg, arena, i, dt, targets,
                rays != nullptr ? rays + i : nullptr, s.wheels[i], sums);
  }
  finish_drive(s, d, cfg, dt, sums, world_normal, auto_flip_timer, f);
}

RSC_HD inline void tick_contact_cooldown(State &s, float dt) {
  if (s.car_contact_cooldown > 0.f) {
    s.car_contact_cooldown =
        s.car_contact_cooldown > dt ? s.car_contact_cooldown - dt : 0.f;
  }
}

RSC_HD inline void pre_tick(State &s, Controls in, const Config &cfg,
                            const ArenaView &arena, float dt, Forces &f,
                            const ball::BallState *ground_ball = nullptr,
                            const State *cars = nullptr, int32_t self_idx = -1,
                            int32_t num_cars = 0,
                            const StaticRay *rays = nullptr) {
  pre_tick_body(s, in, cfg, arena, dt, f, s.world_normal, s.auto_flip_timer,
                ground_ball, cars, self_idx, num_cars, rays);
  tick_contact_cooldown(s, dt);
}

template <class Car>
RSC_HD inline void integrate_free(Car &s, const Config &cfg, Forces &f,
                                  float dt, Vec3 velocity_cache = Vec3{}) {
  f.force += Vec3{0.f, 0.f, kGravityZ} * kUuToBt * kMass;
  s.vel += f.force * (kInvMass * dt);
  s.ang_vel +=
      world_inv_inertia_apply(s.basis, local_inertia(cfg), f.torque) * dt;
  const float ang = length(s.ang_vel);
  if (ang * dt > kHalfPi)
    s.ang_vel = s.ang_vel * ((kHalfPi / dt) / ang);
  integrate_transform(s, dt);
  if (!is_zero(velocity_cache))
    s.vel += velocity_cache;
  finish_tick(s);
}

RSC_HD inline void step(State &s, const Controls &c, const Config &cfg,
                        const ArenaView &arena) {
  constexpr float dt = 1.f / 120.f;
  Forces f;
  pre_tick(s, c, cfg, arena, dt, f);
  integrate_free(s, cfg, f, dt);
}

} // namespace rsc::car
