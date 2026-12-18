#pragma once

#include "rsc/car_ray.h"
#include "rsc/car_state.h"

namespace rsc::car {

constexpr float kMaxSuspensionTravel = 12.f * kUuToBt;
constexpr float kSuspensionSubtraction = 0.05f;
constexpr float kSuspensionStiffness = 500.f;
constexpr float kDampingCompression = 25.f;
constexpr float kDampingRelaxation = 40.f;
constexpr float kContactErp = 0.2f;
constexpr float kBilateralDamping = 0.2f;
constexpr float kRollingFrictionScale = 113.73963f;
constexpr float kFrictionScale = kMass / 3.f;

RSC_HD inline Vec3 velocity_at(const State& s, Vec3 rel) {
  return s.vel + cross(s.ang_vel, rel);
}

RSC_HD inline void apply_impulse(State& s, Vec3 inertia, Vec3 impulse,
                                 Vec3 rel) {
  s.vel += impulse * kInvMass;
  s.ang_vel += world_inv_inertia_apply(s.basis, inertia, cross(rel, impulse));
}

RSC_HD inline float impulse_denominator(const State& s, Vec3 inertia, Vec3 rel,
                                        Vec3 normal) {
  const Vec3 c0 = cross(rel, normal);
  const Vec3 vec = cross(world_inv_inertia_apply(s.basis, inertia, c0), rel);
  return kInvMass + dot(normal, vec);
}

RSC_HD inline float extra_pushback(const State& s, Vec3 inertia,
                                   const WheelSpec& spec, const Wheel& w,
                                   const WheelFrame& fr) {
  const float up_dot = dot(fr.hard_point - fr.contact_point, up(s));
  const float thresh =
      (spec.rest_length + spec.radius) - kSuspensionSubtraction;
  if (!(up_dot < thresh)) return w.extra_pushback;
  const Vec3 rel = fr.contact_point - s.pos;
  const float rel_vel = dot(fr.contact_normal, velocity_at(s, rel));
  const float positional = kContactErp * -(up_dot - thresh) / (1.f / 120.f);
  const float denom = impulse_denominator(s, inertia, rel, fr.contact_normal);
  const float impulse = (positional + -rel_vel) * (1.f / denom);
  return (impulse < 0.f ? 0.f : impulse) / 4.f;
}

RSC_HD inline void wheel_frame(const State& s, const WheelSpec& spec,
                               const Wheel& w, WheelFrame& fr) {
  fr.hard_point = s.pos + apply(s.basis, spec.connection);
  const float c = std::cos(w.steer_angle);
  const float sn = std::sin(w.steer_angle);
  fr.lateral_dir = s.basis.c1 * c - s.basis.c0 * sn;
}

RSC_HD inline void raycast_wheel(const State& s, const Config& cfg, int i,
                                 const ArenaView& arena, Wheel& w,
                                 WheelFrame& fr, const Vec3* ball_pos = nullptr,
                                 const State* other = nullptr) {
  const WheelSpec& spec = cfg.wheels.w[i];
  const Vec3 dir = -up(s);
  const float travel = kMaxSuspensionTravel;
  const float length =
      spec.rest_length + travel + spec.radius - kSuspensionSubtraction;
  const Vec3 target = fr.hard_point + dir * length;
  RayHit hit;
  fr.contact =
      ray_arena(arena, fr.hard_point, target, hit, ball_pos, other, &cfg);
  fr.contact_point = fr.contact ? hit.point : target;
  if (!fr.contact) {
    fr.suspension_length = spec.rest_length + travel;
    fr.relative_vel = 0.f;
    fr.contact_normal = -dir;
    fr.clipped_inv = 1.f;
    w.extra_pushback = 0.f;
    return;
  }
  fr.contact_normal = hit.normal;
  const float trace = dot(fr.hard_point - fr.contact_point, up(s));
  const float lo = spec.rest_length - travel;
  const float hi = spec.rest_length + travel;
  const float len = trace - spec.radius;
  fr.suspension_length = len < lo ? lo : (len > hi ? hi : len);
  const float denom = dot(fr.contact_normal, up(s));
  const float proj =
      dot(fr.contact_normal, velocity_at(s, fr.contact_point - s.pos));
  fr.relative_vel = denom > 0.1f ? proj * (1.f / denom) : 0.f;
  fr.clipped_inv = denom > 0.1f ? 1.f / denom : 10.f;
  w.extra_pushback = extra_pushback(s, local_inertia(cfg), spec, w, fr);
}

RSC_HD inline float bilateral_impulse(const State& s, Vec3 inertia, Vec3 point,
                                      Vec3 axis) {
  const Vec3 rel = point - s.pos;
  const float rel_vel = dot(axis, velocity_at(s, rel));
  const Vec3 aj = apply_transposed(s.basis, cross(rel, axis));
  const float diag = kInvMass + aj.x * aj.x / inertia.x +
                     aj.y * aj.y / inertia.y + aj.z * aj.z / inertia.z;
  return -kBilateralDamping * rel_vel * (1.f / diag);
}

RSC_HD inline Vec3 safe_normalized(Vec3 v) {
  const float l2 = length2(v);
  return l2 >= FLT_EPSILON * FLT_EPSILON ? v / std::sqrt(l2)
                                         : Vec3{1.f, 0.f, 0.f};
}

RSC_HD inline float rolling_friction(const State& s, const Wheel& w,
                                     const WheelFrame& fr, Vec3 forward_dir) {
  if (w.engine_force != 0.f) return -w.engine_force / kFrictionScale;
  if (w.brake == 0.f) return 0.f;
  const float rel_vel =
      dot(velocity_at(s, fr.contact_point - s.pos), forward_dir);
  const float v = -rel_vel * kRollingFrictionScale;
  return v < -w.brake ? -w.brake : (v > w.brake ? w.brake : v);
}

RSC_HD inline void calc_friction_impulse(const State& s, Vec3 inertia,
                                         const Wheel& w, WheelFrame& fr) {
  if (!fr.contact) {
    fr.impulse = {};
    return;
  }
  const Vec3 n = fr.contact_normal;
  const Vec3 axle =
      safe_normalized(fr.lateral_dir - n * dot(fr.lateral_dir, n));
  const Vec3 forward_dir = safe_normalized(cross(n, axle));
  const float side = bilateral_impulse(s, inertia, fr.contact_point, axle);
  const float roll = rolling_friction(s, w, fr, forward_dir);
  const Vec3 total =
      forward_dir * roll * w.long_friction + axle * side * w.lat_friction;
  fr.impulse = total * kFrictionScale;
}

RSC_HD inline void update_suspension(State& s, const Config& cfg,
                                     const WheelFrames& fs, float dt) {
  const Vec3 inertia = local_inertia(cfg);
  float force[4];
  for (int i = 0; i < 4; ++i) {
    const WheelFrame& fr = fs.f[i];
    force[i] = 0.f;
    if (!fr.contact) continue;
    const float spring = (cfg.wheels.w[i].rest_length - fr.suspension_length) *
                         kSuspensionStiffness * fr.clipped_inv;
    const float damp =
        fr.relative_vel < 0.f ? kDampingCompression : kDampingRelaxation;
    const float f =
        (spring - damp * fr.relative_vel) * cfg.wheels.w[i].force_scale;
    force[i] = f < 0.f ? 0.f : f;
  }
  for (int i = 0; i < 4; ++i) {
    if (force[i] == 0.f) continue;
    const WheelFrame& fr = fs.f[i];
    const Vec3 rel = fr.contact_point - s.pos;
    const float scale = force[i] * dt + s.wheels[i].extra_pushback;
    apply_impulse(s, inertia, fr.contact_normal * scale, rel);
  }
}

RSC_HD inline void apply_friction_impulses(State& s, const Config& cfg,
                                           const WheelFrames& fs, float dt) {
  const Vec3 inertia = local_inertia(cfg);
  const Vec3 up_dir = up(s);
  for (int i = 0; i < 4; ++i) {
    const WheelFrame& fr = fs.f[i];
    if (is_zero(fr.impulse)) continue;
    const Vec3 offset = fr.contact_point - s.pos;
    const Vec3 rel = offset - up_dir * dot(up_dir, offset);
    apply_impulse(s, inertia, fr.impulse * dt, rel);
  }
}

RSC_HD inline void vehicle_first(State& s, const Config& cfg,
                                 const ArenaView& arena, WheelFrames& fs,
                                 const Vec3* ball_pos = nullptr,
                                 const State* other = nullptr) {
  const Vec3 inertia = local_inertia(cfg);
  for (int i = 0; i < 4; ++i) {
    wheel_frame(s, cfg.wheels.w[i], s.wheels[i], fs.f[i]);
  }
  for (int i = 0; i < 4; ++i) {
    raycast_wheel(s, cfg, i, arena, s.wheels[i], fs.f[i], ball_pos, other);
  }
  for (int i = 0; i < 4; ++i) {
    calc_friction_impulse(s, inertia, s.wheels[i], fs.f[i]);
  }
}

}  // namespace rsc::car
