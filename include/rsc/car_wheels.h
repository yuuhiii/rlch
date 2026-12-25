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

template <class Car> RSC_HD inline Vec3 velocity_at(const Car &s, Vec3 rel) {
  return s.vel + cross(s.ang_vel, rel);
}

template <class Car>
RSC_HD inline void apply_impulse(Car &s, Vec3 inertia, Vec3 impulse, Vec3 rel) {
  s.vel += impulse * kInvMass;
  s.ang_vel += world_inv_inertia_apply(s.basis, inertia, cross(rel, impulse));
}

template <class Car>
RSC_HD inline float impulse_denominator(const Car &s, Vec3 inertia, Vec3 rel,
                                        Vec3 normal) {
  const Vec3 c0 = cross(rel, normal);
  const Vec3 vec = cross(world_inv_inertia_apply(s.basis, inertia, c0), rel);
  return kInvMass + dot(normal, vec);
}

template <class Car>
RSC_HD inline float extra_pushback(const Car &s, Vec3 inertia,
                                   const WheelSpec &spec, const Wheel &w,
                                   const WheelFrame &fr) {
  const float up_dot = dot(fr.hard_point - fr.contact_point, up(s));
  const float thresh =
      (spec.rest_length + spec.radius) - kSuspensionSubtraction;
  if (!(up_dot < thresh))
    return w.extra_pushback;
  const Vec3 rel = fr.contact_point - s.pos;
  const float rel_vel = dot(fr.contact_normal, velocity_at(s, rel));
  const float positional = kContactErp * -(up_dot - thresh) / (1.f / 120.f);
  const float denom = impulse_denominator(s, inertia, rel, fr.contact_normal);
  const float impulse = (positional + -rel_vel) * (1.f / denom);
  return (impulse < 0.f ? 0.f : impulse) / 4.f;
}

template <class Car>
RSC_HD inline void wheel_frame(const Car &s, const WheelSpec &spec, float c,
                               float sn, WheelFrame &fr) {
  fr.hard_point = s.pos + apply(s.basis, spec.connection);
  fr.lateral_dir = s.basis.c1 * c - s.basis.c0 * sn;
}

template <class Car>
RSC_HD inline void wheel_frame(const Car &s, const WheelSpec &spec, int i,
                               WheelFrame &fr) {
  const float a = i < 2 ? s.steer_angle : 0.f;
  wheel_frame(s, spec, std::cos(a), std::sin(a), fr);
}

RSC_HD inline float wheel_ray_length(const WheelSpec &spec) {
  return spec.rest_length + kMaxSuspensionTravel + spec.radius -
         kSuspensionSubtraction;
}

template <class Car>
RSC_HD inline Vec3 wheel_ray_target(const Car &s, const WheelSpec &spec,
                                    Vec3 hard_point) {
  return hard_point + -up(s) * wheel_ray_length(spec);
}

template <int32_t MaxC>
RSC_HD inline void cast_wheel_rays(const State *cars, int32_t num_cars,
                                   const Config &cfg, const ArenaView &arena,
                                   StaticRay rays[MaxC * 4]) {
  RSC_NO_UNROLL
  for (int32_t r = 0; r < num_cars * 4; ++r) {
    const State &s = cars[r / 4];
    if (s.is_demoed)
      continue;
    const WheelSpec &spec = cfg.wheels.w[r % 4];
    const Vec3 hard_point = s.pos + apply(s.basis, spec.connection);
    begin_static_ray(arena, hard_point, wheel_ray_target(s, spec, hard_point),
                     rays[r]);
  }
  scan_static_rays(arena, rays, num_cars * 4);
}

template <class Car>
RSC_HD inline void
raycast_wheel(const Car &s, const Config &cfg, int i, const ArenaView &arena,
              Wheel &w, WheelFrame &fr, const Vec3 *ball_pos = nullptr,
              const State *cars = nullptr, int32_t self_idx = -1,
              int32_t num_cars = 0, int8_t *hit_car = nullptr,
              const StaticRay *rays = nullptr) {
  const WheelSpec &spec = cfg.wheels.w[i];
  const Vec3 dir = -up(s);
  const float travel = kMaxSuspensionTravel;
  const Vec3 target = wheel_ray_target(s, spec, fr.hard_point);
  RayHit hit;
  fr.contact = ray_arena_multi(arena, fr.hard_point, target, hit, ball_pos,
                               cars, self_idx, num_cars, &cfg,
                               rays != nullptr ? rays + i : nullptr);
  fr.hit_other = fr.contact && hit.hit_other;
  if (hit_car != nullptr)
    *hit_car = fr.hit_other ? hit.hit_car : -1;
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
  w.extra_pushback =
      hit.is_static ? extra_pushback(s, local_inertia(cfg), spec, w, fr) : 0.f;
}

template <class Car>
RSC_HD inline float body_diag_inv(const Car &s, Vec3 inertia, Vec3 rel,
                                  Vec3 axis) {
  const Vec3 aj = apply_transposed(s.basis, cross(rel, axis));
  return kInvMass + aj.x * aj.x / inertia.x + aj.y * aj.y / inertia.y +
         aj.z * aj.z / inertia.z;
}

template <class Car>
RSC_HD inline float bilateral_impulse(const Car &s, Vec3 inertia, Vec3 point,
                                      Vec3 axis, const State *other = nullptr) {
  const Vec3 rel1 = point - s.pos;
  Vec3 v_rel = velocity_at(s, rel1);
  float diag = body_diag_inv(s, inertia, rel1, axis);
  if (other != nullptr) {
    const Vec3 rel2 = point - other->pos;
    v_rel = v_rel - velocity_at(*other, rel2);
    diag += body_diag_inv(*other, inertia, rel2, axis);
  }
  return -kBilateralDamping * dot(axis, v_rel) * (1.f / diag);
}

RSC_HD inline Vec3 safe_normalized(Vec3 v) {
  const float l2 = length2(v);
  return l2 >= FLT_EPSILON * FLT_EPSILON ? v / std::sqrt(l2)
                                         : Vec3{1.f, 0.f, 0.f};
}

template <class Car>
RSC_HD inline float rolling_friction(const Car &s, const WheelFrame &fr,
                                     Vec3 forward_dir,
                                     const State *other = nullptr) {
  if (s.engine_force != 0.f)
    return -s.engine_force / kFrictionScale;
  if (s.brake == 0.f)
    return 0.f;
  const Vec3 rel = fr.contact_point - s.pos;
  Vec3 v_rel = velocity_at(s, rel);
  if (other != nullptr)
    v_rel = v_rel - velocity_at(*other, rel);
  const float rel_vel = dot(v_rel, forward_dir);
  const float v = -rel_vel * kRollingFrictionScale;
  return v < -s.brake ? -s.brake : (v > s.brake ? s.brake : v);
}

template <class Car>
RSC_HD inline void calc_friction_impulse(const Car &s, Vec3 inertia,
                                         const Wheel &w, WheelFrame &fr,
                                         const State *other = nullptr) {
  if (!fr.contact) {
    fr.impulse = {};
    return;
  }
  const Vec3 n = fr.contact_normal;
  const Vec3 axle =
      safe_normalized(fr.lateral_dir - n * dot(fr.lateral_dir, n));
  const Vec3 forward_dir = safe_normalized(cross(n, axle));
  const State *dyn = fr.hit_other ? other : nullptr;
  const float side = bilateral_impulse(s, inertia, fr.contact_point, axle, dyn);
  const float roll = rolling_friction(s, fr, forward_dir, dyn);
  const Vec3 total =
      forward_dir * roll * w.long_friction + axle * side * w.lat_friction;
  fr.impulse = total * kFrictionScale;
}

RSC_HD inline void update_suspension(State &s, const Config &cfg,
                                     const WheelFrames &fs, float dt) {
  const Vec3 inertia = local_inertia(cfg);
  float force[4];
#if defined(__CUDACC__)
#pragma unroll 1
#endif
  for (int i = 0; i < 4; ++i) {
    const WheelFrame &fr = fs.f[i];
    force[i] = 0.f;
    if (!fr.contact)
      continue;
    const float spring = (cfg.wheels.w[i].rest_length - fr.suspension_length) *
                         kSuspensionStiffness * fr.clipped_inv;
    const float damp =
        fr.relative_vel < 0.f ? kDampingCompression : kDampingRelaxation;
    const float f =
        (spring - damp * fr.relative_vel) * cfg.wheels.w[i].force_scale;
    force[i] = f < 0.f ? 0.f : f;
  }
#if defined(__CUDACC__)
#pragma unroll 1
#endif
  for (int i = 0; i < 4; ++i) {
    if (force[i] == 0.f)
      continue;
    const WheelFrame &fr = fs.f[i];
    const Vec3 rel = fr.contact_point - s.pos;
    const float scale = force[i] * dt + s.wheels[i].extra_pushback;
    apply_impulse(s, inertia, fr.contact_normal * scale, rel);
  }
}

RSC_HD inline void apply_friction_impulses(State &s, const Config &cfg,
                                           const WheelFrames &fs, float dt) {
  const Vec3 inertia = local_inertia(cfg);
  const Vec3 up_dir = up(s);
#if defined(__CUDACC__)
#pragma unroll 1
#endif
  for (int i = 0; i < 4; ++i) {
    const WheelFrame &fr = fs.f[i];
    if (is_zero(fr.impulse))
      continue;
    const Vec3 offset = fr.contact_point - s.pos;
    const Vec3 rel = offset - up_dir * dot(up_dir, offset);
    apply_impulse(s, inertia, fr.impulse * dt, rel);
  }
}

RSC_HD inline void vehicle_first(State &s, const Config &cfg,
                                 const ArenaView &arena, WheelFrames &fs,
                                 const Vec3 *ball_pos = nullptr,
                                 const State *cars = nullptr,
                                 int32_t self_idx = -1, int32_t num_cars = 0) {
  const Vec3 inertia = local_inertia(cfg);
  const float front_c = std::cos(s.steer_angle);
  const float front_s = std::sin(s.steer_angle);
#if defined(__CUDACC__)
#pragma unroll 1
#endif
  for (int i = 0; i < 4; ++i) {
    int8_t hit_car = -1;
    wheel_frame(s, cfg.wheels.w[i], i < 2 ? front_c : 1.f,
                i < 2 ? front_s : 0.f, fs.f[i]);
    raycast_wheel(s, cfg, i, arena, s.wheels[i], fs.f[i], ball_pos, cars,
                  self_idx, num_cars, &hit_car);
    const State *dyn =
        (cars != nullptr && hit_car >= 0) ? &cars[hit_car] : nullptr;
    calc_friction_impulse(s, inertia, s.wheels[i], fs.f[i], dyn);
  }
}

} // namespace rsc::car
