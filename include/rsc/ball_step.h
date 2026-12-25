#pragma once

#include <cmath>

#include "rsc/arena_view.h"
#include "rsc/ball_contacts.h"
#include "rsc/ball_gather.h"
#include "rsc/ball_solver.h"
#include "rsc/ball_state.h"
#include "rsc/hd.h"
#include "rsc/pair_solver.h"
#include "rsc/vec3.h"

namespace rsc::ball {

constexpr float kGravityZ = -650.f;
constexpr float kDrag = 0.03f;
constexpr float kMaxSpeed = 6000.f;
constexpr float kMaxAngSpeed = 6.f;

struct StepStats {
  int32_t contacts = 0;
  int32_t overflow = 0;
};

constexpr float kGoalThresholdY = 5124.25f;
constexpr float kBallRadiusUu = 91.25f;

RSC_HD inline bool is_scored(const BallState &s) {
  const float y = s.pos.y * kBtToUu;
  return (y < 0.f ? -y : y) > (kGoalThresholdY + kBallRadiusUu);
}

template <class Sys>
RSC_HD inline void add_ball_world_rows(Sys &sys, const ListPoint *pts,
                                       int32_t num_pts, Vec3 ball_pos) {
  Vec3 total_n;
  float total_dist = 0.f;
  for (int32_t i = 0; i < num_pts; ++i) {
    const ListPoint &cp = pts[i];
    const Vec3 rel_pos = cp.world_a - ball_pos;
    const auto row =
        solve::make_contact(sys, 0, -1, cp.normal, rel_pos, Vec3{}, cp.dist,
                            kFriction, kRestitution, true);
    solve::add_contact(sys, row, cp.normal, rel_pos, Vec3{}, false);
    total_n += cp.normal;
    total_dist += length(rel_pos);
  }
  if (num_pts == 0)
    return;
  const float count = static_cast<float>(num_pts);
  const float dist = total_dist / count;
  const Vec3 n = total_n / count;
  const Vec3 rel_pos = n * -dist;
  const auto row = solve::make_contact(sys, 0, -1, n, rel_pos, Vec3{}, dist,
                                       kFriction, kRestitution, false);
  solve::add_contact(sys, row, n, rel_pos, Vec3{}, true);
}

template <class Sys>
RSC_HD inline void add_ball_world_rows(Sys &sys, const ContactList &list,
                                       Vec3 ball_pos) {
  add_ball_world_rows(sys, list.pts, list.count, ball_pos);
}

RSC_HD inline bool is_asleep(const BallState &s) {
  return is_zero(s.vel) && is_zero(s.ang_vel);
}

RSC_HD inline void apply_drag(BallState &s) {
  s.vel = s.vel * std::pow(1.f - kDrag, kDt);
  s.ang_vel = s.ang_vel * std::pow(1.f - 0.f, kDt);
}

RSC_HD inline void setup_body(solve::Body &body, const BallState &s,
                              bool asleep) {
  body.inv_mass = 1.f / kMass;
  body.inv_inertia = solve::diagonal(1.f / (0.4f * kMass * kRadius * kRadius));
  if (!asleep) {
    const Vec3 gravity = Vec3{0.f, 0.f, kGravityZ} * kUuToBt;
    body.ext_lin = (gravity * (1.f / body.inv_mass)) * body.inv_mass * kDt;
  }
  body.lin = s.vel;
  body.ang = s.ang_vel;
}

RSC_HD inline void finish_tick(BallState &s, Vec3 velocity_cache = Vec3{}) {
  if (!is_zero(velocity_cache))
    s.vel += velocity_cache;
  const float max_speed = kMaxSpeed * kUuToBt;
  if (length2(s.vel) > max_speed * max_speed) {
    s.vel = normalized(s.vel) * max_speed;
  }
  if (length2(s.ang_vel) > kMaxAngSpeed * kMaxAngSpeed) {
    s.ang_vel = normalized(s.ang_vel) * kMaxAngSpeed;
  }
}

RSC_HD inline void integrate_free(BallState &s) {
  s.vel.z += kGravityZ * kUuToBt * kDt;
  s.pos = s.pos + s.vel * kDt;
  finish_tick(s);
}

RSC_HD inline void write_back(BallState &s, solve::Body &body,
                              Vec3 velocity_cache = Vec3{}) {
  body.lin += body.dlin;
  body.ang += body.dang;
  if (!is_zero(body.push) || !is_zero(body.turn)) {
    s.pos = s.pos + body.push * kDt;
  }
  s.vel = body.lin + body.ext_lin;
  s.ang_vel = body.ang + body.ext_ang;
  s.pos = s.pos + s.vel * kDt;
  finish_tick(s, velocity_cache);
}

template <class Sys>
RSC_HD inline int32_t solve_ball_world_points(BallState &s,
                                              const ListPoint *pts,
                                              int32_t num_pts, Sys &sys) {
  solve::reset_first_body(sys);
  setup_body(sys.bodies[0], s, false);
  add_ball_world_rows(sys, pts, num_pts, s.pos);
  const int32_t dropped = sys.dropped;
  solve::solve(sys);
  write_back(s, sys.bodies[0]);
  return dropped;
}

// Register-only specialization of solve_ball_world_points for a single flat
// floor contact (normal = +Z, world_a = (pos.x, pos.y, 0)), avoiding the
// SystemT<1, 2, 1> stack allocation inside hot kernels.
RSC_HD inline void solve_ball_floor_fast(BallState &s, const ListPoint &cp) {
  constexpr float inv_mass = 1.f / kMass;
  constexpr float inv_inertia = 1.f / (0.4f * kMass * kRadius * kRadius);
  const Vec3 gravity = Vec3{0.f, 0.f, kGravityZ} * kUuToBt;
  const Vec3 ext_lin = (gravity * (1.f / inv_mass)) * inv_mass * kDt;
  Vec3 lin = s.vel;
  Vec3 ang = s.ang_vel;

  const Vec3 n = cp.normal;
  const Vec3 rel0 = cp.world_a - s.pos;
  const float jac0 = 1.f / inv_mass;
  const float pos_err =
      cp.dist > 0.f ? 0.f : -cp.dist * solve::kErp2 * (1.f / kDt);
  const float rhs_pen0 = pos_err * jac0;

  const float dist1 = length(rel0);
  const Vec3 rel1 = n * -dist1;
  const float jac1 = 1.f / inv_mass;
  const float vel1_rb = dot(n, lin);
  const float vel1_ext = dot(n, ext_lin);
  float rest = std::fabs(vel1_rb) < solve::kRestitutionThreshold
                   ? 0.f
                   : kRestitution * -vel1_rb;
  if (rest <= 0.f)
    rest = 0.f;
  const float rhs1 = (rest - (vel1_rb + vel1_ext)) * jac1;

  const Vec3 v_pt = lin + ext_lin + cross(ang, rel1);
  const Vec3 lat = v_pt - n * dot(n, v_pt);
  const float lat2 = length2(lat);
  const Vec3 f_dir =
      lat2 > kSimdEpsilon ? lat * (1.f / std::sqrt(lat2)) : plane_space_p(n);
  const Vec3 ft1 = cross(rel1, f_dir);
  const Vec3 fc1 = ft1 * inv_inertia;
  const float f_jac = 1.f / (inv_mass + dot(f_dir, cross(fc1, rel1)));
  const float f_rhs =
      (0.f - (dot(f_dir, lin + ext_lin) + dot(ft1, ang))) * f_jac;

  Vec3 push{};
  if (rhs_pen0 != 0.f) {
    float applied_push = 0.f;
#if defined(__CUDACC__)
#pragma unroll 1
#endif
    for (int32_t it = 0; it < solve::kIterations; ++it) {
      const float dv1 = dot(n, push);
      float delta = rhs_pen0 - dv1 * jac0;
      const float sum = applied_push + delta;
      if (sum < 0.f) {
        delta = -applied_push;
        applied_push = 0.f;
      } else {
        applied_push = sum;
      }
      push += (n * inv_mass) * delta;
      if (delta == 0.f)
        break;
    }
  }

  Vec3 dlin{};
  Vec3 dang{};
  float n_applied = 0.f;
  float f_applied = 0.f;
#if defined(__CUDACC__)
#pragma unroll 1
#endif
  for (int32_t it = 0; it < solve::kIterations; ++it) {
    {
      const float dv1 = dot(n, dlin);
      float delta = rhs1 - dv1 * jac1;
      const float sum = n_applied + delta;
      if (sum < 0.f) {
        delta = -n_applied;
        n_applied = 0.f;
      } else {
        n_applied = sum;
      }
      dlin += (n * inv_mass) * delta;
    }
    if (n_applied > 0.f) {
      const float limit = kFriction * n_applied;
      const float dv1 = dot(f_dir, dlin) + dot(ft1, dang);
      float delta = f_rhs - dv1 * f_jac;
      const float sum = f_applied + delta;
      if (sum < -limit) {
        delta = -limit - f_applied;
        f_applied = -limit;
      } else if (sum > limit) {
        delta = limit - f_applied;
        f_applied = limit;
      } else {
        f_applied = sum;
      }
      dlin += (f_dir * inv_mass) * delta;
      dang += fc1 * delta;
    }
  }

  lin += dlin;
  ang += dang;
  if (!is_zero(push))
    s.pos = s.pos + push * kDt;
  s.vel = lin + ext_lin;
  s.ang_vel = ang;
  s.pos = s.pos + s.vel * kDt;
  finish_tick(s);
}

template <class Sys>
RSC_HD inline int32_t
solve_ball_world_into_sys(BallState &s, const ContactList &list, Sys &sys) {
  return solve_ball_world_points(s, list.pts, list.count, sys);
}

RSC_HD inline int32_t solve_ball_world_into(BallState &s,
                                            const ContactList &list,
                                            solve::SystemT<1, 17, 1> &sys) {
  return solve_ball_world_into_sys(s, list, sys);
}

RSC_HD inline int32_t solve_ball_world(BallState &s, const ContactList &list) {
  solve::SystemT<1, 17, 1> sys;
  return solve_ball_world_into(s, list, sys);
}

template <class Sys>
RSC_HD inline StepStats step_into_sys(BallState &s, const ArenaView &arena,
                                      const BroadphaseView &bp,
                                      ContactList &list, Sys &sys) {
  StepStats stats;
  if (is_asleep(s))
    return stats;
  apply_drag(s);
  gather_contacts(arena, bp, s.pos, list);
  stats.contacts = list.count;
  stats.overflow = list.overflow;
  if (list.count == 0) {
    integrate_free(s);
    return stats;
  }
  stats.overflow += solve_ball_world_into_sys(s, list, sys);
  return stats;
}

RSC_HD inline StepStats step_into(BallState &s, const ArenaView &arena,
                                  const BroadphaseView &bp, ContactList &list,
                                  solve::SystemT<1, 17, 1> &sys) {
  return step_into_sys(s, arena, bp, list, sys);
}

RSC_HD inline StepStats step(BallState &s, const ArenaView &arena,
                             const BroadphaseView &bp, ContactList &list) {
  solve::SystemT<1, 17, 1> sys;
  return step_into(s, arena, bp, list, sys);
}

RSC_HD inline StepStats step(BallState &s, const ArenaView &arena,
                             const BroadphaseView &bp) {
  ContactList list;
  return step(s, arena, bp, list);
}

} // namespace rsc::ball
