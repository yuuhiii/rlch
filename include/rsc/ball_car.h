#pragma once

#include <cmath>
#include <cstdint>

#include "rsc/ball_step.h"
#include "rsc/car_car.h"
#include "rsc/car_drive.h"
#include "rsc/car_mesh.h"
#include "rsc/car_world.h"
#include "rsc/hd.h"
#include "rsc/pair_solver.h"
#include "rsc/vec3.h"

namespace rsc::pair {

constexpr float kCarBallFriction = 2.f;
constexpr float kCarBallRestitution = 0.f;
constexpr float kExtraZScale = 0.35f;
constexpr float kExtraForwardScale = 0.65f;
constexpr float kExtraMaxDeltaVel = 4600.f;
constexpr float kExtraForceScale = 1.f;

struct HitContact {
  bool valid = false;
  Vec3 normal;
  Vec3 pos_car;
  Vec3 pos_ball;
  float depth = 0.f;
};

RSC_HD inline float clamp_to(float v, float lo, float hi) {
  v = v < hi ? v : hi;
  return v > lo ? v : lo;
}

RSC_HD inline float box_penetration(Vec3 half, Vec3 rel, Vec3 &closest,
                                    Vec3 &normal) {
  float face = half.x - rel.x;
  float best = face;
  closest.x = half.x;
  normal = {1.f, 0.f, 0.f};
  face = half.x + rel.x;
  if (face < best) {
    best = face;
    closest = rel;
    closest.x = -half.x;
    normal = {-1.f, 0.f, 0.f};
  }
  face = half.y - rel.y;
  if (face < best) {
    best = face;
    closest = rel;
    closest.y = half.y;
    normal = {0.f, 1.f, 0.f};
  }
  face = half.y + rel.y;
  if (face < best) {
    best = face;
    closest = rel;
    closest.y = -half.y;
    normal = {0.f, -1.f, 0.f};
  }
  face = half.z - rel.z;
  if (face < best) {
    best = face;
    closest = rel;
    closest.z = half.z;
    normal = {0.f, 0.f, 1.f};
  }
  face = half.z + rel.z;
  if (face < best) {
    best = face;
    closest = rel;
    closest.z = -half.z;
    normal = {0.f, 0.f, -1.f};
  }
  return best;
}

RSC_HD inline HitContact sphere_vs_car(Vec3 ball_pos, const car::State &c,
                                       const car::Config &cfg) {
  HitContact hc;
  const car::BoxDims d = car::box_dims(cfg);
  const Vec3 center = c.pos + car::apply(c.basis, cfg.hitbox_offset * kUuToBt);
  const Vec3 rel = car::apply_transposed(c.basis, ball_pos - center);
  Vec3 closest = {clamp_to(rel.x, -d.core.x, d.core.x),
                  clamp_to(rel.y, -d.core.y, d.core.y),
                  clamp_to(rel.z, -d.core.z, d.core.z)};
  const float intersection = ball::kRadius + d.margin;
  const float contact_dist = intersection + ball::breaking_threshold();
  Vec3 normal = rel - closest;
  const float dist2 = length2(normal);
  if (dist2 > contact_dist * contact_dist)
    return hc;
  float distance;
  if (dist2 <= ball::kSimdEpsilon) {
    distance = -box_penetration(d.core, rel, closest, normal);
  } else {
    distance = std::sqrt(dist2);
    normal = normal * (1.f / distance);
  }
  const Vec3 point_local = closest + normal * d.margin;
  const float depth = distance - intersection;
  if (depth > ball::breaking_threshold())
    return hc;
  const Vec3 point_world = center + car::apply(c.basis, point_local);
  const Vec3 normal_world = car::apply(c.basis, normal);
  hc.valid = true;
  hc.normal = -normal_world;
  hc.pos_car = point_world;
  hc.pos_ball = point_world + normal_world * depth;
  hc.depth = depth;
  return hc;
}

RSC_HD inline Vec3 divide_normalized(Vec3 v) {
  const float len = length(v);
  if (len > FLT_EPSILON * FLT_EPSILON) {
    return {v.x / len, v.y / len, v.z / len};
  }
  return Vec3{};
}

RSC_HD inline Vec3 hit_velocity(const car::State &c, Vec3 ball_pos,
                                Vec3 ball_vel, uint32_t tick,
                                uint32_t &last_tick) {
  const bool ready = (tick > last_tick + 1u) || (last_tick > tick);
  if (!ready)
    return Vec3{};
  last_tick = tick;
  const Vec3 fwd = c.basis.c0;
  const Vec3 rel_pos = (ball_pos - c.pos) * kBtToUu;
  const Vec3 rel_vel = (ball_vel - c.vel) * kBtToUu;
  const float len = length(rel_vel);
  const float rel_speed = len < kExtraMaxDeltaVel ? len : kExtraMaxDeltaVel;
  if (!(rel_speed > 0.f))
    return Vec3{};
  Vec3 hit_dir =
      divide_normalized(Vec3{rel_pos.x, rel_pos.y, rel_pos.z * kExtraZScale});
  const Vec3 adjust = fwd * dot(hit_dir, fwd) * (1.f - kExtraForwardScale);
  hit_dir = divide_normalized(hit_dir - adjust);
  const car::CurvePoint curve[] = {
      {0.f, 0.65f}, {500.f, 0.65f}, {2300.f, 0.55f}, {4600.f, 0.30f}};
  const float factor = car::eval_curve(curve, rel_speed);
  const Vec3 added = ((hit_dir * rel_speed) * factor) * kExtraForceScale;
  return added * kUuToBt;
}

RSC_HD inline solve::Tensor car_inv_inertia(const car::State &c,
                                            const car::Config &cfg) {
  const Vec3 inertia = car::local_inertia(cfg);
  const Vec3 ex =
      car::world_inv_inertia_apply(c.basis, inertia, {1.f, 0.f, 0.f});
  const Vec3 ey =
      car::world_inv_inertia_apply(c.basis, inertia, {0.f, 1.f, 0.f});
  const Vec3 ez =
      car::world_inv_inertia_apply(c.basis, inertia, {0.f, 0.f, 1.f});
  return {{ex.x, ey.x, ez.x}, {ex.y, ey.y, ez.y}, {ex.z, ey.z, ez.z}};
}

RSC_HD inline void setup_car_body(solve::Body &body, const car::State &c,
                                  const car::Config &cfg, car::Forces &f) {
  constexpr float dt = 1.f / 120.f;
  f.force += Vec3{0.f, 0.f, car::kGravityZ} * kUuToBt * car::kMass;
  body.inv_mass = car::kInvMass;
  body.inv_inertia = car_inv_inertia(c, cfg);
  body.ext_lin = (f.force * car::kInvMass) * dt;
  body.ext_ang = solve::apply(body.inv_inertia, f.torque) * dt;
  body.lin = c.vel;
  body.ang = c.ang_vel;
}

RSC_HD inline void write_back_car(car::State &c, solve::Body &body,
                                  Vec3 velocity_cache = Vec3{}) {
  constexpr float dt = 1.f / 120.f;
  body.lin += body.dlin;
  body.ang += body.dang;
  if (!is_zero(body.push) || !is_zero(body.turn)) {
    car::integrate_pose(c.pos, c.basis, body.push, body.turn * solve::kTurnErp,
                        dt);
  }
  c.vel = body.lin + body.ext_lin;
  c.ang_vel = body.ang + body.ext_ang;
  const float ang = length(c.ang_vel);
  if (ang * dt > car::kHalfPi) {
    c.ang_vel = c.ang_vel * ((car::kHalfPi / dt) / ang);
  }
  car::integrate_transform(c, dt);
  if (!is_zero(velocity_cache))
    c.vel += velocity_cache;
  car::finish_tick(c);
}

template <class Sys>
RSC_HD inline void add_car_world_rows(Sys &sys, int32_t car_index,
                                      car::State &c,
                                      const world::CarContacts &world_list) {
  for (int32_t i = 0; i < world_list.count; ++i) {
    const world::CarContact &wc = world_list.pts[i];
    const Vec3 rel = wc.point - c.pos;
    const auto row = solve::make_contact(
        sys, car_index, -1, wc.normal, rel, Vec3{}, wc.depth,
        world::kCarWorldFriction, world::kCarWorldRestitution, false);
    solve::add_contact(sys, row, wc.normal, rel, Vec3{}, true);
    c.world_contact = true;
    c.world_normal = wc.normal;
  }
}

RSC_HD inline void step_with_hit(ball::BallState &b, car::State &c,
                                 car::Forces &f, const car::Config &cfg,
                                 const HitContact &hc, const ArenaView &arena,
                                 const BroadphaseView &bp,
                                 const world::CarContacts &world_list,
                                 ball::ContactList &list, uint32_t tick) {
  const bool asleep = ball::is_asleep(b);
  ball::apply_drag(b);
  const Vec3 cache = hit_velocity(c, b.pos, b.vel, tick, c.last_extra_tick);
  ball::gather_contacts(arena, bp, b.pos, list);

  solve::SystemT<2, 26, 10> sys;
  ball::setup_body(sys.bodies[0], b, asleep);
  setup_car_body(sys.bodies[1], c, cfg, f);
  const Vec3 rel_car = hc.pos_car - c.pos;
  const Vec3 rel_ball = hc.pos_ball - b.pos;
  const auto row =
      solve::make_contact(sys, 1, 0, hc.normal, rel_car, rel_ball, hc.depth,
                          kCarBallFriction, kCarBallRestitution, false);
  solve::add_contact(sys, row, hc.normal, rel_car, rel_ball, true);
  add_car_world_rows(sys, 1, c, world_list);
  if (!asleep)
    ball::add_ball_world_rows(sys, list, b.pos);
  solve::solve(sys);
  ball::write_back(b, sys.bodies[0], cache);
  write_back_car(c, sys.bodies[1]);
}

RSC_HD inline void step_car_world(car::State &c, car::Forces &f,
                                  const car::Config &cfg,
                                  const world::CarContacts &world_list) {
  solve::SystemT<1, 8, 8> sys;
  setup_car_body(sys.bodies[0], c, cfg, f);
  add_car_world_rows(sys, 0, c, world_list);
  solve::solve(sys);
  write_back_car(c, sys.bodies[0]);
}

RSC_HD inline void step(ball::BallState &b, car::State &c,
                        const car::Controls &controls, const car::Config &cfg,
                        const ArenaView &arena, const BroadphaseView &bp,
                        ball::ContactList &list, uint32_t tick) {
  constexpr float dt = 1.f / 120.f;
  {
    car::Forces f;
    car::pre_tick(c, controls, cfg, arena, dt, f);
    const HitContact hc = sphere_vs_car(b.pos, c, cfg);
    world::CarContacts world_list;
    world::gather_car_world(c, cfg, arena, bp, world_list);
    if (hc.valid) {
      step_with_hit(b, c, f, cfg, hc, arena, bp, world_list, list, tick);
      return;
    }
    if (world_list.count > 0) {
      step_car_world(c, f, cfg, world_list);
    } else {
      car::integrate_free(c, cfg, f, dt);
    }
  }
  ball::step(b, arena, bp, list);
}

template <int32_t MaxC = 2> struct StepEventsT {
  bool touch[MaxC] = {};
  bool bump[MaxC] = {};
  bool demo[MaxC] = {};
};

using StepEvents = StepEventsT<2>;

template <int32_t MaxC> struct MatchSysTraits {
  static constexpr int32_t kMaxRows = MaxC <= 2 ? 32 : (MaxC <= 4 ? 48 : 64);
  static constexpr int32_t kMaxFrictions =
      MaxC <= 2 ? 18 : (MaxC <= 4 ? 28 : 36);
  static constexpr int32_t kPairCap = MaxC <= 2 ? 1 : MaxC;
};

template <int32_t MaxC> struct MatchPairSet {
  static constexpr int32_t kPairCap = MatchSysTraits<MaxC>::kPairCap;
  uint8_t car_a[kPairCap] = {};
  uint8_t car_b[kPairCap] = {};
  carcar::Manifold cc[kPairCap];
  int32_t count = 0;
};

template <class Sys>
RSC_HD inline void
add_car_ball_row(Sys &sys, int32_t car_index, const car::State &c,
                 const ball::BallState &b, const HitContact &hc) {
  const Vec3 rel_car = hc.pos_car - c.pos;
  const Vec3 rel_ball = hc.pos_ball - b.pos;
  const auto row = solve::make_contact(sys, car_index, 0, hc.normal, rel_car,
                                       rel_ball, hc.depth, kCarBallFriction,
                                       kCarBallRestitution, false);
  solve::add_contact(sys, row, hc.normal, rel_car, rel_ball, true);
}

template <class Sys>
RSC_HD inline void add_car_car_rows(Sys &sys, int32_t body_a, int32_t body_b,
                                    const car::State &a, const car::State &b,
                                    const carcar::Manifold &m) {
  for (int32_t i = 0; i < m.count; ++i) {
    const carcar::Contact &pt = m.pts[i];
    const Vec3 rel_a = pt.point_a - a.pos;
    const Vec3 rel_b = pt.point_b - b.pos;
    const auto row = solve::make_contact(
        sys, body_a, body_b, pt.normal, rel_a, rel_b, pt.dist,
        carcar::kCarCarFriction, carcar::kCarCarRestitution, false);
    solve::add_contact(sys, row, pt.normal, rel_a, rel_b, true);
  }
}

template <class Sys>
RSC_HD inline void add_car_car_rows(Sys &sys, const car::State &a,
                                    const car::State &b,
                                    const carcar::Manifold &m) {
  add_car_car_rows(sys, 1, 2, a, b, m);
}

template <int32_t MaxC>
using CoupledSysT = solve::SystemT<1 + MaxC, MatchSysTraits<MaxC>::kMaxRows,
                                   MatchSysTraits<MaxC>::kMaxFrictions>;

template <int32_t MaxC>
RSC_HD inline void step_coupled_match_into(
    ball::BallState &b, car::State cars[MaxC], car::Forces f[MaxC],
    const car::Config &cfg, const HitContact hc[MaxC],
    const MatchPairSet<MaxC> &pairs, const ArenaView &arena,
    const BroadphaseView &bp, world::CarContacts wl[MaxC], uint32_t tick,
    int32_t num_blue, int32_t num_cars, StepEventsT<MaxC> &ev,
    ball::ContactList &list, CoupledSysT<MaxC> &sys) {
  bool ball_hit = false;
  for (int32_t k = 0; k < num_cars; ++k) {
    if (hc[k].valid)
      ball_hit = true;
  }
  const bool asleep = ball_hit ? ball::is_asleep(b) : true;
  Vec3 ball_cache;
  if (ball_hit) {
    ball::apply_drag(b);
    for (int32_t k = 0; k < num_cars; ++k) {
      if (!hc[k].valid)
        continue;
      ball_cache +=
          hit_velocity(cars[k], b.pos, b.vel, tick, cars[k].last_extra_tick);
    }
    ball::gather_contacts(arena, bp, b.pos, list);
  }
  bool demoed_before[MaxC];
  for (int32_t k = 0; k < num_cars; ++k)
    demoed_before[k] = cars[k].is_demoed;
  Vec3 car_cache[MaxC];
  for (int32_t p = 0; p < pairs.count; ++p) {
    const uint32_t ca = pairs.car_a[p];
    const uint32_t cb = pairs.car_b[p];
    const bool allow_demo = (static_cast<int32_t>(ca) < num_blue) !=
                            (static_cast<int32_t>(cb) < num_blue);
    const carcar::Manifold &m = pairs.cc[p];
    for (int32_t i = 0; i < m.count; ++i) {
      carcar::try_car_hit(cars[cb], cb, cars[ca], ca, false, m.pts[i],
                          car_cache[ca], ev.bump[cb], ev.demo[cb], allow_demo);
      carcar::try_car_hit(cars[ca], ca, cars[cb], cb, true, m.pts[i],
                          car_cache[cb], ev.bump[ca], ev.demo[ca], allow_demo);
    }
  }
  sys = CoupledSysT<MaxC>{};
  if (ball_hit)
    ball::setup_body(sys.bodies[0], b, asleep);
  for (int32_t k = 0; k < num_cars; ++k) {
    if (!demoed_before[k])
      setup_car_body(sys.bodies[1 + k], cars[k], cfg, f[k]);
  }
  for (int32_t k = 0; k < num_cars; ++k) {
    if (hc[k].valid)
      add_car_ball_row(sys, 1 + k, cars[k], b, hc[k]);
  }
  for (int32_t p = 0; p < pairs.count; ++p) {
    const int32_t ca = pairs.car_a[p];
    const int32_t cb = pairs.car_b[p];
    add_car_car_rows(sys, 1 + ca, 1 + cb, cars[ca], cars[cb], pairs.cc[p]);
  }
  for (int32_t k = 0; k < num_cars; ++k) {
    if (!demoed_before[k])
      add_car_world_rows(sys, 1 + k, cars[k], wl[k]);
  }
  if (ball_hit && !asleep)
    ball::add_ball_world_rows(sys, list, b.pos);
  solve::solve(sys);
  if (ball_hit)
    ball::write_back(b, sys.bodies[0], ball_cache);
  for (int32_t k = 0; k < num_cars; ++k) {
    if (!demoed_before[k])
      write_back_car(cars[k], sys.bodies[1 + k], car_cache[k]);
  }
  if (!ball_hit)
    ball::step_into_sys(b, arena, bp, list, sys);
}

template <int32_t MaxC>
RSC_HD inline void
step_coupled_match(ball::BallState &b, car::State cars[MaxC],
                   car::Forces f[MaxC], const car::Config &cfg,
                   const HitContact hc[MaxC], const MatchPairSet<MaxC> &pairs,
                   const ArenaView &arena, const BroadphaseView &bp,
                   world::CarContacts wl[MaxC], uint32_t tick, int32_t num_blue,
                   int32_t num_cars, StepEventsT<MaxC> &ev) {
  ball::ContactList list;
  CoupledSysT<MaxC> sys;
  step_coupled_match_into<MaxC>(b, cars, f, cfg, hc, pairs, arena, bp, wl, tick,
                                num_blue, num_cars, ev, list, sys);
}

template <int32_t MaxC>
RSC_HD inline void step_match(ball::BallState &b, car::State cars[MaxC],
                              const car::Controls controls[MaxC],
                              const car::Config &cfg, const ArenaView &arena,
                              const BroadphaseView &bp, uint32_t tick,
                              uint32_t seed, int32_t num_blue, int32_t num_cars,
                              StepEventsT<MaxC> &ev) {
  constexpr float dt = 1.f / 120.f;
  ev = StepEventsT<MaxC>{};
  for (int32_t k = 0; k < num_cars; ++k) {
    if (cars[k].is_demoed) {
      cars[k].demo_respawn_timer -= dt;
      if (cars[k].demo_respawn_timer <= 0.f) {
        carcar::respawn_car(cars[k], k < num_blue,
                            seed ^ static_cast<uint32_t>(k));
      }
    }
  }
  car::Forces f[MaxC];
  for (int32_t k = 0; k < num_cars; ++k) {
    if (!cars[k].is_demoed) {
      car::pre_tick(cars[k], controls[k], cfg, arena, dt, f[k], &b.pos, cars, k,
                    num_cars);
    }
  }
  HitContact hc[MaxC];
  world::CarContacts wl[MaxC];
  Vec3 clo[MaxC];
  Vec3 chi[MaxC];
  bool need_coupled = false;
  for (int32_t k = 0; k < num_cars; ++k) {
    if (cars[k].is_demoed)
      continue;
    hc[k] = sphere_vs_car(b.pos, cars[k], cfg);
    ev.touch[k] = hc[k].valid;
    world::gather_car_world(cars[k], cfg, arena, bp, wl[k], &clo[k], &chi[k]);
    if (hc[k].valid || wl[k].count > 0)
      need_coupled = true;
  }
  MatchPairSet<MaxC> pairs;
  const float car_thresh = world::car_breaking_threshold(cfg);
  for (int32_t i = 0; i < num_cars; ++i) {
    if (cars[i].is_demoed)
      continue;
    for (int32_t j = i + 1; j < num_cars; ++j) {
      if (cars[j].is_demoed)
        continue;
      if (!boxes_overlap(clo[i], chi[i], clo[j], chi[j]))
        continue;
      if (pairs.count >= MatchPairSet<MaxC>::kPairCap)
        break;
      carcar::Manifold m;
      carcar::collide_cars(cars[i], cars[j], cfg, car_thresh, m);
      if (m.count > 0) {
        pairs.car_a[pairs.count] = static_cast<uint8_t>(i);
        pairs.car_b[pairs.count] = static_cast<uint8_t>(j);
        pairs.cc[pairs.count] = m;
        ++pairs.count;
        need_coupled = true;
      }
    }
  }
  ball::ContactList list;
  CoupledSysT<MaxC> sys;
  if (need_coupled) {
    step_coupled_match_into<MaxC>(b, cars, f, cfg, hc, pairs, arena, bp, wl,
                                  tick, num_blue, num_cars, ev, list, sys);
    return;
  }
  for (int32_t k = 0; k < num_cars; ++k) {
    if (!cars[k].is_demoed)
      car::integrate_free(cars[k], cfg, f[k], dt);
  }
  ball::step_into_sys(b, arena, bp, list, sys);
}

RSC_HD inline void
step_coupled_1v1(ball::BallState &b, car::State cars[2], car::Forces f[2],
                 const car::Config &cfg, const HitContact hc[2],
                 const carcar::Manifold &cc, const ArenaView &arena,
                 const BroadphaseView &bp, world::CarContacts wl[2],
                 uint32_t tick, StepEvents &ev) {
  MatchPairSet<2> pairs;
  if (cc.count > 0) {
    pairs.car_a[0] = 0;
    pairs.car_b[0] = 1;
    pairs.cc[0] = cc;
    pairs.count = 1;
  }
  step_coupled_match<2>(b, cars, f, cfg, hc, pairs, arena, bp, wl, tick, 1, 2,
                        ev);
}

RSC_HD inline void
step_1v1_with_hit(ball::BallState &b, car::State &c, car::Forces &f,
                  const car::Config &cfg, const HitContact &hc,
                  const ArenaView &arena, const BroadphaseView &bp,
                  const world::CarContacts &wl, uint32_t tick) {
  ball::ContactList list;
  step_with_hit(b, c, f, cfg, hc, arena, bp, wl, list, tick);
}

RSC_HD inline void step_1v1(ball::BallState &b, car::State cars[2],
                            const car::Controls controls[2],
                            const car::Config &cfg, const ArenaView &arena,
                            const BroadphaseView &bp, uint32_t tick,
                            uint32_t seed, StepEvents &ev) {
  step_match<2>(b, cars, controls, cfg, arena, bp, tick, seed, 1, 2, ev);
}

} // namespace rsc::pair
