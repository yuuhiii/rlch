#pragma once

#include <cmath>
#include <cstdint>

#include "rsc/ball_step.h"
#include "rsc/car_car.h"
#include "rsc/car_drive.h"
#include "rsc/car_gather.h"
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
RSC_HD inline void add_car_world_row(Sys &sys, int32_t car_index, car::State &c,
                                     const world::CarContact &wc) {
  const Vec3 rel = wc.point - c.pos;
  const auto row = solve::make_contact(
      sys, car_index, -1, wc.normal, rel, Vec3{}, wc.depth,
      world::kCarWorldFriction, world::kCarWorldRestitution, false);
  solve::add_contact(sys, row, wc.normal, rel, Vec3{}, true);
  c.world_contact = true;
  c.world_normal = wc.normal;
}

template <class Sys>
RSC_HD inline void add_car_world_rows(Sys &sys, int32_t car_index,
                                      car::State &c,
                                      const world::CarContacts &world_list) {
  for (int32_t i = 0; i < world_list.count; ++i)
    add_car_world_row(sys, car_index, c, world_list.pts[i]);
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
  static constexpr int32_t kMaxRows = MaxC <= 2 ? 40 : (MaxC <= 4 ? 65 : 81);
  static constexpr int32_t kMaxFrictions =
      MaxC <= 2 ? 24 : (MaxC <= 4 ? 29 : 37);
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

template <int32_t MaxC> struct MatchContacts {
  HitContact hc[MaxC];
  world::CarContacts wl[MaxC];
  MatchPairSet<MaxC> pairs;
  ball::ContactList ball;
  bool ball_hit = false;
  bool coupled = false;
};

RSC_HD inline void tick_respawn(car::State &c, bool is_blue, uint32_t seed) {
  c.demo_respawn_timer -= 1.f / 120.f;
  if (c.demo_respawn_timer <= 0.f)
    carcar::respawn_car(c, is_blue, seed);
}

template <int32_t MaxC>
RSC_HD inline void tick_respawns(car::State cars[MaxC], int32_t num_blue,
                                 int32_t num_cars, uint32_t seed) {
  RSC_NO_UNROLL
  for (int32_t k = 0; k < num_cars; ++k) {
    if (!cars[k].is_demoed)
      continue;
    tick_respawn(cars[k], k < num_blue, seed ^ static_cast<uint32_t>(k));
  }
}

template <int32_t MaxC>
RSC_HD inline void drive_cars(const ball::BallState &b, car::State cars[MaxC],
                              const car::Controls controls[MaxC],
                              const car::Config &cfg, const ArenaView &arena,
                              int32_t num_cars, car::Forces f[MaxC]) {
  car::StaticRay rays[MaxC * 4];
  car::cast_wheel_rays<MaxC>(cars, num_cars, cfg, arena, rays);
  RSC_NO_UNROLL
  for (int32_t k = 0; k < num_cars; ++k) {
    if (cars[k].is_demoed)
      continue;
    car::pre_tick(cars[k], controls[k], cfg, arena, 1.f / 120.f, f[k], &b.pos,
                  cars, k, num_cars, rays + k * 4);
  }
}

template <int32_t MaxC>
RSC_HD inline void find_car_pairs(const car::State cars[MaxC],
                                  const car::Config &cfg, int32_t num_cars,
                                  const Vec3 lo[MaxC], const Vec3 hi[MaxC],
                                  MatchPairSet<MaxC> &pairs) {
  const float threshold = world::car_breaking_threshold(cfg);
  RSC_NO_UNROLL
  for (int32_t i = 0; i < num_cars; ++i) {
    if (cars[i].is_demoed)
      continue;
    RSC_NO_UNROLL
    for (int32_t j = i + 1; j < num_cars; ++j) {
      if (cars[j].is_demoed || !boxes_overlap(lo[i], hi[i], lo[j], hi[j]))
        continue;
      if (pairs.count >= MatchPairSet<MaxC>::kPairCap)
        break;
      carcar::Manifold &m = pairs.cc[pairs.count];
      m.count = 0;
      m.max_pen = 0.f;
      carcar::collide_cars(cars[i], cars[j], cfg, threshold, m);
      if (m.count == 0)
        continue;
      pairs.car_a[pairs.count] = static_cast<uint8_t>(i);
      pairs.car_b[pairs.count] = static_cast<uint8_t>(j);
      ++pairs.count;
    }
  }
}

template <int32_t MaxC>
RSC_HD inline void
find_car_contacts(const ball::BallState &b, const car::State cars[MaxC],
                  const car::Config &cfg, const ArenaView &arena,
                  const BroadphaseView &bp, int32_t num_cars,
                  StepEventsT<MaxC> &ev, MatchContacts<MaxC> &found) {
  Vec3 lo[MaxC];
  Vec3 hi[MaxC];
  world::gather_cars_world<MaxC>(cars, num_cars, cfg, arena, bp, found.wl, lo,
                                 hi);
  RSC_NO_UNROLL
  for (int32_t k = 0; k < num_cars; ++k) {
    if (cars[k].is_demoed)
      continue;
    found.hc[k] = sphere_vs_car(b.pos, cars[k], cfg);
    ev.touch[k] = found.hc[k].valid;
    if (found.hc[k].valid)
      found.ball_hit = true;
  }
  find_car_pairs<MaxC>(cars, cfg, num_cars, lo, hi, found.pairs);
  found.coupled = found.ball_hit || found.pairs.count > 0;
}

template <int32_t MaxC>
RSC_HD inline Vec3 hit_velocities(const ball::BallState &b,
                                  car::State cars[MaxC], uint32_t tick,
                                  int32_t num_cars,
                                  const HitContact hc[MaxC]) {
  Vec3 cache;
  RSC_NO_UNROLL
  for (int32_t k = 0; k < num_cars; ++k) {
    if (!hc[k].valid)
      continue;
    cache += hit_velocity(cars[k], b.pos, b.vel, tick, cars[k].last_extra_tick);
  }
  return cache;
}

template <int32_t MaxC>
RSC_HD inline Vec3 start_ball(ball::BallState &b, car::State cars[MaxC],
                              const ArenaView &arena, const BroadphaseView &bp,
                              uint32_t tick, int32_t num_cars, bool asleep,
                              MatchContacts<MaxC> &found) {
  if (found.ball_hit || !asleep)
    ball::apply_drag(b);
  const Vec3 cache = hit_velocities<MaxC>(b, cars, tick, num_cars, found.hc);
  if (!asleep)
    ball::gather_contacts(arena, bp, b.pos, found.ball);
  return cache;
}

template <int32_t MaxC>
RSC_HD inline void apply_car_hits(car::State cars[MaxC],
                                  const MatchPairSet<MaxC> &pairs,
                                  int32_t num_blue, Vec3 car_cache[MaxC],
                                  StepEventsT<MaxC> &ev) {
  RSC_NO_UNROLL
  for (int32_t p = 0; p < pairs.count; ++p) {
    const uint32_t ca = pairs.car_a[p];
    const uint32_t cb = pairs.car_b[p];
    const bool allow_demo = (static_cast<int32_t>(ca) < num_blue) !=
                            (static_cast<int32_t>(cb) < num_blue);
    const carcar::Manifold &m = pairs.cc[p];
    RSC_NO_UNROLL
    for (int32_t i = 0; i < m.count; ++i) {
      carcar::try_car_hit(cars[cb], cb, cars[ca], ca, false, m.pts[i],
                          car_cache[ca], ev.bump[cb], ev.demo[cb], allow_demo);
      carcar::try_car_hit(cars[ca], ca, cars[cb], cb, true, m.pts[i],
                          car_cache[cb], ev.bump[ca], ev.demo[ca], allow_demo);
    }
  }
}

template <int32_t MaxC, class Sys>
RSC_HD inline void
add_match_rows(Sys &sys, const ball::BallState &b, car::State cars[MaxC],
               const MatchContacts<MaxC> &found, uint32_t solved,
               int32_t num_cars) {
  RSC_NO_UNROLL
  for (int32_t k = 0; k < num_cars; ++k) {
    if (found.hc[k].valid)
      add_car_ball_row(sys, 1 + k, cars[k], b, found.hc[k]);
  }
  RSC_NO_UNROLL
  for (int32_t p = 0; p < found.pairs.count; ++p) {
    const int32_t ca = found.pairs.car_a[p];
    const int32_t cb = found.pairs.car_b[p];
    add_car_car_rows(sys, 1 + ca, 1 + cb, cars[ca], cars[cb],
                     found.pairs.cc[p]);
  }
  RSC_NO_UNROLL
  for (int32_t k = 0; k < num_cars; ++k) {
    if ((solved & (2u << k)) != 0u)
      add_car_world_rows(sys, 1 + k, cars[k], found.wl[k]);
  }
  ball::add_ball_world_rows(sys, found.ball, b.pos);
}

template <int32_t MaxC>
RSC_HD inline void
solve_match(ball::BallState &b, car::State cars[MaxC], car::Forces f[MaxC],
            const car::Config &cfg, const MatchContacts<MaxC> &found,
            uint32_t solved, bool asleep, Vec3 ball_cache,
            const Vec3 car_cache[MaxC], int32_t num_cars) {
  using Traits = MatchSysTraits<MaxC>;
  solve::SystemT<1 + MaxC, Traits::kMaxRows, Traits::kMaxFrictions> sys;
  if ((solved & 1u) != 0u)
    ball::setup_body(sys.bodies[0], b, asleep);
  RSC_NO_UNROLL
  for (int32_t k = 0; k < num_cars; ++k) {
    if ((solved & (2u << k)) != 0u)
      setup_car_body(sys.bodies[1 + k], cars[k], cfg, f[k]);
  }
  add_match_rows<MaxC>(sys, b, cars, found, solved, num_cars);
  solve::solve(sys);
  if ((solved & 1u) != 0u)
    ball::write_back(b, sys.bodies[0], ball_cache);
  RSC_NO_UNROLL
  for (int32_t k = 0; k < num_cars; ++k) {
    if ((solved & (2u << k)) != 0u)
      write_back_car(cars[k], sys.bodies[1 + k], car_cache[k]);
  }
}

template <int32_t MaxC>
RSC_HD inline void step_match(ball::BallState &b, car::State cars[MaxC],
                              const car::Controls controls[MaxC],
                              const car::Config &cfg, const ArenaView &arena,
                              const BroadphaseView &bp, uint32_t tick,
                              uint32_t seed, int32_t num_blue, int32_t num_cars,
                              StepEventsT<MaxC> &ev) {
  ev = StepEventsT<MaxC>{};
  tick_respawns<MaxC>(cars, num_blue, num_cars, seed);
  car::Forces f[MaxC];
  drive_cars<MaxC>(b, cars, controls, cfg, arena, num_cars, f);
  MatchContacts<MaxC> found;
  find_car_contacts<MaxC>(b, cars, cfg, arena, bp, num_cars, ev, found);
  const bool asleep = ball::is_asleep(b);
  const Vec3 ball_cache =
      start_ball<MaxC>(b, cars, arena, bp, tick, num_cars, asleep, found);
  uint32_t solved = found.ball_hit || found.ball.count > 0 ? 1u : 0u;
  uint32_t free = 0u;
  RSC_NO_UNROLL
  for (int32_t k = 0; k < num_cars; ++k) {
    if (cars[k].is_demoed)
      continue;
    const bool rows = found.coupled || found.wl[k].count > 0;
    (rows ? solved : free) |= 2u << k;
  }
  Vec3 car_cache[MaxC];
  apply_car_hits<MaxC>(cars, found.pairs, num_blue, car_cache, ev);
  if (solved != 0u) {
    solve_match<MaxC>(b, cars, f, cfg, found, solved, asleep, ball_cache,
                      car_cache, num_cars);
  }
  RSC_NO_UNROLL
  for (int32_t k = 0; k < num_cars; ++k) {
    if ((free & (2u << k)) != 0u)
      car::integrate_free(cars[k], cfg, f[k], 1.f / 120.f);
  }
  if ((solved & 1u) == 0u && !asleep)
    ball::integrate_free(b);
}

RSC_HD inline void step_1v1(ball::BallState &b, car::State cars[2],
                            const car::Controls controls[2],
                            const car::Config &cfg, const ArenaView &arena,
                            const BroadphaseView &bp, uint32_t tick,
                            uint32_t seed, StepEvents &ev) {
  step_match<2>(b, cars, controls, cfg, arena, bp, tick, seed, 1, 2, ev);
}

} // namespace rsc::pair
