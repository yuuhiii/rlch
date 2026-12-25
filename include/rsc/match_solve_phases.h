#pragma once

#include <cstdint>

#include "rsc/match_work.h"

namespace rsc::rl {

struct ContactCounts {
  uint32_t tri;
  uint32_t total;
};

RSC_HD inline ContactCounts contact_counts(const StepArgs &p, uint32_t i,
                                           int32_t k) {
  const uint32_t tri = load_as<uint32_t>(p.work, i, kWorkTriCount + k);
  const uint32_t all = tri + load_as<uint32_t>(p.work, i, kWorkPlaneCount + k);
  constexpr uint32_t cap = world::kMaxCarContacts;
  return {tri, all < cap ? all : cap};
}

RSC_HD inline world::CarContact load_contact(const StepArgs &p, uint32_t i,
                                             int32_t k, uint32_t j,
                                             uint32_t tri) {
  const uint32_t slot =
      j < tri ? k * world::kMaxCarContacts + j : k * kPlaneCap + (j - tri);
  const int32_t base = j < tri ? kWorkTriPts : kWorkPlanePts;
  return load_as<world::CarContact>(
      p.work, i, base + static_cast<int32_t>(slot) * kContactWords);
}

RSC_HD inline int32_t match_bucket(uint32_t rows) {
  const int32_t bucket = static_cast<int32_t>(rows / 3u);
  return bucket < kSolveBuckets ? bucket : kSolveBuckets - 1;
}

RSC_HD inline int32_t count_bucket(uint32_t count) {
  const int32_t bucket = static_cast<int32_t>(count) - 1;
  return bucket < kSolveBuckets ? bucket : kSolveBuckets - 1;
}

RSC_HD inline void route_arena(const StepArgs &p, int32_t tick, int32_t i) {
  uint32_t flags = load_as<uint32_t>(p.work, i, kWorkFlags);
  if ((flags & kTickAlive) == 0u)
    return;
  const uint32_t ball_count = load_as<uint32_t>(p.work, i, kWorkBallCount);
  const uint32_t pair_count = load_as<uint32_t>(p.work, i, kWorkPairCount);
  const bool hit = (flags & (3u * kTickHit)) != 0u;
  const bool coupled = hit || pair_count > 0u;
  uint32_t rows = ball_count + pair_count + 1u;
  RSC_NO_UNROLL
  for (int32_t k = 0; k < 2; ++k) {
    if ((flags & (kTickDemoed << k)) != 0u)
      continue;
    const uint32_t count = contact_counts(p, i, k).total;
    rows += count;
    if (coupled)
      continue;
    if (count > 0u)
      push_bucket(p, tick, kQueueSolveCar, 2, count_bucket(count),
                  car_id(p, i, k));
    else
      flags |= kTickCarFree << k;
  }
  if (coupled)
    push_bucket(p, tick, kQueueSolveMatch, 1, match_bucket(rows), i);
  else if (ball_count > 0u)
    push_bucket(p, tick, kQueueSolveBall, 1, count_bucket(ball_count), i);
  if (!hit && ball_count == 0u && (flags & kTickAsleep) == 0u)
    flags |= kTickBallFree;
  store_as(p.work, i, kWorkFlags, flags);
}

RSC_HD inline void solve_car(const StepArgs &p, int32_t tick, uint32_t item) {
  uint32_t id = 0u;
  if (!pop_bucket(p, tick, kQueueSolveCar, 2, item, id))
    return;
  const CarSlot slot = car_slot(p, id);
  car::State c;
  load_solved(p, slot.i, slot.k, c);
  car::Forces f =
      load_as<car::Forces>(p.work, slot.i, kWorkForces + slot.k * kForceWords);
  solve::SystemT<1, 8, 8> sys;
  pair::setup_car_body(sys.bodies[0], c, p.shared.cfg, f);
  const ContactCounts counts = contact_counts(p, slot.i, slot.k);
  RSC_NO_UNROLL
  for (uint32_t j = 0; j < counts.total; ++j) {
    const world::CarContact contact =
        load_contact(p, slot.i, slot.k, j, counts.tri);
    pair::add_car_world_row(sys, 0, c, contact);
  }
  solve::solve(sys);
  pair::write_back_car(c, sys.bodies[0], Vec3{});
  store_solved(p, slot.i, slot.k, c);
}

RSC_HD inline void solve_ball(const StepArgs &p, int32_t tick, uint32_t item) {
  uint32_t i = 0u;
  if (!pop_bucket(p, tick, kQueueSolveBall, 1, item, i))
    return;
  ball::BallState b = env::load_soa_ball<2>(p.state, i);
  ball::ContactList list;
  list.count =
      static_cast<int32_t>(load_as<uint32_t>(p.work, i, kWorkBallCount));
  RSC_NO_UNROLL
  for (int32_t j = 0; j < list.count; ++j) {
    list.pts[j] =
        load_as<ball::ListPoint>(p.work, i, kWorkBallPts + j * kBallPointWords);
  }
  ball::solve_ball_world(b, list);
  env::store_soa_ball<2>(p.state, i, b);
}

RSC_HD inline void load_match(const StepArgs &p, uint32_t i, uint32_t flags,
                              const ball::BallState &b,
                              const car::State cars[2],
                              pair::MatchContacts<2> &found) {
  RSC_NO_UNROLL
  for (int32_t k = 0; k < 2; ++k) {
    if ((flags & (kTickHit << k)) != 0u)
      found.hc[k] = pair::sphere_vs_car(b.pos, cars[k], p.shared.cfg);
    const ContactCounts counts = contact_counts(p, i, k);
    found.wl[k].count = static_cast<int32_t>(counts.total);
    RSC_NO_UNROLL
    for (uint32_t j = 0; j < counts.total; ++j)
      found.wl[k].pts[j] = load_contact(p, i, k, j, counts.tri);
  }
  found.ball_hit = (flags & (3u * kTickHit)) != 0u;
  found.coupled = true;
  carcar::Manifold &m = found.pairs.cc[0];
  m.count = static_cast<int32_t>(load_as<uint32_t>(p.work, i, kWorkPairCount));
  found.pairs.count = m.count > 0 ? 1 : 0;
  found.pairs.car_a[0] = 0;
  found.pairs.car_b[0] = 1;
  RSC_NO_UNROLL
  for (int32_t j = 0; j < m.count; ++j) {
    m.pts[j] =
        load_as<carcar::Contact>(p.work, i, kWorkPairPts + j * kPairPointWords);
  }
  found.ball.count =
      static_cast<int32_t>(load_as<uint32_t>(p.work, i, kWorkBallCount));
  RSC_NO_UNROLL
  for (int32_t j = 0; j < found.ball.count; ++j) {
    found.ball.pts[j] =
        load_as<ball::ListPoint>(p.work, i, kWorkBallPts + j * kBallPointWords);
  }
}

RSC_HD inline void solve_match(const StepArgs &p, int32_t tick, uint32_t item) {
  uint32_t i = 0u;
  if (!pop_bucket(p, tick, kQueueSolveMatch, 1, item, i))
    return;
  uint32_t flags = load_as<uint32_t>(p.work, i, kWorkFlags);
  ball::BallState b = env::load_soa_ball<2>(p.state, i);
  car::State cars[2];
  car::Forces f[2];
  RSC_NO_UNROLL
  for (int32_t k = 0; k < 2; ++k) {
    load_range<0, kCarEnd>(p.state, i, car_word(k), &cars[k]);
    f[k] = load_as<car::Forces>(p.work, i, kWorkForces + k * kForceWords);
  }
  pair::MatchContacts<2> found;
  load_match(p, i, flags, b, cars, found);
  const uint32_t clock =
      env::load_soa_u32_at(p.state, i, offsetof(env::Arena1v1, tick));
  const Vec3 ball_cache = pair::hit_velocities<2>(b, cars, clock, 2, found.hc);
  uint32_t solved = found.ball_hit || found.ball.count > 0 ? 1u : 0u;
  solved |= (flags & kTickDemoed) == 0u ? 2u : 0u;
  solved |= (flags & (kTickDemoed << 1)) == 0u ? 4u : 0u;
  Vec3 car_cache[2];
  pair::StepEvents ev;
  pair::apply_car_hits<2>(cars, found.pairs, 1, car_cache, ev);
  pair::solve_match<2>(b, cars, f, p.shared.cfg, found, solved,
                       (flags & kTickAsleep) != 0u, ball_cache, car_cache, 2);
  RSC_NO_UNROLL
  for (int32_t k = 0; k < 2; ++k) {
    store_range<0, kCarEnd>(p.state, i, car_word(k), &cars[k]);
    flags |= ev.bump[k] ? kTickBump << k : 0u;
    flags |= ev.demo[k] ? kTickDemo << k : 0u;
  }
  if ((solved & 1u) != 0u)
    env::store_soa_ball<2>(p.state, i, b);
  store_as(p.work, i, kWorkFlags, flags);
}

} // namespace rsc::rl
