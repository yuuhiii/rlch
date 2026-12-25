#pragma once

#include <cstdint>

#include "rsc/match_work.h"

namespace rsc::rl {

struct CarReach {
  car::BoxDims dims;
  float threshold;
  float max_gap;
};

RSC_HD inline CarReach car_reach(const car::Config &cfg) {
  const car::BoxDims dims = car::box_dims(cfg);
  const float threshold = world::car_breaking_threshold(cfg);
  return {dims, threshold, dims.margin + threshold};
}

RSC_HD inline void touch_planes(const StepArgs &p, int32_t i, int32_t k,
                                const car::State &c, uint32_t planes,
                                float threshold) {
  uint32_t count = 0u;
  RSC_NO_UNROLL
  for (int32_t plane = 0; plane < kNumPlanes; ++plane) {
    if ((planes & (1u << plane)) == 0u)
      continue;
    world::CarContact contact;
    if (!world::plane_contact(c, p.shared.cfg, plane, threshold, contact))
      continue;
    const int32_t at = k * kPlaneCap + static_cast<int32_t>(count++);
    store_as(p.work, i, kWorkPlanePts + at * kContactWords, contact);
  }
  store_as<uint32_t>(p.work, i, kWorkPlaneCount + k, count);
}

RSC_HD inline bool touch_car(const StepArgs &p, int32_t tick, int32_t i,
                             int32_t k, Vec3 ball_pos, Vec3 &lo, Vec3 &hi) {
  car::State c;
  load_pose(p, i, k, c);
  const float threshold = world::car_breaking_threshold(p.shared.cfg);
  const world::CarBox box =
      world::padded_box(c, p.shared.cfg, threshold, lo, hi);
  const ZoneSpan span = zone_span(p.shared.arena.zones.car, box.center);
  if (span.at < span.end) {
    const SpanItem item = {car_id(p, i, k), span};
    store_as(span_items(p), claim_slot(queue_counter(p, tick, kQueueSpans)), 0,
             item);
  }
  touch_planes(p, i, k, c, near_planes(box.lo, box.hi), threshold);
  return pair::sphere_vs_car(ball_pos, c, p.shared.cfg).valid;
}

RSC_HD inline bool ball_near_world(const ArenaView &arena, Vec3 pos) {
  const ZoneSpan span = zone_span(arena.zones.ball, pos);
  if (span.at < span.end)
    return true;
  const ball::GatherBoxes g = ball::gather_boxes(pos);
  return near_planes(g.bplo, g.bphi) != 0u;
}

RSC_HD inline void touch_arena(const StepArgs &p, int32_t tick, int32_t i) {
  uint32_t flags = load_as<uint32_t>(p.work, i, kWorkFlags);
  if ((flags & kTickAlive) == 0u)
    return;
  const uint32_t none[kWorkPreBoost - kWorkBallCount] = {};
  store_range<0, kWorkPreBoost - kWorkBallCount>(p.work, i, kWorkBallCount,
                                                 none);
  const uint32_t counts[kWorkForces - kWorkTriCount] = {};
  store_range<0, kWorkForces - kWorkTriCount>(p.work, i, kWorkTriCount, counts);
  ball::BallState b = env::load_soa_ball<2>(p.state, i);
  Vec3 other_lo;
  Vec3 other_hi;
  RSC_NO_UNROLL
  for (int32_t k = 0; k < 2; ++k) {
    if ((flags & (kTickDemoed << k)) != 0u)
      continue;
    Vec3 lo;
    Vec3 hi;
    if (touch_car(p, tick, i, k, b.pos, lo, hi))
      flags |= kTickHit << k;
    if (k == 0) {
      other_lo = lo;
      other_hi = hi;
    } else if ((flags & kTickDemoed) == 0u &&
               boxes_overlap(other_lo, other_hi, lo, hi)) {
      push_id(p, tick, kQueuePairs, 1, i);
    }
  }
  const bool asleep = ball::is_asleep(b);
  if (asleep)
    flags |= kTickAsleep;
  if (!asleep || (flags & (3u * kTickHit)) != 0u) {
    ball::apply_drag(b);
    store_as(p.state, i, kBallVel, b.vel);
  }
  if (!asleep && ball_near_world(p.shared.arena, b.pos))
    push_id(p, tick, kQueueBall, 1, i);
  store_as(p.work, i, kWorkFlags, flags);
}

struct FilterItem {
  SpanItem item;
  car::State car;
  world::CarBox box;
  uint32_t count = 0;
};

RSC_HD inline void load_filter(const StepArgs &p, uint32_t slot,
                               float threshold, FilterItem &f) {
  f.item = load_as<SpanItem>(span_items(p), slot, 0);
  const CarSlot at = car_slot(p, f.item.id);
  load_pose(p, at.i, at.k, f.car);
  Vec3 lo;
  Vec3 hi;
  f.box = world::padded_box(f.car, p.shared.cfg, threshold, lo, hi);
  f.count = 0u;
}

RSC_HD inline void store_filter(const StepArgs &p, int32_t tick,
                                const FilterItem &f) {
  if (f.count == 0u)
    return;
  const CarSlot at = car_slot(p, f.item.id);
  store_as<uint32_t>(p.work, at.i, kWorkNearCount + at.k, f.count);
  push_id(p, tick, kQueueNear, 2, f.item.id);
}

RSC_HD inline void filter_tris(const StepArgs &p, int32_t tick, int32_t lane,
                               int32_t threads) {
  const uint32_t count = *queue_counter(p, tick, kQueueSpans);
  const uint32_t lanes = static_cast<uint32_t>(lane_count(count, threads));
  uint32_t slot = static_cast<uint32_t>(lane);
  if (slot >= lanes)
    return;
  const ArenaView &arena = p.shared.arena;
  const CarReach reach = car_reach(p.shared.cfg);
  FilterItem f;
  load_filter(p, slot, reach.threshold, f);
  while (true) {
    const uint32_t tri = arena.zones.car.tris[f.item.span.at];
    if (world::near_car(f.car, arena.tris[tri], reach.dims.core, reach.max_gap,
                        f.box)) {
      if (f.count < kNearCap) {
        const CarSlot at = car_slot(p, f.item.id);
        const int32_t word =
            kWorkNear + at.k * kNearCap + static_cast<int32_t>(f.count);
        store_as<uint32_t>(p.work, at.i, word, tri);
      }
      ++f.count;
    }
    if (++f.item.span.at < f.item.span.end)
      continue;
    store_filter(p, tick, f);
    slot += lanes;
    if (slot >= count)
      return;
    load_filter(p, slot, reach.threshold, f);
  }
}

struct NearCursor {
  uint32_t at = 0;
  uint32_t end = 0;
  bool listed = true;
};

RSC_HD inline bool next_near(const StepArgs &p, CarSlot slot,
                             const car::State &c, const CarReach &reach,
                             world::CarGather &g, NearCursor &cur,
                             world::TriTouch &touch) {
  const ArenaView &arena = p.shared.arena;
  while (cur.at < cur.end) {
    const uint32_t at = cur.at++;
    uint32_t tri = 0u;
    if (cur.listed) {
      const int32_t word =
          kWorkNear + slot.k * kNearCap + static_cast<int32_t>(at);
      tri = load_as<uint32_t>(p.work, slot.i, word);
    } else {
      tri = arena.zones.car.tris[at];
      if (!world::near_car(c, arena.tris[tri], reach.dims.core, reach.max_gap,
                           g))
        continue;
    }
    if (world::test_tri(c, arena, reach.dims.core, reach.max_gap, g,
                        static_cast<int32_t>(tri), touch))
      return true;
  }
  return false;
}

RSC_HD inline void collide_tris(const StepArgs &p, int32_t tick,
                                uint32_t item) {
  if (item >= *queue_counter(p, tick, kQueueNear))
    return;
  const CarSlot slot = car_slot(p, queue_items(p, kQueueNear, 2).words[item]);
  const CarReach reach = car_reach(p.shared.cfg);
  car::State c;
  load_pose(p, slot.i, slot.k, c);
  Vec3 lo;
  Vec3 hi;
  world::CarGather g;
  static_cast<world::CarBox &>(g) =
      world::padded_box(c, p.shared.cfg, reach.threshold, lo, hi);
  const uint32_t near =
      load_as<uint32_t>(p.work, slot.i, kWorkNearCount + slot.k);
  NearCursor cur = {0u, near, near <= kNearCap};
  if (!cur.listed) {
    const ZoneSpan span = zone_span(p.shared.arena.zones.car, g.center);
    cur.at = span.at;
    cur.end = span.end;
  }
  world::CarContacts list;
  world::TriTouch touch;
  while (next_near(p, slot, c, reach, g, cur, touch)) {
    world::add_touch(c, p.shared.arena, reach.dims, reach.threshold, touch, g,
                     list);
  }
  world::flush_manifold(g, list);
  RSC_NO_UNROLL
  for (int32_t j = 0; j < list.count; ++j) {
    const int32_t at = slot.k * world::kMaxCarContacts + j;
    store_as(p.work, slot.i, kWorkTriPts + at * kContactWords, list.pts[j]);
  }
  store_as<uint32_t>(p.work, slot.i, kWorkTriCount + slot.k,
                     static_cast<uint32_t>(list.count));
}

RSC_HD inline void collide_pair(const StepArgs &p, int32_t tick,
                                uint32_t item) {
  if (item >= *queue_counter(p, tick, kQueuePairs))
    return;
  const uint32_t i = queue_items(p, kQueuePairs, 1).words[item];
  car::State a;
  car::State b;
  load_pose(p, i, 0, a);
  load_pose(p, i, 1, b);
  carcar::Manifold m;
  carcar::collide_cars(a, b, p.shared.cfg,
                       world::car_breaking_threshold(p.shared.cfg), m);
  RSC_NO_UNROLL
  for (int32_t j = 0; j < m.count; ++j)
    store_as(p.work, i, kWorkPairPts + j * kPairPointWords, m.pts[j]);
  store_as<uint32_t>(p.work, i, kWorkPairCount, static_cast<uint32_t>(m.count));
}

RSC_HD inline void collide_ball(const StepArgs &p, int32_t tick,
                                uint32_t item) {
  if (item >= *queue_counter(p, tick, kQueueBall))
    return;
  const uint32_t i = queue_items(p, kQueueBall, 1).words[item];
  const Vec3 pos = load_as<Vec3>(p.state, i, 0);
  ball::ContactList list;
  ball::gather_contacts(p.shared.arena, p.shared.bp, pos, list);
  RSC_NO_UNROLL
  for (int32_t j = 0; j < list.count; ++j)
    store_as(p.work, i, kWorkBallPts + j * kBallPointWords, list.pts[j]);
  store_as<uint32_t>(p.work, i, kWorkBallCount,
                     static_cast<uint32_t>(list.count));
}

} // namespace rsc::rl
