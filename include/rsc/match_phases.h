#pragma once

#include <cstddef>
#include <cstdint>

#include "rsc/match_work.h"

namespace rsc::rl {

RSC_HD inline void clear_arena_events(const StepArgs &p, int32_t i) {
  using env::Arena1v1;
  env::store_soa_u32_at(p.state, i, offsetof(Arena1v1, goal), 0u);
  RSC_UNROLL
  for (size_t k = 0; k < 2; ++k) {
    env::store_soa_u32_at(p.state, i, offsetof(Arena1v1, touch) + k * 4, 0u);
    env::store_soa_u32_at(p.state, i, offsetof(Arena1v1, bump) + k * 4, 0u);
    env::store_soa_u32_at(p.state, i, offsetof(Arena1v1, demo) + k * 4, 0u);
    env::store_soa_u32_at(p.state, i, offsetof(Arena1v1, pickup) + k * 4, 0u);
  }
  clear_step_accum(p.accum[i]);
}

RSC_HD inline void push_rays(const StepArgs &p, int32_t tick, int32_t i,
                             int32_t k, const car::State &c) {
  const env::SoaBuffer items = ray_items(p);
  RSC_UNROLL
  for (int32_t w = 0; w < 4; ++w) {
    const car::WheelSpec &spec = p.shared.cfg.wheels.w[w];
    car::StaticRay ray;
    ray.from = c.pos + car::apply(c.basis, spec.connection);
    ray.to = car::wheel_ray_target(c, spec, ray.from);
    const int32_t r = k * 4 + w;
    store_as<float>(p.work, i, kWorkRays + r * kRayWords, 1.f);
    const ZoneSpan span = car::ray_span(p.shared.arena, ray);
    if (span.at >= span.end)
      continue;
    const RayItem item = {ray.from, ray.to, span, car_id(p, i, r)};
    store_as(items, claim_slot(queue_counter(p, tick, kQueueRays)), 0, item);
  }
}

RSC_HD inline uint32_t begin_car(const StepArgs &p, int32_t tick, int32_t i,
                                 int32_t k, uint32_t seed) {
  car::State c;
  load_moving(p, i, k, c);
  load_range<kCarBoost, kCarBoost + 1>(p.state, i, car_word(k), &c);
  store_as<float>(p.work, i, kWorkPreBoost + k, c.boost);
  if (c.is_demoed) {
    load_range<0, kCarEnd>(p.state, i, car_word(k), &c);
    pair::tick_respawn(c, k < 1, seed ^ static_cast<uint32_t>(k));
    store_range<0, kCarEnd>(p.state, i, car_word(k), &c);
    if (c.is_demoed)
      return kTickDemoed << k;
  }
  push_rays(p, tick, i, k, c);
  return 0u;
}

RSC_HD inline void begin_arena(const StepArgs &p, int32_t tick, int32_t i) {
  using env::Arena1v1;
  if (tick == 0) {
    clear_arena_events(p, i);
  } else if (env::load_soa_u32_at(p.state, i, offsetof(Arena1v1, goal)) != 0u) {
    store_as<uint32_t>(p.work, i, kWorkFlags, 0u);
    return;
  }
  uint32_t rng =
      env::load_soa_u32_at(p.state, i, offsetof(Arena1v1, rng_state));
  const uint32_t seed = env::xorshift32(rng);
  env::store_soa_u32_at(p.state, i, offsetof(Arena1v1, rng_state), rng);
  uint32_t flags = kTickAlive;
  RSC_NO_UNROLL
  for (int32_t k = 0; k < 2; ++k)
    flags |= begin_car(p, tick, i, k, seed);
  store_as<uint32_t>(p.work, i, kWorkFlags, flags);
}

RSC_HD inline uint64_t finish_car(const StepArgs &p, int32_t i, int32_t k,
                                  uint32_t flags, uint64_t locked) {
  car::State c;
  load_free(p, i, k, c);
  if ((flags & (kTickCarFree << k)) != 0u) {
    car::Forces f =
        load_as<car::Forces>(p.work, i, kWorkForces + k * kForceWords);
    car::integrate_free(c, p.shared.cfg, f, env::kDt);
    store_free(p, i, k, c);
  }
  return env::soa_pads_check_car<2>(p.state, i, c, p.shared, k, locked);
}

RSC_HD inline void count_event(const StepArgs &p, int32_t i, size_t offset,
                               int32_t k) {
  const size_t at = offset + static_cast<size_t>(k) * 4;
  env::store_soa_u32_at(p.state, i, at,
                        env::load_soa_u32_at(p.state, i, at) + 1u);
}

RSC_HD inline void finish_events(const StepArgs &p, int32_t i, int32_t k,
                                 uint32_t flags, float add_boost,
                                 const ball::BallState &b) {
  using env::Arena1v1;
  StepAccum &acc = p.accum[i];
  car::State c;
  load_range<kCarBoost, kCarBoost + 1>(p.state, i, car_word(k), &c);
  if (add_boost > 0.f) {
    env::apply_pad_boost(c, add_boost);
    store_range<kCarBoost, kCarBoost + 1>(p.state, i, car_word(k), &c);
  }
  if ((flags & (kTickHit << k)) != 0u) {
    record_touch(acc, k, b);
    count_event(p, i, offsetof(Arena1v1, touch), k);
  }
  if ((flags & (kTickBump << k)) != 0u) {
    ++acc.bump_count[k];
    count_event(p, i, offsetof(Arena1v1, bump), k);
  }
  if ((flags & (kTickDemo << k)) != 0u) {
    ++acc.demo_count[k];
    count_event(p, i, offsetof(Arena1v1, demo), k);
  }
  const float gained = c.boost - load_as<float>(p.work, i, kWorkPreBoost + k);
  if (gained > 0.f) {
    acc.pickup_amount[k] += gained;
    count_event(p, i, offsetof(Arena1v1, pickup), k);
  }
}

RSC_HD inline void finish_arena(const StepArgs &p, int32_t i) {
  const uint32_t flags = load_as<uint32_t>(p.work, i, kWorkFlags);
  if ((flags & kTickAlive) == 0u)
    return;
  ball::BallState b = env::load_soa_ball<2>(p.state, i);
  if ((flags & kTickBallFree) != 0u)
    ball::integrate_free(b);
  env::HotArenaScalars h = env::load_hot_arena<2>(p.state, i);
  env::soa_pads_pre_tick<2>(p.state, i, h.active_bits);
  uint64_t masks[2] = {0u, 0u};
  RSC_NO_UNROLL
  for (int32_t k = 0; k < 2; ++k) {
    const uint64_t mask = finish_car(p, i, k, flags, h.locked_bits);
    masks[0] = k == 0 ? mask : masks[0];
    masks[1] = k == 1 ? mask : masks[1];
  }
  float add_boost[2] = {0.f, 0.f};
  env::soa_pads_resolve<2>(p.state, i, masks, 2, h, add_boost);
  RSC_UNROLL
  for (int32_t k = 0; k < 2; ++k)
    finish_events(p, i, k, flags, add_boost[k], b);
  StepAccum &acc = p.accum[i];
  h.goal = env::check_goal_1v1(b);
  if (h.goal != 0) {
    acc.goal = h.goal;
    acc.goal_tick = static_cast<int32_t>(h.tick);
  }
  ++h.tick;
  ++acc.ticks_run;
  env::store_hot_arena<2>(p.state, i, b, h);
}

RSC_HD inline void advance_arena(const StepArgs &p, int32_t tick, int32_t i) {
  if (tick > 0)
    finish_arena(p, i);
  if (tick < p.ticks)
    begin_arena(p, tick, i);
}

RSC_HD inline void load_ray(const env::SoaBuffer &items, uint32_t slot,
                            RayItem &item, car::StaticRay &ray) {
  item = load_as<RayItem>(items, slot, 0);
  ray.from = item.from;
  ray.to = item.to;
  ray.found = false;
  ray.hit.fraction = 1.f;
}

RSC_HD inline void scan_rays(const StepArgs &p, int32_t tick, int32_t lane,
                             int32_t threads) {
  const uint32_t count = *queue_counter(p, tick, kQueueRays);
  const uint32_t lanes = static_cast<uint32_t>(lane_count(count, threads));
  uint32_t slot = static_cast<uint32_t>(lane);
  if (slot >= lanes)
    return;
  const env::SoaBuffer items = ray_items(p);
  const ArenaView &arena = p.shared.arena;
  RayItem item;
  car::StaticRay ray;
  load_ray(items, slot, item, ray);
  while (true) {
    car::hit_triangle(arena.tris[arena.zones.ray.tris[item.span.at]], ray);
    if (++item.span.at < item.span.end)
      continue;
    if (ray.found) {
      const uint32_t capacity = static_cast<uint32_t>(p.work.capacity);
      const int32_t r = static_cast<int32_t>(item.id / capacity);
      const RayResult result = {ray.hit.fraction, ray.hit.normal};
      store_as(p.work, item.id % capacity, kWorkRays + r * kRayWords, result);
    }
    slot += lanes;
    if (slot >= count)
      return;
    load_ray(items, slot, item, ray);
  }
}

RSC_HD inline void drive_wheels(const StepArgs &p, int32_t i, int32_t k,
                                const car::State &c, const car::State &other,
                                const car::DriveInput &in,
                                car::WheelSums &sums) {
  const ball::BallState b = load_as<ball::BallState>(p.state, i, 0);
  const car::RayTargets targets = {&b, &other, -1, 1};
  RSC_NO_UNROLL
  for (int32_t w = 0; w < 4; ++w) {
    const car::WheelSpec &spec = p.shared.cfg.wheels.w[w];
    const RayResult result =
        load_as<RayResult>(p.work, i, kWorkRays + (k * 4 + w) * kRayWords);
    car::StaticRay ray;
    ray.from = c.pos + car::apply(c.basis, spec.connection);
    ray.to = car::wheel_ray_target(c, spec, ray.from);
    ray.hit.fraction = result.fraction;
    ray.hit.normal = result.normal;
    ray.found = result.fraction < 1.f;
    ray.scan = true;
    const int32_t word = car_word(k) + kCarWheels + w * kWheelWords;
    car::Wheel wheel = load_as<car::Wheel>(p.state, i, word);
    car::drive_wheel(c, in, p.shared.cfg, p.shared.arena, w, env::kDt, targets,
                     &ray, wheel, sums);
    store_as(p.state, i, word, wheel);
  }
}

RSC_HD inline void drive_arena(const StepArgs &p, int32_t tick, int32_t i) {
  const uint32_t flags = load_as<uint32_t>(p.work, i, kWorkFlags);
  if ((flags & kTickAlive) == 0u)
    return;
  const float *controls = (tick < p.delay ? p.held : p.controls) +
                          static_cast<size_t>(i) * 2 * env::kControlWidth;
  RSC_NO_UNROLL
  for (int32_t k = 0; k < 2; ++k) {
    if ((flags & (kTickDemoed << k)) != 0u)
      continue;
    car::State c;
    car::State other;
    load_driven(p, i, k, c);
    load_moving(p, i, 1 - k, other);
    const car::DriveInput in = car::begin_drive(
        c, env::decode_controls(controls + k * env::kControlWidth),
        p.shared.cfg, env::kDt);
    car::WheelSums sums;
    drive_wheels(p, i, k, c, other, in, sums);
    car::Forces f;
    const Vec3 world_normal = c.world_normal;
    car::finish_drive(c, in, p.shared.cfg, env::kDt, sums, world_normal,
                      c.auto_flip_timer, f);
    car::tick_contact_cooldown(c, env::kDt);
    store_driven(p, i, k, c);
    store_as(p.work, i, kWorkForces + k * kForceWords, f);
  }
}

} // namespace rsc::rl
