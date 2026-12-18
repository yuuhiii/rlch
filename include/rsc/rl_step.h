#pragma once

#include <cstdint>

#include "rsc/env_step.h"
#include "rsc/hd.h"
#include "rsc/vec3.h"

namespace rsc::rl {

struct StepAccum {
  float touch_max_ball_z[2];
  Vec3 touch_ball_pos[2];
  Vec3 touch_ball_vel[2];
  float pickup_amount[2];
  int32_t touch_count[2];
  int32_t bump_count[2];
  int32_t demo_count[2];
  int32_t goal = 0;
  int32_t goal_tick = -1;
  int32_t ticks_run = 0;
};

RSC_HD inline void clear_step_accum(StepAccum& s) {
  for (int32_t k = 0; k < 2; ++k) {
    s.touch_max_ball_z[k] = 0.f;
    s.touch_ball_pos[k] = Vec3{};
    s.touch_ball_vel[k] = Vec3{};
    s.pickup_amount[k] = 0.f;
    s.touch_count[k] = 0;
    s.bump_count[k] = 0;
    s.demo_count[k] = 0;
  }
  s.goal = 0;
  s.goal_tick = -1;
  s.ticks_run = 0;
}

RSC_HD inline void record_touch(StepAccum& s, int32_t k,
                                const ball::BallState& b) {
  const Vec3 pos = b.pos * kBtToUu;
  const Vec3 vel = b.vel * kBtToUu;
  ++s.touch_count[k];
  if (s.touch_count[k] == 1 || pos.z > s.touch_max_ball_z[k]) {
    s.touch_max_ball_z[k] = pos.z;
    s.touch_ball_pos[k] = pos;
    s.touch_ball_vel[k] = vel;
  }
}

RSC_HD inline void step_cold_tick(env::Arena1v1& a,
                                  const car::Controls controls[2],
                                  const env::Shared& sh, StepAccum& acc) {
  pads::PadLocks locks;
  pads::pre_tick(a.pads, locks, env::kDt);
  const float pre_boost[2] = {a.cars[0].boost, a.cars[1].boost};
  pair::StepEvents ev;
  const uint32_t seed = env::xorshift32(a.rng_state);
  pair::step_1v1(a.ball, a.cars, controls, sh.cfg, sh.arena, sh.bp, a.tick,
                 seed, ev);
  pads::CarRef refs[2] = {{&a.cars[0], 1u, a.cars[0].is_demoed},
                          {&a.cars[1], 2u, a.cars[1].is_demoed}};
  pads::check_car(*sh.layout, a.pads, locks, 0, refs[0], sh.cfg);
  pads::check_car(*sh.layout, a.pads, locks, 1, refs[1], sh.cfg);
  pads::post_tick(a.pads, locks, refs, 2);
  for (int32_t k = 0; k < 2; ++k) {
    if (ev.touch[k]) record_touch(acc, k, a.ball);
    a.touch[k] += ev.touch[k] ? 1 : 0;
    a.bump[k] += ev.bump[k] ? 1 : 0;
    a.demo[k] += ev.demo[k] ? 1 : 0;
    if (ev.bump[k]) ++acc.bump_count[k];
    if (ev.demo[k]) ++acc.demo_count[k];
    const float gained = a.cars[k].boost - pre_boost[k];
    if (gained > 0.f) acc.pickup_amount[k] += gained;
    a.pickup[k] += gained > 0.f ? 1 : 0;
  }
  const int32_t g = env::check_goal_1v1(a.ball);
  if (a.goal == 0 && g != 0) {
    a.goal = g;
    acc.goal = g;
    acc.goal_tick = static_cast<int32_t>(a.tick);
  }
  ++a.tick;
  ++acc.ticks_run;
}

RSC_HD inline bool step_hot_tick(env::Arena1v1& a,
                                 const car::Controls controls[2],
                                 const env::Shared& sh, StepAccum& acc) {
  const float pre_boost[2] = {a.cars[0].boost, a.cars[1].boost};
  if (!env::step_1v1_tick_hot(a, controls, sh)) return false;
  for (int32_t k = 0; k < 2; ++k) {
    const float gained = a.cars[k].boost - pre_boost[k];
    if (gained > 0.f) acc.pickup_amount[k] += gained;
  }
  if (acc.goal == 0 && a.goal != 0) {
    acc.goal = a.goal;
    acc.goal_tick = static_cast<int32_t>(a.tick - 1u);
  }
  ++acc.ticks_run;
  return true;
}

RSC_HD inline int32_t step_cold_progress(env::Arena1v1& a,
                                         const car::Controls controls[2],
                                         const env::Shared& sh, int32_t ticks,
                                         StepAccum& acc) {
  int32_t done = 0;
  for (; done < ticks; ++done) {
    step_cold_tick(a, controls, sh, acc);
    if (a.goal != 0) {
      ++done;
      break;
    }
  }
  return done;
}

RSC_HD inline int32_t step_hot_progress_rl(env::Arena1v1& a,
                                           const car::Controls controls[2],
                                           const env::Shared& sh,
                                           int32_t ticks, StepAccum& acc) {
  env::clear_1v1_events(a);
  clear_step_accum(acc);
  if (ticks > 255) return 0;
  int32_t done = 0;
  for (; done < ticks; ++done) {
    if (!step_hot_tick(a, controls, sh, acc)) return done;
    if (a.goal != 0) {
      ++done;
      break;
    }
  }
  return done;
}

}  // namespace rsc::rl
