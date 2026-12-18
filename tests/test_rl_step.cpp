#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

#include "rsc/arena_geom.h"
#include "rsc/broadphase.h"
#include "rsc/cmf.h"
#include "rsc/rl_step.h"

namespace {

struct Fixture {
  rsc::ArenaGeom geom;
  rsc::Broadphase bp;
  rsc::pads::PadLayout layout;
  rsc::env::Shared sh;

  explicit Fixture(const std::vector<rsc::TriMesh>& meshes)
      : geom(rsc::build_arena_geom(meshes)),
        bp(rsc::build_broadphase(meshes)),
        layout(rsc::pads::make_pad_layout()) {
    sh.arena = geom.view();
    sh.bp = bp.view();
    sh.layout = &layout;
  }
};

int failures = 0;

void expect(bool ok, const char* what) {
  if (ok) return;
  ++failures;
  std::printf("FAIL: %s\n", what);
}

void test_cold_tick_parity(const Fixture& fx) {
  using namespace rsc;
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  car::Controls c[2];
  c[0] = {1.f, 0.1f, 0.2f, 0.f, 0.f, false, true, false};
  c[1] = {1.f, -0.1f, 0.f, 0.2f, 0.f, false, true, false};
  int mismatches = 0;
  for (int trial = 0; trial < 200; ++trial) {
    env::Arena1v1 a;
    env::reset_1v1_kickoff(a, 3u + trial);
    if (trial % 2 == 0) {
      a.ball.pos = {u(rng) * 40.f, u(rng) * 50.f,
                    2.f + 2.f * std::fabs(u(rng))};
      a.ball.vel = {u(rng) * 20.f, u(rng) * 20.f, u(rng) * 5.f};
      a.cars[0].pos = {u(rng) * 40.f, u(rng) * 50.f,
                       1.f + 5.f * std::fabs(u(rng))};
      a.cars[1].pos = {u(rng) * 40.f, u(rng) * 50.f,
                       1.f + 5.f * std::fabs(u(rng))};
    }
    env::Arena1v1 want = a;
    env::step_1v1_tick(want, c, fx.sh);
    rl::StepAccum acc;
    rl::clear_step_accum(acc);
    rl::step_cold_tick(a, c, fx.sh, acc);
    if (std::memcmp(&a, &want, sizeof(want)) != 0) ++mismatches;
  }
  expect(mismatches == 0, "rl cold tick matches env tick bitwise");
}

void test_touch_accumulation(const Fixture& fx) {
  using namespace rsc;
  car::Controls c[2];
  c[0] = {};
  c[1] = {};
  c[0].throttle = 1.f;
  env::Arena1v1 a;
  env::reset_1v1_kickoff(a, 5u);
  a.cars[0].pos = {-40.f, 0.f, 17.f * kUuToBt};
  a.cars[1].pos = {40.f, 0.f, 17.f * kUuToBt};
  a.ball.pos = a.cars[0].pos +
               car::apply(a.cars[0].basis, fx.sh.cfg.hitbox_offset * kUuToBt);
  a.ball.vel = {};
  a.ball.ang_vel = {};
  a.cars[0].vel = {500.f * kUuToBt, 0.f, 0.f};
  env::Arena1v1 raw = a;
  env::clear_1v1_events(raw);
  env::step_1v1_ticks(raw, c, fx.sh, 8);
  rl::StepAccum acc;
  rl::clear_step_accum(acc);
  env::clear_1v1_events(a);
  const int32_t done = rl::step_cold_progress(a, c, fx.sh, 8, acc);
  expect(done == 8, "touch scene runs all ticks");
  expect(acc.touch_count[0] > 0, "touch count recorded");
  expect(acc.touch_count[0] == raw.touch[0], "touch count matches physics");
  expect(acc.touch_max_ball_z[0] > 93.f, "touch max height recorded in uu");
  expect(acc.touch_ball_pos[0].z == acc.touch_max_ball_z[0],
         "touch pos matches max height");
  expect(acc.touch_count[1] == 0, "other car not touched");
}

void test_goal_early_stop(const Fixture& fx) {
  using namespace rsc;
  car::Controls c[2];
  c[0] = {};
  c[1] = {};
  env::Arena1v1 a;
  env::reset_1v1_kickoff(a, 9u);
  a.cars[0].pos = {-40.f, 0.f, 17.f * kUuToBt};
  a.cars[1].pos = {40.f, 0.f, 17.f * kUuToBt};
  a.ball.pos = {0.f, (5124.25f + 91.25f - 1.f) * kUuToBt,
                600.f * kUuToBt};
  a.ball.vel = {0.f, 900.f * kUuToBt, 0.f};
  env::Arena1v1 raw = a;
  rl::StepAccum acc;
  rl::clear_step_accum(acc);
  env::clear_1v1_events(a);
  const uint32_t t0 = a.tick;
  const int32_t done = rl::step_cold_progress(a, c, fx.sh, 8, acc);
  env::clear_1v1_events(raw);
  env::step_1v1_ticks(raw, c, fx.sh, 8);
  expect(done == 1, "goal stops RL sub-ticks immediately");
  expect(acc.goal != 0 && acc.goal == raw.goal, "goal sign identical");
  expect(acc.goal_tick == static_cast<int32_t>(t0),
         "goal tick records first goal");
  expect(acc.ticks_run == 1, "ticks_run counts stopped tick");
  expect(a.tick == t0 + 1, "arena tick stops after goal");
  expect(raw.tick == t0 + 8, "raw path still steps all ticks");
  expect(a.goal == raw.goal, "goal flag same as raw");
}

void test_hot_early_stop_and_parity(const Fixture& fx) {
  using namespace rsc;
  car::Controls c[2];
  for (int k = 0; k < 2; ++k) {
    c[k] = {};
    c[k].throttle = 1.f;
    c[k].boost = true;
  }
  env::Arena1v1 a;
  env::reset_1v1_kickoff(a, 43u);
  env::Arena1v1 raw = a;
  rl::StepAccum acc;
  rl::clear_step_accum(acc);
  const int32_t done = rl::step_hot_progress_rl(a, c, fx.sh, 8, acc);
  const int32_t raw_done = env::step_1v1_hot_progress(raw, c, fx.sh, 8);
  expect(done == raw_done, "RL hot progress matches raw hot progress");
  expect(std::memcmp(&a, &raw, sizeof(a)) == 0,
         "RL hot state matches raw hot when no goal");
  expect(acc.touch_count[0] == 0 && acc.touch_count[1] == 0,
         "hot path records no touches");
}

}  // namespace

int main() {
  auto meshes = rsc::load_arena_meshes("E:/rl-bot/collision_meshes/soccar");
  if (!meshes) {
    std::printf("mesh load failed\n");
    return 1;
  }
  const Fixture fx(*meshes);
  test_cold_tick_parity(fx);
  test_touch_accumulation(fx);
  test_goal_early_stop(fx);
  test_hot_early_stop_and_parity(fx);
  if (failures == 0) std::printf("rl_step passed\n");
  return failures == 0 ? 0 : 1;
}
