#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "rsc/rl_reward.h"

namespace {

using namespace rsc::reward;

int g_failures = 0;
int g_checks = 0;
float g_max_parity_error = 0.f;

void check(bool ok, const char* name) {
  ++g_checks;
  if (ok) return;
  ++g_failures;
  std::printf("FAIL: %s\n", name);
}

void near(float got, float want, float tol, const char* name) {
  ++g_checks;
  if (std::fabs(got - want) <= tol) return;
  ++g_failures;
  std::printf("FAIL: %s got %.9g want %.9g diff %.3g\n", name, got, want,
              std::fabs(got - want));
}

struct Pair {
  float blue;
  float orange;
};

Pair eval(const RewardConfig& cfg, const RewardSnapshot& snap) {
  float out[2] = {0.f, 0.f};
  evaluate_reward(cfg, snap, out);
  return {out[0], out[1]};
}

RewardTerm& add_term(RewardConfig& cfg, uint32_t kind, uint32_t flags,
                     float weight) {
  RewardTerm& term = cfg.terms[cfg.term_count];
  term = RewardTerm{};
  term.kind = kind;
  term.flags = flags;
  term.weight = weight;
  ++cfg.term_count;
  return term;
}

struct Rng {
  uint32_t state;

  uint32_t next() {
    uint32_t x = state != 0u ? state : 0x9e3779b9u;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
  }

  float unit() { return static_cast<float>(next() >> 8) * (1.f / 16777216.f); }

  float range(float lo, float hi) { return lo + (hi - lo) * unit(); }

  uint32_t below(uint32_t n) { return next() % n; }
};

void test_goal_targets() {
  RewardSnapshot snap{};
  RewardConfig cfg{};
  add_term(cfg, kRewardGoalEvent, kRewardTargetBoth | kRewardZeroSum, 10.f);
  check(validate_reward_config(cfg) == 0u, "goal config valid");
  snap.events.goal = 1.f;
  Pair p = eval(cfg, snap);
  near(p.blue, 10.f, 1e-6f, "goal blue score blue reward");
  near(p.orange, -10.f, 1e-6f, "goal blue score orange zero sum");
  snap.events.goal = -1.f;
  p = eval(cfg, snap);
  near(p.blue, -10.f, 1e-6f, "goal orange score blue loss");
  near(p.orange, 10.f, 1e-6f, "goal orange score orange reward");
  RewardConfig blue_only{};
  add_term(blue_only, kRewardGoalEvent, kRewardTargetBlue, 10.f);
  snap.events.goal = 1.f;
  p = eval(blue_only, snap);
  near(p.blue, 10.f, 1e-6f, "goal blue mask");
  near(p.orange, 0.f, 0.f, "goal blue mask orange untouched");
  RewardConfig orange_only{};
  add_term(orange_only, kRewardGoalEvent, kRewardTargetOrange | kRewardZeroSum,
           10.f);
  p = eval(orange_only, snap);
  near(p.blue, 0.f, 0.f, "goal orange-only zero sum blue untouched");
  near(p.orange, -10.f, 1e-6f, "goal orange-only zero sum sign");
  RewardConfig direct{};
  add_term(direct, kRewardGoalEvent, kRewardTargetBoth, 10.f);
  snap.events.goal = -1.f;
  p = eval(direct, snap);
  near(p.blue, -10.f, 1e-6f, "goal direct blue signed");
  near(p.orange, 10.f, 1e-6f, "goal direct orange signed");
}

void test_constant_and_additive() {
  RewardConfig cfg{};
  add_term(cfg, kRewardConstant, kRewardTargetBoth, 0.25f);
  add_term(cfg, kRewardGoalEvent, kRewardTargetBoth | kRewardZeroSum, 10.f);
  RewardSnapshot snap{};
  snap.events.goal = 1.f;
  Pair p = eval(cfg, snap);
  near(p.blue, 10.25f, 1e-6f, "additive blue");
  near(p.orange, -9.75f, 1e-6f, "additive orange");
  RewardConfig only_blue{};
  add_term(only_blue, kRewardConstant, kRewardTargetBlue, 0.25f);
  p = eval(only_blue, snap);
  near(p.blue, 0.25f, 1e-6f, "constant blue only");
  near(p.orange, 0.f, 0.f, "constant blue only orange zero");
  RewardConfig only_orange{};
  add_term(only_orange, kRewardConstant, kRewardTargetOrange, 0.5f);
  p = eval(only_orange, snap);
  near(p.blue, 0.f, 0.f, "constant orange only blue zero");
  near(p.orange, 0.5f, 1e-6f, "constant orange only");
  RewardConfig zero{};
  add_term(zero, kRewardConstant, kRewardTargetBoth | kRewardZeroSum, 0.5f);
  p = eval(zero, snap);
  near(p.blue, 0.5f, 1e-6f, "constant zero sum blue");
  near(p.orange, -0.5f, 1e-6f, "constant zero sum orange");
  RewardConfig zero_orange{};
  add_term(zero_orange, kRewardConstant, kRewardTargetOrange | kRewardZeroSum,
           0.5f);
  p = eval(zero_orange, snap);
  near(p.blue, 0.f, 0.f, "constant zero sum orange-only blue zero");
  near(p.orange, -0.5f, 1e-6f, "constant zero sum orange-only sign");
}

void test_ball_velocity_to_goal() {
  RewardConfig cfg{};
  RewardTerm& t = add_term(cfg, kRewardBallVelocityToGoal,
                           kRewardTargetBoth | kRewardTeamOrient, 0.08f);
  t.p[kBallVelAxisParam] = 1.f;
  t.p[kBallVelScaleParam] = 2300.f;
  t.p[kBallVelSignParam] = 1.f;
  RewardSnapshot snap{};
  snap.ball.vel[1] = 1150.f;
  Pair p = eval(cfg, snap);
  near(p.blue, 0.04f, 1e-6f, "ball velocity blue y");
  near(p.orange, -0.04f, 1e-6f, "ball velocity orange y mirrored");
  t.p[kBallVelAxisParam] = 0.f;
  snap.ball.vel[1] = 0.f;
  snap.ball.vel[0] = 230.f;
  p = eval(cfg, snap);
  near(p.blue, 0.008f, 1e-6f, "ball velocity blue x mirrored");
  near(p.orange, -0.008f, 1e-6f, "ball velocity orange x mirrored");
  t.p[kBallVelAxisParam] = 2.f;
  snap.ball.vel[0] = 0.f;
  snap.ball.vel[2] = 460.f;
  p = eval(cfg, snap);
  near(p.blue, 0.016f, 1e-6f, "ball velocity blue z");
  near(p.orange, 0.016f, 1e-6f, "ball velocity orange z not mirrored");
  t.p[kBallVelAxisParam] = 1.f;
  snap.ball.vel[2] = 0.f;
  snap.ball.vel[1] = 1150.f;
  t.p[kBallVelSignParam] = -1.f;
  p = eval(cfg, snap);
  near(p.blue, -0.04f, 1e-6f, "ball velocity sign param blue");
  near(p.orange, 0.04f, 1e-6f, "ball velocity sign param orange");
  t.p[kBallVelSignParam] = 1.f;
  t.flags = kRewardTargetBoth;
  p = eval(cfg, snap);
  near(p.blue, 0.04f, 1e-6f, "ball velocity world blue");
  near(p.orange, 0.04f, 1e-6f, "ball velocity world orange same");
  t.flags = kRewardTargetBoth | kRewardZeroSum;
  p = eval(cfg, snap);
  near(p.blue, 0.04f, 1e-6f, "ball velocity zero sum blue");
  near(p.orange, -0.04f, 1e-6f, "ball velocity zero sum orange");
  t.flags = kRewardTargetOrange | kRewardTeamOrient;
  p = eval(cfg, snap);
  near(p.blue, 0.f, 0.f, "ball velocity orange only blue zero");
  near(p.orange, -0.04f, 1e-6f, "ball velocity orange only direct");
  t.flags = kRewardTargetOrange | kRewardZeroSum;
  p = eval(cfg, snap);
  near(p.blue, 0.f, 0.f, "ball velocity orange-only zero sum blue zero");
  near(p.orange, -0.04f, 1e-6f, "ball velocity orange-only zero sum sign");
  near(rl_team_sign(0u), 1.f, 0.f, "team sign blue");
  near(rl_team_sign(1u), -1.f, 0.f, "team sign orange");
  near(rl_team_axis_sign(1u, 0u), -1.f, 0.f, "team axis orange x");
  near(rl_team_axis_sign(1u, 1u), -1.f, 0.f, "team axis orange y");
  near(rl_team_axis_sign(1u, 2u), 1.f, 0.f, "team axis orange z");
}

void test_touch_base_and_event_state() {
  RewardConfig base{};
  RewardTerm& b = add_term(base, kRewardTouchEvent, kRewardTargetBoth, 1.f);
  b.p[kTouchBaseParam] = 0.15f;
  RewardSnapshot snap{};
  Pair p = eval(base, snap);
  near(p.blue, 0.f, 0.f, "touch no event blue");
  near(p.orange, 0.f, 0.f, "touch no event orange");
  snap.events.touch[0] = 1u;
  p = eval(base, snap);
  near(p.blue, 0.15f, 1e-6f, "touch base blue");
  near(p.orange, 0.f, 0.f, "touch base orange absent");
  snap.events.touch[1] = 2u;
  p = eval(base, snap);
  near(p.blue, 0.15f, 1e-6f, "touch aggregated blue");
  near(p.orange, 0.15f, 1e-6f, "touch aggregated orange");
  RewardConfig cfg{};
  RewardTerm& t =
      add_term(cfg, kRewardTouchEvent,
               kRewardTargetBoth | kRewardTeamOrient | kRewardTouchAerial, 1.f);
  t.p[kTouchBaseParam] = 0.15f;
  t.p[kTouchHeightThresholdParam] = 250.f;
  t.p[kTouchHeightScaleParam] = 1400.f;
  t.p[kTouchHeightCapParam] = 1.2f;
  t.p[kTouchDirectionScaleParam] = 2300.f;
  t.p[kTouchModifierWeightParam] = 2.f;
  RewardSnapshot ev{};
  ev.ball.pos[2] = 100.f;
  ev.ball.vel[1] = -2300.f;
  ev.events.touch[0] = 1u;
  ev.events.touch_state_mask = 1u;
  ev.events.touch_ball_pos[0][0] = 10.f;
  ev.events.touch_ball_pos[0][1] = -3400.f;
  ev.events.touch_ball_pos[0][2] = 500.f;
  ev.events.touch_ball_vel[0][1] = 2300.f;
  ev.events.touch_max_ball_z[0] = 800.f;
  ev.events.touch[1] = 1u;
  p = eval(cfg, ev);
  const float h = (800.f - 250.f) / 1400.f;
  const float blue_want = 0.15f + 2.f * (0.4f + h) * (0.5f + 1.f);
  near(p.blue, blue_want, 1e-5f, "touch event state preferred blue");
  near(p.orange, 0.15f, 1e-6f, "touch event mask fallback orange base");
  ev.events.touch_state_mask = 3u;
  ev.events.touch_ball_pos[1][1] = 3400.f;
  ev.events.touch_ball_pos[1][2] = 500.f;
  ev.events.touch_ball_vel[1][1] = -2300.f;
  ev.events.touch_max_ball_z[1] = 800.f;
  p = eval(cfg, ev);
  near(p.blue, blue_want, 1e-5f, "touch event both blue");
  near(p.orange, blue_want, 1e-5f, "touch event both orange mirrored");
  t.flags |= kRewardTouchSnapshot;
  p = eval(cfg, ev);
  near(p.blue, 0.15f, 1e-6f, "touch force snapshot blue base");
  near(p.orange, 0.15f, 1e-6f, "touch force snapshot orange base");
}

void test_touch_aerial_modifier() {
  RewardConfig cfg{};
  RewardTerm& t =
      add_term(cfg, kRewardTouchEvent,
               kRewardTargetBoth | kRewardTeamOrient | kRewardTouchAerial, 1.f);
  t.p[kTouchBaseParam] = 0.1f;
  t.p[kTouchHeightThresholdParam] = 250.f;
  t.p[kTouchHeightScaleParam] = 1400.f;
  t.p[kTouchHeightCapParam] = 1.2f;
  t.p[kTouchDirectionScaleParam] = 2300.f;
  t.p[kTouchModifierWeightParam] = 2.f;
  RewardSnapshot snap{};
  snap.events.touch[0] = 1u;
  snap.events.touch[1] = 1u;
  snap.events.touch_state_mask = 3u;
  snap.events.touch_ball_pos[0][1] = -3400.f;
  snap.events.touch_ball_vel[0][1] = 1150.f;
  snap.events.touch_max_ball_z[0] = 600.f;
  snap.events.touch_ball_pos[1][1] = 3400.f;
  snap.events.touch_ball_vel[1][1] = -1150.f;
  snap.events.touch_max_ball_z[1] = 600.f;
  Pair p = eval(cfg, snap);
  const float base_want = 0.1f + 2.f * (0.4f + 0.25f) * (0.5f + 0.5f);
  near(p.blue, base_want, 1e-5f, "touch aerial blue");
  near(p.orange, base_want, 1e-5f, "touch aerial orange mirrored");
  snap.events.touch_ball_pos[0][1] = -4000.f;
  snap.events.touch_ball_vel[0][1] = 2300.f;
  snap.events.touch_ball_pos[1][1] = 4000.f;
  snap.events.touch_ball_vel[1][1] = -2300.f;
  p = eval(cfg, snap);
  const float full_dir_want = 0.1f + 2.f * (0.4f + 0.25f) * (0.5f + 1.f);
  near(p.blue, full_dir_want, 1e-5f,
       "touch aerial only ignores backboard blue");
  near(p.orange, full_dir_want, 1e-5f,
       "touch aerial only ignores backboard orange");
  snap.events.touch_max_ball_z[0] = 250.f;
  snap.events.touch_ball_pos[0][2] = 100.f;
  snap.events.touch_max_ball_z[1] = 250.f;
  snap.events.touch_ball_pos[1][2] = 100.f;
  p = eval(cfg, snap);
  near(p.blue, 0.1f, 1e-6f, "touch aerial threshold strict blue");
  near(p.orange, 0.1f, 1e-6f, "touch aerial threshold strict orange");
  snap.events.touch_max_ball_z[0] = 3050.f;
  snap.events.touch_ball_vel[0][1] = -500.f;
  snap.events.touch_max_ball_z[1] = 3050.f;
  snap.events.touch_ball_vel[1][1] = 500.f;
  p = eval(cfg, snap);
  const float capped = 0.1f + 2.f * (0.4f + 1.2f) * 0.5f;
  near(p.blue, capped, 1e-5f, "touch aerial cap and zero direction clamp");
  near(p.orange, capped, 1e-5f, "touch aerial mirrored direction clamp");
}

void test_touch_backboard_modifier() {
  RewardConfig cfg{};
  RewardTerm& t = add_term(
      cfg, kRewardTouchEvent,
      kRewardTargetBoth | kRewardTeamOrient | kRewardTouchBackboard, 1.f);
  t.p[kTouchBaseParam] = 0.f;
  t.p[kTouchHeightThresholdParam] = 250.f;
  t.p[kTouchHeightScaleParam] = 1400.f;
  t.p[kTouchHeightCapParam] = 1.2f;
  t.p[kTouchModifierWeightParam] = 1.5f;
  t.p[kTouchBackboardPositionThresholdParam] = -3200.f;
  t.p[kTouchBackboardVelocityThresholdParam] = 200.f;
  RewardSnapshot snap{};
  snap.events.touch[0] = 1u;
  snap.events.touch[1] = 1u;
  snap.events.touch_state_mask = 3u;
  snap.events.touch_ball_pos[0][1] = -3400.f;
  snap.events.touch_ball_vel[0][1] = 1150.f;
  snap.events.touch_max_ball_z[0] = 600.f;
  snap.events.touch_ball_pos[1][1] = 3400.f;
  snap.events.touch_ball_vel[1][1] = -1150.f;
  snap.events.touch_max_ball_z[1] = 600.f;
  Pair p = eval(cfg, snap);
  const float want = 1.5f * (0.5f + 0.25f);
  near(p.blue, want, 1e-5f, "touch backboard blue");
  near(p.orange, want, 1e-5f, "touch backboard orange mirrored");
  snap.events.touch_max_ball_z[0] = 250.f;
  snap.events.touch_ball_pos[0][2] = 100.f;
  snap.events.touch_max_ball_z[1] = 250.f;
  snap.events.touch_ball_pos[1][2] = 100.f;
  p = eval(cfg, snap);
  near(p.blue, 0.f, 0.f, "touch backboard below height blue");
  near(p.orange, 0.f, 0.f, "touch backboard below height orange");
  snap.events.touch_max_ball_z[0] = 600.f;
  snap.events.touch_max_ball_z[1] = 600.f;
  snap.events.touch_ball_pos[0][1] = -3200.f;
  snap.events.touch_ball_vel[0][1] = 200.f;
  snap.events.touch_ball_pos[1][1] = 3200.f;
  snap.events.touch_ball_vel[1][1] = -200.f;
  p = eval(cfg, snap);
  near(p.blue, 0.f, 0.f, "touch backboard position velocity strict blue");
  near(p.orange, 0.f, 0.f, "touch backboard position velocity strict orange");
  snap.events.touch_ball_pos[0][1] = -3201.f;
  snap.events.touch_ball_vel[0][1] = 201.f;
  snap.events.touch_ball_pos[1][1] = 3201.f;
  snap.events.touch_ball_vel[1][1] = -201.f;
  p = eval(cfg, snap);
  near(p.blue, want, 1e-5f, "touch backboard just inside blue");
  near(p.orange, want, 1e-5f, "touch backboard just inside orange");
}

void test_boost_pickup_base() {
  RewardConfig cfg{};
  RewardTerm& t = add_term(cfg, kRewardBoostPickup, kRewardTargetBoth, 0.15f);
  t.p[kPickupScaleParam] = 100.f;
  RewardSnapshot snap{};
  snap.cars[0].boost = 80.f;
  snap.cars[1].boost = 40.f;
  snap.history.prev_boost[0] = 50.f;
  snap.history.prev_boost[1] = 60.f;
  Pair p = eval(cfg, snap);
  near(p.blue, 0.15f * (30.f / 100.f), 1e-6f, "boost pickup blue");
  near(p.orange, 0.f, 0.f, "boost pickup orange decreased");
  snap.cars[1].boost = 55.f;
  snap.history.prev_boost[1] = 40.f;
  p = eval(cfg, snap);
  near(p.blue, 0.045f, 1e-6f, "boost pickup blue with both");
  near(p.orange, 0.15f * (15.f / 100.f), 1e-6f, "boost pickup orange");
  snap.cars[0].boost = 50.f;
  snap.history.prev_boost[0] = 50.f;
  snap.cars[1].boost = 20.f;
  snap.history.prev_boost[1] = 60.f;
  p = eval(cfg, snap);
  near(p.blue, 0.f, 0.f, "boost pickup equal delta zero blue");
  near(p.orange, 0.f, 0.f, "boost pickup negative delta zero orange");
  RewardConfig orange_only{};
  RewardTerm& o =
      add_term(orange_only, kRewardBoostPickup, kRewardTargetOrange, 0.3f);
  o.p[kPickupScaleParam] = 50.f;
  snap.cars[1].boost = 80.f;
  snap.history.prev_boost[1] = 30.f;
  p = eval(orange_only, snap);
  near(p.blue, 0.f, 0.f, "boost pickup orange mask leaves blue zero");
  near(p.orange, 0.3f, 1e-6f, "boost pickup orange custom scale");
}

void test_boost_pickup_conditions() {
  RewardConfig cfg{};
  RewardTerm& t = add_term(cfg, kRewardBoostPickup,
                           kRewardTargetBoth | (kRewardConditionBallPos
                                                << kRewardConditionSourceShift),
                           0.15f);
  t.p[kPickupScaleParam] = 100.f;
  t.p[kPickupConditionAxisParam] = 2.f;
  t.p[kPickupConditionThresholdParam] = 500.f;
  RewardSnapshot snap{};
  snap.cars[0].boost = 80.f;
  snap.cars[1].boost = 60.f;
  snap.history.prev_boost[0] = 50.f;
  snap.history.prev_boost[1] = 50.f;
  snap.ball.pos[2] = 600.f;
  Pair p = eval(cfg, snap);
  near(p.blue, 0.045f, 1e-6f, "pickup ball pos condition blue pass");
  near(p.orange, 0.015f, 1e-6f, "pickup ball pos condition orange pass");
  snap.ball.pos[2] = 400.f;
  p = eval(cfg, snap);
  near(p.blue, 0.f, 0.f, "pickup ball pos condition blue fail");
  near(p.orange, 0.f, 0.f, "pickup ball pos condition orange fail");
  t.flags |= kRewardInvertCondition;
  p = eval(cfg, snap);
  near(p.blue, 0.045f, 1e-6f, "pickup inverted condition blue pass");
  near(p.orange, 0.015f, 1e-6f, "pickup inverted condition orange pass");
  snap.ball.pos[2] = 600.f;
  p = eval(cfg, snap);
  near(p.blue, 0.f, 0.f, "pickup inverted condition blue fail");
  near(p.orange, 0.f, 0.f, "pickup inverted condition orange fail");
  t.flags = kRewardTargetBoth | kRewardTeamOrient |
            (kRewardConditionCarPos << kRewardConditionSourceShift);
  t.p[kPickupConditionAxisParam] = 0.f;
  t.p[kPickupConditionThresholdParam] = -1000.f;
  snap.cars[0].pos[0] = 1500.f;
  snap.cars[1].pos[0] = 1500.f;
  p = eval(cfg, snap);
  near(p.blue, 0.045f, 1e-6f, "pickup oriented car pos blue pass");
  near(p.orange, 0.f, 0.f, "pickup oriented car pos orange fail");
  snap.cars[1].pos[0] = -1500.f;
  p = eval(cfg, snap);
  near(p.orange, 0.015f, 1e-6f, "pickup oriented car pos orange pass");
  t.flags = kRewardTargetBoth |
            (kRewardConditionBoost << kRewardConditionSourceShift);
  t.p[kPickupConditionAxisParam] = 7.f;
  t.p[kPickupConditionThresholdParam] = 50.f;
  snap.cars[1].boost = 40.f;
  p = eval(cfg, snap);
  near(p.blue, 0.045f, 1e-6f, "pickup boost condition blue pass");
  near(p.orange, 0.f, 0.f, "pickup boost condition orange fail");
  t.p[kPickupConditionThresholdParam] = 30.f;
  snap.history.prev_boost[1] = 20.f;
  p = eval(cfg, snap);
  near(p.orange, 0.03f, 1e-6f, "pickup boost condition orange pass");
}

void test_boost_burn_penalty() {
  RewardConfig cfg{};
  RewardTerm& t =
      add_term(cfg, kRewardBoostBurnPenalty, kRewardTargetBoth, -0.015f);
  t.p[kBurnDistanceThresholdParam] = 2200.f;
  t.p[kBurnAxisParam] = 1.f;
  RewardSnapshot snap{};
  snap.ball.pos[1] = 2500.f;
  snap.cars[0].pos[1] = 100.f;
  snap.cars[0].boost = 20.f;
  snap.history.prev_boost[0] = 50.f;
  snap.cars[1].boost = 50.f;
  snap.history.prev_boost[1] = 50.f;
  Pair p = eval(cfg, snap);
  near(p.blue, -0.015f, 1e-7f, "boost burn far blue");
  near(p.orange, 0.f, 0.f, "boost burn orange no burn");
  snap.cars[0].boost = 70.f;
  snap.history.prev_boost[0] = 70.f;
  snap.cars[1].pos[1] = -3000.f;
  snap.cars[1].boost = 10.f;
  snap.history.prev_boost[1] = 30.f;
  p = eval(cfg, snap);
  near(p.blue, 0.f, 0.f, "boost burn blue no burn even far");
  near(p.orange, -0.015f, 1e-7f, "boost burn far orange");
  snap.cars[0].pos[1] = 300.f;
  snap.cars[0].boost = 10.f;
  snap.history.prev_boost[0] = 50.f;
  p = eval(cfg, snap);
  near(p.blue, 0.f, 0.f, "boost burn distance equal threshold no penalty");
  snap.cars[0].pos[1] = 299.f;
  p = eval(cfg, snap);
  near(p.blue, -0.015f, 1e-7f, "boost burn just beyond threshold blue");
  snap.cars[0].pos[0] = 5000.f;
  snap.cars[0].pos[1] = 2500.f;
  t.p[kBurnAxisParam] = 0.f;
  p = eval(cfg, snap);
  near(p.blue, -0.015f, 1e-7f, "boost burn x axis");
  t.weight = -0.03f;
  p = eval(cfg, snap);
  near(p.blue, -0.03f, 1e-7f, "boost burn weight scaling");
}

void test_zone_position() {
  RewardConfig cfg{};
  RewardTerm& t = add_term(cfg, kRewardZonePosition,
                           kRewardTargetBoth | kRewardTeamOrient, 0.004f);
  t.p[kZoneBallAxisParam] = 1.f;
  t.p[kZoneBallThresholdParam] = -800.f;
  t.p[kZoneBallComparatorParam] = static_cast<float>(kRewardCompareLess);
  t.p[kZoneRelativeAxisParam] = 1.f;
  t.p[kZoneRelativeThresholdParam] = 0.f;
  t.p[kZoneRelativeComparatorParam] = static_cast<float>(kRewardCompareLess);
  RewardSnapshot snap{};
  snap.ball.pos[1] = -900.f;
  snap.cars[0].pos[1] = -1000.f;
  snap.cars[1].pos[1] = 0.f;
  Pair p = eval(cfg, snap);
  near(p.blue, 0.004f, 1e-7f, "zone blue own half goal side");
  near(p.orange, 0.f, 0.f, "zone orange not own half");
  snap.ball.pos[1] = 900.f;
  snap.cars[1].pos[1] = 1000.f;
  snap.cars[0].pos[1] = 0.f;
  p = eval(cfg, snap);
  near(p.blue, 0.f, 0.f, "zone blue not own half");
  near(p.orange, 0.004f, 1e-7f, "zone orange mirrored own half");
  snap.ball.pos[1] = -900.f;
  snap.cars[0].pos[1] = -1000.f;
  snap.cars[1].pos[1] = -1000.f;
  t.flags = kRewardTargetBoth;
  p = eval(cfg, snap);
  near(p.blue, 0.004f, 1e-7f, "zone world blue");
  near(p.orange, 0.004f, 1e-7f, "zone world orange same predicate");
  t.flags = kRewardTargetBoth | kRewardTeamOrient;
  snap.ball.pos[1] = -800.f;
  p = eval(cfg, snap);
  near(p.blue, 0.f, 0.f, "zone ball threshold strict blue");
  near(p.orange, 0.f, 0.f, "zone ball threshold strict orange");
  snap.ball.pos[1] = -900.f;
  snap.cars[0].pos[1] = -900.f;
  p = eval(cfg, snap);
  near(p.blue, 0.f, 0.f, "zone relative threshold strict blue");
}

void test_zone_conditions_and_axes() {
  RewardConfig cfg{};
  RewardTerm& t = add_term(
      cfg, kRewardZonePosition,
      kRewardTargetBoth | kRewardTeamOrient | kRewardInvertCondition, 0.004f);
  t.p[kZoneBallAxisParam] = 1.f;
  t.p[kZoneBallThresholdParam] = -800.f;
  t.p[kZoneBallComparatorParam] = static_cast<float>(kRewardCompareLess);
  t.p[kZoneRelativeAxisParam] = 1.f;
  t.p[kZoneRelativeThresholdParam] = 0.f;
  t.p[kZoneRelativeComparatorParam] = static_cast<float>(kRewardCompareLess);
  RewardSnapshot snap{};
  snap.ball.pos[1] = -900.f;
  snap.cars[0].pos[1] = -1000.f;
  Pair p = eval(cfg, snap);
  near(p.blue, 0.f, 0.f, "zone invert blue predicate true becomes zero");
  near(p.orange, 0.004f, 1e-7f, "zone invert orange predicate false");
  t.flags = kRewardTargetBoth | kRewardTeamOrient;
  t.p[kZoneBallThresholdParam] = -800.f;
  t.p[kZoneBallComparatorParam] = static_cast<float>(kRewardCompareGreater);
  t.p[kZoneRelativeThresholdParam] = 0.f;
  t.p[kZoneRelativeComparatorParam] = static_cast<float>(kRewardCompareGreater);
  snap.ball.pos[1] = 900.f;
  snap.cars[0].pos[1] = 1000.f;
  p = eval(cfg, snap);
  near(p.blue, 0.004f, 1e-7f, "zone greater comparator blue");
  near(p.orange, 0.f, 0.f, "zone greater comparator orange out");
  t.p[kZoneBallAxisParam] = 0.f;
  t.p[kZoneRelativeAxisParam] = 0.f;
  t.p[kZoneBallComparatorParam] = static_cast<float>(kRewardCompareLess);
  t.p[kZoneRelativeComparatorParam] = static_cast<float>(kRewardCompareLess);
  snap.ball.pos[0] = -900.f;
  snap.ball.pos[1] = 0.f;
  snap.cars[0].pos[0] = -1000.f;
  p = eval(cfg, snap);
  near(p.blue, 0.004f, 1e-7f, "zone x axes blue");
  near(p.orange, 0.f, 0.f, "zone x axes orange mirrored out");
}

void test_whiff_base_and_orange() {
  RewardConfig cfg{};
  RewardTerm& t =
      add_term(cfg, kRewardSlowBallWhiff, kRewardTargetBoth, -0.35f);
  t.p[kWhiffSpeedThresholdParam] = 450.f;
  t.p[kWhiffHeightThresholdParam] = 220.f;
  t.p[kWhiffOtherDistanceThresholdParam] = 350.f;
  t.p[kWhiffActorDistanceThresholdParam] = 900.f;
  RewardSnapshot snap{};
  snap.ball.pos[2] = 100.f;
  snap.ball.vel[0] = 100.f;
  snap.ball.vel[1] = 100.f;
  snap.cars[0].pos[0] = 800.f;
  snap.cars[0].pos[2] = 100.f;
  snap.cars[0].is_flipping = 1u;
  snap.cars[1].pos[0] = 300.f;
  snap.cars[1].pos[2] = 100.f;
  snap.cars[1].is_flipping = 1u;
  snap.history.prev_flip[1] = 1u;
  Pair p = eval(cfg, snap);
  near(p.blue, -0.35f, 1e-7f, "whiff blue rising edge");
  near(p.orange, 0.f, 0.f, "whiff orange not rising edge");
  RewardSnapshot mirrored = snap;
  mirrored.cars[1].pos[0] = 800.f;
  mirrored.cars[0].pos[0] = 300.f;
  mirrored.cars[1].is_flipping = 1u;
  mirrored.history.prev_flip[1] = 0u;
  mirrored.cars[0].is_flipping = 1u;
  mirrored.history.prev_flip[0] = 1u;
  p = eval(cfg, mirrored);
  near(p.blue, 0.f, 0.f, "whiff mirrored blue not rising edge");
  near(p.orange, -0.35f, 1e-7f, "whiff mirrored orange rising edge");
}

void test_whiff_edges_and_full_speed() {
  RewardConfig cfg{};
  RewardTerm& t =
      add_term(cfg, kRewardSlowBallWhiff, kRewardTargetBoth, -0.35f);
  t.p[kWhiffSpeedThresholdParam] = 450.f;
  t.p[kWhiffHeightThresholdParam] = 220.f;
  t.p[kWhiffOtherDistanceThresholdParam] = 350.f;
  t.p[kWhiffActorDistanceThresholdParam] = 900.f;
  RewardSnapshot base{};
  base.ball.pos[2] = 100.f;
  base.ball.vel[0] = 100.f;
  base.ball.vel[1] = 100.f;
  base.cars[0].pos[0] = 800.f;
  base.cars[0].pos[2] = 100.f;
  base.cars[0].is_flipping = 1u;
  base.cars[1].pos[0] = 300.f;
  base.cars[1].pos[2] = 100.f;
  base.history.prev_flip[1] = 1u;
  RewardSnapshot s = base;
  s.events.touch[0] = 1u;
  near(eval(cfg, s).blue, 0.f, 0.f, "whiff touch blocks");
  s = base;
  s.cars[0].is_flipping = 0u;
  near(eval(cfg, s).blue, 0.f, 0.f, "whiff requires flipping");
  s = base;
  s.history.prev_flip[0] = 1u;
  near(eval(cfg, s).blue, 0.f, 0.f, "whiff requires rising edge");
  s = base;
  s.cars[1].pos[0] = 350.f;
  near(eval(cfg, s).blue, 0.f, 0.f, "whiff other distance strict boundary");
  s = base;
  s.cars[0].pos[0] = 900.f;
  near(eval(cfg, s).blue, 0.f, 0.f, "whiff actor distance strict boundary");
  s = base;
  s.ball.pos[2] = 220.f;
  near(eval(cfg, s).blue, 0.f, 0.f, "whiff ball height strict boundary");
  s = base;
  s.ball.vel[0] = 450.f;
  s.ball.vel[1] = 0.f;
  near(eval(cfg, s).blue, 0.f, 0.f, "whiff speed strict boundary");
  s = base;
  s.ball.vel[0] = 0.f;
  s.ball.vel[1] = 0.f;
  s.ball.vel[2] = 500.f;
  near(eval(cfg, s).blue, -0.35f, 1e-7f,
       "whiff default horizontal speed ignores vz");
  t.flags |= kRewardSlowWhiffFullSpeed;
  near(eval(cfg, s).blue, 0.f, 0.f, "whiff full speed flag includes vz");
  near(eval(cfg, base).blue, -0.35f, 1e-7f,
       "whiff full speed base still valid");
}

void test_event_count() {
  RewardSnapshot snap{};
  snap.events.touch[0] = 2u;
  snap.events.touch[1] = 1u;
  snap.events.bump[0] = 3u;
  snap.events.demo[1] = 1u;
  snap.events.pickup[0] = 1u;
  snap.events.pickup[1] = 4u;
  snap.events.bump_count = 5u;
  snap.events.demo_count = 2u;
  snap.events.pickup_amount = 27.5f;
  const uint32_t selectors[7] = {kRewardEventTouch,       kRewardEventBump,
                                 kRewardEventDemo,        kRewardEventPickup,
                                 kRewardEventBumpCount,   kRewardEventDemoCount,
                                 kRewardEventPickupAmount};
  const float want_blue[7] = {2.f, 3.f, 0.f, 1.f, 5.f, 2.f, 27.5f};
  const float want_orange[7] = {1.f, 0.f, 1.f, 4.f, 0.f, 0.f, 0.f};
  for (uint32_t i = 0u; i < 7u; ++i) {
    RewardConfig cfg{};
    RewardTerm& t = add_term(cfg, kRewardEventCount, kRewardTargetBoth, 1.f);
    t.p[kEventSelectorParam] = static_cast<float>(selectors[i]);
    Pair p = eval(cfg, snap);
    near(p.blue, want_blue[i], 1e-6f, "event count blue");
    near(p.orange, want_orange[i], 1e-6f, "event count orange");
  }
  RewardConfig z{};
  RewardTerm& t =
      add_term(z, kRewardEventCount, kRewardTargetBoth | kRewardZeroSum, 2.f);
  t.p[kEventSelectorParam] = static_cast<float>(kRewardEventBumpCount);
  Pair p = eval(z, snap);
  near(p.blue, 10.f, 1e-6f, "event count total zero sum blue");
  near(p.orange, -10.f, 1e-6f, "event count total zero sum orange");
}

void check_flag_case(const RewardSnapshot& snap, uint32_t selector,
                     float threshold, uint32_t flags, float weight,
                     float want_blue, float want_orange, const char* name) {
  RewardConfig cfg{};
  RewardTerm& t = add_term(cfg, kRewardEventFlag, flags, weight);
  t.p[kEventSelectorParam] = static_cast<float>(selector);
  t.p[kEventFlagThresholdParam] = threshold;
  Pair p = eval(cfg, snap);
  near(p.blue, want_blue, 1e-6f, name);
  near(p.orange, want_orange, 1e-6f, name);
}

void test_event_flags() {
  RewardSnapshot snap{};
  snap.events.touch[0] = 2u;
  snap.events.touch[1] = 1u;
  snap.events.bump[0] = 3u;
  snap.events.demo[1] = 1u;
  snap.events.pickup[0] = 1u;
  snap.events.pickup[1] = 4u;
  snap.events.bump_count = 5u;
  snap.events.demo_count = 2u;
  snap.events.pickup_amount = 27.5f;
  const uint32_t both = kRewardTargetBoth;
  check_flag_case(snap, kRewardEventTouch, 2.f, both, 1.f, 1.f, 0.f,
                  "event flag touch threshold per player");
  check_flag_case(snap, kRewardEventTouch, 1.f, both, 0.5f, 0.5f, 0.5f,
                  "event flag weight and inclusive threshold");
  check_flag_case(snap, kRewardEventBump, 1.f, both, 1.f, 1.f, 0.f,
                  "event flag bump blue only");
  check_flag_case(snap, kRewardEventDemo, 1.f, both, 1.f, 0.f, 1.f,
                  "event flag demo orange only");
  check_flag_case(snap, kRewardEventPickup, 2.f, both, 1.f, 0.f, 1.f,
                  "event flag pickup orange");
  check_flag_case(snap, kRewardEventBumpCount, 5.f, both, 1.f, 1.f, 0.f,
                  "event flag bump count total");
  check_flag_case(snap, kRewardEventBumpCount, 6.f, both, 1.f, 0.f, 0.f,
                  "event flag bump count below threshold");
  check_flag_case(snap, kRewardEventPickupAmount, 27.5f, both, 1.f, 1.f, 0.f,
                  "event flag pickup amount inclusive");
  check_flag_case(snap, kRewardEventDemoCount, 2.f,
                  kRewardTargetBoth | kRewardZeroSum, 1.f, 1.f, -1.f,
                  "event flag total zero sum");
  check_flag_case(snap, kRewardEventTouch, 2.f,
                  kRewardTargetBoth | kRewardInvertCondition, 1.f, 0.f, 1.f,
                  "event flag inverted touch threshold");
  check_flag_case(snap, kRewardEventTouch, 2.f, kRewardTargetOrange, 1.f, 0.f,
                  0.f, "event flag orange mask");
}

void test_distance_condition() {
  RewardConfig cfg{};
  RewardTerm& t =
      add_term(cfg, kRewardDistanceCondition, kRewardTargetBoth, 2.f);
  t.p[kDistanceThresholdParam] = 300.f;
  t.p[kDistanceComparatorParam] = static_cast<float>(kRewardCompareLessEqual);
  t.p[kDistanceSelectorParam] = static_cast<float>(kRewardDistanceCarBall);
  RewardSnapshot snap{};
  snap.cars[0].pos[0] = 300.f;
  snap.cars[1].pos[1] = 400.f;
  Pair p = eval(cfg, snap);
  near(p.blue, 2.f, 1e-6f, "distance car ball blue inclusive");
  near(p.orange, 0.f, 0.f, "distance car ball orange out");
  t.p[kDistanceThresholdParam] = 500.f;
  t.p[kDistanceSelectorParam] = static_cast<float>(kRewardDistanceCarCar);
  p = eval(cfg, snap);
  near(p.blue, 2.f, 1e-6f, "distance car car blue");
  near(p.orange, 2.f, 1e-6f, "distance car car orange symmetric");
  t.p[kDistanceThresholdParam] = 499.f;
  p = eval(cfg, snap);
  near(p.blue, 0.f, 0.f, "distance car car below threshold blue");
  near(p.orange, 0.f, 0.f, "distance car car below threshold orange");
  t.p[kDistanceThresholdParam] = 300.f;
  t.p[kDistanceSelectorParam] = static_cast<float>(kRewardDistanceOtherBall);
  p = eval(cfg, snap);
  near(p.blue, 0.f, 0.f, "distance other ball blue uses orange");
  near(p.orange, 2.f, 1e-6f, "distance other ball orange uses blue");
  t.flags = kRewardTargetBoth | kRewardInvertCondition;
  p = eval(cfg, snap);
  near(p.blue, 2.f, 1e-6f, "distance inverted blue");
  near(p.orange, 0.f, 0.f, "distance inverted orange");
  t.flags = kRewardTargetBoth;
  t.p[kDistanceSelectorParam] = static_cast<float>(kRewardDistanceCarBall);
  t.p[kDistanceComparatorParam] = static_cast<float>(kRewardCompareGreater);
  t.p[kDistanceThresholdParam] = 350.f;
  p = eval(cfg, snap);
  near(p.blue, 0.f, 0.f, "distance greater blue out");
  near(p.orange, 2.f, 1e-6f, "distance greater orange in");
}

void test_action_cost() {
  RewardConfig cfg{};
  RewardTerm& t = add_term(cfg, kRewardActionCost, kRewardTargetBoth, -1.f);
  t.p[kActionComponentParam] = 0.f;
  t.p[kActionDeadzoneParam] = 0.5f;
  RewardSnapshot snap{};
  snap.history.prev_actions[0][0] = 0.8f;
  snap.history.prev_actions[1][0] = -0.4f;
  Pair p = eval(cfg, snap);
  near(p.blue, -0.8f, 1e-6f, "action signed penalty blue");
  near(p.orange, 0.f, 0.f, "action deadzone orange suppressed");
  snap.history.prev_actions[1][0] = -0.7f;
  p = eval(cfg, snap);
  near(p.blue, -0.8f, 1e-6f, "action signed blue negative weight");
  near(p.orange, 0.7f, 1e-6f, "action signed orange negative component");
  t.flags = kRewardTargetBoth | kRewardActionAbsolute;
  p = eval(cfg, snap);
  near(p.blue, -0.8f, 1e-6f, "action absolute blue penalty");
  near(p.orange, -0.7f, 1e-6f, "action absolute orange penalty");
  snap.history.prev_actions[1][0] = -0.5f;
  p = eval(cfg, snap);
  near(p.orange, 0.f, 0.f, "action deadzone inclusive boundary");
  t.p[kActionComponentParam] = 4.f;
  t.p[kActionDeadzoneParam] = 0.f;
  t.weight = -2.f;
  t.flags = kRewardTargetBoth;
  snap.history.prev_actions[0][4] = -0.3f;
  snap.history.prev_actions[1][4] = 0.25f;
  p = eval(cfg, snap);
  near(p.blue, 0.6f, 1e-6f, "action component four signed blue");
  near(p.orange, -0.5f, 1e-6f, "action component four signed orange");
}

void test_state_delta_car_pos() {
  RewardConfig cfg{};
  RewardTerm& t = add_term(cfg, kRewardStateDelta, kRewardTargetBoth, 0.5f);
  t.p[kDeltaSelectorParam] = static_cast<float>(kRewardStateCarPos);
  t.p[kDeltaAxisParam] = 1.f;
  t.p[kDeltaScaleParam] = 100.f;
  t.p[kDeltaDeadzoneParam] = 10.f;
  RewardSnapshot snap{};
  snap.history.prev_car_pos[0][1] = 100.f;
  snap.history.prev_car_pos[1][1] = 300.f;
  snap.cars[0].pos[1] = 140.f;
  snap.cars[1].pos[1] = 295.f;
  Pair p = eval(cfg, snap);
  near(p.blue, 0.2f, 1e-6f, "state delta car pos blue");
  near(p.orange, 0.f, 0.f, "state delta car pos orange inside deadzone");
  snap.cars[0].pos[1] = 110.f;
  snap.cars[1].pos[1] = 320.f;
  p = eval(cfg, snap);
  near(p.blue, 0.f, 0.f, "state delta deadzone inclusive boundary");
  near(p.orange, 0.1f, 1e-6f, "state delta car pos orange outside");
  t.flags = kRewardTargetBoth | kRewardTeamOrient;
  p = eval(cfg, snap);
  near(p.orange, -0.1f, 1e-6f, "state delta team orient orange y");
  t.p[kDeltaAxisParam] = 2.f;
  snap.cars[0].pos[1] = 0.f;
  snap.cars[1].pos[1] = 0.f;
  snap.history.prev_car_pos[0][2] = 50.f;
  snap.history.prev_car_pos[1][2] = 50.f;
  snap.cars[0].pos[2] = 80.f;
  snap.cars[1].pos[2] = 80.f;
  p = eval(cfg, snap);
  near(p.blue, 0.15f, 1e-6f, "state delta z not mirrored blue");
  near(p.orange, 0.15f, 1e-6f, "state delta z not mirrored orange");
}

void test_state_delta_vectors_and_boost() {
  RewardConfig cfg{};
  RewardTerm& t = add_term(cfg, kRewardStateDelta, kRewardTargetBoth, 0.25f);
  t.p[kDeltaSelectorParam] = static_cast<float>(kRewardStateCarVel);
  t.p[kDeltaAxisParam] = 1.f;
  t.p[kDeltaScaleParam] = 10.f;
  t.p[kDeltaDeadzoneParam] = 5.f;
  RewardSnapshot snap{};
  snap.history.prev_car_vel[0][1] = 50.f;
  snap.history.prev_car_vel[1][1] = 50.f;
  snap.cars[0].vel[1] = 110.f;
  snap.cars[1].vel[1] = 30.f;
  Pair p = eval(cfg, snap);
  near(p.blue, 1.5f, 1e-6f, "state delta car vel blue");
  near(p.orange, -0.5f, 1e-6f, "state delta car vel orange");
  t.flags = kRewardTargetBoth | kRewardTeamOrient;
  p = eval(cfg, snap);
  near(p.blue, 1.5f, 1e-6f, "state delta car vel oriented blue");
  near(p.orange, 0.5f, 1e-6f, "state delta car vel oriented orange");
  t.flags = kRewardTargetBoth;
  t.p[kDeltaSelectorParam] = static_cast<float>(kRewardStateBallPos);
  t.p[kDeltaAxisParam] = 1.f;
  t.p[kDeltaScaleParam] = 100.f;
  t.p[kDeltaDeadzoneParam] = 0.f;
  snap.history.prev_ball_pos[1] = 100.f;
  snap.ball.pos[1] = 150.f;
  p = eval(cfg, snap);
  near(p.blue, 0.125f, 1e-6f, "state delta ball pos blue");
  near(p.orange, 0.125f, 1e-6f, "state delta ball pos world orange");
  t.flags = kRewardTargetBoth | kRewardTeamOrient;
  p = eval(cfg, snap);
  near(p.blue, 0.125f, 1e-6f, "state delta ball pos oriented blue");
  near(p.orange, -0.125f, 1e-6f, "state delta ball pos oriented orange");
  t.flags = kRewardTargetBoth;
  t.p[kDeltaSelectorParam] = static_cast<float>(kRewardStateBallVel);
  t.p[kDeltaScaleParam] = 10.f;
  t.p[kDeltaDeadzoneParam] = 1.f;
  snap.history.prev_ball_vel[2] = 100.f;
  snap.ball.vel[2] = 131.f;
  t.p[kDeltaAxisParam] = 2.f;
  p = eval(cfg, snap);
  near(p.blue, 31.f / 10.f * 0.25f, 1e-6f, "state delta ball vel blue");
  near(p.orange, 31.f / 10.f * 0.25f, 1e-6f, "state delta ball vel orange");
  t.p[kDeltaSelectorParam] = static_cast<float>(kRewardStateCarBoost);
  t.p[kDeltaScaleParam] = 10.f;
  t.p[kDeltaDeadzoneParam] = 5.f;
  snap.cars[0].boost = 80.f;
  snap.history.prev_boost[0] = 60.f;
  snap.cars[1].boost = 40.f;
  snap.history.prev_boost[1] = 60.f;
  p = eval(cfg, snap);
  near(p.blue, 0.5f, 1e-6f, "state delta boost blue");
  near(p.orange, -0.5f, 1e-6f, "state delta boost orange");
}

const float kActions[2][8] = {
    {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f},
    {-0.1f, -0.2f, -0.3f, -0.4f, -0.5f, -0.6f, -0.7f, -0.8f}};

void test_history_update_and_touch_counter() {
  RewardConfig cfg{};
  cfg.timeout_steps = 3u;
  cfg.max_episode_steps = 100u;
  RewardSnapshot snap{};
  snap.cars[0].boost = 33.f;
  snap.cars[0].pos[0] = 1.f;
  snap.cars[0].vel[0] = 2.f;
  snap.cars[0].is_flipping = 1u;
  snap.ball.pos[0] = 3.f;
  snap.ball.vel[0] = 4.f;
  snap.history.steps_since_touch = 0u;
  snap.history.episode_steps = 7u;
  RlHistory next{};
  RlRewardStepStatus st = update_reward_history(cfg, snap, kActions, next);
  check(st.terminated == 0u && st.truncated == 0u,
        "history first step not done");
  check(st.steps_since_touch == 1u && st.episode_steps == 8u,
        "history first status counters");
  check(next.steps_since_touch == 1u && next.episode_steps == 8u,
        "history first next counters");
  near(next.prev_boost[0], 33.f, 0.f, "history prev boost copied");
  check(next.prev_flip[0] == 1u, "history prev flip copied");
  near(next.prev_car_pos[0][0], 1.f, 0.f, "history prev car pos copied");
  near(next.prev_car_vel[0][0], 2.f, 0.f, "history prev car vel copied");
  near(next.prev_ball_pos[0], 3.f, 0.f, "history prev ball pos copied");
  near(next.prev_ball_vel[0], 4.f, 0.f, "history prev ball vel copied");
  near(next.prev_actions[0][7], 0.8f, 1e-7f, "history prev action blue");
  near(next.prev_actions[1][1], -0.2f, 1e-7f, "history prev action orange");
  snap.history = next;
  snap.events.touch[1] = 1u;
  snap.cars[0].boost = 40.f;
  float changed[2][8] = {{0.f}, {0.f}};
  changed[0][0] = 0.5f;
  st = update_reward_history(cfg, snap, changed, next);
  check(st.terminated == 0u && st.truncated == 0u,
        "history touch step not done");
  check(st.steps_since_touch == 0u && st.episode_steps == 9u,
        "history touch resets status touch counter");
  check(next.steps_since_touch == 0u && next.episode_steps == 9u,
        "history touch resets next touch counter");
  near(next.prev_boost[0], 40.f, 0.f, "history updates prev boost");
  near(next.prev_actions[0][0], 0.5f, 1e-7f, "history updates prev actions");
  near(next.prev_actions[1][0], 0.f, 0.f,
       "history replaces previous orange action");
}

void test_touch_timeout_reset() {
  RewardConfig cfg{};
  cfg.timeout_steps = 3u;
  cfg.max_episode_steps = 100u;
  RewardSnapshot snap{};
  snap.history.steps_since_touch = 2u;
  snap.history.episode_steps = 9u;
  snap.cars[0].boost = 77.f;
  snap.cars[0].is_flipping = 1u;
  snap.history.prev_boost[0] = 12.f;
  snap.history.prev_actions[0][0] = 0.9f;
  RlHistory next{};
  next.prev_boost[0] = 55.f;
  next.steps_since_touch = 99u;
  RlRewardStepStatus st = update_reward_history(cfg, snap, kActions, next);
  check(st.terminated == 0u && st.truncated == 1u,
        "touch timeout truncated not terminated");
  check(st.truncated_by_touch == 1u && st.truncated_by_steps == 0u,
        "touch timeout cause");
  check(st.steps_since_touch == 3u && st.episode_steps == 10u,
        "touch timeout status counters at threshold");
  check(next.steps_since_touch == 0u && next.episode_steps == 0u,
        "touch timeout resets next counters");
  near(next.prev_boost[0], 0.f, 0.f, "touch timeout zeroes prev boost");
  check(next.prev_flip[0] == 0u, "touch timeout zeroes prev flip");
  near(next.prev_actions[0][0], 0.f, 0.f, "touch timeout zeroes prev actions");
  snap.events.touch[0] = 1u;
  st = update_reward_history(cfg, snap, kActions, next);
  check(st.truncated == 0u && st.steps_since_touch == 0u &&
            st.episode_steps == 10u,
        "touch at timeout boundary resets shared counter");
  check(next.steps_since_touch == 0u && next.episode_steps == 10u,
        "touch boundary next counters");
  snap.events.touch[0] = 0u;
  snap.events.touch[1] = 1u;
  snap.history.steps_since_touch = 2u;
  st = update_reward_history(cfg, snap, kActions, next);
  check(st.truncated == 0u && st.steps_since_touch == 0u,
        "opponent touch also resets shared counter");
}

void test_episode_timeout_and_goal_split() {
  RewardConfig cfg{};
  cfg.timeout_steps = 3u;
  cfg.max_episode_steps = 5u;
  RewardSnapshot snap{};
  snap.history.steps_since_touch = 2u;
  snap.history.episode_steps = 4u;
  snap.events.touch[0] = 1u;
  RlHistory next{};
  RlRewardStepStatus st = update_reward_history(cfg, snap, kActions, next);
  check(st.terminated == 0u && st.truncated == 1u,
        "episode max steps truncated");
  check(st.truncated_by_steps == 1u && st.truncated_by_touch == 0u,
        "episode timeout cause steps only");
  check(st.steps_since_touch == 0u && st.episode_steps == 5u,
        "episode timeout status counters");
  snap = RewardSnapshot{};
  snap.history.steps_since_touch = 2u;
  snap.history.episode_steps = 4u;
  st = update_reward_history(cfg, snap, kActions, next);
  check(st.truncated == 1u && st.truncated_by_touch == 1u &&
            st.truncated_by_steps == 1u,
        "simultaneous touch and step timeout causes");
  check(st.steps_since_touch == 3u && st.episode_steps == 5u,
        "simultaneous timeout counters");
  snap.events.goal = 1.f;
  cfg.max_episode_steps = 6u;
  snap.history.episode_steps = 5u;
  st = update_reward_history(cfg, snap, kActions, next);
  check(st.terminated == 1u && st.truncated == 0u,
        "goal terminal suppresses truncation");
  check(st.truncated_by_touch == 0u && st.truncated_by_steps == 0u,
        "goal terminal clears truncation causes");
  check(st.steps_since_touch == 3u && st.episode_steps == 6u,
        "goal terminal reports threshold counters");
  check(next.steps_since_touch == 0u && next.episode_steps == 0u,
        "goal terminal resets history counters");
  snap.events.goal = -1.f;
  st = update_reward_history(cfg, snap, kActions, next);
  check(st.terminated == 1u && st.truncated == 0u,
        "negative goal sign still terminated");
}

void test_reset_snapshot_and_initialize_history() {
  RewardConfig cfg{};
  cfg.timeout_steps = 2u;
  cfg.max_episode_steps = 20u;
  RewardSnapshot terminal{};
  terminal.events.goal = 1.f;
  terminal.history.steps_since_touch = 1u;
  terminal.history.episode_steps = 4u;
  RewardSnapshot initial{};
  initial.cars[0].boost = 33.f;
  initial.cars[1].boost = 44.f;
  initial.cars[0].is_flipping = 1u;
  initial.cars[1].is_flipping = 0u;
  initial.cars[0].pos[1] = -2560.f;
  initial.cars[1].pos[1] = 2560.f;
  initial.cars[0].vel[0] = 11.f;
  initial.cars[1].vel[0] = 22.f;
  initial.ball.pos[1] = 7.f;
  initial.ball.vel[2] = 8.f;
  RlHistory next{};
  next.prev_actions[0][0] = 9.f;
  next.steps_since_touch = 50u;
  RlRewardStepStatus st =
      update_reward_history(cfg, terminal, kActions, initial, next);
  check(st.terminated == 1u && st.truncated == 0u && st.episode_steps == 5u,
        "seeded reset terminal status");
  check(next.steps_since_touch == 0u && next.episode_steps == 0u,
        "seeded reset clears counters");
  near(next.prev_boost[0], 33.f, 0.f, "seeded reset blue boost");
  near(next.prev_boost[1], 44.f, 0.f, "seeded reset orange boost");
  check(next.prev_flip[0] == 1u && next.prev_flip[1] == 0u,
        "seeded reset flips");
  near(next.prev_car_pos[0][1], -2560.f, 0.f, "seeded reset blue pos");
  near(next.prev_car_pos[1][1], 2560.f, 0.f, "seeded reset orange pos");
  near(next.prev_car_vel[0][0], 11.f, 0.f, "seeded reset blue vel");
  near(next.prev_car_vel[1][0], 22.f, 0.f, "seeded reset orange vel");
  near(next.prev_ball_pos[1], 7.f, 0.f, "seeded reset ball pos");
  near(next.prev_ball_vel[2], 8.f, 0.f, "seeded reset ball vel");
  near(next.prev_actions[0][0], 0.f, 0.f, "seeded reset clears actions");
  RlHistory initialized{};
  initialized.prev_actions[0][0] = 9.f;
  initialized.steps_since_touch = 50u;
  initialize_reward_history(initialized, initial);
  check(initialized.steps_since_touch == 0u && initialized.episode_steps == 0u,
        "initialize history zero counters");
  near(initialized.prev_boost[0], 33.f, 0.f,
       "initialize history snapshots boost");
  near(initialized.prev_ball_vel[2], 8.f, 0.f,
       "initialize history snapshots ball vel");
  near(initialized.prev_actions[0][0], 0.f, 0.f,
       "initialize history clears actions");
}

void test_evaluate_is_pure() {
  RewardConfig cfg{};
  RewardTerm& t = add_term(cfg, kRewardBoostPickup, kRewardTargetBoth, 0.15f);
  t.p[kPickupScaleParam] = 100.f;
  RewardSnapshot snap{};
  snap.cars[0].boost = 80.f;
  snap.history.prev_boost[0] = 50.f;
  snap.history.prev_actions[0][0] = 0.7f;
  const RewardSnapshot before = snap;
  float out_a[2] = {0.f, 0.f};
  float out_b[2] = {0.f, 0.f};
  evaluate_reward(cfg, snap, out_a);
  evaluate_reward(cfg, snap, out_b);
  near(out_a[0], out_b[0], 0.f, "evaluate deterministic blue");
  near(out_a[1], out_b[1], 0.f, "evaluate deterministic orange");
  check(std::memcmp(&before, &snap, sizeof(snap)) == 0,
        "evaluate does not mutate snapshot or history");
}

void test_validation_core_and_flags() {
  RewardConfig cfg{};
  add_term(cfg, kRewardConstant, kRewardTargetBoth, 1.f);
  add_term(cfg, 99u, kRewardTargetBoth, 5.f);
  add_term(cfg, kRewardConstant, 0u, 1.f);
  add_term(cfg, kRewardConstant, kRewardTargetBoth | (1u << 20), 1.f);
  add_term(cfg, kRewardConstant, kRewardTargetOrange, 3.f);
  check(validate_reward_config(cfg) == ((1u << 1) | (1u << 2) | (1u << 3)),
        "validate invalid kind target flag bits");
  Pair p = eval(cfg, RewardSnapshot{});
  near(p.blue, 1.f, 1e-6f, "evaluate skips invalid terms blue");
  near(p.orange, 4.f, 1e-6f, "evaluate skips invalid terms orange");
  RewardConfig overflow{};
  overflow.term_count = kMaxRewardTerms + 1u;
  check(validate_reward_config(overflow) == kRewardConfigTermInvalid,
        "validate too many terms");
  float out[2] = {1.f, 1.f};
  evaluate_reward(overflow, RewardSnapshot{}, out);
  near(out[0], 0.f, 0.f, "evaluate clamps term count blue");
  near(out[1], 0.f, 0.f, "evaluate clamps term count orange");
  RewardConfig checks{};
  RewardTerm& ball = add_term(checks, kRewardBallVelocityToGoal,
                              kRewardTargetBoth | kRewardTeamOrient, 1.f);
  ball.p[kBallVelAxisParam] = 1.f;
  ball.p[kBallVelScaleParam] = 2300.f;
  ball.p[kBallVelSignParam] = 1.f;
  check(reward_term_valid(ball), "ball velocity valid");
  ball.p[kBallVelAxisParam] = 3.f;
  check(!reward_term_valid(ball), "ball velocity bad axis");
  ball.p[kBallVelAxisParam] = 1.5f;
  check(!reward_term_valid(ball), "ball velocity fractional axis");
  ball.p[kBallVelAxisParam] = 1.f;
  ball.p[kBallVelScaleParam] = 0.f;
  check(!reward_term_valid(ball), "ball velocity zero scale");
  ball.p[kBallVelScaleParam] = 2300.f;
  ball.flags |= kRewardInvertCondition;
  check(!reward_term_valid(ball), "ball velocity unsupported flag");
  ball.flags = kRewardTargetBoth;
  check(reward_term_valid(ball), "ball velocity world valid");
  ball.flags = kRewardZeroSum;
  check(!reward_term_valid(ball), "term needs blue or orange target bit");
}

void test_validation_touch_pickup() {
  RewardConfig touch_cfg{};
  RewardTerm& touch =
      add_term(touch_cfg, kRewardTouchEvent,
               kRewardTargetBoth | kRewardTeamOrient | kRewardTouchAerial, 1.f);
  touch.p[kTouchHeightThresholdParam] = 250.f;
  touch.p[kTouchHeightScaleParam] = 1400.f;
  touch.p[kTouchHeightCapParam] = 1.2f;
  touch.p[kTouchDirectionScaleParam] = 2300.f;
  touch.p[kTouchModifierWeightParam] = 2.f;
  check(reward_term_valid(touch), "touch aerial valid");
  touch.p[kTouchHeightScaleParam] = 0.f;
  check(!reward_term_valid(touch), "touch zero height scale invalid");
  touch.p[kTouchHeightScaleParam] = 1400.f;
  touch.p[kTouchDirectionScaleParam] = 0.f;
  check(!reward_term_valid(touch), "touch zero direction scale invalid");
  touch.flags = kRewardTargetBoth | kRewardTeamOrient | kRewardTouchBackboard;
  check(reward_term_valid(touch), "touch backboard ignores direction scale");
  touch.p[kTouchHeightCapParam] = -1.f;
  check(!reward_term_valid(touch), "touch negative height cap invalid");
  RewardConfig pick_cfg{};
  RewardTerm& pick =
      add_term(pick_cfg, kRewardBoostPickup,
               kRewardTargetBoth |
                   (kRewardConditionBallPos << kRewardConditionSourceShift),
               1.f);
  pick.p[kPickupScaleParam] = 100.f;
  pick.p[kPickupConditionAxisParam] = 2.f;
  pick.p[kPickupConditionThresholdParam] = 500.f;
  check(reward_term_valid(pick), "pickup conditional valid");
  pick.p[kPickupScaleParam] = 0.f;
  check(!reward_term_valid(pick), "pickup zero scale invalid");
  pick.p[kPickupScaleParam] = 100.f;
  pick.p[kPickupConditionAxisParam] = 3.f;
  check(!reward_term_valid(pick), "pickup condition bad axis invalid");
  pick.p[kPickupConditionAxisParam] = 2.f;
  pick.flags = kRewardTargetBoth | kRewardInvertCondition;
  check(!reward_term_valid(pick), "pickup invert without condition invalid");
  pick.flags = kRewardTargetBoth |
               (kRewardConditionBoost << kRewardConditionSourceShift) |
               kRewardInvertCondition;
  pick.p[kPickupConditionAxisParam] = 9.f;
  check(reward_term_valid(pick), "pickup boost condition ignores axis");
}

void test_validation_burn_zone() {
  RewardConfig burn_cfg{};
  RewardTerm& burn =
      add_term(burn_cfg, kRewardBoostBurnPenalty, kRewardTargetBoth, -0.015f);
  burn.p[kBurnDistanceThresholdParam] = 2200.f;
  burn.p[kBurnAxisParam] = 1.f;
  check(reward_term_valid(burn), "burn valid");
  burn.p[kBurnDistanceThresholdParam] = -1.f;
  check(!reward_term_valid(burn), "burn negative threshold invalid");
  burn.p[kBurnDistanceThresholdParam] = 2200.f;
  burn.p[kBurnAxisParam] = 3.f;
  check(!reward_term_valid(burn), "burn bad axis invalid");
  RewardConfig zone_cfg{};
  RewardTerm& zone = add_term(
      zone_cfg, kRewardZonePosition,
      kRewardTargetBoth | kRewardTeamOrient | kRewardInvertCondition, 0.004f);
  zone.p[kZoneBallAxisParam] = 1.f;
  zone.p[kZoneBallThresholdParam] = -800.f;
  zone.p[kZoneBallComparatorParam] = static_cast<float>(kRewardCompareLess);
  zone.p[kZoneRelativeAxisParam] = 1.f;
  zone.p[kZoneRelativeThresholdParam] = 0.f;
  zone.p[kZoneRelativeComparatorParam] = static_cast<float>(kRewardCompareLess);
  check(reward_term_valid(zone), "zone valid");
  zone.p[kZoneBallComparatorParam] = 4.f;
  check(!reward_term_valid(zone), "zone bad comparator invalid");
  zone.p[kZoneBallComparatorParam] = 0.f;
  zone.p[kZoneBallAxisParam] = 3.f;
  check(!reward_term_valid(zone), "zone bad ball axis invalid");
  zone.p[kZoneBallAxisParam] = 1.f;
  zone.p[kZoneRelativeAxisParam] = 3.f;
  check(!reward_term_valid(zone), "zone bad relative axis invalid");
  zone.p[kZoneRelativeAxisParam] = 1.f;
  zone.flags =
      kRewardTargetBoth | kRewardTeamOrient | kRewardSlowWhiffFullSpeed;
  check(!reward_term_valid(zone), "zone unsupported flag invalid");
}

void test_validation_whiff_event_delta() {
  RewardConfig whiff_cfg{};
  RewardTerm& whiff = add_term(
      whiff_cfg, kRewardSlowBallWhiff,
      kRewardTargetBoth | kRewardSlowWhiffFullSpeed | kRewardInvertCondition,
      -0.35f);
  whiff.p[kWhiffSpeedThresholdParam] = 450.f;
  whiff.p[kWhiffHeightThresholdParam] = 220.f;
  whiff.p[kWhiffOtherDistanceThresholdParam] = 350.f;
  whiff.p[kWhiffActorDistanceThresholdParam] = 900.f;
  check(reward_term_valid(whiff), "whiff valid");
  whiff.p[kWhiffSpeedThresholdParam] = -1.f;
  check(!reward_term_valid(whiff), "whiff negative speed threshold invalid");
  whiff.p[kWhiffSpeedThresholdParam] = 450.f;
  whiff.p[kWhiffActorDistanceThresholdParam] = -1.f;
  check(!reward_term_valid(whiff), "whiff negative distance invalid");
  RewardConfig event_cfg{};
  RewardTerm& event =
      add_term(event_cfg, kRewardEventCount, kRewardTargetBoth, 1.f);
  event.p[kEventSelectorParam] = 6.f;
  check(reward_term_valid(event), "event count max selector valid");
  event.p[kEventSelectorParam] = 7.f;
  check(!reward_term_valid(event), "event count bad selector invalid");
  event.kind = kRewardEventFlag;
  check(!reward_term_valid(event), "event flag bad selector invalid");
  event.p[kEventSelectorParam] = 0.f;
  event.p[kEventFlagThresholdParam] = -1.f;
  check(!reward_term_valid(event), "event flag negative threshold invalid");
  event.p[kEventFlagThresholdParam] = 1.f;
  event.flags = kRewardTargetBoth | kRewardTeamOrient;
  check(!reward_term_valid(event), "event flag unsupported flag invalid");
  RewardConfig delta_cfg{};
  RewardTerm& delta =
      add_term(delta_cfg, kRewardStateDelta, kRewardTargetBoth, 1.f);
  delta.p[kDeltaSelectorParam] = static_cast<float>(kRewardStateCarPos);
  delta.p[kDeltaAxisParam] = 1.f;
  delta.p[kDeltaScaleParam] = 100.f;
  delta.p[kDeltaDeadzoneParam] = 10.f;
  check(reward_term_valid(delta), "state delta valid");
  delta.p[kDeltaScaleParam] = 0.f;
  check(!reward_term_valid(delta), "state delta zero scale invalid");
  delta.p[kDeltaScaleParam] = 100.f;
  delta.p[kDeltaDeadzoneParam] = -1.f;
  check(!reward_term_valid(delta), "state delta negative deadzone invalid");
  delta.p[kDeltaDeadzoneParam] = 0.f;
  delta.p[kDeltaSelectorParam] = 5.f;
  check(!reward_term_valid(delta), "state delta bad selector invalid");
  delta.p[kDeltaSelectorParam] = static_cast<float>(kRewardStateCarVel);
  delta.p[kDeltaAxisParam] = 3.f;
  check(!reward_term_valid(delta), "state delta bad axis invalid");
  delta.p[kDeltaSelectorParam] = static_cast<float>(kRewardStateCarBoost);
  check(reward_term_valid(delta), "state delta boost ignores axis");
  delta.flags = kRewardTargetBoth | kRewardInvertCondition;
  check(!reward_term_valid(delta), "state delta unsupported flag invalid");
}

void test_validation_distance_action() {
  RewardConfig dist_cfg{};
  RewardTerm& dist =
      add_term(dist_cfg, kRewardDistanceCondition, kRewardTargetBoth, 1.f);
  dist.p[kDistanceThresholdParam] = 100.f;
  dist.p[kDistanceComparatorParam] =
      static_cast<float>(kRewardCompareLessEqual);
  dist.p[kDistanceSelectorParam] = static_cast<float>(kRewardDistanceCarBall);
  check(reward_term_valid(dist), "distance valid");
  dist.p[kDistanceComparatorParam] = 4.f;
  check(!reward_term_valid(dist), "distance bad comparator invalid");
  dist.p[kDistanceComparatorParam] = 0.f;
  dist.p[kDistanceSelectorParam] = 3.f;
  check(!reward_term_valid(dist), "distance bad selector invalid");
  dist.p[kDistanceSelectorParam] = 0.f;
  dist.p[kDistanceThresholdParam] = -1.f;
  check(!reward_term_valid(dist), "distance negative threshold invalid");
  RewardConfig action_cfg{};
  RewardTerm& action =
      add_term(action_cfg, kRewardActionCost,
               kRewardTargetBoth | kRewardActionAbsolute, -1.f);
  action.p[kActionComponentParam] = 7.f;
  action.p[kActionDeadzoneParam] = 0.5f;
  check(reward_term_valid(action), "action valid");
  action.p[kActionComponentParam] = 8.f;
  check(!reward_term_valid(action), "action bad component invalid");
  action.p[kActionComponentParam] = 0.f;
  action.p[kActionDeadzoneParam] = -0.1f;
  check(!reward_term_valid(action), "action negative deadzone invalid");
  action.p[kActionDeadzoneParam] = 0.f;
  action.flags = kRewardTargetBoth | kRewardTeamOrient;
  check(!reward_term_valid(action), "action unsupported flag invalid");
}

void add_nexto_goal_velocity(RewardConfig& cfg) {
  add_term(cfg, kRewardGoalEvent, kRewardTargetBoth | kRewardZeroSum, 10.f);
  RewardTerm& vel = add_term(cfg, kRewardBallVelocityToGoal,
                             kRewardTargetBoth | kRewardTeamOrient, 0.08f);
  vel.p[kBallVelAxisParam] = 1.f;
  vel.p[kBallVelScaleParam] = 2300.f;
  vel.p[kBallVelSignParam] = 1.f;
}

void add_nexto_touch_terms(RewardConfig& cfg) {
  RewardTerm& aerial =
      add_term(cfg, kRewardTouchEvent,
               kRewardTargetBoth | kRewardTeamOrient | kRewardTouchAerial, 1.f);
  aerial.p[kTouchBaseParam] = 0.15f;
  aerial.p[kTouchHeightThresholdParam] = 250.f;
  aerial.p[kTouchHeightScaleParam] = 1400.f;
  aerial.p[kTouchHeightCapParam] = 1.2f;
  aerial.p[kTouchDirectionScaleParam] = 2300.f;
  aerial.p[kTouchModifierWeightParam] = 2.f;
  RewardTerm& board = add_term(
      cfg, kRewardTouchEvent,
      kRewardTargetBoth | kRewardTeamOrient | kRewardTouchBackboard, 1.f);
  board.p[kTouchHeightThresholdParam] = 250.f;
  board.p[kTouchHeightScaleParam] = 1400.f;
  board.p[kTouchHeightCapParam] = 1.2f;
  board.p[kTouchModifierWeightParam] = 1.5f;
  board.p[kTouchBackboardPositionThresholdParam] = -3200.f;
  board.p[kTouchBackboardVelocityThresholdParam] = 200.f;
}

void add_nexto_boost_zone_whiff(RewardConfig& cfg) {
  RewardTerm& pickup =
      add_term(cfg, kRewardBoostPickup, kRewardTargetBoth, 0.15f);
  pickup.p[kPickupScaleParam] = 100.f;
  RewardTerm& burn =
      add_term(cfg, kRewardBoostBurnPenalty, kRewardTargetBoth, -0.015f);
  burn.p[kBurnDistanceThresholdParam] = 2200.f;
  burn.p[kBurnAxisParam] = 1.f;
  RewardTerm& zone = add_term(cfg, kRewardZonePosition,
                              kRewardTargetBoth | kRewardTeamOrient, 0.004f);
  zone.p[kZoneBallAxisParam] = 1.f;
  zone.p[kZoneBallThresholdParam] = -800.f;
  zone.p[kZoneBallComparatorParam] = static_cast<float>(kRewardCompareLess);
  zone.p[kZoneRelativeAxisParam] = 1.f;
  zone.p[kZoneRelativeThresholdParam] = 0.f;
  zone.p[kZoneRelativeComparatorParam] = static_cast<float>(kRewardCompareLess);
  RewardTerm& whiff =
      add_term(cfg, kRewardSlowBallWhiff,
               kRewardTargetBoth | kRewardSlowWhiffFullSpeed, -0.35f);
  whiff.p[kWhiffSpeedThresholdParam] = 450.f;
  whiff.p[kWhiffHeightThresholdParam] = 220.f;
  whiff.p[kWhiffOtherDistanceThresholdParam] = 350.f;
  whiff.p[kWhiffActorDistanceThresholdParam] = 900.f;
}

RewardConfig make_nexto_config() {
  RewardConfig cfg{};
  add_nexto_goal_velocity(cfg);
  add_nexto_touch_terms(cfg);
  add_nexto_boost_zone_whiff(cfg);
  return cfg;
}

struct RefPair {
  float blue;
  float orange;
};

void nexto_ref_goal_velocity(const RewardSnapshot& snap, RefPair& r) {
  const float goal_weight = 10.f;
  const bool orange_net = snap.ball.pos[1] > 5213.f;
  const bool blue_net = snap.ball.pos[1] < -5213.f;
  if (orange_net) {
    r.blue += goal_weight;
    r.orange -= goal_weight;
  }
  if (blue_net) {
    r.blue -= goal_weight;
    r.orange += goal_weight;
  }
  const float v_to_orange = snap.ball.vel[1] / 2300.f;
  r.blue += 0.08f * v_to_orange;
  r.orange -= 0.08f * v_to_orange;
}

float nexto_ref_touch(const RewardSnapshot& snap, bool touched,
                      float atk_sign) {
  if (!touched) return 0.f;
  float r = 0.15f;
  const float ball_z = snap.ball.pos[2];
  if (ball_z > 250.f) {
    const float h_norm = std::min((ball_z - 250.f) / 1400.f, 1.2f);
    const float dir_bonus =
        std::max(0.f, (snap.ball.vel[1] * atk_sign) / 2300.f);
    r += 2.f * (0.4f + h_norm) * (0.5f + dir_bonus);
    if (snap.ball.pos[1] * atk_sign < -3200.f &&
        snap.ball.vel[1] * atk_sign > 200.f) {
      r += 1.5f * (0.5f + h_norm);
    }
  }
  return r;
}

void nexto_ref_touches(const RewardSnapshot& snap, RefPair& r) {
  r.blue += nexto_ref_touch(snap, snap.events.touch[0] != 0u, 1.f);
  r.orange += nexto_ref_touch(snap, snap.events.touch[1] != 0u, -1.f);
}

void nexto_ref_boost(const RewardSnapshot& snap, RefPair& r) {
  if (snap.cars[0].boost > snap.history.prev_boost[0]) {
    r.blue +=
        0.15f * ((snap.cars[0].boost - snap.history.prev_boost[0]) / 100.f);
  }
  if (snap.cars[1].boost > snap.history.prev_boost[1]) {
    r.orange +=
        0.15f * ((snap.cars[1].boost - snap.history.prev_boost[1]) / 100.f);
  }
  if (snap.cars[0].boost < snap.history.prev_boost[0] &&
      std::fabs(snap.cars[0].pos[1] - snap.ball.pos[1]) > 2200.f) {
    r.blue -= 0.015f;
  }
  if (snap.cars[1].boost < snap.history.prev_boost[1] &&
      std::fabs(snap.cars[1].pos[1] - snap.ball.pos[1]) > 2200.f) {
    r.orange -= 0.015f;
  }
}

void nexto_ref_zone(const RewardSnapshot& snap, RefPair& r) {
  if (snap.ball.pos[1] < -800.f && snap.cars[0].pos[1] < snap.ball.pos[1]) {
    r.blue += 0.004f;
  }
  if (snap.ball.pos[1] > 800.f && snap.cars[1].pos[1] > snap.ball.pos[1]) {
    r.orange += 0.004f;
  }
}

float nexto_ref_dist_sq(const float a[3], const float b[3]) {
  const float dx = a[0] - b[0];
  const float dy = a[1] - b[1];
  const float dz = a[2] - b[2];
  return dx * dx + dy * dy + dz * dz;
}

void nexto_ref_whiff(const RewardSnapshot& snap, RefPair& r) {
  const float vx = snap.ball.vel[0];
  const float vy = snap.ball.vel[1];
  const float vz = snap.ball.vel[2];
  const float ball_speed = std::sqrt(vx * vx + vy * vy + vz * vz);
  if (!(ball_speed < 450.f && snap.ball.pos[2] < 220.f)) return;
  const float d0 = nexto_ref_dist_sq(snap.cars[0].pos, snap.ball.pos);
  const float d1 = nexto_ref_dist_sq(snap.cars[1].pos, snap.ball.pos);
  const float other_limit = 350.f * 350.f;
  const float actor_limit = 900.f * 900.f;
  if (snap.cars[0].is_flipping != 0u && snap.history.prev_flip[0] == 0u &&
      snap.events.touch[0] == 0u && d1 < other_limit && d0 < actor_limit) {
    r.blue += -0.35f;
  }
  if (snap.cars[1].is_flipping != 0u && snap.history.prev_flip[1] == 0u &&
      snap.events.touch[1] == 0u && d0 < other_limit && d1 < actor_limit) {
    r.orange += -0.35f;
  }
}

RefPair nexto_reference(const RewardSnapshot& snap) {
  RefPair r{0.f, 0.f};
  nexto_ref_goal_velocity(snap, r);
  nexto_ref_touches(snap, r);
  nexto_ref_boost(snap, r);
  nexto_ref_zone(snap, r);
  nexto_ref_whiff(snap, r);
  return r;
}

RewardSnapshot random_base_scene(Rng& rng) {
  RewardSnapshot snap{};
  for (uint32_t axis = 0u; axis < 3u; ++axis) {
    snap.ball.pos[axis] = rng.range(-3500.f, 3500.f);
    snap.ball.vel[axis] = rng.range(-3000.f, 3000.f);
    snap.history.prev_ball_pos[axis] = rng.range(-3500.f, 3500.f);
    snap.history.prev_ball_vel[axis] = rng.range(-3000.f, 3000.f);
  }
  snap.ball.pos[2] = rng.range(-100.f, 2600.f);
  for (uint32_t player = 0u; player < 2u; ++player) {
    snap.cars[player].boost = rng.range(0.f, 100.f);
    snap.history.prev_boost[player] = rng.range(0.f, 100.f);
    snap.cars[player].is_flipping = rng.below(2u);
    snap.history.prev_flip[player] = rng.below(2u);
    for (uint32_t axis = 0u; axis < 3u; ++axis) {
      snap.cars[player].pos[axis] = rng.range(-4500.f, 4500.f);
      snap.cars[player].vel[axis] = rng.range(-2500.f, 2500.f);
      snap.history.prev_car_pos[player][axis] = rng.range(-4500.f, 4500.f);
      snap.history.prev_car_vel[player][axis] = rng.range(-2500.f, 2500.f);
      snap.events.touch_ball_pos[player][axis] = rng.range(-5000.f, 5000.f);
      snap.events.touch_ball_vel[player][axis] = rng.range(-3000.f, 3000.f);
    }
    snap.events.touch[player] = rng.below(3u);
    snap.events.bump[player] = rng.below(3u);
    snap.events.demo[player] = rng.below(2u);
    snap.events.pickup[player] = rng.below(4u);
    snap.events.touch_max_ball_z[player] = rng.range(0.f, 2500.f);
  }
  snap.events.touch_state_mask = 0u;
  snap.events.bump_count = rng.below(6u);
  snap.events.demo_count = rng.below(4u);
  snap.events.pickup_amount = rng.range(0.f, 100.f);
  return snap;
}

RewardSnapshot nexto_scene(Rng& rng, uint32_t index) {
  RewardSnapshot snap = random_base_scene(rng);
  const uint32_t kind = index % 10u;
  if (kind == 1u || kind == 2u) {
    const uint32_t actor = kind - 1u;
    snap.events.touch[actor] = 1u + rng.below(2u);
    snap.ball.pos[2] = rng.range(300.f, 2500.f);
    snap.ball.vel[1] = rng.range(-3000.f, 3000.f);
  } else if (kind == 3u || kind == 4u) {
    const bool blue = kind == 3u;
    snap.ball.pos[1] =
        blue ? rng.range(-4500.f, -3100.f) : rng.range(3100.f, 4500.f);
    snap.ball.pos[2] = rng.range(300.f, 2500.f);
    snap.ball.vel[1] =
        blue ? rng.range(210.f, 2500.f) : rng.range(-2500.f, -210.f);
    snap.events.touch[blue ? 0u : 1u] = 1u + rng.below(2u);
  } else if (kind == 5u || kind == 6u) {
    const uint32_t actor = kind == 5u ? 0u : 1u;
    const uint32_t other = actor ^ 1u;
    snap.ball.pos[2] = rng.range(0.f, 219.f);
    snap.ball.vel[0] = rng.range(-100.f, 100.f);
    snap.ball.vel[1] = rng.range(-100.f, 100.f);
    snap.ball.vel[2] = rng.range(-700.f, 700.f);
    snap.cars[actor].is_flipping = 1u;
    snap.history.prev_flip[actor] = 0u;
    snap.events.touch[actor] = 0u;
    snap.cars[other].is_flipping = rng.below(2u);
    snap.history.prev_flip[other] = rng.below(2u);
    snap.cars[actor].pos[0] = snap.ball.pos[0] + rng.range(400.f, 800.f);
    snap.cars[actor].pos[1] = snap.ball.pos[1];
    snap.cars[actor].pos[2] = snap.ball.pos[2];
    snap.cars[other].pos[0] = snap.ball.pos[0] + rng.range(50.f, 250.f);
    snap.cars[other].pos[1] = snap.ball.pos[1];
    snap.cars[other].pos[2] = snap.ball.pos[2];
  } else if (kind == 7u) {
    snap.ball.pos[1] = rng.range(5214.f, 6500.f);
  } else if (kind == 8u) {
    snap.ball.pos[1] = rng.range(-6500.f, -5214.f);
  } else if (kind == 9u) {
    snap.ball.pos[1] = rng.range(-1200.f, 1200.f);
    snap.ball.pos[2] = rng.range(0.f, 300.f);
    snap.cars[0].pos[1] = snap.ball.pos[1] + rng.range(-500.f, 500.f);
    snap.cars[1].pos[1] = snap.ball.pos[1] + rng.range(-500.f, 500.f);
  }
  if (snap.ball.pos[1] > 5213.f) {
    snap.events.goal = 1.f;
  } else if (snap.ball.pos[1] < -5213.f) {
    snap.events.goal = -1.f;
  } else {
    snap.events.goal = 0.f;
  }
  if (snap.events.goal != 0.f) snap.events.goal_tick = rng.below(8u);
  return snap;
}

void test_nexto_reference_parity() {
  const RewardConfig cfg = make_nexto_config();
  check(cfg.term_count == 8u, "nexto config term count");
  const uint32_t invalid = validate_reward_config(cfg);
  if (invalid != 0u) std::printf("nexto invalid mask 0x%x\n", invalid);
  check(invalid == 0u, "nexto config valid");
  Rng rng{0x9e3779b9u};
  float max_err = 0.f;
  uint32_t scenes = 2500u;
  for (uint32_t i = 0u; i < scenes; ++i) {
    const RewardSnapshot snap = nexto_scene(rng, i);
    const Pair got = eval(cfg, snap);
    const RefPair want = nexto_reference(snap);
    const float eb = std::fabs(got.blue - want.blue);
    const float eo = std::fabs(got.orange - want.orange);
    max_err = std::max(max_err, std::max(eb, eo));
    if (!(eb <= 1e-5f && eo <= 1e-5f)) {
      std::printf(
          "FAIL parity scene %u kind %u got %.9g %.9g want %.9g %.9g err "
          "%.3g %.3g\n",
          i, i % 10u, got.blue, got.orange, want.blue, want.orange, eb, eo);
      ++g_checks;
      ++g_failures;
      return;
    }
  }
  g_max_parity_error = max_err;
  check(max_err <= 1e-5f, "nexto reference parity within 1e-5");
}

void test_pickup_extended_conditions() {
  RewardConfig cfg{};
  RewardTerm& speed = add_term(
      cfg, kRewardBoostPickup,
      kRewardTargetBoth | (kRewardConditionBallVel
                           << kRewardConditionSourceShift),
      0.15f);
  speed.p[kPickupScaleParam] = 100.f;
  speed.p[kPickupConditionAxisParam] =
      static_cast<float>(kRewardConditionSpeedAxis);
  speed.p[kPickupConditionThresholdParam] = 5.f;
  check(reward_term_valid(speed), "pickup ball speed magnitude valid");
  RewardSnapshot snap{};
  snap.cars[0].boost = 80.f;
  snap.cars[1].boost = 60.f;
  snap.history.prev_boost[0] = 50.f;
  snap.history.prev_boost[1] = 50.f;
  snap.ball.vel[0] = 3.f;
  snap.ball.vel[1] = 4.f;
  Pair p = eval(cfg, snap);
  near(p.blue, 0.045f, 1e-6f, "pickup ball speed inclusive blue");
  near(p.orange, 0.015f, 1e-6f, "pickup ball speed inclusive orange");
  snap.ball.vel[0] = 0.f;
  snap.ball.vel[1] = 0.f;
  snap.ball.vel[2] = 4.f;
  p = eval(cfg, snap);
  near(p.blue, 0.f, 0.f, "pickup ball speed below threshold blue");
  near(p.orange, 0.f, 0.f, "pickup ball speed below threshold orange");
  speed.flags |= kRewardInvertCondition;
  p = eval(cfg, snap);
  near(p.blue, 0.045f, 1e-6f, "pickup ball speed inverted pass blue");
  near(p.orange, 0.015f, 1e-6f, "pickup ball speed inverted pass orange");
  snap.ball.vel[2] = 5.f;
  p = eval(cfg, snap);
  near(p.blue, 0.f, 0.f, "pickup inverted speed strict boundary blue");
  speed.flags = kRewardTargetBoth |
                (kRewardConditionCarVel << kRewardConditionSourceShift);
  speed.p[kPickupConditionThresholdParam] = 5.f;
  snap.ball.vel[2] = 0.f;
  snap.cars[0].vel[1] = 6.f;
  snap.cars[1].vel[1] = -4.f;
  p = eval(cfg, snap);
  near(p.blue, 0.045f, 1e-6f, "pickup car speed magnitude blue");
  near(p.orange, 0.f, 0.f, "pickup car speed magnitude orange below");
  speed.flags = kRewardTargetBoth |
                (kRewardConditionRelativeVel << kRewardConditionSourceShift);
  snap.ball.vel[1] = 2.f;
  snap.cars[0].vel[1] = 7.f;
  snap.cars[1].vel[1] = -2.f;
  p = eval(cfg, snap);
  near(p.blue, 0.045f, 1e-6f, "pickup relative speed magnitude blue");
  near(p.orange, 0.f, 0.f, "pickup relative speed magnitude orange below");
  speed.flags = kRewardTargetBoth |
                (kRewardConditionBallPos << kRewardConditionSourceShift);
  check(!reward_term_valid(speed), "pickup position speed axis invalid");
  RewardConfig flag_cfg{};
  const uint32_t flip_flag =
      kRewardConditionFlagCarFlipping << kRewardConditionFlagShift;
  RewardTerm& flip =
      add_term(flag_cfg, kRewardBoostPickup, kRewardTargetBoth | flip_flag,
               0.15f);
  flip.p[kPickupScaleParam] = 100.f;
  check(reward_term_valid(flip), "pickup car flipping condition valid");
  snap = RewardSnapshot{};
  snap.cars[0].boost = 80.f;
  snap.cars[1].boost = 60.f;
  snap.history.prev_boost[0] = 50.f;
  snap.history.prev_boost[1] = 50.f;
  snap.cars[0].is_flipping = 1u;
  snap.cars[1].is_flipping = 0u;
  p = eval(flag_cfg, snap);
  near(p.blue, 0.045f, 1e-6f, "pickup flipping blue pass");
  near(p.orange, 0.f, 0.f, "pickup flipping orange fail");
  flip.flags |= kRewardInvertCondition;
  check(reward_term_valid(flip), "pickup inverted flipping condition valid");
  p = eval(flag_cfg, snap);
  near(p.blue, 0.f, 0.f, "pickup inverted flipping blue fail");
  near(p.orange, 0.015f, 1e-6f, "pickup inverted flipping orange pass");
  flip.flags = kRewardTargetBoth | (3u << kRewardConditionFlagShift);
  check(!reward_term_valid(flip), "pickup unknown condition flag invalid");
  flip.flags = kRewardTargetBoth | flip_flag |
               (kRewardConditionBallPos << kRewardConditionSourceShift);
  check(!reward_term_valid(flip), "pickup flag with source invalid");
  flip.flags = kRewardTargetBoth |
               (kRewardConditionFlagTouch << kRewardConditionFlagShift);
  check(reward_term_valid(flip), "pickup touch condition valid");
  snap = RewardSnapshot{};
  snap.cars[0].boost = 80.f;
  snap.cars[1].boost = 60.f;
  snap.history.prev_boost[0] = 50.f;
  snap.history.prev_boost[1] = 50.f;
  snap.events.touch[0] = 0u;
  snap.events.touch[1] = 2u;
  p = eval(flag_cfg, snap);
  near(p.blue, 0.f, 0.f, "pickup touched blue fail");
  near(p.orange, 0.015f, 1e-6f, "pickup touched orange pass");
  flip.flags |= kRewardInvertCondition;
  check(reward_term_valid(flip), "pickup no touch condition valid");
  p = eval(flag_cfg, snap);
  near(p.blue, 0.045f, 1e-6f, "pickup no touch blue pass");
  near(p.orange, 0.f, 0.f, "pickup no touch orange fail");
  RewardConfig burn_cfg{};
  RewardTerm& burn = add_term(burn_cfg, kRewardBoostBurnPenalty,
                              kRewardTargetBoth, -0.015f);
  burn.p[kBurnDistanceThresholdParam] = 100.f;
  burn.p[kBurnAxisParam] = 2.f;
  snap = RewardSnapshot{};
  snap.ball.pos[2] = 500.f;
  snap.cars[0].pos[2] = 100.f;
  snap.cars[0].boost = 20.f;
  snap.history.prev_boost[0] = 50.f;
  p = eval(burn_cfg, snap);
  near(p.blue, -0.015f, 1e-7f, "boost burn z axis blue");
}

}  // namespace

int main() {
  test_goal_targets();
  test_constant_and_additive();
  test_ball_velocity_to_goal();
  test_touch_base_and_event_state();
  test_touch_aerial_modifier();
  test_touch_backboard_modifier();
  test_boost_pickup_base();
  test_boost_pickup_conditions();
  test_boost_burn_penalty();
  test_zone_position();
  test_zone_conditions_and_axes();
  test_whiff_base_and_orange();
  test_whiff_edges_and_full_speed();
  test_event_count();
  test_event_flags();
  test_distance_condition();
  test_action_cost();
  test_state_delta_car_pos();
  test_state_delta_vectors_and_boost();
  test_history_update_and_touch_counter();
  test_touch_timeout_reset();
  test_episode_timeout_and_goal_split();
  test_reset_snapshot_and_initialize_history();
  test_evaluate_is_pure();
  test_validation_core_and_flags();
  test_validation_touch_pickup();
  test_validation_burn_zone();
  test_validation_whiff_event_delta();
  test_validation_distance_action();
  test_nexto_reference_parity();
  test_pickup_extended_conditions();
  std::printf(
      "rl_reward tests: %d checks, %d failures, parity max abs error %.3e\n",
      g_checks, g_failures, g_max_parity_error);
  return g_failures == 0 ? 0 : 1;
}
