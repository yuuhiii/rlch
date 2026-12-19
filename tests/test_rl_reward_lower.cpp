#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include "rsc/rl_reward_lower.h"

using namespace rsc;
using namespace rsc::rl;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const char* what) {
  ++g_checks;
  if (ok) return;
  ++g_failures;
  std::printf("FAIL: %s\n", what);
}

void near(float got, float want, float tol, const char* what) {
  ++g_checks;
  if (std::fabs(got - want) <= tol) return;
  ++g_failures;
  std::printf("FAIL: %s got %.9g want %.9g diff %.3g\n", what, got, want,
              std::fabs(got - want));
}

template <typename T>
void expect_error(const std::expected<T, SpecError>& result, SpecErrorCode code,
                  const char* what) {
  ++g_checks;
  if (!result.has_value()) {
    if (result.error().code == code) return;
    std::printf("FAIL: %s wrong code %s expected %s (%s)\n", what,
                spec_error_code_name(result.error().code),
                spec_error_code_name(code),
                format_spec_error(result.error()).c_str());
    ++g_failures;
    return;
  }
  ++g_failures;
  std::printf("FAIL: %s expected error %s but succeeded\n", what,
              spec_error_code_name(code));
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

struct Pair {
  float blue;
  float orange;
};

Pair eval(const reward::RewardConfig& cfg, const reward::RewardSnapshot& snap) {
  float out[2] = {0.f, 0.f};
  reward::evaluate_reward(cfg, snap, out);
  return {out[0], out[1]};
}

reward::RewardTerm& add_term(reward::RewardConfig& cfg, uint32_t kind,
                             uint32_t flags, float weight) {
  reward::RewardTerm& term = cfg.terms[cfg.term_count];
  term = reward::RewardTerm{};
  term.kind = kind;
  term.flags = flags;
  term.weight = weight;
  ++cfg.term_count;
  return term;
}

void add_nexto_goal_velocity(reward::RewardConfig& cfg) {
  add_term(cfg, reward::kRewardGoalEvent,
           reward::kRewardTargetBoth | reward::kRewardZeroSum, 10.f);
  reward::RewardTerm& vel =
      add_term(cfg, reward::kRewardBallVelocityToGoal,
               reward::kRewardTargetBoth | reward::kRewardTeamOrient, 0.08f);
  vel.p[reward::kBallVelAxisParam] = 1.f;
  vel.p[reward::kBallVelScaleParam] = 2300.f;
  vel.p[reward::kBallVelSignParam] = 1.f;
}

void add_nexto_touch_terms(reward::RewardConfig& cfg) {
  reward::RewardTerm& aerial =
      add_term(cfg, reward::kRewardTouchEvent,
               reward::kRewardTargetBoth | reward::kRewardTeamOrient |
                   reward::kRewardTouchAerial,
               1.f);
  aerial.p[reward::kTouchBaseParam] = 0.15f;
  aerial.p[reward::kTouchHeightThresholdParam] = 250.f;
  aerial.p[reward::kTouchHeightScaleParam] = 1400.f;
  aerial.p[reward::kTouchHeightCapParam] = 1.2f;
  aerial.p[reward::kTouchDirectionScaleParam] = 2300.f;
  aerial.p[reward::kTouchModifierWeightParam] = 2.f;
  reward::RewardTerm& board =
      add_term(cfg, reward::kRewardTouchEvent,
               reward::kRewardTargetBoth | reward::kRewardTeamOrient |
                   reward::kRewardTouchBackboard,
               1.f);
  board.p[reward::kTouchHeightThresholdParam] = 250.f;
  board.p[reward::kTouchHeightScaleParam] = 1400.f;
  board.p[reward::kTouchHeightCapParam] = 1.2f;
  board.p[reward::kTouchModifierWeightParam] = 1.5f;
  board.p[reward::kTouchBackboardPositionThresholdParam] = -3200.f;
  board.p[reward::kTouchBackboardVelocityThresholdParam] = 200.f;
}

void add_nexto_boost_zone_whiff(reward::RewardConfig& cfg) {
  reward::RewardTerm& pickup = add_term(cfg, reward::kRewardBoostPickup,
                                        reward::kRewardTargetBoth, 0.15f);
  pickup.p[reward::kPickupScaleParam] = 100.f;
  reward::RewardTerm& burn = add_term(cfg, reward::kRewardBoostBurnPenalty,
                                      reward::kRewardTargetBoth, -0.015f);
  burn.p[reward::kBurnDistanceThresholdParam] = 2200.f;
  burn.p[reward::kBurnAxisParam] = 1.f;
  reward::RewardTerm& zone =
      add_term(cfg, reward::kRewardZonePosition,
               reward::kRewardTargetBoth | reward::kRewardTeamOrient, 0.004f);
  zone.p[reward::kZoneBallAxisParam] = 1.f;
  zone.p[reward::kZoneBallThresholdParam] = -800.f;
  zone.p[reward::kZoneBallComparatorParam] =
      static_cast<float>(reward::kRewardCompareLess);
  zone.p[reward::kZoneRelativeAxisParam] = 1.f;
  zone.p[reward::kZoneRelativeThresholdParam] = 0.f;
  zone.p[reward::kZoneRelativeComparatorParam] =
      static_cast<float>(reward::kRewardCompareLess);
  reward::RewardTerm& whiff = add_term(
      cfg, reward::kRewardSlowBallWhiff,
      reward::kRewardTargetBoth | reward::kRewardSlowWhiffFullSpeed, -0.35f);
  whiff.p[reward::kWhiffSpeedThresholdParam] = 450.f;
  whiff.p[reward::kWhiffHeightThresholdParam] = 220.f;
  whiff.p[reward::kWhiffOtherDistanceThresholdParam] = 350.f;
  whiff.p[reward::kWhiffActorDistanceThresholdParam] = 900.f;
}

reward::RewardConfig make_expected_nexto_config() {
  reward::RewardConfig cfg{};
  add_nexto_goal_velocity(cfg);
  add_nexto_touch_terms(cfg);
  add_nexto_boost_zone_whiff(cfg);
  return cfg;
}

bool term_equal(const reward::RewardTerm& a, const reward::RewardTerm& b) {
  if (a.kind != b.kind || a.flags != b.flags || a.weight != b.weight) {
    return false;
  }
  for (size_t p = 0; p < 8; ++p) {
    if (a.p[p] != b.p[p]) return false;
  }
  return true;
}

bool config_equal(const reward::RewardConfig& a,
                  const reward::RewardConfig& b) {
  if (a.term_count != b.term_count || a.timeout_steps != b.timeout_steps ||
      a.max_episode_steps != b.max_episode_steps || a.reserved != b.reserved) {
    return false;
  }
  for (uint32_t i = 0; i < a.term_count; ++i) {
    if (!term_equal(a.terms[i], b.terms[i])) return false;
  }
  return true;
}

void nexto_ref_goal_velocity(const reward::RewardSnapshot& snap, Pair& r) {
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

float nexto_ref_touch(const reward::RewardSnapshot& snap, bool touched,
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

void nexto_ref_touches(const reward::RewardSnapshot& snap, Pair& r) {
  r.blue += nexto_ref_touch(snap, snap.events.touch[0] != 0u, 1.f);
  r.orange += nexto_ref_touch(snap, snap.events.touch[1] != 0u, -1.f);
}

void nexto_ref_boost(const reward::RewardSnapshot& snap, Pair& r) {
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

void nexto_ref_zone(const reward::RewardSnapshot& snap, Pair& r) {
  if (snap.ball.pos[1] < -800.f && snap.cars[0].pos[1] < snap.ball.pos[1]) {
    r.blue += 0.004f;
  }
  if (snap.ball.pos[1] > 800.f && snap.cars[1].pos[1] > snap.ball.pos[1]) {
    r.orange += 0.004f;
  }
}

float dist_sq(const float a[3], const float b[3]) {
  const float dx = a[0] - b[0];
  const float dy = a[1] - b[1];
  const float dz = a[2] - b[2];
  return dx * dx + dy * dy + dz * dz;
}

void nexto_ref_whiff(const reward::RewardSnapshot& snap, Pair& r) {
  const float vx = snap.ball.vel[0];
  const float vy = snap.ball.vel[1];
  const float vz = snap.ball.vel[2];
  const float ball_speed = std::sqrt(vx * vx + vy * vy + vz * vz);
  if (!(ball_speed < 450.f && snap.ball.pos[2] < 220.f)) return;
  const float d0 = dist_sq(snap.cars[0].pos, snap.ball.pos);
  const float d1 = dist_sq(snap.cars[1].pos, snap.ball.pos);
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

Pair nexto_reference(const reward::RewardSnapshot& snap) {
  Pair r{0.f, 0.f};
  nexto_ref_goal_velocity(snap, r);
  nexto_ref_touches(snap, r);
  nexto_ref_boost(snap, r);
  nexto_ref_zone(snap, r);
  nexto_ref_whiff(snap, r);
  return r;
}

reward::RewardSnapshot random_base_scene(Rng& rng) {
  reward::RewardSnapshot snap{};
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

reward::RewardSnapshot nexto_scene(Rng& rng, uint32_t index) {
  reward::RewardSnapshot snap = random_base_scene(rng);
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

void test_nexto_reward_lowering_and_parity() {
  const RewardSpec spec = make_nexto_reward_spec();
  check(validate_reward_spec(spec).has_value(), "nexto host spec validates");
  auto lowered = lower_reward_spec(spec);
  check(lowered.has_value(), "nexto host spec lowers");
  if (!lowered) {
    std::printf("nexto lower error: %s\n",
                format_spec_error(lowered.error()).c_str());
    return;
  }
  check(reward::validate_reward_config(*lowered) == 0u,
        "nexto lowered config valid");
  check(config_equal(*lowered, make_expected_nexto_config()),
        "nexto lowered config matches reference config");
  Rng rng{0x9e3779b9u};
  float max_err = 0.f;
  for (uint32_t i = 0u; i < 2500u; ++i) {
    const reward::RewardSnapshot snap = nexto_scene(rng, i);
    const Pair got = eval(*lowered, snap);
    const Pair want = nexto_reference(snap);
    const float err = std::max(std::fabs(got.blue - want.blue),
                               std::fabs(got.orange - want.orange));
    max_err = std::max(max_err, err);
    if (!(err <= 1e-5f)) {
      std::printf("FAIL nexto parity scene %u got %.9g %.9g want %.9g %.9g\n",
                  i, got.blue, got.orange, want.blue, want.orange);
      ++g_failures;
      break;
    }
  }
  check(max_err <= 1e-5f, "nexto lowered evaluation parity within 1e-5");
}

RewardSpec make_term_spec(RewardTerm term) {
  RewardSpec spec;
  spec.terms.push_back(term);
  return spec;
}

void test_targets_and_simple_terms() {
  const RewardTarget targets[4] = {RewardTarget::kBlue, RewardTarget::kOrange,
                                   RewardTarget::kBoth, RewardTarget::kZeroSum};
  const uint32_t flags[4] = {
      reward::kRewardTargetBlue, reward::kRewardTargetOrange,
      reward::kRewardTargetBlue | reward::kRewardTargetOrange,
      reward::kRewardTargetBlue | reward::kRewardTargetOrange |
          reward::kRewardZeroSum};
  const Pair want[4] = {{2.f, 0.f}, {0.f, 2.f}, {2.f, 2.f}, {2.f, -2.f}};
  for (size_t i = 0; i < 4; ++i) {
    auto cfg = lower_reward_spec(make_term_spec(
        make_reward_term(RewardKind::kConstant, targets[i], 2.f)));
    check(cfg.has_value(), "constant target lowers");
    if (!cfg) continue;
    check(cfg->terms[0].flags == flags[i], "constant target flags");
    const Pair p = eval(*cfg, reward::RewardSnapshot{});
    near(p.blue, want[i].blue, 1e-6f, "constant target blue");
    near(p.orange, want[i].orange, 1e-6f, "constant target orange");
  }
  RewardTerm goal =
      make_reward_term(RewardKind::kGoalEvent, RewardTarget::kZeroSum, 10.f);
  auto goal_cfg = lower_reward_spec(make_term_spec(goal));
  check(goal_cfg.has_value(), "goal lowers");
  if (goal_cfg) {
    check(goal_cfg->terms[0].kind == reward::kRewardGoalEvent,
          "goal kind mapped");
    reward::RewardSnapshot snap{};
    snap.events.goal = -1.f;
    const Pair p = eval(*goal_cfg, snap);
    near(p.blue, -10.f, 1e-6f, "goal blue sign");
    near(p.orange, 10.f, 1e-6f, "goal orange zero sum");
  }
  RewardTerm status =
      make_reward_term(RewardKind::kConstant, RewardTarget::kBoth, 1.f);
  status.modifier_mask = kRewardModAerial;
  expect_error(lower_reward_spec(make_term_spec(status)),
               SpecErrorCode::kInvalidRewardMask, "constant rejects modifier");
  RewardTerm bad_goal = goal;
  bad_goal.params[0] = 1.f;
  expect_error(lower_reward_spec(make_term_spec(bad_goal)),
               SpecErrorCode::kNonFiniteValue,
               "goal rejects unsupported param");
}

void test_velocity_touch_pickup_burn_zone_whiff() {
  RewardTerm velocity = make_reward_term(RewardKind::kBallVelocityToGoal,
                                         RewardTarget::kBoth, 0.08f);
  velocity.params[0] = 2300.f;
  auto vel_cfg = lower_reward_spec(make_term_spec(velocity));
  check(vel_cfg.has_value(), "velocity lowers");
  if (vel_cfg) {
    const reward::RewardTerm& t = vel_cfg->terms[0];
    check(t.kind == reward::kRewardBallVelocityToGoal, "velocity kind");
    check(t.flags == (reward::kRewardTargetBoth | reward::kRewardTeamOrient),
          "velocity flags");
    check(t.p[reward::kBallVelAxisParam] == 1.f &&
              t.p[reward::kBallVelScaleParam] == 2300.f &&
              t.p[reward::kBallVelSignParam] == 1.f,
          "velocity params");
    reward::RewardSnapshot snap{};
    snap.ball.vel[1] = 1150.f;
    const Pair p = eval(*vel_cfg, snap);
    near(p.blue, 0.04f, 1e-6f, "velocity blue eval");
    near(p.orange, -0.04f, 1e-6f, "velocity orange eval");
  }
  RewardTerm bad_vel = velocity;
  bad_vel.params[0] = 0.f;
  expect_error(lower_reward_spec(make_term_spec(bad_vel)),
               SpecErrorCode::kNonFiniteValue, "velocity zero scale");
  RewardTerm base =
      make_reward_term(RewardKind::kTouchEvent, RewardTarget::kBoth, 0.15f);
  auto base_cfg = lower_reward_spec(make_term_spec(base));
  check(base_cfg.has_value(), "plain touch lowers");
  if (base_cfg) {
    check(base_cfg->terms[0].p[reward::kTouchBaseParam] == 0.15f,
          "plain touch base mapped");
    check(base_cfg->terms[0].weight == 1.f, "plain touch unit weight");
    reward::RewardSnapshot snap{};
    snap.events.touch[0] = 1u;
    const Pair p = eval(*base_cfg, snap);
    near(p.blue, 0.15f, 1e-6f, "plain touch eval blue");
    near(p.orange, 0.f, 0.f, "plain touch eval orange");
  }
  RewardTerm aerial =
      make_reward_term(RewardKind::kTouchEvent, RewardTarget::kBoth, 2.f);
  aerial.modifier_mask = kRewardModAerial | kRewardModDirection;
  aerial.params = {250.f, 1400.f, 1.2f, 0.4f, 0.5f, 2300.f, 0.f, 0.f};
  auto aerial_cfg = lower_reward_spec(make_term_spec(aerial));
  check(aerial_cfg.has_value(), "aerial touch lowers");
  if (aerial_cfg) {
    const reward::RewardTerm& t = aerial_cfg->terms[0];
    check((t.flags & reward::kRewardTouchAerial) != 0u, "aerial flag mapped");
    check(t.p[reward::kTouchModifierWeightParam] == 2.f,
          "aerial host weight to modifier weight");
    reward::RewardSnapshot snap{};
    snap.ball.pos[2] = 600.f;
    snap.ball.vel[1] = 1150.f;
    snap.events.touch[0] = 1u;
    snap.events.touch[1] = 1u;
    const float h = (600.f - 250.f) / 1400.f;
    const Pair p = eval(*aerial_cfg, snap);
    near(p.blue, 2.f * (0.4f + h) * (0.5f + 0.5f), 1e-5f, "aerial eval blue");
    near(p.orange, 2.f * (0.4f + h) * (0.5f + 0.f), 1e-5f,
         "aerial eval orange mirrored");
  }
  aerial.params[3] = 0.45f;
  expect_error(lower_reward_spec(make_term_spec(aerial)),
               SpecErrorCode::kInvalidRewardMask,
               "aerial fixed offset mismatch rejected");
  RewardTerm aerial_only =
      make_reward_term(RewardKind::kTouchEvent, RewardTarget::kBoth, 2.f);
  aerial_only.modifier_mask = kRewardModAerial;
  expect_error(lower_reward_spec(make_term_spec(aerial_only)),
               SpecErrorCode::kInvalidRewardMask,
               "aerial without direction rejected");
  RewardTerm pickup =
      make_reward_term(RewardKind::kBoostPickup, RewardTarget::kBoth, 0.15f);
  pickup.params[0] = 100.f;
  auto pickup_cfg = lower_reward_spec(make_term_spec(pickup));
  check(pickup_cfg.has_value(), "pickup lowers");
  if (pickup_cfg) {
    reward::RewardSnapshot snap{};
    snap.cars[0].boost = 80.f;
    snap.history.prev_boost[0] = 50.f;
    snap.cars[1].boost = 20.f;
    snap.history.prev_boost[1] = 50.f;
    const Pair p = eval(*pickup_cfg, snap);
    near(p.blue, 0.045f, 1e-6f, "pickup eval blue");
    near(p.orange, 0.f, 0.f, "pickup eval orange");
  }
  RewardTerm cond = pickup;
  cond.conditions.push_back(
      make_reward_condition(RewardConditionKind::kAlways));
  cond.conditions.push_back(
      make_reward_condition(RewardConditionKind::kBallAboveHeight, 500.f));
  auto above_cfg = lower_reward_spec(make_term_spec(cond));
  check(above_cfg.has_value(), "pickup above-height condition lowers");
  if (above_cfg) {
    check(above_cfg->terms[0].p[reward::kPickupConditionAxisParam] == 2.f &&
              above_cfg->terms[0].p[reward::kPickupConditionThresholdParam] ==
                  500.f,
          "pickup above condition params");
    check((above_cfg->terms[0].flags & reward::kRewardInvertCondition) == 0u,
          "pickup above not inverted");
    reward::RewardSnapshot snap{};
    snap.cars[0].boost = 80.f;
    snap.history.prev_boost[0] = 50.f;
    snap.ball.pos[2] = 500.f;
    near(eval(*above_cfg, snap).blue, 0.045f, 1e-6f,
         "pickup above boundary inclusive");
    snap.ball.pos[2] = 499.f;
    near(eval(*above_cfg, snap).blue, 0.f, 0.f,
         "pickup above below threshold blocked");
  }
  RewardTerm below = pickup;
  below.conditions.push_back(
      make_reward_condition(RewardConditionKind::kBallBelowHeight, 500.f));
  auto below_cfg = lower_reward_spec(make_term_spec(below));
  check(below_cfg.has_value(), "pickup below-height condition lowers");
  if (below_cfg) {
    check((below_cfg->terms[0].flags & reward::kRewardInvertCondition) != 0u,
          "pickup below uses invert");
    reward::RewardSnapshot snap{};
    snap.cars[0].boost = 80.f;
    snap.history.prev_boost[0] = 50.f;
    snap.ball.pos[2] = 500.f;
    near(eval(*below_cfg, snap).blue, 0.f, 0.f,
         "pickup below equality blocked");
    snap.ball.pos[2] = 499.f;
    near(eval(*below_cfg, snap).blue, 0.045f, 1e-6f,
         "pickup below strict pass");
  }
  RewardTerm bad_cond = pickup;
  bad_cond.conditions.push_back(
      make_reward_condition(RewardConditionKind::kCarAirborne, 0.f));
  expect_error(lower_reward_spec(make_term_spec(bad_cond)),
               SpecErrorCode::kInvalidRewardCondition,
               "pickup airborne condition rejected");
  bad_cond = pickup;
  bad_cond.conditions.push_back(
      make_reward_condition(RewardConditionKind::kBallAboveHeight, 100.f));
  bad_cond.conditions.push_back(
      make_reward_condition(RewardConditionKind::kNoTouch));
  expect_error(lower_reward_spec(make_term_spec(bad_cond)),
               SpecErrorCode::kInvalidRewardCondition,
               "pickup multiple conditions rejected");
  RewardTerm non_pickup = velocity;
  non_pickup.conditions.push_back(
      make_reward_condition(RewardConditionKind::kBallAboveHeight, 100.f));
  expect_error(lower_reward_spec(make_term_spec(non_pickup)),
               SpecErrorCode::kInvalidRewardCondition,
               "non-pickup condition rejected");
  RewardTerm burn = make_reward_term(RewardKind::kBoostBurnPenalty,
                                     RewardTarget::kBoth, -0.015f);
  burn.modifier_mask = kRewardModBoostBurn;
  burn.params[0] = 2200.f;
  auto burn_cfg = lower_reward_spec(make_term_spec(burn));
  check(burn_cfg.has_value(), "burn lowers");
  if (burn_cfg) {
    check(burn_cfg->terms[0].kind == reward::kRewardBoostBurnPenalty &&
              burn_cfg->terms[0].p[reward::kBurnAxisParam] == 1.f,
          "burn mapping");
    reward::RewardSnapshot snap{};
    snap.ball.pos[1] = 2500.f;
    snap.cars[0].pos[1] = 100.f;
    snap.cars[0].boost = 20.f;
    snap.history.prev_boost[0] = 50.f;
    snap.cars[1].boost = 50.f;
    snap.history.prev_boost[1] = 50.f;
    near(eval(*burn_cfg, snap).blue, -0.015f, 1e-7f, "burn eval blue");
    near(eval(*burn_cfg, snap).orange, 0.f, 0.f, "burn eval orange");
  }
  RewardTerm zone =
      make_reward_term(RewardKind::kZonePosition, RewardTarget::kBoth, 0.004f);
  zone.modifier_mask = kRewardModOwnHalf | kRewardModGoalSide;
  zone.params[0] = 800.f;
  auto zone_cfg = lower_reward_spec(make_term_spec(zone));
  check(zone_cfg.has_value(), "zone lowers");
  if (zone_cfg) {
    check(zone_cfg->terms[0].p[reward::kZoneBallThresholdParam] == -800.f &&
              zone_cfg->terms[0].p[reward::kZoneRelativeAxisParam] == 1.f,
          "zone mapping");
    reward::RewardSnapshot snap{};
    snap.ball.pos[1] = -900.f;
    snap.cars[0].pos[1] = -1000.f;
    snap.ball.pos[1] = 900.f;
    snap.cars[0].pos[1] = 0.f;
    snap.cars[1].pos[1] = 1000.f;
    const Pair p = eval(*zone_cfg, snap);
    near(p.blue, 0.f, 0.f, "zone eval blue out");
    near(p.orange, 0.004f, 1e-7f, "zone eval orange own half");
  }
  zone.modifier_mask = kRewardModOwnHalf;
  expect_error(lower_reward_spec(make_term_spec(zone)),
               SpecErrorCode::kInvalidRewardMask,
               "zone missing goal-side rejected");
  RewardTerm whiff =
      make_reward_term(RewardKind::kSlowBallWhiff, RewardTarget::kBoth, -0.35f);
  whiff.params = {450.f, 220.f, 350.f, 900.f, 0.f, 0.f, 0.f, 0.f};
  auto whiff_cfg = lower_reward_spec(make_term_spec(whiff));
  check(whiff_cfg.has_value(), "whiff lowers");
  if (whiff_cfg) {
    check((whiff_cfg->terms[0].flags & reward::kRewardSlowWhiffFullSpeed) == 0u,
          "whiff without modifier excludes vz");
    reward::RewardSnapshot snap{};
    snap.ball.pos[2] = 100.f;
    snap.ball.vel[2] = 500.f;
    snap.cars[0].pos[0] = 800.f;
    snap.cars[0].pos[2] = 100.f;
    snap.cars[0].is_flipping = 1u;
    snap.cars[1].pos[0] = 300.f;
    snap.cars[1].pos[2] = 100.f;
    near(eval(*whiff_cfg, snap).blue, -0.35f, 1e-7f,
         "whiff horizontal fast triggers");
  }
  whiff.modifier_mask = kRewardModFlipWhiff;
  auto full_cfg = lower_reward_spec(make_term_spec(whiff));
  check(full_cfg.has_value(), "whiff flip modifier lowers");
  if (full_cfg) {
    check((full_cfg->terms[0].flags & reward::kRewardSlowWhiffFullSpeed) != 0u,
          "whiff FlipWhiff maps full speed flag");
    reward::RewardSnapshot snap{};
    snap.ball.pos[2] = 100.f;
    snap.ball.vel[2] = 500.f;
    snap.cars[0].pos[0] = 800.f;
    snap.cars[0].pos[2] = 100.f;
    snap.cars[0].is_flipping = 1u;
    snap.cars[1].pos[0] = 300.f;
    snap.cars[1].pos[2] = 100.f;
    near(eval(*full_cfg, snap).blue, 0.f, 0.f, "whiff full speed includes vz");
  }
}

void test_event_delta_distance_action() {
  RewardTerm event =
      make_reward_term(RewardKind::kEventCount, RewardTarget::kBoth, 2.f);
  event.params[0] = 4.f;
  auto event_cfg = lower_reward_spec(make_term_spec(event));
  check(event_cfg.has_value(), "event count lowers");
  if (event_cfg) {
    check(event_cfg->terms[0].kind == reward::kRewardEventCount &&
              event_cfg->terms[0].p[reward::kEventSelectorParam] == 4.f,
          "event count mapping");
    reward::RewardSnapshot snap{};
    snap.events.bump_count = 5u;
    const Pair p = eval(*event_cfg, snap);
    near(p.blue, 10.f, 1e-6f, "event count blue");
    near(p.orange, 0.f, 0.f, "event count orange total");
  }
  RewardTerm flag =
      make_reward_term(RewardKind::kEventCount, RewardTarget::kBoth, 0.5f);
  flag.modifier_mask = kRewardModEventEdge;
  flag.params[0] = 2.f;
  flag.params[1] = 1.f;
  auto flag_cfg = lower_reward_spec(make_term_spec(flag));
  check(flag_cfg.has_value(), "event flag lowers");
  if (flag_cfg) {
    check(flag_cfg->terms[0].kind == reward::kRewardEventFlag &&
              flag_cfg->terms[0].p[reward::kEventFlagThresholdParam] == 1.f,
          "event flag mapping");
    reward::RewardSnapshot snap{};
    snap.events.demo[1] = 1u;
    const Pair p = eval(*flag_cfg, snap);
    near(p.blue, 0.f, 0.f, "event flag blue absent");
    near(p.orange, 0.5f, 1e-6f, "event flag orange inclusive");
  }
  flag.params[1] = -1.f;
  auto bad_flag = lower_reward_spec(make_term_spec(flag));
  check(!bad_flag.has_value(), "event flag negative threshold rejected");
  RewardTerm delta =
      make_reward_term(RewardKind::kStateDifference, RewardTarget::kBoth, 0.5f);
  delta.params[0] = 1.f;
  delta.params[1] = 1.f;
  delta.params[2] = 10.f;
  delta.params[3] = 5.f;
  auto delta_cfg = lower_reward_spec(make_term_spec(delta));
  check(delta_cfg.has_value(), "state delta lowers");
  if (delta_cfg) {
    check(delta_cfg->terms[0].kind == reward::kRewardStateDelta &&
              delta_cfg->terms[0].p[reward::kDeltaScaleParam] == 10.f &&
              delta_cfg->terms[0].p[reward::kDeltaDeadzoneParam] == 5.f,
          "state delta mapping");
    reward::RewardSnapshot snap{};
    snap.history.prev_car_vel[0][1] = 50.f;
    snap.cars[0].vel[1] = 110.f;
    snap.history.prev_car_vel[1][1] = 50.f;
    snap.cars[1].vel[1] = 30.f;
    const Pair p = eval(*delta_cfg, snap);
    near(p.blue, 3.f, 1e-6f, "state delta blue eval");
    near(p.orange, -1.f, 1e-6f, "state delta orange eval");
  }
  delta.params[2] = 0.f;
  auto bad_delta = lower_reward_spec(make_term_spec(delta));
  check(!bad_delta.has_value(), "state delta zero scale rejected");
  RewardTerm distance = make_reward_term(RewardKind::kDistanceCondition,
                                         RewardTarget::kBoth, 2.f);
  distance.params[0] = 300.f;
  distance.params[1] = static_cast<float>(reward::kRewardCompareLessEqual);
  distance.params[2] = static_cast<float>(reward::kRewardDistanceCarBall);
  auto distance_cfg = lower_reward_spec(make_term_spec(distance));
  check(distance_cfg.has_value(), "distance lowers");
  if (distance_cfg) {
    reward::RewardSnapshot snap{};
    snap.cars[0].pos[0] = 300.f;
    snap.cars[1].pos[1] = 400.f;
    const Pair p = eval(*distance_cfg, snap);
    near(p.blue, 2.f, 1e-6f, "distance inclusive blue");
    near(p.orange, 0.f, 0.f, "distance orange out");
  }
  distance.params[1] = 4.f;
  auto bad_distance = lower_reward_spec(make_term_spec(distance));
  check(!bad_distance.has_value(), "distance bad comparator rejected");
  RewardTerm to_ball = make_reward_term(RewardKind::kPlayerToBall,
                                        RewardTarget::kBoth, 2.f);
  to_ball.params[0] = static_cast<float>(reward::kPlayerBallVelocity);
  to_ball.params[1] = 1000.f;
  auto to_ball_cfg = lower_reward_spec(make_term_spec(to_ball));
  check(to_ball_cfg.has_value(), "player-to-ball lowers");
  if (to_ball_cfg) {
    reward::RewardSnapshot snap{};
    snap.ball.pos[1] = 1000.f;
    snap.cars[0].vel[1] = 500.f;
    snap.cars[1].pos[1] = 2000.f;
    snap.cars[1].vel[0] = 300.f;
    snap.cars[1].vel[1] = 400.f;
    const Pair p = eval(*to_ball_cfg, snap);
    near(p.blue, 1.f, 1e-6f, "player-to-ball closing velocity");
    near(p.orange, -0.8f, 1e-6f, "player-to-ball moving away is negative");
  }
  to_ball.params[0] = static_cast<float>(reward::kPlayerBallSpeed);
  auto speed_cfg = lower_reward_spec(make_term_spec(to_ball));
  check(speed_cfg.has_value(), "player speed lowers");
  if (speed_cfg) {
    reward::RewardSnapshot snap{};
    snap.cars[1].vel[0] = 300.f;
    snap.cars[1].vel[1] = 400.f;
    const Pair p = eval(*speed_cfg, snap);
    near(p.blue, 0.f, 0.f, "player speed at rest");
    near(p.orange, 1.f, 1e-6f, "player speed magnitude");
  }
  to_ball.params[0] = 2.f;
  check(!lower_reward_spec(make_term_spec(to_ball)).has_value(),
        "player-to-ball bad mode rejected");
  to_ball.params[0] = 0.f;
  to_ball.params[1] = 0.f;
  check(!lower_reward_spec(make_term_spec(to_ball)).has_value(),
        "player-to-ball zero scale rejected");
  RewardTerm action =
      make_reward_term(RewardKind::kActionCost, RewardTarget::kBoth, -2.f);
  action.params[0] = 4.f;
  action.params[1] = 0.f;
  auto action_cfg = lower_reward_spec(make_term_spec(action));
  check(action_cfg.has_value(), "action cost lowers");
  if (action_cfg) {
    reward::RewardSnapshot snap{};
    snap.history.prev_actions[0][4] = -0.3f;
    snap.history.prev_actions[1][4] = 0.25f;
    const Pair p = eval(*action_cfg, snap);
    near(p.blue, 0.6f, 1e-6f, "action signed blue");
    near(p.orange, -0.5f, 1e-6f, "action signed orange");
  }
  action.modifier_mask = kRewardModDirection;
  expect_error(lower_reward_spec(make_term_spec(action)),
               SpecErrorCode::kInvalidRewardMask,
               "action absolute not silently enabled");
}

void test_extended_modifier_lowering() {
  RewardTerm action =
      make_reward_term(RewardKind::kActionCost, RewardTarget::kBoth, -2.f);
  action.params[0] = 4.f;
  action.params[1] = 0.f;
  action.modifier_mask = kRewardLowerModActionAbsolute;
  auto action_cfg = lower_reward_spec(make_term_spec(action));
  check(action_cfg.has_value(), "action absolute extension lowers");
  if (action_cfg) {
    const reward::RewardTerm& t = action_cfg->terms[0];
    check(reward::validate_reward_config(*action_cfg) == 0u,
          "action absolute extension valid");
    check((t.flags & reward::kRewardActionAbsolute) != 0u,
          "action absolute device flag set");
    check((t.flags & reward::kRewardTeamOrient) == 0u,
          "action absolute leaves orientation unset");
    reward::RewardSnapshot snap{};
    snap.history.prev_actions[0][4] = -0.3f;
    snap.history.prev_actions[1][4] = -0.25f;
    const Pair p = eval(*action_cfg, snap);
    near(p.blue, -0.6f, 1e-6f, "action absolute blue penalty");
    near(p.orange, -0.5f, 1e-6f, "action absolute orange negative penalty");
  }
  StepperSpec action_stepper;
  action_stepper.reward = make_term_spec(action);
  action_stepper.max_episode_steps = 5;
  action_stepper.max_steps_since_touch = 3;
  action_stepper.ticks_per_step = 8;
  auto stepper_cfg = lower_stepper_reward(action_stepper);
  check(stepper_cfg.has_value() &&
            (stepper_cfg->terms[0].flags & reward::kRewardActionAbsolute) != 0u,
        "stepper accepts action absolute extension");
  action.modifier_mask = 1u << 20;
  expect_error(lower_reward_spec(make_term_spec(action)),
               SpecErrorCode::kInvalidRewardMask,
               "action unknown high modifier rejected");
  action.modifier_mask = kRewardLowerModTeamOrient;
  expect_error(lower_reward_spec(make_term_spec(action)),
               SpecErrorCode::kInvalidRewardMask,
               "action team orientation extension rejected");
  RewardTerm constant =
      make_reward_term(RewardKind::kConstant, RewardTarget::kBoth, 1.f);
  constant.modifier_mask = kRewardLowerModTouchSnapshot;
  expect_error(lower_reward_spec(make_term_spec(constant)),
               SpecErrorCode::kInvalidRewardMask,
               "constant snapshot extension rejected");
  RewardTerm delta =
      make_reward_term(RewardKind::kStateDifference, RewardTarget::kBoth, 0.5f);
  delta.params[0] = static_cast<float>(reward::kRewardStateCarVel);
  delta.params[1] = 1.f;
  delta.params[2] = 10.f;
  delta.params[3] = 0.f;
  delta.modifier_mask = kRewardModDirection;
  auto delta_cfg = lower_reward_spec(make_term_spec(delta));
  check(delta_cfg.has_value(), "state delta direction modifier lowers");
  if (delta_cfg) {
    const reward::RewardTerm& t = delta_cfg->terms[0];
    check(reward::validate_reward_config(*delta_cfg) == 0u,
          "state delta oriented config valid");
    check((t.flags & reward::kRewardTeamOrient) != 0u,
          "state delta direction maps to team orient");
    reward::RewardSnapshot snap{};
    snap.history.prev_car_vel[0][1] = 50.f;
    snap.cars[0].vel[1] = 110.f;
    snap.history.prev_car_vel[1][1] = 50.f;
    snap.cars[1].vel[1] = 30.f;
    const Pair p = eval(*delta_cfg, snap);
    near(p.blue, 3.f, 1e-6f, "state delta oriented blue");
    near(p.orange, 1.f, 1e-6f, "state delta oriented orange mirrored");
  }
  delta.modifier_mask = kRewardLowerModTeamOrient;
  auto delta_ext_cfg = lower_reward_spec(make_term_spec(delta));
  check(delta_ext_cfg.has_value() &&
            (delta_ext_cfg->terms[0].flags & reward::kRewardTeamOrient) != 0u,
        "state delta team orient extension lowers");
  delta.modifier_mask = kRewardLowerModInvertCondition;
  expect_error(lower_reward_spec(make_term_spec(delta)),
               SpecErrorCode::kInvalidRewardMask,
               "state delta invert extension rejected");
  const float host_axes[4] = {0.f, 1.f, 2.f, 3.f};
  const float device_axes[4] = {1.f, 0.f, 1.f, 2.f};
  for (size_t i = 0; i < 4; ++i) {
    RewardTerm burn = make_reward_term(RewardKind::kBoostBurnPenalty,
                                       RewardTarget::kBoth, -0.015f);
    burn.modifier_mask = kRewardModBoostBurn;
    burn.params[0] = 2200.f;
    burn.params[1] = host_axes[i];
    auto burn_cfg = lower_reward_spec(make_term_spec(burn));
    check(burn_cfg.has_value(), "burn axis lowers");
    if (!burn_cfg) continue;
    check(reward::validate_reward_config(*burn_cfg) == 0u,
          "burn axis config valid");
    near(burn_cfg->terms[0].p[reward::kBurnAxisParam], device_axes[i], 0.f,
         "burn axis host encoding mapped");
  }
  RewardTerm burn = make_reward_term(RewardKind::kBoostBurnPenalty,
                                     RewardTarget::kBoth, -0.015f);
  burn.modifier_mask = kRewardModBoostBurn;
  burn.params[0] = 100.f;
  burn.params[1] = kRewardLowerBurnAxisX;
  auto burn_x_cfg = lower_reward_spec(make_term_spec(burn));
  check(burn_x_cfg.has_value(), "burn x axis lowers");
  if (burn_x_cfg) {
    reward::RewardSnapshot snap{};
    snap.ball.pos[0] = 500.f;
    snap.cars[0].pos[0] = 100.f;
    snap.cars[0].boost = 20.f;
    snap.history.prev_boost[0] = 50.f;
    near(eval(*burn_x_cfg, snap).blue, -0.015f, 1e-7f, "burn x axis eval");
  }
  burn.params[1] = kRewardLowerBurnAxisZ;
  auto burn_z_cfg = lower_reward_spec(make_term_spec(burn));
  check(burn_z_cfg.has_value(), "burn z axis lowers");
  if (burn_z_cfg) {
    reward::RewardSnapshot snap{};
    snap.ball.pos[2] = 500.f;
    snap.cars[0].pos[2] = 100.f;
    snap.cars[0].boost = 20.f;
    snap.history.prev_boost[0] = 50.f;
    near(eval(*burn_z_cfg, snap).blue, -0.015f, 1e-7f, "burn z axis eval");
  }
  burn.params[1] = 4.f;
  expect_error(lower_reward_spec(make_term_spec(burn)),
               SpecErrorCode::kNonFiniteValue, "burn invalid axis rejected");
  burn.params[1] = 1.5f;
  expect_error(lower_reward_spec(make_term_spec(burn)),
               SpecErrorCode::kNonFiniteValue,
               "burn fractional axis rejected");
  burn.params[1] = kRewardLowerBurnAxisDefault;
  burn.modifier_mask = kRewardModBoostBurn | kRewardLowerModInvertCondition;
  auto burn_inv_cfg = lower_reward_spec(make_term_spec(burn));
  check(burn_inv_cfg.has_value(), "burn inverted extension lowers");
  if (burn_inv_cfg) {
    const reward::RewardTerm& t = burn_inv_cfg->terms[0];
    check(reward::validate_reward_config(*burn_inv_cfg) == 0u,
          "burn inverted config valid");
    check((t.flags & reward::kRewardInvertCondition) != 0u,
          "burn invert device flag set");
    reward::RewardSnapshot snap{};
    snap.cars[0].boost = 50.f;
    snap.history.prev_boost[0] = 50.f;
    near(eval(*burn_inv_cfg, snap).blue, -0.015f, 1e-7f,
         "burn inverted triggers without burn");
    snap.cars[0].boost = 20.f;
    snap.history.prev_boost[0] = 50.f;
    snap.ball.pos[1] = 5000.f;
    near(eval(*burn_inv_cfg, snap).blue, 0.f, 0.f,
         "burn inverted suppresses burning far");
  }
  RewardTerm aerial =
      make_reward_term(RewardKind::kTouchEvent, RewardTarget::kBoth, 2.f);
  aerial.modifier_mask = kRewardModAerial | kRewardModDirection;
  aerial.params = {250.f, 1400.f, 1.2f, 0.4f, 0.5f, 2300.f, 0.15f, 0.f};
  auto aerial_plain = lower_reward_spec(make_term_spec(aerial));
  aerial.modifier_mask |= kRewardLowerModTouchSnapshot;
  auto aerial_snap = lower_reward_spec(make_term_spec(aerial));
  check(aerial_plain.has_value() && aerial_snap.has_value(),
        "touch snapshot extension lowers");
  if (aerial_plain && aerial_snap) {
    const reward::RewardTerm& plain = aerial_plain->terms[0];
    const reward::RewardTerm& forced = aerial_snap->terms[0];
    check(reward::validate_reward_config(*aerial_snap) == 0u,
          "touch snapshot config valid");
    check((plain.flags & reward::kRewardTouchSnapshot) == 0u,
          "touch default does not force snapshot");
    check((forced.flags & reward::kRewardTouchSnapshot) != 0u,
          "touch snapshot extension sets device flag");
    reward::RewardSnapshot snap{};
    snap.cars[0].boost = 80.f;
    snap.history.prev_boost[0] = 50.f;
    snap.ball.pos[2] = 100.f;
    snap.events.touch[0] = 1u;
    snap.events.touch_state_mask = 1u;
    snap.events.touch_max_ball_z[0] = 800.f;
    snap.events.touch_ball_pos[0][1] = 0.f;
    snap.events.touch_ball_pos[0][2] = 800.f;
    snap.events.touch_ball_vel[0][1] = 0.f;
    const float h = (800.f - 250.f) / 1400.f;
    near(eval(*aerial_plain, snap).blue, 0.15f + 2.f * (0.4f + h) * 0.5f,
         1e-5f, "touch default uses step touch state");
    near(eval(*aerial_snap, snap).blue, 0.15f, 1e-6f,
         "touch snapshot extension uses current snapshot");
  }
  RewardTerm zone =
      make_reward_term(RewardKind::kZonePosition, RewardTarget::kBoth, 0.004f);
  zone.modifier_mask = kRewardModOwnHalf | kRewardModGoalSide |
                       kRewardLowerModInvertCondition;
  zone.params[0] = 800.f;
  auto zone_inv = lower_reward_spec(make_term_spec(zone));
  check(zone_inv.has_value() &&
            (zone_inv->terms[0].flags & reward::kRewardInvertCondition) != 0u,
        "zone invert extension lowers");
  if (zone_inv) {
    check(reward::validate_reward_config(*zone_inv) == 0u,
          "zone inverted config valid");
    reward::RewardSnapshot snap{};
    snap.ball.pos[1] = -900.f;
    snap.cars[0].pos[1] = -1000.f;
    near(eval(*zone_inv, snap).blue, 0.f, 0.f,
         "zone inverted suppresses matching blue");
    snap.ball.pos[1] = 0.f;
    near(eval(*zone_inv, snap).blue, 0.004f, 1e-7f,
         "zone inverted rewards nonmatching blue");
  }
  RewardTerm whiff =
      make_reward_term(RewardKind::kSlowBallWhiff, RewardTarget::kBoth, -0.35f);
  whiff.params = {450.f, 220.f, 350.f, 900.f, 0.f, 0.f, 0.f, 0.f};
  whiff.modifier_mask = kRewardLowerModInvertCondition;
  auto whiff_inv = lower_reward_spec(make_term_spec(whiff));
  check(whiff_inv.has_value() &&
            (whiff_inv->terms[0].flags & reward::kRewardInvertCondition) != 0u,
        "whiff invert extension lowers");
  if (whiff_inv) {
    check(reward::validate_reward_config(*whiff_inv) == 0u,
          "whiff inverted config valid");
    reward::RewardSnapshot snap{};
    snap.ball.pos[2] = 100.f;
    snap.ball.vel[0] = 100.f;
    snap.cars[0].is_flipping = 1u;
    snap.cars[0].pos[0] = 800.f;
    snap.cars[0].pos[2] = 100.f;
    snap.cars[1].pos[0] = 300.f;
    snap.cars[1].pos[2] = 100.f;
    near(eval(*whiff_inv, snap).blue, 0.f, 0.f,
         "whiff inverted suppresses whiff");
    snap.ball.pos[2] = 500.f;
    near(eval(*whiff_inv, snap).blue, -0.35f, 1e-7f,
         "whiff inverted rewards non-whiff");
  }
  RewardTerm event =
      make_reward_term(RewardKind::kEventCount, RewardTarget::kBoth, 0.5f);
  event.modifier_mask = kRewardModEventEdge;
  event.params[0] = 2.f;
  event.params[1] = 1.f;
  auto event_count_inv = lower_reward_spec(make_term_spec(event));
  check(event_count_inv.has_value(), "event flag still lowers");
  event.modifier_mask = kRewardLowerModInvertCondition;
  event.params[0] = 0.f;
  event.params[1] = 0.f;
  expect_error(lower_reward_spec(make_term_spec(event)),
               SpecErrorCode::kInvalidRewardMask,
               "event count invert extension rejected");
  event.modifier_mask = kRewardModEventEdge | kRewardLowerModInvertCondition;
  event.params[0] = 2.f;
  event.params[1] = 1.f;
  auto event_inv = lower_reward_spec(make_term_spec(event));
  check(event_inv.has_value() &&
            (event_inv->terms[0].flags & reward::kRewardInvertCondition) != 0u,
        "event flag invert extension lowers");
  if (event_inv) {
    check(reward::validate_reward_config(*event_inv) == 0u,
          "event flag inverted config valid");
    reward::RewardSnapshot snap{};
    snap.events.demo[1] = 1u;
    near(eval(*event_inv, snap).orange, 0.f, 0.f,
         "event flag inverted suppresses met");
    snap.events.demo[1] = 0u;
    near(eval(*event_inv, snap).orange, 0.5f, 1e-6f,
         "event flag inverted rewards unmet orange");
  }
  RewardTerm distance = make_reward_term(RewardKind::kDistanceCondition,
                                         RewardTarget::kBoth, 2.f);
  distance.params[0] = 300.f;
  distance.params[1] = static_cast<float>(reward::kRewardCompareLessEqual);
  distance.params[2] = static_cast<float>(reward::kRewardDistanceCarBall);
  distance.modifier_mask = kRewardLowerModInvertCondition;
  auto distance_inv = lower_reward_spec(make_term_spec(distance));
  check(distance_inv.has_value() &&
            (distance_inv->terms[0].flags & reward::kRewardInvertCondition) !=
                0u,
        "distance invert extension lowers");
  if (distance_inv) {
    check(reward::validate_reward_config(*distance_inv) == 0u,
          "distance inverted config valid");
    reward::RewardSnapshot snap{};
    snap.cars[0].pos[0] = 300.f;
    near(eval(*distance_inv, snap).blue, 0.f, 0.f,
         "distance inverted suppresses match");
  }
}

void test_extended_pickup_conditions() {
  RewardTerm pickup =
      make_reward_term(RewardKind::kBoostPickup, RewardTarget::kBoth, 0.15f);
  pickup.params[0] = 100.f;
  auto make_pickup_snap = []() {
    reward::RewardSnapshot snap{};
    snap.cars[0].boost = 80.f;
    snap.cars[1].boost = 60.f;
    snap.history.prev_boost[0] = 50.f;
    snap.history.prev_boost[1] = 50.f;
    return snap;
  };
  RewardTerm speed = pickup;
  speed.conditions.push_back(
      make_reward_condition(RewardConditionKind::kBallSpeedAbove, 4.f));
  auto speed_cfg = lower_reward_spec(make_term_spec(speed));
  check(speed_cfg.has_value(), "pickup ball speed above lowers");
  if (speed_cfg) {
    const reward::RewardTerm& t = speed_cfg->terms[0];
    check(reward::validate_reward_config(*speed_cfg) == 0u,
          "pickup ball speed above config valid");
    check((t.flags & reward::kRewardConditionSourceMask) ==
              (reward::kRewardConditionBallVel
               << reward::kRewardConditionSourceShift),
          "pickup ball speed uses ball velocity source");
    check(t.p[reward::kPickupConditionAxisParam] ==
              static_cast<float>(reward::kRewardConditionSpeedAxis),
          "pickup ball speed maps magnitude axis");
    check((t.flags & reward::kRewardInvertCondition) == 0u,
          "pickup ball speed above not inverted");
    reward::RewardSnapshot snap = make_pickup_snap();
    snap.ball.vel[0] = 3.f;
    snap.ball.vel[1] = 4.f;
    const Pair p = eval(*speed_cfg, snap);
    near(p.blue, 0.045f, 1e-6f, "pickup ball speed above blue pass");
    near(p.orange, 0.015f, 1e-6f, "pickup ball speed above orange pass");
    snap.ball.vel[0] = -2.f;
    snap.ball.vel[1] = 1.f;
    const Pair fail = eval(*speed_cfg, snap);
    near(fail.blue, 0.f, 0.f, "pickup ball speed above slow blue");
    near(fail.orange, 0.f, 0.f, "pickup ball speed above slow orange");
  }
  RewardTerm below = pickup;
  below.conditions.push_back(
      make_reward_condition(RewardConditionKind::kBallSpeedBelow, 5.f));
  auto below_cfg = lower_reward_spec(make_term_spec(below));
  check(below_cfg.has_value(), "pickup ball speed below lowers");
  if (below_cfg) {
    const reward::RewardTerm& t = below_cfg->terms[0];
    check(reward::validate_reward_config(*below_cfg) == 0u,
          "pickup ball speed below config valid");
    check((t.flags & reward::kRewardInvertCondition) != 0u,
          "pickup ball speed below inverted");
    reward::RewardSnapshot snap = make_pickup_snap();
    snap.ball.vel[0] = 3.f;
    snap.ball.vel[1] = 4.f;
    const Pair boundary = eval(*below_cfg, snap);
    near(boundary.blue, 0.f, 0.f, "pickup ball speed below boundary blue");
    near(boundary.orange, 0.f, 0.f, "pickup ball speed below boundary orange");
    snap.ball.vel[0] = 3.f;
    snap.ball.vel[1] = 3.f;
    snap.ball.vel[2] = 0.f;
    const Pair pass = eval(*below_cfg, snap);
    near(pass.blue, 0.045f, 1e-6f, "pickup ball speed below slow blue");
    near(pass.orange, 0.015f, 1e-6f, "pickup ball speed below slow orange");
  }
  RewardTerm flip = pickup;
  flip.conditions.push_back(
      make_reward_condition(RewardConditionKind::kCarIsFlipping, 123.f));
  auto flip_cfg = lower_reward_spec(make_term_spec(flip));
  check(flip_cfg.has_value(), "pickup car flipping condition lowers");
  if (flip_cfg) {
    check(reward::validate_reward_config(*flip_cfg) == 0u,
          "pickup car flipping config valid");
    reward::RewardSnapshot snap = make_pickup_snap();
    snap.cars[0].is_flipping = 1u;
    snap.cars[1].is_flipping = 0u;
    const Pair p = eval(*flip_cfg, snap);
    near(p.blue, 0.045f, 1e-6f, "pickup car flipping blue pass");
    near(p.orange, 0.f, 0.f, "pickup car flipping orange fail");
  }
  RewardTerm touched = pickup;
  touched.conditions.push_back(
      make_reward_condition(RewardConditionKind::kTouchedBall));
  auto touched_cfg = lower_reward_spec(make_term_spec(touched));
  check(touched_cfg.has_value(), "pickup touched ball condition lowers");
  if (touched_cfg) {
    check(reward::validate_reward_config(*touched_cfg) == 0u,
          "pickup touched ball config valid");
    reward::RewardSnapshot snap = make_pickup_snap();
    snap.events.touch[0] = 2u;
    snap.events.touch[1] = 0u;
    const Pair p = eval(*touched_cfg, snap);
    near(p.blue, 0.045f, 1e-6f, "pickup touched blue pass");
    near(p.orange, 0.f, 0.f, "pickup touched orange fail");
  }
  RewardTerm no_touch = pickup;
  no_touch.conditions.push_back(
      make_reward_condition(RewardConditionKind::kNoTouch));
  auto no_touch_cfg = lower_reward_spec(make_term_spec(no_touch));
  check(no_touch_cfg.has_value(), "pickup no touch condition lowers");
  if (no_touch_cfg) {
    check(reward::validate_reward_config(*no_touch_cfg) == 0u,
          "pickup no touch config valid");
    reward::RewardSnapshot snap = make_pickup_snap();
    snap.events.touch[0] = 1u;
    snap.events.touch[1] = 0u;
    const Pair p = eval(*no_touch_cfg, snap);
    near(p.blue, 0.f, 0.f, "pickup no touch blue fail");
    near(p.orange, 0.015f, 1e-6f, "pickup no touch orange pass");
  }
  RewardTerm no_cond = pickup;
  no_cond.modifier_mask = kRewardLowerModInvertCondition;
  expect_error(lower_reward_spec(make_term_spec(no_cond)),
               SpecErrorCode::kInvalidRewardCondition,
               "pickup invert extension without condition rejected");
  RewardTerm inv_above = pickup;
  inv_above.modifier_mask = kRewardLowerModInvertCondition;
  inv_above.conditions.push_back(
      make_reward_condition(RewardConditionKind::kBallAboveHeight, 500.f));
  auto inv_above_cfg = lower_reward_spec(make_term_spec(inv_above));
  check(inv_above_cfg.has_value(), "pickup inverted above condition lowers");
  if (inv_above_cfg) {
    const reward::RewardTerm& t = inv_above_cfg->terms[0];
    check(reward::validate_reward_config(*inv_above_cfg) == 0u,
          "pickup inverted above config valid");
    check((t.flags & reward::kRewardInvertCondition) != 0u,
          "pickup invert extension toggles above to below");
    reward::RewardSnapshot snap = make_pickup_snap();
    snap.ball.pos[2] = 499.f;
    near(eval(*inv_above_cfg, snap).blue, 0.045f, 1e-6f,
         "pickup inverted above passes below");
    snap.ball.pos[2] = 500.f;
    near(eval(*inv_above_cfg, snap).blue, 0.f, 0.f,
         "pickup inverted above boundary fails");
  }
  RewardTerm inv_below = pickup;
  inv_below.modifier_mask = kRewardLowerModInvertCondition;
  inv_below.conditions.push_back(
      make_reward_condition(RewardConditionKind::kBallBelowHeight, 500.f));
  auto inv_below_cfg = lower_reward_spec(make_term_spec(inv_below));
  check(inv_below_cfg.has_value(), "pickup inverted below condition lowers");
  if (inv_below_cfg) {
    const reward::RewardTerm& t = inv_below_cfg->terms[0];
    check((t.flags & reward::kRewardInvertCondition) == 0u,
          "pickup invert extension toggles below to above");
    reward::RewardSnapshot snap = make_pickup_snap();
    snap.ball.pos[2] = 500.f;
    near(eval(*inv_below_cfg, snap).blue, 0.045f, 1e-6f,
         "pickup inverted below boundary passes");
  }
  RewardTerm oriented = pickup;
  oriented.modifier_mask = kRewardLowerModTeamOrient;
  oriented.conditions.push_back(
      make_reward_condition(RewardConditionKind::kBallAboveHeight, 500.f));
  auto oriented_cfg = lower_reward_spec(make_term_spec(oriented));
  check(oriented_cfg.has_value() &&
            (oriented_cfg->terms[0].flags & reward::kRewardTeamOrient) != 0u,
        "pickup team orientation extension lowers");
  if (oriented_cfg) {
    check(reward::validate_reward_config(*oriented_cfg) == 0u,
          "pickup oriented config valid");
  }
  const RewardConditionKind unsupported[2] = {
      RewardConditionKind::kCarAirborne, RewardConditionKind::kCarOnGround};
  for (RewardConditionKind kind : unsupported) {
    RewardTerm bad = pickup;
    bad.conditions.push_back(make_reward_condition(kind));
    expect_error(lower_reward_spec(make_term_spec(bad)),
                 SpecErrorCode::kInvalidRewardCondition,
                 "pickup unsupported condition kind rejected");
  }
}

void test_public_extension_flags() {
  check(kRewardModActionAbsolute == (1u << 16), "public action absolute bit");
  check(kRewardModTeamOrient == (1u << 17), "public team orient bit");
  check(kRewardModInvertCondition == (1u << 18),
        "public invert condition bit");
  check(kRewardModTouchSnapshot == (1u << 19),
        "public touch snapshot bit");
  check(kRewardLowerModActionAbsolute == kRewardModActionAbsolute,
        "lower action absolute alias matches host flag");
  check(kRewardLowerModTeamOrient == kRewardModTeamOrient,
        "lower team orient alias matches host flag");
  check(kRewardLowerModInvertCondition == kRewardModInvertCondition,
        "lower invert condition alias matches host flag");
  check(kRewardLowerModTouchSnapshot == kRewardModTouchSnapshot,
        "lower touch snapshot alias matches host flag");
  check(kRewardLowerModifierMask == 0xF0000u,
        "lower extension mask equals four public bits");
  check((kAllRewardModifiers & kRewardLowerModifierMask) ==
            kRewardLowerModifierMask,
        "host known mask includes lower extension bits");
  check(kAllRewardModifiers == 0xF00FFu, "host known mask value");

  RewardTerm action =
      make_reward_term(RewardKind::kActionCost, RewardTarget::kBoth, -2.f);
  action.params[0] = 4.f;
  action.params[1] = 0.f;
  action.modifier_mask = kRewardModActionAbsolute;
  RewardSpec action_spec = make_term_spec(action);
  check(validate_reward_spec(action_spec).has_value(),
        "host validator accepts public action absolute");
  auto action_cfg = lower_reward_spec(action_spec);
  check(action_cfg.has_value(), "public action absolute lowers");
  if (action_cfg) {
    const reward::RewardTerm& t = action_cfg->terms[0];
    check(reward::validate_reward_config(*action_cfg) == 0u,
          "public action absolute config valid");
    check(t.kind == reward::kRewardActionCost &&
              (t.flags & reward::kRewardActionAbsolute) != 0u,
          "public action absolute sets device flag");
    reward::RewardSnapshot snap{};
    snap.history.prev_actions[0][4] = -0.3f;
    snap.history.prev_actions[1][4] = 0.25f;
    const Pair p = eval(*action_cfg, snap);
    near(p.blue, -0.6f, 1e-6f, "public action absolute blue penalty");
    near(p.orange, -0.5f, 1e-6f, "public action absolute orange penalty");
  }
  const uint32_t action_bad_masks[] = {
      kRewardModInvertCondition, kRewardModActionAbsolute |
                                      kRewardModInvertCondition,
      kRewardModTeamOrient, kRewardModActionAbsolute | kRewardModTeamOrient,
      kRewardModTouchSnapshot,
      kRewardModActionAbsolute | kRewardModTouchSnapshot};
  for (uint32_t mask : action_bad_masks) {
    action.modifier_mask = mask;
    expect_error(lower_reward_spec(make_term_spec(action)),
                 SpecErrorCode::kInvalidRewardMask,
                 "action cost rejects non-absolute public flags");
  }
  for (int32_t kind = 0;
       kind <= static_cast<int32_t>(RewardKind::kActionCost); ++kind) {
    if (static_cast<RewardKind>(kind) == RewardKind::kActionCost) continue;
    RewardTerm wrong = make_reward_term(static_cast<RewardKind>(kind),
                                        RewardTarget::kBoth, -1.f);
    wrong.modifier_mask = kRewardModActionAbsolute;
    expect_error(lower_reward_spec(make_term_spec(wrong)),
                 SpecErrorCode::kInvalidRewardMask,
                 "action absolute rejected on other reward kinds");
  }

  RewardTerm pickup =
      make_reward_term(RewardKind::kBoostPickup, RewardTarget::kBoth, 0.15f);
  pickup.params[0] = 100.f;
  pickup.conditions.push_back(
      make_reward_condition(RewardConditionKind::kBallSpeedBelow, 5.f));
  pickup.modifier_mask = kRewardModTeamOrient;
  RewardSpec pickup_spec = make_term_spec(pickup);
  check(validate_reward_spec(pickup_spec).has_value(),
        "host validator accepts public team orient");
  auto pickup_orient = lower_reward_spec(pickup_spec);
  check(pickup_orient.has_value() &&
            (pickup_orient->terms[0].flags & reward::kRewardTeamOrient) != 0u,
        "public team orient lowers on pickup");
  if (pickup_orient) {
    check(reward::validate_reward_config(*pickup_orient) == 0u,
          "public oriented pickup config valid");
    reward::RewardSnapshot snap{};
    snap.cars[0].boost = 80.f;
    snap.cars[1].boost = 60.f;
    snap.history.prev_boost[0] = 50.f;
    snap.history.prev_boost[1] = 50.f;
    snap.ball.vel[0] = 3.f;
    near(eval(*pickup_orient, snap).blue, 0.045f, 1e-6f,
         "public oriented pickup blue eval");
    near(eval(*pickup_orient, snap).orange, 0.015f, 1e-6f,
         "public oriented pickup orange eval");
  }
  pickup.modifier_mask = kRewardModInvertCondition;
  RewardSpec inv_no_cond_spec = make_term_spec(pickup);
  check(validate_reward_spec(inv_no_cond_spec).has_value(),
        "host validator accepts public invert condition bit");
  RewardTerm inv_no_cond = pickup;
  inv_no_cond.conditions.clear();
  expect_error(lower_reward_spec(make_term_spec(inv_no_cond)),
               SpecErrorCode::kInvalidRewardCondition,
               "public invert requires pickup condition");
  inv_no_cond.conditions.push_back(
      make_reward_condition(RewardConditionKind::kAlways));
  expect_error(lower_reward_spec(make_term_spec(inv_no_cond)),
               SpecErrorCode::kInvalidRewardCondition,
               "public invert ignores always condition");
  pickup.modifier_mask =
      kRewardModTeamOrient | kRewardModInvertCondition;
  auto pickup_inv = lower_reward_spec(make_term_spec(pickup));
  check(pickup_inv.has_value(), "public pickup orient plus invert lowers");
  if (pickup_inv) {
    const reward::RewardTerm& t = pickup_inv->terms[0];
    check(reward::validate_reward_config(*pickup_inv) == 0u,
          "public inverted oriented pickup config valid");
    check((t.flags & reward::kRewardTeamOrient) != 0u,
          "public pickup invert keeps team orient");
    check((t.flags & reward::kRewardInvertCondition) == 0u,
          "public pickup invert toggles below to above");
    reward::RewardSnapshot snap{};
    snap.cars[0].boost = 80.f;
    snap.cars[1].boost = 60.f;
    snap.history.prev_boost[0] = 50.f;
    snap.history.prev_boost[1] = 50.f;
    snap.ball.vel[0] = 5.f;
    const Pair boundary = eval(*pickup_inv, snap);
    near(boundary.blue, 0.045f, 1e-6f,
         "public pickup invert above includes boundary");
    snap.ball.vel[0] = 4.5f;
    near(eval(*pickup_inv, snap).blue, 0.f, 0.f,
         "public pickup invert above suppresses slow ball");
  }
  const RewardKind pickup_bad_kinds[] = {
      RewardKind::kConstant, RewardKind::kGoalEvent,
      RewardKind::kBallVelocityToGoal, RewardKind::kActionCost};
  for (RewardKind kind : pickup_bad_kinds) {
    RewardTerm bad_oriented =
        make_reward_term(kind, RewardTarget::kBoth, 0.1f);
    bad_oriented.modifier_mask = kRewardModTeamOrient;
    expect_error(lower_reward_spec(make_term_spec(bad_oriented)),
                 SpecErrorCode::kInvalidRewardMask,
                 "team orient rejected where not representable");
    RewardTerm bad_inverted = bad_oriented;
    bad_inverted.modifier_mask = kRewardModInvertCondition;
    expect_error(lower_reward_spec(make_term_spec(bad_inverted)),
                 SpecErrorCode::kInvalidRewardMask,
                 "invert rejected on non-invertible kinds");
  }
  RewardTerm touch =
      make_reward_term(RewardKind::kTouchEvent, RewardTarget::kBoth, 0.2f);
  touch.modifier_mask = kRewardModTouchSnapshot;
  RewardSpec touch_spec = make_term_spec(touch);
  check(validate_reward_spec(touch_spec).has_value(),
        "host validator accepts public touch snapshot");
  auto touch_snapshot = lower_reward_spec(touch_spec);
  check(touch_snapshot.has_value(), "public touch snapshot lowers");
  if (touch_snapshot) {
    const reward::RewardTerm& t = touch_snapshot->terms[0];
    check(reward::validate_reward_config(*touch_snapshot) == 0u,
          "public touch snapshot config valid");
    check(t.kind == reward::kRewardTouchEvent &&
              (t.flags & reward::kRewardTouchSnapshot) != 0u,
          "public touch snapshot sets device flag");
    reward::RewardSnapshot snap{};
    snap.events.touch[0] = 1u;
    snap.events.touch_state_mask = 1u;
    snap.events.touch_max_ball_z[0] = 900.f;
    near(eval(*touch_snapshot, snap).blue, 0.2f, 1e-6f,
         "public touch snapshot base touch eval");
  }
  StepperSpec touch_stepper;
  touch_stepper.reward = touch_spec;
  touch_stepper.max_episode_steps = 5;
  touch_stepper.max_steps_since_touch = 3;
  touch_stepper.ticks_per_step = 8;
  auto touch_stepper_cfg = lower_stepper_reward(touch_stepper);
  check(touch_stepper_cfg.has_value() &&
            (touch_stepper_cfg->terms[0].flags &
             reward::kRewardTouchSnapshot) != 0u,
        "stepper keeps public touch snapshot flag");
  for (int32_t kind = 0;
       kind <= static_cast<int32_t>(RewardKind::kActionCost); ++kind) {
    if (static_cast<RewardKind>(kind) == RewardKind::kTouchEvent) continue;
    RewardTerm wrong = make_reward_term(static_cast<RewardKind>(kind),
                                        RewardTarget::kBoth, 0.1f);
    wrong.modifier_mask = kRewardModTouchSnapshot;
    expect_error(lower_reward_spec(make_term_spec(wrong)),
                 SpecErrorCode::kInvalidRewardMask,
                 "touch snapshot rejected on non-touch rewards");
  }
  for (int32_t kind = 0;
       kind <= static_cast<int32_t>(RewardKind::kActionCost); ++kind) {
    RewardTerm wrong = make_reward_term(static_cast<RewardKind>(kind),
                                        RewardTarget::kBoth, 0.1f);
    wrong.modifier_mask = kRewardModInvertCondition;
    RewardSpec wrong_spec = make_term_spec(wrong);
    check(validate_reward_spec(wrong_spec).has_value(),
          "host validator accepts invert bit for all kinds");
  }
}

void test_dense_example_lowers() {
  auto cfg = lower_reward_spec(make_dense_shaping_example());
  check(cfg.has_value(), "dense shaping example lowers");
  if (!cfg) return;
  check(reward::validate_reward_config(*cfg) == 0u,
        "dense lowered config validates");
  check(cfg->term_count == 9u, "dense keeps one device term per host term");
  Pair p = eval(*cfg, reward::RewardSnapshot{});
  near(p.blue, 0.f, 0.f, "dense empty blue");
  near(p.orange, 0.f, 0.f, "dense empty orange");
}

void test_stepper_reward_mapping() {
  StepperSpec spec;
  spec.reward = make_nexto_reward_spec();
  spec.max_episode_steps = 5;
  spec.max_steps_since_touch = 3;
  spec.ticks_per_step = 8;
  auto lowered = lower_stepper_reward(spec);
  check(lowered.has_value(), "stepper reward lowers");
  if (!lowered) return;
  check(lowered->timeout_steps == 3u && lowered->max_episode_steps == 5u,
        "stepper maps timeout and episode steps");
  reward::RewardSnapshot snap{};
  snap.history.steps_since_touch = 2u;
  snap.history.episode_steps = 4u;
  float actions[2][8] = {};
  reward::RlHistory next{};
  const reward::RlRewardStepStatus status =
      reward::update_reward_history(*lowered, snap, actions, next);
  check(status.terminated == 0u && status.truncated == 1u &&
            status.truncated_by_touch == 1u && status.truncated_by_steps == 1u,
        "mapped stepper timeout and episode truncate");
  check(next.steps_since_touch == 0u && next.episode_steps == 0u,
        "truncation resets next history");
  snap.events.goal = 1.f;
  reward::RlHistory goal_next{};
  const reward::RlRewardStepStatus goal_status =
      reward::update_reward_history(*lowered, snap, actions, goal_next);
  check(goal_status.terminated == 1u && goal_status.truncated == 0u,
        "goal terminates before truncation");
  const Pair p = eval(*lowered, snap);
  near(p.blue, 10.f, 1e-5f, "goal reward evaluated blue");
  near(p.orange, -10.f, 1e-5f, "goal reward evaluated orange");
  spec.max_steps_since_touch = 0;
  auto no_touch_timeout = lower_stepper_reward(spec);
  check(no_touch_timeout.has_value() && no_touch_timeout->timeout_steps == 0u,
        "zero max steps since touch disables timeout");
  spec.terminate_on_goal = false;
  auto no_goal_term = lower_stepper_reward(spec);
  check(!no_goal_term.has_value(),
        "terminate_on_goal false rejected as unsupported");
}

bool near_f(float a, float b) { return std::fabs(a - b) <= 1e-5f; }

bool range_near(reset::ResetRange range, float lo, float hi) {
  return near_f(range.lo, lo) && near_f(range.hi, hi);
}

void test_default_reset_lowering() {
  const ResetSpec spec = make_default_reset_spec();
  check(spec.scenarios.size() == 5,
        "default host reset spec keeps five scenarios");
  check(validate_reset_spec(spec).has_value(), "default reset spec valid");
  auto lowered = lower_reset_spec(spec);
  check(lowered.has_value(), "default reset spec lowers");
  if (!lowered) {
    std::printf("reset lower error: %s\n",
                format_spec_error(lowered.error()).c_str());
    return;
  }
  const reset::ResetConfig ref = reset::make_reset_config();
  check(ref.num_scenarios == 6 &&
            ref.scenarios[5].kind == reset::ResetScenarioKind::RoofBall &&
            near_f(ref.scenarios[5].weight, 0.f),
        "device reference config appends zero-weight roof ball slot");
  reset::ResetConfig expected = ref;
  expected.num_scenarios = 5;
  expected.scenarios[5] = reset::ResetScenarioParams{};
  const reset::DeviceResetParams ref_params =
      reset::make_device_reset_params(expected);
  check(lowered->config.num_scenarios == expected.num_scenarios,
        "default scenario count");
  check(std::memcmp(&lowered->config, &expected, sizeof(expected)) == 0,
        "default reset config matches reference bitwise");
  check(std::memcmp(&lowered->params, &ref_params, sizeof(ref_params)) == 0,
        "default device reset params match reference bitwise");
  check(reset::validate_device_reset_params(lowered->config, lowered->params),
        "default lowered reset validates");
  near(lowered->params.kickoff_weight, 0.25f, 1e-6f, "default kickoff weight");
  near(lowered->params.weights[1], 0.25f, 1e-6f, "default aerial weight");
  near(lowered->params.weights[2], 0.20f, 1e-6f, "default backboard weight");
  near(lowered->params.weights[3], 0.15f, 1e-6f, "default slow weight");
  near(lowered->params.weights[4], 0.15f, 1e-6f, "default corner weight");
  near(lowered->params.weights[5], 0.f, 1e-6f,
       "default roof slot weight stays zero");
  for (uint32_t seed = 1; seed <= 80; ++seed) {
    env::Arena1v1 a;
    env::Arena1v1 b;
    const reset::ResetScenarioKind ka =
        reset::reset_arena(a, lowered->config, lowered->params, seed);
    const reset::ResetScenarioKind kb =
        reset::reset_arena(b, lowered->config, lowered->params, seed);
    if (ka != kb || std::memcmp(&a, &b, sizeof(a)) != 0) {
      check(false, "default lowered reset deterministic");
      break;
    }
    const Vec3 bp = a.ball.pos * kBtToUu;
    const Vec3 bv = a.ball.vel * kBtToUu;
    if (!std::isfinite(bp.x) || !std::isfinite(bp.y) || !std::isfinite(bp.z) ||
        !std::isfinite(bv.x) || !std::isfinite(bv.y) || !std::isfinite(bv.z)) {
      check(false, "default lowered reset finite ball");
      break;
    }
    for (int32_t k = 0; k < 2; ++k) {
      const Vec3 cp = a.cars[k].pos * kBtToUu;
      if (!std::isfinite(cp.x) || !std::isfinite(cp.y) ||
          !std::isfinite(cp.z) || !std::isfinite(a.cars[k].boost)) {
        check(false, "default lowered reset finite car");
        break;
      }
    }
  }
  check(true, "default lowered reset produces finite deterministic arenas");
}

void test_curriculum_and_custom_reset_lowering() {
  const ResetSpec dense = make_curriculum_reset_example();
  auto lowered = lower_reset_spec(dense);
  check(lowered.has_value(), "curriculum reset lowers");
  if (lowered) {
    const reset::ResetConfig& c = lowered->config;
    check(c.num_scenarios == 5, "curriculum scenario count");
    const reset::ResetScenarioKind kinds[5] = {
        reset::ResetScenarioKind::Kickoff, reset::ResetScenarioKind::AerialLift,
        reset::ResetScenarioKind::BackboardAttack,
        reset::ResetScenarioKind::SlowBall,
        reset::ResetScenarioKind::AwkwardCorner};
    for (int32_t i = 0; i < 5; ++i) {
      check(c.scenarios[i].kind == kinds[i], "curriculum kind mapping");
    }
    near(c.scenarios[0].weight, 0.25f, 1e-6f, "curriculum kickoff weight");
    near(c.scenarios[1].weight, 0.25f, 1e-6f, "curriculum aerial weight");
    near(c.scenarios[2].weight, 0.20f, 1e-6f, "curriculum backboard weight");
    near(c.scenarios[3].weight, 0.15f, 1e-6f, "curriculum slow weight");
    near(c.scenarios[4].weight, 0.15f, 1e-6f, "curriculum corner weight");
    near(c.scenarios[1].mode_probability, 0.4f, 1e-6f,
         "curriculum aerial mode");
    check(range_near(c.scenarios[1].alt_ball_pos_x, 3750.f, 3750.f),
          "curriculum aerial wall x");
    check(range_near(c.scenarios[2].ball_pos_y, 2200.f, 3600.f),
          "curriculum backboard y");
    check(range_near(c.scenarios[3].ball_vel_y, 50.f, 320.f),
          "curriculum slow y speed");
    near(c.scenarios[4].mode_probability, 0.65f, 1e-6f,
         "curriculum corner mode");
    near(c.scenarios[4].sign_probability, 0.35f, 1e-6f,
         "curriculum corner sign probability");
    check(reset::validate_device_reset_params(lowered->config, lowered->params),
          "curriculum lowered validates");
    near(lowered->params.kickoff_weight, 0.25f, 1e-6f,
         "curriculum kickoff param weight");
    near(lowered->params.weights[2], 0.20f, 1e-6f, "curriculum slot weight");
    near(lowered->params.scenarios[2].ball_pos_y.hi, 3600.f, 1e-6f,
         "curriculum device scenario params");
    for (uint32_t seed = 1; seed <= 64; ++seed) {
      env::Arena1v1 a;
      const reset::ResetScenarioKind kind =
          reset::reset_arena(a, lowered->config, lowered->params, seed);
      if (!reset::reset_kind_valid(kind)) {
        check(false, "curriculum reset returns valid kind");
        break;
      }
      const Vec3 bp = a.ball.pos * kBtToUu;
      if (!std::isfinite(bp.x) || !std::isfinite(bp.y) ||
          !std::isfinite(bp.z)) {
        check(false, "curriculum reset finite");
        break;
      }
    }
    check(true, "curriculum lowered reset runs deterministically");
  }
  ResetSpec roof_spec;
  roof_spec.scenarios.push_back(
      make_reset_scenario("roof", ResetKind::kRoofBall, 1.f));
  auto roof_lower = lower_reset_spec(roof_spec);
  check(roof_lower.has_value(), "roof ball reset lowers");
  if (roof_lower) {
    reset::ResetScenarioParams expected = reset::reset_roof_ball_defaults();
    expected.weight = 1.f;
    check(roof_lower->config.num_scenarios == 1,
          "roof ball lowers to one scenario slot");
    check(std::memcmp(&roof_lower->config.scenarios[0], &expected,
                      sizeof(expected)) == 0,
          "roof ball lowered params match reference branch defaults");
    check(roof_lower->config.scenarios[0].kind ==
                  reset::ResetScenarioKind::RoofBall &&
              near_f(roof_lower->params.kickoff_weight, 0.f) &&
              near_f(roof_lower->params.weights[0], 1.f) &&
              roof_lower->params.scenarios[0].kind ==
                  reset::ResetScenarioKind::RoofBall,
          "roof ball lowered config and mutable weight slot");
    check(reset::validate_device_reset_params(roof_lower->config,
                                              roof_lower->params),
          "roof ball lowered reset validates");
    bool roof_ok = true;
    for (uint32_t seed = 1; seed <= 128; ++seed) {
      env::Arena1v1 a;
      const reset::ResetScenarioKind kind =
          reset::reset_arena(a, roof_lower->config, roof_lower->params, seed);
      const Vec3 bp = a.ball.pos * kBtToUu;
      const Vec3 bv = a.ball.vel * kBtToUu;
      if (kind != reset::ResetScenarioKind::RoofBall) roof_ok = false;
      if (!(bp.x >= -2200.f - 1e-2f && bp.x <= 2200.f + 1e-2f &&
            bp.y >= -2600.f - 1e-2f && bp.y <= 2600.f + 1e-2f &&
            bp.z >= 260.f - 1e-2f && bp.z <= 520.f + 1e-2f &&
            bv.x >= -150.f - 1e-2f && bv.x <= 150.f + 1e-2f &&
            bv.y >= -150.f - 1e-2f && bv.y <= 150.f + 1e-2f &&
            bv.z >= -120.f - 1e-2f && bv.z <= 180.f + 1e-2f)) {
        roof_ok = false;
      }
      for (int32_t k = 0; k < 2; ++k) {
        const Vec3 cp = a.cars[k].pos * kBtToUu;
        if (!std::isfinite(cp.x) || !std::isfinite(cp.y) ||
            !std::isfinite(cp.z) || !std::isfinite(a.cars[k].boost) ||
            a.cars[k].boost < 10.f - 1e-3f ||
            a.cars[k].boost > 80.f + 1e-3f) {
          roof_ok = false;
        }
      }
      if (!roof_ok) break;
    }
    check(roof_ok, "roof ball lowered resets stay in reference ranges");
  }
  ResetSpec roof_extra = roof_spec;
  roof_extra.scenarios[0].params[0] = 1.f;
  expect_error(lower_reset_spec(roof_extra), SpecErrorCode::kInvalidResetKind,
               "roof ball rejects unmapped nonzero parameter");
  ResetSpec bad_extra;
  ResetScenario slow_extra =
      make_reset_scenario("slow_ball", ResetKind::kSlowBall, 1.f);
  slow_extra.params[kResetParamSlowBallDefenderBoost + 1] = 0.25f;
  bad_extra.scenarios.push_back(slow_extra);
  expect_error(lower_reset_spec(bad_extra), SpecErrorCode::kInvalidResetKind,
               "unsupported extra reset parameter errors");
  ResetSpec bad_prob;
  ResetScenario corner = make_reset_scenario("corner", ResetKind::kCorner, 1.f);
  corner.params[0] = 1.5f;
  bad_prob.scenarios.push_back(corner);
  expect_error(lower_reset_spec(bad_prob), SpecErrorCode::kInvalidResetKind,
               "invalid corner probability errors");
  ResetSpec heavy;
  heavy.scenarios.push_back(
      make_reset_scenario("heavy", ResetKind::kKickoff, 1000001.f));
  expect_error(lower_reset_spec(heavy), SpecErrorCode::kInvalidResetWeight,
               "reset weight above device maximum errors");
  ResetSpec custom;
  ResetScenario custom_a =
      make_reset_scenario("aerial", ResetKind::kAerial, 2.f);
  custom_a.params[0] = 0.25f;
  custom_a.params[1] = 3000.f;
  custom.scenarios.push_back(custom_a);
  custom.scenarios.push_back(
      make_reset_scenario("kickoff", ResetKind::kKickoff, 1.f));
  auto custom_lower = lower_reset_spec(custom);
  check(custom_lower.has_value(), "custom reordered reset lowers");
  if (custom_lower) {
    near(custom_lower->params.kickoff_weight, 1.f, 1e-6f,
         "custom kickoff weight slot mapping");
    near(custom_lower->params.weights[0], 2.f, 1e-6f,
         "custom aerial slot weight mapping");
    check(custom_lower->params.scenarios[0].kind ==
                  reset::ResetScenarioKind::AerialLift &&
              custom_lower->params.scenarios[1].kind ==
                  reset::ResetScenarioKind::Kickoff,
          "custom device scenario kinds");
    check(reset::validate_device_reset_params(custom_lower->config,
                                              custom_lower->params),
          "custom lowered reset validates");
    for (uint32_t seed = 1; seed <= 40; ++seed) {
      env::Arena1v1 a;
      env::Arena1v1 b;
      reset::reset_arena(a, custom_lower->config, custom_lower->params, seed);
      reset::reset_arena(b, custom_lower->config, custom_lower->params, seed);
      if (std::memcmp(&a, &b, sizeof(a)) != 0) {
        check(false, "custom reset deterministic");
        break;
      }
    }
    check(true, "custom reset deterministic arenas");
  }
  ResetSpec empty;
  auto empty_lower = lower_reset_spec(empty);
  check(empty_lower.has_value() && empty_lower->config.num_scenarios == 0,
        "empty reset lowers to zero scenarios");
  if (empty_lower) {
    env::Arena1v1 a;
    env::Arena1v1 ref;
    const reset::ResetScenarioKind kind =
        reset::reset_arena(a, empty_lower->config, empty_lower->params, 777u);
    env::reset_1v1_kickoff(ref, 777u);
    check(kind == reset::ResetScenarioKind::Kickoff &&
              std::memcmp(&a, &ref, sizeof(a)) == 0,
          "empty reset falls back to deterministic kickoff");
  }
}

void test_reset_optional_param_mapping() {
  check(kResetParamAerialModeProbability == 0 &&
            kResetParamAerialWallXUpper == 1 &&
            kResetParamAerialAltBallPosY == 2 &&
            kResetParamAerialCarBoost == 15,
        "aerial reset param index constants stable");
  check(kResetParamBackboardBallPosYUpper == 0 &&
            kResetParamBackboardDefenderBoost == 12 &&
            kResetParamSlowBallVelYUpper == 0 &&
            kResetParamSlowBallDefenderBoost == 10 &&
            kResetParamCornerModeProbability == 0 &&
            kResetParamCornerSignProbability == 1 &&
            kResetParamCornerCarBoost == 15,
        "backboard slow corner reset param index constants stable");
  ResetSpec aerial_spec;
  ResetScenario aerial =
      make_reset_scenario("aerial", ResetKind::kAerial, 1.f);
  aerial.params[kResetParamAerialAltBallPosY] = 0.25f;
  aerial.params[kResetParamAerialAltBallPosZ] = 900.f;
  aerial.params[kResetParamAerialAltBallVelX] = 300.f;
  aerial.params[kResetParamAerialAltBallVelY] = -200.f;
  aerial.params[kResetParamAerialAltBallVelZ] = 400.f;
  aerial.params[kResetParamAerialBallPosX] = -1000.f;
  aerial.params[kResetParamAerialBallPosY] = 500.f;
  aerial.params[kResetParamAerialBallPosZ] = 800.f;
  aerial.params[kResetParamAerialBallVelX] = -50.f;
  aerial.params[kResetParamAerialBallVelY] = 60.f;
  aerial.params[kResetParamAerialBallVelZ] = 120.f;
  aerial.params[kResetParamAerialCarOffsetX] = -100.f;
  aerial.params[kResetParamAerialCarOffsetY] = 1000.f;
  aerial.params[kResetParamAerialCarBoost] = 75.f;
  aerial_spec.scenarios.push_back(aerial);
  auto aerial_lower = lower_reset_spec(aerial_spec);
  check(aerial_lower.has_value(), "aerial trailing params lower");
  if (aerial_lower) {
    const reset::ResetScenarioParams& p = aerial_lower->config.scenarios[0];
    check(p.mode_probability == 0.f &&
              range_near(p.alt_ball_pos_x, 0.f, 0.f),
          "aerial legacy zero params keep old behavior");
    check(range_near(p.alt_ball_pos_y, 0.25f, 0.25f) &&
              range_near(p.alt_ball_pos_z, 900.f, 900.f) &&
              range_near(p.alt_ball_vel_x, 300.f, 300.f) &&
              range_near(p.alt_ball_vel_y, -200.f, -200.f) &&
              range_near(p.alt_ball_vel_z, 400.f, 400.f),
          "aerial alt overrides map to point ranges");
    check(range_near(p.ball_pos_x, -1000.f, -1000.f) &&
              range_near(p.ball_pos_y, 500.f, 500.f) &&
              range_near(p.ball_pos_z, 800.f, 800.f) &&
              range_near(p.ball_vel_x, -50.f, -50.f) &&
              range_near(p.ball_vel_y, 60.f, 60.f) &&
              range_near(p.ball_vel_z, 120.f, 120.f),
          "aerial base ball overrides map to point ranges");
    check(range_near(p.car_offset_x, -100.f, -100.f) &&
              range_near(p.car_offset_y, 1000.f, 1000.f) &&
              range_near(p.car_boost, 75.f, 75.f) &&
              range_near(p.car_speed, 600.f, 600.f),
          "aerial car overrides map and car_speed stays default");
  }
  ResetScenario bad_aerial = aerial;
  bad_aerial.params[kResetParamAerialAltBallVelX] = -1.f;
  aerial_spec.scenarios[0] = bad_aerial;
  expect_error(lower_reset_spec(aerial_spec), SpecErrorCode::kInvalidResetKind,
               "aerial mapped param rejects out of range value");
  bad_aerial = aerial;
  bad_aerial.params[kResetParamAerialCarBoost] = 101.f;
  aerial_spec.scenarios[0] = bad_aerial;
  expect_error(lower_reset_spec(aerial_spec), SpecErrorCode::kInvalidResetKind,
               "aerial boost override rejects out of range value");

  ResetSpec backboard_spec;
  ResetScenario backboard =
      make_reset_scenario("backboard", ResetKind::kBackboard, 1.f);
  backboard.params[kResetParamBackboardBallPosYUpper] = 3600.f;
  backboard.params[kResetParamBackboardBallPosX] = -500.f;
  backboard.params[kResetParamBackboardBallPosZ] = 1200.f;
  backboard.params[kResetParamBackboardBallVelX] = 100.f;
  backboard.params[kResetParamBackboardBallVelY] = 900.f;
  backboard.params[kResetParamBackboardBallVelZ] = 50.f;
  backboard.params[kResetParamBackboardCarOffsetX] = -200.f;
  backboard.params[kResetParamBackboardCarOffsetY] = 1200.f;
  backboard.params[kResetParamBackboardCarSpeed] = 800.f;
  backboard.params[kResetParamBackboardCarBoost] = 80.f;
  backboard.params[kResetParamBackboardDefenderRangeX] = -700.f;
  backboard.params[kResetParamBackboardDefenderRangeY] = 4500.f;
  backboard.params[kResetParamBackboardDefenderBoost] = 70.f;
  backboard_spec.scenarios.push_back(backboard);
  auto backboard_lower = lower_reset_spec(backboard_spec);
  check(backboard_lower.has_value(), "backboard trailing params lower");
  if (backboard_lower) {
    const reset::ResetScenarioParams& p = backboard_lower->config.scenarios[0];
    check(range_near(p.ball_pos_y, 2200.f, 3600.f),
          "backboard legacy upper bound unchanged");
    check(range_near(p.ball_pos_x, -500.f, -500.f) &&
              range_near(p.ball_pos_z, 1200.f, 1200.f) &&
              range_near(p.ball_vel_x, 100.f, 100.f) &&
              range_near(p.ball_vel_y, 900.f, 900.f) &&
              range_near(p.ball_vel_z, 50.f, 50.f),
          "backboard ball overrides map to point ranges");
    check(range_near(p.car_offset_x, -200.f, -200.f) &&
              range_near(p.car_offset_y, 1200.f, 1200.f) &&
              range_near(p.car_speed, 800.f, 800.f) &&
              range_near(p.car_boost, 80.f, 80.f),
          "backboard car overrides map to point ranges");
    check(range_near(p.defender_range_x, -700.f, -700.f) &&
              range_near(p.defender_range_y, 4500.f, 4500.f) &&
              range_near(p.defender_boost, 70.f, 70.f),
          "backboard defender overrides map to point ranges");
  }
  ResetScenario bad_backboard = backboard;
  bad_backboard.params[13] = 1.f;
  backboard_spec.scenarios[0] = bad_backboard;
  expect_error(lower_reset_spec(backboard_spec),
               SpecErrorCode::kInvalidResetKind,
               "backboard rejects unmapped nonzero trailing param");
  bad_backboard = backboard;
  bad_backboard.params[kResetParamBackboardDefenderRangeY] = 5000.f;
  backboard_spec.scenarios[0] = bad_backboard;
  expect_error(lower_reset_spec(backboard_spec),
               SpecErrorCode::kInvalidResetKind,
               "backboard defender y rejects out of range override");

  ResetSpec slow_spec;
  ResetScenario slow =
      make_reset_scenario("slow_ball", ResetKind::kSlowBall, 1.f);
  slow.params[kResetParamSlowBallVelYUpper] = 320.f;
  slow.params[kResetParamSlowBallPosX] = -1200.f;
  slow.params[kResetParamSlowBallPosY] = 1500.f;
  slow.params[kResetParamSlowBallPosZ] = 200.f;
  slow.params[kResetParamSlowBallVelX] = 100.f;
  slow.params[kResetParamSlowBallCarOffsetX] = -50.f;
  slow.params[kResetParamSlowBallCarOffsetY] = 200.f;
  slow.params[kResetParamSlowBallCarBoost] = 55.f;
  slow.params[kResetParamSlowBallDefenderRangeX] = -300.f;
  slow.params[kResetParamSlowBallDefenderRangeY] = 1200.f;
  slow.params[kResetParamSlowBallDefenderBoost] = 65.f;
  slow_spec.scenarios.push_back(slow);
  auto slow_lower = lower_reset_spec(slow_spec);
  check(slow_lower.has_value(), "slow ball trailing params lower");
  if (slow_lower) {
    const reset::ResetScenarioParams& p = slow_lower->config.scenarios[0];
    check(range_near(p.ball_vel_y, 50.f, 320.f),
          "slow ball legacy upper bound unchanged");
    check(range_near(p.ball_pos_x, -1200.f, -1200.f) &&
              range_near(p.ball_pos_y, 1500.f, 1500.f) &&
              range_near(p.ball_pos_z, 200.f, 200.f) &&
              range_near(p.ball_vel_x, 100.f, 100.f),
          "slow ball ball overrides map to point ranges");
    check(range_near(p.car_offset_x, -50.f, -50.f) &&
              range_near(p.car_offset_y, 200.f, 200.f) &&
              range_near(p.car_boost, 55.f, 55.f),
          "slow ball car overrides map to point ranges");
    check(range_near(p.defender_range_x, -300.f, -300.f) &&
              range_near(p.defender_range_y, 1200.f, 1200.f) &&
              range_near(p.defender_boost, 65.f, 65.f),
          "slow ball defender overrides map to point ranges");
  }
  ResetScenario bad_slow = slow;
  bad_slow.params[kResetParamSlowBallDefenderRangeX] = 2000.f;
  slow_spec.scenarios[0] = bad_slow;
  expect_error(lower_reset_spec(slow_spec), SpecErrorCode::kInvalidResetKind,
               "slow ball defender x rejects out of range override");
  bad_slow = slow;
  bad_slow.params[11] = 1.f;
  slow_spec.scenarios[0] = bad_slow;
  expect_error(lower_reset_spec(slow_spec), SpecErrorCode::kInvalidResetKind,
               "slow ball rejects unmapped nonzero trailing param");

  ResetSpec corner_spec;
  ResetScenario corner =
      make_reset_scenario("corner", ResetKind::kCorner, 1.f);
  corner.params[kResetParamCornerModeProbability] = 0.65f;
  corner.params[kResetParamCornerSignProbability] = 0.35f;
  corner.params[kResetParamCornerAltBallPosX] = 3000.f;
  corner.params[kResetParamCornerAltBallPosY] = 3600.f;
  corner.params[kResetParamCornerAltBallPosZ] = 400.f;
  corner.params[kResetParamCornerAltBallVelX] = 200.f;
  corner.params[kResetParamCornerAltBallVelY] = 300.f;
  corner.params[kResetParamCornerAltBallVelZ] = 100.f;
  corner.params[kResetParamCornerBallPosX] = -1500.f;
  corner.params[kResetParamCornerBallPosY] = 1800.f;
  corner.params[kResetParamCornerBallPosZ] = 350.f;
  corner.params[kResetParamCornerBallVelX] = 180.f;
  corner.params[kResetParamCornerBallVelY] = -190.f;
  corner.params[kResetParamCornerBallVelZ] = 140.f;
  corner.params[kResetParamCornerCarOffsetX] = 80.f;
  corner.params[kResetParamCornerCarBoost] = 45.f;
  corner_spec.scenarios.push_back(corner);
  auto corner_lower = lower_reset_spec(corner_spec);
  check(corner_lower.has_value(), "corner trailing params lower");
  if (corner_lower) {
    const reset::ResetScenarioParams& p = corner_lower->config.scenarios[0];
    check(near_f(p.mode_probability, 0.65f) &&
              near_f(p.sign_probability, 0.35f) &&
              near_f(p.aux_sign_probability, 0.5f),
          "corner legacy probabilities unchanged");
    check(range_near(p.alt_ball_pos_x, 3000.f, 3000.f) &&
              range_near(p.alt_ball_pos_y, 3600.f, 3600.f) &&
              range_near(p.alt_ball_pos_z, 400.f, 400.f) &&
              range_near(p.alt_ball_vel_x, 200.f, 200.f) &&
              range_near(p.alt_ball_vel_y, 300.f, 300.f) &&
              range_near(p.alt_ball_vel_z, 100.f, 100.f),
          "corner alt overrides map to point ranges");
    check(range_near(p.ball_pos_x, -1500.f, -1500.f) &&
              range_near(p.ball_pos_y, 1800.f, 1800.f) &&
              range_near(p.ball_pos_z, 350.f, 350.f) &&
              range_near(p.ball_vel_x, 180.f, 180.f) &&
              range_near(p.ball_vel_y, -190.f, -190.f) &&
              range_near(p.ball_vel_z, 140.f, 140.f),
          "corner base ball overrides map to point ranges");
    check(range_near(p.car_offset_x, 80.f, 80.f) &&
              range_near(p.car_boost, 45.f, 45.f) &&
              range_near(p.car_offset_y, 300.f, 1100.f) &&
              range_near(p.car_speed, 100.f, 500.f),
          "corner car overrides map and unmapped car ranges stay default");
  }
  ResetScenario bad_corner = corner;
  bad_corner.params[kResetParamCornerAltBallPosX] = -1.f;
  corner_spec.scenarios[0] = bad_corner;
  expect_error(lower_reset_spec(corner_spec), SpecErrorCode::kInvalidResetKind,
               "corner magnitude override rejects negative value");
  ResetSpec kickoff_extra;
  ResetScenario kickoff =
      make_reset_scenario("kickoff", ResetKind::kKickoff, 1.f);
  kickoff.params[0] = 1.f;
  kickoff_extra.scenarios.push_back(kickoff);
  expect_error(lower_reset_spec(kickoff_extra),
               SpecErrorCode::kInvalidResetKind,
               "kickoff still rejects nonzero parameters");
}

void fill_random_state(env::RlStateSoa& state, int32_t index, Rng& rng) {
  env::RlStateSoaView view = env::rl_state_view(state, index);
  for (int32_t p = 0; p < 2; ++p) {
    view.set_prev_boost(p, rng.range(-50.f, 150.f));
    view.set_prev_flip(p, rng.below(2u) != 0u);
    for (int32_t lag = 0; lag < 4; ++lag) {
      for (int32_t c = 0; c < 8; ++c) {
        view.set_prev_action(p, lag, c, rng.range(-2.f, 2.f));
      }
    }
    for (int32_t k = 0; k < 16; ++k) {
      view.set_general_history(p, k, rng.range(-5000.f, 5000.f));
    }
  }
  view.set_rng_state(rng.next());
  view.set_episode_count(rng.below(1000u));
  view.set_steps_since_touch(static_cast<int32_t>(rng.below(400u)));
  view.set_episode_steps(static_cast<int32_t>(rng.below(2000u)));
}

void fill_random_arena_and_accum(env::Arena1v1& a, StepAccum& acc, Rng& rng) {
  a = env::Arena1v1{};
  a.ball.pos = {rng.range(-100.f, 100.f), rng.range(-100.f, 100.f),
                rng.range(1.f, 40.f)};
  a.ball.vel = {rng.range(-50.f, 50.f), rng.range(-50.f, 50.f),
                rng.range(-50.f, 50.f)};
  for (int32_t k = 0; k < 2; ++k) {
    a.cars[k].pos = {rng.range(-80.f, 80.f), rng.range(-80.f, 80.f),
                     rng.range(0.3f, 10.f)};
    a.cars[k].vel = {rng.range(-30.f, 30.f), rng.range(-30.f, 30.f),
                     rng.range(-10.f, 10.f)};
    a.cars[k].boost = rng.range(0.f, 100.f);
    a.cars[k].is_flipping = rng.below(2u) != 0u;
    a.pickup[k] = static_cast<int32_t>(rng.below(8u));
    a.touch[k] = static_cast<int32_t>(rng.below(20u));
    a.bump[k] = static_cast<int32_t>(rng.below(10u));
    a.demo[k] = static_cast<int32_t>(rng.below(5u));
  }
  a.goal = static_cast<int32_t>(rng.below(3u)) - 1;
  acc = StepAccum{};
  acc.goal = static_cast<int32_t>(rng.below(3u)) - 1;
  acc.goal_tick =
      rng.below(2u) != 0u ? static_cast<int32_t>(rng.below(5000u)) : -1;
  acc.ticks_run = static_cast<int32_t>(rng.below(9u));
  for (int32_t k = 0; k < 2; ++k) {
    acc.touch_max_ball_z[k] = rng.range(0.f, 2000.f);
    acc.touch_ball_pos[k] = {rng.range(-4000.f, 4000.f),
                             rng.range(-4000.f, 4000.f),
                             rng.range(0.f, 2000.f)};
    acc.touch_ball_vel[k] = {rng.range(-3000.f, 3000.f),
                             rng.range(-3000.f, 3000.f),
                             rng.range(-3000.f, 3000.f)};
    acc.pickup_amount[k] = rng.range(0.f, 80.f);
    acc.touch_count[k] = static_cast<int32_t>(rng.below(5u));
    acc.bump_count[k] = static_cast<int32_t>(rng.below(4u));
    acc.demo_count[k] = static_cast<int32_t>(rng.below(3u));
  }
}

void check_snapshot_matches(const env::Arena1v1& a, const StepAccum& acc,
                            const env::RlStateSoa* state, int32_t arena,
                            int32_t ep, int32_t sst,
                            const reward::RewardSnapshot& snap,
                            const char* what) {
  const Vec3 bp = a.ball.pos * kBtToUu;
  const Vec3 bv = a.ball.vel * kBtToUu;
  for (int32_t axis = 0; axis < 3; ++axis) {
    near(snap.ball.pos[axis], axis == 0 ? bp.x : (axis == 1 ? bp.y : bp.z), 0.f,
         "snapshot ball pos");
    near(snap.ball.vel[axis], axis == 0 ? bv.x : (axis == 1 ? bv.y : bv.z), 0.f,
         "snapshot ball vel");
  }
  for (int32_t k = 0; k < 2; ++k) {
    const Vec3 cp = a.cars[k].pos * kBtToUu;
    const Vec3 cv = a.cars[k].vel * kBtToUu;
    near(snap.cars[k].pos[0], cp.x, 0.f, "snapshot car pos x");
    near(snap.cars[k].pos[1], cp.y, 0.f, "snapshot car pos y");
    near(snap.cars[k].pos[2], cp.z, 0.f, "snapshot car pos z");
    near(snap.cars[k].vel[0], cv.x, 0.f, "snapshot car vel x");
    near(snap.cars[k].vel[1], cv.y, 0.f, "snapshot car vel y");
    near(snap.cars[k].vel[2], cv.z, 0.f, "snapshot car vel z");
    near(snap.cars[k].boost, a.cars[k].boost, 0.f, "snapshot boost");
    check(snap.cars[k].is_flipping == (a.cars[k].is_flipping ? 1u : 0u),
          "snapshot is_flipping");
    const int32_t goal_sign = acc.goal != 0 ? acc.goal : a.goal;
    near(snap.events.goal, static_cast<float>(goal_sign), 0.f,
         "snapshot goal sign");
    check(snap.events.goal_tick ==
              (acc.goal_tick >= 0 ? static_cast<uint32_t>(acc.goal_tick) : 0u),
          "snapshot goal_tick");
    check(snap.events.touch[k] == static_cast<uint32_t>(acc.touch_count[k]),
          "snapshot touch count");
    check(snap.events.bump[k] == static_cast<uint32_t>(acc.bump_count[k]),
          "snapshot bump count");
    check(snap.events.demo[k] == static_cast<uint32_t>(acc.demo_count[k]),
          "snapshot demo count");
    check(snap.events.pickup[k] == static_cast<uint32_t>(a.pickup[k]),
          "snapshot pickup count");
    near(snap.events.touch_max_ball_z[k], acc.touch_max_ball_z[k], 0.f,
         "snapshot touch max z");
    near(snap.events.touch_ball_pos[k][0], acc.touch_ball_pos[k].x, 0.f,
         "snapshot touch pos x");
    near(snap.events.touch_ball_pos[k][1], acc.touch_ball_pos[k].y, 0.f,
         "snapshot touch pos y");
    near(snap.events.touch_ball_pos[k][2], acc.touch_ball_pos[k].z, 0.f,
         "snapshot touch pos z");
    near(snap.events.touch_ball_vel[k][0], acc.touch_ball_vel[k].x, 0.f,
         "snapshot touch vel x");
    near(snap.events.touch_ball_vel[k][1], acc.touch_ball_vel[k].y, 0.f,
         "snapshot touch vel y");
    near(snap.events.touch_ball_vel[k][2], acc.touch_ball_vel[k].z, 0.f,
         "snapshot touch vel z");
  }
  uint32_t mask = 0u;
  if (acc.touch_count[0] > 0) mask |= 1u;
  if (acc.touch_count[1] > 0) mask |= 2u;
  check(snap.events.touch_state_mask == mask, "snapshot touch state mask");
  check(snap.events.bump_count ==
            static_cast<uint32_t>(acc.bump_count[0] + acc.bump_count[1]),
        "snapshot total bump count");
  check(snap.events.demo_count ==
            static_cast<uint32_t>(acc.demo_count[0] + acc.demo_count[1]),
        "snapshot total demo count");
  near(snap.events.pickup_amount, acc.pickup_amount[0] + acc.pickup_amount[1],
       0.f, "snapshot pickup amount");
  reward::RlHistory expected{};
  reward::rl_zero_history(expected);
  expected.episode_steps = static_cast<uint32_t>(ep);
  expected.steps_since_touch = static_cast<uint32_t>(sst);
  if (state != nullptr && state->words != nullptr && arena >= 0 &&
      arena < state->capacity) {
    const env::RlStateSoaView view = env::rl_state_view(*state, arena);
    for (int32_t p = 0; p < 2; ++p) {
      expected.prev_boost[p] = view.prev_boost(p);
      expected.prev_flip[p] = view.prev_flip(p) ? 1u : 0u;
      for (int32_t c = 0; c < 8; ++c) {
        expected.prev_actions[p][c] = view.prev_action(p, 0, c);
      }
      for (int32_t axis = 0; axis < 3; ++axis) {
        expected.prev_car_pos[p][axis] = view.general_history(p, axis);
        expected.prev_car_vel[p][axis] = view.general_history(p, 3 + axis);
      }
    }
    for (int32_t axis = 0; axis < 3; ++axis) {
      expected.prev_ball_pos[axis] = view.general_history(0, 6 + axis);
      expected.prev_ball_vel[axis] = view.general_history(0, 9 + axis);
    }
  }
  check(std::memcmp(&snap.history, &expected, sizeof(expected)) == 0, what);
}

void test_snapshot_builder_randomized() {
  Rng rng{0x12345678u};
  const int32_t capacity = 4;
  for (int32_t i = 0; i < 64; ++i) {
    env::Arena1v1 a;
    StepAccum acc;
    fill_random_arena_and_accum(a, acc, rng);
    std::vector<uint32_t> words(static_cast<size_t>(env::soa::kRlStateWords) *
                                    static_cast<size_t>(capacity),
                                0xA5A5A5A5u);
    env::RlStateSoa state{words.data(), capacity};
    const int32_t arena = static_cast<int32_t>(rng.below(4u));
    fill_random_state(state, arena, rng);
    const int32_t ep = static_cast<int32_t>(rng.below(5000u));
    const int32_t sst = static_cast<int32_t>(rng.below(1000u));
    const reward::RewardSnapshot snap =
        build_reward_snapshot(a, acc, &state, arena, ep, sst);
    check_snapshot_matches(a, acc, &state, arena, ep, sst, snap,
                           "random snapshot history from state with explicit "
                           "counters");
    const reward::RewardSnapshot from_state =
        build_reward_snapshot(a, acc, &state, arena);
    const env::RlStateSoaView view = env::rl_state_view(state, arena);
    const reward::RewardSnapshot expected_state_counters =
        build_reward_snapshot(a, acc, &state, arena, view.episode_steps(),
                              view.steps_since_touch());
    check(std::memcmp(&from_state, &expected_state_counters,
                      sizeof(from_state)) == 0,
          "four arg snapshot reads dedicated state counters");
    const reward::RewardSnapshot no_state =
        build_reward_snapshot(a, acc, nullptr, arena, ep, sst);
    check_snapshot_matches(a, acc, nullptr, arena, ep, sst, no_state,
                           "null state snapshot history zero");
    const reward::RewardSnapshot bad_arena =
        build_reward_snapshot(a, acc, &state, capacity, ep, sst);
    check_snapshot_matches(a, acc, nullptr, arena, ep, sst, bad_arena,
                           "out of range state snapshot zero");
  }
  env::Arena1v1 a;
  StepAccum acc;
  fill_random_arena_and_accum(a, acc, rng);
  a.goal = 0;
  acc.goal = 1;
  acc.goal_tick = 12345;
  const reward::RewardSnapshot snap =
      build_reward_snapshot(a, acc, nullptr, 0, 7, 9);
  near(snap.events.goal, 1.f, 0.f, "acc goal overrides arena goal");
  check(snap.events.goal_tick == 12345u, "acc goal tick copied");
}

void test_history_store_roundtrip() {
  Rng rng{0xCAFEBABEu};
  const int32_t capacity = 3;
  std::vector<uint32_t> words(static_cast<size_t>(env::soa::kRlStateWords) *
                                  static_cast<size_t>(capacity),
                              0xDEADBEEFu);
  env::RlStateSoa state{words.data(), capacity};
  for (int32_t arena = 0; arena < capacity; ++arena) {
    fill_random_state(state, arena, rng);
    reward::RlHistory hist{};
    for (int32_t p = 0; p < 2; ++p) {
      hist.prev_boost[p] = rng.range(-20.f, 120.f);
      hist.prev_flip[p] = rng.below(2u);
      for (int32_t c = 0; c < 8; ++c) {
        hist.prev_actions[p][c] = rng.range(-1.f, 1.f);
      }
      for (int32_t axis = 0; axis < 3; ++axis) {
        hist.prev_car_pos[p][axis] = rng.range(-4000.f, 4000.f);
        hist.prev_car_vel[p][axis] = rng.range(-3000.f, 3000.f);
      }
    }
    for (int32_t axis = 0; axis < 3; ++axis) {
      hist.prev_ball_pos[axis] = rng.range(-4000.f, 4000.f);
      hist.prev_ball_vel[axis] = rng.range(-3000.f, 3000.f);
    }
    hist.steps_since_touch = rng.below(500u);
    hist.episode_steps = rng.below(1500u);
    store_reward_history(state, arena, hist);
    const env::RlStateSoaView view = env::rl_state_view(state, arena);
    for (int32_t p = 0; p < 2; ++p) {
      near(view.prev_boost(p), hist.prev_boost[p], 0.f, "store prev boost");
      check(view.prev_flip(p) == (hist.prev_flip[p] != 0u), "store prev flip");
      for (int32_t c = 0; c < 8; ++c) {
        near(view.prev_action(p, 0, c), hist.prev_actions[p][c], 0.f,
             "store prev action lag zero");
        for (int32_t lag = 1; lag < 4; ++lag) {
          near(view.prev_action(p, lag, c), 0.f, 0.f,
               "store clears unused action lag");
        }
      }
      for (int32_t axis = 0; axis < 3; ++axis) {
        near(view.general_history(p, axis), hist.prev_car_pos[p][axis], 0.f,
             "store general car pos");
        near(view.general_history(p, 3 + axis), hist.prev_car_vel[p][axis], 0.f,
             "store general car vel");
        near(view.general_history(p, 6 + axis), hist.prev_ball_pos[axis], 0.f,
             "store general ball pos");
        near(view.general_history(p, 9 + axis), hist.prev_ball_vel[axis], 0.f,
             "store general ball vel");
      }
      for (int32_t k = 12; k < 16; ++k) {
        near(view.general_history(p, k), 0.f, 0.f,
             "store clears reserved general history");
      }
    }
    check(view.steps_since_touch() ==
              static_cast<int32_t>(hist.steps_since_touch),
          "store dedicated steps since touch");
    check(view.episode_steps() == static_cast<int32_t>(hist.episode_steps),
          "store dedicated episode steps");
    const reward::RlHistory loaded = load_reward_history(
        state, arena, static_cast<int32_t>(hist.episode_steps),
        static_cast<int32_t>(hist.steps_since_touch));
    check(std::memcmp(&loaded, &hist, sizeof(hist)) == 0,
          "history store load roundtrip");
    env::Arena1v1 a;
    StepAccum acc;
    fill_random_arena_and_accum(a, acc, rng);
    const reward::RewardSnapshot snap = build_reward_snapshot(
        a, acc, &state, arena, static_cast<int32_t>(hist.episode_steps),
        static_cast<int32_t>(hist.steps_since_touch));
    check(std::memcmp(&snap.history, &hist, sizeof(hist)) == 0,
          "stored history appears in built snapshot");
  }
  env::RlStateSoa null_state{};
  store_reward_history(null_state, 0, reward::RlHistory{});
  env::RlStateSoa invalid{words.data(), capacity};
  store_reward_history(invalid, -1, reward::RlHistory{});
  store_reward_history(invalid, capacity, reward::RlHistory{});
  const reward::RlHistory zero_loaded =
      load_reward_history(invalid, capacity, 4, 5);
  check(zero_loaded.episode_steps == 4u && zero_loaded.steps_since_touch == 5u,
        "invalid store guards and load counters");
}

void test_initialize_history_from_state() {
  Rng rng{0x0BADC0DEu};
  const int32_t capacity = 2;
  std::vector<uint32_t> words(static_cast<size_t>(env::soa::kRlStateWords) *
                                  static_cast<size_t>(capacity),
                              0x5A5A5A5Au);
  env::RlStateSoa state{words.data(), capacity};
  fill_random_state(state, 1, rng);
  env::Arena1v1 a;
  a.ball.pos = {12.5f, -30.f, 2.f};
  a.ball.vel = {-4.f, 8.f, 1.5f};
  for (int32_t k = 0; k < 2; ++k) {
    a.cars[k].pos = {10.f + static_cast<float>(k), -20.f, 0.5f};
    a.cars[k].vel = {3.f, -6.f, 0.25f};
    a.cars[k].boost = 33.f + static_cast<float>(k) * 11.f;
    a.cars[k].is_flipping = k == 0;
  }
  initialize_history_from_state(state, 1, a);
  const env::RlStateSoaView view = env::rl_state_view(state, 1);
  for (int32_t p = 0; p < 2; ++p) {
    near(view.prev_boost(p), a.cars[p].boost, 0.f,
         "initial arena history boost");
    check(view.prev_flip(p) == a.cars[p].is_flipping,
          "initial arena history flip");
    const Vec3 cp = a.cars[p].pos * kBtToUu;
    const Vec3 cv = a.cars[p].vel * kBtToUu;
    const Vec3 bp = a.ball.pos * kBtToUu;
    const Vec3 bv = a.ball.vel * kBtToUu;
    near(view.general_history(p, 0), cp.x, 0.f, "initial arena car pos x");
    near(view.general_history(p, 1), cp.y, 0.f, "initial arena car pos y");
    near(view.general_history(p, 2), cp.z, 0.f, "initial arena car pos z");
    near(view.general_history(p, 3), cv.x, 0.f, "initial arena car vel x");
    near(view.general_history(p, 4), cv.y, 0.f, "initial arena car vel y");
    near(view.general_history(p, 5), cv.z, 0.f, "initial arena car vel z");
    near(view.general_history(p, 6), bp.x, 0.f, "initial arena ball pos x");
    near(view.general_history(p, 7), bp.y, 0.f, "initial arena ball pos y");
    near(view.general_history(p, 8), bp.z, 0.f, "initial arena ball pos z");
    near(view.general_history(p, 9), bv.x, 0.f, "initial arena ball vel x");
    near(view.general_history(p, 10), bv.y, 0.f, "initial arena ball vel y");
    near(view.general_history(p, 11), bv.z, 0.f, "initial arena ball vel z");
    for (int32_t lag = 0; lag < 4; ++lag) {
      for (int32_t c = 0; c < 8; ++c) {
        near(view.prev_action(p, lag, c), 0.f, 0.f,
             "initial arena clears actions");
      }
    }
  }
  check(view.steps_since_touch() == 0 && view.episode_steps() == 0,
        "initial arena clears history counters");
  reward::RewardSnapshot snap{};
  snap.ball.pos[0] = 100.f;
  snap.ball.pos[1] = 200.f;
  snap.ball.pos[2] = 300.f;
  snap.ball.vel[0] = -1.f;
  snap.ball.vel[1] = -2.f;
  snap.ball.vel[2] = -3.f;
  for (int32_t p = 0; p < 2; ++p) {
    snap.cars[p].pos[0] = 10.f + static_cast<float>(p);
    snap.cars[p].pos[1] = 20.f;
    snap.cars[p].pos[2] = 30.f;
    snap.cars[p].vel[0] = 4.f;
    snap.cars[p].vel[1] = 5.f;
    snap.cars[p].vel[2] = 6.f;
    snap.cars[p].boost = 50.f + static_cast<float>(p);
    snap.cars[p].is_flipping = 1u;
    snap.history.prev_actions[p][0] = 9.f;
  }
  snap.history.steps_since_touch = 77u;
  snap.history.episode_steps = 99u;
  initialize_history_from_state(state, 1, snap);
  const env::RlStateSoaView view2 = env::rl_state_view(state, 1);
  for (int32_t p = 0; p < 2; ++p) {
    near(view2.prev_boost(p), snap.cars[p].boost, 0.f,
         "initial snapshot boost");
    check(view2.prev_flip(p), "initial snapshot flip");
    near(view2.general_history(p, 0), snap.cars[p].pos[0], 0.f,
         "initial snapshot car pos");
    near(view2.general_history(p, 3), snap.cars[p].vel[0], 0.f,
         "initial snapshot car vel");
    near(view2.general_history(p, 6), snap.ball.pos[0], 0.f,
         "initial snapshot ball pos");
    near(view2.general_history(p, 9), snap.ball.vel[0], 0.f,
         "initial snapshot ball vel");
    near(view2.prev_action(p, 0, 0), 0.f, 0.f,
         "initial snapshot clears actions");
  }
  check(view2.steps_since_touch() == 0 && view2.episode_steps() == 0,
        "initial snapshot clears counters");
}

}

int main() {
  test_nexto_reward_lowering_and_parity();
  test_targets_and_simple_terms();
  test_velocity_touch_pickup_burn_zone_whiff();
  test_event_delta_distance_action();
  test_extended_modifier_lowering();
  test_extended_pickup_conditions();
  test_public_extension_flags();
  test_dense_example_lowers();
  test_stepper_reward_mapping();
  test_default_reset_lowering();
  test_curriculum_and_custom_reset_lowering();
  test_reset_optional_param_mapping();
  test_snapshot_builder_randomized();
  test_history_store_roundtrip();
  test_initialize_history_from_state();
  std::printf("rl_reward_lower tests: %d checks, %d failures\n", g_checks,
              g_failures);
  return g_failures == 0 ? 0 : 1;
}
