#pragma once

#include <cmath>
#include <cstdint>

#include "rsc/hd.h"

namespace rsc::reward {

constexpr uint32_t kMaxRewardTerms = 24;
constexpr uint32_t kRewardPlayers = 2;
constexpr uint32_t kRewardActionDims = 8;

struct RlBallObs {
  float pos[3];
  float vel[3];
};

struct RlCarObs {
  float pos[3];
  float vel[3];
  float boost;
  uint32_t is_flipping;
};

struct RlEvents {
  float goal;
  float touch_max_ball_z[2];
  float touch_ball_pos[2][3];
  float touch_ball_vel[2][3];
  uint32_t touch[2];
  uint32_t bump[2];
  uint32_t demo[2];
  uint32_t pickup[2];
  uint32_t touch_state_mask;
  uint32_t goal_tick;
  uint32_t bump_count;
  uint32_t demo_count;
  float pickup_amount;
};

struct RlHistory {
  float prev_boost[2];
  float prev_car_pos[2][3];
  float prev_car_vel[2][3];
  float prev_ball_pos[3];
  float prev_ball_vel[3];
  float prev_actions[2][8];
  uint32_t prev_flip[2];
  uint32_t steps_since_touch;
  uint32_t episode_steps;
};

struct RewardSnapshot {
  RlBallObs ball;
  RlCarObs cars[2];
  RlEvents events;
  RlHistory history;
};

enum RewardKind : uint32_t {
  kRewardGoalEvent = 0,
  kRewardBallVelocityToGoal = 1,
  kRewardTouchEvent = 2,
  kRewardBoostPickup = 3,
  kRewardBoostBurnPenalty = 4,
  kRewardZonePosition = 5,
  kRewardSlowBallWhiff = 6,
  kRewardEventCount = 7,
  kRewardEventFlag = 8,
  kRewardStateDelta = 9,
  kRewardDistanceCondition = 10,
  kRewardActionCost = 11,
  kRewardConstant = 12,
  kRewardPlayerToBall = 13,
  kRewardKindCount = 14,
};

enum RewardFlagBits : uint32_t {
  kRewardTargetBlue = 1u << 0,
  kRewardTargetOrange = 1u << 1,
  kRewardZeroSum = 1u << 2,
  kRewardTeamOrient = 1u << 3,
  kRewardInvertCondition = 1u << 4,
  kRewardTouchSnapshot = 1u << 5,
  kRewardTouchAerial = 1u << 6,
  kRewardTouchBackboard = 1u << 7,
  kRewardConditionSourceShift = 8,
  kRewardConditionSourceMask = 7u << kRewardConditionSourceShift,
  kRewardSlowWhiffFullSpeed = 1u << 11,
  kRewardActionAbsolute = 1u << 12,
  kRewardConditionFlagShift = 13,
  kRewardConditionFlagMask = 3u << kRewardConditionFlagShift,
};

constexpr uint32_t kRewardTargetBoth = kRewardTargetBlue | kRewardTargetOrange;
constexpr uint32_t kRewardTargetFlags = kRewardTargetBoth | kRewardZeroSum;

enum RewardConditionSource : uint32_t {
  kRewardConditionAlways = 0,
  kRewardConditionBallPos = 1,
  kRewardConditionCarPos = 2,
  kRewardConditionRelativePos = 3,
  kRewardConditionBallVel = 4,
  kRewardConditionCarVel = 5,
  kRewardConditionRelativeVel = 6,
  kRewardConditionBoost = 7,
};

enum RewardComparator : uint32_t {
  kRewardCompareLess = 0,
  kRewardCompareLessEqual = 1,
  kRewardCompareGreater = 2,
  kRewardCompareGreaterEqual = 3,
};

enum RewardConditionFlag : uint32_t {
  kRewardConditionFlagNone = 0,
  kRewardConditionFlagCarFlipping = 1,
  kRewardConditionFlagTouch = 2,
};

constexpr uint32_t kRewardConditionSpeedAxis = 3u;

enum RewardEventSelector : uint32_t {
  kRewardEventTouch = 0,
  kRewardEventBump = 1,
  kRewardEventDemo = 2,
  kRewardEventPickup = 3,
  kRewardEventBumpCount = 4,
  kRewardEventDemoCount = 5,
  kRewardEventPickupAmount = 6,
};

enum RewardStateSelector : uint32_t {
  kRewardStateCarPos = 0,
  kRewardStateCarVel = 1,
  kRewardStateCarBoost = 2,
  kRewardStateBallPos = 3,
  kRewardStateBallVel = 4,
};

enum RewardDistanceSelector : uint32_t {
  kRewardDistanceCarBall = 0,
  kRewardDistanceCarCar = 1,
  kRewardDistanceOtherBall = 2,
};

constexpr uint32_t kRewardConfigTermInvalid = 1u << 31;

constexpr uint32_t kBallVelAxisParam = 0;
constexpr uint32_t kBallVelScaleParam = 1;
constexpr uint32_t kBallVelSignParam = 2;
constexpr uint32_t kTouchBaseParam = 0;
constexpr uint32_t kTouchHeightThresholdParam = 1;
constexpr uint32_t kTouchHeightScaleParam = 2;
constexpr uint32_t kTouchHeightCapParam = 3;
constexpr uint32_t kTouchDirectionScaleParam = 4;
constexpr uint32_t kTouchModifierWeightParam = 5;
constexpr uint32_t kTouchBackboardPositionThresholdParam = 6;
constexpr uint32_t kTouchBackboardVelocityThresholdParam = 7;
constexpr uint32_t kPickupScaleParam = 0;
constexpr uint32_t kPickupConditionAxisParam = 4;
constexpr uint32_t kPickupConditionThresholdParam = 5;
constexpr uint32_t kBurnDistanceThresholdParam = 0;
constexpr uint32_t kBurnAxisParam = 1;
constexpr uint32_t kZoneBallAxisParam = 0;
constexpr uint32_t kZoneBallThresholdParam = 1;
constexpr uint32_t kZoneBallComparatorParam = 2;
constexpr uint32_t kZoneRelativeAxisParam = 3;
constexpr uint32_t kZoneRelativeThresholdParam = 4;
constexpr uint32_t kZoneRelativeComparatorParam = 5;
constexpr uint32_t kWhiffSpeedThresholdParam = 0;
constexpr uint32_t kWhiffHeightThresholdParam = 1;
constexpr uint32_t kWhiffOtherDistanceThresholdParam = 2;
constexpr uint32_t kWhiffActorDistanceThresholdParam = 3;
constexpr uint32_t kEventSelectorParam = 0;
constexpr uint32_t kEventFlagThresholdParam = 1;
constexpr uint32_t kDeltaSelectorParam = 0;
constexpr uint32_t kDeltaAxisParam = 1;
constexpr uint32_t kDeltaScaleParam = 2;
constexpr uint32_t kDeltaDeadzoneParam = 3;
constexpr uint32_t kDistanceThresholdParam = 0;
constexpr uint32_t kDistanceComparatorParam = 1;
constexpr uint32_t kDistanceSelectorParam = 2;
constexpr uint32_t kActionComponentParam = 0;
constexpr uint32_t kActionDeadzoneParam = 1;
constexpr uint32_t kPlayerBallModeParam = 0;
constexpr uint32_t kPlayerBallScaleParam = 1;
constexpr uint32_t kPlayerBallVelocity = 0;
constexpr uint32_t kPlayerBallSpeed = 1;

struct RewardTerm {
  uint32_t kind;
  uint32_t flags;
  float weight;
  float p[8];
};

struct RewardConfig {
  RewardTerm terms[kMaxRewardTerms];
  uint32_t term_count;
  uint32_t timeout_steps;
  uint32_t max_episode_steps;
  uint32_t reserved;
};

struct RlRewardStepStatus {
  uint32_t terminated;
  uint32_t truncated;
  uint32_t truncated_by_touch;
  uint32_t truncated_by_steps;
  uint32_t steps_since_touch;
  uint32_t episode_steps;
};

RSC_HD inline float rl_abs(float v) { return v < 0.f ? -v : v; }

RSC_HD inline float rl_max(float a, float b) { return a > b ? a : b; }

RSC_HD inline float rl_team_sign(uint32_t player) {
  return player == 0u ? 1.f : -1.f;
}

RSC_HD inline float rl_team_axis_sign(uint32_t player, uint32_t axis) {
  return axis == 2u ? 1.f : rl_team_sign(player);
}

RSC_HD inline float rl_oriented_component(float value, uint32_t axis,
                                          uint32_t player, uint32_t flags) {
  if ((flags & kRewardTeamOrient) == 0u) return value;
  return value * rl_team_axis_sign(player, axis);
}

RSC_HD inline bool rl_param_uint(float value, uint32_t max_value,
                                 uint32_t& out) {
  if (!(value >= 0.f) || value > static_cast<float>(max_value)) return false;
  const uint32_t candidate = static_cast<uint32_t>(value);
  if (static_cast<float>(candidate) != value) return false;
  out = candidate;
  return true;
}

RSC_HD inline bool rl_valid_param_uint(float value, uint32_t max_value) {
  uint32_t ignored = 0u;
  return rl_param_uint(value, max_value, ignored);
}

RSC_HD inline bool rl_compare(float value, uint32_t cmp, float threshold) {
  if (cmp == kRewardCompareLess) return value < threshold;
  if (cmp == kRewardCompareLessEqual) return value <= threshold;
  if (cmp == kRewardCompareGreater) return value > threshold;
  if (cmp == kRewardCompareGreaterEqual) return value >= threshold;
  return false;
}

RSC_HD inline bool rl_flags_allowed(const RewardTerm& term, uint32_t allowed) {
  return (term.flags & ~allowed) == 0u;
}

RSC_HD inline bool rl_target_flags_valid(const RewardTerm& term) {
  return (term.flags & kRewardTargetBoth) != 0u;
}

RSC_HD inline bool rl_ball_velocity_valid(const RewardTerm& term) {
  if (!rl_flags_allowed(term, kRewardTargetFlags | kRewardTeamOrient)) {
    return false;
  }
  return rl_valid_param_uint(term.p[kBallVelAxisParam], 2u) &&
         term.p[kBallVelScaleParam] > 0.f;
}

RSC_HD inline bool rl_touch_term_valid(const RewardTerm& term) {
  const uint32_t allowed = kRewardTargetFlags | kRewardTeamOrient |
                           kRewardTouchSnapshot | kRewardTouchAerial |
                           kRewardTouchBackboard;
  if (!rl_flags_allowed(term, allowed)) return false;
  const bool aerial = (term.flags & kRewardTouchAerial) != 0u;
  const bool backboard = (term.flags & kRewardTouchBackboard) != 0u;
  if (!aerial && !backboard) return true;
  if (!(term.p[kTouchHeightScaleParam] > 0.f) ||
      !(term.p[kTouchHeightCapParam] >= 0.f)) {
    return false;
  }
  if (aerial && !(term.p[kTouchDirectionScaleParam] > 0.f)) return false;
  return true;
}

RSC_HD inline bool rl_pickup_condition_axis_valid(const RewardTerm& term,
                                                  uint32_t source) {
  if (source == kRewardConditionAlways || source == kRewardConditionBoost) {
    return true;
  }
  uint32_t axis = 0u;
  if (!rl_param_uint(term.p[kPickupConditionAxisParam],
                     kRewardConditionSpeedAxis, axis)) {
    return false;
  }
  if (axis <= 2u) return true;
  return source == kRewardConditionBallVel ||
         source == kRewardConditionCarVel ||
         source == kRewardConditionRelativeVel;
}

RSC_HD inline bool rl_pickup_term_valid(const RewardTerm& term) {
  const uint32_t allowed = kRewardTargetFlags | kRewardTeamOrient |
                           kRewardInvertCondition | kRewardConditionSourceMask |
                           kRewardConditionFlagMask;
  if (!rl_flags_allowed(term, allowed)) return false;
  if (!(term.p[kPickupScaleParam] > 0.f)) return false;
  const uint32_t source =
      (term.flags & kRewardConditionSourceMask) >> kRewardConditionSourceShift;
  const uint32_t flag =
      (term.flags & kRewardConditionFlagMask) >> kRewardConditionFlagShift;
  if (flag > kRewardConditionFlagTouch) return false;
  if (flag != kRewardConditionFlagNone && source != kRewardConditionAlways) {
    return false;
  }
  if ((term.flags & kRewardInvertCondition) != 0u &&
      source == kRewardConditionAlways &&
      flag == kRewardConditionFlagNone) {
    return false;
  }
  return rl_pickup_condition_axis_valid(term, source);
}

RSC_HD inline bool rl_burn_term_valid(const RewardTerm& term) {
  if (!rl_flags_allowed(term, kRewardTargetFlags | kRewardInvertCondition)) {
    return false;
  }
  return term.p[kBurnDistanceThresholdParam] >= 0.f &&
         rl_valid_param_uint(term.p[kBurnAxisParam], 2u);
}

RSC_HD inline bool rl_zone_term_valid(const RewardTerm& term) {
  const uint32_t allowed =
      kRewardTargetFlags | kRewardTeamOrient | kRewardInvertCondition;
  if (!rl_flags_allowed(term, allowed)) return false;
  return rl_valid_param_uint(term.p[kZoneBallAxisParam], 2u) &&
         rl_valid_param_uint(term.p[kZoneBallComparatorParam], 3u) &&
         rl_valid_param_uint(term.p[kZoneRelativeAxisParam], 2u) &&
         rl_valid_param_uint(term.p[kZoneRelativeComparatorParam], 3u);
}

RSC_HD inline bool rl_whiff_term_valid(const RewardTerm& term) {
  const uint32_t allowed =
      kRewardTargetFlags | kRewardInvertCondition | kRewardSlowWhiffFullSpeed;
  if (!rl_flags_allowed(term, allowed)) return false;
  return term.p[kWhiffSpeedThresholdParam] >= 0.f &&
         term.p[kWhiffHeightThresholdParam] >= 0.f &&
         term.p[kWhiffOtherDistanceThresholdParam] >= 0.f &&
         term.p[kWhiffActorDistanceThresholdParam] >= 0.f;
}

RSC_HD inline bool rl_event_count_valid(const RewardTerm& term) {
  if (!rl_flags_allowed(term, kRewardTargetFlags)) return false;
  return rl_valid_param_uint(term.p[kEventSelectorParam], 6u);
}

RSC_HD inline bool rl_event_flag_valid(const RewardTerm& term) {
  if (!rl_flags_allowed(term, kRewardTargetFlags | kRewardInvertCondition)) {
    return false;
  }
  return rl_valid_param_uint(term.p[kEventSelectorParam], 6u) &&
         term.p[kEventFlagThresholdParam] >= 0.f;
}

RSC_HD inline bool rl_delta_axis_valid(const RewardTerm& term,
                                       uint32_t selector) {
  if (selector == kRewardStateCarBoost) return true;
  return rl_valid_param_uint(term.p[kDeltaAxisParam], 2u);
}

RSC_HD inline bool rl_state_delta_valid(const RewardTerm& term) {
  if (!rl_flags_allowed(term, kRewardTargetFlags | kRewardTeamOrient)) {
    return false;
  }
  uint32_t selector = 0u;
  if (!rl_param_uint(term.p[kDeltaSelectorParam], 4u, selector)) return false;
  return term.p[kDeltaScaleParam] > 0.f && term.p[kDeltaDeadzoneParam] >= 0.f &&
         rl_delta_axis_valid(term, selector);
}

RSC_HD inline bool rl_distance_term_valid(const RewardTerm& term) {
  if (!rl_flags_allowed(term, kRewardTargetFlags | kRewardInvertCondition)) {
    return false;
  }
  return term.p[kDistanceThresholdParam] >= 0.f &&
         rl_valid_param_uint(term.p[kDistanceComparatorParam], 3u) &&
         rl_valid_param_uint(term.p[kDistanceSelectorParam], 2u);
}

RSC_HD inline bool rl_action_term_valid(const RewardTerm& term) {
  if (!rl_flags_allowed(term, kRewardTargetFlags | kRewardActionAbsolute)) {
    return false;
  }
  return rl_valid_param_uint(term.p[kActionComponentParam], 7u) &&
         term.p[kActionDeadzoneParam] >= 0.f;
}

RSC_HD inline bool rl_player_ball_term_valid(const RewardTerm& term) {
  if (!rl_flags_allowed(term, kRewardTargetFlags)) return false;
  return rl_valid_param_uint(term.p[kPlayerBallModeParam], 1u) &&
         term.p[kPlayerBallScaleParam] > 0.f;
}

RSC_HD inline bool reward_term_valid(const RewardTerm& term) {
  if (!rl_target_flags_valid(term)) return false;
  switch (term.kind) {
    case kRewardGoalEvent:
    case kRewardConstant:
      return rl_flags_allowed(term, kRewardTargetFlags);
    case kRewardBallVelocityToGoal:
      return rl_ball_velocity_valid(term);
    case kRewardTouchEvent:
      return rl_touch_term_valid(term);
    case kRewardBoostPickup:
      return rl_pickup_term_valid(term);
    case kRewardBoostBurnPenalty:
      return rl_burn_term_valid(term);
    case kRewardZonePosition:
      return rl_zone_term_valid(term);
    case kRewardSlowBallWhiff:
      return rl_whiff_term_valid(term);
    case kRewardEventCount:
      return rl_event_count_valid(term);
    case kRewardEventFlag:
      return rl_event_flag_valid(term);
    case kRewardStateDelta:
      return rl_state_delta_valid(term);
    case kRewardDistanceCondition:
      return rl_distance_term_valid(term);
    case kRewardActionCost:
      return rl_action_term_valid(term);
    case kRewardPlayerToBall:
      return rl_player_ball_term_valid(term);
    default:
      return false;
  }
}

RSC_HD inline uint32_t validate_reward_config(const RewardConfig& config) {
  if (config.term_count > kMaxRewardTerms) return kRewardConfigTermInvalid;
  uint32_t invalid = 0u;
  for (uint32_t i = 0u; i < config.term_count; ++i) {
    if (!reward_term_valid(config.terms[i])) invalid |= 1u << i;
  }
  return invalid;
}

RSC_HD inline float rl_eval_touch_player(const RewardTerm& term,
                                         const RewardSnapshot& snapshot,
                                         uint32_t player) {
  if (snapshot.events.touch[player] == 0u) return 0.f;
  float py = 0.f;
  float pz = 0.f;
  float vy = 0.f;
  float height = 0.f;
  if ((term.flags & kRewardTouchSnapshot) == 0u &&
      (snapshot.events.touch_state_mask & (1u << player)) != 0u) {
    py = snapshot.events.touch_ball_pos[player][1];
    pz = snapshot.events.touch_ball_pos[player][2];
    vy = snapshot.events.touch_ball_vel[player][1];
    height = rl_max(snapshot.events.touch_max_ball_z[player], pz);
  } else {
    py = snapshot.ball.pos[1];
    pz = snapshot.ball.pos[2];
    vy = snapshot.ball.vel[1];
    height = snapshot.ball.pos[2];
  }
  float r = term.p[kTouchBaseParam];
  const bool aerial = (term.flags & kRewardTouchAerial) != 0u;
  const bool backboard = (term.flags & kRewardTouchBackboard) != 0u;
  if (!aerial && !backboard) return r;
  if (!(height > term.p[kTouchHeightThresholdParam])) return r;
  float h = (height - term.p[kTouchHeightThresholdParam]) /
            term.p[kTouchHeightScaleParam];
  h = h > term.p[kTouchHeightCapParam] ? term.p[kTouchHeightCapParam] : h;
  const uint32_t y_axis = 1u;
  const float velocity_y =
      rl_oriented_component(vy, y_axis, player, term.flags);
  if (aerial) {
    float dir = velocity_y / term.p[kTouchDirectionScaleParam];
    dir = dir < 0.f ? 0.f : dir;
    r += term.p[kTouchModifierWeightParam] * (0.4f + h) * (0.5f + dir);
  }
  if (backboard) {
    const float position_y =
        rl_oriented_component(py, y_axis, player, term.flags);
    if (position_y < term.p[kTouchBackboardPositionThresholdParam] &&
        velocity_y > term.p[kTouchBackboardVelocityThresholdParam]) {
      r += term.p[kTouchModifierWeightParam] * (0.5f + h);
    }
  }
  return r;
}

RSC_HD inline float rl_condition_value(const RewardTerm& term,
                                       const RewardSnapshot& snapshot,
                                       uint32_t player) {
  const uint32_t source =
      (term.flags & kRewardConditionSourceMask) >> kRewardConditionSourceShift;
  if (source == kRewardConditionBoost) return snapshot.cars[player].boost;
  uint32_t axis = 0u;
  rl_param_uint(term.p[kPickupConditionAxisParam], kRewardConditionSpeedAxis,
                axis);
  if (axis == kRewardConditionSpeedAxis) {
    float vx = 0.f;
    float vy = 0.f;
    float vz = 0.f;
    if (source == kRewardConditionBallVel) {
      vx = snapshot.ball.vel[0];
      vy = snapshot.ball.vel[1];
      vz = snapshot.ball.vel[2];
    } else if (source == kRewardConditionCarVel) {
      vx = snapshot.cars[player].vel[0];
      vy = snapshot.cars[player].vel[1];
      vz = snapshot.cars[player].vel[2];
    } else if (source == kRewardConditionRelativeVel) {
      vx = snapshot.cars[player].vel[0] - snapshot.ball.vel[0];
      vy = snapshot.cars[player].vel[1] - snapshot.ball.vel[1];
      vz = snapshot.cars[player].vel[2] - snapshot.ball.vel[2];
    } else {
      return 0.f;
    }
    return std::sqrt(vx * vx + vy * vy + vz * vz);
  }
  float value = 0.f;
  if (source == kRewardConditionBallPos) {
    value = snapshot.ball.pos[axis];
  } else if (source == kRewardConditionCarPos) {
    value = snapshot.cars[player].pos[axis];
  } else if (source == kRewardConditionRelativePos) {
    value = snapshot.cars[player].pos[axis] - snapshot.ball.pos[axis];
  } else if (source == kRewardConditionBallVel) {
    value = snapshot.ball.vel[axis];
  } else if (source == kRewardConditionCarVel) {
    value = snapshot.cars[player].vel[axis];
  } else if (source == kRewardConditionRelativeVel) {
    value = snapshot.cars[player].vel[axis] - snapshot.ball.vel[axis];
  }
  return rl_oriented_component(value, axis, player, term.flags);
}

RSC_HD inline bool rl_optional_condition_met(const RewardTerm& term,
                                             const RewardSnapshot& snapshot,
                                             uint32_t player) {
  const uint32_t source =
      (term.flags & kRewardConditionSourceMask) >> kRewardConditionSourceShift;
  const uint32_t flag =
      (term.flags & kRewardConditionFlagMask) >> kRewardConditionFlagShift;
  if (flag != kRewardConditionFlagNone) {
    bool met = false;
    if (flag == kRewardConditionFlagCarFlipping) {
      met = snapshot.cars[player].is_flipping != 0u;
    } else if (flag == kRewardConditionFlagTouch) {
      met = snapshot.events.touch[player] != 0u;
    }
    if ((term.flags & kRewardInvertCondition) != 0u) met = !met;
    return met;
  }
  if (source == kRewardConditionAlways) return true;
  const float value = rl_condition_value(term, snapshot, player);
  const float threshold = term.p[kPickupConditionThresholdParam];
  if ((term.flags & kRewardInvertCondition) != 0u) return value < threshold;
  return value >= threshold;
}

RSC_HD inline float rl_boost_pickup_player(const RewardTerm& term,
                                           const RewardSnapshot& snapshot,
                                           uint32_t player) {
  const float delta =
      snapshot.cars[player].boost - snapshot.history.prev_boost[player];
  if (!(delta > 0.f)) return 0.f;
  if (!rl_optional_condition_met(term, snapshot, player)) return 0.f;
  return delta / term.p[kPickupScaleParam];
}

RSC_HD inline float rl_boost_burn_player(const RewardTerm& term,
                                         const RewardSnapshot& snapshot,
                                         uint32_t player) {
  const RlCarObs& car = snapshot.cars[player];
  uint32_t axis = 0u;
  rl_param_uint(term.p[kBurnAxisParam], 2u, axis);
  bool met = car.boost < snapshot.history.prev_boost[player];
  if (met) {
    const float distance = rl_abs(car.pos[axis] - snapshot.ball.pos[axis]);
    met = distance > term.p[kBurnDistanceThresholdParam];
  }
  if ((term.flags & kRewardInvertCondition) != 0u) met = !met;
  return met ? 1.f : 0.f;
}

RSC_HD inline float rl_zone_player(const RewardTerm& term,
                                   const RewardSnapshot& snapshot,
                                   uint32_t player) {
  uint32_t ball_axis = 0u;
  uint32_t ball_cmp = 0u;
  uint32_t rel_axis = 0u;
  uint32_t rel_cmp = 0u;
  rl_param_uint(term.p[kZoneBallAxisParam], 2u, ball_axis);
  rl_param_uint(term.p[kZoneBallComparatorParam], 3u, ball_cmp);
  rl_param_uint(term.p[kZoneRelativeAxisParam], 2u, rel_axis);
  rl_param_uint(term.p[kZoneRelativeComparatorParam], 3u, rel_cmp);
  const float ball_value = rl_oriented_component(snapshot.ball.pos[ball_axis],
                                                 ball_axis, player, term.flags);
  bool met = rl_compare(ball_value, ball_cmp, term.p[kZoneBallThresholdParam]);
  if (met) {
    const float relative =
        snapshot.cars[player].pos[rel_axis] - snapshot.ball.pos[rel_axis];
    const float value =
        rl_oriented_component(relative, rel_axis, player, term.flags);
    met = rl_compare(value, rel_cmp, term.p[kZoneRelativeThresholdParam]);
  }
  if ((term.flags & kRewardInvertCondition) != 0u) met = !met;
  return met ? 1.f : 0.f;
}

RSC_HD inline float rl_whiff_player(const RewardTerm& term,
                                    const RewardSnapshot& snapshot,
                                    uint32_t player) {
  const RlCarObs& actor = snapshot.cars[player];
  const RlCarObs& other = snapshot.cars[player ^ 1u];
  const float vx = snapshot.ball.vel[0];
  const float vy = snapshot.ball.vel[1];
  const float vz = snapshot.ball.vel[2];
  float speed_sq = vx * vx + vy * vy;
  if ((term.flags & kRewardSlowWhiffFullSpeed) != 0u) speed_sq += vz * vz;
  const float speed = std::sqrt(speed_sq);
  bool met = speed < term.p[kWhiffSpeedThresholdParam] &&
             snapshot.ball.pos[2] < term.p[kWhiffHeightThresholdParam];
  if (met) {
    met = actor.is_flipping != 0u && snapshot.history.prev_flip[player] == 0u &&
          snapshot.events.touch[player] == 0u;
  }
  if (met) {
    const float bdx = other.pos[0] - snapshot.ball.pos[0];
    const float bdy = other.pos[1] - snapshot.ball.pos[1];
    const float bdz = other.pos[2] - snapshot.ball.pos[2];
    const float near_limit = term.p[kWhiffOtherDistanceThresholdParam];
    met = bdx * bdx + bdy * bdy + bdz * bdz < near_limit * near_limit;
  }
  if (met) {
    const float adx = actor.pos[0] - snapshot.ball.pos[0];
    const float ady = actor.pos[1] - snapshot.ball.pos[1];
    const float adz = actor.pos[2] - snapshot.ball.pos[2];
    const float actor_limit = term.p[kWhiffActorDistanceThresholdParam];
    met = adx * adx + ady * ady + adz * adz < actor_limit * actor_limit;
  }
  if ((term.flags & kRewardInvertCondition) != 0u) met = !met;
  return met ? 1.f : 0.f;
}

RSC_HD inline float rl_event_value(const RewardSnapshot& snapshot,
                                   uint32_t selector, uint32_t player) {
  if (selector == kRewardEventTouch) {
    return static_cast<float>(snapshot.events.touch[player]);
  }
  if (selector == kRewardEventBump) {
    return static_cast<float>(snapshot.events.bump[player]);
  }
  if (selector == kRewardEventDemo) {
    return static_cast<float>(snapshot.events.demo[player]);
  }
  if (selector == kRewardEventPickup) {
    return static_cast<float>(snapshot.events.pickup[player]);
  }
  if (selector == kRewardEventBumpCount) {
    return static_cast<float>(snapshot.events.bump_count);
  }
  if (selector == kRewardEventDemoCount) {
    return static_cast<float>(snapshot.events.demo_count);
  }
  return snapshot.events.pickup_amount;
}

RSC_HD inline float rl_event_flag_value(float value, const RewardTerm& term) {
  const float threshold = term.p[kEventFlagThresholdParam];
  bool met = value >= threshold;
  if ((term.flags & kRewardInvertCondition) != 0u) met = value < threshold;
  return met ? 1.f : 0.f;
}

RSC_HD inline float rl_state_delta_player(const RewardTerm& term,
                                          const RewardSnapshot& snapshot,
                                          uint32_t player) {
  uint32_t selector = 0u;
  uint32_t axis = 0u;
  rl_param_uint(term.p[kDeltaSelectorParam], 4u, selector);
  if (selector != kRewardStateCarBoost) {
    rl_param_uint(term.p[kDeltaAxisParam], 2u, axis);
  }
  float delta = 0.f;
  if (selector == kRewardStateCarPos) {
    delta = snapshot.cars[player].pos[axis] -
            snapshot.history.prev_car_pos[player][axis];
  } else if (selector == kRewardStateCarVel) {
    delta = snapshot.cars[player].vel[axis] -
            snapshot.history.prev_car_vel[player][axis];
  } else if (selector == kRewardStateCarBoost) {
    delta = snapshot.cars[player].boost - snapshot.history.prev_boost[player];
  } else if (selector == kRewardStateBallPos) {
    delta = snapshot.ball.pos[axis] - snapshot.history.prev_ball_pos[axis];
  } else {
    delta = snapshot.ball.vel[axis] - snapshot.history.prev_ball_vel[axis];
  }
  if (rl_abs(delta) <= term.p[kDeltaDeadzoneParam]) return 0.f;
  if (selector == kRewardStateCarBoost) return delta / term.p[kDeltaScaleParam];
  return rl_oriented_component(delta, axis, player, term.flags) /
         term.p[kDeltaScaleParam];
}

RSC_HD inline float rl_distance_player(const RewardTerm& term,
                                       const RewardSnapshot& snapshot,
                                       uint32_t player) {
  uint32_t selector = 0u;
  uint32_t cmp = 0u;
  rl_param_uint(term.p[kDistanceSelectorParam], 2u, selector);
  rl_param_uint(term.p[kDistanceComparatorParam], 3u, cmp);
  const RlCarObs& actor = snapshot.cars[player];
  const RlCarObs& other = snapshot.cars[player ^ 1u];
  float ax = 0.f;
  float ay = 0.f;
  float az = 0.f;
  float bx = 0.f;
  float by = 0.f;
  float bz = 0.f;
  if (selector == kRewardDistanceCarBall) {
    ax = actor.pos[0];
    ay = actor.pos[1];
    az = actor.pos[2];
    bx = snapshot.ball.pos[0];
    by = snapshot.ball.pos[1];
    bz = snapshot.ball.pos[2];
  } else if (selector == kRewardDistanceCarCar) {
    ax = actor.pos[0];
    ay = actor.pos[1];
    az = actor.pos[2];
    bx = other.pos[0];
    by = other.pos[1];
    bz = other.pos[2];
  } else {
    ax = other.pos[0];
    ay = other.pos[1];
    az = other.pos[2];
    bx = snapshot.ball.pos[0];
    by = snapshot.ball.pos[1];
    bz = snapshot.ball.pos[2];
  }
  const float dx = ax - bx;
  const float dy = ay - by;
  const float dz = az - bz;
  const float distance = std::sqrt(dx * dx + dy * dy + dz * dz);
  bool met = rl_compare(distance, cmp, term.p[kDistanceThresholdParam]);
  if ((term.flags & kRewardInvertCondition) != 0u) met = !met;
  return met ? 1.f : 0.f;
}

RSC_HD inline float rl_action_player(const RewardTerm& term,
                                     const RewardSnapshot& snapshot,
                                     uint32_t player) {
  uint32_t component = 0u;
  rl_param_uint(term.p[kActionComponentParam], 7u, component);
  const float value = snapshot.history.prev_actions[player][component];
  if (rl_abs(value) <= term.p[kActionDeadzoneParam]) return 0.f;
  if ((term.flags & kRewardActionAbsolute) != 0u) return rl_abs(value);
  return value;
}

RSC_HD inline float rl_player_ball_player(const RewardTerm& term,
                                         const RewardSnapshot& snapshot,
                                         uint32_t player) {
  uint32_t mode = 0u;
  rl_param_uint(term.p[kPlayerBallModeParam], 1u, mode);
  const RlCarObs& car = snapshot.cars[player];
  float value = 0.f;
  if (mode == kPlayerBallSpeed) {
    value = std::sqrt(car.vel[0] * car.vel[0] + car.vel[1] * car.vel[1] +
                      car.vel[2] * car.vel[2]);
  } else {
    const float dx = snapshot.ball.pos[0] - car.pos[0];
    const float dy = snapshot.ball.pos[1] - car.pos[1];
    const float dz = snapshot.ball.pos[2] - car.pos[2];
    const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (dist > 1e-3f) {
      value = (car.vel[0] * dx + car.vel[1] * dy + car.vel[2] * dz) / dist;
    }
  }
  return value / term.p[kPlayerBallScaleParam];
}

RSC_HD inline void rl_eval_term(const RewardTerm& term,
                                const RewardSnapshot& snapshot, float raw[2]) {
  raw[0] = 0.f;
  raw[1] = 0.f;
  if (term.kind == kRewardGoalEvent) {
    raw[0] = snapshot.events.goal;
    raw[1] = -raw[0];
  } else if (term.kind == kRewardBallVelocityToGoal) {
    uint32_t axis = 0u;
    rl_param_uint(term.p[kBallVelAxisParam], 2u, axis);
    const float value = snapshot.ball.vel[axis] * term.p[kBallVelSignParam];
    raw[0] = rl_oriented_component(value, axis, 0u, term.flags) /
             term.p[kBallVelScaleParam];
    raw[1] = rl_oriented_component(value, axis, 1u, term.flags) /
             term.p[kBallVelScaleParam];
  } else if (term.kind == kRewardTouchEvent) {
    raw[0] = rl_eval_touch_player(term, snapshot, 0u);
    raw[1] = rl_eval_touch_player(term, snapshot, 1u);
  } else if (term.kind == kRewardBoostPickup) {
    raw[0] = rl_boost_pickup_player(term, snapshot, 0u);
    raw[1] = rl_boost_pickup_player(term, snapshot, 1u);
  } else if (term.kind == kRewardBoostBurnPenalty) {
    raw[0] = rl_boost_burn_player(term, snapshot, 0u);
    raw[1] = rl_boost_burn_player(term, snapshot, 1u);
  } else if (term.kind == kRewardZonePosition) {
    raw[0] = rl_zone_player(term, snapshot, 0u);
    raw[1] = rl_zone_player(term, snapshot, 1u);
  } else if (term.kind == kRewardSlowBallWhiff) {
    raw[0] = rl_whiff_player(term, snapshot, 0u);
    raw[1] = rl_whiff_player(term, snapshot, 1u);
  } else if (term.kind == kRewardEventCount || term.kind == kRewardEventFlag) {
    uint32_t selector = 0u;
    rl_param_uint(term.p[kEventSelectorParam], 6u, selector);
    const bool per_player = selector < kRewardEventBumpCount;
    if (term.kind == kRewardEventCount) {
      raw[0] = rl_event_value(snapshot, selector, 0u);
      raw[1] = per_player ? rl_event_value(snapshot, selector, 1u) : 0.f;
    } else if (per_player) {
      raw[0] =
          rl_event_flag_value(rl_event_value(snapshot, selector, 0u), term);
      raw[1] =
          rl_event_flag_value(rl_event_value(snapshot, selector, 1u), term);
    } else {
      raw[0] =
          rl_event_flag_value(rl_event_value(snapshot, selector, 0u), term);
    }
  } else if (term.kind == kRewardStateDelta) {
    raw[0] = rl_state_delta_player(term, snapshot, 0u);
    raw[1] = rl_state_delta_player(term, snapshot, 1u);
  } else if (term.kind == kRewardDistanceCondition) {
    raw[0] = rl_distance_player(term, snapshot, 0u);
    raw[1] = rl_distance_player(term, snapshot, 1u);
  } else if (term.kind == kRewardActionCost) {
    raw[0] = rl_action_player(term, snapshot, 0u);
    raw[1] = rl_action_player(term, snapshot, 1u);
  } else if (term.kind == kRewardConstant) {
    raw[0] = 1.f;
    raw[1] = 1.f;
  } else if (term.kind == kRewardPlayerToBall) {
    raw[0] = rl_player_ball_player(term, snapshot, 0u);
    raw[1] = rl_player_ball_player(term, snapshot, 1u);
  }
}

RSC_HD inline void rl_add_targets(const RewardTerm& term, const float raw[2],
                                  float out[2]) {
  const float blue = raw[0];
  const float orange = (term.flags & kRewardZeroSum) != 0u ? -raw[0] : raw[1];
  if ((term.flags & kRewardTargetBlue) != 0u) out[0] += term.weight * blue;
  if ((term.flags & kRewardTargetOrange) != 0u) {
    out[1] += term.weight * orange;
  }
}

RSC_HD inline void evaluate_reward(const RewardConfig& config,
                                   const RewardSnapshot& snapshot,
                                   float out[2]) {
  out[0] = 0.f;
  out[1] = 0.f;
  uint32_t count = config.term_count;
  if (count > kMaxRewardTerms) count = kMaxRewardTerms;
  for (uint32_t i = 0u; i < count; ++i) {
    const RewardTerm& term = config.terms[i];
    if (!reward_term_valid(term)) continue;
    float raw[2];
    rl_eval_term(term, snapshot, raw);
    rl_add_targets(term, raw, out);
  }
}

RSC_HD inline void rl_zero_history(RlHistory& history) {
  for (uint32_t player = 0u; player < kRewardPlayers; ++player) {
    history.prev_boost[player] = 0.f;
    history.prev_flip[player] = 0u;
    for (uint32_t axis = 0u; axis < 3u; ++axis) {
      history.prev_car_pos[player][axis] = 0.f;
      history.prev_car_vel[player][axis] = 0.f;
    }
    for (uint32_t c = 0u; c < kRewardActionDims; ++c) {
      history.prev_actions[player][c] = 0.f;
    }
  }
  for (uint32_t axis = 0u; axis < 3u; ++axis) {
    history.prev_ball_pos[axis] = 0.f;
    history.prev_ball_vel[axis] = 0.f;
  }
  history.steps_since_touch = 0u;
  history.episode_steps = 0u;
}

RSC_HD inline void rl_write_current_history(RlHistory& history,
                                            const RewardSnapshot& snapshot,
                                            const float actions[2][8]) {
  for (uint32_t player = 0u; player < kRewardPlayers; ++player) {
    history.prev_boost[player] = snapshot.cars[player].boost;
    history.prev_flip[player] = snapshot.cars[player].is_flipping;
    for (uint32_t axis = 0u; axis < 3u; ++axis) {
      history.prev_car_pos[player][axis] = snapshot.cars[player].pos[axis];
      history.prev_car_vel[player][axis] = snapshot.cars[player].vel[axis];
    }
    for (uint32_t c = 0u; c < kRewardActionDims; ++c) {
      history.prev_actions[player][c] =
          actions != nullptr ? actions[player][c] : 0.f;
    }
  }
  for (uint32_t axis = 0u; axis < 3u; ++axis) {
    history.prev_ball_pos[axis] = snapshot.ball.pos[axis];
    history.prev_ball_vel[axis] = snapshot.ball.vel[axis];
  }
}

RSC_HD inline void initialize_reward_history(RlHistory& history,
                                             const RewardSnapshot& snapshot) {
  rl_zero_history(history);
  rl_write_current_history(history, snapshot, nullptr);
}

RSC_HD inline RlRewardStepStatus rl_update_history(
    const RewardConfig& config, const RewardSnapshot& snapshot,
    const float next_action[2][8], const RewardSnapshot* reset_snapshot,
    RlHistory& next_history) {
  uint32_t had_touch = 0u;
  if (snapshot.events.touch[0] != 0u || snapshot.events.touch[1] != 0u) {
    had_touch = 1u;
  }
  const uint32_t steps_touch =
      had_touch != 0u ? 0u : snapshot.history.steps_since_touch + 1u;
  const uint32_t episode = snapshot.history.episode_steps + 1u;
  RlRewardStepStatus status{};
  status.steps_since_touch = steps_touch;
  status.episode_steps = episode;
  if (snapshot.events.goal != 0.f) {
    status.terminated = 1u;
  } else {
    if (config.timeout_steps != 0u && steps_touch >= config.timeout_steps) {
      status.truncated = 1u;
      status.truncated_by_touch = 1u;
    }
    if (config.max_episode_steps != 0u && episode >= config.max_episode_steps) {
      status.truncated = 1u;
      status.truncated_by_steps = 1u;
    }
  }
  const bool reset = status.terminated != 0u || status.truncated != 0u;
  if (reset) {
    if (reset_snapshot != nullptr) {
      initialize_reward_history(next_history, *reset_snapshot);
    } else {
      rl_zero_history(next_history);
    }
  } else {
    rl_write_current_history(next_history, snapshot, next_action);
    next_history.steps_since_touch = steps_touch;
    next_history.episode_steps = episode;
  }
  return status;
}

RSC_HD inline RlRewardStepStatus update_reward_history(
    const RewardConfig& config, const RewardSnapshot& snapshot,
    const float next_action[2][8], RlHistory& next_history) {
  return rl_update_history(config, snapshot, next_action, nullptr,
                           next_history);
}

RSC_HD inline RlRewardStepStatus update_reward_history(
    const RewardConfig& config, const RewardSnapshot& snapshot,
    const float next_action[2][8], const RewardSnapshot& reset_snapshot,
    RlHistory& next_history) {
  return rl_update_history(config, snapshot, next_action, &reset_snapshot,
                           next_history);
}

}  // namespace rsc::reward
