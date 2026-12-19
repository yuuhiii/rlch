#include "rsc/rl_reward_lower.h"

#include <algorithm>
#include <cmath>
#include <span>
#include <string>
#include <utility>

namespace rsc::rl {
namespace {

std::unexpected<SpecError> make_error(SpecErrorCode code, std::string path,
                                      std::string detail) {
  return std::unexpected<SpecError>(
      SpecError{code, std::move(path), std::move(detail)});
}

std::string child(const std::string& path, const char* name) {
  return path + "." + name;
}

std::string param_path(const std::string& path, size_t index) {
  return path + ".params[" + std::to_string(index) + "]";
}

bool near_value(float value, float expected) {
  return std::fabs(value - expected) <= 1e-6f;
}

bool uint_param(float value, uint32_t max_value, uint32_t& out) {
  if (!(value >= 0.0f) || value > static_cast<float>(max_value)) return false;
  const uint32_t candidate = static_cast<uint32_t>(value);
  if (static_cast<float>(candidate) != value) return false;
  out = candidate;
  return true;
}

std::expected<void, SpecError> fail_param(const std::string& path, size_t index,
                                          const char* detail) {
  return make_error(SpecErrorCode::kNonFiniteValue, param_path(path, index),
                    detail);
}

std::expected<void, SpecError> reject_extra_params(const RewardTerm& term,
                                                   size_t first,
                                                   const std::string& path,
                                                   const char* detail) {
  for (size_t i = first; i < term.params.size(); ++i) {
    if (term.params[i] != 0.0f) return fail_param(path, i, detail);
  }
  return {};
}

uint32_t reward_target_bits(RewardTarget target) {
  uint32_t flags = 0u;
  if (target == RewardTarget::kBlue || target == RewardTarget::kBoth ||
      target == RewardTarget::kZeroSum) {
    flags |= reward::kRewardTargetBlue;
  }
  if (target == RewardTarget::kOrange || target == RewardTarget::kBoth ||
      target == RewardTarget::kZeroSum) {
    flags |= reward::kRewardTargetOrange;
  }
  if (target == RewardTarget::kZeroSum) flags |= reward::kRewardZeroSum;
  return flags;
}

reward::RewardTerm begin_term(const RewardTerm& host) {
  reward::RewardTerm out{};
  out.flags = reward_target_bits(host.target);
  out.weight = host.weight;
  return out;
}

std::expected<void, SpecError> reject_mask(const RewardTerm& host,
                                           uint32_t allowed,
                                           const std::string& path) {
  if ((host.modifier_mask & ~allowed) != 0u) {
    return make_error(SpecErrorCode::kInvalidRewardMask,
                      child(path, "modifier_mask"),
                      "modifier mask is not representable for reward kind");
  }
  return {};
}

std::expected<uint32_t, SpecError> require_uint(const RewardTerm& host,
                                                size_t index,
                                                uint32_t max_value,
                                                const std::string& path,
                                                const char* detail) {
  uint32_t value = 0u;
  if (!uint_param(host.params[index], max_value, value)) {
    return make_error(SpecErrorCode::kNonFiniteValue, param_path(path, index),
                      detail);
  }
  return value;
}

bool has_non_always_condition(const RewardTerm& host) {
  for (const RewardCondition& condition : host.conditions) {
    if (condition.kind != RewardConditionKind::kAlways) return true;
  }
  return false;
}

std::expected<void, SpecError> reject_conditions(const RewardTerm& host,
                                                 const std::string& path) {
  if (!has_non_always_condition(host)) return {};
  return make_error(SpecErrorCode::kInvalidRewardCondition,
                    child(path, "conditions"),
                    "device reward supports optional conditions only on "
                    "boost pickup");
}

std::expected<void, SpecError> lower_goal_event(const RewardTerm& host,
                                                const std::string& path,
                                                reward::RewardTerm& out) {
  auto mask = reject_mask(host, 0u, path);
  if (!mask) return mask;
  auto params = reject_extra_params(host, 0, path,
                                    "goal event does not accept parameters");
  if (!params) return params;
  out = begin_term(host);
  out.kind = reward::kRewardGoalEvent;
  return {};
}

std::expected<void, SpecError> lower_ball_velocity(const RewardTerm& host,
                                                   const std::string& path,
                                                   reward::RewardTerm& out) {
  auto mask = reject_mask(host, 0u, path);
  if (!mask) return mask;
  auto extra = reject_extra_params(
      host, 1, path, "ball velocity accepts only scale in params[0]");
  if (!extra) return extra;
  const float scale = host.params[0];
  if (!(scale > 0.0f)) {
    return fail_param(path, 0, "ball velocity scale must be positive");
  }
  out = begin_term(host);
  out.kind = reward::kRewardBallVelocityToGoal;
  out.flags |= reward::kRewardTeamOrient;
  out.p[reward::kBallVelAxisParam] = 1.0f;
  out.p[reward::kBallVelScaleParam] = scale;
  out.p[reward::kBallVelSignParam] = 1.0f;
  return {};
}

std::expected<void, SpecError> lower_touch_base(const RewardTerm& host,
                                                const std::string& path,
                                                reward::RewardTerm& out) {
  auto params = reject_extra_params(host, 0, path,
                                    "plain touch term does not accept params");
  if (!params) return params;
  out = begin_term(host);
  out.kind = reward::kRewardTouchEvent;
  out.weight = 1.0f;
  out.p[reward::kTouchBaseParam] = host.weight;
  return {};
}

std::expected<void, SpecError> lower_touch_aerial(const RewardTerm& host,
                                                  const std::string& path,
                                                  reward::RewardTerm& out) {
  auto extra = reject_extra_params(
      host, 7, path, "aerial touch accepts base only in params[7]");
  if (!extra) return extra;
  if (!near_value(host.params[3], 0.4f) || !near_value(host.params[4], 0.5f)) {
    return make_error(SpecErrorCode::kInvalidRewardMask, child(path, "params"),
                      "device aerial touch fixes offsets 0.4 and 0.5");
  }
  if (!(host.params[1] > 0.0f) || !(host.params[2] >= 0.0f) ||
      !(host.params[5] > 0.0f)) {
    return make_error(SpecErrorCode::kNonFiniteValue, child(path, "params"),
                      "aerial touch scale, cap, and direction scale invalid");
  }
  out = begin_term(host);
  out.kind = reward::kRewardTouchEvent;
  out.flags |= reward::kRewardTeamOrient | reward::kRewardTouchAerial;
  out.weight = 1.0f;
  out.p[reward::kTouchBaseParam] = host.params[6];
  out.p[reward::kTouchHeightThresholdParam] = host.params[0];
  out.p[reward::kTouchHeightScaleParam] = host.params[1];
  out.p[reward::kTouchHeightCapParam] = host.params[2];
  out.p[reward::kTouchDirectionScaleParam] = host.params[5];
  out.p[reward::kTouchModifierWeightParam] = host.weight;
  return {};
}

std::expected<void, SpecError> lower_touch_backboard(const RewardTerm& host,
                                                     const std::string& path,
                                                     reward::RewardTerm& out) {
  auto extra = reject_extra_params(
      host, 7, path, "backboard touch accepts base only in params[7]");
  if (!extra) return extra;
  if (!near_value(host.params[3], 0.5f)) {
    return make_error(SpecErrorCode::kInvalidRewardMask, child(path, "params"),
                      "device backboard touch fixes offset 0.5");
  }
  if (!(host.params[1] > 0.0f) || !(host.params[2] >= 0.0f)) {
    return make_error(SpecErrorCode::kNonFiniteValue, child(path, "params"),
                      "backboard touch scale or cap invalid");
  }
  out = begin_term(host);
  out.kind = reward::kRewardTouchEvent;
  out.flags |= reward::kRewardTeamOrient | reward::kRewardTouchBackboard;
  out.weight = 1.0f;
  out.p[reward::kTouchBaseParam] = host.params[6];
  out.p[reward::kTouchHeightThresholdParam] = host.params[0];
  out.p[reward::kTouchHeightScaleParam] = host.params[1];
  out.p[reward::kTouchHeightCapParam] = host.params[2];
  out.p[reward::kTouchModifierWeightParam] = host.weight;
  out.p[reward::kTouchBackboardPositionThresholdParam] = host.params[4];
  out.p[reward::kTouchBackboardVelocityThresholdParam] = host.params[5];
  return {};
}

std::expected<void, SpecError> lower_touch_event(const RewardTerm& host,
                                                 const std::string& path,
                                                 reward::RewardTerm& out) {
  const uint32_t mask = host.modifier_mask;
  const uint32_t snapshot_bit =
      static_cast<uint32_t>(kRewardLowerModTouchSnapshot);
  const bool snapshot = (mask & snapshot_bit) != 0u;
  const uint32_t base_mask = mask & ~snapshot_bit;
  const uint32_t aerial_only = static_cast<uint32_t>(kRewardModAerial) |
                               static_cast<uint32_t>(kRewardModDirection);
  const uint32_t board = static_cast<uint32_t>(kRewardModBackboard);
  const uint32_t board_with_height =
      board | static_cast<uint32_t>(kRewardModAerial);
  std::expected<void, SpecError> result;
  if (base_mask == 0u) {
    result = lower_touch_base(host, path, out);
  } else if (base_mask == aerial_only) {
    result = lower_touch_aerial(host, path, out);
  } else if (base_mask == board || base_mask == board_with_height) {
    result = lower_touch_backboard(host, path, out);
  } else {
    return make_error(SpecErrorCode::kInvalidRewardMask,
                      child(path, "modifier_mask"),
                      "touch modifier combination is not representable");
  }
  if (!result) return result;
  if (snapshot) out.flags |= reward::kRewardTouchSnapshot;
  return {};
}

std::expected<void, SpecError> lower_pickup_condition(
    const RewardTerm& host, size_t condition_index,
    const RewardCondition& active, const std::string& path,
    reward::RewardTerm& out) {
  const uint32_t ball_pos = reward::kRewardConditionBallPos
                            << reward::kRewardConditionSourceShift;
  const uint32_t ball_vel = reward::kRewardConditionBallVel
                            << reward::kRewardConditionSourceShift;
  const uint32_t flag_shift = reward::kRewardConditionFlagShift;
  bool below = false;
  switch (active.kind) {
    case RewardConditionKind::kAlways:
      return {};
    case RewardConditionKind::kBallAboveHeight:
      out.flags |= ball_pos;
      out.p[reward::kPickupConditionAxisParam] = 2.0f;
      break;
    case RewardConditionKind::kBallBelowHeight:
      out.flags |= ball_pos;
      out.p[reward::kPickupConditionAxisParam] = 2.0f;
      below = true;
      break;
    case RewardConditionKind::kBallSpeedAbove:
      out.flags |= ball_vel;
      out.p[reward::kPickupConditionAxisParam] =
          static_cast<float>(reward::kRewardConditionSpeedAxis);
      break;
    case RewardConditionKind::kBallSpeedBelow:
      out.flags |= ball_vel;
      out.p[reward::kPickupConditionAxisParam] =
          static_cast<float>(reward::kRewardConditionSpeedAxis);
      below = true;
      break;
    case RewardConditionKind::kCarIsFlipping:
      out.flags |= reward::kRewardConditionFlagCarFlipping << flag_shift;
      break;
    case RewardConditionKind::kTouchedBall:
      out.flags |= reward::kRewardConditionFlagTouch << flag_shift;
      break;
    case RewardConditionKind::kNoTouch:
      out.flags |= reward::kRewardConditionFlagTouch << flag_shift;
      below = true;
      break;
    default: {
      const std::string cpath =
          path + ".conditions[" + std::to_string(condition_index) + "].kind";
      return make_error(SpecErrorCode::kInvalidRewardCondition, cpath,
                        "condition kind is not representable by device "
                        "pickup");
    }
  }
  if ((host.modifier_mask &
       static_cast<uint32_t>(kRewardLowerModInvertCondition)) != 0u) {
    below = !below;
  }
  if (below) out.flags |= reward::kRewardInvertCondition;
  out.p[reward::kPickupConditionThresholdParam] = active.threshold;
  return {};
}

std::expected<void, SpecError> lower_boost_pickup(const RewardTerm& host,
                                                  const std::string& path,
                                                  reward::RewardTerm& out) {
  const uint32_t allowed =
      static_cast<uint32_t>(kRewardLowerModTeamOrient) |
      static_cast<uint32_t>(kRewardLowerModInvertCondition);
  auto mask = reject_mask(host, allowed, path);
  if (!mask) return mask;
  auto extra = reject_extra_params(host, 1, path,
                                   "boost pickup params[1..7] are reserved");
  if (!extra) return extra;
  const float scale = host.params[0];
  if (!(scale > 0.0f)) {
    return fail_param(path, 0, "boost pickup scale must be positive");
  }
  int64_t condition_index = -1;
  RewardCondition active{};
  for (size_t i = 0; i < host.conditions.size(); ++i) {
    const RewardCondition& condition = host.conditions[i];
    if (condition.kind == RewardConditionKind::kAlways) continue;
    if (condition_index >= 0) {
      return make_error(SpecErrorCode::kInvalidRewardCondition,
                        child(path, "conditions"),
                        "device boost pickup supports at most one condition");
    }
    condition_index = static_cast<int64_t>(i);
    active = condition;
  }
  out = begin_term(host);
  out.kind = reward::kRewardBoostPickup;
  out.p[reward::kPickupScaleParam] = scale;
  if ((host.modifier_mask &
       static_cast<uint32_t>(kRewardLowerModTeamOrient)) != 0u) {
    out.flags |= reward::kRewardTeamOrient;
  }
  if (condition_index < 0) {
    if ((host.modifier_mask &
         static_cast<uint32_t>(kRewardLowerModInvertCondition)) != 0u) {
      return make_error(SpecErrorCode::kInvalidRewardCondition,
                        child(path, "conditions"),
                        "inverted boost pickup requires a condition");
    }
    return {};
  }
  return lower_pickup_condition(host, static_cast<size_t>(condition_index),
                                active, path, out);
}

std::expected<void, SpecError> lower_boost_burn(const RewardTerm& host,
                                                const std::string& path,
                                                reward::RewardTerm& out) {
  const uint32_t allowed =
      static_cast<uint32_t>(kRewardModBoostBurn) |
      static_cast<uint32_t>(kRewardLowerModInvertCondition);
  auto mask = reject_mask(host, allowed, path);
  if (!mask) return mask;
  auto extra = reject_extra_params(
      host, 2, path,
      "boost burn accepts distance threshold in params[0] and optional axis "
      "in params[1]");
  if (!extra) return extra;
  const float threshold = host.params[0];
  if (!(threshold >= 0.0f)) {
    return fail_param(path, 0, "boost burn distance threshold must be >= 0");
  }
  uint32_t axis_code = 0u;
  if (!uint_param(host.params[1], 3u, axis_code)) {
    return fail_param(path, 1,
                      "boost burn axis must be 0 (default y) or 1..3 for "
                      "x, y, z");
  }
  out = begin_term(host);
  out.kind = reward::kRewardBoostBurnPenalty;
  if ((host.modifier_mask &
       static_cast<uint32_t>(kRewardLowerModInvertCondition)) != 0u) {
    out.flags |= reward::kRewardInvertCondition;
  }
  out.p[reward::kBurnDistanceThresholdParam] = threshold;
  out.p[reward::kBurnAxisParam] =
      static_cast<float>(axis_code == 0u ? 1u : axis_code - 1u);
  return {};
}

std::expected<void, SpecError> lower_zone_position(const RewardTerm& host,
                                                   const std::string& path,
                                                   reward::RewardTerm& out) {
  const uint32_t required = static_cast<uint32_t>(kRewardModOwnHalf) |
                            static_cast<uint32_t>(kRewardModGoalSide);
  const uint32_t invert =
      static_cast<uint32_t>(kRewardLowerModInvertCondition);
  if ((host.modifier_mask & ~invert) != required) {
    return make_error(SpecErrorCode::kInvalidRewardMask,
                      child(path, "modifier_mask"),
                      "zone requires own-half and goal-side modifiers");
  }
  auto extra = reject_extra_params(
      host, 1, path, "zone accepts only threshold magnitude in params[0]");
  if (!extra) return extra;
  out = begin_term(host);
  out.kind = reward::kRewardZonePosition;
  out.flags |= reward::kRewardTeamOrient;
  if ((host.modifier_mask & invert) != 0u) {
    out.flags |= reward::kRewardInvertCondition;
  }
  out.p[reward::kZoneBallAxisParam] = 1.0f;
  out.p[reward::kZoneBallThresholdParam] = -host.params[0];
  out.p[reward::kZoneBallComparatorParam] =
      static_cast<float>(reward::kRewardCompareLess);
  out.p[reward::kZoneRelativeAxisParam] = 1.0f;
  out.p[reward::kZoneRelativeThresholdParam] = 0.0f;
  out.p[reward::kZoneRelativeComparatorParam] =
      static_cast<float>(reward::kRewardCompareLess);
  return {};
}

std::expected<void, SpecError> lower_slow_whiff(const RewardTerm& host,
                                                const std::string& path,
                                                reward::RewardTerm& out) {
  auto mask =
      reject_mask(host,
                  static_cast<uint32_t>(kRewardModFlipWhiff) |
                      static_cast<uint32_t>(kRewardLowerModInvertCondition),
                  path);
  if (!mask) return mask;
  auto extra = reject_extra_params(
      host, 4, path, "slow whiff accepts four thresholds in params[0..3]");
  if (!extra) return extra;
  for (size_t i = 0; i < 4; ++i) {
    if (!(host.params[i] >= 0.0f)) {
      return fail_param(path, i, "slow whiff thresholds must be >= 0");
    }
  }
  out = begin_term(host);
  out.kind = reward::kRewardSlowBallWhiff;
  if ((host.modifier_mask & static_cast<uint32_t>(kRewardModFlipWhiff)) != 0u) {
    out.flags |= reward::kRewardSlowWhiffFullSpeed;
  }
  if ((host.modifier_mask &
       static_cast<uint32_t>(kRewardLowerModInvertCondition)) != 0u) {
    out.flags |= reward::kRewardInvertCondition;
  }
  out.p[reward::kWhiffSpeedThresholdParam] = host.params[0];
  out.p[reward::kWhiffHeightThresholdParam] = host.params[1];
  out.p[reward::kWhiffOtherDistanceThresholdParam] = host.params[2];
  out.p[reward::kWhiffActorDistanceThresholdParam] = host.params[3];
  return {};
}

std::expected<void, SpecError> lower_event_count(const RewardTerm& host,
                                                 const std::string& path,
                                                 reward::RewardTerm& out) {
  const uint32_t edge = static_cast<uint32_t>(kRewardModEventEdge);
  const bool flag = (host.modifier_mask & edge) != 0u;
  const uint32_t invert =
      static_cast<uint32_t>(kRewardLowerModInvertCondition);
  const uint32_t allowed = edge | (flag ? invert : 0u);
  auto mask = reject_mask(host, allowed, path);
  if (!mask) return mask;
  auto selector = require_uint(host, 0, 6u, path,
                               "event selector must be an integer in [0, 6]");
  if (!selector) return std::unexpected(selector.error());
  const size_t extra_start = flag ? 2u : 1u;
  auto extra = reject_extra_params(host, extra_start, path,
                                   "event term has unsupported parameters");
  if (!extra) return extra;
  out = begin_term(host);
  out.p[reward::kEventSelectorParam] = static_cast<float>(*selector);
  if (!flag) {
    out.kind = reward::kRewardEventCount;
    return {};
  }
  if (!(host.params[1] >= 0.0f)) {
    return fail_param(path, 1, "event flag threshold must be >= 0");
  }
  out.kind = reward::kRewardEventFlag;
  out.p[reward::kEventFlagThresholdParam] = host.params[1];
  if ((host.modifier_mask &
       static_cast<uint32_t>(kRewardLowerModInvertCondition)) != 0u) {
    out.flags |= reward::kRewardInvertCondition;
  }
  return {};
}

std::expected<void, SpecError> lower_state_delta(const RewardTerm& host,
                                                 const std::string& path,
                                                 reward::RewardTerm& out) {
  const uint32_t orient = static_cast<uint32_t>(kRewardModDirection) |
                          static_cast<uint32_t>(kRewardLowerModTeamOrient);
  auto mask = reject_mask(host, orient, path);
  if (!mask) return mask;
  auto extra = reject_extra_params(host, 4, path,
                                   "state delta accepts params[0..3] only");
  if (!extra) return extra;
  auto selector = require_uint(host, 0, 4u, path,
                               "state selector must be an integer in [0, 4]");
  if (!selector) return std::unexpected(selector.error());
  auto axis = require_uint(host, 1, 2u, path,
                           "state axis must be an integer in [0, 2]");
  if (!axis) return std::unexpected(axis.error());
  if (!(host.params[2] > 0.0f)) {
    return fail_param(path, 2, "state delta scale must be positive");
  }
  if (!(host.params[3] >= 0.0f)) {
    return fail_param(path, 3, "state delta deadzone must be >= 0");
  }
  out = begin_term(host);
  out.kind = reward::kRewardStateDelta;
  if ((host.modifier_mask & orient) != 0u) {
    out.flags |= reward::kRewardTeamOrient;
  }
  out.p[reward::kDeltaSelectorParam] = static_cast<float>(*selector);
  out.p[reward::kDeltaAxisParam] = static_cast<float>(*axis);
  out.p[reward::kDeltaScaleParam] = host.params[2];
  out.p[reward::kDeltaDeadzoneParam] = host.params[3];
  return {};
}

std::expected<void, SpecError> lower_distance_condition(
    const RewardTerm& host, const std::string& path, reward::RewardTerm& out) {
  const uint32_t invert =
      static_cast<uint32_t>(kRewardLowerModInvertCondition);
  auto mask = reject_mask(host, invert, path);
  if (!mask) return mask;
  auto extra = reject_extra_params(
      host, 3, path, "distance condition accepts params[0..2] only");
  if (!extra) return extra;
  if (!(host.params[0] >= 0.0f)) {
    return fail_param(path, 0, "distance threshold must be >= 0");
  }
  auto comparator = require_uint(
      host, 1, 3u, path, "distance comparator must be an integer in [0, 3]");
  if (!comparator) return std::unexpected(comparator.error());
  auto selector = require_uint(
      host, 2, 2u, path, "distance selector must be an integer in [0, 2]");
  if (!selector) return std::unexpected(selector.error());
  out = begin_term(host);
  out.kind = reward::kRewardDistanceCondition;
  if ((host.modifier_mask & invert) != 0u) {
    out.flags |= reward::kRewardInvertCondition;
  }
  out.p[reward::kDistanceThresholdParam] = host.params[0];
  out.p[reward::kDistanceComparatorParam] = static_cast<float>(*comparator);
  out.p[reward::kDistanceSelectorParam] = static_cast<float>(*selector);
  return {};
}

std::expected<void, SpecError> lower_action_cost(const RewardTerm& host,
                                                 const std::string& path,
                                                 reward::RewardTerm& out) {
  const uint32_t absolute =
      static_cast<uint32_t>(kRewardLowerModActionAbsolute);
  auto mask = reject_mask(host, absolute, path);
  if (!mask) return mask;
  auto extra = reject_extra_params(host, 2, path,
                                   "action cost accepts params[0..1] only");
  if (!extra) return extra;
  auto component = require_uint(
      host, 0, 7u, path, "action component must be an integer in [0, 7]");
  if (!component) return std::unexpected(component.error());
  if (!(host.params[1] >= 0.0f)) {
    return fail_param(path, 1, "action deadzone must be >= 0");
  }
  out = begin_term(host);
  out.kind = reward::kRewardActionCost;
  if ((host.modifier_mask & absolute) != 0u) {
    out.flags |= reward::kRewardActionAbsolute;
  }
  out.p[reward::kActionComponentParam] = static_cast<float>(*component);
  out.p[reward::kActionDeadzoneParam] = host.params[1];
  return {};
}

std::expected<void, SpecError> lower_constant(const RewardTerm& host,
                                              const std::string& path,
                                              reward::RewardTerm& out) {
  auto mask = reject_mask(host, 0u, path);
  if (!mask) return mask;
  auto extra = reject_extra_params(host, 0, path,
                                   "constant reward accepts no parameters");
  if (!extra) return extra;
  out = begin_term(host);
  out.kind = reward::kRewardConstant;
  return {};
}

std::expected<void, SpecError> lower_player_to_ball(const RewardTerm& host,
                                                    const std::string& path,
                                                    reward::RewardTerm& out) {
  auto mask = reject_mask(host, 0u, path);
  if (!mask) return mask;
  auto extra = reject_extra_params(host, 2, path,
                                   "player-to-ball accepts params[0..1] only");
  if (!extra) return extra;
  auto mode = require_uint(host, 0, 1u, path,
                           "player-to-ball mode must be 0 (velocity) or 1 (speed)");
  if (!mode) return std::unexpected(mode.error());
  if (!(host.params[1] > 0.0f)) {
    return fail_param(path, 1, "player-to-ball scale must be positive");
  }
  out = begin_term(host);
  out.kind = reward::kRewardPlayerToBall;
  out.p[reward::kPlayerBallModeParam] = static_cast<float>(*mode);
  out.p[reward::kPlayerBallScaleParam] = host.params[1];
  return {};
}

std::expected<reward::RewardTerm, SpecError> lower_reward_term(
    const RewardTerm& host, const std::string& path) {
  if (host.kind != RewardKind::kBoostPickup) {
    auto conditions = reject_conditions(host, path);
    if (!conditions) return std::unexpected(conditions.error());
  }
  reward::RewardTerm out{};
  std::expected<void, SpecError> result;
  switch (host.kind) {
    case RewardKind::kGoalEvent:
      result = lower_goal_event(host, path, out);
      break;
    case RewardKind::kBallVelocityToGoal:
      result = lower_ball_velocity(host, path, out);
      break;
    case RewardKind::kTouchEvent:
      result = lower_touch_event(host, path, out);
      break;
    case RewardKind::kBoostPickup:
      result = lower_boost_pickup(host, path, out);
      break;
    case RewardKind::kBoostBurnPenalty:
      result = lower_boost_burn(host, path, out);
      break;
    case RewardKind::kZonePosition:
      result = lower_zone_position(host, path, out);
      break;
    case RewardKind::kSlowBallWhiff:
      result = lower_slow_whiff(host, path, out);
      break;
    case RewardKind::kEventCount:
      result = lower_event_count(host, path, out);
      break;
    case RewardKind::kStateDifference:
      result = lower_state_delta(host, path, out);
      break;
    case RewardKind::kDistanceCondition:
      result = lower_distance_condition(host, path, out);
      break;
    case RewardKind::kConstant:
      result = lower_constant(host, path, out);
      break;
    case RewardKind::kActionCost:
      result = lower_action_cost(host, path, out);
      break;
    case RewardKind::kPlayerToBall:
      result = lower_player_to_ball(host, path, out);
      break;
    default:
      return make_error(SpecErrorCode::kInvalidRewardKind, child(path, "kind"),
                        "unknown reward kind");
  }
  if (!result) return std::unexpected(result.error());
  return out;
}

reset::ResetRange make_range(float lo, float hi) {
  return reset::ResetRange{lo, hi};
}

std::expected<void, SpecError> reject_reset_extra(const ResetScenario& scenario,
                                                  size_t first,
                                                  const std::string& path) {
  for (size_t i = first; i < scenario.params.size(); ++i) {
    if (scenario.params[i] != 0.0f) {
      const std::string ppath = path + ".params[" + std::to_string(i) + "]";
      return make_error(SpecErrorCode::kInvalidResetKind, ppath,
                        "reset parameter is not representable for this kind");
    }
  }
  return {};
}

struct ResetRangeParamSpec {
  size_t index;
  float lo;
  float hi;
  reset::ResetRange reset::ResetScenarioParams::*field;
  const char* name;
};

const ResetRangeParamSpec kAerialRangeParams[] = {
    {kResetParamAerialAltBallPosY, -4900.f, 4900.f,
     &reset::ResetScenarioParams::alt_ball_pos_y, "aerial alt_ball_pos_y"},
    {kResetParamAerialAltBallPosZ, 550.f, 1500.f,
     &reset::ResetScenarioParams::alt_ball_pos_z, "aerial alt_ball_pos_z"},
    {kResetParamAerialAltBallVelX, 0.f, 3000.f,
     &reset::ResetScenarioParams::alt_ball_vel_x, "aerial alt_ball_vel_x"},
    {kResetParamAerialAltBallVelY, -3000.f, 3000.f,
     &reset::ResetScenarioParams::alt_ball_vel_y, "aerial alt_ball_vel_y"},
    {kResetParamAerialAltBallVelZ, -3000.f, 3000.f,
     &reset::ResetScenarioParams::alt_ball_vel_z, "aerial alt_ball_vel_z"},
    {kResetParamAerialBallPosX, -3900.f, 3900.f,
     &reset::ResetScenarioParams::ball_pos_x, "aerial ball_pos_x"},
    {kResetParamAerialBallPosY, -4900.f, 4900.f,
     &reset::ResetScenarioParams::ball_pos_y, "aerial ball_pos_y"},
    {kResetParamAerialBallPosZ, 550.f, 1500.f,
     &reset::ResetScenarioParams::ball_pos_z, "aerial ball_pos_z"},
    {kResetParamAerialBallVelX, -3000.f, 3000.f,
     &reset::ResetScenarioParams::ball_vel_x, "aerial ball_vel_x"},
    {kResetParamAerialBallVelY, -3000.f, 3000.f,
     &reset::ResetScenarioParams::ball_vel_y, "aerial ball_vel_y"},
    {kResetParamAerialBallVelZ, -3000.f, 3000.f,
     &reset::ResetScenarioParams::ball_vel_z, "aerial ball_vel_z"},
    {kResetParamAerialCarOffsetX, -1500.f, 1500.f,
     &reset::ResetScenarioParams::car_offset_x, "aerial car_offset_x"},
    {kResetParamAerialCarOffsetY, 0.f, 2500.f,
     &reset::ResetScenarioParams::car_offset_y, "aerial car_offset_y"},
    {kResetParamAerialCarBoost, 0.f, 100.f,
     &reset::ResetScenarioParams::car_boost, "aerial car_boost"},
};

const ResetRangeParamSpec kBackboardRangeParams[] = {
    {kResetParamBackboardBallPosX, -3900.f, 3900.f,
     &reset::ResetScenarioParams::ball_pos_x, "backboard ball_pos_x"},
    {kResetParamBackboardBallPosZ, 92.75f, 1600.f,
     &reset::ResetScenarioParams::ball_pos_z, "backboard ball_pos_z"},
    {kResetParamBackboardBallVelX, -3000.f, 3000.f,
     &reset::ResetScenarioParams::ball_vel_x, "backboard ball_vel_x"},
    {kResetParamBackboardBallVelY, 0.f, 3000.f,
     &reset::ResetScenarioParams::ball_vel_y, "backboard ball_vel_y"},
    {kResetParamBackboardBallVelZ, -3000.f, 3000.f,
     &reset::ResetScenarioParams::ball_vel_z, "backboard ball_vel_z"},
    {kResetParamBackboardCarOffsetX, -1500.f, 1500.f,
     &reset::ResetScenarioParams::car_offset_x, "backboard car_offset_x"},
    {kResetParamBackboardCarOffsetY, 0.f, 5000.f,
     &reset::ResetScenarioParams::car_offset_y, "backboard car_offset_y"},
    {kResetParamBackboardCarSpeed, 0.f, 2300.f,
     &reset::ResetScenarioParams::car_speed, "backboard car_speed"},
    {kResetParamBackboardCarBoost, 0.f, 100.f,
     &reset::ResetScenarioParams::car_boost, "backboard car_boost"},
    {kResetParamBackboardDefenderRangeX, -3700.f, 3700.f,
     &reset::ResetScenarioParams::defender_range_x,
     "backboard defender_range_x"},
    {kResetParamBackboardDefenderRangeY, 0.f, 4900.f,
     &reset::ResetScenarioParams::defender_range_y,
     "backboard defender_range_y"},
    {kResetParamBackboardDefenderBoost, 0.f, 100.f,
     &reset::ResetScenarioParams::defender_boost,
     "backboard defender_boost"},
};

const ResetRangeParamSpec kSlowBallRangeParams[] = {
    {kResetParamSlowBallPosX, -3900.f, 3900.f,
     &reset::ResetScenarioParams::ball_pos_x, "slow_ball ball_pos_x"},
    {kResetParamSlowBallPosY, -4900.f, 4900.f,
     &reset::ResetScenarioParams::ball_pos_y, "slow_ball ball_pos_y"},
    {kResetParamSlowBallPosZ, 92.75f, 550.f,
     &reset::ResetScenarioParams::ball_pos_z, "slow_ball ball_pos_z"},
    {kResetParamSlowBallVelX, -3000.f, 3000.f,
     &reset::ResetScenarioParams::ball_vel_x, "slow_ball ball_vel_x"},
    {kResetParamSlowBallCarOffsetX, -1500.f, 1500.f,
     &reset::ResetScenarioParams::car_offset_x, "slow_ball car_offset_x"},
    {kResetParamSlowBallCarOffsetY, 0.f, 2500.f,
     &reset::ResetScenarioParams::car_offset_y, "slow_ball car_offset_y"},
    {kResetParamSlowBallCarBoost, 0.f, 100.f,
     &reset::ResetScenarioParams::car_boost, "slow_ball car_boost"},
    {kResetParamSlowBallDefenderRangeX, -1500.f, 1500.f,
     &reset::ResetScenarioParams::defender_range_x,
     "slow_ball defender_range_x"},
    {kResetParamSlowBallDefenderRangeY, 0.f, 5000.f,
     &reset::ResetScenarioParams::defender_range_y,
     "slow_ball defender_range_y"},
    {kResetParamSlowBallDefenderBoost, 0.f, 100.f,
     &reset::ResetScenarioParams::defender_boost,
     "slow_ball defender_boost"},
};

const ResetRangeParamSpec kCornerRangeParams[] = {
    {kResetParamCornerAltBallPosX, 0.f, 3850.f,
     &reset::ResetScenarioParams::alt_ball_pos_x,
     "corner alt_ball_pos_x"},
    {kResetParamCornerAltBallPosY, 0.f, 4800.f,
     &reset::ResetScenarioParams::alt_ball_pos_y,
     "corner alt_ball_pos_y"},
    {kResetParamCornerAltBallPosZ, 92.75f, 550.f,
     &reset::ResetScenarioParams::alt_ball_pos_z,
     "corner alt_ball_pos_z"},
    {kResetParamCornerAltBallVelX, 0.f, 3000.f,
     &reset::ResetScenarioParams::alt_ball_vel_x,
     "corner alt_ball_vel_x"},
    {kResetParamCornerAltBallVelY, 0.f, 3000.f,
     &reset::ResetScenarioParams::alt_ball_vel_y,
     "corner alt_ball_vel_y"},
    {kResetParamCornerAltBallVelZ, -3000.f, 3000.f,
     &reset::ResetScenarioParams::alt_ball_vel_z,
     "corner alt_ball_vel_z"},
    {kResetParamCornerBallPosX, -3900.f, 3900.f,
     &reset::ResetScenarioParams::ball_pos_x, "corner ball_pos_x"},
    {kResetParamCornerBallPosY, -4900.f, 4900.f,
     &reset::ResetScenarioParams::ball_pos_y, "corner ball_pos_y"},
    {kResetParamCornerBallPosZ, 92.75f, 550.f,
     &reset::ResetScenarioParams::ball_pos_z, "corner ball_pos_z"},
    {kResetParamCornerBallVelX, -3000.f, 3000.f,
     &reset::ResetScenarioParams::ball_vel_x, "corner ball_vel_x"},
    {kResetParamCornerBallVelY, -3000.f, 3000.f,
     &reset::ResetScenarioParams::ball_vel_y, "corner ball_vel_y"},
    {kResetParamCornerBallVelZ, -3000.f, 3000.f,
     &reset::ResetScenarioParams::ball_vel_z, "corner ball_vel_z"},
    {kResetParamCornerCarOffsetX, -1500.f, 1500.f,
     &reset::ResetScenarioParams::car_offset_x, "corner car_offset_x"},
    {kResetParamCornerCarBoost, 0.f, 100.f,
     &reset::ResetScenarioParams::car_boost, "corner car_boost"},
};

std::expected<void, SpecError> apply_reset_range_override(
    const ResetScenario& scenario, const std::string& path,
    const ResetRangeParamSpec& spec, reset::ResetScenarioParams& params) {
  const float value = scenario.params[spec.index];
  if (value == 0.0f) return {};
  if (!(value >= spec.lo && value <= spec.hi)) {
    return make_error(SpecErrorCode::kInvalidResetKind,
                      path + ".params[" + std::to_string(spec.index) + "]",
                      std::string(spec.name) +
                          " must be zero (default) or within the documented "
                          "range");
  }
  params.*(spec.field) = make_range(value, value);
  return {};
}

std::expected<void, SpecError> apply_reset_range_overrides(
    const ResetScenario& scenario, const std::string& path,
    reset::ResetScenarioParams& params,
    std::span<const ResetRangeParamSpec> specs) {
  for (const ResetRangeParamSpec& spec : specs) {
    auto result = apply_reset_range_override(scenario, path, spec, params);
    if (!result) return result;
  }
  return {};
}

std::expected<void, SpecError> apply_aerial_reset_params(
    const ResetScenario& scenario, const std::string& path,
    reset::ResetScenarioParams& p) {
  if (!(scenario.params[kResetParamAerialModeProbability] >= 0.0f &&
        scenario.params[kResetParamAerialModeProbability] <= 1.0f)) {
    return make_error(SpecErrorCode::kInvalidResetKind, path + ".params[0]",
                      "aerial mode probability must be in [0, 1]");
  }
  if (!(scenario.params[kResetParamAerialWallXUpper] >= 0.0f &&
        scenario.params[kResetParamAerialWallXUpper] <= 3750.0f)) {
    return make_error(SpecErrorCode::kInvalidResetKind, path + ".params[1]",
                      "aerial wall x must be in [0, 3750]");
  }
  const float wall_x = scenario.params[kResetParamAerialWallXUpper];
  p.mode_probability = scenario.params[kResetParamAerialModeProbability];
  p.alt_ball_pos_x = make_range(wall_x, wall_x);
  return apply_reset_range_overrides(scenario, path, p, kAerialRangeParams);
}

std::expected<void, SpecError> apply_backboard_reset_params(
    const ResetScenario& scenario, const std::string& path,
    reset::ResetScenarioParams& p) {
  auto extras = reject_reset_extra(scenario, 13, path);
  if (!extras) return extras;
  const float hi = scenario.params[kResetParamBackboardBallPosYUpper];
  if (!(hi >= 0.0f && hi <= 4900.0f)) {
    return make_error(SpecErrorCode::kInvalidResetKind, path + ".params[0]",
                      "backboard ball y maximum must be in [0, 4900]");
  }
  p.ball_pos_y = make_range(std::min(2200.0f, hi), hi);
  return apply_reset_range_overrides(scenario, path, p,
                                     kBackboardRangeParams);
}

std::expected<void, SpecError> apply_slow_ball_reset_params(
    const ResetScenario& scenario, const std::string& path,
    reset::ResetScenarioParams& p) {
  auto extras = reject_reset_extra(scenario, 11, path);
  if (!extras) return extras;
  const float hi = scenario.params[kResetParamSlowBallVelYUpper];
  if (!(hi >= 0.0f && hi <= 3000.0f)) {
    return make_error(SpecErrorCode::kInvalidResetKind, path + ".params[0]",
                      "slow ball y speed maximum must be in [0, 3000]");
  }
  p.ball_vel_y = make_range(std::min(50.0f, hi), hi);
  return apply_reset_range_overrides(scenario, path, p,
                                     kSlowBallRangeParams);
}

std::expected<void, SpecError> apply_corner_reset_params(
    const ResetScenario& scenario, const std::string& path,
    reset::ResetScenarioParams& p) {
  if (!(scenario.params[kResetParamCornerModeProbability] >= 0.0f &&
        scenario.params[kResetParamCornerModeProbability] <= 1.0f) ||
      !(scenario.params[kResetParamCornerSignProbability] >= 0.0f &&
        scenario.params[kResetParamCornerSignProbability] <= 1.0f)) {
    return make_error(SpecErrorCode::kInvalidResetKind, path + ".params",
                      "corner probabilities must be in [0, 1]");
  }
  p.mode_probability = scenario.params[kResetParamCornerModeProbability];
  p.sign_probability = scenario.params[kResetParamCornerSignProbability];
  return apply_reset_range_overrides(scenario, path, p,
                                     kCornerRangeParams);
}

std::expected<reset::ResetScenarioKind, SpecError> lower_reset_kind(
    ResetKind kind, const std::string& path) {
  switch (kind) {
    case ResetKind::kKickoff:
      return reset::ResetScenarioKind::Kickoff;
    case ResetKind::kAerial:
      return reset::ResetScenarioKind::AerialLift;
    case ResetKind::kBackboard:
      return reset::ResetScenarioKind::BackboardAttack;
    case ResetKind::kSlowBall:
      return reset::ResetScenarioKind::SlowBall;
    case ResetKind::kCorner:
      return reset::ResetScenarioKind::AwkwardCorner;
    case ResetKind::kRoofBall:
      return reset::ResetScenarioKind::RoofBall;
    default:
      return make_error(SpecErrorCode::kInvalidResetKind, child(path, "kind"),
                        "unknown reset kind");
  }
}

std::expected<reset::ResetScenarioParams, SpecError> lower_reset_scenario(
    const ResetScenario& scenario, const std::string& path) {
  auto kind = lower_reset_kind(scenario.kind, path);
  if (!kind) return std::unexpected(kind.error());
  reset::ResetScenarioParams p{};
  switch (*kind) {
    case reset::ResetScenarioKind::Kickoff:
      p = reset::reset_kickoff_defaults();
      break;
    case reset::ResetScenarioKind::AerialLift:
      p = reset::reset_aerial_defaults();
      break;
    case reset::ResetScenarioKind::BackboardAttack:
      p = reset::reset_backboard_defaults();
      break;
    case reset::ResetScenarioKind::SlowBall:
      p = reset::reset_slow_ball_defaults();
      break;
    case reset::ResetScenarioKind::AwkwardCorner:
      p = reset::reset_corner_defaults();
      break;
    case reset::ResetScenarioKind::RoofBall:
      p = reset::reset_roof_ball_defaults();
      break;
    default:
      break;
  }
  p.kind = *kind;
  p.weight = scenario.weight;
  if (p.weight > 1000000.0f) {
    return make_error(SpecErrorCode::kInvalidResetWeight, child(path, "weight"),
                      "reset weight exceeds device maximum");
  }
  if (*kind == reset::ResetScenarioKind::Kickoff) {
    auto extra = reject_reset_extra(scenario, 0, path);
    if (!extra) return std::unexpected(extra.error());
    return p;
  }
  if (*kind == reset::ResetScenarioKind::AerialLift) {
    auto applied = apply_aerial_reset_params(scenario, path, p);
    if (!applied) return std::unexpected(applied.error());
  } else if (*kind == reset::ResetScenarioKind::BackboardAttack) {
    auto applied = apply_backboard_reset_params(scenario, path, p);
    if (!applied) return std::unexpected(applied.error());
  } else if (*kind == reset::ResetScenarioKind::SlowBall) {
    auto applied = apply_slow_ball_reset_params(scenario, path, p);
    if (!applied) return std::unexpected(applied.error());
  } else if (*kind == reset::ResetScenarioKind::AwkwardCorner) {
    auto applied = apply_corner_reset_params(scenario, path, p);
    if (!applied) return std::unexpected(applied.error());
  } else if (*kind == reset::ResetScenarioKind::RoofBall) {
    auto extra = reject_reset_extra(scenario, 0, path);
    if (!extra) return std::unexpected(extra.error());
  }
  if (!reset::reset_scenario_params_valid(p)) {
    return make_error(SpecErrorCode::kInvalidResetKind, path,
                      "lowered reset scenario parameters are invalid");
  }
  return p;
}

bool history_state_valid(const env::RlStateSoa* state, int32_t arena) {
  return state != nullptr && state->words != nullptr && arena >= 0 &&
         arena < state->capacity;
}

reward::RlHistory zero_history(int32_t episode_steps,
                               int32_t steps_since_touch) {
  reward::RlHistory history{};
  reward::rl_zero_history(history);
  history.episode_steps =
      static_cast<uint32_t>(episode_steps > 0 ? episode_steps : 0);
  history.steps_since_touch =
      static_cast<uint32_t>(steps_since_touch > 0 ? steps_since_touch : 0);
  return history;
}

reward::RlHistory load_history(const env::RlStateSoa* state, int32_t arena,
                               int32_t episode_steps,
                               int32_t steps_since_touch) {
  reward::RlHistory history = zero_history(episode_steps, steps_since_touch);
  if (!history_state_valid(state, arena)) return history;
  const env::RlStateSoaView view = env::rl_state_view(*state, arena);
  for (int32_t player = 0; player < 2; ++player) {
    history.prev_boost[player] = view.prev_boost(player);
    history.prev_flip[player] = view.prev_flip(player) ? 1u : 0u;
    for (int32_t c = 0; c < 8; ++c) {
      history.prev_actions[player][c] = view.prev_action(player, 0, c);
    }
    for (int32_t axis = 0; axis < 3; ++axis) {
      history.prev_car_pos[player][axis] = view.general_history(player, axis);
      history.prev_car_vel[player][axis] =
          view.general_history(player, 3 + axis);
    }
  }
  for (int32_t axis = 0; axis < 3; ++axis) {
    history.prev_ball_pos[axis] = view.general_history(0, 6 + axis);
    history.prev_ball_vel[axis] = view.general_history(0, 9 + axis);
  }
  return history;
}

void fill_ball_pose(const env::Arena1v1& a, reward::RlBallObs& ball) {
  const Vec3 pos = a.ball.pos * kBtToUu;
  const Vec3 vel = a.ball.vel * kBtToUu;
  ball.pos[0] = pos.x;
  ball.pos[1] = pos.y;
  ball.pos[2] = pos.z;
  ball.vel[0] = vel.x;
  ball.vel[1] = vel.y;
  ball.vel[2] = vel.z;
}

void fill_car_pose(const env::Arena1v1& a, reward::RlCarObs cars[2]) {
  for (int32_t k = 0; k < 2; ++k) {
    const Vec3 pos = a.cars[k].pos * kBtToUu;
    const Vec3 vel = a.cars[k].vel * kBtToUu;
    cars[k].pos[0] = pos.x;
    cars[k].pos[1] = pos.y;
    cars[k].pos[2] = pos.z;
    cars[k].vel[0] = vel.x;
    cars[k].vel[1] = vel.y;
    cars[k].vel[2] = vel.z;
    cars[k].boost = a.cars[k].boost;
    cars[k].is_flipping = a.cars[k].is_flipping ? 1u : 0u;
  }
}

}

std::expected<reward::RewardConfig, SpecError> lower_reward_spec(
    const RewardSpec& spec) {
  auto valid = validate_reward_spec(spec);
  if (!valid) return std::unexpected(valid.error());
  reward::RewardConfig config{};
  config.term_count = static_cast<uint32_t>(spec.terms.size());
  for (size_t i = 0; i < spec.terms.size(); ++i) {
    auto term = lower_reward_term(spec.terms[i],
                                  "reward.terms[" + std::to_string(i) + "]");
    if (!term) return std::unexpected(term.error());
    config.terms[i] = *term;
  }
  const uint32_t invalid = reward::validate_reward_config(config);
  if (invalid != 0u) {
    return make_error(SpecErrorCode::kInvalidRewardMask, "reward.terms",
                      "lowered reward config failed device validation");
  }
  return config;
}

RewardSpec make_nexto_reward_spec() {
  RewardSpec spec;
  spec.terms.push_back(
      make_reward_term(RewardKind::kGoalEvent, RewardTarget::kZeroSum, 10.0f));
  RewardTerm velocity = make_reward_term(RewardKind::kBallVelocityToGoal,
                                         RewardTarget::kBoth, 0.08f);
  velocity.params[0] = 2300.0f;
  spec.terms.push_back(velocity);
  RewardTerm aerial =
      make_reward_term(RewardKind::kTouchEvent, RewardTarget::kBoth, 2.0f);
  aerial.modifier_mask = kRewardModAerial | kRewardModDirection;
  aerial.params = {250.0f, 1400.0f, 1.2f, 0.4f, 0.5f, 2300.0f, 0.15f, 0.0f};
  spec.terms.push_back(aerial);
  RewardTerm backboard =
      make_reward_term(RewardKind::kTouchEvent, RewardTarget::kBoth, 1.5f);
  backboard.modifier_mask = kRewardModAerial | kRewardModBackboard;
  backboard.params = {250.0f,   1400.0f, 1.2f, 0.5f,
                      -3200.0f, 200.0f,  0.0f, 0.0f};
  spec.terms.push_back(backboard);
  RewardTerm pickup =
      make_reward_term(RewardKind::kBoostPickup, RewardTarget::kBoth, 0.15f);
  pickup.params[0] = 100.0f;
  spec.terms.push_back(pickup);
  RewardTerm burn = make_reward_term(RewardKind::kBoostBurnPenalty,
                                     RewardTarget::kBoth, -0.015f);
  burn.modifier_mask = kRewardModBoostBurn;
  burn.params[0] = 2200.0f;
  spec.terms.push_back(burn);
  RewardTerm zone =
      make_reward_term(RewardKind::kZonePosition, RewardTarget::kBoth, 0.004f);
  zone.modifier_mask = kRewardModOwnHalf | kRewardModGoalSide;
  zone.params[0] = 800.0f;
  spec.terms.push_back(zone);
  RewardTerm whiff =
      make_reward_term(RewardKind::kSlowBallWhiff, RewardTarget::kBoth, -0.35f);
  whiff.modifier_mask = kRewardModFlipWhiff;
  whiff.params = {450.0f, 220.0f, 350.0f, 900.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  spec.terms.push_back(whiff);
  return spec;
}

std::expected<reward::RewardConfig, SpecError> lower_stepper_reward(
    const StepperSpec& spec) {
  auto valid = validate_stepper_spec(spec);
  if (!valid) return std::unexpected(valid.error());
  if (!spec.terminate_on_goal) {
    return make_error(SpecErrorCode::kInvalidRewardKind,
                      "stepper.terminate_on_goal",
                      "device reward always terminates on goal");
  }
  auto config = lower_reward_spec(spec.reward);
  if (!config) return std::unexpected(config.error());
  config->timeout_steps = static_cast<uint32_t>(spec.max_steps_since_touch);
  config->max_episode_steps = static_cast<uint32_t>(spec.max_episode_steps);
  return *config;
}

std::expected<LoweredReset, SpecError> lower_reset_spec(const ResetSpec& spec) {
  auto valid = validate_reset_spec(spec);
  if (!valid) return std::unexpected(valid.error());
  LoweredReset out{};
  out.config.num_scenarios = static_cast<int32_t>(spec.scenarios.size());
  for (size_t i = 0; i < spec.scenarios.size(); ++i) {
    const std::string path = "reset.scenarios[" + std::to_string(i) + "]";
    auto scenario = lower_reset_scenario(spec.scenarios[i], path);
    if (!scenario) return std::unexpected(scenario.error());
    out.config.scenarios[i] = *scenario;
  }
  out.params = reset::make_device_reset_params(out.config);
  if (out.config.num_scenarios > 0 &&
      !reset::validate_device_reset_params(out.config, out.params)) {
    return make_error(SpecErrorCode::kInvalidResetKind, "reset.scenarios",
                      "lowered reset config failed device validation");
  }
  return out;
}

ResetSpec make_default_reset_spec() {
  ResetSpec spec;
  spec.scenarios.push_back(
      make_reset_scenario("kickoff", ResetKind::kKickoff, 0.25f));
  ResetScenario aerial =
      make_reset_scenario("aerial", ResetKind::kAerial, 0.25f);
  aerial.params[0] = 0.4f;
  aerial.params[1] = 3750.0f;
  spec.scenarios.push_back(aerial);
  ResetScenario backboard =
      make_reset_scenario("backboard", ResetKind::kBackboard, 0.20f);
  backboard.params[0] = 3600.0f;
  spec.scenarios.push_back(backboard);
  ResetScenario slow =
      make_reset_scenario("slow_ball", ResetKind::kSlowBall, 0.15f);
  slow.params[0] = 320.0f;
  spec.scenarios.push_back(slow);
  ResetScenario corner =
      make_reset_scenario("corner", ResetKind::kCorner, 0.15f);
  corner.params[0] = 0.65f;
  corner.params[1] = 0.5f;
  spec.scenarios.push_back(corner);
  return spec;
}

reward::RewardSnapshot build_reward_snapshot(
    const env::Arena1v1& a, const StepAccum& acc, const env::RlStateSoa* state,
    int32_t arena, int32_t episode_steps, int32_t steps_since_touch) {
  reward::RewardSnapshot snapshot{};
  fill_ball_pose(a, snapshot.ball);
  fill_car_pose(a, snapshot.cars);
  snapshot.events.goal = static_cast<float>(acc.goal != 0 ? acc.goal : a.goal);
  uint32_t touch_mask = 0u;
  for (int32_t k = 0; k < 2; ++k) {
    const uint32_t touch =
        acc.touch_count[k] > 0 ? static_cast<uint32_t>(acc.touch_count[k]) : 0u;
    const uint32_t bump =
        acc.bump_count[k] > 0 ? static_cast<uint32_t>(acc.bump_count[k]) : 0u;
    const uint32_t demo =
        acc.demo_count[k] > 0 ? static_cast<uint32_t>(acc.demo_count[k]) : 0u;
    const uint32_t pickup =
        a.pickup[k] > 0 ? static_cast<uint32_t>(a.pickup[k]) : 0u;
    snapshot.events.touch[k] = touch;
    snapshot.events.bump[k] = bump;
    snapshot.events.demo[k] = demo;
    snapshot.events.pickup[k] = pickup;
    snapshot.events.touch_max_ball_z[k] = acc.touch_max_ball_z[k];
    snapshot.events.touch_ball_pos[k][0] = acc.touch_ball_pos[k].x;
    snapshot.events.touch_ball_pos[k][1] = acc.touch_ball_pos[k].y;
    snapshot.events.touch_ball_pos[k][2] = acc.touch_ball_pos[k].z;
    snapshot.events.touch_ball_vel[k][0] = acc.touch_ball_vel[k].x;
    snapshot.events.touch_ball_vel[k][1] = acc.touch_ball_vel[k].y;
    snapshot.events.touch_ball_vel[k][2] = acc.touch_ball_vel[k].z;
    if (touch > 0u) touch_mask |= 1u << k;
    snapshot.events.bump_count += bump;
    snapshot.events.demo_count += demo;
    snapshot.events.pickup_amount +=
        acc.pickup_amount[k] > 0.0f ? acc.pickup_amount[k] : 0.0f;
  }
  snapshot.events.touch_state_mask = touch_mask;
  snapshot.events.goal_tick =
      acc.goal_tick >= 0 ? static_cast<uint32_t>(acc.goal_tick) : 0u;
  snapshot.history =
      load_history(state, arena, episode_steps, steps_since_touch);
  return snapshot;
}

reward::RewardSnapshot build_reward_snapshot(const env::Arena1v1& a,
                                             const StepAccum& acc,
                                             const env::RlStateSoa* state,
                                             int32_t arena) {
  if (history_state_valid(state, arena)) {
    const env::RlStateSoaView view = env::rl_state_view(*state, arena);
    return build_reward_snapshot(a, acc, state, arena, view.episode_steps(),
                                 view.steps_since_touch());
  }
  return build_reward_snapshot(a, acc, state, arena, 0, 0);
}

void store_reward_history(env::RlStateSoa& state, int32_t arena,
                          const reward::RlHistory& history) {
  if (!history_state_valid(&state, arena)) return;
  env::RlStateSoaView view = env::rl_state_view(state, arena);
  for (int32_t player = 0; player < 2; ++player) {
    view.set_prev_boost(player, history.prev_boost[player]);
    view.set_prev_flip(player, history.prev_flip[player] != 0u);
    for (int32_t lag = 0; lag < 4; ++lag) {
      for (int32_t c = 0; c < 8; ++c) {
        const float value = lag == 0 ? history.prev_actions[player][c] : 0.0f;
        view.set_prev_action(player, lag, c, value);
      }
    }
    for (int32_t axis = 0; axis < 3; ++axis) {
      view.set_general_history(player, axis,
                               history.prev_car_pos[player][axis]);
      view.set_general_history(player, 3 + axis,
                               history.prev_car_vel[player][axis]);
      view.set_general_history(player, 6 + axis, history.prev_ball_pos[axis]);
      view.set_general_history(player, 9 + axis, history.prev_ball_vel[axis]);
    }
    for (int32_t k = 12; k < 16; ++k) {
      view.set_general_history(player, k, 0.0f);
    }
  }
  view.set_steps_since_touch(static_cast<int32_t>(history.steps_since_touch));
  view.set_episode_steps(static_cast<int32_t>(history.episode_steps));
}

reward::RlHistory load_reward_history(const env::RlStateSoa& state,
                                      int32_t arena, int32_t episode_steps,
                                      int32_t steps_since_touch) {
  return load_history(&state, arena, episode_steps, steps_since_touch);
}

void initialize_history_from_state(env::RlStateSoa& state, int32_t arena,
                                   const env::Arena1v1& arena_state) {
  reward::RewardSnapshot snapshot{};
  fill_ball_pose(arena_state, snapshot.ball);
  fill_car_pose(arena_state, snapshot.cars);
  initialize_history_from_state(state, arena, snapshot);
}

void initialize_history_from_state(env::RlStateSoa& state, int32_t arena,
                                   const reward::RewardSnapshot& snapshot) {
  reward::RlHistory history{};
  reward::initialize_reward_history(history, snapshot);
  store_reward_history(state, arena, history);
}

}
