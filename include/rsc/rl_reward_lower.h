#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>

#include "rsc/env_step.h"
#include "rsc/rl_reset.h"
#include "rsc/rl_reward.h"
#include "rsc/rl_soa.h"
#include "rsc/rl_spec.h"
#include "rsc/rl_step.h"

namespace rsc::rl {

enum RewardLowerModifier : uint32_t {
  kRewardLowerModActionAbsolute =
      static_cast<uint32_t>(kRewardModActionAbsolute),
  kRewardLowerModTeamOrient = static_cast<uint32_t>(kRewardModTeamOrient),
  kRewardLowerModInvertCondition =
      static_cast<uint32_t>(kRewardModInvertCondition),
  kRewardLowerModTouchSnapshot =
      static_cast<uint32_t>(kRewardModTouchSnapshot),
};

inline constexpr uint32_t kRewardLowerModifierMask =
    kRewardLowerModActionAbsolute | kRewardLowerModTeamOrient |
    kRewardLowerModInvertCondition | kRewardLowerModTouchSnapshot;

static_assert(kRewardLowerModActionAbsolute == kRewardModActionAbsolute);
static_assert(kRewardLowerModTeamOrient == kRewardModTeamOrient);
static_assert(kRewardLowerModInvertCondition == kRewardModInvertCondition);
static_assert(kRewardLowerModTouchSnapshot == kRewardModTouchSnapshot);
static_assert((kRewardLowerModifierMask & kAllRewardModifiers) ==
              kRewardLowerModifierMask);

inline constexpr float kRewardLowerBurnAxisDefault = 0.0f;
inline constexpr float kRewardLowerBurnAxisX = 1.0f;
inline constexpr float kRewardLowerBurnAxisY = 2.0f;
inline constexpr float kRewardLowerBurnAxisZ = 3.0f;

/*
 * Host ResetScenario::params mapping for lower_reset_spec().
 *
 * Kickoff and RoofBall accept only zero params. RoofBall always generates
 * the reference non-corner roof/midfield branch with its reference ranges.
 *
 * Legacy leading indices retain their existing semantics:
 *   Aerial    params[0] = mode_probability; params[1] = wall_x upper bound,
 *             setting alt_ball_pos_x = {wall_x, wall_x}.
 *   Backboard params[0] = ball_pos_y upper bound, setting ball_pos_y =
 *             {min(2200, upper), upper}.
 *   SlowBall  params[0] = ball_vel_y upper bound, setting ball_vel_y =
 *             {min(50, upper), upper}.
 *   Corner    params[0] = mode_probability; params[1] = sign_probability.
 *
 * Optional trailing range indices below are point overrides. A zero value
 * leaves the kind's reference ResetRange unchanged. A nonzero finite value v
 * must lie in the documented generator bounds and replaces that single
 * device ResetRange with {v, v}. Indices not listed for a kind reject any
 * nonzero value with SpecErrorCode::kInvalidResetKind. Optional probabilities
 * other than the legacy ones above are not exposed. Aerial car_speed,
 * Corner car_offset_y and car_speed remain unmapped, as do all unused ranges
 * of each kind.
 */
inline constexpr size_t kResetParamAerialModeProbability = 0;  // [0, 1]
inline constexpr size_t kResetParamAerialWallXUpper = 1;       // [0, 3750]
inline constexpr size_t kResetParamAerialAltBallPosY = 2;      // [-4900,4900]
inline constexpr size_t kResetParamAerialAltBallPosZ = 3;      // [550,1500]
inline constexpr size_t kResetParamAerialAltBallVelX = 4;      // [0, 3000]
inline constexpr size_t kResetParamAerialAltBallVelY = 5;      // [-3000,3000]
inline constexpr size_t kResetParamAerialAltBallVelZ = 6;      // [-3000,3000]
inline constexpr size_t kResetParamAerialBallPosX = 7;         // [-3900,3900]
inline constexpr size_t kResetParamAerialBallPosY = 8;         // [-4900,4900]
inline constexpr size_t kResetParamAerialBallPosZ = 9;         // [550,1500]
inline constexpr size_t kResetParamAerialBallVelX = 10;        // [-3000,3000]
inline constexpr size_t kResetParamAerialBallVelY = 11;        // [-3000,3000]
inline constexpr size_t kResetParamAerialBallVelZ = 12;        // [-3000,3000]
inline constexpr size_t kResetParamAerialCarOffsetX = 13;      // [-1500,1500]
inline constexpr size_t kResetParamAerialCarOffsetY = 14;      // [0, 2500]
inline constexpr size_t kResetParamAerialCarBoost = 15;        // [0, 100]

inline constexpr size_t kResetParamBackboardBallPosYUpper = 0;  // [0, 4900]
inline constexpr size_t kResetParamBackboardBallPosX = 1;       // [-3900,3900]
inline constexpr size_t kResetParamBackboardBallPosZ = 2;       // [92.75,1600]
inline constexpr size_t kResetParamBackboardBallVelX = 3;       // [-3000,3000]
inline constexpr size_t kResetParamBackboardBallVelY = 4;       // [0, 3000]
inline constexpr size_t kResetParamBackboardBallVelZ = 5;       // [-3000,3000]
inline constexpr size_t kResetParamBackboardCarOffsetX = 6;     // [-1500,1500]
inline constexpr size_t kResetParamBackboardCarOffsetY = 7;     // [0, 5000]
inline constexpr size_t kResetParamBackboardCarSpeed = 8;       // [0, 2300]
inline constexpr size_t kResetParamBackboardCarBoost = 9;       // [0, 100]
inline constexpr size_t kResetParamBackboardDefenderRangeX = 10;  // [-3700,3700]
inline constexpr size_t kResetParamBackboardDefenderRangeY = 11;  // [0, 4900]
inline constexpr size_t kResetParamBackboardDefenderBoost = 12;   // [0, 100]

inline constexpr size_t kResetParamSlowBallVelYUpper = 0;  // [0, 3000]
inline constexpr size_t kResetParamSlowBallPosX = 1;       // [-3900,3900]
inline constexpr size_t kResetParamSlowBallPosY = 2;       // [-4900,4900]
inline constexpr size_t kResetParamSlowBallPosZ = 3;       // [92.75,550]
inline constexpr size_t kResetParamSlowBallVelX = 4;       // [-3000,3000]
inline constexpr size_t kResetParamSlowBallCarOffsetX = 5;  // [-1500,1500]
inline constexpr size_t kResetParamSlowBallCarOffsetY = 6;  // [0, 2500]
inline constexpr size_t kResetParamSlowBallCarBoost = 7;    // [0, 100]
inline constexpr size_t kResetParamSlowBallDefenderRangeX = 8;  // [-1500,1500]
inline constexpr size_t kResetParamSlowBallDefenderRangeY = 9;  // [0, 5000]
inline constexpr size_t kResetParamSlowBallDefenderBoost = 10;  // [0, 100]

inline constexpr size_t kResetParamCornerModeProbability = 0;  // [0, 1]
inline constexpr size_t kResetParamCornerSignProbability = 1;  // [0, 1]
inline constexpr size_t kResetParamCornerAltBallPosX = 2;      // [0, 3850]
inline constexpr size_t kResetParamCornerAltBallPosY = 3;      // [0, 4800]
inline constexpr size_t kResetParamCornerAltBallPosZ = 4;      // [92.75,550]
inline constexpr size_t kResetParamCornerAltBallVelX = 5;      // [0, 3000]
inline constexpr size_t kResetParamCornerAltBallVelY = 6;      // [0, 3000]
inline constexpr size_t kResetParamCornerAltBallVelZ = 7;      // [-3000,3000]
inline constexpr size_t kResetParamCornerBallPosX = 8;         // [-3900,3900]
inline constexpr size_t kResetParamCornerBallPosY = 9;         // [-4900,4900]
inline constexpr size_t kResetParamCornerBallPosZ = 10;        // [92.75,550]
inline constexpr size_t kResetParamCornerBallVelX = 11;        // [-3000,3000]
inline constexpr size_t kResetParamCornerBallVelY = 12;        // [-3000,3000]
inline constexpr size_t kResetParamCornerBallVelZ = 13;        // [-3000,3000]
inline constexpr size_t kResetParamCornerCarOffsetX = 14;      // [-1500,1500]
inline constexpr size_t kResetParamCornerCarBoost = 15;        // [0, 100]

static_assert(kResetParamAerialCarBoost <
              static_cast<size_t>(kMaxResetParams));
static_assert(kResetParamBackboardDefenderBoost <
              static_cast<size_t>(kMaxResetParams));
static_assert(kResetParamSlowBallDefenderBoost <
              static_cast<size_t>(kMaxResetParams));
static_assert(kResetParamCornerCarBoost <
              static_cast<size_t>(kMaxResetParams));

std::expected<reward::RewardConfig, SpecError> lower_reward_spec(
    const RewardSpec& spec);
RewardSpec make_nexto_reward_spec();
std::expected<reward::RewardConfig, SpecError> lower_stepper_reward(
    const StepperSpec& spec);

struct LoweredReset {
  reset::ResetConfig config;
  reset::DeviceResetParams params;
};

std::expected<LoweredReset, SpecError> lower_reset_spec(const ResetSpec& spec);
ResetSpec make_default_reset_spec();

reward::RewardSnapshot build_reward_snapshot(
    const env::Arena1v1& a, const StepAccum& acc, const env::RlStateSoa* state,
    int32_t arena, int32_t episode_steps, int32_t steps_since_touch);
reward::RewardSnapshot build_reward_snapshot(const env::Arena1v1& a,
                                             const StepAccum& acc,
                                             const env::RlStateSoa* state,
                                             int32_t arena);

void store_reward_history(env::RlStateSoa& state, int32_t arena,
                          const reward::RlHistory& history);
reward::RlHistory load_reward_history(const env::RlStateSoa& state,
                                      int32_t arena, int32_t episode_steps,
                                      int32_t steps_since_touch);
void initialize_history_from_state(env::RlStateSoa& state, int32_t arena,
                                   const env::Arena1v1& arena_state);
void initialize_history_from_state(env::RlStateSoa& state, int32_t arena,
                                   const reward::RewardSnapshot& snapshot);

}
