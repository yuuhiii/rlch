#pragma once

#include <cstdint>
#include <expected>

#include "rsc/env_step.h"
#include "rsc/rl_reset.h"
#include "rsc/rl_reward.h"
#include "rsc/rl_soa.h"
#include "rsc/rl_spec.h"
#include "rsc/rl_step.h"

namespace rsc::rl {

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
