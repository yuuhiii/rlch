#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "rsc/env_step.h"
#include "rsc/match_work.h"
#include "rsc/rl_obs.h"
#include "rsc/rl_reset.h"
#include "rsc/rl_reward.h"
#include "rsc/rl_soa.h"
#include "rsc/rl_step.h"

namespace rsc::rl {

enum RlStatIndex : int32_t {
  kRlStatSteps = 0,
  kRlStatTerminated = 1,
  kRlStatTruncated = 2,
  kRlStatResets = 3,
  kRlStatTicks = 4,
  kRlStatCount = 5,
};

struct RlStepScratch {
  uint32_t* work = nullptr;
  uint32_t* queues = nullptr;
  uint32_t* counters = nullptr;
  int32_t max_ticks = 0;
};

constexpr size_t rl_counter_words(int32_t ticks) {
  return static_cast<size_t>(ticks) * kNumQueues;
}

struct RlObsOutputDesc {
  int32_t output_id = 0;
  int32_t layout = 0;
  int32_t rank = 0;
  int32_t sizes[4] = {0, 0, 0, 0};
  int32_t scope_players = 1;
  int64_t per_player_elements = 0;
  int64_t env_elements = 0;
};

cudaError_t launch_rl_decode_actions(const int32_t* action_indices,
                                     const float* action_table, float* controls,
                                     int32_t rows, int32_t count,
                                     cudaStream_t stream);

cudaError_t launch_rl_decode_actions_i64(const int64_t* action_indices,
                                         const float* action_table,
                                         float* controls, int32_t rows,
                                         int32_t count, cudaStream_t stream);

cudaError_t launch_rl_reset(env::Arena1v1Soa state, env::RlStateSoa rl_state,
                            const reset::ResetConfig* cfg,
                            const reset::DeviceResetParams* params,
                            uint32_t seed, const uint8_t* mask, int32_t count,
                            cudaStream_t stream);

cudaError_t launch_rl_init_history(env::Arena1v1Soa state,
                                   env::RlStateSoa rl_state, int32_t count,
                                   cudaStream_t stream);

cudaError_t launch_rl_step(env::Arena1v1Soa state, const float* controls,
                           const env::Shared& shared, StepAccum* accum,
                           const RlStepScratch& scratch, int32_t count,
                           int32_t ticks, const float* held, int32_t delay,
                           cudaStream_t stream);

cudaError_t launch_rl_hold_controls(env::RlStateSoa rl_state,
                                    const float* controls, float* held,
                                    int32_t count, cudaStream_t stream);

cudaError_t launch_move_phases(const StepArgs& p, int32_t tick,
                               cudaStream_t stream);

cudaError_t launch_contact_phases(const StepArgs& p, int32_t tick,
                                  cudaStream_t stream);

cudaError_t launch_solve_phases(const StepArgs& p, int32_t tick,
                                cudaStream_t stream);

cudaError_t launch_rl_finalize(env::Arena1v1Soa state, env::RlStateSoa rl_state,
                               env::RlStateSoa terminal_rl_state,
                               const StepAccum* accum, const float* controls,
                               const reward::RewardConfig* reward_cfg,
                               const reset::ResetConfig* reset_cfg,
                               const reset::DeviceResetParams* reset_params,
                               float* reward_out, uint8_t* terminated,
                               uint8_t* truncated, uint8_t* done,
                               env::Arena1v1* terminal_state,
                               uint8_t* reset_mask, unsigned long long* stats,
                               int32_t count, cudaStream_t stream);

cudaError_t launch_rl_obs(env::Arena1v1Soa state, env::RlStateSoa rl_state,
                          obs::ObsSectionList sections,
                          const RlObsOutputDesc* outputs, int32_t output_count,
                          const int64_t* output_env_offsets,
                          const int32_t* total_steps, float* obs_base,
                          int32_t count, cudaStream_t stream);

cudaError_t launch_rl_obs_terminal(
    const env::Arena1v1* terminal_states, const uint8_t* mask,
    env::RlStateSoa rl_state, obs::ObsSectionList sections,
    const RlObsOutputDesc* outputs, int32_t output_count,
    const int64_t* output_env_offsets, const int32_t* total_steps,
    float* obs_base, int32_t count, cudaStream_t stream);

}  // namespace rsc::rl
