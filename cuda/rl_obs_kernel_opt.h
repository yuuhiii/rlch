#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "rl_kernel.h"
#include "rsc/rl_obs.h"
#include "rsc/rl_soa.h"

namespace rsc::rl {

cudaError_t launch_rl_obs_opt(env::Arena1v1Soa state,
                              env::RlStateSoa rl_state,
                              obs::ObsSectionList sections,
                              const RlObsOutputDesc* outputs,
                              int32_t output_count,
                              const int64_t* output_env_offsets,
                              const int32_t* total_steps, float* obs_base,
                              int32_t count, cudaStream_t stream);

cudaError_t launch_rl_obs_terminal_opt(
    const env::Arena1v1* terminal_states, const uint8_t* mask,
    env::RlStateSoa rl_state, obs::ObsSectionList sections,
    const RlObsOutputDesc* outputs, int32_t output_count,
    const int64_t* output_env_offsets, const int32_t* total_steps,
    float* obs_base, int32_t count, cudaStream_t stream);

}
