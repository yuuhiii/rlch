#pragma once

#include "env_kernel.h"

namespace rsc::env {

template <int32_t C>
cudaError_t launch_match_reset_t(SoaBuffer state, const uint8_t *mask,
                                 const uint32_t *modes, uint32_t seed,
                                 int32_t num_blue, int32_t num_cars,
                                 int32_t count, cudaStream_t stream);

template <int32_t C>
cudaError_t
launch_match_set_state_t(SoaBuffer state, const float *ball_in,
                         const float *cars_in, const int32_t *flags_in,
                         const float *pads_in, const uint8_t *mask,
                         int32_t num_cars, int32_t count, cudaStream_t stream);

template <int32_t C>
cudaError_t launch_match_step_t(SoaBuffer state, const float *controls,
                                const Shared &shared, unsigned long long *stats,
                                const StepScratch &scratch, int32_t num_cars,
                                int32_t count, int32_t ticks,
                                cudaStream_t stream, float *obs_out = nullptr,
                                uint16_t *obs_out_f16 = nullptr);

template <int32_t C>
cudaError_t
launch_match_export_t(const SoaBuffer state, int32_t num_cars, float *ball_out,
                      float *cars_out, int32_t *flags_out, float *pads_out,
                      int32_t *events_out, int32_t count, cudaStream_t stream);

template <int32_t C>
cudaError_t launch_match_obs_t(const SoaBuffer state, int32_t num_cars,
                               float *obs_out, int32_t count,
                               cudaStream_t stream);

} // namespace rsc::env
