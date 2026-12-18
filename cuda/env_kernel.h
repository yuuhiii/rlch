#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "rsc/env_step.h"

namespace rsc::env {

constexpr int32_t kStatGoalsBlue = 0;
constexpr int32_t kStatGoalsOrange = 1;
constexpr int32_t kStatTouchesBlue = 2;
constexpr int32_t kStatTouchesOrange = 3;
constexpr int32_t kStatBumpsBlue = 4;
constexpr int32_t kStatBumpsOrange = 5;
constexpr int32_t kStatDemosBlue = 6;
constexpr int32_t kStatDemosOrange = 7;
constexpr int32_t kStatPickupsBlue = 8;
constexpr int32_t kStatPickupsOrange = 9;
constexpr int32_t kNumDeviceStats = 10;

struct Step1v1Scratch {
  int32_t* flags = nullptr;
  int32_t* offsets = nullptr;
  int32_t* active = nullptr;
  uint8_t* remaining = nullptr;
  void* scan_temp = nullptr;
  size_t scan_temp_bytes = 0;
};

cudaError_t launch_step(Arena* arenas, const float* controls,
                        const Shared& shared, int32_t count, int32_t ticks,
                        cudaStream_t stream);

cudaError_t launch_export(const Arena* arenas, float* out, int32_t count,
                          cudaStream_t stream);

size_t scan_workspace_bytes(int32_t count);

cudaError_t launch_reset_1v1(Arena1v1Soa state, const uint8_t* mask,
                             uint32_t seed, int32_t count, cudaStream_t stream);

cudaError_t launch_set_state_1v1(Arena1v1Soa state, const float* ball_in,
                                 const float* cars_in, const int32_t* flags_in,
                                 const float* pads_in, const uint8_t* mask,
                                 int32_t count, cudaStream_t stream);

cudaError_t launch_step_1v1(Arena1v1Soa state, const float* controls,
                            const Shared& shared, unsigned long long* stats,
                            const Step1v1Scratch& scratch, int32_t count,
                            int32_t ticks, cudaStream_t stream);

cudaError_t launch_export_1v1(const Arena1v1Soa state, float* ball_out,
                              float* cars_out, int32_t* flags_out,
                              float* pads_out, int32_t* events_out,
                              int32_t count, cudaStream_t stream);

}  // namespace rsc::env
