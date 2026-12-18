#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "rsc/env_step.h"

namespace rsc::env {

cudaError_t launch_step(Arena* arenas, const float* controls,
                        const Shared& shared, int32_t count, int32_t ticks,
                        cudaStream_t stream);

cudaError_t launch_export(const Arena* arenas, float* out, int32_t count,
                          cudaStream_t stream);

}  // namespace rsc::env
