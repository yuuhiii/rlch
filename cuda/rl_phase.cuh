#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "rsc/match_work.h"

namespace rsc::rl {

constexpr int32_t kPhaseBlock = 64;

static_assert(sizeof(StepArgs) + sizeof(int32_t) <= 4096);

template <class Phase>
int32_t phase_blocks(const StepArgs& p) {
  return (p.count * Phase::kPerArena + kPhaseBlock - 1) / kPhaseBlock;
}

template <class Phase>
__global__ void __launch_bounds__(kPhaseBlock, Phase::kResident)
    rl_phase_kernel(const __grid_constant__ StepArgs p, int32_t tick) {
  const int32_t thread = blockIdx.x * blockDim.x + threadIdx.x;
  const int32_t threads = p.count * Phase::kPerArena;
  if (thread >= threads) return;
  Phase::run(p, tick, thread, threads);
}

}  // namespace rsc::rl
