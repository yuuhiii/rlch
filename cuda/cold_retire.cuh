#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace rsc::env {

constexpr int32_t kColdCountSlot = 0;
constexpr int32_t kColdRetiredSlot = 1;

__device__ inline void retire_cold_warp(int32_t *counters,
                                        int32_t total_warps) {
  __syncwarp();
  if ((threadIdx.x & 31) != 0)
    return;
  __threadfence();
  if (atomicAdd(&counters[kColdRetiredSlot], 1) == total_warps - 1) {
    counters[kColdCountSlot] = 0;
    counters[kColdRetiredSlot] = 0;
  }
}

inline int32_t capped_blocks(int32_t needed, int32_t per_sm, int32_t sms) {
  if (sms <= 0)
    return needed;
  const int32_t cap = per_sm * sms;
  return needed < cap ? needed : cap;
}

} // namespace rsc::env
