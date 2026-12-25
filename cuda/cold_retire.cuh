#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace rsc::env {

constexpr int32_t kColdCountSlot = 0;
constexpr int32_t kColdRetiredSlot = 1;
constexpr int32_t kWallCountSlot = 2;
constexpr int32_t kWallRetiredSlot = 3;

__device__ inline void
retire_cold_warp(int32_t *counters, int32_t total_warps,
                 int32_t count_slot = kColdCountSlot,
                 int32_t retired_slot = kColdRetiredSlot) {
  __syncwarp();
  if ((threadIdx.x & 31) != 0)
    return;
  __threadfence();
  if (atomicAdd(&counters[retired_slot], 1) == total_warps - 1) {
    counters[count_slot] = 0;
    counters[retired_slot] = 0;
  }
}

__host__ __device__ inline int32_t queue_lanes(int32_t queued,
                                               int32_t total_warps,
                                               int32_t max_lanes) {
  const int32_t lanes = (queued + total_warps - 1) / total_warps;
  if (lanes < 1)
    return 1;
  return lanes < max_lanes ? lanes : max_lanes;
}

inline int32_t capped_blocks(int32_t needed, int32_t per_sm, int32_t sms) {
  if (sms <= 0)
    return needed;
  const int32_t cap = per_sm * sms;
  return needed < cap ? needed : cap;
}

} // namespace rsc::env
