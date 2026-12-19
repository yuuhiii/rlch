#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "rsc/env_types.h"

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

constexpr int32_t kWarpColdMaxCount = 2048;

inline int32_t &warp_cold_max_count() {
  static int32_t value = -1;
  return value;
}

template <int32_t C> inline int32_t effective_warp_cold_max_count() {
  const int32_t v = warp_cold_max_count();
  if (v >= 0)
    return v;
  return C <= 2 ? 4096 : 8192;
}

inline bool &obs_staged() {
  static bool value = true;
  return value;
}

constexpr int32_t kColdCounterWords = 4;
constexpr int32_t kMaxCachedDevices = 16;

inline int32_t sm_count() {
  static int32_t cached[kMaxCachedDevices] = {};
  int32_t dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxCachedDevices)
    return 0;
  if (cached[dev] > 0)
    return cached[dev];
  int32_t value = 0;
  if (cudaDeviceGetAttribute(&value, cudaDevAttrMultiProcessorCount, dev) !=
      cudaSuccess)
    return 0;
  cached[dev] = value;
  return value;
}

struct StepScratch {
  int32_t *active = nullptr;
  uint8_t *remaining = nullptr;
  int32_t *active_count = nullptr;
  int32_t *wall_active = nullptr;
};

constexpr int32_t match_bucket_cap(int32_t num_cars) {
  return num_cars <= 2 ? 2 : (num_cars <= 4 ? 4 : 6);
}

constexpr int32_t match_state_words(int32_t num_cars) {
  return num_cars <= 2 ? kStructWords<ArenaMatch<2>>
                       : (num_cars <= 4 ? kStructWords<ArenaMatch<4>>
                                        : kStructWords<ArenaMatch<6>>);
}

cudaError_t launch_step_1v0(ArenaSoa state, const float *controls,
                            const Shared &shared, const StepScratch &scratch,
                            int32_t count, int32_t ticks, cudaStream_t stream);

cudaError_t launch_export_1v0(const ArenaSoa state, float *out, int32_t count,
                              cudaStream_t stream);

cudaError_t launch_reset_1v1(Arena1v1Soa state, const uint8_t *mask,
                             uint32_t seed, int32_t count, cudaStream_t stream);

cudaError_t launch_set_state_1v1(Arena1v1Soa state, const float *ball_in,
                                 const float *cars_in, const int32_t *flags_in,
                                 const float *pads_in, const uint8_t *mask,
                                 int32_t count, cudaStream_t stream);

cudaError_t launch_step_1v1(Arena1v1Soa state, const float *controls,
                            const Shared &shared, unsigned long long *stats,
                            const StepScratch &scratch, int32_t count,
                            int32_t ticks, cudaStream_t stream);

cudaError_t launch_export_1v1(const Arena1v1Soa state, float *ball_out,
                              float *cars_out, int32_t *flags_out,
                              float *pads_out, int32_t *events_out,
                              int32_t count, cudaStream_t stream);

cudaError_t launch_reset_match(SoaBuffer state, const uint8_t *mask,
                               const uint32_t *modes, uint32_t seed,
                               int32_t num_blue, int32_t num_cars,
                               int32_t count, cudaStream_t stream);

cudaError_t launch_set_state_match(SoaBuffer state, const float *ball_in,
                                   const float *cars_in,
                                   const int32_t *flags_in,
                                   const float *pads_in, const uint8_t *mask,
                                   int32_t num_cars, int32_t count,
                                   cudaStream_t stream);

cudaError_t launch_step_match(SoaBuffer state, const float *controls,
                              const Shared &shared, unsigned long long *stats,
                              const StepScratch &scratch, int32_t num_cars,
                              int32_t count, int32_t ticks, cudaStream_t stream,
                              float *obs_out = nullptr,
                              uint16_t *obs_out_f16 = nullptr);

cudaError_t launch_export_match(const SoaBuffer state, int32_t num_cars,
                                float *ball_out, float *cars_out,
                                int32_t *flags_out, float *pads_out,
                                int32_t *events_out, int32_t count,
                                cudaStream_t stream);

cudaError_t launch_export_obs(const SoaBuffer state, int32_t num_cars,
                              float *obs_out, int32_t count,
                              cudaStream_t stream);

} // namespace rsc::env
