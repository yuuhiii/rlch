#include "rl_kernel.h"

namespace rsc::rl {

namespace {

constexpr int32_t kBlockSize = 64;

__global__ void __launch_bounds__(kBlockSize, 4)
    rl_step_cold_kernel(env::Arena1v1Soa state, const float* controls,
                        const __grid_constant__ env::Shared shared,
                        StepAccum* accum, const int32_t* active,
                        const int32_t* offsets, const uint8_t* remaining,
                        int32_t count, int32_t ticks) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  if (i >= offsets[count - 1]) return;
  const int32_t idx = active[i];
  env::Arena1v1Raw raw;
  env::Arena1v1& a = env::raw_arena(raw);
  env::load_arena1v1(state, idx, a);
  const float* base = controls + idx * (2 * env::kControlWidth);
  const car::Controls ctrls[2] = {
      env::decode_controls(base),
      env::decode_controls(base + env::kControlWidth)};
  const int32_t saved = static_cast<int32_t>(remaining[idx]);
  const int32_t rem = saved == 0 ? ticks : saved;
  StepAccum acc = accum[idx];
  step_cold_progress(a, ctrls, shared, rem, acc);
  env::store_arena1v1(state, idx, a);
  accum[idx] = acc;
}

}  // namespace

cudaError_t launch_rl_step_cold(env::Arena1v1Soa state, const float* controls,
                                const env::Shared& shared, StepAccum* accum,
                                const RlStepScratch& scratch, int32_t count,
                                int32_t ticks, cudaStream_t stream) {
  const int32_t blocks = (count + kBlockSize - 1) / kBlockSize;
  rl_step_cold_kernel<<<blocks, kBlockSize, 0, stream>>>(
      state, controls, shared, accum, scratch.active, scratch.offsets,
      scratch.remaining, count, ticks);
  return cudaGetLastError();
}

}  // namespace rsc::rl
