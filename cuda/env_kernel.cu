#include "env_kernel.h"

namespace rsc::env {

namespace {

constexpr int32_t kBlockSize = 64;

__global__ void step_kernel(Arena* arenas, const float* controls, Shared shared,
                            int32_t count, int32_t ticks) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  Arena a = arenas[i];
  const car::Controls c = decode_controls(controls + i * kControlWidth);
  step_arena(a, c, shared, ticks);
  arenas[i] = a;
}

__global__ void export_kernel(const Arena* arenas, float* out, int32_t count) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  export_state(arenas[i], out + i * kExportWidth);
}

int32_t blocks_for(int32_t count) {
  return (count + kBlockSize - 1) / kBlockSize;
}

}  // namespace

cudaError_t launch_step(Arena* arenas, const float* controls,
                        const Shared& shared, int32_t count, int32_t ticks,
                        cudaStream_t stream) {
  step_kernel<<<blocks_for(count), kBlockSize, 0, stream>>>(
      arenas, controls, shared, count, ticks);
  return cudaGetLastError();
}

cudaError_t launch_export(const Arena* arenas, float* out, int32_t count,
                          cudaStream_t stream) {
  export_kernel<<<blocks_for(count), kBlockSize, 0, stream>>>(arenas, out,
                                                              count);
  return cudaGetLastError();
}

}  // namespace rsc::env
