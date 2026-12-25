#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(RSC_CUDA_STUB_HOST) && defined(RSC_CUDA_STUB_EXECUTE)
#include <atomic>
#include <thread>

#include "warp_fibers.h"
#endif

#if defined(__CUDA__) && defined(__clang__) && !defined(RSC_CUDA_STUB_HOST)
#define RSC_CUDA_STUB_REAL_CLANG_CUDA 1
#endif

#if defined(__CUDA__) && defined(__clang__) && !defined(RSC_CUDA_STUB_HOST)
#ifndef __host__
#define __host__ __attribute__((host))
#endif
#ifndef __device__
#define __device__ __attribute__((device))
#endif
#ifndef __global__
#define __global__ __attribute__((global))
#endif
#ifndef __constant__
#define __constant__ __attribute__((constant))
#endif
#ifndef __shared__
#define __shared__ __attribute__((shared))
#endif
#ifndef __forceinline__
#define __forceinline__ inline __attribute__((always_inline))
#endif
#ifndef __noinline__
#define __noinline__ __attribute__((noinline))
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif
#ifndef __grid_constant__
#define __grid_constant__
#endif
#endif

#if defined(RSC_CUDA_STUB_HOST)
#define __host__
#define __device__
#define __global__
#define __constant__
#define __shared__ static
#define __managed__
#define __forceinline__ inline
#define __noinline__
#define __launch_bounds__(...)
#define __grid_constant__
#define __align__(n) alignas(n)
#define __device_builtin__
#define __device_builtin_texture_type__
#define __builtin_align__(n) alignas(n)
#endif

#if defined(RSC_CUDA_STUB_HOST)
#define RSC_CUDA_STUB_FN inline
#elif defined(__CUDACC__)
#define RSC_CUDA_STUB_FN __host__ __device__ inline
#else
#define RSC_CUDA_STUB_FN inline
#endif

#if defined(__CUDACC__) && !defined(RSC_CUDA_STUB_HOST)
#define RSC_CUDA_STUB_DEVICE_ONLY __device__ inline
#else
#define RSC_CUDA_STUB_DEVICE_ONLY inline
#endif

struct uint3 {
  unsigned int x = 0;
  unsigned int y = 0;
  unsigned int z = 0;
};

struct alignas(16) float4 {
  float x;
  float y;
  float z;
  float w;
};

struct dim3 {
  unsigned int x;
  unsigned int y;
  unsigned int z;
  constexpr dim3(unsigned int vx = 1, unsigned int vy = 1,
                 unsigned int vz = 1)
      : x(vx), y(vy), z(vz) {}
  constexpr dim3(uint3 v) : x(v.x), y(v.y), z(v.z) {}
  constexpr operator uint3() const { return uint3{x, y, z}; }
};

#if defined(RSC_CUDA_STUB_HOST)
#if defined(RSC_CUDA_STUB_EXECUTE)
inline thread_local dim3 threadIdx{0, 0, 0};
inline thread_local dim3 blockIdx{0, 0, 0};
#else
inline dim3 threadIdx{0, 0, 0};
inline dim3 blockIdx{0, 0, 0};
#endif
inline dim3 blockDim{1, 1, 1};
inline dim3 gridDim{1, 1, 1};
#elif defined(__CUDA__) && defined(__clang__)
#include <__clang_cuda_builtin_vars.h>
#endif

#if !defined(__CUDA__) || !defined(__clang__) || defined(RSC_CUDA_STUB_HOST)
static constexpr int warpSize = 32;
#endif

enum cudaError {
  cudaSuccess = 0,
  cudaErrorInvalidValue = 1,
  cudaErrorInvalidConfiguration = 9,
  cudaErrorInvalidDeviceFunction = 98,
  cudaErrorNotSupported = 801,
  cudaErrorUnknown = 999,
};
using cudaError_t = cudaError;

struct CUstream_st;
using cudaStream_t = CUstream_st*;
struct CUgraph_st;
using cudaGraph_t = CUgraph_st*;
struct CUgraphExec_st;
using cudaGraphExec_t = CUgraphExec_st*;

enum cudaMemcpyKind {
  cudaMemcpyHostToHost = 0,
  cudaMemcpyHostToDevice = 1,
  cudaMemcpyDeviceToHost = 2,
  cudaMemcpyDeviceToDevice = 3,
  cudaMemcpyDefault = 4,
};

enum cudaStreamCaptureMode {
  cudaStreamCaptureModeGlobal = 0,
  cudaStreamCaptureModeThreadLocal = 1,
  cudaStreamCaptureModeRelaxed = 2,
};

enum cudaStreamCaptureStatus {
  cudaStreamCaptureStatusNone = 0,
  cudaStreamCaptureStatusActive = 1,
  cudaStreamCaptureStatusInvalidated = 2,
};

constexpr unsigned int cudaStreamNonBlocking = 0x1u;

enum cudaDeviceAttr {
  cudaDevAttrMultiProcessorCount = 16,
};

RSC_CUDA_STUB_FN cudaError_t cudaGetDevice(int* device) {
  *device = 0;
  return cudaSuccess;
}

RSC_CUDA_STUB_FN cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr,
                                                    int) {
  *value = 1;
  return cudaSuccess;
}

enum cudaFuncAttribute {
  cudaFuncAttributeMaxDynamicSharedMemorySize = 1,
  cudaFuncAttributePreferredSharedMemoryCarveout = 2,
};

template <class F>
RSC_CUDA_STUB_FN cudaError_t cudaFuncSetAttribute(F*, cudaFuncAttribute, int) {
  return cudaSuccess;
}

RSC_CUDA_STUB_FN const char* cudaGetErrorString(cudaError_t error) {
  return error == cudaSuccess ? "no error" : "stub cuda error";
}

RSC_CUDA_STUB_FN cudaError_t cudaGetLastError() { return cudaSuccess; }

RSC_CUDA_STUB_FN cudaError_t cudaPeekAtLastError() { return cudaSuccess; }

RSC_CUDA_STUB_FN cudaError_t cudaMemcpyAsync(void*, const void*, size_t,
                                             cudaMemcpyKind,
                                             cudaStream_t = nullptr) {
  return cudaSuccess;
}

RSC_CUDA_STUB_FN cudaError_t cudaMemcpy(void*, const void*, size_t,
                                        cudaMemcpyKind) {
  return cudaSuccess;
}

RSC_CUDA_STUB_FN cudaError_t cudaMemsetAsync(void* dst, int value, size_t bytes,
                                             cudaStream_t = nullptr) {
  std::memset(dst, value, bytes);
  return cudaSuccess;
}

RSC_CUDA_STUB_FN cudaError_t cudaMalloc(void**, size_t) {
  return cudaErrorUnknown;
}

RSC_CUDA_STUB_FN cudaError_t cudaFree(void*) { return cudaSuccess; }

RSC_CUDA_STUB_FN cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }

RSC_CUDA_STUB_FN cudaError_t cudaStreamSynchronize(cudaStream_t) {
  return cudaSuccess;
}

RSC_CUDA_STUB_FN cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream,
                                                       unsigned int) {
  if (stream != nullptr) *stream = nullptr;
  return cudaSuccess;
}

RSC_CUDA_STUB_FN cudaError_t cudaStreamDestroy(cudaStream_t) {
  return cudaSuccess;
}

RSC_CUDA_STUB_FN cudaError_t cudaStreamBeginCapture(cudaStream_t,
                                                    cudaStreamCaptureMode) {
  return cudaSuccess;
}

RSC_CUDA_STUB_FN cudaError_t cudaStreamEndCapture(cudaStream_t,
                                                  cudaGraph_t* graph) {
  if (graph != nullptr) *graph = nullptr;
  return cudaSuccess;
}

RSC_CUDA_STUB_FN cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec,
                                                  cudaGraph_t, unsigned long long) {
  if (exec != nullptr) *exec = nullptr;
  return cudaSuccess;
}

RSC_CUDA_STUB_FN cudaError_t cudaGraphLaunch(cudaGraphExec_t, cudaStream_t) {
  return cudaSuccess;
}

RSC_CUDA_STUB_FN cudaError_t cudaGraphDestroy(cudaGraph_t) {
  return cudaSuccess;
}

RSC_CUDA_STUB_FN cudaError_t cudaGraphExecDestroy(cudaGraphExec_t) {
  return cudaSuccess;
}

#if defined(RSC_CUDA_STUB_REAL_CLANG_CUDA)
inline cudaError_t cudaConfigureCall(dim3, dim3, size_t = 0,
                                     cudaStream_t = nullptr) {
  return cudaSuccess;
}
template <class T>
inline cudaError_t cudaSetupArgument(T, size_t) {
  return cudaSuccess;
}
inline cudaError_t cudaLaunch(const void*) { return cudaSuccess; }
#endif

#if defined(RSC_CUDA_STUB_HOST)
namespace rsc_cuda_stub {

#if defined(RSC_CUDA_STUB_EXECUTE)
struct LaunchSyncState {
  std::atomic<unsigned int> warp_arrive[8]{};
  std::atomic<unsigned int> warp_generation[8]{};
  std::atomic<unsigned int> block_arrive{0};
  std::atomic<unsigned int> block_generation{0};
  unsigned int warp_threads[8]{};
};

inline thread_local LaunchSyncState* launch_sync_state = nullptr;

inline void launch_syncwarp() {
  LaunchSyncState* state = launch_sync_state;
  if (state == nullptr) return;
  const unsigned int tid =
      threadIdx.x +
      blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  const unsigned int warp = tid >> 5;
  if (warp >= 8u) return;
  const unsigned int count = state->warp_threads[warp];
  if (count <= 1u) return;
  const unsigned int generation =
      state->warp_generation[warp].load(std::memory_order_acquire);
  if (state->warp_arrive[warp].fetch_add(1u, std::memory_order_acq_rel) +
          1u ==
      count) {
    state->warp_arrive[warp].store(0u, std::memory_order_relaxed);
    state->warp_generation[warp].fetch_add(1u, std::memory_order_release);
    return;
  }
  while (state->warp_generation[warp].load(std::memory_order_acquire) ==
         generation) {
    std::this_thread::yield();
  }
}

inline void launch_syncthreads() {
  LaunchSyncState* state = launch_sync_state;
  if (state == nullptr) return;
  const unsigned int count =
      blockDim.x * blockDim.y * blockDim.z;
  if (count <= 1u) return;
  const unsigned int generation =
      state->block_generation.load(std::memory_order_acquire);
  if (state->block_arrive.fetch_add(1u, std::memory_order_acq_rel) + 1u ==
      count) {
    state->block_arrive.store(0u, std::memory_order_relaxed);
    state->block_generation.fetch_add(1u, std::memory_order_release);
    return;
  }
  while (state->block_generation.load(std::memory_order_acquire) ==
         generation) {
    std::this_thread::yield();
  }
}
#else
inline void launch_syncwarp() {}
inline void launch_syncthreads() {}
#endif

}  // namespace rsc_cuda_stub
#endif

#if !defined(RSC_CUDA_STUB_REAL_CLANG_CUDA)
RSC_CUDA_STUB_FN int __float_as_int(float value) { return static_cast<int>(value); }
RSC_CUDA_STUB_FN unsigned int __float_as_uint(float value) {
  union {
    float f;
    unsigned int u;
  } bits{value};
  return bits.u;
}
RSC_CUDA_STUB_FN float __int_as_float(int value) {
  union {
    int i;
    float f;
  } bits{value};
  return bits.f;
}
RSC_CUDA_STUB_FN float __uint_as_float(unsigned int value) {
  union {
    unsigned int u;
    float f;
  } bits{value};
  return bits.f;
}
RSC_CUDA_STUB_FN float __fmaf_rn(float a, float b, float c) {
  return std::fma(a, b, c);
}
RSC_CUDA_STUB_FN float __fmul_rn(float a, float b) { return a * b; }
RSC_CUDA_STUB_FN float __fadd_rn(float a, float b) { return a + b; }
RSC_CUDA_STUB_FN float __frcp_rn(float a) { return 1.0f / a; }
RSC_CUDA_STUB_FN float __fsqrt_rn(float a) { return std::sqrt(a); }
RSC_CUDA_STUB_FN float __fdiv_rn(float a, float b) { return a / b; }
RSC_CUDA_STUB_FN float __fdividef(float a, float b) { return a / b; }
RSC_CUDA_STUB_FN float __sinf(float a) { return std::sin(a); }
RSC_CUDA_STUB_FN float __cosf(float a) { return std::cos(a); }
RSC_CUDA_STUB_FN float __expf(float a) { return std::exp(a); }
RSC_CUDA_STUB_FN float __logf(float a) { return std::log(a); }
RSC_CUDA_STUB_FN float __powf(float a, float b) { return std::pow(a, b); }
RSC_CUDA_STUB_FN float __fabsf(float a) { return std::fabs(a); }
RSC_CUDA_STUB_FN int __ffs(int x) { return __builtin_ffs(x); }
RSC_CUDA_STUB_FN int __ffsll(long long x) { return __builtin_ffsll(x); }
RSC_CUDA_STUB_FN int __popc(unsigned int x) { return __builtin_popcount(x); }
RSC_CUDA_STUB_FN int __clz(int x) { return x == 0 ? 32 : __builtin_clz((unsigned)x); }
RSC_CUDA_STUB_FN int __popcll(unsigned long long x) {
  return __builtin_popcountll(x);
}
RSC_CUDA_STUB_FN unsigned int __brev(unsigned int x) {
  x = ((x & 0x55555555u) << 1) | ((x >> 1) & 0x55555555u);
  x = ((x & 0x33333333u) << 2) | ((x >> 2) & 0x33333333u);
  x = ((x & 0x0f0f0f0fu) << 4) | ((x >> 4) & 0x0f0f0f0fu);
  x = ((x & 0x00ff00ffu) << 8) | ((x >> 8) & 0x00ff00ffu);
  return (x << 16) | (x >> 16);
}
RSC_CUDA_STUB_FN unsigned long long __brevll(unsigned long long x) {
  const unsigned int lo = static_cast<unsigned int>(x & 0xffffffffull);
  const unsigned int hi = static_cast<unsigned int>(x >> 32);
  return (static_cast<unsigned long long>(__brev(lo)) << 32) |
         static_cast<unsigned long long>(__brev(hi));
}

RSC_CUDA_STUB_FN void __syncthreads() {
#if defined(RSC_CUDA_STUB_HOST)
  rsc_cuda_stub::launch_syncthreads();
#endif
}
RSC_CUDA_STUB_FN int __syncthreads_count(int pred) { return pred; }
RSC_CUDA_STUB_FN int __syncthreads_and(int pred) { return pred; }
RSC_CUDA_STUB_FN int __syncthreads_or(int pred) { return pred; }
RSC_CUDA_STUB_FN void __syncwarp(unsigned int = 0xffffffffu) {
#if defined(RSC_CUDA_STUB_HOST)
#if defined(RSC_CUDA_STUB_EXECUTE)
  if (rsc_cuda_stub::fiber_block != nullptr) {
    rsc_cuda_stub::warp_exchange(0xffffffffu, 3, 0u);
    return;
  }
#endif
  rsc_cuda_stub::launch_syncwarp();
#endif
}
RSC_CUDA_STUB_FN void __threadfence() {}
RSC_CUDA_STUB_FN void __threadfence_block() {}
RSC_CUDA_STUB_FN void __threadfence_system() {}
RSC_CUDA_STUB_FN void __trap() {}
RSC_CUDA_STUB_FN void __brkpt() {}
RSC_CUDA_STUB_FN unsigned int __activemask() { return 0xffffffffu; }
RSC_CUDA_STUB_FN unsigned int __lanemask_lt() { return 0u; }
#if defined(RSC_CUDA_STUB_HOST) && defined(RSC_CUDA_STUB_EXECUTE)
#define RSC_CUDA_STUB_FIBERS 1
#endif

RSC_CUDA_STUB_FN unsigned int __ballot_sync(unsigned int mask, int pred) {
#if defined(RSC_CUDA_STUB_FIBERS)
  if (rsc_cuda_stub::fiber_block != nullptr) {
    const uint64_t* lanes =
        rsc_cuda_stub::warp_exchange(mask, 1, pred != 0 ? 1u : 0u);
    unsigned int votes = 0;
    for (unsigned int lane = 0; lane < 32u; ++lane) {
      if ((mask >> lane & 1u) != 0u && lanes[lane] != 0u) votes |= 1u << lane;
    }
    return votes;
  }
#endif
  (void)mask;
  return pred != 0 ? 1u : 0u;
}
RSC_CUDA_STUB_FN int __any_sync(unsigned int mask, int pred) {
  return __ballot_sync(mask, pred) != 0u;
}
RSC_CUDA_STUB_FN int __all_sync(unsigned int mask, int pred) {
  return __ballot_sync(mask, pred == 0) == 0u;
}

template <class T>
RSC_CUDA_STUB_FN T __shfl_sync(unsigned int mask, T value, int src, int = 32) {
#if defined(RSC_CUDA_STUB_FIBERS)
  if (rsc_cuda_stub::fiber_block != nullptr) {
    static_assert(sizeof(T) <= sizeof(uint64_t));
    if ((mask >> (src & 31) & 1u) == 0u) {
      rsc_cuda_stub::fiber_fail("shuffle source outside the mask");
    }
    uint64_t word = 0;
    __builtin_memcpy(&word, &value, sizeof(T));
    word = rsc_cuda_stub::warp_exchange(mask, 2, word)[src & 31];
    __builtin_memcpy(&value, &word, sizeof(T));
    return value;
  }
#endif
  (void)mask;
  (void)src;
  return value;
}
template <class T>
RSC_CUDA_STUB_FN T __shfl_up_sync(unsigned int, T value, unsigned int,
                                  int = 32) {
  return value;
}
template <class T>
RSC_CUDA_STUB_FN T __shfl_down_sync(unsigned int, T value, unsigned int,
                                    int = 32) {
  return value;
}
template <class T>
RSC_CUDA_STUB_FN T __shfl_xor_sync(unsigned int, T value, int, int = 32) {
  return value;
}
template <class T>
RSC_CUDA_STUB_FN T __ldg(const T* ptr) {
  return *ptr;
}
#endif

RSC_CUDA_STUB_DEVICE_ONLY int atomicAdd(int* address, int value) {
  const int old = *address;
  *address = old + value;
  return old;
}
RSC_CUDA_STUB_DEVICE_ONLY unsigned int atomicAdd(unsigned int* address,
                                        unsigned int value) {
  const unsigned int old = *address;
  *address = old + value;
  return old;
}
RSC_CUDA_STUB_DEVICE_ONLY unsigned long long atomicAdd(unsigned long long* address,
                                              unsigned long long value) {
  const unsigned long long old = *address;
  *address = old + value;
  return old;
}
RSC_CUDA_STUB_DEVICE_ONLY float atomicAdd(float* address, float value) {
  const float old = *address;
  *address = old + value;
  return old;
}
RSC_CUDA_STUB_DEVICE_ONLY double atomicAdd(double* address, double value) {
  const double old = *address;
  *address = old + value;
  return old;
}
RSC_CUDA_STUB_DEVICE_ONLY unsigned long long atomicAdd(unsigned long* address,
                                              unsigned long value) {
  const unsigned long old = *address;
  *address = old + value;
  return old;
}
RSC_CUDA_STUB_DEVICE_ONLY int atomicSub(int* address, int value) {
  return atomicAdd(address, -value);
}
RSC_CUDA_STUB_DEVICE_ONLY unsigned int atomicSub(unsigned int* address,
                                        unsigned int value) {
  const unsigned int old = *address;
  *address = old - value;
  return old;
}
RSC_CUDA_STUB_DEVICE_ONLY int atomicExch(int* address, int value) {
  const int old = *address;
  *address = value;
  return old;
}
RSC_CUDA_STUB_DEVICE_ONLY unsigned int atomicExch(unsigned int* address,
                                         unsigned int value) {
  const unsigned int old = *address;
  *address = value;
  return old;
}
RSC_CUDA_STUB_DEVICE_ONLY unsigned long long atomicExch(unsigned long long* address,
                                               unsigned long long value) {
  const unsigned long long old = *address;
  *address = value;
  return old;
}
RSC_CUDA_STUB_DEVICE_ONLY float atomicExch(float* address, float value) {
  const float old = *address;
  *address = value;
  return old;
}
RSC_CUDA_STUB_DEVICE_ONLY int atomicMax(int* address, int value) {
  const int old = *address;
  if (value > old) *address = value;
  return old;
}
RSC_CUDA_STUB_DEVICE_ONLY unsigned int atomicMax(unsigned int* address,
                                        unsigned int value) {
  const unsigned int old = *address;
  if (value > old) *address = value;
  return old;
}
RSC_CUDA_STUB_DEVICE_ONLY int atomicMin(int* address, int value) {
  const int old = *address;
  if (value < old) *address = value;
  return old;
}
RSC_CUDA_STUB_DEVICE_ONLY unsigned int atomicMin(unsigned int* address,
                                        unsigned int value) {
  const unsigned int old = *address;
  if (value < old) *address = value;
  return old;
}
RSC_CUDA_STUB_DEVICE_ONLY unsigned int atomicCAS(unsigned int* address,
                                        unsigned int compare,
                                        unsigned int value) {
  const unsigned int old = *address;
  if (old == compare) *address = value;
  return old;
}
RSC_CUDA_STUB_DEVICE_ONLY int atomicCAS(int* address, int compare, int value) {
  const int old = *address;
  if (old == compare) *address = value;
  return old;
}
RSC_CUDA_STUB_DEVICE_ONLY unsigned long long atomicCAS(unsigned long long* address,
                                              unsigned long long compare,
                                              unsigned long long value) {
  const unsigned long long old = *address;
  if (old == compare) *address = value;
  return old;
}
RSC_CUDA_STUB_DEVICE_ONLY unsigned int atomicAnd(unsigned int* address,
                                        unsigned int value) {
  const unsigned int old = *address;
  *address = old & value;
  return old;
}
RSC_CUDA_STUB_DEVICE_ONLY unsigned int atomicOr(unsigned int* address,
                                       unsigned int value) {
  const unsigned int old = *address;
  *address = old | value;
  return old;
}
RSC_CUDA_STUB_DEVICE_ONLY unsigned int atomicXor(unsigned int* address,
                                        unsigned int value) {
  const unsigned int old = *address;
  *address = old ^ value;
  return old;
}
