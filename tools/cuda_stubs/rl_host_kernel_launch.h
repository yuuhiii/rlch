#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace rsc_cuda_stub {

template <class F, class... Args>
inline void kernel_launch(dim3 grid, dim3 block, size_t shared_bytes,
                          cudaStream_t stream, F&& fn, Args&&... args) {
  static_assert(std::is_function_v<std::remove_reference_t<F>>,
                "kernel launch target must be a function");
  (void)shared_bytes;
  (void)stream;
#if defined(RSC_CUDA_STUB_EXECUTE)
  gridDim = grid;
  blockDim = block;
  for (unsigned int bz = 0; bz < grid.z; ++bz) {
    for (unsigned int by = 0; by < grid.y; ++by) {
      for (unsigned int bx = 0; bx < grid.x; ++bx) {
        for (unsigned int tz = 0; tz < block.z; ++tz) {
          for (unsigned int ty = 0; ty < block.y; ++ty) {
            for (unsigned int tx = 0; tx < block.x; ++tx) {
              blockIdx = dim3{bx, by, bz};
              threadIdx = dim3{tx, ty, tz};
              fn(args...);
            }
          }
        }
      }
    }
  }
#else
  (void)grid;
  (void)block;
  std::forward<F>(fn)(std::forward<Args>(args)...);
#endif
}

template <class F, class... Args>
inline void kernel_launch_warps(dim3 grid, dim3 block, size_t shared_bytes,
                                cudaStream_t stream, F&& fn, Args&&... args) {
  static_assert(std::is_function_v<std::remove_reference_t<F>>,
                "kernel launch target must be a function");
  (void)shared_bytes;
  (void)stream;
#if defined(RSC_CUDA_STUB_EXECUTE)
  gridDim = grid;
  blockDim = block;
  const unsigned int total = block.x * block.y * block.z;
  if (total == 0u) return;
  if (total == 1u) {
    for (unsigned int bz = 0; bz < grid.z; ++bz) {
      for (unsigned int by = 0; by < grid.y; ++by) {
        for (unsigned int bx = 0; bx < grid.x; ++bx) {
          blockIdx = dim3{bx, by, bz};
          threadIdx = dim3{0, 0, 0};
          fn(args...);
        }
      }
    }
    return;
  }
  rsc_cuda_stub::LaunchSyncState sync{};
  for (unsigned int warp = 0; warp < 8u; ++warp) {
    const unsigned int start = warp * 32u;
    if (total <= start) {
      sync.warp_threads[warp] = 0u;
    } else if (total - start < 32u) {
      sync.warp_threads[warp] = total - start;
    } else {
      sync.warp_threads[warp] = 32u;
    }
  }
  std::vector<std::thread> workers;
  workers.reserve(total);
  for (unsigned int tid = 0; tid < total; ++tid) {
    workers.emplace_back([&, tid]() {
      const unsigned int tx = tid % block.x;
      const unsigned int ty = (tid / block.x) % block.y;
      const unsigned int tz = tid / (block.x * block.y);
      threadIdx = dim3{tx, ty, tz};
      rsc_cuda_stub::launch_sync_state = &sync;
      for (unsigned int bz = 0; bz < grid.z; ++bz) {
        for (unsigned int by = 0; by < grid.y; ++by) {
          for (unsigned int bx = 0; bx < grid.x; ++bx) {
            blockIdx = dim3{bx, by, bz};
            fn(args...);
            rsc_cuda_stub::launch_syncthreads();
          }
        }
      }
    });
  }
  for (std::thread& worker : workers) worker.join();
#else
  (void)grid;
  (void)block;
  std::forward<F>(fn)(std::forward<Args>(args)...);
#endif
}

template <class F, class... Args>
inline void kernel_launch_fibers(dim3 grid, dim3 block, size_t shared_bytes,
                                 cudaStream_t stream, F&& fn, Args&&... args) {
  static_assert(std::is_function_v<std::remove_reference_t<F>>,
                "kernel launch target must be a function");
  (void)shared_bytes;
  (void)stream;
#if defined(RSC_CUDA_STUB_EXECUTE)
  if (block.x % 32u != 0u || block.x > 256u || block.y != 1u || block.z != 1u) {
    fiber_fail("block shape must be whole warps in x");
  }
  gridDim = grid;
  blockDim = block;
  auto body = [&]() { fn(args...); };
  FiberBlock state;
  state.scheduler = ConvertThreadToFiber(nullptr);
  if (state.scheduler == nullptr) fiber_fail("ConvertThreadToFiber failed");
  state.body = [](void* arg) { (*static_cast<decltype(body)*>(arg))(); };
  state.body_arg = &body;
  fiber_block = &state;
  for (unsigned int tid = 0; tid < block.x; ++tid) {
    void* fiber =
        CreateFiberEx(size_t{1} << 16, size_t{1} << 20, 0, fiber_main, nullptr);
    if (fiber == nullptr) fiber_fail("CreateFiberEx failed");
    state.fibers.push_back(fiber);
  }
  for (unsigned int bx = 0; bx < grid.x; ++bx) {
    blockIdx = dim3{bx, 0, 0};
    run_fiber_block(state,
                    [](unsigned int tid) { threadIdx = dim3{tid, 0, 0}; });
  }
  fiber_block = nullptr;
  for (void* fiber : state.fibers) DeleteFiber(fiber);
  ConvertFiberToThread();
#else
  (void)grid;
  (void)block;
  std::forward<F>(fn)(std::forward<Args>(args)...);
#endif
}

}  // namespace rsc_cuda_stub
