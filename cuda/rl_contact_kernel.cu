#include "rl_kernel.h"
#include "rl_phase.cuh"
#include "rsc/match_contact_phases.h"

namespace rsc::rl {

struct TouchPhase {
  static constexpr int32_t kResident = 8;
  static constexpr int32_t kPerArena = 1;
  static __device__ void run(const StepArgs& p, int32_t tick, int32_t thread,
                             int32_t threads) {
    (void)threads;
    touch_arena(p, tick, thread);
  }
};

struct FilterPhase {
  static constexpr int32_t kResident = 16;
  static constexpr int32_t kPerArena = 2;
  static __device__ void run(const StepArgs& p, int32_t tick, int32_t thread,
                             int32_t threads) {
    filter_tris(p, tick, thread, threads);
  }
};

struct TrianglePhase {
  static constexpr int32_t kResident = 8;
  static constexpr int32_t kPerArena = 2;
  static __device__ void run(const StepArgs& p, int32_t tick, int32_t thread,
                             int32_t threads) {
    (void)threads;
    collide_tris(p, tick, thread);
  }
};

struct PairPhase {
  static constexpr int32_t kResident = 8;
  static constexpr int32_t kPerArena = 1;
  static __device__ void run(const StepArgs& p, int32_t tick, int32_t thread,
                             int32_t threads) {
    (void)threads;
    collide_pair(p, tick, thread);
  }
};

struct BallPhase {
  static constexpr int32_t kResident = 8;
  static constexpr int32_t kPerArena = 1;
  static __device__ void run(const StepArgs& p, int32_t tick, int32_t thread,
                             int32_t threads) {
    (void)threads;
    collide_ball(p, tick, thread);
  }
};

namespace {

template <class Phase>
cudaError_t launch(const StepArgs& p, int32_t tick, cudaStream_t stream) {
  rl_phase_kernel<Phase>
      <<<phase_blocks<Phase>(p), kPhaseBlock, 0, stream>>>(p, tick);
  return cudaGetLastError();
}

}  // namespace

cudaError_t launch_contact_phases(const StepArgs& p, int32_t tick,
                                  cudaStream_t stream) {
  cudaError_t err = launch<TouchPhase>(p, tick, stream);
  if (err == cudaSuccess) err = launch<FilterPhase>(p, tick, stream);
  if (err == cudaSuccess) err = launch<TrianglePhase>(p, tick, stream);
  if (err == cudaSuccess) err = launch<PairPhase>(p, tick, stream);
  if (err == cudaSuccess) err = launch<BallPhase>(p, tick, stream);
  return err;
}

}  // namespace rsc::rl
