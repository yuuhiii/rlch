#include "rl_kernel.h"
#include "rl_phase.cuh"
#include "rsc/match_solve_phases.h"

namespace rsc::rl {

struct RoutePhase {
  static constexpr int32_t kResident = 16;
  static constexpr int32_t kPerArena = 1;
  static __device__ void run(const StepArgs& p, int32_t tick, int32_t thread,
                             int32_t threads) {
    (void)threads;
    route_arena(p, tick, thread);
  }
};

struct CarSolvePhase {
  static constexpr int32_t kResident = 8;
  static constexpr int32_t kPerArena = 2;
  static __device__ void run(const StepArgs& p, int32_t tick, int32_t thread,
                             int32_t threads) {
    (void)threads;
    solve_car(p, tick, thread);
  }
};

struct BallSolvePhase {
  static constexpr int32_t kResident = 8;
  static constexpr int32_t kPerArena = 1;
  static __device__ void run(const StepArgs& p, int32_t tick, int32_t thread,
                             int32_t threads) {
    (void)threads;
    solve_ball(p, tick, thread);
  }
};

struct MatchSolvePhase {
  static constexpr int32_t kResident = 4;
  static constexpr int32_t kPerArena = 1;
  static __device__ void run(const StepArgs& p, int32_t tick, int32_t thread,
                             int32_t threads) {
    (void)threads;
    solve_match(p, tick, thread);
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

cudaError_t launch_solve_phases(const StepArgs& p, int32_t tick,
                                cudaStream_t stream) {
  cudaError_t err = launch<RoutePhase>(p, tick, stream);
  if (err == cudaSuccess) err = launch<CarSolvePhase>(p, tick, stream);
  if (err == cudaSuccess) err = launch<BallSolvePhase>(p, tick, stream);
  if (err == cudaSuccess) err = launch<MatchSolvePhase>(p, tick, stream);
  return err;
}

}  // namespace rsc::rl
