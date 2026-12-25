#include "rl_kernel.h"
#include "rl_phase.cuh"
#include "rsc/match_phases.h"

namespace rsc::rl {

struct AdvancePhase {
  static constexpr int32_t kResident = 8;
  static constexpr int32_t kPerArena = 1;
  static __device__ void run(const StepArgs& p, int32_t tick, int32_t thread,
                             int32_t threads) {
    (void)threads;
    advance_arena(p, tick, thread);
  }
};

struct RayPhase {
  static constexpr int32_t kResident = 16;
  static constexpr int32_t kPerArena = 2;
  static __device__ void run(const StepArgs& p, int32_t tick, int32_t thread,
                             int32_t threads) {
    scan_rays(p, tick, thread, threads);
  }
};

struct DrivePhase {
  static constexpr int32_t kResident = 8;
  static constexpr int32_t kPerArena = 1;
  static __device__ void run(const StepArgs& p, int32_t tick, int32_t thread,
                             int32_t threads) {
    (void)tick;
    (void)threads;
    drive_arena(p, thread);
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

cudaError_t launch_move_phases(const StepArgs& p, int32_t tick,
                               cudaStream_t stream) {
  cudaError_t err = launch<AdvancePhase>(p, tick, stream);
  if (err != cudaSuccess || tick == p.ticks) return err;
  err = launch<RayPhase>(p, tick, stream);
  if (err == cudaSuccess) err = launch<DrivePhase>(p, tick, stream);
  return err;
}

}  // namespace rsc::rl
