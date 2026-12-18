#include "env_kernel.h"

namespace rsc::env {

namespace {

constexpr int32_t kBlockSize = 64;

__global__ void step_kernel(Arena* arenas, const float* controls, Shared shared,
                            int32_t count, int32_t ticks) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const car::Controls c = decode_controls(controls + i * kControlWidth);
  step_arena(arenas[i], c, shared, ticks);
}

__global__ void export_kernel(const Arena* arenas, float* out, int32_t count) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  export_state(arenas[i], out + i * kExportWidth);
}

__global__ void reset_1v1_kernel(Arena1v1* arenas, const uint8_t* mask,
                                 uint32_t seed, int32_t count) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  if (mask != nullptr && mask[i] == 0) return;
  const uint32_t mixed = seed ^ (static_cast<uint32_t>(i + 1) * 0x9e3779b9u);
  reset_1v1_kickoff(arenas[i], mixed);
}

__global__ void set_state_1v1_kernel(Arena1v1* arenas, const float* ball_in,
                                     const float* cars_in,
                                     const int32_t* flags_in,
                                     const float* pads_in, const uint8_t* mask,
                                     int32_t count) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  if (mask != nullptr && mask[i] == 0) return;
  Arena1v1& a = arenas[i];
  const float* b = ball_in + i * kExport1v1BallWidth;
  a.ball =
      ball::from_uu({b[0], b[1], b[2]}, {b[3], b[4], b[5]}, {b[6], b[7], b[8]});
  for (int32_t k = 0; k < 2; ++k) {
    const float* ci = cars_in + (i * 2 + k) * kExport1v1CarWidth;
    car::State s;
    s.pos = Vec3{ci[0], ci[1], ci[2]} * kUuToBt;
    s.vel = Vec3{ci[3], ci[4], ci[5]} * kUuToBt;
    s.ang_vel = Vec3{ci[6], ci[7], ci[8]};
    s.basis = {{ci[9], ci[10], ci[11]},
               {ci[12], ci[13], ci[14]},
               {ci[15], ci[16], ci[17]}};
    s.boost = ci[18];
    s.demo_respawn_timer = ci[19];
    if (flags_in != nullptr) {
      const int32_t f = flags_in[i * 2 + k];
      s.is_on_ground = (f & kFlagOnGround) != 0;
      s.has_jumped = (f & kFlagHasJumped) != 0;
      s.has_double_jumped = (f & kFlagHasDoubleJumped) != 0;
      s.has_flipped = (f & kFlagHasFlipped) != 0;
      s.is_flipping = (f & kFlagIsFlipping) != 0;
      s.is_jumping = (f & kFlagIsJumping) != 0;
      s.is_supersonic = (f & kFlagIsSupersonic) != 0;
      s.is_demoed = (f & kFlagIsDemoed) != 0;
      s.world_contact = (f & kFlagWorldContact) != 0;
    } else {
      s.is_supersonic =
          length2(s.vel) >= (2200.f * kUuToBt) * (2200.f * kUuToBt);
    }
    a.cars[k] = s;
  }
  if (pads_in != nullptr) {
    const float* p = pads_in + i * pads::kNumPads;
    for (int32_t j = 0; j < pads::kNumPads; ++j) {
      a.pads.cooldown[j] = p[j];
      a.pads.prev_locked[j] = 0;
    }
  }
  clear_1v1_events(a);
}

__global__ void step_1v1_kernel(Arena1v1* arenas, const float* controls,
                                Shared shared, unsigned long long* stats,
                                int32_t count, int32_t ticks) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float* base = controls + i * (2 * kControlWidth);
  const car::Controls ctrls[2] = {decode_controls(base),
                                  decode_controls(base + kControlWidth)};
  Arena1v1& a = arenas[i];
  step_1v1_arena(a, ctrls, shared, ticks);
  if (stats != nullptr) {
    if (a.goal > 0) atomicAdd(stats + kStatGoalsBlue, 1ull);
    if (a.goal < 0) atomicAdd(stats + kStatGoalsOrange, 1ull);
    if (a.touch[0] != 0)
      atomicAdd(stats + kStatTouchesBlue,
                static_cast<unsigned long long>(a.touch[0]));
    if (a.touch[1] != 0)
      atomicAdd(stats + kStatTouchesOrange,
                static_cast<unsigned long long>(a.touch[1]));
    if (a.bump[0] != 0)
      atomicAdd(stats + kStatBumpsBlue,
                static_cast<unsigned long long>(a.bump[0]));
    if (a.bump[1] != 0)
      atomicAdd(stats + kStatBumpsOrange,
                static_cast<unsigned long long>(a.bump[1]));
    if (a.demo[0] != 0)
      atomicAdd(stats + kStatDemosBlue,
                static_cast<unsigned long long>(a.demo[0]));
    if (a.demo[1] != 0)
      atomicAdd(stats + kStatDemosOrange,
                static_cast<unsigned long long>(a.demo[1]));
    if (a.pickup[0] != 0)
      atomicAdd(stats + kStatPickupsBlue,
                static_cast<unsigned long long>(a.pickup[0]));
    if (a.pickup[1] != 0)
      atomicAdd(stats + kStatPickupsOrange,
                static_cast<unsigned long long>(a.pickup[1]));
  }
}

__global__ void export_1v1_kernel(const Arena1v1* arenas, float* ball_out,
                                  float* cars_out, int32_t* flags_out,
                                  float* pads_out, int32_t* events_out,
                                  int32_t count) {
  const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  export_1v1_state(arenas[i], ball_out + i * kExport1v1BallWidth,
                   cars_out + i * 2 * kExport1v1CarWidth, flags_out + i * 2,
                   pads_out + i * pads::kNumPads,
                   events_out + i * kExport1v1EventWidth);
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

cudaError_t launch_reset_1v1(Arena1v1* arenas, const uint8_t* mask,
                             uint32_t seed, int32_t count,
                             cudaStream_t stream) {
  reset_1v1_kernel<<<blocks_for(count), kBlockSize, 0, stream>>>(arenas, mask,
                                                                 seed, count);
  return cudaGetLastError();
}

cudaError_t launch_set_state_1v1(Arena1v1* arenas, const float* ball_in,
                                 const float* cars_in, const int32_t* flags_in,
                                 const float* pads_in, const uint8_t* mask,
                                 int32_t count, cudaStream_t stream) {
  set_state_1v1_kernel<<<blocks_for(count), kBlockSize, 0, stream>>>(
      arenas, ball_in, cars_in, flags_in, pads_in, mask, count);
  return cudaGetLastError();
}

cudaError_t launch_step_1v1(Arena1v1* arenas, const float* controls,
                            const Shared& shared, unsigned long long* stats,
                            int32_t count, int32_t ticks, cudaStream_t stream) {
  step_1v1_kernel<<<blocks_for(count), kBlockSize, 0, stream>>>(
      arenas, controls, shared, stats, count, ticks);
  return cudaGetLastError();
}

cudaError_t launch_export_1v1(const Arena1v1* arenas, float* ball_out,
                              float* cars_out, int32_t* flags_out,
                              float* pads_out, int32_t* events_out,
                              int32_t count, cudaStream_t stream) {
  export_1v1_kernel<<<blocks_for(count), kBlockSize, 0, stream>>>(
      arenas, ball_out, cars_out, flags_out, pads_out, events_out, count);
  return cudaGetLastError();
}

}  // namespace rsc::env
