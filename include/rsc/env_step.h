#pragma once

#include <cstdint>

#include "rsc/arena_view.h"
#include "rsc/ball_car.h"
#include "rsc/boost_pads.h"
#include "rsc/broadphase_view.h"
#include "rsc/car_drive.h"
#include "rsc/hd.h"

namespace rsc::env {

constexpr float kDt = 1.f / 120.f;
constexpr uint32_t kCarId = 1;
constexpr int32_t kControlWidth = 8;
constexpr int32_t kExportWidth = 13;

struct Arena {
  ball::BallState ball;
  car::State car;
  pads::PadState pads;
  uint32_t tick = 2;
};

struct Shared {
  ArenaView arena;
  BroadphaseView bp;
  const pads::PadLayout* layout = nullptr;
  car::Config cfg;
};

RSC_HD inline car::Controls decode_controls(const float* v) {
  car::Controls c;
  c.throttle = v[0];
  c.steer = v[1];
  c.pitch = v[2];
  c.yaw = v[3];
  c.roll = v[4];
  c.jump = v[5] > 0.5f;
  c.boost = v[6] > 0.5f;
  c.handbrake = v[7] > 0.5f;
  return c;
}

RSC_HD inline void step_tick(Arena& a, const car::Controls& c,
                             const Shared& sh) {
  ball::ContactList list;
  pads::PadLocks locks;
  pads::pre_tick(a.pads, locks, kDt);
  pair::step(a.ball, a.car, c, sh.cfg, sh.arena, sh.bp, list, a.tick);
  pads::CarRef ref = {&a.car, kCarId, false};
  pads::check_car(*sh.layout, a.pads, locks, 0, ref, sh.cfg);
  pads::post_tick(a.pads, locks, &ref, 1);
  ++a.tick;
}

RSC_HD inline void step_arena(Arena& a, const car::Controls& c,
                              const Shared& sh, int32_t ticks) {
  for (int32_t i = 0; i < ticks; ++i) step_tick(a, c, sh);
}

RSC_HD inline void export_state(const Arena& a, float* out) {
  const Vec3 bp = a.ball.pos * kBtToUu;
  const Vec3 bv = a.ball.vel * kBtToUu;
  const Vec3 cp = a.car.pos * kBtToUu;
  const Vec3 cv = a.car.vel * kBtToUu;
  out[0] = bp.x;
  out[1] = bp.y;
  out[2] = bp.z;
  out[3] = bv.x;
  out[4] = bv.y;
  out[5] = bv.z;
  out[6] = cp.x;
  out[7] = cp.y;
  out[8] = cp.z;
  out[9] = cv.x;
  out[10] = cv.y;
  out[11] = cv.z;
  out[12] = a.car.boost;
}

}  // namespace rsc::env
