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
constexpr float kGoalThresholdYUu = 5124.25f + 91.25f;
constexpr float kBallKickoffZUu = 92.75f;
constexpr int32_t kExport1v1BallWidth = 9;
constexpr int32_t kExport1v1CarWidth = 20;
constexpr int32_t kExport1v1EventWidth = 7;

enum CarFlagBits : int32_t {
  kFlagOnGround = 1 << 0,
  kFlagHasJumped = 1 << 1,
  kFlagHasDoubleJumped = 1 << 2,
  kFlagHasFlipped = 1 << 3,
  kFlagIsFlipping = 1 << 4,
  kFlagIsJumping = 1 << 5,
  kFlagIsSupersonic = 1 << 6,
  kFlagIsDemoed = 1 << 7,
  kFlagWorldContact = 1 << 8,
};

struct Arena1v1 {
  ball::BallState ball;
  car::State cars[2];
  pads::PadState pads;
  uint32_t tick = 2;
  uint32_t rng_state = 1;
  int32_t goal = 0;
  int32_t touch[2] = {0, 0};
  int32_t bump[2] = {0, 0};
  int32_t demo[2] = {0, 0};
  int32_t pickup[2] = {0, 0};
};

constexpr int32_t kArena1v1Words =
    static_cast<int32_t>(sizeof(Arena1v1) / sizeof(uint32_t));
static_assert(sizeof(Arena1v1) == static_cast<size_t>(kArena1v1Words) * 4);
static_assert(alignof(Arena1v1) >= alignof(uint32_t));

struct Arena1v1Soa {
  uint32_t* words = nullptr;
  int32_t capacity = 0;
};

struct alignas(Arena1v1) Arena1v1Raw {
  uint32_t words[kArena1v1Words];
};

RSC_HD inline Arena1v1& raw_arena(Arena1v1Raw& raw) {
  return *reinterpret_cast<Arena1v1*>(raw.words);
}

RSC_HD inline void load_arena1v1(const Arena1v1Soa& soa, int32_t i,
                                 Arena1v1& out) {
  uint32_t* dst = reinterpret_cast<uint32_t*>(&out);
#if defined(__CUDACC__)
#pragma unroll 1
#endif
  for (int32_t w = 0; w < kArena1v1Words; ++w) {
    dst[w] = soa.words[w * soa.capacity + i];
  }
}

RSC_HD inline void store_arena1v1(const Arena1v1Soa& soa, int32_t i,
                                  const Arena1v1& a) {
  const uint32_t* src = reinterpret_cast<const uint32_t*>(&a);
#if defined(__CUDACC__)
#pragma unroll 1
#endif
  for (int32_t w = 0; w < kArena1v1Words; ++w) {
    soa.words[w * soa.capacity + i] = src[w];
  }
}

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

RSC_HD inline uint32_t xorshift32(uint32_t& state) {
  uint32_t x = state != 0 ? state : 0x9e3779b9u;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  state = x;
  return x;
}

RSC_HD inline void reset_1v1_kickoff(Arena1v1& a, uint32_t seed) {
  const float kx[5] = {-2048.f, 2048.f, -256.f, 256.f, 0.f};
  const float ky[5] = {-2560.f, -2560.f, -3840.f, -3840.f, -4608.f};
  const float kyaw[5] = {0.78539816f, 2.3561945f, 1.5707963f, 1.5707963f,
                         1.5707963f};
  a = Arena1v1{};
  a.rng_state = seed != 0 ? seed : 1u;
  const uint32_t slot = xorshift32(a.rng_state) % 5u;
  a.ball = ball::from_uu({0.f, 0.f, kBallKickoffZUu}, {}, {});
  for (int32_t k = 0; k < 2; ++k) {
    const float sign = k == 0 ? 1.f : -1.f;
    const float yaw = k == 0 ? kyaw[slot] : kyaw[slot] + 3.14159265f;
    const float c = std::cos(yaw);
    const float s = std::sin(yaw);
    a.cars[k].pos = Vec3{kx[slot] * sign, ky[slot] * sign, 17.f} * kUuToBt;
    a.cars[k].basis = {{c, s, 0.f}, {-s, c, 0.f}, {0.f, 0.f, 1.f}};
    a.cars[k].boost = 100.f / 3.f;
  }
}

RSC_HD inline int32_t check_goal_1v1(const ball::BallState& b) {
  const float by = b.pos.y * kBtToUu;
  if (by > kGoalThresholdYUu) return 1;
  if (by < -kGoalThresholdYUu) return -1;
  return 0;
}

RSC_HD inline void clear_1v1_events(Arena1v1& a) {
  a.goal = 0;
  for (int32_t k = 0; k < 2; ++k) {
    a.touch[k] = 0;
    a.bump[k] = 0;
    a.demo[k] = 0;
    a.pickup[k] = 0;
  }
}

RSC_HD inline void step_1v1_tick(Arena1v1& a, const car::Controls controls[2],
                                 const Shared& sh) {
  pads::PadLocks locks;
  pads::pre_tick(a.pads, locks, kDt);
  const float pre_boost[2] = {a.cars[0].boost, a.cars[1].boost};
  pair::StepEvents ev;
  const uint32_t seed = xorshift32(a.rng_state);
  pair::step_1v1(a.ball, a.cars, controls, sh.cfg, sh.arena, sh.bp, a.tick,
                 seed, ev);
  pads::CarRef refs[2] = {{&a.cars[0], 1u, a.cars[0].is_demoed},
                          {&a.cars[1], 2u, a.cars[1].is_demoed}};
  pads::check_car(*sh.layout, a.pads, locks, 0, refs[0], sh.cfg);
  pads::check_car(*sh.layout, a.pads, locks, 1, refs[1], sh.cfg);
  pads::post_tick(a.pads, locks, refs, 2);
  for (int32_t k = 0; k < 2; ++k) {
    a.touch[k] += ev.touch[k] ? 1 : 0;
    a.bump[k] += ev.bump[k] ? 1 : 0;
    a.demo[k] += ev.demo[k] ? 1 : 0;
    a.pickup[k] += a.cars[k].boost > pre_boost[k] ? 1 : 0;
  }
  const int32_t g = check_goal_1v1(a.ball);
  if (a.goal == 0 && g != 0) a.goal = g;
  ++a.tick;
}

RSC_HD inline void step_1v1_ticks(Arena1v1& a, const car::Controls controls[2],
                                  const Shared& sh, int32_t ticks) {
  for (int32_t i = 0; i < ticks; ++i) step_1v1_tick(a, controls, sh);
}

RSC_HD inline void step_1v1_arena(Arena1v1& a, const car::Controls controls[2],
                                  const Shared& sh, int32_t ticks) {
  clear_1v1_events(a);
  step_1v1_ticks(a, controls, sh, ticks);
}

RSC_HD inline bool ball_world_contact_free(const ball::BallState& b,
                                           const Shared& sh) {
  const float threshold = ball::breaking_threshold();
  const float r = ball::kRadius + threshold;
  const float kx = 4096.f * kUuToBt;
  const float kz = 2048.f * kUuToBt;
  if (b.pos.z <= r || b.pos.z >= kz - r || b.pos.x <= -kx + r ||
      b.pos.x >= kx - r) {
    return false;
  }
  const ball::GatherBoxes g = ball::gather_boxes(b.pos);
  const Vec3 eps = {1e-4f, 1e-4f, 1e-4f};
  bool hit = false;
  if (for_grid_aabb_any(
          sh.arena.grid, g.qlo, g.qhi,
          [&](int32_t tri_index) {
            const Tri& t = sh.arena.tris[tri_index];
            const Vec3 lo = vmin(vmin(t.a, t.b), t.c);
            const Vec3 hi = vmax(vmax(t.a, t.b), t.c);
            return boxes_overlap(lo, hi, g.qlo - eps, g.qhi + eps);
          },
          hit)) {
    return !hit;
  }
#if !defined(__CUDACC__)
  uint8_t pairs[kMaxPairs];
  const int32_t num_pairs = find_pairs(sh.bp, g.bplo, g.bphi, pairs);
  for (int32_t slot = 0; slot < num_pairs; ++slot) {
    const int32_t index = pairs[slot];
    if (index >= sh.bp.num_meshes) continue;
    bool touching = false;
    walk_mesh_leaves(sh.arena.meshes[index], sh.arena.subtrees, sh.arena.leaves,
                     g.qlo, g.qhi, [&](int32_t tri_index) {
                       if (touching) return;
                       const Tri& t = sh.arena.tris[tri_index];
                       const Vec3 lo = vmin(vmin(t.a, t.b), t.c);
                       const Vec3 hi = vmax(vmax(t.a, t.b), t.c);
                       if (boxes_overlap(lo, hi, g.qlo - eps, g.qhi + eps))
                         touching = true;
                     });
    if (touching) return false;
  }
#endif
  return true;
}

RSC_HD inline bool car_aabb_world_contact_free(Vec3 alo, Vec3 ahi,
                                               float threshold,
                                               const Shared& sh) {
  const Vec3 pad = {threshold, threshold, threshold};
  const Vec3 lo = alo - pad;
  const Vec3 hi = ahi + pad;
  const float kx = 4096.f * kUuToBt;
  const float kz = 2048.f * kUuToBt;
  if (lo.z <= 0.f || hi.z >= kz || lo.x <= -kx || hi.x >= kx) return false;
  const Vec3 eps = {1e-4f, 1e-4f, 1e-4f};
  bool hit = false;
  if (for_grid_aabb_any(
          sh.arena.grid, lo, hi,
          [&](int32_t tri_index) {
            const Tri& t = sh.arena.tris[tri_index];
            if (world::is_flat_plane_tri(t)) return false;
            const Vec3 tlo = vmin(vmin(t.a, t.b), t.c);
            const Vec3 thi = vmax(vmax(t.a, t.b), t.c);
            return boxes_overlap(tlo, thi, lo - eps, hi + eps);
          },
          hit)) {
    return !hit;
  }
#if !defined(__CUDACC__)
  uint8_t pairs[kMaxStatics];
  const int32_t num_pairs = find_pairs(sh.bp, lo, hi, pairs);
  for (int32_t slot = 0; slot < num_pairs; ++slot) {
    const int32_t index = pairs[slot];
    if (index >= sh.bp.num_meshes) continue;
    bool touching = false;
    walk_mesh_leaves(sh.arena.meshes[index], sh.arena.subtrees, sh.arena.leaves,
                     lo, hi, [&](int32_t tri_index) {
                       if (touching) return;
                       const Tri& t = sh.arena.tris[tri_index];
                       if (world::is_flat_plane_tri(t)) return;
                       const Vec3 tlo = vmin(vmin(t.a, t.b), t.c);
                       const Vec3 thi = vmax(vmax(t.a, t.b), t.c);
                       if (boxes_overlap(tlo, thi, lo - eps, hi + eps))
                         touching = true;
                     });
    if (touching) return false;
  }
#endif
  return true;
}

RSC_HD inline bool car_world_contact_free(const car::State& s,
                                          const car::Config& cfg,
                                          const Shared& sh) {
  Vec3 lo;
  Vec3 hi;
  car::aabb(s, cfg, lo, hi);
  return car_aabb_world_contact_free(lo, hi, world::car_breaking_threshold(cfg),
                                     sh);
}

RSC_HD inline bool hot_tick_eligible(const Arena1v1& a, const Shared& sh) {
  if (a.cars[0].is_demoed || a.cars[1].is_demoed) return false;
  const car::BoxDims dims = car::box_dims(sh.cfg);
  const float car_thresh = dims.margin + 0.04f;
  const float ball_reach = ball::kRadius + dims.margin + length(dims.core) +
                           ball::breaking_threshold() + 0.4f;
  const Vec3 car_offset = sh.cfg.hitbox_offset * kUuToBt;
  Vec3 clo[2];
  Vec3 chi[2];
#if defined(__CUDACC__)
#pragma unroll 1
#endif
  for (int32_t k = 0; k < 2; ++k) {
    const Vec3 center = a.cars[k].pos + car::apply(a.cars[k].basis, car_offset);
    if (length2(a.ball.pos - center) <= ball_reach * ball_reach) return false;
    car::aabb(a.cars[k], sh.cfg, clo[k], chi[k]);
    if (!car_aabb_world_contact_free(clo[k], chi[k], car_thresh, sh)) {
      return false;
    }
  }
  const Vec3 pad = {0.4f, 0.4f, 0.4f};
  if (boxes_overlap(clo[0] - pad, chi[0] + pad, clo[1] - pad, chi[1] + pad)) {
    return false;
  }
  if (!ball::is_asleep(a.ball) && !ball_world_contact_free(a.ball, sh)) {
    return false;
  }
  return true;
}

RSC_HD inline bool step_1v1_tick_hot(Arena1v1& a,
                                     const car::Controls controls[2],
                                     const Shared& sh) {
  constexpr float dt = 1.f / 120.f;
  if (!hot_tick_eligible(a, sh)) return false;
  pads::PadLocks locks;
  pads::pre_tick(a.pads, locks, kDt);
  const float pre_boost[2] = {a.cars[0].boost, a.cars[1].boost};
  a.rng_state = xorshift32(a.rng_state);
#if defined(__CUDACC__)
#pragma unroll 1
#endif
  for (int32_t k = 0; k < 2; ++k) {
    car::Forces f;
    car::pre_tick(a.cars[k], controls[k], sh.cfg, sh.arena, dt, f, nullptr,
                  nullptr);
    car::integrate_free(a.cars[k], sh.cfg, f, dt);
  }
  if (!ball::is_asleep(a.ball)) {
    ball::apply_drag(a.ball);
    a.ball.vel.z += ball::kGravityZ * kUuToBt * ball::kDt;
    a.ball.pos = a.ball.pos + a.ball.vel * ball::kDt;
    ball::finish_tick(a.ball);
  }
  pads::CarRef refs[2] = {{&a.cars[0], 1u, false}, {&a.cars[1], 2u, false}};
  pads::check_car(*sh.layout, a.pads, locks, 0, refs[0], sh.cfg);
  pads::check_car(*sh.layout, a.pads, locks, 1, refs[1], sh.cfg);
  pads::post_tick(a.pads, locks, refs, 2);
#if defined(__CUDACC__)
#pragma unroll 1
#endif
  for (int32_t k = 0; k < 2; ++k) {
    a.pickup[k] += a.cars[k].boost > pre_boost[k] ? 1 : 0;
  }
  const int32_t g = check_goal_1v1(a.ball);
  if (a.goal == 0 && g != 0) a.goal = g;
  ++a.tick;
  return true;
}

RSC_HD inline int32_t step_1v1_hot_progress(Arena1v1& a,
                                            const car::Controls controls[2],
                                            const Shared& sh, int32_t ticks) {
  clear_1v1_events(a);
  if (ticks > 255) return 0;
  for (int32_t i = 0; i < ticks; ++i) {
    if (!step_1v1_tick_hot(a, controls, sh)) return i;
  }
  return ticks;
}

RSC_HD inline bool step_1v1_hot(Arena1v1& a, const car::Controls controls[2],
                                const Shared& sh, int32_t ticks) {
  return step_1v1_hot_progress(a, controls, sh, ticks) == ticks;
}

RSC_HD inline int32_t encode_car_flags(const car::State& c) {
  int32_t f = 0;
  if (c.is_on_ground) f |= kFlagOnGround;
  if (c.has_jumped) f |= kFlagHasJumped;
  if (c.has_double_jumped) f |= kFlagHasDoubleJumped;
  if (c.has_flipped) f |= kFlagHasFlipped;
  if (c.is_flipping) f |= kFlagIsFlipping;
  if (c.is_jumping) f |= kFlagIsJumping;
  if (c.is_supersonic) f |= kFlagIsSupersonic;
  if (c.is_demoed) f |= kFlagIsDemoed;
  if (c.world_contact) f |= kFlagWorldContact;
  return f;
}

RSC_HD inline void export_1v1_state(const Arena1v1& a, float* ball_out,
                                    float* cars_out, int32_t* flags_out,
                                    float* pads_out, int32_t* events_out) {
  const Vec3 bp = a.ball.pos * kBtToUu;
  const Vec3 bv = a.ball.vel * kBtToUu;
  ball_out[0] = bp.x;
  ball_out[1] = bp.y;
  ball_out[2] = bp.z;
  ball_out[3] = bv.x;
  ball_out[4] = bv.y;
  ball_out[5] = bv.z;
  ball_out[6] = a.ball.ang_vel.x;
  ball_out[7] = a.ball.ang_vel.y;
  ball_out[8] = a.ball.ang_vel.z;
  for (int32_t k = 0; k < 2; ++k) {
    const car::State& c = a.cars[k];
    float* co = cars_out + k * kExport1v1CarWidth;
    const Vec3 cp = c.pos * kBtToUu;
    const Vec3 cv = c.vel * kBtToUu;
    co[0] = cp.x;
    co[1] = cp.y;
    co[2] = cp.z;
    co[3] = cv.x;
    co[4] = cv.y;
    co[5] = cv.z;
    co[6] = c.ang_vel.x;
    co[7] = c.ang_vel.y;
    co[8] = c.ang_vel.z;
    co[9] = c.basis.c0.x;
    co[10] = c.basis.c0.y;
    co[11] = c.basis.c0.z;
    co[12] = c.basis.c1.x;
    co[13] = c.basis.c1.y;
    co[14] = c.basis.c1.z;
    co[15] = c.basis.c2.x;
    co[16] = c.basis.c2.y;
    co[17] = c.basis.c2.z;
    co[18] = c.boost;
    co[19] = c.demo_respawn_timer;
    flags_out[k] = encode_car_flags(c);
  }
  for (int32_t p = 0; p < pads::kNumPads; ++p) pads_out[p] = a.pads.cooldown[p];
  events_out[0] = a.goal;
  events_out[1] = a.touch[0];
  events_out[2] = a.touch[1];
  events_out[3] = a.bump[0];
  events_out[4] = a.bump[1];
  events_out[5] = a.demo[0];
  events_out[6] = a.demo[1];
}

}  // namespace rsc::env
