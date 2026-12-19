#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "rsc/arena_view.h"
#include "rsc/ball_car.h"
#include "rsc/boost_pads.h"
#include "rsc/broadphase_view.h"
#include "rsc/car_drive.h"
#include "rsc/env_types.h"
#include "rsc/hd.h"

namespace rsc::env {

RSC_HD inline car::Controls decode_controls(const float *v) {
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

RSC_HD inline void step_tick(Arena &a, const car::Controls &c,
                             const Shared &sh) {
  ball::ContactList list;
  pads::PadLocks locks;
  pads::pre_tick(a.pads, locks, kDt);
  pair::step(a.ball, a.car, c, sh.cfg, sh.arena, sh.bp, list, a.tick);
  pads::CarRef ref = {&a.car, kCarId, false};
  pads::check_car(*sh.layout, a.pads, locks, 0, ref, sh.cfg);
  pads::post_tick(a.pads, locks, &ref, 1);
  ++a.tick;
}

RSC_HD inline void step_arena(Arena &a, const car::Controls &c,
                              const Shared &sh, int32_t ticks) {
  for (int32_t i = 0; i < ticks; ++i)
    step_tick(a, c, sh);
}

RSC_HD inline void export_state(const Arena &a, float *out) {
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

RSC_HD inline uint32_t xorshift32(uint32_t &state) {
  uint32_t x = state != 0 ? state : 0x9e3779b9u;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  state = x;
  return x;
}

template <int32_t C>
RSC_HD inline void reset_match_kickoff(ArenaMatch<C> &a, uint32_t seed,
                                       int32_t num_blue, int32_t num_cars) {
  const float kx[5] = {-2048.f, 2048.f, -256.f, 256.f, 0.f};
  const float ky[5] = {-2560.f, -2560.f, -3840.f, -3840.f, -4608.f};
  const float kyaw[5] = {0.78539816f, 2.3561945f, 1.5707963f, 1.5707963f,
                         1.5707963f};
  a = ArenaMatch<C>{};
  a.mode = pack_mode(num_blue, num_cars - num_blue);
  a.rng_state = seed != 0 ? seed : 1u;
  a.ball = ball::from_uu({0.f, 0.f, kBallKickoffZUu}, {}, {});
  if (num_blue == 1 && num_cars == 2) {
    const uint32_t slot = xorshift32(a.rng_state) % 5u;
    for (int32_t k = 0; k < 2; ++k) {
      const float sign = k == 0 ? 1.f : -1.f;
      const float yaw = k == 0 ? kyaw[slot] : kyaw[slot] + 3.14159265f;
      const float c = std::cos(yaw);
      const float s = std::sin(yaw);
      a.cars[k].pos = Vec3{kx[slot] * sign, ky[slot] * sign, 17.f} * kUuToBt;
      a.cars[k].basis = {{c, s, 0.f}, {-s, c, 0.f}, {0.f, 0.f, 1.f}};
      a.cars[k].boost = 100.f / 3.f;
    }
    return;
  }
  uint8_t slots[5] = {0, 1, 2, 3, 4};
  for (int32_t i = 4; i > 0; --i) {
    const int32_t j = static_cast<int32_t>(xorshift32(a.rng_state) %
                                           static_cast<uint32_t>(i + 1));
    const uint8_t tmp = slots[i];
    slots[i] = slots[j];
    slots[j] = tmp;
  }
  for (int32_t k = 0; k < num_cars; ++k) {
    const bool blue = k < num_blue;
    const int32_t team_idx = blue ? k : (k - num_blue);
    const uint8_t sl = slots[team_idx % 5];
    const float sign = blue ? 1.f : -1.f;
    const float yaw = blue ? kyaw[sl] : kyaw[sl] + 3.14159265f;
    const float c = std::cos(yaw);
    const float s = std::sin(yaw);
    a.cars[k].pos = Vec3{kx[sl] * sign, ky[sl] * sign, 17.f} * kUuToBt;
    a.cars[k].basis = {{c, s, 0.f}, {-s, c, 0.f}, {0.f, 0.f, 1.f}};
    a.cars[k].boost = 100.f / 3.f;
  }
}

RSC_HD inline void reset_1v1_kickoff(Arena1v1 &a, uint32_t seed) {
  reset_match_kickoff<2>(a, seed, 1, 2);
}

RSC_HD inline int32_t check_goal_1v1(const ball::BallState &b) {
  const float by = b.pos.y * kBtToUu;
  if (by > kGoalThresholdYUu)
    return 1;
  if (by < -kGoalThresholdYUu)
    return -1;
  return 0;
}

template <int32_t C>
RSC_HD inline void clear_match_events(ArenaMatch<C> &a, int32_t num_cars) {
  a.goal = 0;
  for (int32_t k = 0; k < num_cars; ++k) {
    a.touch[k] = 0;
    a.bump[k] = 0;
    a.demo[k] = 0;
    a.pickup[k] = 0;
  }
}

RSC_HD inline void clear_1v1_events(Arena1v1 &a) {
  clear_match_events<2>(a, 2);
}

template <int32_t C>
RSC_HD inline void
step_match_tick(ArenaMatch<C> &a, const car::Controls controls[C],
                const Shared &sh, int32_t num_blue, int32_t num_cars) {
  pads::PadLocksT<C> locks;
  pads::pre_tick(a.pads, locks, kDt);
  float pre_boost[C];
  for (int32_t k = 0; k < num_cars; ++k)
    pre_boost[k] = a.cars[k].boost;
  pair::StepEventsT<C> ev;
  const uint32_t seed = xorshift32(a.rng_state);
  pair::step_match<C>(a.ball, a.cars, controls, sh.cfg, sh.arena, sh.bp, a.tick,
                      seed, num_blue, num_cars, ev);
  pads::CarRef refs[C];
  for (int32_t k = 0; k < num_cars; ++k) {
    refs[k] = {&a.cars[k], static_cast<uint32_t>(k + 1), a.cars[k].is_demoed};
    pads::check_car(*sh.layout, a.pads, locks, k, refs[k], sh.cfg);
  }
  pads::post_tick(a.pads, locks, refs, num_cars);
  for (int32_t k = 0; k < num_cars; ++k) {
    a.touch[k] += ev.touch[k] ? 1 : 0;
    a.bump[k] += ev.bump[k] ? 1 : 0;
    a.demo[k] += ev.demo[k] ? 1 : 0;
    a.pickup[k] += a.cars[k].boost > pre_boost[k] ? 1 : 0;
  }
  const int32_t g = check_goal_1v1(a.ball);
  if (a.goal == 0 && g != 0)
    a.goal = g;
  ++a.tick;
}

template <int32_t C>
RSC_HD inline void step_match_ticks(ArenaMatch<C> &a,
                                    const car::Controls controls[C],
                                    const Shared &sh, int32_t ticks,
                                    int32_t num_blue, int32_t num_cars) {
  for (int32_t i = 0; i < ticks; ++i)
    step_match_tick<C>(a, controls, sh, num_blue, num_cars);
}

RSC_HD inline void step_1v1_tick(Arena1v1 &a, const car::Controls controls[2],
                                 const Shared &sh) {
  step_match_tick<2>(a, controls, sh, 1, 2);
}

RSC_HD inline void step_1v1_ticks(Arena1v1 &a, const car::Controls controls[2],
                                  const Shared &sh, int32_t ticks) {
  step_match_ticks<2>(a, controls, sh, ticks, 1, 2);
}

RSC_HD inline void step_1v1_arena(Arena1v1 &a, const car::Controls controls[2],
                                  const Shared &sh, int32_t ticks) {
  clear_1v1_events(a);
  step_1v1_ticks(a, controls, sh, ticks);
}

RSC_HD inline bool ball_world_contact_free(const ball::BallState &b,
                                           const Shared &sh) {
  const float threshold = ball::breaking_threshold();
  const float r = ball::kRadius + threshold;
  const float kx = 4096.f * kUuToBt;
  const float kz = 2048.f * kUuToBt;
  if (b.pos.z <= r || b.pos.z >= kz - r || b.pos.x <= -kx + r ||
      b.pos.x >= kx - r) {
    return false;
  }
  const ball::GatherBoxes g = ball::gather_boxes(b.pos);
  if (interior_contains(sh.ball_free, g.qlo, g.qhi))
    return true;
  const Vec3 eps = {1e-4f, 1e-4f, 1e-4f};
  bool hit = false;
  if (for_grid_aabb_any(
          sh.arena.grid, g.qlo, g.qhi,
          [&](int32_t tri_index) {
            const Tri &t = sh.arena.tris[tri_index];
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
    if (index >= sh.bp.num_meshes)
      continue;
    bool touching = false;
    walk_mesh_leaves(sh.arena.meshes[index], sh.arena.subtrees, sh.arena.leaves,
                     g.qlo, g.qhi, [&](int32_t tri_index) {
                       if (touching)
                         return;
                       const Tri &t = sh.arena.tris[tri_index];
                       const Vec3 lo = vmin(vmin(t.a, t.b), t.c);
                       const Vec3 hi = vmax(vmax(t.a, t.b), t.c);
                       if (boxes_overlap(lo, hi, g.qlo - eps, g.qhi + eps))
                         touching = true;
                     });
    if (touching)
      return false;
  }
#endif
  return true;
}

RSC_HD inline bool car_aabb_world_contact_free(Vec3 alo, Vec3 ahi,
                                               float threshold,
                                               const Shared &sh) {
  const Vec3 pad = {threshold, threshold, threshold};
  const Vec3 lo = alo - pad;
  const Vec3 hi = ahi + pad;
  const float kx = 4096.f * kUuToBt;
  const float kz = 2048.f * kUuToBt;
  if (lo.z <= 0.f || hi.z >= kz || lo.x <= -kx || hi.x >= kx)
    return false;
  if (interior_contains(sh.car_free, lo, hi))
    return true;
  const Vec3 eps = {1e-4f, 1e-4f, 1e-4f};
  if (car::flat_plane_for_ray(sh.arena, lo - eps, hi + eps) >= 0)
    return true;
  bool hit = false;
  if (for_grid_aabb_any(
          sh.arena.grid, lo, hi,
          [&](int32_t tri_index) {
            const Tri &t = sh.arena.tris[tri_index];
            if (world::is_flat_plane_tri(t))
              return false;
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
    if (index >= sh.bp.num_meshes)
      continue;
    bool touching = false;
    walk_mesh_leaves(sh.arena.meshes[index], sh.arena.subtrees, sh.arena.leaves,
                     lo, hi, [&](int32_t tri_index) {
                       if (touching)
                         return;
                       const Tri &t = sh.arena.tris[tri_index];
                       if (world::is_flat_plane_tri(t))
                         return;
                       const Vec3 tlo = vmin(vmin(t.a, t.b), t.c);
                       const Vec3 thi = vmax(vmax(t.a, t.b), t.c);
                       if (boxes_overlap(tlo, thi, lo - eps, hi + eps))
                         touching = true;
                     });
    if (touching)
      return false;
  }
#endif
  return true;
}

template <class Car>
RSC_HD inline bool car_obb_tri_near(const Car &c, Vec3 center, Vec3 half,
                                    const Tri &t, Vec3 lo, Vec3 hi,
                                    float threshold) {
  if (world::is_flat_plane_tri(t))
    return false;
  const Vec3 eps = {1e-4f, 1e-4f, 1e-4f};
  const Vec3 tlo = vmin(vmin(t.a, t.b), t.c);
  const Vec3 thi = vmax(vmax(t.a, t.b), t.c);
  if (!boxes_overlap(tlo, thi, lo - eps, hi + eps))
    return false;
  const Vec3 n_raw = cross(t.b - t.a, t.c - t.a);
  const float nl2 = length2(n_raw);
  if (nl2 > 1e-12f) {
    const Vec3 n = n_raw * (1.f / std::sqrt(nl2));
    const float r = car::abs_f(dot(n, c.basis.c0)) * half.x +
                    car::abs_f(dot(n, c.basis.c1)) * half.y +
                    car::abs_f(dot(n, c.basis.c2)) * half.z;
    if (car::abs_f(dot(n, center - t.a)) > r + threshold + 1e-4f)
      return false;
  }
  return true;
}

template <class Car>
RSC_HD inline bool car_obb_world_contact_free(const Car &c, Vec3 center,
                                              Vec3 half, Vec3 alo, Vec3 ahi,
                                              float plane_thresh,
                                              float threshold,
                                              const Shared &sh) {
  const float kx = 4096.f * kUuToBt;
  const float kz = 2048.f * kUuToBt;
  if (alo.z <= plane_thresh || ahi.z >= kz - plane_thresh ||
      alo.x <= -kx + plane_thresh || ahi.x >= kx - plane_thresh) {
    return false;
  }
  const Vec3 pad = {threshold, threshold, threshold};
  const Vec3 lo = alo - pad;
  const Vec3 hi = ahi + pad;
  if (interior_contains(sh.car_free, lo, hi))
    return true;
  const Vec3 eps = {1e-4f, 1e-4f, 1e-4f};
  if (car::flat_plane_for_ray(sh.arena, lo - eps, hi + eps) >= 0)
    return true;
  bool hit = false;
  if (for_grid_aabb_any(
          sh.arena.grid, lo, hi,
          [&](int32_t tri_index) {
            return car_obb_tri_near(c, center, half, sh.arena.tris[tri_index],
                                    lo, hi, threshold);
          },
          hit)) {
    return !hit;
  }
#if !defined(__CUDACC__)
  uint8_t pairs[kMaxStatics];
  const int32_t num_pairs = find_pairs(sh.bp, lo, hi, pairs);
  for (int32_t slot = 0; slot < num_pairs; ++slot) {
    const int32_t index = pairs[slot];
    if (index >= sh.bp.num_meshes)
      continue;
    bool touching = false;
    walk_mesh_leaves(sh.arena.meshes[index], sh.arena.subtrees, sh.arena.leaves,
                     lo, hi, [&](int32_t tri_index) {
                       if (touching)
                         return;
                       if (car_obb_tri_near(c, center, half,
                                            sh.arena.tris[tri_index], lo, hi,
                                            threshold)) {
                         touching = true;
                       }
                     });
    if (touching)
      return false;
  }
#endif
  return true;
}

RSC_HD inline bool car_world_contact_free(const car::State &s,
                                          const car::Config &cfg,
                                          const Shared &sh) {
  const car::BoxDims dims = car::box_dims(cfg);
  const Vec3 half = dims.core + Vec3{dims.margin, dims.margin, dims.margin};
  const Vec3 center = s.pos + car::apply(s.basis, cfg.hitbox_offset * kUuToBt);
  Vec3 lo;
  Vec3 hi;
  car::aabb(s, cfg, lo, hi);
  const float bt = world::car_breaking_threshold(cfg);
  return car_obb_world_contact_free(s, center, half, lo, hi, bt + 1e-4f, bt,
                                    sh);
}

template <class Car>
RSC_HD inline bool hot_car_decoupled_ext(const Car &c, bool is_demoed,
                                         const ball::BallState &b,
                                         float ball_reach,
                                         const car::Config &cfg, Vec3 &lo,
                                         Vec3 &hi) {
  if (is_demoed)
    return false;
  const Vec3 center = c.pos + car::apply(c.basis, cfg.hitbox_offset * kUuToBt);
  if (length2(b.pos - center) <= ball_reach * ball_reach)
    return false;
  car::aabb(c, cfg, lo, hi);
  return true;
}

RSC_HD inline bool hot_car_decoupled(const car::State &c,
                                     const ball::BallState &b, float ball_reach,
                                     const car::Config &cfg, Vec3 &lo,
                                     Vec3 &hi) {
  return hot_car_decoupled_ext(c, c.is_demoed, b, ball_reach, cfg, lo, hi);
}

template <class Car>
RSC_HD inline bool car_world_free_with_aabb(const Car &c, Vec3 lo, Vec3 hi,
                                            const Shared &sh) {
  const car::BoxDims dims = car::box_dims(sh.cfg);
  const Vec3 half = dims.core + Vec3{dims.margin, dims.margin, dims.margin};
  const Vec3 center =
      c.pos + car::apply(c.basis, sh.cfg.hitbox_offset * kUuToBt);
  const float car_thresh = dims.margin + 0.04f;
  const float plane_thresh = world::car_breaking_threshold(sh.cfg) + 1e-4f;
  return car_obb_world_contact_free(c, center, half, lo, hi, plane_thresh,
                                    car_thresh, sh);
}

#if defined(__CUDACC__)
__host__ __device__ __noinline__ inline void
step_car_world_slow(car::State &c, car::Forces &f, const Shared &sh, float dt) {
#else
inline void step_car_world_slow(car::State &c, car::Forces &f, const Shared &sh,
                                float dt) {
#endif
  world::CarContacts wl;
  world::gather_car_world(c, sh.cfg, sh.arena, sh.bp, wl);
  if (wl.count > 0) {
    pair::step_car_world(c, f, sh.cfg, wl);
  } else {
    car::integrate_free(c, sh.cfg, f, dt);
  }
}

RSC_HD inline bool hot_car_eligible(const car::State &c,
                                    const ball::BallState &b, float ball_reach,
                                    float car_thresh, const car::Config &cfg,
                                    const Shared &sh, Vec3 &lo, Vec3 &hi) {
  if (!hot_car_decoupled(c, b, ball_reach, cfg, lo, hi))
    return false;
  const car::BoxDims dims = car::box_dims(cfg);
  const Vec3 half = dims.core + Vec3{dims.margin, dims.margin, dims.margin};
  const Vec3 center = c.pos + car::apply(c.basis, cfg.hitbox_offset * kUuToBt);
  const float plane_thresh = world::car_breaking_threshold(cfg) + 1e-4f;
  return car_obb_world_contact_free(c, center, half, lo, hi, plane_thresh,
                                    car_thresh, sh);
}

RSC_HD inline bool ball_floor_only(const ball::BallState &b, const Shared &sh) {
  const float r = ball::kRadius + ball::breaking_threshold();
  const float kx = 4096.f * kUuToBt;
  const float kz = 2048.f * kUuToBt;
  if (b.pos.z >= kz - r || b.pos.x <= -kx + r || b.pos.x >= kx - r)
    return false;
  const ball::GatherBoxes g = ball::gather_boxes(b.pos);
  return interior_contains(sh.ball_floor, g.qlo, g.qhi);
}

RSC_HD inline bool ball_floor_contact(Vec3 pos, const BroadphaseView &bp,
                                      ball::ListPoint &out) {
  const ball::GatherBoxes g = ball::gather_boxes(pos);
  const int32_t s = bp.num_meshes;
  if ((bp.cell_mask[cell_of(bp, g.bplo)] & (1u << s)) == 0u)
    return false;
  if (!aabb_overlap(g.bplo, g.bphi, bp.static_lo[s], bp.static_hi[s]))
    return false;
  ball::ContactPoint cp;
  if (!ball::sphere_plane(pos, Vec3{}, Vec3{0.f, 0.f, 1.f},
                          ball::breaking_threshold(), cp)) {
    return false;
  }
  out = {cp.world_a, cp.normal, cp.dist};
  return true;
}

RSC_HD inline bool hot_ball_free(const ball::BallState &b, const Shared &sh) {
  return ball::is_asleep(b) || ball_world_contact_free(b, sh) ||
         ball_floor_only(b, sh);
}

RSC_HD inline void hot_ball_step(ball::BallState &b, const Shared &sh) {
  if (ball::is_asleep(b))
    return;
  ball::apply_drag(b);
  ball::ListPoint floor;
  if (ball_floor_only(b, sh) && ball_floor_contact(b.pos, sh.bp, floor)) {
    ball::solve_ball_floor_fast(b, floor);
    return;
  }
  b.vel.z += ball::kGravityZ * kUuToBt * ball::kDt;
  b.pos = b.pos + b.vel * ball::kDt;
  ball::finish_tick(b);
}

RSC_HD inline bool hot_tick_eligible_1v0(const Arena &a, const Shared &sh) {
  const car::BoxDims dims = car::box_dims(sh.cfg);
  const float car_thresh = dims.margin + 0.04f;
  const float ball_reach = ball::kRadius + dims.margin + length(dims.core) +
                           ball::breaking_threshold() + 0.4f;
  Vec3 lo;
  Vec3 hi;
  if (!hot_car_eligible(a.car, a.ball, ball_reach, car_thresh, sh.cfg, sh, lo,
                        hi)) {
    return false;
  }
  return hot_ball_free(a.ball, sh);
}

RSC_HD inline bool step_1v0_tick_hot(Arena &a, const car::Controls &c,
                                     const Shared &sh) {
  constexpr float dt = 1.f / 120.f;
  if (!hot_tick_eligible_1v0(a, sh))
    return false;
  pads::PadLocks locks;
  pads::pre_tick(a.pads, locks, kDt);
  car::Forces f;
  car::pre_tick(a.car, c, sh.cfg, sh.arena, dt, f, nullptr, nullptr);
  car::integrate_free(a.car, sh.cfg, f, dt);
  hot_ball_step(a.ball, sh);
  pads::CarRef ref = {&a.car, kCarId, false};
  pads::check_car(*sh.layout, a.pads, locks, 0, ref, sh.cfg);
  pads::post_tick(a.pads, locks, &ref, 1);
  ++a.tick;
  return true;
}

RSC_HD inline int32_t step_1v0_hot_progress(Arena &a, const car::Controls &c,
                                            const Shared &sh, int32_t ticks) {
  if (ticks > 255)
    return 0;
  for (int32_t i = 0; i < ticks; ++i) {
    if (!step_1v0_tick_hot(a, c, sh))
      return i;
  }
  return ticks;
}

template <int32_t C, class CarAt>
RSC_HD inline bool hot_eligible_core(const ball::BallState &ball,
                                     const CarAt &car_at, const Shared &sh,
                                     int32_t num_cars) {
  const car::BoxDims dims = car::box_dims(sh.cfg);
  const float car_thresh = dims.margin + 0.04f;
  const float ball_reach = ball::kRadius + dims.margin + length(dims.core) +
                           ball::breaking_threshold() + 0.4f;
  Vec3 clo[C];
  Vec3 chi[C];
#if defined(__CUDACC__)
#pragma unroll 1
#endif
  for (int32_t k = 0; k < num_cars; ++k) {
    auto &&c = car_at(k);
    if (!hot_car_eligible(c, ball, ball_reach, car_thresh, sh.cfg, sh, clo[k],
                          chi[k])) {
      return false;
    }
  }
  const Vec3 pad = {0.4f, 0.4f, 0.4f};
  for (int32_t i = 0; i < num_cars; ++i) {
    for (int32_t j = i + 1; j < num_cars; ++j) {
      if (boxes_overlap(clo[i] - pad, chi[i] + pad, clo[j] - pad,
                        chi[j] + pad)) {
        return false;
      }
    }
  }
  return hot_ball_free(ball, sh);
}

template <int32_t C>
RSC_HD inline bool hot_tick_eligible_match(const ArenaMatch<C> &a,
                                           const Shared &sh, int32_t num_cars) {
  return hot_eligible_core<C>(
      a.ball, [&a](int32_t k) -> const car::State & { return a.cars[k]; }, sh,
      num_cars);
}

template <class Loader>
RSC_HD inline float probe_f32(const Loader &ld, size_t byte_off) {
  const uint32_t w = ld.word(byte_off);
  float f;
  std::memcpy(&f, &w, sizeof(f));
  return f;
}

template <class Loader>
RSC_HD inline Vec3 probe_vec3(const Loader &ld, size_t byte_off) {
  return {probe_f32(ld, byte_off), probe_f32(ld, byte_off + 4),
          probe_f32(ld, byte_off + 8)};
}

template <int32_t C, class Loader>
RSC_HD inline car::State probe_car(const Loader &ld, int32_t k) {
  const size_t off = offsetof(ArenaMatch<C>, cars) +
                     static_cast<size_t>(k) * sizeof(car::State);
  car::State s;
  s.pos = probe_vec3(ld, off + offsetof(car::State, pos));
  const size_t basis_off = off + offsetof(car::State, basis);
  s.basis = {probe_vec3(ld, basis_off), probe_vec3(ld, basis_off + 12),
             probe_vec3(ld, basis_off + 24)};
  const size_t flag_off = off + offsetof(car::State, is_demoed);
  const uint32_t w = ld.word(flag_off & ~size_t{3});
  s.is_demoed = ((w >> ((flag_off & 3u) * 8u)) & 0xFFu) != 0u;
  return s;
}

template <int32_t C, class Loader>
RSC_HD inline bool hot_probe_eligible_match(const Loader &ld, const Shared &sh,
                                            int32_t num_cars) {
  ball::BallState ball;
  const size_t ball_off = offsetof(ArenaMatch<C>, ball);
  ball.pos = probe_vec3(ld, ball_off + offsetof(ball::BallState, pos));
  ball.vel = probe_vec3(ld, ball_off + offsetof(ball::BallState, vel));
  ball.ang_vel = probe_vec3(ld, ball_off + offsetof(ball::BallState, ang_vel));
  return hot_eligible_core<C>(
      ball, [&ld](int32_t k) { return probe_car<C>(ld, k); }, sh, num_cars);
}

template <int32_t C>
RSC_HD inline bool step_match_tick_hot(ArenaMatch<C> &a,
                                       const car::Controls controls[C],
                                       const Shared &sh, int32_t num_cars,
                                       bool eligibility_known = false) {
  constexpr float dt = 1.f / 120.f;
  if (!eligibility_known && !hot_tick_eligible_match<C>(a, sh, num_cars))
    return false;
  pads::PadLocksT<C> locks;
  pads::pre_tick(a.pads, locks, kDt);
  float pre_boost[C];
  for (int32_t k = 0; k < num_cars; ++k)
    pre_boost[k] = a.cars[k].boost;
  a.rng_state = xorshift32(a.rng_state);
#if defined(__CUDACC__)
#pragma unroll 1
#endif
  for (int32_t k = 0; k < num_cars; ++k) {
    car::Forces f;
    car::pre_tick(a.cars[k], controls[k], sh.cfg, sh.arena, dt, f, nullptr,
                  nullptr, -1, 0);
    car::integrate_free(a.cars[k], sh.cfg, f, dt);
  }
  hot_ball_step(a.ball, sh);
  pads::CarRef refs[C];
  for (int32_t k = 0; k < num_cars; ++k) {
    refs[k] = {&a.cars[k], static_cast<uint32_t>(k + 1), false};
    pads::check_car(*sh.layout, a.pads, locks, k, refs[k], sh.cfg);
  }
  pads::post_tick(a.pads, locks, refs, num_cars);
#if defined(__CUDACC__)
#pragma unroll 1
#endif
  for (int32_t k = 0; k < num_cars; ++k) {
    a.pickup[k] += a.cars[k].boost > pre_boost[k] ? 1 : 0;
  }
  const int32_t g = check_goal_1v1(a.ball);
  if (a.goal == 0 && g != 0)
    a.goal = g;
  ++a.tick;
  return true;
}

template <int32_t C>
RSC_HD inline int32_t
step_match_hot_progress(ArenaMatch<C> &a, const car::Controls controls[C],
                        const Shared &sh, int32_t ticks, int32_t num_cars,
                        bool first_tick_checked = false) {
  clear_match_events<C>(a, num_cars);
  if (ticks > 255)
    return 0;
  for (int32_t i = 0; i < ticks; ++i) {
    if (!step_match_tick_hot<C>(a, controls, sh, num_cars,
                                first_tick_checked && i == 0))
      return i;
  }
  return ticks;
}

RSC_HD inline bool hot_tick_eligible(const Arena1v1 &a, const Shared &sh) {
  return hot_tick_eligible_match<2>(a, sh, 2);
}

RSC_HD inline bool step_1v1_tick_hot(Arena1v1 &a,
                                     const car::Controls controls[2],
                                     const Shared &sh) {
  return step_match_tick_hot<2>(a, controls, sh, 2);
}

RSC_HD inline int32_t step_1v1_hot_progress(Arena1v1 &a,
                                            const car::Controls controls[2],
                                            const Shared &sh, int32_t ticks) {
  return step_match_hot_progress<2>(a, controls, sh, ticks, 2);
}

RSC_HD inline bool step_1v1_hot(Arena1v1 &a, const car::Controls controls[2],
                                const Shared &sh, int32_t ticks) {
  return step_1v1_hot_progress(a, controls, sh, ticks) == ticks;
}

RSC_HD inline int32_t encode_car_flags(const car::State &c) {
  int32_t f = 0;
  if (c.is_on_ground)
    f |= kFlagOnGround;
  if (c.has_jumped)
    f |= kFlagHasJumped;
  if (c.has_double_jumped())
    f |= kFlagHasDoubleJumped;
  if (c.has_flipped)
    f |= kFlagHasFlipped;
  if (c.is_flipping)
    f |= kFlagIsFlipping;
  if (c.is_jumping)
    f |= kFlagIsJumping;
  if (c.is_supersonic)
    f |= kFlagIsSupersonic;
  if (c.is_demoed)
    f |= kFlagIsDemoed;
  if (c.world_contact)
    f |= kFlagWorldContact;
  return f;
}

RSC_HD inline void write_ball_obs(const ball::BallState &b, float *out) {
  const Vec3 bp = b.pos * kBtToUu;
  const Vec3 bv = b.vel * kBtToUu;
  out[0] = bp.x;
  out[1] = bp.y;
  out[2] = bp.z;
  out[3] = bv.x;
  out[4] = bv.y;
  out[5] = bv.z;
  out[6] = b.ang_vel.x;
  out[7] = b.ang_vel.y;
  out[8] = b.ang_vel.z;
}

RSC_HD inline void write_car_obs19(const car::State &c, float *co) {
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
}

template <int32_t C>
RSC_HD inline void export_match_state(const ArenaMatch<C> &a, int32_t num_cars,
                                      float *ball_out, float *cars_out,
                                      int32_t *flags_out, float *pads_out,
                                      int32_t *events_out) {
  write_ball_obs(a.ball, ball_out);
  for (int32_t k = 0; k < num_cars; ++k) {
    const car::State &c = a.cars[k];
    float *co = cars_out + k * kExport1v1CarWidth;
    write_car_obs19(c, co);
    co[19] = c.demo_respawn_timer;
    flags_out[k] = encode_car_flags(c);
  }
  for (int32_t p = 0; p < pads::kNumPads; ++p)
    pads_out[p] = a.pads.cooldown[p];
  events_out[0] = a.goal;
  for (int32_t k = 0; k < num_cars; ++k) {
    events_out[1 + k] = a.touch[k];
    events_out[1 + num_cars + k] = a.bump[k];
    events_out[1 + 2 * num_cars + k] = a.demo[k];
  }
}

template <int32_t C>
RSC_HD inline void export_match_padded(const ArenaMatch<C> &a, int32_t stride,
                                       float *ball_out, float *cars_out,
                                       int32_t *flags_out, float *pads_out,
                                       int32_t *events_out) {
  const int32_t active = mode_num_cars(a.mode);
  write_ball_obs(a.ball, ball_out);
  for (int32_t k = 0; k < stride; ++k) {
    float *co = cars_out + k * kExport1v1CarWidth;
    if (k < active) {
      write_car_obs19(a.cars[k], co);
      co[19] = a.cars[k].demo_respawn_timer;
      flags_out[k] = encode_car_flags(a.cars[k]);
    } else {
      for (int32_t j = 0; j < kExport1v1CarWidth; ++j)
        co[j] = 0.f;
      flags_out[k] = 0;
    }
  }
  for (int32_t p = 0; p < pads::kNumPads; ++p)
    pads_out[p] = a.pads.cooldown[p];
  events_out[0] = a.goal;
  for (int32_t k = 0; k < stride; ++k) {
    const bool on = k < active;
    events_out[1 + k] = on ? a.touch[k] : 0;
    events_out[1 + stride + k] = on ? a.bump[k] : 0;
    events_out[1 + 2 * stride + k] = on ? a.demo[k] : 0;
  }
}

template <int32_t C>
RSC_HD inline void export_match_obs(const ArenaMatch<C> &a, int32_t num_cars,
                                    float *obs_out) {
  write_ball_obs(a.ball, obs_out);
  float *dst = obs_out + kExport1v1BallWidth;
  for (int32_t k = 0; k < num_cars; ++k) {
    write_car_obs19(a.cars[k], dst);
    dst += kExportObsCarWidth;
  }
  for (int32_t p = 0; p < pads::kNumPads; ++p)
    dst[p] = a.pads.cooldown[p];
}

RSC_HD inline void export_1v1_state(const Arena1v1 &a, float *ball_out,
                                    float *cars_out, int32_t *flags_out,
                                    float *pads_out, int32_t *events_out) {
  export_match_state<2>(a, 2, ball_out, cars_out, flags_out, pads_out,
                        events_out);
}

} // namespace rsc::env
