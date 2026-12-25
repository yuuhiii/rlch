#pragma once

#include <cuda_fp16.h>

#include <cstddef>

#include "cold_retire.cuh"
#include "env_kernel.h"
#include "match_hot_subwarp.cuh"
#include "rsc/env_step.h"

namespace rsc::env {

template <int32_t C> constexpr int32_t kColdWarpsPerBlock = 2;
template <int32_t C>
constexpr int32_t kColdWarpBlocksPerSm = C <= 2 ? 6 : (C <= 4 ? 4 : 3);

template <int32_t C>
using CoupledSysT = solve::SystemT<1 + C, pair::MatchSysTraits<C>::kMaxRows,
                                   pair::MatchSysTraits<C>::kMaxFrictions>;
using BallOnlySys = solve::SystemT<1, 17, 1>;

template <int32_t C> constexpr size_t max_scratch_union_bytes() {
  size_t m = sizeof(CoupledSysT<C>) > sizeof(BallOnlySys)
                 ? sizeof(CoupledSysT<C>)
                 : sizeof(BallOnlySys);
  const size_t wf = sizeof(car::WheelFrames) * C;
  const size_t tm = sizeof(world::CarTriManifold) * C;
  if (wf > m)
    m = wf;
  if (tm > m)
    m = tm;
  return m;
}

template <int32_t C>
constexpr size_t kMaxSysBytes = max_scratch_union_bytes<C>();

template <int32_t C> struct ArenaScratch {
  ArenaMatch<C> a;
  car::Controls ctrls[C];
  car::Forces f[C];
  pair::HitContact hc[C];
  world::CarContacts wl[C];
  pads::PadLocksT<C> locks;
  pads::CarRef refs[C];
  pair::MatchPairSet<C> pairs;
  pair::StepEventsT<C> ev;
  Vec3 clo[C];
  Vec3 chi[C];
  Vec3 ball_cache;
  Vec3 car_cache[C];
  float pre_boost[C];
  ball::ContactList ball_list;
  alignas(16) uint8_t sys_storage[kMaxSysBytes<C>];
  int32_t ball_hit;
  int32_t asleep;
  int32_t need_coupled;
  uint32_t tick_seed;
  uint32_t demoed_mask;
};

template <int32_t C>
__device__ inline car::WheelFrames *wheel_frames(ArenaScratch<C> &ws) {
  static_assert(alignof(car::WheelFrames) <= 16);
  return reinterpret_cast<car::WheelFrames *>(ws.sys_storage);
}

template <int32_t C>
__device__ inline world::CarTriManifold *tri_manifolds(ArenaScratch<C> &ws) {
  static_assert(alignof(world::CarTriManifold) <= 16);
  return reinterpret_cast<world::CarTriManifold *>(ws.sys_storage);
}

template <int32_t C>
__device__ inline CoupledSysT<C> &coupled_sys(ArenaScratch<C> &ws) {
  return *reinterpret_cast<CoupledSysT<C> *>(ws.sys_storage);
}

template <int32_t C>
__device__ inline BallOnlySys &ball_only_sys(ArenaScratch<C> &ws) {
  return *reinterpret_cast<BallOnlySys *>(ws.sys_storage);
}

template <int32_t C>
__device__ inline void warp_pads_pre_tick(ArenaScratch<C> &ws, int32_t lane) {
  if (lane < C)
    ws.locks.mask[lane] = 0;
  bool a0 = false;
  if (lane < 32) {
    float cd = ws.a.pads.cooldown[lane];
    if (cd > 0.f) {
      cd -= kDt;
      cd = cd > 0.f ? cd : 0.f;
      ws.a.pads.cooldown[lane] = cd;
    }
    a0 = (cd == 0.f);
  }
  const uint32_t lo = __ballot_sync(0xffffffffu, a0);
  bool a1 = false;
  if (lane < pads::kNumPads - 32) {
    float cd = ws.a.pads.cooldown[32 + lane];
    if (cd > 0.f) {
      cd -= kDt;
      cd = cd > 0.f ? cd : 0.f;
      ws.a.pads.cooldown[32 + lane] = cd;
    }
    a1 = (cd == 0.f);
  }
  const uint32_t hi = __ballot_sync(0xffffffffu, a1);
  if (lane == 0) {
    ws.locks.active =
        static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    pads::put_mask(ws.a.pads.active_bits, ws.locks.active);
  }
}

template <int32_t C>
__device__ inline void
warp_vehicle_wheels(ArenaScratch<C> &ws, const Shared &shared, int32_t num_cars,
                    int32_t lane, bool with_ball_and_cars) {
  if (lane >= 4 * num_cars)
    return;
  const int32_t k = lane >> 2;
  const int32_t wi = lane & 3;
  car::State &cs = ws.a.cars[k];
  if (cs.is_demoed)
    return;
  const Vec3 inertia = car::local_inertia(shared.cfg);
  const car::Controls c = car::clamp_controls(ws.ctrls[k]);
  car::Wheel &w = cs.wheels[wi];
  car::WheelFrame &fr = wheel_frames(ws)[k].f[wi];
  car::wheel_frame(cs, shared.cfg.wheels.w[wi], wi, fr);
  int8_t hit_car = -1;
  const Vec3 *bp = with_ball_and_cars ? &ws.a.ball.pos : nullptr;
  const car::State *others = with_ball_and_cars ? ws.a.cars : nullptr;
  const int32_t self_idx = with_ball_and_cars ? k : -1;
  const int32_t n_others = with_ball_and_cars ? num_cars : 0;
  car::raycast_wheel(cs, shared.cfg, wi, shared.arena, w, fr, bp, others,
                     self_idx, n_others, &hit_car);
  const car::State *dyn =
      (others != nullptr && hit_car >= 0) ? &others[hit_car] : nullptr;
  if (shared.cfg.real_game && fr.contact)
    car::update_single_wheel_friction(cs, w, fr, car::wheel_throttle(cs, c));
  car::calc_friction_impulse(cs, inertia, w, fr, dyn,
                             with_ball_and_cars ? &ws.a.ball : nullptr);
}

template <int32_t C>
__device__ inline void warp_build_pairs_and_check(ArenaScratch<C> &ws,
                                                  const Shared &shared,
                                                  int32_t num_cars) {
  bool need = false;
  bool any_ball = false;
  for (int32_t k = 0; k < num_cars; ++k) {
    if (ws.hc[k].valid) {
      any_ball = true;
      need = true;
    }
  }
  ws.pairs.count = 0;
  const float car_thresh = world::car_breaking_threshold(shared.cfg);
  for (int32_t i = 0; i < num_cars; ++i) {
    if (ws.a.cars[i].is_demoed)
      continue;
    for (int32_t j = i + 1; j < num_cars; ++j) {
      if (ws.a.cars[j].is_demoed)
        continue;
      if (!boxes_overlap(ws.clo[i], ws.chi[i], ws.clo[j], ws.chi[j]))
        continue;
      if (ws.pairs.count >= pair::MatchPairSet<C>::kPairCap)
        break;
      carcar::Manifold m;
      carcar::collide_cars(ws.a.cars[i], ws.a.cars[j], shared.cfg, car_thresh,
                           m);
      if (m.count > 0) {
        ws.pairs.car_a[ws.pairs.count] = static_cast<uint8_t>(i);
        ws.pairs.car_b[ws.pairs.count] = static_cast<uint8_t>(j);
        ws.pairs.cc[ws.pairs.count] = m;
        ++ws.pairs.count;
        need = true;
      }
    }
  }
  ws.ball_hit = any_ball ? 1 : 0;
  ws.need_coupled = need ? 1 : 0;
}

template <int32_t C>
__device__ inline void
warp_solve_coupled(ArenaScratch<C> &ws, const Shared &shared, uint32_t tick,
                   int32_t num_blue, int32_t num_cars, int32_t lane) {
  auto &sys = coupled_sys(ws);
  if (lane == 0) {
    const bool ball_hit = ws.ball_hit != 0;
    const bool asleep = ball_hit ? ball::is_asleep(ws.a.ball) : true;
    ws.asleep = asleep ? 1 : 0;
    ws.ball_cache = Vec3{};
    if (ball_hit) {
      ball::apply_drag(ws.a.ball);
      for (int32_t k = 0; k < num_cars; ++k) {
        if (!ws.hc[k].valid)
          continue;
        ws.ball_cache +=
            pair::hit_velocity(ws.a.cars[k], ws.a.ball.pos, ws.a.ball.vel, tick,
                               ws.a.cars[k].last_extra_tick);
      }
      ball::gather_contacts(shared.arena, shared.bp, ws.a.ball.pos,
                            ws.ball_list);
    }
    for (int32_t p = 0; p < ws.pairs.count; ++p) {
      const uint32_t ca = ws.pairs.car_a[p];
      const uint32_t cb = ws.pairs.car_b[p];
      const bool allow_demo = (static_cast<int32_t>(ca) < num_blue) !=
                              (static_cast<int32_t>(cb) < num_blue);
      const carcar::Manifold &m = ws.pairs.cc[p];
      for (int32_t i = 0; i < m.count; ++i) {
        carcar::try_car_hit(ws.a.cars[cb], cb, ws.a.cars[ca], ca, false,
                            m.pts[i], ws.car_cache[ca], ws.ev.bump[cb],
                            ws.ev.demo[cb], allow_demo);
        carcar::try_car_hit(ws.a.cars[ca], ca, ws.a.cars[cb], cb, true,
                            m.pts[i], ws.car_cache[cb], ws.ev.bump[ca],
                            ws.ev.demo[ca], allow_demo);
      }
    }
    sys = CoupledSysT<C>{};
    if (ball_hit)
      ball::setup_body(sys.bodies[0], ws.a.ball, asleep);
  }
  __syncwarp();
  const uint32_t demoed = ws.demoed_mask;
  if (lane < num_cars && ((demoed & (1u << lane)) == 0u)) {
    pair::setup_car_body(sys.bodies[1 + lane], ws.a.cars[lane], shared.cfg,
                         ws.f[lane]);
  }
  __syncwarp();
  if (lane == 0) {
    const bool ball_hit = ws.ball_hit != 0;
    const bool asleep = ws.asleep != 0;
    for (int32_t k = 0; k < num_cars; ++k) {
      if (ws.hc[k].valid)
        pair::add_car_ball_row(sys, 1 + k, ws.a.cars[k], ws.a.ball, ws.hc[k]);
    }
    for (int32_t p = 0; p < ws.pairs.count; ++p) {
      const int32_t ca = ws.pairs.car_a[p];
      const int32_t cb = ws.pairs.car_b[p];
      pair::add_car_car_rows(sys, 1 + ca, 1 + cb, ws.a.cars[ca], ws.a.cars[cb],
                             ws.pairs.cc[p]);
    }
    for (int32_t k = 0; k < num_cars; ++k) {
      if ((demoed & (1u << k)) == 0u)
        pair::add_car_world_rows(sys, 1 + k, ws.a.cars[k], ws.wl[k]);
    }
    if (ball_hit && !asleep)
      ball::add_ball_world_rows(sys, ws.ball_list, ws.a.ball.pos);
    solve::solve(sys);
    if (ball_hit)
      ball::write_back(ws.a.ball, sys.bodies[0], ws.ball_cache);
  }
}

template <int32_t C>
__device__ inline void warp_finish_tick(ArenaScratch<C> &ws,
                                        const Shared &shared, int32_t num_cars,
                                        int32_t lane) {
  if (lane < num_cars) {
    ws.refs[lane] = {&ws.a.cars[lane], static_cast<uint32_t>(lane + 1),
                     ws.a.cars[lane].is_demoed};
  }
  __syncwarp();
  if (lane == 0) {
    for (int32_t k = 0; k < num_cars; ++k)
      pads::check_car(*shared.layout, ws.a.pads, ws.locks, k, ws.refs[k],
                      shared.cfg);
    pads::post_tick(ws.a.pads, ws.locks, ws.refs, num_cars);
  }
  __syncwarp();
  if (lane < num_cars) {
    ws.a.touch[lane] += ws.ev.touch[lane] ? 1 : 0;
    ws.a.bump[lane] += ws.ev.bump[lane] ? 1 : 0;
    ws.a.demo[lane] += ws.ev.demo[lane] ? 1 : 0;
    ws.a.pickup[lane] += ws.a.cars[lane].boost > ws.pre_boost[lane] ? 1 : 0;
  }
  if (lane == 0) {
    const int32_t g = check_goal_1v1(ws.a.ball);
    if (ws.a.goal == 0 && g != 0)
      ws.a.goal = g;
    ++ws.a.tick;
  }
  __syncwarp();
}

template <int32_t C>
__device__ inline void
step_match_cold_warp_tick(ArenaScratch<C> &ws, const Shared &shared,
                          int32_t num_blue, int32_t num_cars, int32_t lane) {
  if (lane < num_cars) {
    ws.pre_boost[lane] = ws.a.cars[lane].boost;
    ws.f[lane] = car::Forces{};
    ws.car_cache[lane] = Vec3{};
    ws.ev.touch[lane] = false;
    ws.ev.bump[lane] = false;
    ws.ev.demo[lane] = false;
  }
  if (lane == 0)
    ws.tick_seed = xorshift32(ws.a.rng_state);
  warp_pads_pre_tick(ws, lane);
  __syncwarp();
  if (lane < num_cars && ws.a.cars[lane].is_demoed) {
    ws.a.cars[lane].demo_respawn_timer -= kDt;
    if (ws.a.cars[lane].demo_respawn_timer <= 0.f) {
      carcar::respawn_car(ws.a.cars[lane], lane < num_blue,
                          ws.tick_seed ^ static_cast<uint32_t>(lane));
    }
  }
  __syncwarp();
  if (lane < num_cars && !ws.a.cars[lane].is_demoed) {
    car::drive_before_wheels(ws.a.cars[lane],
                             car::clamp_controls(ws.ctrls[lane]), shared.cfg,
                             kDt);
  }
  __syncwarp();
  warp_vehicle_wheels(ws, shared, num_cars, lane, true);
  __syncwarp();
  if (lane < num_cars && !ws.a.cars[lane].is_demoed) {
    car::pre_tick_after_wheels(ws.a.cars[lane], ws.ctrls[lane], shared.cfg,
                               wheel_frames(ws)[lane], kDt, ws.f[lane]);
  }
  __syncwarp();
  if (lane < num_cars && !ws.a.cars[lane].is_demoed) {
    ws.hc[lane] =
        pair::sphere_vs_car(ws.a.ball.pos, ws.a.cars[lane], shared.cfg);
    ws.ev.touch[lane] = ws.hc[lane].valid;
    world::gather_car_world_into(ws.a.cars[lane], shared.cfg, shared.arena,
                                 shared.bp, ws.wl[lane], &ws.clo[lane],
                                 &ws.chi[lane], tri_manifolds(ws)[lane]);
  } else if (lane < num_cars) {
    ws.hc[lane] = pair::HitContact{};
    ws.wl[lane].count = 0;
    ws.wl[lane].overflow = 0;
  }
  __syncwarp();
  if (lane == 0)
    warp_build_pairs_and_check(ws, shared, num_cars);
  __syncwarp();
  if (ws.need_coupled == 0) {
    if (lane < num_cars && !ws.a.cars[lane].is_demoed) {
      if (ws.wl[lane].count > 0)
        pair::step_car_world(ws.a.cars[lane], ws.f[lane], shared.cfg,
                             ws.wl[lane]);
      else
        car::integrate_free(ws.a.cars[lane], shared.cfg, ws.f[lane], kDt);
    }
    __syncwarp();
    if (lane == 0)
      ball::step_into(ws.a.ball, shared.arena, shared.bp, ws.ball_list,
                      ball_only_sys(ws));
  } else {
    const uint32_t dmask = __ballot_sync(
        0xffffffffu, lane < num_cars && ws.a.cars[lane].is_demoed);
    if (lane == 0)
      ws.demoed_mask = dmask;
    __syncwarp();
    warp_solve_coupled(ws, shared, ws.a.tick, num_blue, num_cars, lane);
    __syncwarp();
    if (lane < num_cars && ((dmask & (1u << lane)) == 0u)) {
      pair::write_back_car(ws.a.cars[lane], coupled_sys(ws).bodies[1 + lane],
                           ws.car_cache[lane]);
    }
    __syncwarp();
    if (lane == 0 && ws.ball_hit == 0)
      ball::step_into(ws.a.ball, shared.arena, shared.bp, ws.ball_list,
                      ball_only_sys(ws));
  }
  __syncwarp();
  warp_finish_tick(ws, shared, num_cars, lane);
}

template <int32_t C>
__device__ inline void cold_warp_write_obs(const ArenaMatch<C> &a, int32_t idx,
                                           int32_t stride, int32_t num_cars,
                                           int32_t lane, float *obs_out,
                                           uint16_t *obs_out_f16) {
  const size_t row = static_cast<size_t>(idx) * match_obs_width(stride);
  if (lane == 0)
    write_obs_ball_any(a.ball, obs_out, obs_out_f16, row);
  if (lane < stride) {
    const size_t car_base = row + kExport1v1BallWidth +
                            static_cast<size_t>(lane) * kExportObsCarWidth;
    if (lane < num_cars)
      write_obs_car_any(a.cars[lane], obs_out, obs_out_f16, car_base);
    else
      zero_obs_car_any(obs_out, obs_out_f16, car_base);
  }
  const size_t pads_base = row + kExport1v1BallWidth +
                           static_cast<size_t>(stride) * kExportObsCarWidth;
  for (int32_t p = lane; p < pads::kNumPads; p += 32) {
    write_obs_scalar(obs_out, obs_out_f16, pads_base + p, a.pads.cooldown[p]);
  }
}

template <int32_t C>
__device__ inline void
cold_warp_arena(ArenaScratch<C> &ws, SoaBuffer state, const float *controls,
                const Shared &shared, unsigned long long *stats, int32_t idx,
                const uint8_t *remaining, int32_t stride, int32_t ticks,
                float *obs_out, uint16_t *obs_out_f16, int32_t lane) {
  uint32_t *a_words = reinterpret_cast<uint32_t *>(&ws);
  constexpr size_t kModeWord = offsetof(ArenaMatch<C>, mode) >> 2;
  const uint32_t mode = __ldg(
      &state.words[kModeWord * static_cast<size_t>(state.capacity) + idx]);
  const int32_t num_blue = mode_num_blue(mode);
  const int32_t num_cars = mode_num_cars(mode);
  for (int32_t off = lane; off < kStructWords<ArenaMatch<C>>; off += 32) {
    a_words[off] =
        __ldg(&state.words[static_cast<size_t>(off) * state.capacity + idx]);
  }
  if (lane < num_cars) {
    ws.ctrls[lane] = decode_controls(
        controls + (static_cast<size_t>(idx) * stride + lane) * kControlWidth);
  }
  int32_t rem0 = 0;
  if (lane == 0) {
    const uint8_t saved = remaining[idx];
    rem0 = saved == 0 ? ticks : static_cast<int32_t>(saved);
  }
  const int32_t rem = __shfl_sync(0xffffffffu, rem0, 0);
  __syncwarp();
  if (lane == 0 && rem == ticks)
    clear_match_events<C>(ws.a, num_cars);
  __syncwarp();
  for (int32_t t = 0; t < rem; ++t) {
    step_match_cold_warp_tick<C>(ws, shared, num_blue, num_cars, lane);
  }
  for (int32_t off = lane; off < kStructWords<ArenaMatch<C>>; off += 32) {
    state.words[static_cast<size_t>(off) * state.capacity + idx] = a_words[off];
  }
  if (obs_out != nullptr || obs_out_f16 != nullptr) {
    cold_warp_write_obs<C>(ws.a, idx, stride, num_cars, lane, obs_out,
                           obs_out_f16);
  }
  if (lane == 0)
    accumulate_match_stats<C>(ws.a, num_blue, num_cars, stats);
  __syncwarp();
}

template <int32_t C>
__global__ void __launch_bounds__(kColdWarpsPerBlock<C> * 32,
                                  kColdWarpBlocksPerSm<C>)
    step_match_cold_warp_kernel(SoaBuffer state, const float *controls,
                                const __grid_constant__ Shared shared,
                                unsigned long long *stats,
                                int32_t *active_count, const int32_t *active,
                                const uint8_t *remaining, int32_t stride,
                                int32_t ticks, float *obs_out,
                                uint16_t *obs_out_f16) {
  constexpr int32_t W = kColdWarpsPerBlock<C>;
  static_assert(alignof(ArenaScratch<C>) <= 16);
  static_assert(offsetof(ArenaScratch<C>, a) == 0);
  constexpr size_t kScratchVecs = (sizeof(ArenaScratch<C>) + 15) / 16;
  __shared__ uint4 smem_raw[W][kScratchVecs];
  static_assert(sizeof(smem_raw) <= 49152);
  const int32_t warp_in_block = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  ArenaScratch<C> &ws =
      *reinterpret_cast<ArenaScratch<C> *>(smem_raw[warp_in_block]);
  const int32_t count = active_count[kColdCountSlot];
  const int32_t total_warps = gridDim.x * W;
  for (int32_t slot = blockIdx.x * W + warp_in_block; slot < count;
       slot += total_warps) {
    cold_warp_arena<C>(ws, state, controls, shared, stats, active[slot],
                       remaining, stride, ticks, obs_out, obs_out_f16, lane);
  }
  retire_cold_warp(active_count, total_warps);
}

} // namespace rsc::env
