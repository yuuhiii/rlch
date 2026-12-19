#pragma once

#include <cstddef>

#include "env_kernel.h"
#include "rsc/env_step.h"

namespace rsc::env {

template <int32_t C> constexpr int32_t kColdWarpsPerBlock = 2;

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
  Vec3 ball_avg_n;
  float ball_avg_dist;
  uint16_t raw_refs[pair::MatchSysTraits<C>::kMaxRows];
  int32_t raw_count;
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
  car::Wheel &w = cs.wheels[wi];
  car::WheelFrame &fr = wheel_frames(ws)[k].f[wi];
  car::wheel_frame(cs, shared.cfg.wheels.w[wi], w, fr);
  int8_t hit_car = -1;
  const Vec3 *bp = with_ball_and_cars ? &ws.a.ball.pos : nullptr;
  const car::State *others = with_ball_and_cars ? ws.a.cars : nullptr;
  const int32_t self_idx = with_ball_and_cars ? k : -1;
  const int32_t n_others = with_ball_and_cars ? num_cars : 0;
  car::raycast_wheel(cs, shared.cfg, wi, shared.arena, w, fr, bp, others,
                     self_idx, n_others, &hit_car);
  const car::State *dyn =
      (others != nullptr && hit_car >= 0) ? &others[hit_car] : nullptr;
  car::calc_friction_impulse(cs, inertia, w, fr, dyn);
}

template <int32_t C>
__device__ inline void warp_build_pairs_and_check(ArenaScratch<C> &ws,
                                                  const Shared &shared,
                                                  int32_t num_cars) {
  bool need = false;
  bool any_ball = false;
  for (int32_t k = 0; k < num_cars; ++k) {
    if (ws.hc[k].valid)
      any_ball = true;
    if (ws.hc[k].valid || ws.wl[k].count > 0)
      need = true;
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
__device__ inline int32_t
build_raw_contact_refs(ArenaScratch<C> &ws, int32_t num_cars, uint32_t demoed,
                       bool ball_hit, bool asleep) {
  int32_t n = 0;
  constexpr int32_t cap = pair::MatchSysTraits<C>::kMaxRows;
  for (int32_t k = 0; k < num_cars; ++k) {
    if (ws.hc[k].valid && n < cap)
      ws.raw_refs[n++] = static_cast<uint16_t>((0u << 14) | k);
  }
  for (int32_t p = 0; p < ws.pairs.count; ++p) {
    const int32_t mc = ws.pairs.cc[p].count;
    for (int32_t i = 0; i < mc; ++i) {
      if (n < cap)
        ws.raw_refs[n++] = static_cast<uint16_t>((1u << 14) | (p << 4) | i);
    }
  }
  for (int32_t k = 0; k < num_cars; ++k) {
    if ((demoed & (1u << k)) != 0u)
      continue;
    const int32_t wc = ws.wl[k].count;
    for (int32_t i = 0; i < wc; ++i) {
      if (n < cap)
        ws.raw_refs[n++] = static_cast<uint16_t>((2u << 14) | (k << 4) | i);
    }
  }
  if (ball_hit && !asleep) {
    const int32_t bc = ws.ball_list.count;
    Vec3 total_n{};
    float total_dist = 0.f;
    for (int32_t i = 0; i < bc; ++i) {
      const ball::ListPoint &cp = ws.ball_list.pts[i];
      total_n += cp.normal;
      total_dist += length(cp.world_a - ws.a.ball.pos);
      if (n < cap)
        ws.raw_refs[n++] = static_cast<uint16_t>((3u << 14) | i);
    }
    if (bc > 0) {
      const float fbc = static_cast<float>(bc);
      ws.ball_avg_n = total_n / fbc;
      ws.ball_avg_dist = total_dist / fbc;
      if (n < cap)
        ws.raw_refs[n++] = static_cast<uint16_t>((3u << 14) | 0x3FFFu);
    }
  }
  return n;
}

template <int32_t C>
__device__ inline void
warp_make_contact_lane(ArenaScratch<C> &ws, uint16_t desc, int32_t &a_idx,
                       int32_t &b_idx, Vec3 &n, Vec3 &rel1, Vec3 &rel2,
                       float &dist, float &fric, float &rest, bool &special,
                       bool &with_fric) {
  const uint32_t kind = static_cast<uint32_t>(desc) >> 14;
  if (kind == 0u) {
    const int32_t k = static_cast<int32_t>(desc & 0x3FFFu);
    const pair::HitContact &hc = ws.hc[k];
    a_idx = 1 + k;
    b_idx = 0;
    n = hc.normal;
    rel1 = hc.pos_car - ws.a.cars[k].pos;
    rel2 = hc.pos_ball - ws.a.ball.pos;
    dist = hc.depth;
    fric = pair::kCarBallFriction;
    rest = pair::kCarBallRestitution;
    special = false;
    with_fric = true;
  } else if (kind == 1u) {
    const int32_t p = static_cast<int32_t>((desc >> 4) & 0x3FFu);
    const int32_t i = static_cast<int32_t>(desc & 0xFu);
    const int32_t ca = ws.pairs.car_a[p];
    const int32_t cb = ws.pairs.car_b[p];
    const carcar::Contact &pt = ws.pairs.cc[p].pts[i];
    a_idx = 1 + ca;
    b_idx = 1 + cb;
    n = pt.normal;
    rel1 = pt.point_a - ws.a.cars[ca].pos;
    rel2 = pt.point_b - ws.a.cars[cb].pos;
    dist = pt.dist;
    fric = carcar::kCarCarFriction;
    rest = carcar::kCarCarRestitution;
    special = false;
    with_fric = true;
  } else if (kind == 2u) {
    const int32_t k = static_cast<int32_t>((desc >> 4) & 0x3FFu);
    const int32_t i = static_cast<int32_t>(desc & 0xFu);
    const world::CarContact &wc = ws.wl[k].pts[i];
    a_idx = 1 + k;
    b_idx = -1;
    n = wc.normal;
    rel1 = wc.point - ws.a.cars[k].pos;
    rel2 = Vec3{};
    dist = wc.depth;
    fric = world::kCarWorldFriction;
    rest = world::kCarWorldRestitution;
    special = false;
    with_fric = true;
  } else {
    const uint32_t sub = static_cast<uint32_t>(desc & 0x3FFFu);
    a_idx = 0;
    b_idx = -1;
    fric = ball::kFriction;
    rest = ball::kRestitution;
    if (sub == 0x3FFFu) {
      n = ws.ball_avg_n;
      dist = ws.ball_avg_dist;
      rel1 = n * -dist;
      special = false;
      with_fric = true;
    } else {
      const ball::ListPoint &cp = ws.ball_list.pts[sub];
      n = cp.normal;
      rel1 = cp.world_a - ws.a.ball.pos;
      dist = cp.dist;
      special = true;
      with_fric = false;
    }
    rel2 = Vec3{};
  }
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
  if (lane == 0) {
    ws.raw_count = build_raw_contact_refs(ws, num_cars, demoed,
                                          ws.ball_hit != 0, ws.asleep != 0);
  }
  __syncwarp();
  const int32_t n_raw = ws.raw_count;
  const unsigned lt_mask = (1u << static_cast<unsigned>(lane)) - 1u;
  for (int32_t base = 0; base < n_raw; base += 32) {
    const int32_t idx = base + lane;
    const bool active = idx < n_raw;
    int32_t a_idx = -1;
    int32_t b_idx = -1;
    Vec3 n{};
    Vec3 rel1{};
    Vec3 rel2{};
    float dist = 0.f;
    float fric = 0.f;
    float rest = 0.f;
    bool special = false;
    bool with_fric = false;
    solve::RowWork rw{};
    solve::FrictionWork fw{};
    if (active) {
      warp_make_contact_lane(ws, ws.raw_refs[idx], a_idx, b_idx, n, rel1, rel2,
                             dist, fric, rest, special, with_fric);
      rw = solve::make_contact(sys, a_idx, b_idx, n, rel1, rel2, dist, fric,
                               rest, special);
      if (with_fric) {
        const Vec3 fdir =
            solve::friction_direction(sys, rw.row.a, rw.row.b, n, rel1, rel2);
        fw =
            solve::make_friction(sys, rw.row, 0, rw.friction, fdir, rel1, rel2);
      }
    }
    const unsigned active_mask = __ballot_sync(0xffffffffu, active);
    const unsigned pair_mask = __ballot_sync(0xffffffffu, active && b_idx >= 0);
    const unsigned fric_mask = __ballot_sync(0xffffffffu, active && with_fric);
    const unsigned pen_mask =
        __ballot_sync(0xffffffffu, active && rw.row.rhs_pen != 0.f);
    const int32_t batch_c = __popc(active_mask);
    const int32_t batch_p = __popc(pair_mask);
    const int32_t batch_f = __popc(fric_mask);
    const int32_t cur_c = sys.num_contacts;
    const int32_t cur_p = sys.num_pairs;
    const int32_t cur_f = sys.num_frictions;
    if (cur_c + batch_c <= CoupledSysT<C>::kMaxRowsCap &&
        cur_p + batch_p <= CoupledSysT<C>::kMaxPairRowsCap &&
        cur_f + batch_f <= CoupledSysT<C>::kMaxFrictionsCap) {
      if (active) {
        const int32_t c_slot = cur_c + lane;
        int8_t pair_slot = -1;
        if (b_idx >= 0) {
          pair_slot = static_cast<int8_t>(cur_p + __popc(pair_mask & lt_mask));
          sys.contact_t2[pair_slot] = rw.t2;
          sys.contact_c2[pair_slot] = rw.c2;
        }
        sys.contacts[c_slot] = rw.row;
        sys.contacts[c_slot].pair_slot = pair_slot;
        if (with_fric) {
          const int32_t f_slot = cur_f + __popc(fric_mask & lt_mask);
          fw.row.contact = static_cast<int16_t>(c_slot);
          sys.frictions[f_slot] = fw.row;
          if (pair_slot >= 0) {
            sys.friction_t2[pair_slot] = fw.t2;
            sys.friction_c2[pair_slot] = fw.c2;
          }
          sys.contacts[c_slot].flags |= solve::kRowHasFriction;
        }
      }
      if (lane == 0) {
        sys.num_contacts = cur_c + batch_c;
        sys.num_pairs = cur_p + batch_p;
        sys.num_frictions = cur_f + batch_f;
        if (pen_mask != 0u)
          sys.has_pen = true;
      }
      __syncwarp();
    } else {
      if (lane == 0) {
        for (int32_t i = 0; i < batch_c; ++i) {
          int32_t ca, cb;
          Vec3 cn, cr1, cr2;
          float cdist, cfric, crest;
          bool cspec, cwf;
          warp_make_contact_lane(ws, ws.raw_refs[base + i], ca, cb, cn, cr1,
                                 cr2, cdist, cfric, crest, cspec, cwf);
          const auto crw = solve::make_contact(sys, ca, cb, cn, cr1, cr2, cdist,
                                               cfric, crest, cspec);
          solve::add_contact(sys, crw, cn, cr1, cr2, cwf);
        }
      }
      __syncwarp();
    }
  }
  if (lane < num_cars && ((demoed & (1u << lane)) == 0u) &&
      ws.wl[lane].count > 0) {
    ws.a.cars[lane].world_contact = true;
    ws.a.cars[lane].world_normal =
        ws.wl[lane].pts[ws.wl[lane].count - 1].normal;
  }
  __syncwarp();
  if (lane == 0) {
    solve::solve(sys);
    if (ws.ball_hit != 0)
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
  }
  __syncwarp();
  if (lane == 0)
    warp_build_pairs_and_check(ws, shared, num_cars);
  __syncwarp();
  if (ws.need_coupled == 0) {
    if (lane < num_cars && !ws.a.cars[lane].is_demoed)
      car::integrate_free(ws.a.cars[lane], shared.cfg, ws.f[lane], kDt);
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
__global__ void __launch_bounds__(kColdWarpsPerBlock<C> * 32,
                                  C <= 2 ? 7 : (C <= 4 ? 4 : 3))
    step_match_cold_warp_kernel(SoaBuffer state, const float *controls,
                                const __grid_constant__ Shared shared,
                                unsigned long long *stats,
                                const int32_t *active_count,
                                const int32_t *active, const uint8_t *remaining,
                                int32_t num_blue, int32_t num_cars,
                                int32_t ticks) {
  constexpr int32_t W = kColdWarpsPerBlock<C>;
  static_assert(alignof(ArenaScratch<C>) <= 16);
  static_assert(offsetof(ArenaScratch<C>, a) == 0);
  constexpr size_t kScratchVecs = (sizeof(ArenaScratch<C>) + 15) / 16;
  __shared__ uint4 smem_raw[W][kScratchVecs];
  static_assert(sizeof(smem_raw) <= 49152);
  const int32_t warp_in_block = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t slot = blockIdx.x * W + warp_in_block;
  if (slot >= *active_count)
    return;
  ArenaScratch<C> &ws =
      *reinterpret_cast<ArenaScratch<C> *>(smem_raw[warp_in_block]);
  uint32_t *a_words = reinterpret_cast<uint32_t *>(smem_raw[warp_in_block]);
  const int32_t idx = active[slot];
  for (int32_t off = lane; off < kStructWords<ArenaMatch<C>>; off += 32) {
    a_words[off] = state.words[static_cast<size_t>(off) * state.capacity + idx];
  }
  if (lane < num_cars) {
    ws.ctrls[lane] = decode_controls(
        controls +
        (static_cast<size_t>(idx) * num_cars + lane) * kControlWidth);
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
  if (lane == 0)
    accumulate_match_stats<C>(ws.a, num_blue, num_cars, stats);
}

} // namespace rsc::env
