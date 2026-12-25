#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "rsc/arena_geom.h"
#include "rsc/broadphase.h"
#include "rsc/cmf.h"
#include "rsc/env_step.h"
#include "rsc/hot_soa.h"
#include "rsc/interior_box.h"

namespace {

using rsc::env::ArenaMatch;
using rsc::env::SoaBuffer;
constexpr int32_t kTicks = 8;
constexpr int32_t kCap = 3;
constexpr int32_t kIdx = 1;
constexpr uint32_t kFill = 0xA5A5A5A5u;

struct Rng {
  uint32_t state;

  float uniform(float lo, float hi) {
    state = state * 1664525u + 1013904223u;
    const float t = static_cast<float>(state >> 8) * (1.f / 16777216.f);
    return lo + (hi - lo) * t;
  }
  bool coin(float p) { return uniform(0.f, 1.f) < p; }
  int32_t below(int32_t n) {
    return static_cast<int32_t>(uniform(0.f, static_cast<float>(n)));
  }
};

template <int32_t C> struct Soa {
  static constexpr size_t kWords = sizeof(ArenaMatch<C>) / 4;
  std::vector<uint32_t> words = std::vector<uint32_t>(kWords * kCap, kFill);

  SoaBuffer view() { return {words.data(), kCap}; }

  void put(const ArenaMatch<C> &a) {
    uint32_t src[kWords];
    std::memcpy(src, &a, sizeof(a));
    for (size_t w = 0; w < kWords; ++w)
      words[w * kCap + kIdx] = src[w];
  }

  ArenaMatch<C> get() const {
    uint32_t dst[kWords];
    for (size_t w = 0; w < kWords; ++w)
      dst[w] = words[w * kCap + kIdx];
    ArenaMatch<C> a;
    std::memcpy(&a, dst, sizeof(a));
    return a;
  }

  bool neighbours_untouched() const {
    for (size_t w = 0; w < kWords; ++w) {
      for (int32_t i = 0; i < kCap; ++i) {
        if (i != kIdx && words[w * kCap + i] != kFill)
          return false;
      }
    }
    return true;
  }
};

void random_controls(Rng &r, rsc::car::Controls *out, int32_t n) {
  for (int32_t k = 0; k < n; ++k) {
    rsc::car::Controls &c = out[k];
    c.throttle = r.uniform(-1.f, 1.f);
    c.steer = r.uniform(-1.f, 1.f);
    c.pitch = r.uniform(-1.f, 1.f);
    c.yaw = r.uniform(-1.f, 1.f);
    c.roll = r.uniform(-1.f, 1.f);
    c.jump = r.coin(0.15f);
    c.boost = r.coin(0.5f);
    c.handbrake = r.coin(0.1f);
  }
}

template <int32_t C>
bool eligible_hot(const rsc::ball::BallState &b, const rsc::car::HotCar *cars,
                  const bool *demoed, const rsc::env::Shared &sh,
                  int32_t num_cars) {
  const rsc::car::BoxDims dims = rsc::car::box_dims(sh.cfg);
  const float ball_reach = rsc::ball::kRadius + dims.margin +
                           rsc::length(dims.core) +
                           rsc::ball::breaking_threshold() + 0.4f;
  rsc::Vec3 lo[C];
  rsc::Vec3 hi[C];
  for (int32_t k = 0; k < num_cars; ++k) {
    if (!rsc::env::hot_car_decoupled_ext(cars[k], demoed[k], b, ball_reach,
                                         sh.cfg, lo[k], hi[k])) {
      return false;
    }
    if (!rsc::env::car_world_free_with_aabb(cars[k], lo[k], hi[k], sh))
      return false;
  }
  const rsc::Vec3 pad = {0.4f, 0.4f, 0.4f};
  for (int32_t i = 0; i < num_cars; ++i) {
    for (int32_t j = i + 1; j < num_cars; ++j) {
      if (rsc::boxes_overlap(lo[i] - pad, hi[i] + pad, lo[j] - pad,
                             hi[j] + pad)) {
        return false;
      }
    }
  }
  return rsc::env::hot_ball_free(b, sh);
}

// Mirrors subwarp_run_hot_ticks with the lanes run one after another; the
// shuffles there only broadcast values these loops share directly.
template <int32_t C>
int32_t emulate_hot_step(Soa<C> &soa, const rsc::car::Controls *ctrls,
                         const rsc::env::Shared &sh, int32_t num_cars) {
  namespace env = rsc::env;
  SoaBuffer s = soa.view();
  rsc::ball::BallState ball = env::load_soa_ball<C>(s, kIdx);
  rsc::car::HotCar cars[C] = {};
  bool demoed[C] = {};
  for (int32_t k = 0; k < num_cars; ++k)
    env::load_soa_hot_car_probe<C>(s, kIdx, k, cars[k], demoed[k]);
  if (!eligible_hot<C>(ball, cars, demoed, sh, num_cars))
    return 0;
  uint32_t conds[C] = {};
  float af_timer[C] = {};
  for (int32_t k = 0; k < num_cars; ++k)
    conds[k] = env::load_soa_hot_car<C>(s, kIdx, k, cars[k], af_timer[k]);
  env::HotArenaScalars h = env::load_hot_arena<C>(s, kIdx);
  int32_t pickup[C] = {};
  int32_t done = 0;
  const bool no_demo[C] = {};
  for (; done < kTicks; ++done) {
    if (done > 0 && !eligible_hot<C>(ball, cars, no_demo, sh, num_cars))
      break;
    env::soa_pads_pre_tick<C>(s, kIdx, h.active_bits);
    h.rng_state = rsc::env::xorshift32(h.rng_state);
    float pre_boost[C];
    for (int32_t k = 0; k < num_cars; ++k) {
      pre_boost[k] = cars[k].boost;
      rsc::Vec3 wn{};
      if (done == 0 && cars[k].world_contact) {
        wn = env::load_soa_vec3_at(s, kIdx,
                                   env::soa_car_base<C>(k) +
                                       offsetof(rsc::car::State, world_normal));
      }
      env::hot_car_tick_fast(cars[k], ctrls[k], sh, wn, af_timer[k]);
    }
    env::hot_ball_tick(ball, h.goal, sh);
    uint64_t masks[C] = {};
    for (int32_t k = 0; k < num_cars; ++k) {
      masks[k] = env::soa_pads_check_car_active<C>(s, kIdx, cars[k], sh, k,
                                                   h.locked_bits);
    }
    float add[C] = {};
    env::soa_pads_resolve<C>(s, kIdx, masks, num_cars, h, add);
    for (int32_t k = 0; k < num_cars; ++k) {
      env::apply_pad_boost(cars[k], add[k]);
      pickup[k] += cars[k].boost > pre_boost[k] ? 1 : 0;
    }
    ++h.tick;
  }
  for (int32_t k = 0; k < num_cars; ++k) {
    env::store_hot_car_fast<C>(s, kIdx, k, cars[k], af_timer[k],
                               conds[k] | env::hot_cond_bits(cars[k]), done,
                               pickup[k]);
  }
  env::store_hot_arena<C>(s, kIdx, ball, h);
  return done;
}

bool cond_live(const rsc::car::State &c, rsc::env::HotCond cond) {
  return ((rsc::env::hot_cond_bits(c) >> cond) & 1u) != 0u;
}

bool bytes_equal(const void *a, const void *b, uint32_t off, uint32_t size) {
  return std::memcmp(static_cast<const uint8_t *>(a) + off,
                     static_cast<const uint8_t *>(b) + off, size) == 0;
}

// Compares every classified field; a conditional field only while its flag
// is set, because the hot path leaves it stale otherwise.
bool same_car(const rsc::car::State &ref, const rsc::car::State &got) {
  using rsc::env::kHotCarFields;
  for (const rsc::env::HotField &f : kHotCarFields) {
    if (f.cond != rsc::env::kHotAlways && !cond_live(ref, f.cond))
      continue;
    if (!bytes_equal(&ref, &got, f.off, f.size))
      return false;
  }
  return true;
}

template <int32_t C>
bool same_arena(const ArenaMatch<C> &ref, const ArenaMatch<C> &got,
                int32_t num_cars) {
  bool ok = std::memcmp(&ref.ball, &got.ball, sizeof(ref.ball)) == 0 &&
            std::memcmp(&ref.pads, &got.pads, sizeof(ref.pads)) == 0 &&
            ref.tick == got.tick && ref.rng_state == got.rng_state &&
            ref.goal == got.goal && ref.mode == got.mode;
  for (int32_t k = 0; k < num_cars; ++k) {
    ok = ok && same_car(ref.cars[k], got.cars[k]) &&
         ref.touch[k] == got.touch[k] && ref.bump[k] == got.bump[k] &&
         ref.demo[k] == got.demo[k] && ref.pickup[k] == got.pickup[k];
  }
  return ok;
}

template <int32_t C>
void describe_diff(const ArenaMatch<C> &ref, const ArenaMatch<C> &got,
                   int32_t num_cars) {
  if (std::memcmp(&ref.ball, &got.ball, sizeof(ref.ball)) != 0)
    std::fprintf(stderr, "  ball differs\n");
  if (std::memcmp(&ref.pads, &got.pads, sizeof(ref.pads)) != 0)
    std::fprintf(stderr, "  pads differ\n");
  if (ref.tick != got.tick || ref.rng_state != got.rng_state ||
      ref.goal != got.goal)
    std::fprintf(stderr, "  tick/rng/goal differ\n");
  for (int32_t k = 0; k < num_cars; ++k) {
    for (const rsc::env::HotField &f : rsc::env::kHotCarFields) {
      if (!bytes_equal(&ref.cars[k], &got.cars[k], f.off, f.size))
        std::fprintf(stderr, "  car %d field at byte %u differs\n", k, f.off);
    }
    for (int32_t w = 0; w < 4; ++w) {
      for (const rsc::env::HotField &f : rsc::env::kHotWheelFields) {
        const uint32_t off = rsc::env::car_wheel_off(w, f.off);
        float rv, gv;
        std::memcpy(&rv, reinterpret_cast<const uint8_t *>(&ref.cars[k]) + off,
                    4);
        std::memcpy(&gv, reinterpret_cast<const uint8_t *>(&got.cars[k]) + off,
                    4);
        if (!bytes_equal(&ref.cars[k], &got.cars[k], off, f.size))
          std::fprintf(stderr, "    wheel %d field +%u ref=%g got=%g\n", w,
                       f.off, rv, gv);
      }
    }
    if (ref.pickup[k] != got.pickup[k] || ref.touch[k] != got.touch[k])
      std::fprintf(stderr, "  car %d events differ\n", k);
  }
}

struct HotCounts {
  int32_t checked = 0;
  int32_t partial = 0;
  int32_t flipping = 0;
  int32_t failed = 0;
  int32_t cold_failed = 0;
};

// The hot path is only a shortcut: for the ticks it takes, the cold step must
// produce the same arena.
template <int32_t C>
bool hot_matches_cold(const ArenaMatch<C> &start, const ArenaMatch<C> &hot,
                      const rsc::car::Controls *ctrls,
                      const rsc::env::Shared &sh, int32_t num_cars,
                      int32_t done) {
  ArenaMatch<C> cold = start;
  rsc::car::Controls local[C];
  for (int32_t k = 0; k < C; ++k)
    local[k] = ctrls[k];
  rsc::env::clear_match_events<C>(cold, num_cars);
  rsc::env::step_match_ticks<C>(cold, local, sh, done, num_cars / 2, num_cars);
  return same_arena<C>(cold, hot, num_cars);
}

template <int32_t C>
void check_hot_step(const ArenaMatch<C> &a, const rsc::car::Controls *ctrls,
                    const rsc::env::Shared &sh, int32_t num_cars,
                    HotCounts &n) {
  if (!rsc::env::hot_tick_eligible_match<C>(a, sh, num_cars))
    return;
  ArenaMatch<C> ref = a;
  rsc::car::Controls local[C];
  for (int32_t k = 0; k < C; ++k)
    local[k] = ctrls[k];
  const int32_t ref_done = rsc::env::step_match_hot_progress<C>(
      ref, local, sh, kTicks, num_cars, true);
  Soa<C> soa;
  soa.put(a);
  const int32_t got_done = emulate_hot_step<C>(soa, ctrls, sh, num_cars);
  ++n.checked;
  n.partial += ref_done < kTicks ? 1 : 0;
  for (int32_t k = 0; k < num_cars; ++k)
    n.flipping += ref.cars[k].is_flipping || ref.cars[k].is_auto_flipping();
  if (ref_done > 0 &&
      !hot_matches_cold<C>(a, ref, ctrls, sh, num_cars, ref_done)) {
    if (n.cold_failed < 5)
      std::fprintf(stderr, "hot vs cold mismatch: C=%d done=%d\n", C, ref_done);
    if (n.cold_failed < 1) {
      ArenaMatch<C> cold = a;
      rsc::car::Controls local2[C];
      for (int32_t k = 0; k < C; ++k)
        local2[k] = ctrls[k];
      rsc::env::clear_match_events<C>(cold, num_cars);
      rsc::env::step_match_ticks<C>(cold, local2, sh, ref_done, num_cars / 2,
                                    num_cars);
      describe_diff<C>(cold, ref, num_cars);
    }
    ++n.cold_failed;
  }
  if (ref_done != got_done || !same_arena<C>(ref, soa.get(), num_cars) ||
      !soa.neighbours_untouched()) {
    if (n.failed < 5)
      std::fprintf(stderr, "hot step mismatch: C=%d ref_done=%d got_done=%d\n",
                   C, ref_done, got_done);
    if (n.failed < 2)
      describe_diff<C>(ref, soa.get(), num_cars);
    ++n.failed;
  }
}

template <int32_t C>
void run_hot_episodes(const rsc::env::Shared &sh, int32_t team, HotCounts &n) {
  const int32_t num_cars = 2 * team;
  for (uint32_t seed = 1; seed <= 32; ++seed) {
    ArenaMatch<C> a;
    rsc::env::reset_match_kickoff<C>(a, seed, team, num_cars);
    Rng rng{seed * 2654435761u + 7u};
    for (int32_t step = 0; step < 90; ++step) {
      rsc::car::Controls ctrls[C];
      random_controls(rng, ctrls, C);
      check_hot_step<C>(a, ctrls, sh, num_cars, n);
      rsc::env::clear_match_events<C>(a, num_cars);
      rsc::env::step_match_ticks<C>(a, ctrls, sh, kTicks, team, num_cars);
      if (a.goal != 0)
        rsc::env::reset_match_kickoff<C>(a, seed + step, team, num_cars);
    }
  }
}

template <int32_t C> void random_pads(Rng &r, rsc::pads::PadState &st) {
  float cd[rsc::pads::kNumPads];
  for (float &v : cd)
    v = r.coin(0.5f) ? 0.f : r.uniform(0.f, 10.f);
  for (int32_t i = 0; i < rsc::pads::kNumPads; ++i)
    cd[i] = r.coin(0.1f) ? rsc::env::kDt * 0.5f : cd[i];
  rsc::pads::set_cooldowns(st, cd);
  uint64_t locked = 0;
  for (int32_t i = 0; i < rsc::pads::kNumPads; ++i) {
    const uint8_t id = r.coin(0.3f) ? static_cast<uint8_t>(1 + r.below(C)) : 0;
    st.prev_locked[i] = id;
    locked |= id != 0 ? uint64_t{1} << i : 0u;
  }
  rsc::pads::put_mask(st.locked_bits, locked);
}

template <int32_t C>
void place_car_near_pad(Rng &r, const rsc::pads::PadLayout &l,
                        rsc::car::State &c) {
  const rsc::Vec3 p = l.pos_uu[r.below(rsc::pads::kNumPads)];
  const rsc::Vec3 uu = {p.x + r.uniform(-220.f, 220.f),
                        p.y + r.uniform(-220.f, 220.f),
                        p.z + r.uniform(-60.f, 120.f)};
  c.pos = uu * rsc::kUuToBt;
  c.boost = r.coin(0.15f) ? rsc::pads::kBoostMax : r.uniform(0.f, 100.f);
  c.is_demoed = r.coin(0.05f);
}

template <int32_t C> bool check_pad_case(Rng &r, const rsc::env::Shared &sh) {
  namespace env = rsc::env;
  ArenaMatch<C> a;
  random_pads<C>(r, a.pads);
  for (int32_t k = 0; k < C; ++k)
    place_car_near_pad<C>(r, *sh.layout, a.cars[k]);
  Soa<C> soa;
  soa.put(a);
  rsc::pads::PadLocksT<C> locks;
  rsc::pads::pre_tick(a.pads, locks, env::kDt);
  rsc::pads::CarRef refs[C];
  for (int32_t k = 0; k < C; ++k) {
    refs[k] = {&a.cars[k], static_cast<uint32_t>(k + 1), a.cars[k].is_demoed};
    rsc::pads::check_car(*sh.layout, a.pads, locks, k, refs[k], sh.cfg);
  }
  rsc::pads::post_tick(a.pads, locks, refs, C);
  SoaBuffer s = soa.view();
  env::HotArenaScalars h = env::load_hot_arena<C>(s, kIdx);
  env::soa_pads_pre_tick<C>(s, kIdx, h.active_bits);
  ArenaMatch<C> b = soa.get();
  uint64_t masks[C] = {};
  for (int32_t k = 0; k < C; ++k)
    masks[k] =
        env::soa_pads_check_car<C>(s, kIdx, b.cars[k], sh, k, h.locked_bits);
  float add[C] = {};
  env::soa_pads_resolve<C>(s, kIdx, masks, C, h, add);
  b = soa.get();
  rsc::pads::put_mask(b.pads.active_bits, h.active_bits);
  rsc::pads::put_mask(b.pads.locked_bits, h.locked_bits);
  bool ok = std::memcmp(&a.pads, &b.pads, sizeof(a.pads)) == 0;
  for (int32_t k = 0; k < C; ++k) {
    env::apply_pad_boost(b.cars[k], add[k]);
    ok = ok && a.cars[k].boost == b.cars[k].boost;
  }
  return ok;
}

int32_t run_pad_fuzz(const rsc::env::Shared &sh) {
  Rng r{12345u};
  int32_t failed = 0;
  for (int32_t i = 0; i < 4000; ++i) {
    failed += check_pad_case<2>(r, sh) ? 0 : 1;
    failed += check_pad_case<6>(r, sh) ? 0 : 1;
  }
  return failed;
}

int32_t run_all(const rsc::env::Shared &sh) {
  HotCounts n;
  run_hot_episodes<2>(sh, 1, n);
  run_hot_episodes<4>(sh, 2, n);
  run_hot_episodes<6>(sh, 3, n);
  const int32_t pad_failed = run_pad_fuzz(sh);
  std::printf("hot soa: %d/%d steps match (%d partial, %d flipping cars), "
              "%d hot-vs-cold mismatches, pad fuzz %d failures\n",
              n.checked - n.failed, n.checked, n.partial, n.flipping,
              n.cold_failed, pad_failed);
  const bool covered = n.checked >= 200 && n.partial > 0 && n.flipping > 0;
  if (!covered)
    std::fprintf(stderr, "hot soa: too few eligible cases to be meaningful\n");
  return n.failed == 0 && n.cold_failed == 0 && pad_failed == 0 && covered ? 0
                                                                           : 1;
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: test_hot_soa <soccar dir>\n");
    return 2;
  }
  auto meshes = rsc::load_arena_meshes(argv[1]);
  if (!meshes)
    return 1;
  const rsc::ArenaGeom geom = rsc::build_arena_geom(*meshes);
  const rsc::Broadphase bp = rsc::build_broadphase(*meshes);
  const rsc::pads::PadLayout layout = rsc::pads::make_pad_layout();
  rsc::env::Shared sh;
  sh.arena = geom.view();
  sh.bp = bp.view();
  sh.layout = &layout;
  if (argc > 2 && std::strcmp(argv[2], "--real-game") == 0)
    rsc::car::enable_real_game(sh.cfg);
  rsc::env::fill_interior_boxes(sh, geom.tris.data(),
                                static_cast<int32_t>(geom.tris.size()));
  return run_all(sh);
}
