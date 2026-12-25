#include <cstdint>
#include <cstdio>
#include <cstring>

#include "rsc/arena_geom.h"
#include "rsc/broadphase.h"
#include "rsc/cmf.h"
#include "rsc/env_step.h"
#include "rsc/interior_box.h"

namespace {

using rsc::env::ArenaMatch;
constexpr int32_t kMax = rsc::env::kMaxMatchCars;
constexpr int32_t kTicks = 8;

struct Rng {
  uint32_t state;

  float uniform(float lo, float hi) {
    state = state * 1664525u + 1013904223u;
    const float t = static_cast<float>(state >> 8) * (1.f / 16777216.f);
    return lo + (hi - lo) * t;
  }
  bool coin(float p) { return uniform(0.f, 1.f) < p; }
};

void random_controls(Rng &r, rsc::car::Controls (&out)[kMax]) {
  for (rsc::car::Controls &c : out) {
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
int32_t kernel_like_step(ArenaMatch<C> &a, const rsc::car::Controls *ctrls,
                         const rsc::env::Shared &sh, int32_t num_blue,
                         int32_t num_cars) {
  rsc::car::Controls local[C];
  for (int32_t k = 0; k < C; ++k)
    local[k] = ctrls[k];
  int32_t done = 0;
  if (rsc::env::hot_tick_eligible_match<C>(a, sh, num_cars))
    done = rsc::env::step_match_hot_progress<C>(a, local, sh, kTicks, num_cars,
                                                true);
  if (done == 0)
    rsc::env::clear_match_events<C>(a, num_cars);
  if (done < kTicks)
    rsc::env::step_match_ticks<C>(a, local, sh, kTicks - done, num_blue,
                                  num_cars);
  return done;
}

template <int32_t C>
bool same_active(const ArenaMatch<C> &n, const ArenaMatch<kMax> &m,
                 int32_t num_cars) {
  bool ok = std::memcmp(&n.ball, &m.ball, sizeof(n.ball)) == 0 &&
            std::memcmp(&n.pads, &m.pads, sizeof(n.pads)) == 0 &&
            n.tick == m.tick && n.rng_state == m.rng_state && n.goal == m.goal;
  for (int32_t k = 0; k < num_cars; ++k) {
    ok = ok && std::memcmp(&n.cars[k], &m.cars[k], sizeof(n.cars[k])) == 0 &&
         n.touch[k] == m.touch[k] && n.bump[k] == m.bump[k] &&
         n.demo[k] == m.demo[k] && n.pickup[k] == m.pickup[k];
  }
  return ok;
}

template <int32_t C>
int32_t run_episode(const rsc::env::Shared &sh, int32_t team, uint32_t seed,
                    int32_t steps, int32_t &hot_ticks) {
  const int32_t num_cars = 2 * team;
  ArenaMatch<C> native;
  ArenaMatch<kMax> mixed;
  rsc::env::reset_match_kickoff<C>(native, seed, team, num_cars);
  rsc::env::reset_match_kickoff<kMax>(mixed, seed, team, num_cars);
  Rng rng{seed * 2654435761u + 1u};
  for (int32_t s = 0; s < steps; ++s) {
    rsc::car::Controls ctrls[kMax];
    random_controls(rng, ctrls);
    hot_ticks += kernel_like_step<C>(native, ctrls, sh, team, num_cars);
    kernel_like_step<kMax>(mixed, ctrls, sh, team, num_cars);
    if (!same_active<C>(native, mixed, num_cars)) {
      std::fprintf(stderr, "%dv%d seed %u diverged at step %d\n", team, team,
                   seed, s);
      return 1;
    }
    if (native.goal != 0) {
      rsc::env::reset_match_kickoff<C>(native, seed + s, team, num_cars);
      rsc::env::reset_match_kickoff<kMax>(mixed, seed + s, team, num_cars);
    }
  }
  return 0;
}

int32_t check_mode_packing() {
  int32_t bad = 0;
  for (int32_t t = 1; t <= 3; ++t) {
    const int32_t cars = 2 * t;
    const int32_t bucket = (cars > 2 ? 1 : 0) + (cars > 4 ? 1 : 0);
    const uint32_t binding_form =
        static_cast<uint32_t>(t + t * 256 + cars * 65536 + bucket * 16777216);
    const uint32_t m = rsc::env::pack_mode(t, t);
    bad += m != binding_form || rsc::env::mode_num_blue(m) != t ||
           rsc::env::mode_num_cars(m) != cars ||
           rsc::env::mode_bucket(m) != rsc::env::match_bucket_id(cars);
  }
  return bad;
}

template <int32_t C> struct ExportBuf {
  float ball[rsc::env::kExport1v1BallWidth];
  float cars[C * rsc::env::kExport1v1CarWidth];
  int32_t flags[C];
  float pads[rsc::pads::kNumPads];
  int32_t events[1 + 3 * C];
};

int32_t check_padded_export() {
  ArenaMatch<kMax> a;
  rsc::env::reset_match_kickoff<kMax>(a, 5u, 2, 4);
  a.touch[1] = 3;
  ExportBuf<kMax> full;
  ExportBuf<kMax> padded;
  std::memset(&padded, 0x7F, sizeof(padded));
  rsc::env::export_match_state<kMax>(a, 4, full.ball, full.cars, full.flags,
                                     full.pads, full.events);
  rsc::env::export_match_padded<kMax>(a, kMax, padded.ball, padded.cars,
                                      padded.flags, padded.pads, padded.events);
  int32_t bad = std::memcmp(full.cars, padded.cars,
                            4 * rsc::env::kExport1v1CarWidth * 4) != 0;
  for (int32_t j = 4 * rsc::env::kExport1v1CarWidth;
       j < kMax * rsc::env::kExport1v1CarWidth; ++j)
    bad += padded.cars[j] != 0.f;
  bad += padded.flags[4] != 0 || padded.flags[5] != 0;
  bad += padded.events[1 + 1] != 3 || padded.events[1 + 4] != 0;
  ExportBuf<4> same;
  rsc::env::export_match_padded<kMax>(a, 4, same.ball, same.cars, same.flags,
                                      same.pads, same.events);
  bad += std::memcmp(same.events, full.events, sizeof(same.events)) != 0;
  bad += std::memcmp(same.cars, full.cars, sizeof(same.cars)) != 0;
  return bad;
}

int32_t run_mixed_parity(const rsc::env::Shared &sh) {
  const int32_t pack_bad = check_mode_packing();
  const int32_t export_bad = check_padded_export();
  if (pack_bad != 0 || export_bad != 0) {
    std::fprintf(stderr, "mode packing bad=%d padded export bad=%d\n", pack_bad,
                 export_bad);
    return 1;
  }
  int32_t failed = 0;
  int32_t hot[3] = {};
  for (uint32_t seed = 1; seed <= 24; ++seed) {
    failed += run_episode<2>(sh, 1, seed, 60, hot[0]);
    failed += run_episode<4>(sh, 2, seed, 60, hot[1]);
    failed += run_episode<6>(sh, 3, seed, 60, hot[2]);
  }
  std::printf("mixed parity: %d failures, hot ticks 1v1=%d 2v2=%d 3v3=%d\n",
              failed, hot[0], hot[1], hot[2]);
  return failed == 0 && hot[0] > 0 && hot[1] > 0 ? 0 : 1;
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: test_mixed <soccar dir>\n");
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
  return run_mixed_parity(sh);
}
