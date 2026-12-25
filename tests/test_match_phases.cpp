#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "phase_driver.h"
#include "rsc/arena_geom.h"
#include "rsc/broadphase.h"
#include "rsc/cmf.h"
#include "rsc/grid_bp.h"
#include "rsc/interior_box.h"
#include "rsc/rl_step.h"
#include "rsc/zone_build.h"

namespace {

using namespace rsc;

constexpr int32_t kArenas = 4096;
constexpr int32_t kRounds = 4;
constexpr int32_t kControls = 16;

struct Batch {
  std::vector<uint32_t> state;
  std::vector<float> controls;
  std::vector<float> held;
  std::vector<rl::StepAccum> accum;

  Batch()
      : state(static_cast<size_t>(env::kArena1v1Words) * kArenas),
        controls(static_cast<size_t>(kControls) * kArenas),
        held(controls.size()),
        accum(kArenas) {}

  void load(int32_t i, env::Arena1v1Raw& raw) const {
    for (int32_t w = 0; w < env::kArena1v1Words; ++w)
      raw.words[w] = state[static_cast<size_t>(w) * kArenas + i];
  }

  void store(int32_t i, const env::Arena1v1Raw& raw) {
    for (int32_t w = 0; w < env::kArena1v1Words; ++w)
      state[static_cast<size_t>(w) * kArenas + i] = raw.words[w];
  }
};

Vec3 random_vec(std::mt19937& rng, float scale) {
  std::uniform_real_distribution<float> u(-scale, scale);
  const float x = u(rng);
  const float y = u(rng);
  return {x, y, u(rng)};
}

car::Mat3 random_basis(std::mt19937& rng) {
  const Vec3 f = normalized(random_vec(rng, 1.f));
  const Vec3 r = normalized(cross(random_vec(rng, 1.f), f));
  return {f, r, cross(f, r)};
}

Vec3 near_surface(const ArenaGeom& geom, std::mt19937& rng) {
  std::uniform_int_distribution<size_t> pick(0, geom.tris.size() - 1);
  const Tri& t = geom.tris[pick(rng)];
  const Vec3 mid = (t.a + t.b + t.c) * (1.f / 3.f);
  return mid + mid * (-1.5f / std::max(length(mid), 1.f)) +
         random_vec(rng, 1.f);
}

void randomize(env::Arena1v1& a, int32_t i, const ArenaGeom& geom,
               std::mt19937& rng) {
  env::reset_1v1_kickoff(a, 3u + static_cast<uint32_t>(i));
  if (i % 4 == 0) return;
  const Vec3 spot = near_surface(geom, rng);
  a.ball.pos = i % 4 == 1 ? near_surface(geom, rng) : spot;
  a.ball.vel = random_vec(rng, 40.f);
  a.ball.ang_vel = random_vec(rng, 5.f);
  if (i % 16 == 5) a.ball.pos = {0.f, i % 32 == 5 ? 102.f : -102.f, 4.f};
  for (car::State& c : a.cars) {
    c.pos = i % 4 == 1 ? near_surface(geom, rng) : spot + random_vec(rng, 2.5f);
    if (i % 3 != 0) c.basis = random_basis(rng);
    c.vel = random_vec(rng, 30.f);
    c.ang_vel = random_vec(rng, 5.f);
    c.boost = 60.f;
  }
  if (i % 16 == 7) {
    a.cars[0].is_demoed = true;
    a.cars[0].demo_respawn_timer = 0.05f;
  }
}

void randomize_controls(Batch& b, std::mt19937& rng) {
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  for (size_t k = 0; k < b.controls.size(); ++k)
    b.controls[k] = k % 8 < 5 ? u(rng) : (u(rng) > 0.f ? 1.f : 0.f);
}

void run_controls(env::Arena1v1& a, const float* c, const env::Shared& shared,
                  int32_t ticks, rl::StepAccum& accum) {
  if (a.goal != 0) return;
  const car::Controls controls[2] = {env::decode_controls(c),
                                     env::decode_controls(c + 8)};
  (void)rl::step_cold_progress(a, controls, shared, ticks, accum);
}

void step_reference(Batch& b, const env::Shared& shared, int32_t ticks,
                    int32_t delay) {
  for (int32_t i = 0; i < kArenas; ++i) {
    env::Arena1v1Raw raw;
    b.load(i, raw);
    env::Arena1v1& a = env::raw_arena(raw);
    env::clear_1v1_events(a);
    rl::clear_step_accum(b.accum[i]);
    const size_t at = static_cast<size_t>(i) * kControls;
    if (delay > 0) run_controls(a, &b.held[at], shared, delay, b.accum[i]);
    run_controls(a, &b.controls[at], shared, ticks - delay, b.accum[i]);
    b.store(i, raw);
  }
}

int32_t count_mismatches(const Batch& want, const Batch& got) {
  int32_t bad = 0;
  for (int32_t i = 0; i < kArenas; ++i) {
    env::Arena1v1Raw a;
    env::Arena1v1Raw b;
    want.load(i, a);
    got.load(i, b);
    const bool same =
        std::memcmp(a.words, b.words, sizeof(a.words)) == 0 &&
        std::memcmp(&want.accum[i], &got.accum[i], sizeof(rl::StepAccum)) == 0;
    bad += same ? 0 : 1;
  }
  return bad;
}

struct Outcome {
  int32_t mismatches = 0;
  uint32_t queued[rl::kNumQueues] = {};
};

Outcome compare_steps(const ArenaGeom& geom, const env::Shared& shared,
                      int32_t delay) {
  std::mt19937 rng(19);
  Batch want;
  for (int32_t i = 0; i < kArenas; ++i) {
    env::Arena1v1Raw raw;
    std::memset(&raw, 0, sizeof(raw));
    env::raw_arena(raw) = env::Arena1v1{};
    randomize(env::raw_arena(raw), i, geom, rng);
    want.store(i, raw);
  }
  Batch got = want;
  rl::PhaseDriver driver(kArenas);
  Outcome out;
  for (int32_t round = 0; round < kRounds; ++round) {
    const int32_t ticks = round == 0 ? 1 : 8;
    const int32_t held_ticks = std::min(delay, ticks - 1);
    want.held = want.controls;
    randomize_controls(want, rng);
    got.controls = want.controls;
    step_reference(want, shared, ticks, held_ticks);
    driver.step({got.state.data(), kArenas}, got.controls.data(), shared,
                got.accum.data(), ticks, want.held.data(), held_ticks);
    out.mismatches += count_mismatches(want, got);
    for (int32_t t = 0; t < ticks; ++t)
      for (int32_t q = 0; q < rl::kNumQueues; ++q)
        out.queued[q] += driver.queued(t, q);
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::printf("usage: test_match_phases <mesh_dir>\n");
    return 2;
  }
  const auto meshes = load_arena_meshes(argv[1]);
  if (!meshes) {
    std::printf("cannot load arena meshes from %s\n", argv[1]);
    return 2;
  }
  const ArenaGeom geom = build_arena_geom(*meshes);
  const Broadphase bp = build_broadphase(*meshes);
  const ArenaGrid grid = build_arena_grid(geom);
  const pads::PadLayout layout = pads::make_pad_layout();
  env::Shared shared;
  if (argc > 2 && std::strcmp(argv[2], "--real-game") == 0)
    car::enable_real_game(shared.cfg);
  const auto zones = build_arena_zones(geom, shared.cfg, 2.f);
  if (!zones) {
    std::printf("zone tables overflow their packing\n");
    return 2;
  }
  shared.arena = geom.view();
  shared.arena.grid = grid.view();
  shared.arena.zones = zones->view();
  shared.bp = bp.view();
  shared.layout = &layout;
  env::fill_interior_boxes(shared, geom.tris.data(),
                           static_cast<int32_t>(geom.tris.size()));
  const int32_t delayed = compare_steps(geom, shared, 7).mismatches;
  std::printf("delayed mismatches %d of %d\n", delayed, kArenas * kRounds);
  const Outcome out = compare_steps(geom, shared, 0);
  std::printf("mismatches %d of %d, queued:", out.mismatches,
              kArenas * kRounds);
  bool covered = true;
  for (int32_t q = 0; q < rl::kNumQueues; ++q) {
    std::printf(" %u", out.queued[q]);
    if (q < rl::kQueueSolveCar) covered = covered && out.queued[q] > 0u;
  }
  std::printf("\n%s\n", covered ? "all work queues used" : "FAIL: idle queue");
  return out.mismatches == 0 && delayed == 0 && covered ? 0 : 1;
}
