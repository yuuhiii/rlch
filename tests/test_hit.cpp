#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "rsc/arena_geom.h"
#include "rsc/ball_car.h"
#include "rsc/broadphase.h"
#include "rsc/cmf.h"
#include "rsc/env_step.h"

namespace {

constexpr float kMaxBallErrorUu = 10.f;
constexpr float kMaxCarErrorUu = 5.f;
constexpr float kMaxAngErrorDeg = 2.f;
constexpr uint32_t kContactBit = 1;
constexpr uint32_t kHitBit = 64;
constexpr uint32_t kWorldBit = 128;

struct Sample {
  float cpos[3];
  float cvel[3];
  float cang[3];
  float crot[9];
  float boost;
  uint32_t flags;
  float bpos[3];
  float bvel[3];
  float bang[3];
};

struct ControlRow {
  float v[5];
  uint32_t buttons;
};

rsc::Vec3 v3(const float* f) { return {f[0], f[1], f[2]}; }

rsc::car::Mat3 basis_of(const float* r) {
  return {v3(r), v3(r + 3), v3(r + 6)};
}

float angle_between_deg(const rsc::car::Mat3& a, const rsc::car::Mat3& b) {
  using namespace rsc;
  const float trace = dot(a.c0, b.c0) + dot(a.c1, b.c1) + dot(a.c2, b.c2);
  const float c = std::clamp((trace - 1.f) * 0.5f, -1.f, 1.f);
  return std::acos(c) * 57.29578f;
}

struct TrajResult {
  float ball_pos = 0.f;
  float ball_vel = 0.f;
  float car_pos = 0.f;
  float car_deg = 0.f;
  int compared = 0;
  int hits = 0;
  int flag_mismatch = 0;
  int world_ticks = 0;
};

TrajResult run_one(const rsc::ArenaView& arena, const rsc::BroadphaseView& bp,
                   std::FILE* in, int ticks, bool dump) {
  using namespace rsc;
  Sample first;
  std::fread(&first, sizeof(first), 1, in);
  env::Arena a;
  car::State& s = a.car;
  s.pos = v3(first.cpos) * kUuToBt;
  s.vel = v3(first.cvel) * kUuToBt;
  s.ang_vel = v3(first.cang);
  s.basis = basis_of(first.crot);
  s.boost = first.boost;
  ball::BallState& b = a.ball;
  b = ball::from_uu(v3(first.bpos), v3(first.bvel), v3(first.bang));
  const pads::PadLayout layout = pads::make_pad_layout();
  env::Shared shared;
  shared.arena = arena;
  shared.bp = bp;
  shared.layout = &layout;
  TrajResult r;
  bool live = true;
  for (int t = 0; t < ticks; ++t) {
    ControlRow row;
    Sample want;
    std::fread(&row, sizeof(row), 1, in);
    std::fread(&want, sizeof(want), 1, in);
    if (!live) continue;
    if ((want.flags & kContactBit) != 0) {
      live = false;
      continue;
    }
    const car::Controls c = {row.v[0],
                             row.v[1],
                             row.v[2],
                             row.v[3],
                             row.v[4],
                             (row.buttons & 1u) != 0,
                             (row.buttons & 2u) != 0,
                             false};
    env::step_tick(a, c, shared);
    ++r.compared;
    r.hits += (want.flags & kHitBit) != 0 ? 1 : 0;
    const bool want_world = (want.flags & kWorldBit) != 0;
    r.world_ticks += want_world ? 1 : 0;
    r.flag_mismatch += want_world != s.world_contact ? 1 : 0;
    const float bp_err = length(b.pos * kBtToUu - v3(want.bpos));
    const float bv_err = length(b.vel * kBtToUu - v3(want.bvel));
    const float cp_err = length(s.pos * kBtToUu - v3(want.cpos));
    r.ball_pos = std::max(r.ball_pos, bp_err);
    r.ball_vel = std::max(r.ball_vel, bv_err);
    r.car_pos = std::max(r.car_pos, cp_err);
    r.car_deg =
        std::max(r.car_deg, angle_between_deg(s.basis, basis_of(want.crot)));
    const float cv_err = length(s.vel * kBtToUu - v3(want.cvel));
    if (dump && (bp_err > 0.05f || cp_err > 0.05f || cv_err > 0.05f ||
                 (want.flags & kHitBit))) {
      std::printf(
          "t=%3d hit=%d ball mine p(%.2f %.2f %.2f) v(%.1f %.1f %.1f) | "
          "oracle p(%.2f %.2f %.2f) v(%.1f %.1f %.1f)\n"
          "       car mine p(%.2f %.2f %.2f) v(%.1f %.1f %.1f) | "
          "oracle p(%.2f %.2f %.2f) v(%.1f %.1f %.1f)\n"
          "       ball ang mine (%.3f %.3f %.3f) oracle (%.3f %.3f %.3f)\n"
          "       car ang mine (%.4f %.4f %.4f) oracle (%.4f %.4f %.4f)\n",
          t, (want.flags & kHitBit) != 0 ? 1 : 0, b.pos.x * kBtToUu,
          b.pos.y * kBtToUu, b.pos.z * kBtToUu, b.vel.x * kBtToUu,
          b.vel.y * kBtToUu, b.vel.z * kBtToUu, want.bpos[0], want.bpos[1],
          want.bpos[2], want.bvel[0], want.bvel[1], want.bvel[2],
          s.pos.x * kBtToUu, s.pos.y * kBtToUu, s.pos.z * kBtToUu,
          s.vel.x * kBtToUu, s.vel.y * kBtToUu, s.vel.z * kBtToUu, want.cpos[0],
          want.cpos[1], want.cpos[2], want.cvel[0], want.cvel[1], want.cvel[2],
          b.ang_vel.x, b.ang_vel.y, b.ang_vel.z, want.bang[0], want.bang[1],
          want.bang[2], s.ang_vel.x, s.ang_vel.y, s.ang_vel.z, want.cang[0],
          want.cang[1], want.cang[2]);
    }
  }
  return r;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: test_hit <soccar dir> <oracle bin> [dump]\n");
    return 2;
  }
  auto meshes = rsc::load_arena_meshes(argv[1]);
  if (!meshes) {
    std::fprintf(stderr, "mesh load failed: %d\n",
                 static_cast<int>(meshes.error()));
    return 1;
  }
  const rsc::ArenaGeom geom = rsc::build_arena_geom(*meshes);
  const rsc::ArenaView arena = geom.view();
  const rsc::Broadphase broadphase = rsc::build_broadphase(*meshes);
  const rsc::BroadphaseView bp = broadphase.view();
  std::FILE* in = std::fopen(argv[2], "rb");
  if (in == nullptr) {
    std::fprintf(stderr, "cannot open %s\n", argv[2]);
    return 1;
  }
  int32_t header[2];
  if (std::fread(header, sizeof(header), 1, in) != 1) {
    std::fprintf(stderr, "short header in %s\n", argv[2]);
    return 1;
  }
  const int dump_index = argc >= 4 ? std::atoi(argv[3]) : -1;
  int passed = 0;
  int worst = -1;
  TrajResult total;
  long compared = 0;
  int with_hit = 0;
  long flag_mismatch = 0;
  long world_ticks = 0;
  for (int i = 0; i < header[0]; ++i) {
    const TrajResult r = run_one(arena, bp, in, header[1], i == dump_index);
    const bool ok = r.ball_pos < kMaxBallErrorUu &&
                    r.car_pos < kMaxCarErrorUu && r.car_deg < kMaxAngErrorDeg;
    passed += ok ? 1 : 0;
    compared += r.compared;
    with_hit += r.hits > 0 ? 1 : 0;
    flag_mismatch += r.flag_mismatch;
    world_ticks += r.world_ticks;
    if (r.ball_pos >= total.ball_pos) worst = i;
    total.ball_pos = std::max(total.ball_pos, r.ball_pos);
    total.ball_vel = std::max(total.ball_vel, r.ball_vel);
    total.car_pos = std::max(total.car_pos, r.car_pos);
    total.car_deg = std::max(total.car_deg, r.car_deg);
    if (!ok)
      std::printf("traj %d bad: ball=%.3f car=%.3f deg=%.3f\n", i, r.ball_pos,
                  r.car_pos, r.car_deg);
  }
  std::fclose(in);
  std::printf(
      "passed %d/%d with_hit=%d worst_ball=%.4f (traj %d) worst_ball_vel=%.4f "
      "worst_car=%.4f worst_deg=%.4f ticks=%ld world_ticks=%ld "
      "flag_mismatch=%ld\n",
      passed, header[0], with_hit, total.ball_pos, worst, total.ball_vel,
      total.car_pos, total.car_deg, compared, world_ticks, flag_mismatch);
  return passed == header[0] && flag_mismatch == 0 ? 0 : 1;
}
