#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "rsc/arena_geom.h"
#include "rsc/boost_pads.h"
#include "rsc/car_drive.h"
#include "rsc/cmf.h"

namespace {

constexpr float kMaxPosErrorUu = 5.f;
constexpr float kMaxAngErrorDeg = 2.f;
constexpr uint32_t kContactBit = 1;
constexpr uint32_t kFlagMask = 2 | 4 | 8 | 16 | 32;

struct Sample {
  float pos[3];
  float vel[3];
  float ang_vel[3];
  float rot[9];
  float boost;
  uint32_t flags;
  float pad_cd[34];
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

uint32_t flags_of(const rsc::car::State& s) {
  return (s.has_jumped ? 2u : 0u) | (s.has_double_jumped() ? 4u : 0u) |
         (s.has_flipped ? 8u : 0u) | (s.is_flipping ? 16u : 0u) |
         (s.is_jumping ? 32u : 0u);
}

struct TrajResult {
  float max_pos = 0.f;
  float max_deg = 0.f;
  float max_vel = 0.f;
  float max_boost = 0.f;
  float max_pad = 0.f;
  int compared = 0;
  int pickups = 0;
  int flag_mismatch = 0;
};

TrajResult run_one(const rsc::ArenaView& arena, std::FILE* in, int ticks,
                   bool dump) {
  using namespace rsc;
  Sample first;
  uint32_t has_jumped = 0;
  std::fread(&first, sizeof(first), 1, in);
  std::fread(&has_jumped, sizeof(has_jumped), 1, in);
  car::State s;
  s.pos = v3(first.pos) * kUuToBt;
  s.vel = v3(first.vel) * kUuToBt;
  s.ang_vel = v3(first.ang_vel);
  s.basis = basis_of(first.rot);
  s.boost = first.boost;
  s.has_jumped = has_jumped != 0;
  const car::Config cfg;
  const pads::PadLayout layout = pads::make_pad_layout();
  pads::PadState pad_state;
  pads::PadLocks locks;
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
                             (row.buttons & 4u) != 0};
    pads::pre_tick(pad_state, locks, 1.f / 120.f);
    car::step(s, c, cfg, arena);
    pads::CarRef ref = {&s, 1, false};
    pads::check_car(layout, pad_state, locks, 0, ref, cfg);
    pads::post_tick(pad_state, locks, &ref, 1);
    ++r.compared;
    r.max_pos = std::max(r.max_pos, length(s.pos * kBtToUu - v3(want.pos)));
    r.max_vel = std::max(r.max_vel, length(s.vel * kBtToUu - v3(want.vel)));
    r.max_deg =
        std::max(r.max_deg, angle_between_deg(s.basis, basis_of(want.rot)));
    r.max_boost = std::max(r.max_boost, std::fabs(s.boost - want.boost));
    for (int p = 0; p < pads::kNumPads; ++p) {
      if (want.pad_cd[p] == 4.f || want.pad_cd[p] == 10.f) ++r.pickups;
      r.max_pad = std::max(
          r.max_pad, std::fabs(pad_state.cooldown[p] - want.pad_cd[p]));
    }
    r.flag_mismatch += (flags_of(s) != (want.flags & kFlagMask)) ? 1 : 0;
    const bool off = length(s.pos * kBtToUu - v3(want.pos)) > 0.05f ||
                     flags_of(s) != (want.flags & kFlagMask);
    if (dump && off) {
      std::printf(
          "t=%3d mine p(%.2f %.2f %.2f) v(%.1f %.1f %.1f) fl=%u\n"
          "      oracle p(%.2f %.2f %.2f) v(%.1f %.1f %.1f) fl=%u "
          "buttons=%u\n",
          t, s.pos.x * kBtToUu, s.pos.y * kBtToUu, s.pos.z * kBtToUu,
          s.vel.x * kBtToUu, s.vel.y * kBtToUu, s.vel.z * kBtToUu, flags_of(s),
          want.pos[0], want.pos[1], want.pos[2], want.vel[0], want.vel[1],
          want.vel[2], want.flags & kFlagMask, row.buttons);
    }
  }
  return r;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: test_car <soccar dir> <oracle bin>\n");
    return 2;
  }
  auto meshes = rsc::load_arena_meshes(argv[1]);
  if (!meshes) {
    std::fprintf(stderr, "mesh load failed: %d\n",
                 static_cast<int>(meshes.error()));
    return 1;
  }
  const rsc::ArenaGeom geom = rsc::build_arena_geom(*meshes);
  rsc::ArenaView arena = geom.view();
  std::printf("flat_floor=%d\n", arena.flat.valid ? 1 : 0);
  if (argc >= 5) arena.flat.valid = false;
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
  for (int i = 0; i < header[0]; ++i) {
    const TrajResult r = run_one(arena, in, header[1], i == dump_index);
    const bool ok = r.max_pos < kMaxPosErrorUu && r.max_deg < kMaxAngErrorDeg &&
                    r.flag_mismatch == 0;
    passed += ok ? 1 : 0;
    compared += r.compared;
    if (r.max_pos >= total.max_pos) worst = i;
    total.max_pos = std::max(total.max_pos, r.max_pos);
    total.max_deg = std::max(total.max_deg, r.max_deg);
    total.max_vel = std::max(total.max_vel, r.max_vel);
    total.max_boost = std::max(total.max_boost, r.max_boost);
    total.max_pad = std::max(total.max_pad, r.max_pad);
    total.pickups += r.pickups;
    total.flag_mismatch += r.flag_mismatch;
    if (!ok)
      std::printf("traj %d bad: pos=%.3f deg=%.3f flags=%d\n", i, r.max_pos,
                  r.max_deg, r.flag_mismatch);
  }
  std::fclose(in);
  std::printf(
      "passed %d/%d worst_pos=%.4f (traj %d) worst_deg=%.4f worst_vel=%.4f "
      "boost_err=%.5f pad_err=%.6f pickups=%d flag_mismatch=%d ticks=%ld\n",
      passed, header[0], total.max_pos, worst, total.max_deg, total.max_vel,
      total.max_boost, total.max_pad, total.pickups, total.flag_mismatch, compared);
  return passed == header[0] ? 0 : 1;
}
