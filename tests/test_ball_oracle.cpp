#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "rsc/arena_geom.h"
#include "rsc/ball_step.h"
#include "rsc/broadphase.h"
#include "rsc/cmf.h"

namespace {

constexpr float kMaxPosErrorUu = 1.0f;
constexpr float kMaxVelErrorUu = 5.0f;

struct Sample {
  float pos[3];
  float vel[3];
  float ang_vel[3];
  uint32_t scored;
};

rsc::Vec3 v3(const float* f) { return {f[0], f[1], f[2]}; }

struct TrajResult {
  float max_pos = 0.f;
  float max_vel = 0.f;
  int first_bad_tick = -1;
  int max_contacts = 0;
  int overflow = 0;
  int score_mismatch = 0;
  int scored_ticks = 0;
};

TrajResult run_one(const rsc::ArenaView& arena, const rsc::BroadphaseView& bp,
                   const Sample* samples, int ticks, bool dump) {
  using namespace rsc;
  ball::BallState s = ball::from_uu(v3(samples[0].pos), v3(samples[0].vel),
                                    v3(samples[0].ang_vel));
  ball::ContactList list;
  TrajResult r;
  for (int t = 1; t <= ticks; ++t) {
    const auto stats = ball::step(s, arena, bp, list);
    r.max_contacts = std::max(r.max_contacts, stats.contacts);
    r.overflow += stats.overflow;
    Vec3 pos, vel, ang;
    ball::to_uu(s, pos, vel, ang);
    const bool scored = ball::is_scored(s);
    r.score_mismatch += scored != (samples[t].scored != 0) ? 1 : 0;
    r.scored_ticks += scored ? 1 : 0;
    const float pe = length(pos - v3(samples[t].pos));
    const float ve = length(vel - v3(samples[t].vel));
    if (dump) {
      for (int c = 0; c < list.count; ++c) {
        const auto& cp = list.pts[c];
        std::printf("     n(%.6f %.6f %.6f) d=%.6f A(%.5f %.5f %.5f)\n",
                    cp.normal.x, cp.normal.y, cp.normal.z, cp.dist,
                    cp.world_a.x, cp.world_a.y, cp.world_a.z);
      }
      std::printf(
          "t=%3d c=%d mine p(%.3f %.3f %.3f) v(%.3f %.3f %.3f) "
          "w(%.3f %.3f %.3f)\n      oracle p(%.3f %.3f %.3f) "
          "v(%.3f %.3f %.3f) w(%.3f %.3f %.3f)\n",
          t, stats.contacts, pos.x, pos.y, pos.z, vel.x, vel.y, vel.z, ang.x,
          ang.y, ang.z, samples[t].pos[0], samples[t].pos[1], samples[t].pos[2],
          samples[t].vel[0], samples[t].vel[1], samples[t].vel[2],
          samples[t].ang_vel[0], samples[t].ang_vel[1], samples[t].ang_vel[2]);
    }
    r.max_pos = std::max(r.max_pos, pe);
    r.max_vel = std::max(r.max_vel, ve);
    if (r.first_bad_tick < 0 &&
        (pe >= kMaxPosErrorUu || ve >= kMaxVelErrorUu)) {
      r.first_bad_tick = t;
    }
  }
  return r;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: test_ball_oracle <soccar dir> <oracle bin>\n");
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

  std::FILE* f = std::fopen(argv[2], "rb");
  if (f == nullptr) {
    std::fprintf(stderr, "cannot open %s\n", argv[2]);
    return 1;
  }
  int32_t header[2];
  if (std::fread(header, sizeof(header), 1, f) != 1) {
    std::fprintf(stderr, "bad header\n");
    std::fclose(f);
    return 1;
  }
  const int count = header[0];
  const int ticks = header[1];
  std::vector<Sample> samples(static_cast<size_t>(count) * (ticks + 1));
  const size_t got =
      std::fread(samples.data(), sizeof(Sample), samples.size(), f);
  std::fclose(f);
  if (got != samples.size()) {
    std::fprintf(stderr, "truncated oracle file\n");
    return 1;
  }

  if (argc >= 4) {
    const int idx = std::atoi(argv[3]);
    run_one(arena, bp, &samples[idx * (ticks + 1)], ticks, true);
    return 0;
  }
  int passed = 0;
  int overflow = 0;
  int score_mismatch = 0;
  int scored_ticks = 0;
  float worst_pos = 0.f;
  float worst_vel = 0.f;
  int worst_idx = -1;
  std::vector<int> bad;
  for (int i = 0; i < count; ++i) {
    const TrajResult r =
        run_one(arena, bp, &samples[i * (ticks + 1)], ticks, false);
    overflow += r.overflow;
    score_mismatch += r.score_mismatch;
    scored_ticks += r.scored_ticks;
    if (r.first_bad_tick < 0 && r.score_mismatch == 0) {
      ++passed;
    } else if (bad.size() < 12) {
      bad.push_back(i);
      std::printf(
          "traj %4d: max_pos=%.3f max_vel=%.3f first_bad=%d "
          "max_contacts=%d\n",
          i, r.max_pos, r.max_vel, r.first_bad_tick, r.max_contacts);
    }
    worst_vel = std::max(worst_vel, r.max_vel);
    if (r.max_pos > worst_pos) {
      worst_pos = r.max_pos;
      worst_idx = i;
    }
  }
  std::printf(
      "passed %d/%d  worst_pos=%.3f (traj %d)  worst_vel=%.3f  "
      "overflow=%d  scored_ticks=%d  score_mismatch=%d\n",
      passed, count, worst_pos, worst_idx, worst_vel, overflow, scored_ticks,
      score_mismatch);
  return passed == count ? 0 : 1;
}
