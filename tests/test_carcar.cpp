#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

#include "rsc/arena_geom.h"
#include "rsc/broadphase.h"
#include "rsc/cmf.h"
#include "rsc/env_step.h"

namespace {

constexpr float kMaxCarErrorUu = 15.f;
constexpr uint32_t kDemoedBit = 1;
constexpr uint32_t kBumpedBit = 2;

struct CarSample {
  float pos[3];
  float vel[3];
  float ang[3];
  float rot[9];
  float boost;
  uint32_t flags;
};

struct FrameSample {
  CarSample cars[2];
  float bpos[3];
  float bvel[3];
  float bang[3];
};

struct ControlPair {
  float v[2][5];
  uint32_t buttons[2];
};

rsc::Vec3 v3(const float* f) { return {f[0], f[1], f[2]}; }

rsc::car::Mat3 basis_of(const float* r) {
  return {v3(r), v3(r + 3), v3(r + 6)};
}

void init_car(rsc::car::State& c, const CarSample& s) {
  c = rsc::car::State{};
  c.pos = v3(s.pos) * rsc::kUuToBt;
  c.vel = v3(s.vel) * rsc::kUuToBt;
  c.ang_vel = v3(s.ang);
  c.basis = basis_of(s.rot);
  c.boost = s.boost;
  c.is_on_ground = (s.flags & 4u) != 0;
  c.is_supersonic = rsc::length(v3(s.vel)) >= 2200.f;
  c.supersonic_time = c.is_supersonic ? 0.2f : 0.f;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: test_carcar <soccar dir> <oracle bin> [dump_idx]\n");
    return 2;
  }
  const int dump_idx = argc >= 4 ? std::atoi(argv[3]) : -1;
  auto meshes = rsc::load_arena_meshes(argv[1]);
  if (!meshes) return 1;
  const rsc::ArenaGeom geom = rsc::build_arena_geom(*meshes);
  const rsc::Broadphase bp = rsc::build_broadphase(*meshes);
  const rsc::pads::PadLayout layout = rsc::pads::make_pad_layout();
  rsc::env::Shared sh;
  sh.arena = geom.view();
  sh.bp = bp.view();
  sh.layout = &layout;

  std::FILE* in = std::fopen(argv[2], "rb");
  if (in == nullptr) return 1;
  int32_t header[2];
  if (std::fread(header, sizeof(header), 1, in) != 1) return 1;

  int passed = 0;
  int bumps = 0;
  int demos = 0;
  int demo_mismatch = 0;
  float worst_pos = 0.f;

  for (int i = 0; i < header[0]; ++i) {
    FrameSample first;
    std::fread(&first, sizeof(first), 1, in);
    rsc::env::Arena1v1 a;
    a.ball = rsc::ball::from_uu(v3(first.bpos), v3(first.bvel), v3(first.bang));
    init_car(a.cars[0], first.cars[0]);
    init_car(a.cars[1], first.cars[1]);

    float traj_worst = 0.f;
    bool hit_demo = false;
    int traj_demo_mismatch = 0;
    for (int t = 0; t < header[1]; ++t) {
      ControlPair cp;
      FrameSample want;
      std::fread(&cp, sizeof(cp), 1, in);
      std::fread(&want, sizeof(want), 1, in);
      rsc::car::Controls ctrls[2];
      for (int k = 0; k < 2; ++k) {
        ctrls[k] = {cp.v[k][0],
                    cp.v[k][1],
                    cp.v[k][2],
                    cp.v[k][3],
                    cp.v[k][4],
                    (cp.buttons[k] & 1u) != 0,
                    (cp.buttons[k] & 2u) != 0,
                    false};
      }
      rsc::env::clear_1v1_events(a);
      rsc::env::step_1v1_tick(a, ctrls, sh);

      for (int k = 0; k < 2; ++k) {
        const bool want_demo = (want.cars[k].flags & kDemoedBit) != 0;
        if (want_demo != a.cars[k].is_demoed) {
          ++demo_mismatch;
          ++traj_demo_mismatch;
        }
        if (want_demo || a.cars[k].is_demoed) hit_demo = true;
        if ((want.cars[k].flags & kBumpedBit) != 0) ++bumps;
        if (a.demo[k] > 0) ++demos;
        if (!hit_demo) {
          const float err =
              rsc::length(a.cars[k].pos * rsc::kBtToUu - v3(want.cars[k].pos));
          traj_worst = std::max(traj_worst, err);
          if (i == dump_idx && (t <= 15 || err > 1.f ||
                                (want.cars[k].flags & kBumpedBit) != 0)) {
            std::printf(
                "t=%2d c=%d err=%5.2f pos=(%6.1f,%6.1f,%5.1f) "
                "v=(%6.0f,%6.0f,%5.0f) "
                "wpos=(%6.1f,%6.1f,%5.1f) wv=(%6.0f,%6.0f,%5.0f) g=%d/%d "
                "b=%d/%d sup=%d d=%d/%d\n",
                t, k, err, a.cars[k].pos.x * rsc::kBtToUu,
                a.cars[k].pos.y * rsc::kBtToUu, a.cars[k].pos.z * rsc::kBtToUu,
                a.cars[k].vel.x * rsc::kBtToUu, a.cars[k].vel.y * rsc::kBtToUu,
                a.cars[k].vel.z * rsc::kBtToUu, want.cars[k].pos[0],
                want.cars[k].pos[1], want.cars[k].pos[2], want.cars[k].vel[0],
                want.cars[k].vel[1], want.cars[k].vel[2],
                a.cars[k].is_on_ground, (want.cars[k].flags & 4u) != 0 ? 1 : 0,
                a.bump[k], (want.cars[k].flags & kBumpedBit) != 0 ? 1 : 0,
                a.cars[k].is_supersonic, a.cars[k].is_demoed,
                want_demo ? 1 : 0);
          }
        } else if (i == dump_idx && t <= 16) {
          std::printf(
              "t=%2d c=%d DEMO got_d=%d want_d=%d got_b=%d want_b=%d sup=%d "
              "v=(%.0f,%.0f,%.0f)\n",
              t, k, a.cars[k].is_demoed ? 1 : 0, want_demo ? 1 : 0, a.bump[k],
              (want.cars[k].flags & kBumpedBit) != 0 ? 1 : 0,
              a.cars[k].is_supersonic, a.cars[k].vel.x * rsc::kBtToUu,
              a.cars[k].vel.y * rsc::kBtToUu, a.cars[k].vel.z * rsc::kBtToUu);
        }
      }
    }
    if (dump_idx == -2 &&
        (traj_worst >= kMaxCarErrorUu || traj_demo_mismatch > 0)) {
      std::printf("FAIL traj=%d worst=%.2f demo_mm=%d\n", i, traj_worst,
                  traj_demo_mismatch);
    }
    worst_pos = std::max(worst_pos, traj_worst);
    if (traj_worst < kMaxCarErrorUu) ++passed;
  }
  std::fclose(in);
  std::printf(
      "passed %d/%d worst_pos=%.4f bumps=%d demos=%d demo_mismatch=%d\n",
      passed, header[0], worst_pos, bumps, demos, demo_mismatch);
  return passed == header[0] && demo_mismatch == 0 ? 0 : 1;
}
