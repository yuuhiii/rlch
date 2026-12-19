// Tunes a scripted speedflip kickoff against reference RocketSim at 120 Hz.
// For each kickoff spawn (blue side; orange is the mirror) it random-searches the
// script timings for the earliest upright ball contact and prints the best as JSON,
// next to a plain "boost straight, front flip" baseline.
// usage: speedflip_tune <mesh root> [samples=20000] [seed=1]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

#include "RocketSim.h"

namespace {

using RocketSim::Vec;

struct Spawn {
  const char* name;
  float x, y;
};
// Positive-x spawns only: negative x is the mirror (flip side and steer signs).
constexpr Spawn kSpawns[] = {
    {"diagonal", 2048.f, -2560.f},
    {"offcenter", 256.f, -3840.f},
    {"center", 0.f, -4608.f},
};

struct Script {
  int steer_ticks;    // turn away from the flip side before jumping
  float steer;
  int jump_tick;      // first jump
  int jump_hold;
  int gap;            // release before the flip
  float flip_yaw;     // diagonal component (toward the ball side)
  int cancel_ticks;   // hold pitch back after the flip starts
  float roll;         // air roll during the cancel, toward the flip side
  int dodge_dist;     // final front flip into the ball when this close (0 = none)
};

constexpr int kMaxTicks = 420;  // 3.5 s

float wrap_pi(float a) {
  while (a > M_PI) a -= 2 * M_PI;
  while (a < -M_PI) a += 2 * M_PI;
  return a;
}

struct Result {
  int hit_tick = kMaxTicks;
  bool upright = true;
  float ball_vy = 0.f;
};

// side = +1 flips to the car's left (toward +x ... handled by mirroring callers).
Result run(RocketSim::Arena* arena, RocketSim::Car* car, const Spawn& s,
           const Script& sc, bool baseline, std::FILE* trace = nullptr) {
  RocketSim::BallState ball;
  ball.pos = Vec(0, 0, 93.15f);
  arena->ball->SetState(ball);
  RocketSim::CarState cs;
  cs.pos = Vec(s.x, s.y, 17.f);
  const float yaw0 = std::atan2(-s.y, -s.x);
  cs.rotMat = RocketSim::Angle(yaw0, 0, 0).ToRotMat();
  cs.boost = 33.3f;
  car->SetState(cs);
  // Flip toward the ball's side of the car's path: spawns at +x curve left (+yaw).
  const float side = s.x > 0 ? 1.f : (s.x < 0 ? -1.f : 1.f);
  const uint64_t t0 = arena->tickCount;
  Result r;
  int dodge_tick = -1;
  bool landed_after_flip = false;
  int flip_tick = sc.jump_tick + sc.jump_hold + sc.gap;
  for (int t = 0; t < kMaxTicks; ++t) {
    const RocketSim::CarState st = car->GetState();
    if (st.ballHitInfo.isValid && st.ballHitInfo.tickCountWhenHit >= t0) {
      r.hit_tick = t;
      break;
    }
    RocketSim::CarControls c;
    c.throttle = 1.f;
    c.boost = true;
    const Vec to_ball = arena->ball->GetState().pos - st.pos;
    const float want = std::atan2(to_ball.y, to_ball.x);
    const Vec fwd = st.rotMat.forward;
    const float err = wrap_pi(want - std::atan2(fwd.y, fwd.x));
    const float dist = std::sqrt(to_ball.x * to_ball.x + to_ball.y * to_ball.y);
    const float chase_steer = std::fmax(-1.f, std::fmin(1.f, err * 3.f));
    if (baseline) {
      c.steer = chase_steer;
      if (dodge_tick < 0 && dist < sc.dodge_dist && st.isOnGround) dodge_tick = t;
    } else if (t < sc.jump_tick) {
      c.steer = t < sc.steer_ticks ? -side * sc.steer : chase_steer;
    } else if (t < sc.jump_tick + sc.jump_hold) {
      c.jump = true;
    } else if (t < flip_tick) {
      c.jump = false;
    } else if (t < flip_tick + 2) {
      c.jump = true;
      c.pitch = -1.f;
      c.yaw = side * sc.flip_yaw;
    } else if (t < flip_tick + sc.cancel_ticks && !st.isOnGround) {
      c.pitch = 1.f;
      c.roll = side * sc.roll;
    } else {
      if (st.isOnGround) landed_after_flip = true;
      c.steer = chase_steer;
      if (landed_after_flip && st.rotMat.up.z < 0.9f) r.upright = false;
      if (landed_after_flip && dodge_tick < 0 && sc.dodge_dist > 0 && dist < sc.dodge_dist && st.isOnGround)
        dodge_tick = t;
    }
    if (dodge_tick >= 0) {
      const int k = t - dodge_tick;
      if (k < 6) {
        c.jump = true;
      } else if (k < 8) {
        c.jump = false;
      } else if (k < 10) {
        c.jump = true;
        c.pitch = -1.f;
      }
    }
    if (trace) {
      const Vec bp = arena->ball->GetState().pos;
      std::fprintf(trace, "%s,%d,%.4f,%.4f,%.6f,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%d,%d\n", s.name, t,
                   st.pos.x, st.pos.y, std::atan2(fwd.y, fwd.x), st.isOnGround ? 1 : 0, bp.x, bp.y,
                   c.throttle, c.steer, c.pitch, c.yaw, c.roll, c.jump ? 1 : 0, c.boost ? 1 : 0);
    }
    car->controls = c;
    arena->Step(1);
  }
  if (r.hit_tick < kMaxTicks) {
    arena->Step(24);
    r.ball_vy = arena->ball->GetState().vel.y;
  }
  return r;
}

void print_script(const char* name, const Script& s, const Result& r, const Result& base) {
  std::printf(
      "{\"spawn\":\"%s\",\"hit_tick\":%d,\"baseline_hit_tick\":%d,\"ball_vy\":%.0f,"
      "\"steer_ticks\":%d,\"steer\":%.2f,\"jump_tick\":%d,\"jump_hold\":%d,\"gap\":%d,"
      "\"flip_yaw\":%.2f,\"cancel_ticks\":%d,\"roll\":%.2f,\"dodge_dist\":%d}\n",
      name, r.hit_tick, base.hit_tick, r.ball_vy, s.steer_ticks, s.steer, s.jump_tick, s.jump_hold,
      s.gap, s.flip_yaw, s.cancel_ticks, s.roll, s.dodge_dist);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: speedflip_tune <mesh root> [samples=20000] [seed=1]\n");
    return 2;
  }
  RocketSim::Init(argv[1], true);
  if (argc >= 4 && std::strcmp(argv[2], "trace") == 0) {
    // trace <out.csv>: run the shipped scripts (incl. a mirrored -x diagonal) tick by tick.
    const Script ships[] = {{17, 0.85f, 42, 9, 2, 0.35f, 96, 1.00f, 418},
                            {24, 0.60f, 36, 7, 1, 0.49f, 89, 0.63f, 409},
                            {19, 0.22f, 40, 11, 2, 0.31f, 81, 0.27f, 426}};
    const Spawn spawns[] = {kSpawns[0], kSpawns[1], kSpawns[2], {"diagonal_mirror", -2048.f, -2560.f}};
    const int script_of[] = {0, 1, 2, 0};
    std::FILE* out = std::fopen(argv[3], "w");
    RocketSim::Arena* arena = RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR);
    RocketSim::Car* car = arena->AddCar(RocketSim::Team::BLUE, RocketSim::CAR_CONFIG_OCTANE);
    for (int i = 0; i < 4; ++i) {
      Result r = run(arena, car, spawns[i], ships[script_of[i]], false, out);
      std::printf("%s hit_tick=%d upright=%d ball_vy=%.0f\n", spawns[i].name, r.hit_tick, r.upright ? 1 : 0,
                  r.ball_vy);
    }
    std::fclose(out);
    return 0;
  }
  const int samples = argc >= 3 ? std::atoi(argv[2]) : 20000;
  std::mt19937 rng(argc >= 4 ? std::atoi(argv[3]) : 1);
  RocketSim::Arena* arena = RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR);
  RocketSim::Car* car = arena->AddCar(RocketSim::Team::BLUE, RocketSim::CAR_CONFIG_OCTANE);
  auto ui = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
  auto uf = [&](float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(rng); };
  for (const Spawn& s : kSpawns) {
    Result best_base;
    for (int d = 300; d <= 1100; d += 50) {
      Script b{};
      b.dodge_dist = d;
      Result r = run(arena, car, s, b, true);
      if (r.hit_tick < best_base.hit_tick) best_base = r;
    }
    Script best{};
    Result best_r;
    for (int i = 0; i < samples; ++i) {
      Script sc{ui(0, 24), uf(0.f, 1.f), ui(4, 60), ui(2, 12), ui(1, 6), uf(0.3f, 1.f),
                ui(20, 100), uf(0.f, 1.f), ui(0, 1) ? ui(250, 900) : 0};
      Result r = run(arena, car, s, sc, false);
      const bool better = r.upright && r.ball_vy > 0.f &&
                          (r.hit_tick < best_r.hit_tick ||
                           (r.hit_tick == best_r.hit_tick && r.ball_vy > best_r.ball_vy));
      if (better) {
        best = sc;
        best_r = r;
      }
    }
    print_script(s.name, best, best_r, best_base);
  }
  return 0;
}
