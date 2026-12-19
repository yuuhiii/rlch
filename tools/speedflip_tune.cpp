// Tunes a scripted speedflip kickoff against reference RocketSim at 120 Hz.
// For each kickoff spawn (blue side; orange is the mirror) it random-searches the
// script timings for the earliest upright ball contact and prints the best as JSON,
// next to a plain "boost straight, front flip" baseline.
// usage: speedflip_tune <mesh root> [samples=20000] [seed=1]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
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
  int flip_hold;      // ticks the flip input is held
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

// A game hitch: from tick `at`, `len` ticks pass with the last controls repeated.
// mode 0 = no hitch, 1 = old behaviour (script clock jumps ahead with the game),
// 2 = resync to the car's real state (what the RLBot bot does).
struct Hitch {
  int at = -1, len = 0, mode = 0;
};

// Mirror of SpeedflipKickoff.resync in the bot's kickoff.py: true = carry on with the
// script (the flip was sent before the hitch), false = fall back to a plain kickoff.
bool resync_continues(const Script& sc, int u_before) {
  return u_before >= sc.jump_tick + sc.jump_hold + sc.gap + sc.flip_hold;
}

struct Result {
  int hit_tick = kMaxTicks;
  bool upright = true;
  float ball_vy = 0.f;
};

// side = +1 flips to the car's left (toward +x ... handled by mirroring callers).
// delay: the controls decided at tick t reach the car at t + delay (RLBot input lag).
Result run(RocketSim::Arena* arena, RocketSim::Car* car, const Spawn& s,
           const Script& sc, bool baseline, std::FILE* trace = nullptr, int delay = 0,
           Hitch hitch = {}, int fallback_dodge = 0) {
  int offset = 0;  // script tick u = game tick t - offset
  bool fallback = false;
  RocketSim::CarControls queue[8];
  for (auto& q : queue) {
    q = RocketSim::CarControls();
    q.throttle = 1.f;
    q.boost = true;
  }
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
    if (hitch.mode != 0 && t >= hitch.at && t < hitch.at + hitch.len) {
      arena->Step(1);  // no packets: the game keeps applying the last controls
      continue;
    }
    if (hitch.mode == 2 && t == hitch.at + hitch.len && !resync_continues(sc, hitch.at - offset)) {
      fallback = true;
      dodge_tick = -1;
    }
    const int u = t - offset;
    RocketSim::CarControls c;
    c.throttle = 1.f;
    c.boost = true;
    const Vec to_ball = arena->ball->GetState().pos - st.pos;
    const float want = std::atan2(to_ball.y, to_ball.x);
    const Vec fwd = st.rotMat.forward;
    const float err = wrap_pi(want - std::atan2(fwd.y, fwd.x));
    const float dist = std::sqrt(to_ball.x * to_ball.x + to_ball.y * to_ball.y);
    const float chase_steer = std::fmax(-1.f, std::fmin(1.f, err * 3.f));
    if (fallback) {  // plain kickoff: drive at the ball, front flip when close
      c.steer = chase_steer;
      c.boost = st.isOnGround;
      if (dodge_tick < 0 && st.isOnGround && dist < fallback_dodge) dodge_tick = u;
    } else if (baseline) {
      c.steer = chase_steer;
      if (dodge_tick < 0 && dist < sc.dodge_dist && st.isOnGround) dodge_tick = u;
    } else if (u < sc.jump_tick) {
      c.steer = u < sc.steer_ticks ? -side * sc.steer : chase_steer;
    } else if (u < sc.jump_tick + sc.jump_hold) {
      c.jump = true;
    } else if (u < flip_tick) {
      c.jump = false;
    } else if (u < flip_tick + sc.flip_hold) {
      c.jump = true;
      c.pitch = -1.f;
      c.yaw = side * sc.flip_yaw;
    } else if (u < flip_tick + sc.cancel_ticks && !st.isOnGround) {
      c.pitch = 1.f;
      c.roll = side * sc.roll;
    } else {
      if (st.isOnGround) landed_after_flip = true;
      c.steer = chase_steer;
      if (landed_after_flip && st.rotMat.up.z < 0.9f) r.upright = false;
      if (landed_after_flip && dodge_tick < 0 && sc.dodge_dist > 0 && dist < sc.dodge_dist && st.isOnGround)
        dodge_tick = u;
    }
    if (dodge_tick >= 0) {
      const int k = u - dodge_tick;
      if (k < 6) {
        c.jump = true;
      } else if (k < 10) {
        c.jump = false;
      } else if (k < 14) {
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
    queue[(t + delay) % 8] = c;
    car->controls = queue[t % 8];
    arena->Step(1);
  }
  if (r.hit_tick < kMaxTicks) {
    arena->Step(24);
    r.ball_vy = arena->ball->GetState().vel.y;
  }
  return r;
}

constexpr int kDelays = 4;  // score every script under 0..3 ticks of input lag

// Worst case over input delays: the latest hit, and upright / forward in every run.
Result robust(RocketSim::Arena* arena, RocketSim::Car* car, const Spawn& s, const Script& sc, int* hits) {
  Result worst;
  worst.hit_tick = 0;
  worst.ball_vy = 1e9f;
  for (int d = 0; d < kDelays; ++d) {
    Result r = run(arena, car, s, sc, false, nullptr, d);
    hits[d] = r.hit_tick;
    worst.hit_tick = std::max(worst.hit_tick, r.hit_tick);
    worst.upright = worst.upright && r.upright;
    worst.ball_vy = std::min(worst.ball_vy, r.ball_vy);
  }
  return worst;
}

void print_script(const char* name, const Script& s, const Result& r, const int* hits, const Result& base) {
  std::printf(
      "{\"spawn\":\"%s\",\"worst_hit_tick\":%d,\"hits_by_delay\":[%d,%d,%d,%d],\"baseline_hit_tick\":%d,"
      "\"worst_ball_vy\":%.0f,\"steer_ticks\":%d,\"steer\":%.2f,\"jump_tick\":%d,\"jump_hold\":%d,"
      "\"gap\":%d,\"flip_hold\":%d,\"flip_yaw\":%.2f,\"cancel_ticks\":%d,\"roll\":%.2f,\"dodge_dist\":%d}\n",
      name, r.hit_tick, hits[0], hits[1], hits[2], hits[3], base.hit_tick, r.ball_vy, s.steer_ticks, s.steer,
      s.jump_tick, s.jump_hold, s.gap, s.flip_hold, s.flip_yaw, s.cancel_ticks, s.roll, s.dodge_dist);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: speedflip_tune <mesh root> [samples=20000] [seed=1] [trace.csv]\n");
    return 2;
  }
  RocketSim::Init(argv[1], true);
  if (argc >= 3 && std::strcmp(argv[2], "hitch") == 0) {
    // hitch: the shipped scripts (kickoff.py SCRIPTS) under a frozen-input hitch of 20/40/55
    // ticks starting every 3 ticks of the kickoff; old catch-up vs resync to the car state.
    const Script ships[] = {{1, 0.28f, 60, 12, 6, 3, 0.33f, 99, 0.61f, 287},
                            {3, 0.93f, 53, 10, 4, 3, 0.34f, 96, 0.64f, 0},
                            {21, 0.49f, 41, 11, 6, 3, 0.33f, 96, 0.40f, 254}};
    RocketSim::Arena* arena = RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR);
    RocketSim::Car* car = arena->AddCar(RocketSim::Team::BLUE, RocketSim::CAR_CONFIG_OCTANE);
    std::FILE* trace = argc >= 4 ? std::fopen(argv[3], "w") : nullptr;
    const Hitch traced[] = {{150, 40, 2}, {20, 55, 2}, {40, 40, 2}};  // diagonal, offcenter, center
    for (int i = 0; i < 3; ++i) {
      const Result nominal = run(arena, car, kSpawns[i], ships[i], false);
      int best_d = 0;
      Result best_b;
      for (int d = 250; d <= 1100; d += 10) {
        Script b{};
        b.dodge_dist = d;
        Result r = run(arena, car, kSpawns[i], b, true);
        if (r.upright && r.ball_vy > 0.f && r.hit_tick < best_b.hit_tick) best_b = r, best_d = d;
      }
      std::printf("%s plain kickoff: dodge at %d uu, hit %d\n", kSpawns[i].name, best_d, best_b.hit_tick);
      if (trace) run(arena, car, kSpawns[i], ships[i], false, trace, 0, traced[i], best_d);
      for (int len : {20, 40, 55}) {
        int n = 0, lost[3] = {0, 0, 0}, late[3] = {0, 0, 0}, worst[3] = {0, 0, 0};
        long sum[3] = {0, 0, 0};
        for (int at = 1; at < nominal.hit_tick; at += 3, ++n) {
          for (int mode = 1; mode <= 2; ++mode) {
            Result r = run(arena, car, kSpawns[i], ships[i], false, nullptr, 0, Hitch{at, len, mode}, best_d);
            const bool bad = r.hit_tick >= kMaxTicks || !r.upright || r.ball_vy <= 0.f;
            lost[mode] += bad;
            if (bad && std::getenv("HITCH_VERBOSE"))
              std::printf("  lost %s len=%d mode=%d at=%d hit=%d upright=%d vy=%.0f\n", kSpawns[i].name, len, mode,
                          at, r.hit_tick, r.upright ? 1 : 0, r.ball_vy);
            late[mode] += !bad && r.hit_tick > nominal.hit_tick + 15;
            if (!bad) {
              sum[mode] += r.hit_tick;
              worst[mode] = std::max(worst[mode], r.hit_tick);
            }
          }
        }
        for (int mode = 1; mode <= 2; ++mode) {
          const int ok = n - lost[mode];
          std::printf("%-9s nominal=%d hitch=%2d %-7s: lost %2d/%d, >15 ticks late %2d, mean hit %.0f, worst %d\n",
                      kSpawns[i].name, nominal.hit_tick, len, mode == 1 ? "old" : "resync", lost[mode], n,
                      late[mode], ok ? double(sum[mode]) / ok : 0.0, worst[mode]);
        }
      }
    }
    if (trace) std::fclose(trace);
    return 0;
  }
  const int samples = argc >= 3 ? std::atoi(argv[2]) : 20000;
  std::mt19937 rng(argc >= 4 ? std::atoi(argv[3]) : 1);
  std::FILE* trace = argc >= 5 ? std::fopen(argv[4], "w") : nullptr;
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
    int best_hits[kDelays] = {kMaxTicks, kMaxTicks, kMaxTicks, kMaxTicks};
    for (int i = 0; i < samples; ++i) {
      // Inputs at least 3 ticks wide so a tick of jitter can't swallow a press or release.
      Script sc{ui(0, 24), uf(0.f, 1.f), ui(4, 60), ui(3, 12), ui(3, 8), ui(3, 6), uf(0.3f, 1.f),
                ui(20, 100), uf(0.f, 1.f), ui(0, 1) ? ui(250, 900) : 0};
      int hits[kDelays];
      Result r = robust(arena, car, s, sc, hits);
      const bool better = r.upright && r.ball_vy > 0.f &&
                          (r.hit_tick < best_r.hit_tick ||
                           (r.hit_tick == best_r.hit_tick && r.ball_vy > best_r.ball_vy));
      if (better) {
        best = sc;
        best_r = r;
        for (int d = 0; d < kDelays; ++d) best_hits[d] = hits[d];
      }
    }
    print_script(s.name, best, best_r, best_hits, best_base);
    if (trace) {
      run(arena, car, s, best, false, trace, 0);
      if (s.x > 0) {
        const Spawn mirror{"mirror", -s.x, s.y};
        run(arena, car, mirror, best, false, trace, 0);
      }
    }
  }
  if (trace) std::fclose(trace);
  return 0;
}
