#include <cstdio>
#include <cstdlib>
#include <random>

#include "RocketSim.h"

namespace {

constexpr int kTicks = 120;
constexpr float kMaxSpeed = 3000.f;
constexpr float kMaxSpin = 6.f;

struct Sample {
  float pos[3];
  float vel[3];
  float ang_vel[3];
  uint32_t scored;
};

void write_state(std::FILE* out, const RocketSim::BallState& s,
                 bool scored) {
  const Sample sample = {{s.pos.x, s.pos.y, s.pos.z},
                         {s.vel.x, s.vel.y, s.vel.z},
                         {s.angVel.x, s.angVel.y, s.angVel.z},
                         scored ? 1u : 0u};
  std::fwrite(&sample, sizeof(sample), 1, out);
}

RocketSim::BallState random_state(std::mt19937& rng) {
  std::uniform_real_distribution<float> px(-3800.f, 3800.f);
  std::uniform_real_distribution<float> py(-4800.f, 4800.f);
  std::uniform_real_distribution<float> pz(100.f, 1900.f);
  std::uniform_real_distribution<float> v(-kMaxSpeed, kMaxSpeed);
  std::uniform_real_distribution<float> w(-kMaxSpin, kMaxSpin);
  RocketSim::BallState s;
  s.pos = {px(rng), py(rng), pz(rng)};
  s.vel = {v(rng), v(rng), v(rng)};
  s.angVel = {w(rng), w(rng), w(rng)};
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: oracle_ball <mesh root> <count> <out> [seed]\n");
    return 2;
  }
  RocketSim::Init(argv[1], true);
  const int count = std::atoi(argv[2]);
  std::FILE* out = std::fopen(argv[3], "wb");
  if (out == nullptr) {
    std::fprintf(stderr, "cannot open %s\n", argv[3]);
    return 1;
  }
  const int32_t header[2] = {count, kTicks};
  std::fwrite(header, sizeof(header), 1, out);

  const unsigned seed = argc >= 5 ? static_cast<unsigned>(std::atoi(argv[4]))
                                  : 42u;
  std::mt19937 rng(seed);
  RocketSim::Arena* arena = RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR);
  for (int i = 0; i < count; ++i) {
    arena->ball->SetState(random_state(rng));
    write_state(out, arena->ball->GetState(), arena->IsBallScored());
    for (int t = 0; t < kTicks; ++t) {
      arena->Step(1);
      write_state(out, arena->ball->GetState(), arena->IsBallScored());
    }
  }
  delete arena;
  std::fclose(out);
  return 0;
}
