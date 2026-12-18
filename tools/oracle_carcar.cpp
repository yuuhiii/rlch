#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>

#include "RocketSim.h"

namespace {

constexpr int kTicks = 60;
constexpr uint32_t kDemoedBit = 1;
constexpr uint32_t kBumpedBit = 2;
constexpr uint32_t kOnGroundBit = 4;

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

CarSample read_car(const RocketSim::CarState& s, uint32_t extra_flags) {
  uint32_t f = extra_flags;
  if (s.isDemoed) f |= kDemoedBit;
  if (s.isOnGround) f |= kOnGroundBit;
  return {{s.pos.x, s.pos.y, s.pos.z},
          {s.vel.x, s.vel.y, s.vel.z},
          {s.angVel.x, s.angVel.y, s.angVel.z},
          {s.rotMat.forward.x, s.rotMat.forward.y, s.rotMat.forward.z,
           s.rotMat.right.x, s.rotMat.right.y, s.rotMat.right.z, s.rotMat.up.x,
           s.rotMat.up.y, s.rotMat.up.z},
          s.boost,
          f};
}

void reset_wheels(RocketSim::Car* car) {
  for (int w = 0; w < 4; ++w) {
    auto& info = car->_bulletVehicle.m_wheelInfo[w];
    info.m_steerAngle = 0.f;
    info.m_engineForce = 0.f;
    info.m_brake = 0.f;
    info.m_latFriction = 0.f;
    info.m_longFriction = 0.f;
    info.m_extraPushback = 0.f;
  }
}

void spawn_pair(std::mt19937& rng, RocketSim::BallState& ball,
                RocketSim::CarState cars[2]) {
  std::uniform_real_distribution<float> px(-2000.f, 2000.f);
  std::uniform_real_distribution<float> py(-2500.f, 2500.f);
  std::uniform_real_distribution<float> bearing(-3.14159f, 3.14159f);
  std::uniform_real_distribution<float> dist(220.f, 600.f);
  std::uniform_real_distribution<float> aim(-0.45f, 0.45f);
  std::uniform_real_distribution<float> speed(600.f, 2290.f);
  std::uniform_real_distribution<float> z_any(0.f, 1.f);
  std::bernoulli_distribution airborne(0.3);

  ball = RocketSim::BallState();
  ball.pos = {px(rng), py(rng), 93.15f};
  const float cx = px(rng);
  const float cy = py(rng);
  const float th = bearing(rng);
  const float d = dist(rng);
  const bool air = airborne(rng);
  const float cz = air ? (200.f + 500.f * z_any(rng)) : 17.f;

  for (int k = 0; k < 2; ++k) {
    cars[k] = RocketSim::CarState();
    const float s = k == 0 ? -1.f : 1.f;
    cars[k].pos = {cx + s * 0.5f * d * std::cos(th),
                   cy + s * 0.5f * d * std::sin(th), cz};
    const float heading = (k == 0 ? th : th + 3.14159f) + aim(rng);
    cars[k].rotMat =
        RocketSim::Angle(heading, air ? (0.4f * (z_any(rng) - 0.5f)) : 0.f,
                         air ? (0.6f * (z_any(rng) - 0.5f)) : 0.f)
            .ToRotMat();
    const float v = speed(rng);
    cars[k].vel = {v * std::cos(heading), v * std::sin(heading), 0.f};
    cars[k].boost = 50.f;
    if (v >= 2200.f) {
      cars[k].isSupersonic = true;
      cars[k].supersonicTime = 0.2f;
    }
  }
}

struct BumpTracker {
  bool bumped[2] = {false, false};
};

void bump_cb(RocketSim::Arena*, RocketSim::Car* bumper, RocketSim::Car* victim,
             bool, void* user) {
  BumpTracker* bt = static_cast<BumpTracker*>(user);
  bt->bumped[bumper->team == RocketSim::Team::BLUE ? 0 : 1] = true;
  (void)victim;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr,
                 "usage: oracle_carcar <mesh root> <count> <out> [seed]\n");
    return 2;
  }
  RocketSim::Init(argv[1], true);
  const int count = std::atoi(argv[2]);
  std::FILE* out = std::fopen(argv[3], "wb");
  if (out == nullptr) return 1;
  const int32_t header[2] = {count, kTicks};
  std::fwrite(header, sizeof(header), 1, out);

  const unsigned seed =
      argc >= 5 ? static_cast<unsigned>(std::atoi(argv[4])) : 42u;
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  RocketSim::Arena* arena =
      RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR);
  RocketSim::Car* blue =
      arena->AddCar(RocketSim::Team::BLUE, RocketSim::CAR_CONFIG_OCTANE);
  RocketSim::Car* orange =
      arena->AddCar(RocketSim::Team::ORANGE, RocketSim::CAR_CONFIG_OCTANE);
  BumpTracker tracker;
  arena->SetCarBumpCallback(&bump_cb, &tracker);
  arena->Step(1);

  for (int i = 0; i < count; ++i) {
    RocketSim::BallState b;
    RocketSim::CarState start[2];
    spawn_pair(rng, b, start);
    arena->ball->SetState(b);
    blue->SetState(start[0]);
    orange->SetState(start[1]);
    reset_wheels(blue);
    reset_wheels(orange);
    for (RocketSim::BoostPad* pad : arena->GetBoostPads()) {
      pad->SetState(RocketSim::BoostPadState());
    }
    const RocketSim::CarState s0 = blue->GetState();
    const RocketSim::CarState s1 = orange->GetState();
    const RocketSim::BallState bs = arena->ball->GetState();
    const FrameSample first = {{read_car(s0, 0), read_car(s1, 0)},
                               {bs.pos.x, bs.pos.y, bs.pos.z},
                               {bs.vel.x, bs.vel.y, bs.vel.z},
                               {bs.angVel.x, bs.angVel.y, bs.angVel.z}};
    std::fwrite(&first, sizeof(first), 1, out);

    ControlPair cp{};
    for (int k = 0; k < 2; ++k) {
      cp.v[k][0] = 1.f;
      cp.v[k][1] = u(rng) * 0.25f;
      cp.v[k][2] = u(rng) * 0.3f;
      cp.v[k][3] = u(rng) * 0.3f;
      cp.v[k][4] = u(rng) * 0.3f;
      cp.buttons[k] = 2u;
    }
    for (int t = 0; t < kTicks; ++t) {
      RocketSim::Car* pair[2] = {blue, orange};
      for (int k = 0; k < 2; ++k) {
        pair[k]->controls.throttle = cp.v[k][0];
        pair[k]->controls.steer = cp.v[k][1];
        pair[k]->controls.pitch = cp.v[k][2];
        pair[k]->controls.yaw = cp.v[k][3];
        pair[k]->controls.roll = cp.v[k][4];
        pair[k]->controls.jump = false;
        pair[k]->controls.boost = (cp.buttons[k] & 2u) != 0;
        pair[k]->controls.handbrake = false;
      }
      std::fwrite(&cp, sizeof(cp), 1, out);
      tracker.bumped[0] = false;
      tracker.bumped[1] = false;
      arena->Step(1);
      const RocketSim::CarState after0 = blue->GetState();
      const RocketSim::CarState after1 = orange->GetState();
      const RocketSim::BallState ab = arena->ball->GetState();
      const FrameSample fs = {
          {read_car(after0, tracker.bumped[0] ? kBumpedBit : 0),
           read_car(after1, tracker.bumped[1] ? kBumpedBit : 0)},
          {ab.pos.x, ab.pos.y, ab.pos.z},
          {ab.vel.x, ab.vel.y, ab.vel.z},
          {ab.angVel.x, ab.angVel.y, ab.angVel.z}};
      std::fwrite(&fs, sizeof(fs), 1, out);
    }
  }
  delete arena;
  std::fclose(out);
  return 0;
}
