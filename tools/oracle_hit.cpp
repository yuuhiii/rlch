#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

#include "../libsrc/bullet3-3.24/BulletCollision/CollisionDispatch/btCollisionDispatcher.h"
#include "../libsrc/bullet3-3.24/BulletCollision/NarrowPhaseCollision/btPersistentManifold.h"
#include "RocketSim.h"

namespace {

constexpr int kTicks = 90;
constexpr uint32_t kContactBit = 1;
constexpr uint32_t kJumpedBit = 2;
constexpr uint32_t kDoubleJumpedBit = 4;
constexpr uint32_t kFlippedBit = 8;
constexpr uint32_t kFlippingBit = 16;
constexpr uint32_t kJumpingBit = 32;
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

Sample sample_of(const RocketSim::CarState& c, const RocketSim::BallState& b,
                 uint32_t flags) {
  flags |= c.hasJumped ? kJumpedBit : 0;
  flags |= c.hasDoubleJumped ? kDoubleJumpedBit : 0;
  flags |= c.hasFlipped ? kFlippedBit : 0;
  flags |= c.isFlipping ? kFlippingBit : 0;
  flags |= c.isJumping ? kJumpingBit : 0;
  return {{c.pos.x, c.pos.y, c.pos.z},
          {c.vel.x, c.vel.y, c.vel.z},
          {c.angVel.x, c.angVel.y, c.angVel.z},
          {c.rotMat.forward.x, c.rotMat.forward.y, c.rotMat.forward.z,
           c.rotMat.right.x, c.rotMat.right.y, c.rotMat.right.z, c.rotMat.up.x,
           c.rotMat.up.y, c.rotMat.up.z},
          c.boost,
          flags,
          {b.pos.x, b.pos.y, b.pos.z},
          {b.vel.x, b.vel.y, b.vel.z},
          {b.angVel.x, b.angVel.y, b.angVel.z}};
}

float pick(std::mt19937& rng) {
  std::uniform_int_distribution<int> kind(0, 3);
  std::uniform_real_distribution<float> any(-1.f, 1.f);
  const int k = kind(rng);
  return k == 0 ? -1.f : (k == 1 ? 0.f : (k == 2 ? 1.f : any(rng)));
}

ControlRow random_controls(std::mt19937& rng) {
  std::bernoulli_distribution coin(0.5);
  std::bernoulli_distribution mostly(0.8);
  std::bernoulli_distribution rare(0.1);
  ControlRow c = {{mostly(rng) ? 1.f : pick(rng), pick(rng) * 0.3f, pick(rng),
                   pick(rng), pick(rng)},
                  0};
  c.buttons = (rare(rng) ? 1u : 0u) | (coin(rng) ? 2u : 0u);
  return c;
}

void spawn(std::mt19937& rng, RocketSim::BallState& ball,
           RocketSim::CarState& car) {
  std::uniform_real_distribution<float> px(-2500.f, 2500.f);
  std::uniform_real_distribution<float> py(-3500.f, 3500.f);
  std::uniform_real_distribution<float> bearing(-3.14159f, 3.14159f);
  std::uniform_real_distribution<float> dist(300.f, 900.f);
  std::uniform_real_distribution<float> aim(-0.35f, 0.35f);
  std::uniform_real_distribution<float> speed(500.f, 2200.f);
  std::uniform_real_distribution<float> lift(150.f, 600.f);
  std::uniform_real_distribution<float> drift(-500.f, 500.f);
  std::uniform_real_distribution<float> spin(-4.f, 4.f);
  std::uniform_real_distribution<float> boost(0.f, 100.f);
  std::bernoulli_distribution airborne(0.35);
  ball = RocketSim::BallState();
  ball.pos = {px(rng), py(rng), 93.15f};
  if (airborne(rng)) {
    ball.pos.z = lift(rng);
    ball.vel = {drift(rng), drift(rng), drift(rng)};
    ball.angVel = {spin(rng), spin(rng), spin(rng)};
  }
  const float from = bearing(rng);
  const float d = dist(rng);
  car = RocketSim::CarState();
  car.pos = {ball.pos.x + d * std::cos(from), ball.pos.y + d * std::sin(from),
             17.f};
  const float heading = from + 3.14159f + aim(rng);
  car.rotMat = RocketSim::Angle(heading, 0.f, 0.f).ToRotMat();
  const float v = speed(rng);
  car.vel = {v * std::cos(heading), v * std::sin(heading), 0.f};
  car.boost = boost(rng);
}

void spawn_world(std::mt19937& rng, RocketSim::BallState& ball,
                 RocketSim::CarState& car) {
  std::uniform_int_distribution<int> kind(0, 2);
  std::uniform_real_distribution<float> any(-1.f, 1.f);
  std::uniform_real_distribution<float> angle(-3.14159f, 3.14159f);
  std::uniform_real_distribution<float> boost(0.f, 100.f);
  ball = RocketSim::BallState();
  ball.pos = {2500.f * any(rng), -3800.f, 93.15f};
  car = RocketSim::CarState();
  car.rotMat =
      RocketSim::Angle(angle(rng), 0.6f * any(rng), angle(rng)).ToRotMat();
  car.boost = boost(rng);
  car.angVel = {2.f * any(rng), 2.f * any(rng), 2.f * any(rng)};
  switch (kind(rng)) {
    case 0:
      car.pos = {1500.f * any(rng), 2000.f * any(rng),
                 1750.f + 150.f * any(rng)};
      car.vel = {600.f * any(rng), 600.f * any(rng), 1000.f + 600.f * any(rng)};
      break;
    case 1:
      car.pos = {1500.f * any(rng), 2000.f * any(rng),
                 250.f + 120.f * any(rng)};
      car.vel = {600.f * any(rng), 600.f * any(rng),
                 -300.f - 500.f * any(rng) * any(rng)};
      break;
    default: {
      const float side = any(rng) < 0.f ? -1.f : 1.f;
      car.pos = {side * (3500.f + 150.f * any(rng)), 1500.f * any(rng),
                 900.f + 400.f * any(rng)};
      car.vel = {side * (900.f + 600.f * any(rng)), 400.f * any(rng),
                 300.f * any(rng)};
    }
  }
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

void dump_manifolds(RocketSim::Arena* arena, RocketSim::Car* car, int tick) {
  auto* disp = arena->_bulletWorld.getDispatcher();
  for (int m = 0; m < disp->getNumManifolds(); ++m) {
    btPersistentManifold* man = disp->getManifoldByIndexInternal(m);
    const bool car_a = man->getBody0() == &car->_rigidBody;
    const bool car_b = man->getBody1() == &car->_rigidBody;
    if (!car_a && !car_b) continue;
    const bool ball_a = man->getBody0() == &arena->ball->_rigidBody;
    const bool ball_b = man->getBody1() == &arena->ball->_rigidBody;
    std::printf("t=%d manifold car_is_%s other=%s n=%d thr=%.9f\n", tick,
                car_a ? "A" : "B", (ball_a || ball_b) ? "ball" : "world",
                man->getNumContacts(), man->getContactBreakingThreshold());
    for (int p = 0; p < man->getNumContacts(); ++p) {
      const btManifoldPoint& cp = man->getContactPoint(p);
      std::printf(
          "  n(%.4f %.4f %.4f) d=%.9f imp=%.4f A(%.5f %.5f %.5f) B(%.5f %.5f "
          "%.5f)\n",
          cp.m_normalWorldOnB.x(), cp.m_normalWorldOnB.y(),
          cp.m_normalWorldOnB.z(), cp.m_distance1, cp.m_appliedImpulse,
          cp.m_positionWorldOnA.x(), cp.m_positionWorldOnA.y(),
          cp.m_positionWorldOnA.z(), cp.m_positionWorldOnB.x(),
          cp.m_positionWorldOnB.y(), cp.m_positionWorldOnB.z());
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr,
                 "usage: oracle_hit <mesh root> <count> <out> [seed]\n");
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
  const unsigned seed =
      argc >= 5 ? static_cast<unsigned>(std::atoi(argv[4])) : 42u;
  const int dump_index = argc >= 6 ? std::atoi(argv[5]) : -1;
  const bool world_mode = argc >= 7 && std::strcmp(argv[6], "world") == 0;
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> seg_len(5, 40);
  RocketSim::Arena* arena =
      RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR);
  RocketSim::Car* car =
      arena->AddCar(RocketSim::Team::BLUE, RocketSim::CAR_CONFIG_OCTANE);
  arena->Step(1);
  for (int i = 0; i < count; ++i) {
    RocketSim::BallState ball;
    RocketSim::CarState start;
    if (world_mode) {
      spawn_world(rng, ball, start);
    } else {
      spawn(rng, ball, start);
    }
    arena->ball->SetState(ball);
    for (RocketSim::BoostPad* pad : arena->GetBoostPads()) {
      pad->SetState(RocketSim::BoostPadState());
    }
    car->SetState(start);
    reset_wheels(car);
    const Sample first = sample_of(car->GetState(), arena->ball->GetState(), 0);
    std::fwrite(&first, sizeof(first), 1, out);
    float prev_boost = car->GetState().boost;
    ControlRow row = random_controls(rng);
    int left = seg_len(rng);
    for (int t = 0; t < kTicks; ++t) {
      if (left-- == 0) {
        row = random_controls(rng);
        left = seg_len(rng);
      }
      car->controls.throttle = row.v[0];
      car->controls.steer = row.v[1];
      car->controls.pitch = row.v[2];
      car->controls.yaw = row.v[3];
      car->controls.roll = row.v[4];
      car->controls.jump = (row.buttons & 1u) != 0;
      car->controls.boost = (row.buttons & 2u) != 0;
      car->controls.handbrake = false;
      std::fwrite(&row, sizeof(row), 1, out);
      const uint64_t tick = arena->tickCount;
      arena->Step(1);
      const RocketSim::CarState after = car->GetState();
      uint32_t flags = 0;
      if (after.carContact.otherCarID != 0 || after.boost > prev_boost ||
          (after.worldContact.hasContact && !world_mode)) {
        flags |= kContactBit;
      }
      if (after.worldContact.hasContact && world_mode) flags |= kWorldBit;
      for (int w = 0; w < 4; ++w) {
        const void* ground =
            car->_bulletVehicle.m_wheelInfo[w].m_raycastInfo.m_groundObject;
        if (ground == &arena->ball->_rigidBody) flags |= kContactBit;
      }
      if (after.ballHitInfo.isValid &&
          after.ballHitInfo.tickCountWhenHit == tick) {
        flags |= kHitBit;
      }
      prev_boost = after.boost;
      if (i == dump_index) {
        dump_manifolds(arena, car, t);
        if (flags & kHitBit)
          std::printf(
              "t=%d extra(%.3f %.3f %.3f) tick=%llu\n", t,
              after.ballHitInfo.extraHitVel.x, after.ballHitInfo.extraHitVel.y,
              after.ballHitInfo.extraHitVel.z, (unsigned long long)tick);
      }
      const Sample s = sample_of(after, arena->ball->GetState(), flags);
      std::fwrite(&s, sizeof(s), 1, out);
    }
  }
  delete arena;
  std::fclose(out);
  return 0;
}
