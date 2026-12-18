#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "RocketSim.h"

namespace {

constexpr int kTicks = 120;
constexpr float kBallProximity = 300.f;
constexpr int kContactBit = 1;
constexpr int kJumpedBit = 2;
constexpr int kDoubleJumpedBit = 4;
constexpr int kFlippedBit = 8;
constexpr int kFlippingBit = 16;
constexpr int kJumpingBit = 32;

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

uint32_t flags_of(const RocketSim::CarState& s) {
  uint32_t f = 0;
  const bool touch = s.worldContact.hasContact || s.ballHitInfo.isValid ||
                     s.carContact.otherCarID != 0;
  f |= touch ? kContactBit : 0;
  f |= s.hasJumped ? kJumpedBit : 0;
  f |= s.hasDoubleJumped ? kDoubleJumpedBit : 0;
  f |= s.hasFlipped ? kFlippedBit : 0;
  f |= s.isFlipping ? kFlippingBit : 0;
  f |= s.isJumping ? kJumpingBit : 0;
  return f;
}

Sample sample_of(const RocketSim::CarState& s,
                 const std::vector<RocketSim::BoostPad*>& pads) {
  Sample o = {{s.pos.x, s.pos.y, s.pos.z},
              {s.vel.x, s.vel.y, s.vel.z},
              {s.angVel.x, s.angVel.y, s.angVel.z},
              {s.rotMat.forward.x, s.rotMat.forward.y, s.rotMat.forward.z,
               s.rotMat.right.x, s.rotMat.right.y, s.rotMat.right.z,
               s.rotMat.up.x, s.rotMat.up.y, s.rotMat.up.z},
              s.boost,
              flags_of(s),
              {}};
  for (size_t i = 0; i < pads.size() && i < 34; ++i) {
    o.pad_cd[i] = pads[i]->GetState().cooldown;
  }
  return o;
}

float pick(std::mt19937& rng) {
  std::uniform_int_distribution<int> kind(0, 3);
  std::uniform_real_distribution<float> any(-1.f, 1.f);
  const int k = kind(rng);
  return k == 0 ? -1.f : (k == 1 ? 0.f : (k == 2 ? 1.f : any(rng)));
}

ControlRow random_controls(std::mt19937& rng) {
  std::bernoulli_distribution coin(0.5);
  std::bernoulli_distribution rare(0.2);
  ControlRow c = {{pick(rng), pick(rng), pick(rng), pick(rng), pick(rng)}, 0};
  c.buttons =
      (coin(rng) ? 1u : 0u) | (coin(rng) ? 2u : 0u) | (rare(rng) ? 4u : 0u);
  return c;
}

RocketSim::CarState ground_state(std::mt19937& rng) {
  std::uniform_real_distribution<float> px(-2500.f, 2500.f);
  std::uniform_real_distribution<float> py(-3500.f, 3500.f);
  std::uniform_real_distribution<float> yaw(-3.14159f, 3.14159f);
  std::uniform_real_distribution<float> speed(-1500.f, 2200.f);
  std::uniform_real_distribution<float> slip(-400.f, 400.f);
  std::uniform_real_distribution<float> boost(0.f, 100.f);
  RocketSim::CarState s;
  const float a = yaw(rng);
  s.pos = {px(rng), py(rng), 17.f};
  s.rotMat = RocketSim::Angle(a, 0.f, 0.f).ToRotMat();
  const float fwd = speed(rng);
  const float side = slip(rng);
  s.vel = {fwd * std::cos(a) - side * std::sin(a),
           fwd * std::sin(a) + side * std::cos(a), 0.f};
  s.boost = boost(rng);
  return s;
}

RocketSim::CarState pad_state(std::mt19937& rng,
                              const std::vector<RocketSim::BoostPad*>& pads) {
  std::uniform_int_distribution<size_t> pick(0, pads.size() - 1);
  std::uniform_real_distribution<float> near(-350.f, 350.f);
  std::uniform_real_distribution<float> yaw(-3.14159f, 3.14159f);
  std::uniform_real_distribution<float> speed(-800.f, 2200.f);
  std::uniform_real_distribution<float> boost(0.f, 100.f);
  std::bernoulli_distribution nearly_full(0.25);
  RocketSim::CarState s = ground_state(rng);
  const RocketSim::Vec p = pads[pick(rng)]->config.pos;
  const float a = yaw(rng);
  const float v = speed(rng);
  s.pos = {p.x + near(rng), p.y + near(rng), 17.f};
  s.rotMat = RocketSim::Angle(a, 0.f, 0.f).ToRotMat();
  s.vel = {v * std::cos(a), v * std::sin(a), 0.f};
  s.boost = nearly_full(rng) ? 88.f + boost(rng) * 0.12f : boost(rng);
  return s;
}

RocketSim::CarState random_state(std::mt19937& rng) {
  std::uniform_real_distribution<float> px(-2000.f, 2000.f);
  std::uniform_real_distribution<float> py(-3000.f, 3000.f);
  std::uniform_real_distribution<float> pz(900.f, 1500.f);
  std::uniform_real_distribution<float> vh(-900.f, 900.f);
  std::uniform_real_distribution<float> vz(-300.f, 600.f);
  std::uniform_real_distribution<float> yaw(-3.14159f, 3.14159f);
  std::uniform_real_distribution<float> tilt(-1.5f, 1.5f);
  std::uniform_real_distribution<float> spin(-4.f, 4.f);
  std::uniform_real_distribution<float> boost(0.f, 100.f);
  RocketSim::CarState s;
  s.pos = {px(rng), py(rng), pz(rng)};
  s.vel = {vh(rng), vh(rng), vz(rng)};
  s.angVel = {spin(rng), spin(rng), spin(rng)};
  s.rotMat = RocketSim::Angle(yaw(rng), tilt(rng), tilt(rng)).ToRotMat();
  s.boost = boost(rng);
  s.isOnGround = false;
  s.hasJumped = std::bernoulli_distribution(0.5)(rng);
  return s;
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

void write_initial(std::FILE* out, const RocketSim::CarState& s,
                   const std::vector<RocketSim::BoostPad*>& pads) {
  const Sample first = sample_of(s, pads);
  const uint32_t has_jumped = s.hasJumped ? 1u : 0u;
  std::fwrite(&first, sizeof(first), 1, out);
  std::fwrite(&has_jumped, sizeof(has_jumped), 1, out);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(
        stderr,
        "usage: oracle_car <mesh root> <count> <out> [seed] [ground]\n");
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
  const int mode = argc >= 6 ? std::atoi(argv[5]) : 0;
  const bool ground = mode != 0;
  const bool pad_mode = mode == 2;
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> seg_len(5, 40);
  RocketSim::Arena* arena =
      RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR);
  RocketSim::Car* car =
      arena->AddCar(RocketSim::Team::BLUE, RocketSim::CAR_CONFIG_OCTANE);
  arena->Step(1);
  for (int i = 0; i < count; ++i) {
    arena->ball->SetState(RocketSim::BallState());
    for (RocketSim::BoostPad* pad : arena->GetBoostPads()) {
      pad->SetState(RocketSim::BoostPadState());
    }
    RocketSim::CarState start = ground ? ground_state(rng) : random_state(rng);
    if (pad_mode) start = pad_state(rng, arena->GetBoostPads());
    car->SetState(start);
    if (ground) reset_wheels(car);
    write_initial(out, car->GetState(), arena->GetBoostPads());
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
      car->controls.handbrake = (row.buttons & 4u) != 0;
      std::fwrite(&row, sizeof(row), 1, out);
      const RocketSim::Vec gap =
          car->GetState().pos - arena->ball->GetState().pos;
      const bool near_ball = gap.LengthSq() < kBallProximity * kBallProximity;
      arena->Step(1);
      Sample after = sample_of(car->GetState(), arena->GetBoostPads());
      const RocketSim::Vec ball_vel = arena->ball->GetState().vel;
      if ((after.boost > prev_boost && !pad_mode) || near_ball ||
          ball_vel.LengthSq() > 1e-4f) {
        after.flags |= kContactBit;
      }
      prev_boost = after.boost;
      std::fwrite(&after, sizeof(after), 1, out);
    }
  }
  delete arena;
  std::fclose(out);
  return 0;
}
