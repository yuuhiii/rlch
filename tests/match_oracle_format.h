#pragma once

#include <cstdint>

namespace rsc::match_oracle {

constexpr char kMagic[4] = {'R', 'S', 'M', 'O'};
constexpr int32_t kVersion = 1;
constexpr int32_t kMaxCars = 6;

enum SampleFlag : uint32_t {
  kSampleDemoed = 1u << 0,
  kSampleOnGround = 1u << 1,
  kEventTouch = 1u << 8,
  kEventBumper = 1u << 9,
  kEventVictim = 1u << 10,
  kEventDemoBumper = 1u << 11,
  kEventDemoVictim = 1u << 12,
};

enum ButtonBit : uint32_t {
  kButtonJump = 1u << 0,
  kButtonBoost = 1u << 1,
  kButtonHandbrake = 1u << 2,
};

enum Scenario : int32_t {
  kScenarioKickoff = 0,
  kScenarioCluster = 1,
  kScenarioScatter = 2,
  kScenarioCount = 3,
};

struct Header {
  char magic[4];
  int32_t version;
  int32_t count;
  int32_t ticks;
  int32_t cars_per_team;
  int32_t level;
};

struct BallSample {
  float pos[3];
  float vel[3];
  float ang[3];
};

struct CarSample {
  float pos[3];
  float vel[3];
  float ang[3];
  float rot[9];
  float boost;
  uint32_t flags;
};

struct ControlSample {
  float throttle;
  float steer;
  float pitch;
  float yaw;
  float roll;
  uint32_t buttons;
};

static_assert(sizeof(Header) == 24);
static_assert(sizeof(BallSample) == 36);
static_assert(sizeof(CarSample) == 80);
static_assert(sizeof(ControlSample) == 24);

}  // namespace rsc::match_oracle
