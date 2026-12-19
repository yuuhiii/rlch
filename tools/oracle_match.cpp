#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "../tests/match_oracle_format.h"
#include "RocketSim.h"

namespace {

namespace mo = rsc::match_oracle;

constexpr float kPi = 3.14159265f;
constexpr float kGroundZ = 17.f;
constexpr float kBallZ = 93.15f;
constexpr float kMinSpawnGap = 160.f;
constexpr int kSpawnTries = 64;

struct Options {
  int count = 500;
  int ticks = 120;
  int cars_per_team = 2;
  int level = 0;
  int scenario = -1;
  int dump_idx = -1;
  unsigned seed = 42;
};

struct Spawn {
  RocketSim::BallState ball;
  std::vector<RocketSim::CarState> cars;
};

struct Segment {
  mo::ControlSample ctrl{};
  int remaining = 0;
};

struct EventTracker {
  std::vector<RocketSim::Car*> cars;
  std::vector<uint32_t> bits;

  int index_of(const RocketSim::Car* car) const {
    for (size_t i = 0; i < cars.size(); ++i) {
      if (cars[i] == car) return static_cast<int>(i);
    }
    return -1;
  }
};

void bump_callback(RocketSim::Arena*, RocketSim::Car* bumper,
                   RocketSim::Car* victim, bool is_demo, void* user) {
  EventTracker* tracker = static_cast<EventTracker*>(user);
  const int b = tracker->index_of(bumper);
  const int v = tracker->index_of(victim);
  if (b >= 0) {
    tracker->bits[b] |= mo::kEventBumper;
    if (is_demo) tracker->bits[b] |= mo::kEventDemoBumper;
  }
  if (v >= 0) {
    tracker->bits[v] |= mo::kEventVictim;
    if (is_demo) tracker->bits[v] |= mo::kEventDemoVictim;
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

RocketSim::CarState make_car(float x, float y, float z, float yaw, float pitch,
                             float roll, float speed, float boost) {
  RocketSim::CarState s;
  s.pos = {x, y, z};
  s.rotMat = RocketSim::Angle(yaw, pitch, roll).ToRotMat();
  const float cp = std::cos(pitch);
  s.vel = {speed * std::cos(yaw) * cp, speed * std::sin(yaw) * cp,
           speed * std::sin(pitch)};
  s.boost = boost;
  if (speed >= 2200.f) {
    s.isSupersonic = true;
    s.supersonicTime = 0.2f;
  }
  return s;
}

bool clear_of_others(const std::vector<RocketSim::CarState>& placed, float x,
                     float y, float z) {
  for (const RocketSim::CarState& o : placed) {
    const float dx = o.pos.x - x;
    const float dy = o.pos.y - y;
    const float dz = o.pos.z - z;
    if (dx * dx + dy * dy + dz * dz < kMinSpawnGap * kMinSpawnGap) {
      return false;
    }
  }
  return true;
}

Spawn spawn_kickoff(std::mt19937& rng, int per_team) {
  const float kx[5] = {-2048.f, 2048.f, -256.f, 256.f, 0.f};
  const float ky[5] = {-2560.f, -2560.f, -3840.f, -3840.f, -4608.f};
  const float kyaw[5] = {0.78539816f, 2.3561945f, 1.5707963f, 1.5707963f,
                         1.5707963f};
  Spawn sp;
  sp.ball.pos = {0.f, 0.f, kBallZ};
  for (int team = 0; team < 2; ++team) {
    int slots[5] = {0, 1, 2, 3, 4};
    std::shuffle(slots, slots + 5, rng);
    const float sign = team == 0 ? 1.f : -1.f;
    for (int k = 0; k < per_team; ++k) {
      const int s = slots[k];
      const float yaw = team == 0 ? kyaw[s] : kyaw[s] + kPi;
      sp.cars.push_back(make_car(kx[s] * sign, ky[s] * sign, kGroundZ, yaw, 0.f,
                                 0.f, 0.f, 100.f / 3.f));
    }
  }
  return sp;
}

Spawn spawn_cluster(std::mt19937& rng, int per_team) {
  std::uniform_real_distribution<float> cx(-2000.f, 2000.f);
  std::uniform_real_distribution<float> cy(-3000.f, 3000.f);
  std::uniform_real_distribution<float> bearing(-kPi, kPi);
  std::uniform_real_distribution<float> radius(250.f, 750.f);
  std::uniform_real_distribution<float> aim(-0.5f, 0.5f);
  std::uniform_real_distribution<float> speed(400.f, 2200.f);
  std::uniform_real_distribution<float> unit(0.f, 1.f);
  std::bernoulli_distribution airborne(0.2);
  Spawn sp;
  const float mx = cx(rng);
  const float my = cy(rng);
  sp.ball.pos = {mx, my, kBallZ};
  for (int k = 0; k < 2 * per_team; ++k) {
    float x = mx;
    float y = my;
    float z = kGroundZ;
    float th = 0.f;
    const bool air = airborne(rng);
    for (int attempt = 0; attempt < kSpawnTries; ++attempt) {
      th = bearing(rng);
      const float r = radius(rng);
      x = mx + r * std::cos(th);
      y = my + r * std::sin(th);
      z = air ? 200.f + 500.f * unit(rng) : kGroundZ;
      if (clear_of_others(sp.cars, x, y, z)) break;
    }
    const float yaw = th + kPi + aim(rng);
    const float pitch = air ? 0.4f * (unit(rng) - 0.5f) : 0.f;
    const float roll = air ? 0.6f * (unit(rng) - 0.5f) : 0.f;
    sp.cars.push_back(make_car(x, y, z, yaw, pitch, roll, speed(rng),
                               20.f + 80.f * unit(rng)));
  }
  return sp;
}

Spawn spawn_scatter(std::mt19937& rng, int per_team) {
  std::uniform_real_distribution<float> px(-3000.f, 3000.f);
  std::uniform_real_distribution<float> py(-4000.f, 4000.f);
  std::uniform_real_distribution<float> heading(-kPi, kPi);
  std::uniform_real_distribution<float> speed(0.f, 1800.f);
  std::uniform_real_distribution<float> unit(0.f, 1.f);
  std::bernoulli_distribution airborne(0.25);
  Spawn sp;
  sp.ball.pos = {px(rng), py(rng), kBallZ};
  for (int k = 0; k < 2 * per_team; ++k) {
    float x = 0.f;
    float y = 0.f;
    float z = kGroundZ;
    const bool air = airborne(rng);
    for (int attempt = 0; attempt < kSpawnTries; ++attempt) {
      x = px(rng);
      y = py(rng);
      z = air ? 200.f + 500.f * unit(rng) : kGroundZ;
      if (clear_of_others(sp.cars, x, y, z)) break;
    }
    const float pitch = air ? 0.4f * (unit(rng) - 0.5f) : 0.f;
    const float roll = air ? 0.6f * (unit(rng) - 0.5f) : 0.f;
    sp.cars.push_back(make_car(x, y, z, heading(rng), pitch, roll, speed(rng),
                               20.f + 80.f * unit(rng)));
  }
  return sp;
}

Spawn make_spawn(int scenario, std::mt19937& rng, int per_team) {
  if (scenario == mo::kScenarioKickoff) return spawn_kickoff(rng, per_team);
  if (scenario == mo::kScenarioCluster) return spawn_cluster(rng, per_team);
  return spawn_scatter(rng, per_team);
}

void resample_segment(std::mt19937& rng, int level, Segment& seg) {
  std::uniform_real_distribution<float> sym(-1.f, 1.f);
  std::uniform_real_distribution<float> unit(0.f, 1.f);
  mo::ControlSample& c = seg.ctrl;
  if (level == 0) {
    c = {1.f,
         sym(rng) * 0.25f,
         sym(rng) * 0.3f,
         sym(rng) * 0.3f,
         sym(rng) * 0.3f,
         mo::kButtonBoost};
    seg.remaining = 1 << 30;
    return;
  }
  const float pick = unit(rng);
  c.throttle = pick < 0.7f ? 1.f : (pick < 0.85f ? -1.f : sym(rng));
  c.steer = sym(rng) * 0.8f;
  c.pitch = unit(rng) < 0.5f ? sym(rng) : 0.f;
  c.yaw = unit(rng) < 0.5f ? sym(rng) : 0.f;
  c.roll = unit(rng) < 0.5f ? sym(rng) : 0.f;
  c.buttons = 0;
  if (unit(rng) < 0.12f) c.buttons |= mo::kButtonJump;
  if (unit(rng) < 0.7f) c.buttons |= mo::kButtonBoost;
  if (unit(rng) < 0.1f) c.buttons |= mo::kButtonHandbrake;
  seg.remaining = 8 + static_cast<int>(rng() % 32u);
}

void apply_controls(RocketSim::Car* car, const mo::ControlSample& c) {
  car->controls.throttle = c.throttle;
  car->controls.steer = c.steer;
  car->controls.pitch = c.pitch;
  car->controls.yaw = c.yaw;
  car->controls.roll = c.roll;
  car->controls.jump = (c.buttons & mo::kButtonJump) != 0;
  car->controls.boost = (c.buttons & mo::kButtonBoost) != 0;
  car->controls.handbrake = (c.buttons & mo::kButtonHandbrake) != 0;
}

mo::CarSample read_car(const RocketSim::CarState& s, uint32_t events) {
  uint32_t flags = events;
  if (s.isDemoed) flags |= mo::kSampleDemoed;
  if (s.isOnGround) flags |= mo::kSampleOnGround;
  return {{s.pos.x, s.pos.y, s.pos.z},
          {s.vel.x, s.vel.y, s.vel.z},
          {s.angVel.x, s.angVel.y, s.angVel.z},
          {s.rotMat.forward.x, s.rotMat.forward.y, s.rotMat.forward.z,
           s.rotMat.right.x, s.rotMat.right.y, s.rotMat.right.z, s.rotMat.up.x,
           s.rotMat.up.y, s.rotMat.up.z},
          s.boost,
          flags};
}

bool write_frame(std::FILE* out, RocketSim::Arena* arena,
                 const std::vector<RocketSim::Car*>& cars,
                 const std::vector<uint32_t>& events) {
  const RocketSim::BallState b = arena->ball->GetState();
  const mo::BallSample ball = {{b.pos.x, b.pos.y, b.pos.z},
                               {b.vel.x, b.vel.y, b.vel.z},
                               {b.angVel.x, b.angVel.y, b.angVel.z}};
  if (std::fwrite(&ball, sizeof(ball), 1, out) != 1) return false;
  for (size_t k = 0; k < cars.size(); ++k) {
    const mo::CarSample cs = read_car(cars[k]->GetState(), events[k]);
    if (std::fwrite(&cs, sizeof(cs), 1, out) != 1) return false;
  }
  return true;
}

bool parse_options(int argc, char** argv, Options& o) {
  if (argc >= 3) o.count = std::atoi(argv[2]);
  if (argc >= 5) o.seed = static_cast<unsigned>(std::atoi(argv[4]));
  if (argc >= 6) o.cars_per_team = std::atoi(argv[5]);
  if (argc >= 7) o.level = std::atoi(argv[6]);
  if (argc >= 8) o.ticks = std::atoi(argv[7]);
  if (argc >= 9) o.scenario = std::atoi(argv[8]);
  if (argc >= 10) o.dump_idx = std::atoi(argv[9]);
  return o.count > 0 && o.ticks > 0 && o.cars_per_team >= 1 &&
         o.cars_per_team <= 3 && (o.level == 0 || o.level == 1) &&
         o.scenario < mo::kScenarioCount;
}

const char* body_name(const RocketSim::Arena* arena,
                      const std::vector<RocketSim::Car*>& cars,
                      const btCollisionObject* body, char* buf) {
  for (size_t k = 0; k < cars.size(); ++k) {
    if (body == &cars[k]->_rigidBody) {
      std::snprintf(buf, 16, "car%zu", k);
      return buf;
    }
  }
  return body == &arena->ball->_rigidBody ? "ball" : "world";
}

void dump_manifolds(RocketSim::Arena* arena,
                    const std::vector<RocketSim::Car*>& cars, int tick) {
  auto* disp = arena->_bulletWorld.getDispatcher();
  for (int m = 0; m < disp->getNumManifolds(); ++m) {
    btPersistentManifold* man = disp->getManifoldByIndexInternal(m);
    char name_a[16];
    char name_b[16];
    const char* a = body_name(arena, cars, man->getBody0(), name_a);
    const char* b = body_name(arena, cars, man->getBody1(), name_b);
    if (a[0] != 'c' && b[0] != 'c') continue;
    std::printf("t=%d manifold m=%d A=%s B=%s n=%d thr=%.9f\n", tick, m, a, b,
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

bool run_trajectory(const Options& opt, std::mt19937& rng, int scenario,
                    RocketSim::Arena* arena, EventTracker& tracker,
                    std::FILE* out, bool dump) {
  const int num_cars = 2 * opt.cars_per_team;
  const Spawn sp = make_spawn(scenario, rng, opt.cars_per_team);
  arena->ball->SetState(sp.ball);
  std::vector<uint64_t> last_hit(num_cars);
  for (int k = 0; k < num_cars; ++k) {
    tracker.cars[k]->SetState(sp.cars[k]);
    reset_wheels(tracker.cars[k]);
    last_hit[k] = tracker.cars[k]->GetState().ballHitInfo.tickCountWhenHit;
  }
  for (RocketSim::BoostPad* pad : arena->GetBoostPads()) {
    pad->SetState(RocketSim::BoostPadState());
  }
  const int32_t scenario_id = scenario;
  if (std::fwrite(&scenario_id, sizeof(scenario_id), 1, out) != 1) return false;
  std::vector<uint32_t> events(num_cars, 0u);
  if (!write_frame(out, arena, tracker.cars, events)) return false;
  std::vector<Segment> segments(num_cars);
  for (int t = 0; t < opt.ticks; ++t) {
    for (int k = 0; k < num_cars; ++k) {
      if (segments[k].remaining <= 0)
        resample_segment(rng, opt.level, segments[k]);
      --segments[k].remaining;
      apply_controls(tracker.cars[k], segments[k].ctrl);
      if (std::fwrite(&segments[k].ctrl, sizeof(mo::ControlSample), 1, out) !=
          1) {
        return false;
      }
      tracker.bits[k] = 0;
    }
    arena->Step(1);
    if (dump) dump_manifolds(arena, tracker.cars, t);
    for (int k = 0; k < num_cars; ++k) {
      const RocketSim::BallHitInfo& hit =
          tracker.cars[k]->GetState().ballHitInfo;
      events[k] = tracker.bits[k];
      if (hit.isValid && hit.tickCountWhenHit != last_hit[k]) {
        events[k] |= mo::kEventTouch;
      }
      last_hit[k] = hit.tickCountWhenHit;
    }
    if (!write_frame(out, arena, tracker.cars, events)) return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  Options opt;
  if (argc < 4 || !parse_options(argc, argv, opt)) {
    std::fprintf(stderr,
                 "usage: oracle_match <mesh root> <count> <out> [seed=42] "
                 "[cars_per_team=2 (1..3)] [level=0 (0 drive, 1 random)] "
                 "[ticks=120] [scenario=-1 (0 kickoff, 1 cluster, 2 scatter)] "
                 "[dump_idx=-1]\n");
    return 2;
  }
  RocketSim::Init(argv[1], true);
  std::FILE* out = std::fopen(argv[3], "wb");
  if (out == nullptr) {
    std::fprintf(stderr, "cannot open %s\n", argv[3]);
    return 1;
  }
  mo::Header header = {
      {mo::kMagic[0], mo::kMagic[1], mo::kMagic[2], mo::kMagic[3]},
      mo::kVersion,
      opt.count,
      opt.ticks,
      opt.cars_per_team,
      opt.level};
  bool ok = std::fwrite(&header, sizeof(header), 1, out) == 1;

  RocketSim::Arena* arena =
      RocketSim::Arena::Create(RocketSim::GameMode::SOCCAR);
  EventTracker tracker;
  for (int team = 0; team < 2; ++team) {
    for (int k = 0; k < opt.cars_per_team; ++k) {
      tracker.cars.push_back(arena->AddCar(
          team == 0 ? RocketSim::Team::BLUE : RocketSim::Team::ORANGE,
          RocketSim::CAR_CONFIG_OCTANE));
    }
  }
  tracker.bits.assign(tracker.cars.size(), 0u);
  arena->SetCarBumpCallback(&bump_callback, &tracker);
  arena->Step(1);

  std::mt19937 rng(opt.seed);
  for (int i = 0; ok && i < opt.count; ++i) {
    const int scenario = opt.scenario >= 0
                             ? opt.scenario
                             : static_cast<int>(rng() % mo::kScenarioCount);
    ok = run_trajectory(opt, rng, scenario, arena, tracker, out,
                        i == opt.dump_idx);
  }
  delete arena;
  const bool closed = std::fclose(out) == 0;
  if (!ok || !closed) {
    std::fprintf(stderr, "write failed for %s\n", argv[3]);
    return 1;
  }
  return 0;
}
