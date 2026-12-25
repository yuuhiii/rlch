#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

#include "RocketSim.h"
#include "rsc/arena_geom.h"
#include "rsc/broadphase.h"
#include "rsc/cmf.h"
#include "rsc/env_step.h"

namespace {

using RocketSim::Arena;
using RocketSim::Car;
using rsc::Vec3;

constexpr int kCars = 2;
constexpr int kBallWidth = 9;
constexpr int kCarWidth = 29;
constexpr int kStateWidth = kBallWidth + kCars * kCarWidth;
constexpr float kNearCarsUu = 260.f;
constexpr float kNearBallUu = 320.f;
constexpr float kRadToDeg = 57.29577951f;
constexpr int kDriftTicks[] = {1, 12, 30, 60, 120, 180, 240, 360, 480, 720};

enum Slot : int {
  kBoost = 15,
  kOnGround,
  kDemoed,
  kHasJump,
  kHasFlip,
  kIsFlipping,
  kIsJumping,
  kSupersonic,
  kHasJumped,
  kHasFlipped,
  kDoubleJumped,
  kWorldContact,
  kAirTime,
  kIsBoosting,
};

struct FlagName {
  int slot;
  const char* name;
};

constexpr FlagName kFlags[] = {
    {kOnGround, "on_ground"},       {kDemoed, "demoed"},
    {kHasFlip, "has_flip"},         {kIsFlipping, "is_flipping"},
    {kIsJumping, "is_jumping"},     {kSupersonic, "supersonic"},
    {kHasJumped, "has_jumped"},     {kHasFlipped, "has_flipped"},
    {kDoubleJumped, "double_jump"}, {kWorldContact, "world_contact"},
    {kIsBoosting, "is_boosting"},
};
constexpr int kNumFlags = static_cast<int>(std::size(kFlags));

struct Recording {
  int count = 0;
  int ticks = 0;
  int rows = 0;
  std::vector<float> table;
  std::vector<int32_t> length;
  std::vector<uint8_t> actions;
  std::vector<float> states;

  const float* state(int arena, int tick) const {
    return &states[(size_t(arena) * (ticks + 1) + tick) * kStateWidth];
  }
  const float* car(int arena, int tick, int k) const {
    return state(arena, tick) + kBallWidth + k * kCarWidth;
  }
  const float* action(int arena, int tick, int k) const {
    return &table[actions[(size_t(arena) * ticks + tick) * kCars + k] * 8];
  }
};

struct Body {
  Vec3 pos;
  Vec3 vel;
  Vec3 ang;
  rsc::car::Mat3 basis;
};

struct Error {
  float pos = 0.f;
  float vel = 0.f;
  float ang = 0.f;
  float deg = 0.f;
};

enum Context : int {
  kFreeAir,
  kFloor,
  kSurface,
  kJumpFlip,
  kNearBall,
  kNearCars,
  kContexts
};
constexpr const char* kContextNames[kContexts] = {
    "car in the air",    "car on the floor", "car on wall/ramp",
    "jump or flip tick", "car near ball",    "cars near each other"};

struct Samples {
  std::vector<float> pos;
  std::vector<float> vel;
  std::vector<float> ang;
  std::vector<float> deg;

  void add(const Error& e) {
    pos.push_back(e.pos);
    vel.push_back(e.vel);
    ang.push_back(e.ang);
    deg.push_back(e.deg);
  }
};

struct FlagTally {
  long on = 0;
  long wrong = 0;
};

struct StepReport {
  Samples cars[kContexts];
  Samples ball_free;
  Samples ball_near;
  FlagTally flags[kNumFlags];
  std::vector<float> boost;
  long skipped = 0;
};

struct DriftReport {
  std::vector<float> car[std::size(kDriftTicks)];
  std::vector<float> ball[std::size(kDriftTicks)];
};

struct Worst {
  float vel = 0.f;
  int arena = -1;
  int tick = -1;
  int car = -1;
};

Vec3 from_bt(const btVector3& v) { return {v.x(), v.y(), v.z()}; }
btVector3 to_bt(Vec3 v) { return {v.x, v.y, v.z}; }
Vec3 v3(const float* f) { return {f[0], f[1], f[2]}; }

template <class T>
bool read_vec(std::FILE* in, std::vector<T>& out, size_t n) {
  out.resize(n);
  return std::fread(out.data(), sizeof(T), n, in) == n;
}

bool read_recording(const char* path, Recording& r) {
  std::unique_ptr<std::FILE, int (*)(std::FILE*)> in(std::fopen(path, "rb"),
                                                     &std::fclose);
  int32_t h[4];
  if (!in || std::fread(h, sizeof(h), 1, in.get()) != 1) return false;
  if (h[0] <= 0 || h[1] <= 0 || h[2] != kStateWidth || h[3] <= 0) return false;
  r.count = h[0];
  r.ticks = h[1];
  r.rows = h[3];
  const size_t n = size_t(r.count);
  return read_vec(in.get(), r.table, size_t(r.rows) * 8) &&
         read_vec(in.get(), r.length, n) &&
         read_vec(in.get(), r.actions, n * r.ticks * kCars) &&
         read_vec(in.get(), r.states, n * (r.ticks + 1) * kStateWidth);
}

Body recorded_car(const float* c) {
  const Vec3 f = v3(c + 6);
  const Vec3 u = v3(c + 9);
  return {v3(c), v3(c + 3), v3(c + 12), {f, rsc::cross(u, f), u}};
}

Body recorded_ball(const float* s) { return {v3(s), v3(s + 3), v3(s + 6), {}}; }

Body body_of(const btRigidBody& b) {
  const btTransform& t = b.getWorldTransform();
  const btMatrix3x3& m = t.getBasis();
  return {from_bt(t.getOrigin()) * rsc::kBtToUu,
          from_bt(b.m_linearVelocity) * rsc::kBtToUu,
          from_bt(b.m_angularVelocity),
          {from_bt(m.getColumn(0)), from_bt(m.getColumn(1)),
           from_bt(m.getColumn(2))}};
}

void place_body(btRigidBody& b, const Body& s, bool turn) {
  btTransform& t = b.getWorldTransform();
  t.setOrigin(to_bt(s.pos * rsc::kUuToBt));
  if (turn) {
    const rsc::car::Mat3& r = s.basis;
    t.setBasis(btMatrix3x3(r.c0.x, r.c1.x, r.c2.x, r.c0.y, r.c1.y, r.c2.y,
                           r.c0.z, r.c1.z, r.c2.z));
    b.updateInertiaTensor();
  }
  b.m_linearVelocity = to_bt(s.vel * rsc::kUuToBt);
  b.m_angularVelocity = to_bt(s.ang);
}

float angle_deg(const rsc::car::Mat3& a, const rsc::car::Mat3& b) {
  const Vec3 axis = rsc::cross(a.c0, b.c0) + rsc::cross(a.c1, b.c1) +
                    rsc::cross(a.c2, b.c2);
  const float trace =
      rsc::dot(a.c0, b.c0) + rsc::dot(a.c1, b.c1) + rsc::dot(a.c2, b.c2);
  return std::atan2(0.5f * rsc::length(axis), 0.5f * (trace - 1.f)) *
         kRadToDeg;
}

Error difference(const Body& a, const Body& b) {
  return {rsc::length(a.pos - b.pos), rsc::length(a.vel - b.vel),
          rsc::length(a.ang - b.ang), angle_deg(a.basis, b.basis)};
}

rsc::car::Controls controls_of(const float* v) {
  return rsc::env::decode_controls(v);
}

void apply_controls(Car* car, const float* v) {
  const rsc::car::Controls c = controls_of(v);
  car->controls.throttle = c.throttle;
  car->controls.steer = c.steer;
  car->controls.pitch = c.pitch;
  car->controls.yaw = c.yaw;
  car->controls.roll = c.roll;
  car->controls.jump = c.jump;
  car->controls.boost = c.boost;
  car->controls.handbrake = c.handbrake;
}

struct Original {
  std::unique_ptr<Arena> arena;
  Car* cars[kCars] = {};
  bool forget_contacts = false;

  Original() : arena(Arena::Create(RocketSim::GameMode::SOCCAR)) {
    cars[0] =
        arena->AddCar(RocketSim::Team::BLUE, RocketSim::CAR_CONFIG_OCTANE);
    cars[1] =
        arena->AddCar(RocketSim::Team::ORANGE, RocketSim::CAR_CONFIG_OCTANE);
    arena->Step(1);
  }

  void start(const Recording& r, int index) {
    for (RocketSim::BoostPad* pad : arena->GetBoostPads())
      pad->SetState(RocketSim::BoostPadState());
    arena->ball->SetState(RocketSim::BallState());
    place_body(arena->ball->_rigidBody, recorded_ball(r.state(index, 0)),
               false);
    for (int k = 0; k < kCars; ++k) {
      const float* c = r.car(index, 0, k);
      RocketSim::CarState s;
      s.boost = c[kBoost];
      s.isOnGround = c[kOnGround] > 0.5f;
      s.isSupersonic = c[kSupersonic] > 0.5f;
      cars[k]->SetState(s);
      place_body(cars[k]->_rigidBody, recorded_car(c), true);
      cars[k]->_internalState.rotMat = cars[k]->_rigidBody.getWorldTransform()
                                           .getBasis();
      for (int w = 0; w < 4; ++w) {
        auto& info = cars[k]->_bulletVehicle.m_wheelInfo[w];
        info.m_steerAngle = info.m_engineForce = info.m_brake = 0.f;
        info.m_latFriction = info.m_longFriction = info.m_extraPushback = 0.f;
      }
    }
  }

  void sync(const Recording& r, int index, int tick) {
    place_body(arena->ball->_rigidBody, recorded_ball(r.state(index, tick)),
               false);
    for (int k = 0; k < kCars; ++k) {
      const float* c = r.car(index, tick, k);
      place_body(cars[k]->_rigidBody, recorded_car(c), true);
      cars[k]->_internalState.rotMat = cars[k]->_rigidBody.getWorldTransform()
                                           .getBasis();
      cars[k]->_internalState.boost = c[kBoost];
    }
  }

  void step(const Recording& r, int index, int tick) {
    for (int k = 0; k < kCars; ++k)
      apply_controls(cars[k], r.action(index, tick, k));
    if (forget_contacts) clear_contacts();
    arena->Step(1);
  }

  void clear_contacts() {
    auto& dispatcher = arena->_bulletWorldParams.collisionDispatcher;
    for (int i = 0; i < dispatcher.getNumManifolds(); ++i)
      dispatcher.getManifoldByIndexInternal(i)->clearManifold();
  }

  Body car(int k) const { return body_of(cars[k]->_rigidBody); }
  Body ball() const {
    Body b = body_of(arena->ball->_rigidBody);
    b.basis = {};
    return b;
  }
  bool demoed(int k) const { return cars[k]->_internalState.isDemoed; }
};

bool original_flag(const RocketSim::CarState& s, int slot) {
  switch (slot) {
    case kOnGround:
      return s.isOnGround;
    case kDemoed:
      return s.isDemoed;
    case kHasFlip:
      return s.isOnGround || s.HasFlipOrJump();
    case kIsFlipping:
      return s.isFlipping;
    case kIsJumping:
      return s.isJumping;
    case kSupersonic:
      return s.isSupersonic;
    case kHasJumped:
      return s.hasJumped;
    case kHasFlipped:
      return s.hasFlipped;
    case kDoubleJumped:
      return s.hasDoubleJumped;
    case kWorldContact:
      return s.worldContact.hasContact;
    default:
      return s.isBoosting;
  }
}

bool engine_flag(const rsc::car::State& s, int slot) {
  switch (slot) {
    case kOnGround:
      return s.is_on_ground;
    case kDemoed:
      return s.is_demoed;
    case kIsFlipping:
      return s.is_flipping;
    case kIsJumping:
      return s.is_jumping;
    case kSupersonic:
      return s.is_supersonic;
    case kHasJumped:
      return s.has_jumped;
    case kHasFlipped:
      return s.has_flipped;
    case kDoubleJumped:
      return s.has_double_jumped();
    case kWorldContact:
      return s.world_contact;
    default:
      return s.is_boosting();
  }
}

void copy_wheels(const Car& from, rsc::car::State& to) {
  const auto& wheels = from._bulletVehicle.m_wheelInfo;
  to.steer_angle = wheels[0].m_steerAngle;
  to.engine_force = wheels[0].m_engineForce;
  to.brake = wheels[0].m_brake;
  for (int w = 0; w < 4; ++w) {
    to.wheels[w] = {wheels[w].m_latFriction, wheels[w].m_longFriction,
                    wheels[w].m_extraPushback};
  }
}

void copy_flags(const RocketSim::CarState& s, rsc::car::State& to) {
  to.is_on_ground = s.isOnGround;
  to.has_jumped = s.hasJumped;
  to.has_flipped = s.hasFlipped;
  to.is_flipping = s.isFlipping;
  to.is_jumping = s.isJumping;
  to.is_supersonic = s.isSupersonic;
  to.is_demoed = s.isDemoed;
  to.world_contact = s.worldContact.hasContact;
  to.set_double_jumped(s.hasDoubleJumped);
  to.set_boosting(s.isBoosting);
  to.set_last_jump(s.lastControls.jump);
  to.set_auto_flip(static_cast<int8_t>(
      !s.isAutoFlipping ? 0 : (s.autoFlipTorqueScale > 0.f ? 1 : -1)));
}

rsc::car::State engine_car(const Car& from) {
  const RocketSim::CarState& s = from._internalState;
  const Body b = body_of(from._rigidBody);
  rsc::car::State to;
  to.pos = from_bt(from._rigidBody.getWorldTransform().getOrigin());
  to.vel = from_bt(from._rigidBody.m_linearVelocity);
  to.ang_vel = b.ang;
  to.basis = b.basis;
  to.jump_time = s.jumpTime;
  to.flip_time = s.flipTime;
  to.air_time = s.airTime;
  to.air_time_since_jump = s.airTimeSinceJump;
  to.boost = s.boost;
  to.time_since_boosted = s.timeSinceBoosted;
  to.boosting_time = s.boostingTime;
  to.supersonic_time = s.supersonicTime;
  to.handbrake_val = s.handbrakeVal;
  to.flip_rel_torque = {s.flipRelTorque.x, s.flipRelTorque.y,
                        s.flipRelTorque.z};
  const auto& n = s.worldContact.contactNormal;
  to.world_normal = {n.x, n.y, n.z};
  to.auto_flip_timer = s.autoFlipTimer;
  to.car_contact_cooldown = s.carContact.cooldownTimer;
  to.car_contact_id = static_cast<int8_t>(int(s.carContact.otherCarID) - 1);
  to.last_extra_tick = static_cast<uint32_t>(
      s.ballHitInfo.tickCountWhenExtraImpulseApplied);
  to.demo_respawn_timer = s.demoRespawnTimer;
  copy_flags(s, to);
  copy_wheels(from, to);
  return to;
}

void copy_original(const Original& from, rsc::env::Arena1v1& to) {
  const btRigidBody& b = from.arena->ball->_rigidBody;
  to.ball = {from_bt(b.getWorldTransform().getOrigin()),
             from_bt(b.m_linearVelocity), from_bt(b.m_angularVelocity)};
  for (int k = 0; k < kCars; ++k) to.cars[k] = engine_car(*from.cars[k]);
  to.tick = static_cast<uint32_t>(from.arena->tickCount);
}

Body engine_body(const rsc::car::State& s) {
  return {s.pos * rsc::kBtToUu, s.vel * rsc::kBtToUu, s.ang_vel, s.basis};
}

Context context_of(const Recording& r, int arena, int tick, int k) {
  const float* a = r.car(arena, tick, k);
  const float* b = r.car(arena, tick + 1, k);
  const Vec3 pos = v3(a);
  if (rsc::length(pos - v3(r.car(arena, tick, 1 - k))) < kNearCarsUu)
    return kNearCars;
  if (rsc::length(pos - v3(r.state(arena, tick))) < kNearBallUu)
    return kNearBall;
  if (a[kIsJumping] != b[kIsJumping] || a[kIsFlipping] != b[kIsFlipping])
    return kJumpFlip;
  if (a[kOnGround] < 0.5f) return kFreeAir;
  return a[11] > 0.999f && a[2] < 20.f ? kFloor : kSurface;
}

float percentile(std::vector<float>& v, double q) {
  if (v.empty()) return 0.f;
  const size_t i = std::min(v.size() - 1, size_t(q * double(v.size())));
  std::nth_element(v.begin(), v.begin() + i, v.end());
  return v[i];
}

void print_samples(const char* name, Samples& s) {
  if (s.pos.empty()) return;
  const long off = std::count_if(s.vel.begin(), s.vel.end(),
                                 [](float v) { return v > 1.f; });
  std::printf("  %-21s %7zu |", name, s.pos.size());
  for (std::vector<float>* v : {&s.pos, &s.vel, &s.ang, &s.deg}) {
    const float mid = percentile(*v, 0.5);
    const float high = percentile(*v, 0.999);
    std::printf(" %.2g/%.2g/%.3g |", mid, high,
                *std::max_element(v->begin(), v->end()));
  }
  std::printf(" %ld (%.4f%%)\n", off, 100.0 * off / double(s.vel.size()));
}

void print_steps(const char* title, StepReport& r) {
  std::printf("\n%s\n  one tick, median/99.9%%/worst     pos uu | vel uu/s | "
              "spin rad/s | rot deg | ticks off by >1 uu/s\n",
              title);
  for (int c = 0; c < kContexts; ++c)
    print_samples(kContextNames[c], r.cars[c]);
  print_samples("ball, no car near", r.ball_free);
  print_samples("ball, car near", r.ball_near);
  std::printf("  boost error worst %.3g | demoed car ticks left out %ld\n",
              r.boost.empty() ? 0.f
                              : *std::max_element(r.boost.begin(),
                                                  r.boost.end()),
              r.skipped);
  std::printf("  flags wrong/on:");
  for (int f = 0; f < kNumFlags; ++f) {
    if (r.flags[f].on > 0 || r.flags[f].wrong > 0)
      std::printf(" %s %ld/%ld", kFlags[f].name, r.flags[f].wrong,
                  r.flags[f].on);
  }
  std::printf("\n");
}

void note_worst(std::vector<Worst>& list, const Worst& w) {
  list.push_back(w);
  std::sort(list.begin(), list.end(),
            [](const Worst& a, const Worst& b) { return a.vel > b.vel; });
  if (list.size() > 12) list.pop_back();
}

struct Comparison {
  const Recording& rec;
  const rsc::env::Shared& shared;
  StepReport gpu;
  StepReport host;
  DriftReport drift;
  std::vector<Worst> worst_gpu;
  std::vector<Worst> worst_host;

  void add_ball(StepReport& out, const Error& e, bool near) {
    (near ? out.ball_near : out.ball_free).add(e);
  }

  void compare_car(const Original& o, const rsc::env::Arena1v1& ours, int i,
                   int t, int k) {
    const float* c = rec.car(i, t + 1, k);
    const RocketSim::CarState& want = o.cars[k]->_internalState;
    for (int f = 0; f < kNumFlags; ++f) {
      const int slot = kFlags[f].slot;
      const bool w = original_flag(want, slot);
      gpu.flags[f].on += w;
      gpu.flags[f].wrong += w != (c[slot] > 0.5f);
      if (slot == kHasFlip) continue;
      host.flags[f].on += w;
      host.flags[f].wrong += w != engine_flag(ours.cars[k], slot);
    }
    if (o.demoed(k) || c[kDemoed] > 0.5f || ours.cars[k].is_demoed ||
        rec.car(i, t, k)[kDemoed] > 0.5f) {
      ++gpu.skipped;
      ++host.skipped;
      return;
    }
    const Context where = context_of(rec, i, t, k);
    const Error g = difference(recorded_car(c), o.car(k));
    const Error h = difference(engine_body(ours.cars[k]), o.car(k));
    gpu.cars[where].add(g);
    host.cars[where].add(h);
    gpu.boost.push_back(std::fabs(c[kBoost] - want.boost));
    host.boost.push_back(std::fabs(ours.cars[k].boost - want.boost));
    note_worst(worst_gpu, {g.vel, i, t, k});
    note_worst(worst_host, {h.vel, i, t, k});
  }

  void every_step(Original& o, int i) {
    o.start(rec, i);
    rsc::env::Arena1v1 ours;
    for (int t = 0; t < rec.length[i]; ++t) {
      copy_original(o, ours);
      rsc::car::Controls ctrl[kCars];
      for (int k = 0; k < kCars; ++k)
        ctrl[k] = controls_of(rec.action(i, t, k));
      rsc::env::step_1v1_tick(ours, ctrl, shared);
      o.step(rec, i, t);
      for (int k = 0; k < kCars; ++k) compare_car(o, ours, i, t, k);
      const Vec3 at = v3(rec.state(i, t));
      const bool near = rsc::length(at - v3(rec.car(i, t, 0))) < kNearBallUu ||
                        rsc::length(at - v3(rec.car(i, t, 1))) < kNearBallUu;
      const Body want = o.ball();
      add_ball(gpu, difference(recorded_ball(rec.state(i, t + 1)), want),
               near);
      add_ball(host,
               difference({ours.ball.pos * rsc::kBtToUu,
                           ours.ball.vel * rsc::kBtToUu,
                           ours.ball.ang_vel,
                           {}},
                          want),
               near);
      o.sync(rec, i, t + 1);
    }
  }

  void free_run(Original& o, int i) {
    o.start(rec, i);
    for (int t = 0; t < rec.length[i]; ++t) {
      o.step(rec, i, t);
      const auto* slot = std::find(std::begin(kDriftTicks),
                                   std::end(kDriftTicks), t + 1);
      if (slot == std::end(kDriftTicks)) continue;
      const size_t s = size_t(slot - std::begin(kDriftTicks));
      for (int k = 0; k < kCars; ++k) {
        const Body got = recorded_car(rec.car(i, t + 1, k));
        drift.car[s].push_back(difference(got, o.car(k)).pos);
      }
      const Body got = recorded_ball(rec.state(i, t + 1));
      drift.ball[s].push_back(difference(got, o.ball()).pos);
    }
  }
};

void print_worst(const char* title, const std::vector<Worst>& list,
                 const Recording& r) {
  std::printf("%s\n", title);
  for (const Worst& w : list) {
    const float* c = r.car(w.arena, w.tick, w.car);
    std::printf("  %.3g uu/s arena %d tick %d car %d %s pos %.0f %.0f %.0f "
                "up_z %.2f\n",
                w.vel, w.arena, w.tick, w.car,
                kContextNames[context_of(r, w.arena, w.tick, w.car)], c[0],
                c[1], c[2], c[11]);
  }
}

void print_drift(DriftReport& d) {
  std::printf("\nGPU against the original, both running free on the same "
              "inputs\n  seconds | car uu median/90%%/worst | ball uu "
              "median/90%%/worst\n");
  for (size_t s = 0; s < std::size(kDriftTicks); ++s) {
    if (d.car[s].empty()) continue;
    std::printf("  %6.2f  ", float(kDriftTicks[s]) / 120.f);
    for (std::vector<float>* v : {&d.car[s], &d.ball[s]}) {
      const float mid = percentile(*v, 0.5);
      const float high = percentile(*v, 0.9);
      std::printf("| %.3g/%.3g/%.4g ", mid, high,
                  *std::max_element(v->begin(), v->end()));
    }
    std::printf("\n");
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr,
                 "usage: parity_replay <mesh root> <soccar dir> <recording> "
                 "[max arenas]\n");
    return 2;
  }
  Recording rec;
  if (!read_recording(argv[3], rec)) {
    std::fprintf(stderr, "cannot read %s\n", argv[3]);
    return 1;
  }
  auto meshes = rsc::load_arena_meshes(argv[2]);
  if (!meshes) return 1;
  const rsc::ArenaGeom geom = rsc::build_arena_geom(*meshes);
  const rsc::Broadphase bp = rsc::build_broadphase(*meshes);
  const rsc::pads::PadLayout layout = rsc::pads::make_pad_layout();
  rsc::env::Shared shared;
  shared.arena = geom.view();
  shared.bp = bp.view();
  shared.layout = &layout;
  RocketSim::Init(argv[1], true);
  const int count =
      argc >= 5 ? std::min(std::atoi(argv[4]), rec.count) : rec.count;
  Comparison cmp{rec, shared, {}, {}, {}, {}, {}};
  Comparison fresh{rec, shared, {}, {}, {}, {}, {}};
  Original forgetful;
  forgetful.forget_contacts = true;
  Original stepper;
  Original runner;
  for (int i = 0; i < count; ++i) {
    cmp.every_step(stepper, i);
    cmp.free_run(runner, i);
    fresh.every_step(forgetful, i);
  }
  print_steps("GPU against the original RocketSim, every tick", cmp.gpu);
  print_worst("  largest", cmp.worst_gpu, rec);
  print_steps("Same engine on the CPU with every hidden timer copied",
              cmp.host);
  print_worst("  largest", cmp.worst_host, rec);
  print_steps("GPU against the original with its contact memory cleared "
              "before every tick",
              fresh.gpu);
  print_worst("  largest", fresh.worst_gpu, rec);
  print_drift(cmp.drift);
  return 0;
}
