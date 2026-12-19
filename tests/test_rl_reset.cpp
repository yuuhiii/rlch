#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

#include "rsc/rl_reset.h"

namespace {

using rsc::Vec3;
using rsc::car::State;
using rsc::env::Arena1v1;
using rsc::reset::DeviceResetParams;
using rsc::reset::ResetConfig;
using rsc::reset::ResetScenarioKind;
using rsc::reset::ResetScenarioParams;
using rsc::reset::RlResetContext;

constexpr uint32_t kEmptyTick = 0xFFFFFFFFu;

int failures = 0;

void expect(bool ok, const char* what) {
  if (ok) return;
  std::printf("FAIL: %s\n", what);
  ++failures;
}

bool finite_f(float v) { return (v == v) && v >= -FLT_MAX && v <= FLT_MAX; }

bool finite3(Vec3 v) { return finite_f(v.x) && finite_f(v.y) && finite_f(v.z); }

bool zero3(Vec3 v) { return v.x == 0.f && v.y == 0.f && v.z == 0.f; }

bool near(float a, float b, float tol = 1e-2f) {
  return std::fabs(a - b) <= tol;
}

bool within(float v, float lo, float hi) {
  return v >= lo - 1e-3f && v <= hi + 1e-3f;
}

Vec3 ball_pos_uu(const Arena1v1& a) { return a.ball.pos * rsc::kBtToUu; }

Vec3 ball_vel_uu(const Arena1v1& a) { return a.ball.vel * rsc::kBtToUu; }

Vec3 car_pos_uu(const State& c) { return c.pos * rsc::kBtToUu; }

Vec3 car_vel_uu(const State& c) { return c.vel * rsc::kBtToUu; }

bool flags_clear(const State& c) {
  return !c.is_on_ground && !c.has_jumped && !c.has_double_jumped() &&
         !c.has_flipped && !c.is_flipping && !c.is_jumping &&
         !c.is_boosting() && !c.is_supersonic && !c.is_auto_flipping() &&
         !c.world_contact && !c.last_jump() && !c.is_demoed;
}

bool timers_zero(const State& c) {
  return c.auto_flip_timer == 0.f && c.auto_flip_torque_scale() == 0.f &&
         c.jump_time == 0.f && c.flip_time == 0.f && c.air_time == 0.f &&
         c.air_time_since_jump == 0.f && c.time_since_boosted == 0.f &&
         c.boosting_time == 0.f && c.supersonic_time == 0.f &&
         c.handbrake_val == 0.f && c.demo_respawn_timer == 0.f &&
         c.car_contact_cooldown == 0.f;
}

bool wheels_zero(const State& c) {
  if (c.steer_angle != 0.f || c.engine_force != 0.f || c.brake != 0.f) {
    return false;
  }
  for (int32_t i = 0; i < 4; ++i) {
    const rsc::car::Wheel& w = c.wheels[i];
    if (w.lat_friction != 0.f || w.long_friction != 0.f ||
        w.extra_pushback != 0.f) {
      return false;
    }
  }
  return true;
}

bool car_common_valid(const State& c) {
  if (!finite3(c.pos) || !finite3(c.vel) || !finite3(c.ang_vel)) return false;
  if (!finite3(c.basis.c0) || !finite3(c.basis.c1) || !finite3(c.basis.c2)) {
    return false;
  }
  const Vec3 p = car_pos_uu(c);
  const Vec3 v = car_vel_uu(c);
  if (!near(p.z, 17.f)) return false;
  if (std::fabs(p.x) > 4096.f + 1e-2f || std::fabs(p.y) > 5124.25f + 1e-2f) {
    return false;
  }
  if (std::fabs(v.z) > 1e-3f) return false;
  if (!zero3(c.ang_vel)) return false;
  if (!finite_f(c.boost) || c.boost < 0.f || c.boost > 100.f) return false;
  if (!near(c.basis.c0.z, 0.f) || !near(c.basis.c1.z, 0.f) ||
      !near(c.basis.c2.x, 0.f) || !near(c.basis.c2.y, 0.f) ||
      !near(c.basis.c2.z, 1.f)) {
    return false;
  }
  if (!near(dot(c.basis.c0, c.basis.c0), 1.f) ||
      !near(dot(c.basis.c1, c.basis.c1), 1.f) ||
      !near(dot(c.basis.c0, c.basis.c1), 0.f)) {
    return false;
  }
  if (!zero3(c.world_normal) || !zero3(c.flip_rel_torque)) return false;
  if (c.last_extra_tick != kEmptyTick || c.car_contact_id != kEmptyTick) {
    return false;
  }
  return flags_clear(c) && timers_zero(c) && wheels_zero(c);
}

bool arena_common_valid(const Arena1v1& a) {
  if (!finite3(a.ball.pos) || !finite3(a.ball.vel)) return false;
  if (!zero3(a.ball.ang_vel)) return false;
  const Vec3 bp = ball_pos_uu(a);
  if (!within(bp.z, 92.f, 1601.f)) return false;
  if (std::fabs(bp.x) > 4096.f + 1e-2f || std::fabs(bp.y) > 5124.25f + 1e-2f) {
    return false;
  }
  if (a.tick != 2u || a.rng_state == 0u || a.goal != 0) return false;
  for (int32_t k = 0; k < 2; ++k) {
    if (a.touch[k] != 0 || a.bump[k] != 0 || a.demo[k] != 0 ||
        a.pickup[k] != 0) {
      return false;
    }
    if (!car_common_valid(a.cars[k])) return false;
  }
  for (int32_t i = 0; i < rsc::pads::kNumPads; ++i) {
    if (a.pads.cooldown[i] != 0.f || a.pads.prev_locked[i] != 0) return false;
  }
  return true;
}

bool faces_ball(const State& c, Vec3 bp) {
  const Vec3 cp = car_pos_uu(c);
  const float dx = bp.x - cp.x;
  const float dy = bp.y - cp.y;
  const float len = std::sqrt(dx * dx + dy * dy);
  if (len < 1e-3f) return false;
  const float dot_fwd = c.basis.c0.x * dx + c.basis.c0.y * dy;
  return dot_fwd / len > 0.999f;
}

bool kickoff_valid(const Arena1v1& a) {
  const float kx[5] = {-2048.f, 2048.f, -256.f, 256.f, 0.f};
  const float ky[5] = {-2560.f, -2560.f, -3840.f, -3840.f, -4608.f};
  const Vec3 bp = ball_pos_uu(a);
  if (!near(bp.x, 0.f) || !near(bp.y, 0.f) || !near(bp.z, 92.75f)) {
    return false;
  }
  if (!zero3(a.ball.vel) || !zero3(a.ball.ang_vel)) return false;
  const Vec3 blue = car_pos_uu(a.cars[0]);
  const Vec3 orange = car_pos_uu(a.cars[1]);
  int32_t slot = -1;
  for (int32_t s = 0; s < 5; ++s) {
    if (near(blue.x, kx[s]) && near(blue.y, ky[s]) && near(blue.z, 17.f)) {
      slot = s;
    }
  }
  if (slot < 0) return false;
  if (!near(orange.x, -kx[slot]) || !near(orange.y, -ky[slot]) ||
      !near(orange.z, 17.f)) {
    return false;
  }
  for (int32_t k = 0; k < 2; ++k) {
    if (!near(a.cars[k].boost, 100.f / 3.f)) return false;
    if (!zero3(car_vel_uu(a.cars[k]))) return false;
  }
  return true;
}

bool aerial_car_valid(const State& c, Vec3 bp, int32_t k) {
  const Vec3 cp = car_pos_uu(c);
  const Vec3 cv = car_vel_uu(c);
  if (!within(c.boost, 60.f, 100.f)) return false;
  if (!within(cp.x, -3500.f, 3500.f) || !within(cp.y, -4500.f, 4500.f)) {
    return false;
  }
  if (!within(cp.x - bp.x, -900.f, 900.f)) return false;
  const float dy = k == 0 ? bp.y - cp.y : cp.y - bp.y;
  if (!within(dy, 700.f, 1800.f)) return false;
  const float speed = std::sqrt(cv.x * cv.x + cv.y * cv.y);
  if (!near(speed, 600.f, 0.1f)) return false;
  return faces_ball(c, bp);
}

bool aerial_valid(const Arena1v1& a) {
  const Vec3 bp = ball_pos_uu(a);
  const Vec3 bv = ball_vel_uu(a);
  if (!within(bp.z, 550.f, 1500.f)) return false;
  if (std::fabs(bp.x) > 2600.f) {
    if (!near(std::fabs(bp.x), 3750.f)) return false;
    if (!within(bp.y, -2000.f, 2000.f)) return false;
    if (!within(bp.z, 550.f, 1100.f)) return false;
    const float side = bp.x >= 0.f ? 1.f : -1.f;
    if (!within(-side * bv.x, 200.f, 700.f)) return false;
    if (!within(bv.y, -500.f, 500.f)) return false;
    if (!within(bv.z, 250.f, 650.f)) return false;
  } else {
    if (!within(bp.x, -2500.f, 2500.f)) return false;
    if (!within(bp.y, -2500.f, 2500.f)) return false;
    if (!within(bv.x, -600.f, 600.f)) return false;
    if (!within(bv.y, -600.f, 600.f)) return false;
    if (!within(bv.z, 100.f, 550.f)) return false;
  }
  return aerial_car_valid(a.cars[0], bp, 0) &&
         aerial_car_valid(a.cars[1], bp, 1);
}

bool backboard_def_valid(const State& c, Vec3 bp, float dir) {
  const Vec3 cp = car_pos_uu(c);
  if (!within(c.boost, 45.f, 100.f)) return false;
  if (!within(cp.x, -1200.f, 1200.f)) return false;
  if (!within(dir * cp.y, 4200.f, 4900.f)) return false;
  if (!zero3(car_vel_uu(c))) return false;
  return faces_ball(c, bp);
}

bool backboard_atk_valid(const State& c, Vec3 bp, float dir) {
  const Vec3 cp = car_pos_uu(c);
  const Vec3 cv = car_vel_uu(c);
  if (!within(c.boost, 50.f, 100.f)) return false;
  if (!within(cp.x, -3200.f, 3200.f)) return false;
  if (!within(cp.x - bp.x, -700.f, 700.f)) return false;
  if (!within(dir * (bp.y - cp.y), 800.f, 1600.f)) return false;
  const float speed = std::sqrt(cv.x * cv.x + cv.y * cv.y);
  if (!near(speed, 800.f, 0.1f)) return false;
  return faces_ball(c, bp);
}

bool backboard_valid(const Arena1v1& a) {
  const Vec3 bp = ball_pos_uu(a);
  const Vec3 bv = ball_vel_uu(a);
  if (std::fabs(bp.x) > 1500.f + 1e-2f) return false;
  if (!within(bp.z, 700.f, 1550.f)) return false;
  if (!within(bv.x, -400.f, 400.f)) return false;
  if (!within(bv.z, -150.f, 450.f)) return false;
  if (!within(std::fabs(bv.y), 800.f, 1500.f)) return false;
  if (std::fabs(bp.y) > 3600.f + 1e-2f) return false;
  const float dir = bv.y > 0.f ? 1.f : -1.f;
  if (bp.y * dir < 0.f) return false;
  if (!within(dir * bp.y, 2200.f, 3600.f)) return false;
  if (dir * bv.y < 0.f) return false;
  const int32_t def_idx = dir > 0.f ? 1 : 0;
  const int32_t atk_idx = 1 - def_idx;
  return backboard_def_valid(a.cars[def_idx], bp, dir) &&
         backboard_atk_valid(a.cars[atk_idx], bp, dir);
}

bool slow_carrier_valid(const State& c, Vec3 bp, Vec3 bv, float dir) {
  const Vec3 cp = car_pos_uu(c);
  const Vec3 cv = car_vel_uu(c);
  if (!within(c.boost, 30.f, 90.f)) return false;
  if (!within(cp.x - bp.x, -120.f, 120.f)) return false;
  if (!within(dir * (bp.y - cp.y), 140.f, 260.f)) return false;
  if (!near(cv.x, bv.x, 0.05f) || !near(cv.y, bv.y, 0.05f)) return false;
  if (!near(cv.z, 0.f, 1e-3f)) return false;
  return faces_ball(c, bp);
}

bool slow_def_valid(const State& c, Vec3 bp, float dir) {
  const Vec3 cp = car_pos_uu(c);
  if (!within(c.boost, 30.f, 90.f)) return false;
  if (cp.x < -3200.f - 1e-2f || cp.x > 3200.f + 1e-2f) return false;
  if (cp.y < -4600.f - 1e-2f || cp.y > 4600.f + 1e-2f) return false;
  if (!within(cp.x - bp.x, -500.f, 500.f)) return false;
  if (!within(dir * (cp.y - bp.y), 900.f, 2000.f)) return false;
  if (!zero3(car_vel_uu(c))) return false;
  return faces_ball(c, bp);
}

bool slow_valid(const Arena1v1& a) {
  const Vec3 bp = ball_pos_uu(a);
  const Vec3 bv = ball_vel_uu(a);
  if (!within(bp.x, -1800.f, 1800.f)) return false;
  if (!within(bp.y, -2000.f, 2000.f)) return false;
  if (!near(bp.z, 93.f)) return false;
  if (!within(bv.x, -120.f, 120.f)) return false;
  if (!within(std::fabs(bv.y), 50.f, 320.f)) return false;
  if (!near(bv.z, 0.f, 1e-3f)) return false;
  if (std::fabs(bv.y) < 1.f) return false;
  const float dir = bv.y > 0.f ? 1.f : -1.f;
  const int32_t carrier = dir > 0.f ? 0 : 1;
  const int32_t defender = 1 - carrier;
  return slow_carrier_valid(a.cars[carrier], bp, bv, dir) &&
         slow_def_valid(a.cars[defender], bp, dir);
}

bool corner_ball_valid(const Arena1v1& a) {
  const Vec3 bp = ball_pos_uu(a);
  const Vec3 bv = ball_vel_uu(a);
  if (!within(bp.z, 93.f, 550.f)) return false;
  if (std::fabs(bp.x) > 2500.f) {
    if (!within(std::fabs(bp.x), 2800.f, 3850.f)) return false;
    if (!within(std::fabs(bp.y), 3400.f, 4800.f)) return false;
    const float sx = bp.x >= 0.f ? 1.f : -1.f;
    const float sy = bp.y >= 0.f ? 1.f : -1.f;
    if (!within(-sx * bv.x, 50.f, 450.f)) return false;
    if (!within(-sy * bv.y, 50.f, 450.f)) return false;
    if (!within(bv.z, 0.f, 300.f)) return false;
    return true;
  }
  if (!within(std::fabs(bp.x), 0.f, 2200.f)) return false;
  if (!within(std::fabs(bp.y), 0.f, 2600.f)) return false;
  if (!within(bp.z, 260.f, 520.f)) return false;
  if (!within(bv.x, -150.f, 150.f)) return false;
  if (!within(bv.y, -150.f, 150.f)) return false;
  return within(bv.z, -120.f, 180.f);
}

bool corner_car_valid(const State& c, Vec3 bp, float dir) {
  const Vec3 cp = car_pos_uu(c);
  const Vec3 cv = car_vel_uu(c);
  if (!within(c.boost, 10.f, 80.f)) return false;
  if (std::fabs(cp.x) > 3700.f + 1e-2f || std::fabs(cp.y) > 4700.f + 1e-2f) {
    return false;
  }
  if (std::fabs(cp.x) < 3699.5f && !within(cp.x - bp.x, -600.f, 600.f)) {
    return false;
  }
  if (std::fabs(cp.y) < 4699.5f &&
      !within(dir * (cp.y - bp.y), 300.f, 1100.f)) {
    return false;
  }
  if (!within(cv.x, -500.f, 500.f)) return false;
  if (!within(cv.y, -500.f, 500.f)) return false;
  const float speed = std::sqrt(cv.x * cv.x + cv.y * cv.y);
  if (speed < 100.f - 0.1f || speed > 707.11f + 0.1f) return false;
  return faces_ball(c, bp);
}

bool corner_valid(const Arena1v1& a) {
  if (!corner_ball_valid(a)) return false;
  const Vec3 bp = ball_pos_uu(a);
  return corner_car_valid(a.cars[0], bp, -1.f) &&
         corner_car_valid(a.cars[1], bp, 1.f);
}

bool roof_ball_valid(const Arena1v1& a) {
  const Vec3 bp = ball_pos_uu(a);
  const Vec3 bv = ball_vel_uu(a);
  if (!within(bp.x, -2200.f, 2200.f)) return false;
  if (!within(bp.y, -2600.f, 2600.f)) return false;
  if (!within(bp.z, 260.f, 520.f)) return false;
  if (!within(bv.x, -150.f, 150.f)) return false;
  if (!within(bv.y, -150.f, 150.f)) return false;
  return within(bv.z, -120.f, 180.f);
}

bool roof_valid(const Arena1v1& a) {
  if (!roof_ball_valid(a)) return false;
  const Vec3 bp = ball_pos_uu(a);
  return corner_car_valid(a.cars[0], bp, -1.f) &&
         corner_car_valid(a.cars[1], bp, 1.f);
}

bool scenario_valid(ResetScenarioKind kind, const Arena1v1& a) {
  if (!arena_common_valid(a)) return false;
  switch (kind) {
    case ResetScenarioKind::Kickoff:
      return kickoff_valid(a);
    case ResetScenarioKind::AerialLift:
      return aerial_valid(a);
    case ResetScenarioKind::BackboardAttack:
      return backboard_valid(a);
    case ResetScenarioKind::SlowBall:
      return slow_valid(a);
    case ResetScenarioKind::AwkwardCorner:
      return corner_valid(a);
    case ResetScenarioKind::RoofBall:
      return roof_valid(a);
    default:
      return false;
  }
}

constexpr int32_t kKindCount = 6;

const ResetScenarioKind kAllKinds[kKindCount] = {
    ResetScenarioKind::Kickoff, ResetScenarioKind::AerialLift,
    ResetScenarioKind::BackboardAttack, ResetScenarioKind::SlowBall,
    ResetScenarioKind::AwkwardCorner, ResetScenarioKind::RoofBall};

int32_t kind_slot(const ResetConfig& cfg, ResetScenarioKind kind) {
  for (int32_t i = 0; i < cfg.num_scenarios; ++i) {
    if (cfg.scenarios[i].kind == kind) return i;
  }
  return -1;
}

DeviceResetParams one_hot(const ResetConfig& cfg, ResetScenarioKind kind) {
  DeviceResetParams p = rsc::reset::make_device_reset_params(cfg);
  p.kickoff_weight = 0.f;
  for (int32_t i = 0; i < rsc::reset::kMaxResetScenarios; ++i) p.weights[i] = 0.f;
  if (kind == ResetScenarioKind::Kickoff) {
    p.kickoff_weight = 1.f;
  } else {
    const int32_t slot = kind_slot(cfg, kind);
    if (slot >= 0) p.weights[slot] = 1.f;
  }
  return p;
}

void dirty_car(State& c) {
  c.pos = {1.f, 2.f, 3.f};
  c.vel = {4.f, 5.f, 6.f};
  c.ang_vel = {7.f, 8.f, 9.f};
  c.basis = {{2.f, 3.f, 4.f}, {5.f, 6.f, 7.f}, {8.f, 9.f, 10.f}};
  c.is_on_ground = true;
  c.has_jumped = true;
  c.set_double_jumped(true);
  c.has_flipped = true;
  c.is_flipping = true;
  c.is_jumping = true;
  c.set_boosting(true);
  c.is_supersonic = true;
  c.set_auto_flip(1);
  c.world_contact = true;
  c.world_normal = {1.f, 1.f, 1.f};
  c.auto_flip_timer = 1.f;
  c.set_last_jump(true);
  c.flip_rel_torque = {1.f, 2.f, 3.f};
  c.jump_time = 1.f;
  c.flip_time = 1.f;
  c.air_time = 1.f;
  c.air_time_since_jump = 1.f;
  c.boost = 7.f;
  c.time_since_boosted = 1.f;
  c.boosting_time = 1.f;
  c.supersonic_time = 1.f;
  c.handbrake_val = 1.f;
  c.last_extra_tick = 5u;
  c.is_demoed = true;
  c.demo_respawn_timer = 2.f;
  c.car_contact_id = 7;
  c.car_contact_cooldown = 3.f;
  c.steer_angle = 1.f;
  c.engine_force = 2.f;
  c.brake = 3.f;
  for (int32_t i = 0; i < 4; ++i) c.wheels[i] = {4.f, 5.f, 6.f};
}

void dirty_arena(Arena1v1& a) {
  a.ball.pos = {1.f, 2.f, 3.f};
  a.ball.vel = {4.f, 5.f, 6.f};
  a.ball.ang_vel = {7.f, 8.f, 9.f};
  for (int32_t k = 0; k < 2; ++k) dirty_car(a.cars[k]);
  for (int32_t i = 0; i < rsc::pads::kNumPads; ++i) {
    a.pads.cooldown[i] = static_cast<float>(i + 1);
    a.pads.prev_locked[i] = static_cast<uint8_t>(i + 1);
  }
  a.tick = 999u;
  a.rng_state = 0xDEADBEEFu;
  a.goal = 1;
  for (int32_t k = 0; k < 2; ++k) {
    a.touch[k] = 2;
    a.bump[k] = 3;
    a.demo[k] = 4;
    a.pickup[k] = 5;
  }
}

void test_force_kickoff_matches_reference() {
  const ResetConfig cfg = rsc::reset::make_reset_config();
  const DeviceResetParams base = rsc::reset::make_device_reset_params(cfg);
  const float kx[5] = {-2048.f, 2048.f, -256.f, 256.f, 0.f};
  const float ky[5] = {-2560.f, -2560.f, -3840.f, -3840.f, -4608.f};
  bool seen[5] = {false, false, false, false, false};
  bool ok = true;
  for (uint32_t seed = 0; seed <= 250; ++seed) {
    Arena1v1 got;
    const ResetScenarioKind kind =
        rsc::reset::reset_arena(got, cfg, base, seed, true);
    Arena1v1 ref;
    rsc::env::reset_1v1_kickoff(ref, seed);
    if (kind != ResetScenarioKind::Kickoff) ok = false;
    if (std::memcmp(&got, &ref, sizeof(Arena1v1)) != 0) ok = false;
    if (!scenario_valid(ResetScenarioKind::Kickoff, got)) ok = false;
    uint32_t state = seed != 0u ? seed : 1u;
    const int32_t slot = static_cast<int32_t>(rsc::env::xorshift32(state) % 5u);
    seen[slot] = true;
    const Vec3 blue = car_pos_uu(got.cars[0]);
    const Vec3 orange = car_pos_uu(got.cars[1]);
    if (!near(blue.x, kx[slot]) || !near(blue.y, ky[slot])) ok = false;
    if (!near(orange.x, -kx[slot]) || !near(orange.y, -ky[slot])) ok = false;
  }
  for (int32_t s = 0; s < 5; ++s) {
    if (!seen[s]) ok = false;
  }
  expect(ok, "force kickoff matches reset_1v1_kickoff and known slots");
}

void test_selected_kickoff_matches_reference() {
  const ResetConfig cfg = rsc::reset::make_reset_config();
  const DeviceResetParams p = one_hot(cfg, ResetScenarioKind::Kickoff);
  const uint32_t seeds[6] = {0u, 1u, 2u, 17u, 12345u, 0xFFFFFFFFu};
  bool ok = true;
  for (int32_t i = 0; i < 6; ++i) {
    Arena1v1 got;
    const ResetScenarioKind kind = rsc::reset::reset_arena(got, cfg, p, seeds[i]);
    uint32_t state = seeds[i] != 0u ? seeds[i] : 1u;
    (void)rsc::reset::reset_uniform01(state);
    Arena1v1 ref;
    rsc::env::reset_1v1_kickoff(ref, state);
    if (kind != ResetScenarioKind::Kickoff) ok = false;
    if (std::memcmp(&got, &ref, sizeof(Arena1v1)) != 0) ok = false;
    if (!kickoff_valid(got)) ok = false;
  }
  expect(ok, "chosen kickoff matches reference from advanced rng state");
}

void test_determinism_and_seed_variation() {
  const ResetConfig cfg = rsc::reset::make_reset_config();
  bool same_ok = true;
  bool varied_ok = true;
  for (int32_t ki = 0; ki < kKindCount; ++ki) {
    const ResetScenarioKind kind = kAllKinds[ki];
    const DeviceResetParams p = one_hot(cfg, kind);
    Arena1v1 first;
    rsc::reset::reset_arena(first, cfg, p, 0x12345678u);
    for (int32_t t = 0; t < 24; ++t) {
      Arena1v1 again;
      dirty_arena(again);
      const ResetScenarioKind got =
          rsc::reset::reset_arena(again, cfg, p, 0x12345678u);
      if (got != kind) same_ok = false;
      if (std::memcmp(&first, &again, sizeof(Arena1v1)) != 0) same_ok = false;
    }
    bool varied = false;
    for (uint32_t seed = 1; seed <= 24; ++seed) {
      Arena1v1 other;
      rsc::reset::reset_arena(other, cfg, p, seed);
      if (std::memcmp(&first, &other, sizeof(Arena1v1)) != 0) varied = true;
    }
    if (!varied) varied_ok = false;
  }
  expect(same_ok, "same seed resets are bitwise identical from clean or dirty");
  expect(varied_ok, "different seeds vary for every scenario");
}

void test_all_scenarios_valid_over_draws() {
  const ResetConfig cfg = rsc::reset::make_reset_config();
  bool ok = true;
  for (int32_t ki = 0; ki < kKindCount; ++ki) {
    const ResetScenarioKind kind = kAllKinds[ki];
    const DeviceResetParams p = one_hot(cfg, kind);
    for (uint32_t seed = 1; seed <= 4000; ++seed) {
      Arena1v1 a;
      const ResetScenarioKind got = rsc::reset::reset_arena(a, cfg, p, seed);
      if (got != kind || !scenario_valid(kind, a)) {
        ok = false;
        break;
      }
    }
  }
  expect(ok, "all generic scenarios valid over thousands of draws");
}

void test_zero_weights_disable_and_fallback() {
  const ResetConfig cfg = rsc::reset::make_reset_config();
  bool ok = true;
  for (int32_t ki = 0; ki < kKindCount; ++ki) {
    const ResetScenarioKind kind = kAllKinds[ki];
    const DeviceResetParams p = one_hot(cfg, kind);
    for (uint32_t seed = 1; seed <= 200; ++seed) {
      Arena1v1 a;
      if (rsc::reset::reset_arena(a, cfg, p, seed) != kind) ok = false;
    }
  }
  expect(ok, "one-hot weights always select their scenario");
  DeviceResetParams zero = rsc::reset::make_device_reset_params(cfg);
  zero.kickoff_weight = 0.f;
  for (int32_t i = 0; i < rsc::reset::kMaxResetScenarios; ++i)
    zero.weights[i] = 0.f;
  bool fallback_ok = true;
  for (uint32_t seed = 1; seed <= 40; ++seed) {
    Arena1v1 a;
    const ResetScenarioKind got = rsc::reset::reset_arena(a, cfg, zero, seed);
    Arena1v1 ref;
    rsc::env::reset_1v1_kickoff(ref, seed);
    if (got != ResetScenarioKind::Kickoff) fallback_ok = false;
    if (std::memcmp(&a, &ref, sizeof(Arena1v1)) != 0) fallback_ok = false;
  }
  expect(fallback_ok, "all-zero weights fall back to deterministic kickoff");
  DeviceResetParams mixed = rsc::reset::make_device_reset_params(cfg);
  mixed.kickoff_weight = 0.f;
  for (int32_t i = 0; i < rsc::reset::kMaxResetScenarios; ++i)
    mixed.weights[i] = 0.f;
  mixed.weights[kind_slot(cfg, ResetScenarioKind::SlowBall)] = 0.f;
  mixed.weights[kind_slot(cfg, ResetScenarioKind::AerialLift)] = 0.f;
  mixed.weights[kind_slot(cfg, ResetScenarioKind::BackboardAttack)] = 1.f;
  bool disabled_ok = true;
  for (uint32_t seed = 1; seed <= 500; ++seed) {
    Arena1v1 a;
    const ResetScenarioKind got = rsc::reset::reset_arena(a, cfg, mixed, seed);
    if (got != ResetScenarioKind::BackboardAttack) disabled_ok = false;
  }
  expect(disabled_ok, "zeroed scenario weights are never selected");
}

void test_mutable_weight_frequencies() {
  const ResetConfig cfg = rsc::reset::make_reset_config();
  DeviceResetParams p = rsc::reset::make_device_reset_params(cfg);
  const int32_t n = 30000;
  auto count = [&](uint32_t seed, int32_t out[kKindCount]) {
    for (int32_t i = 0; i < kKindCount; ++i) out[i] = 0;
    uint32_t state = seed;
    for (int32_t i = 0; i < n; ++i) {
      const ResetScenarioKind k = rsc::reset::select_reset_scenario(state, cfg, p);
      ++out[static_cast<int32_t>(k)];
    }
  };
  for (int32_t i = 0; i < rsc::reset::kMaxResetScenarios; ++i) p.weights[i] = 0.f;
  p.kickoff_weight = 0.7f;
  p.weights[kind_slot(cfg, ResetScenarioKind::AerialLift)] = 0.3f;
  int32_t c1[kKindCount];
  count(0xC0FFEEu, c1);
  const double k1 = static_cast<double>(c1[0]) / n;
  const double a1 = static_cast<double>(c1[1]) / n;
  expect(std::fabs(k1 - 0.7) < 0.015, "0.7 kickoff weight frequency");
  expect(std::fabs(a1 - 0.3) < 0.015, "0.3 aerial weight frequency");
  expect(c1[2] + c1[3] + c1[4] + c1[5] == 0, "zero-weight kinds absent");
  p.kickoff_weight = 0.2f;
  p.weights[kind_slot(cfg, ResetScenarioKind::AerialLift)] = 0.8f;
  int32_t c2[kKindCount];
  count(0xC0FFEEu, c2);
  const double k2 = static_cast<double>(c2[0]) / n;
  const double a2 = static_cast<double>(c2[1]) / n;
  expect(std::fabs(k2 - 0.2) < 0.015, "mutated kickoff weight frequency");
  expect(std::fabs(a2 - 0.8) < 0.015, "mutated aerial weight frequency");
  p.kickoff_weight = 3.f;
  p.weights[kind_slot(cfg, ResetScenarioKind::AerialLift)] = 1.f;
  int32_t c3[kKindCount];
  count(0x1234u, c3);
  const double k3 = static_cast<double>(c3[0]) / n;
  const double a3 = static_cast<double>(c3[1]) / n;
  expect(std::fabs(k3 - 0.75) < 0.015,
         "unnormalized weights normalize to 0.75");
  expect(std::fabs(a3 - 0.25) < 0.015,
         "unnormalized weights normalize to 0.25");
}

void test_roof_ball_defaults_and_frequency() {
  const ResetConfig cfg = rsc::reset::make_reset_config();
  expect(cfg.num_scenarios == 6,
         "default reset config exposes six scenario slots");
  const ResetScenarioParams& roof = cfg.scenarios[5];
  expect(roof.kind == ResetScenarioKind::RoofBall &&
             near(roof.weight, 0.f),
         "roof ball is sixth slot with default zero weight");
  const bool ranges_ok =
      near(roof.ball_pos_x.lo, -2200.f) &&
      near(roof.ball_pos_x.hi, 2200.f) &&
      near(roof.ball_pos_y.lo, -2600.f) &&
      near(roof.ball_pos_y.hi, 2600.f) &&
      near(roof.ball_pos_z.lo, 260.f) && near(roof.ball_pos_z.hi, 520.f) &&
      near(roof.ball_vel_x.lo, -150.f) &&
      near(roof.ball_vel_x.hi, 150.f) &&
      near(roof.ball_vel_y.lo, -150.f) &&
      near(roof.ball_vel_y.hi, 150.f) &&
      near(roof.ball_vel_z.lo, -120.f) &&
      near(roof.ball_vel_z.hi, 180.f) &&
      near(roof.car_offset_x.lo, -600.f) &&
      near(roof.car_offset_x.hi, 600.f) &&
      near(roof.car_offset_y.lo, 300.f) &&
      near(roof.car_offset_y.hi, 1100.f) &&
      near(roof.car_speed.lo, 100.f) &&
      near(roof.car_speed.hi, 500.f) &&
      near(roof.car_boost.lo, 10.f) && near(roof.car_boost.hi, 80.f);
  expect(ranges_ok, "roof ball defaults match the reference branch ranges");
  const DeviceResetParams p = rsc::reset::make_device_reset_params(cfg);
  expect(p.scenarios[5].kind == ResetScenarioKind::RoofBall &&
             near(p.weights[5], 0.f),
         "roof ball parameter and mutable weight slot exposed");
  uint32_t state = 0x51A7E5u;
  int32_t counts[kKindCount] = {};
  const int32_t n = 30000;
  for (int32_t i = 0; i < n; ++i) {
    const ResetScenarioKind kind =
        rsc::reset::select_reset_scenario(state, cfg, p);
    ++counts[static_cast<int32_t>(kind)];
  }
  expect(counts[5] == 0, "zero-weight roof slot is never selected by default");
  const double want[5] = {0.25, 0.25, 0.20, 0.15, 0.15};
  for (int32_t k = 0; k < 5; ++k) {
    const double freq = static_cast<double>(counts[k]) / n;
    expect(std::fabs(freq - want[k]) < 0.015,
           "default reset kind frequency unchanged");
  }
  DeviceResetParams mix = p;
  for (int32_t i = 0; i < rsc::reset::kMaxResetScenarios; ++i) {
    mix.weights[i] = 0.f;
  }
  mix.kickoff_weight = 0.f;
  const int32_t corner_slot = kind_slot(cfg, ResetScenarioKind::AwkwardCorner);
  mix.weights[corner_slot] = 0.3f;
  mix.weights[5] = 0.7f;
  uint32_t state_a = 0xC0FFEEu;
  int32_t roof_count = 0;
  int32_t corner_count = 0;
  for (int32_t i = 0; i < n; ++i) {
    const ResetScenarioKind kind =
        rsc::reset::select_reset_scenario(state_a, cfg, mix);
    if (kind == ResetScenarioKind::RoofBall) ++roof_count;
    if (kind == ResetScenarioKind::AwkwardCorner) ++corner_count;
  }
  expect(std::fabs(static_cast<double>(roof_count) / n - 0.7) < 0.015,
         "roof ball mutable weight frequency 0.7");
  expect(std::fabs(static_cast<double>(corner_count) / n - 0.3) < 0.015,
         "corner weight frequency 0.3 beside roof ball");
  mix.weights[corner_slot] = 0.8f;
  mix.weights[5] = 0.2f;
  uint32_t state_b = 0xC0FFEEu;
  roof_count = 0;
  corner_count = 0;
  for (int32_t i = 0; i < n; ++i) {
    const ResetScenarioKind kind =
        rsc::reset::select_reset_scenario(state_b, cfg, mix);
    if (kind == ResetScenarioKind::RoofBall) ++roof_count;
    if (kind == ResetScenarioKind::AwkwardCorner) ++corner_count;
  }
  expect(std::fabs(static_cast<double>(roof_count) / n - 0.2) < 0.015,
         "mutated roof ball weight frequency 0.2");
  expect(std::fabs(static_cast<double>(corner_count) / n - 0.8) < 0.015,
         "mutated corner weight frequency 0.8");
}

void test_roof_ball_range_coverage() {
  const ResetConfig cfg = rsc::reset::make_reset_config();
  const DeviceResetParams p = one_hot(cfg, ResetScenarioKind::RoofBall);
  float min_bx = FLT_MAX, max_bx = -FLT_MAX;
  float min_by = FLT_MAX, max_by = -FLT_MAX;
  float min_bz = FLT_MAX, max_bz = -FLT_MAX;
  float min_vx = FLT_MAX, max_vx = -FLT_MAX;
  float min_vy = FLT_MAX, max_vy = -FLT_MAX;
  float min_vz = FLT_MAX, max_vz = -FLT_MAX;
  float min_boost = FLT_MAX, max_boost = -FLT_MAX;
  bool ok = true;
  for (uint32_t seed = 1; seed <= 4000; ++seed) {
    Arena1v1 a;
    const ResetScenarioKind kind =
        rsc::reset::reset_arena(a, cfg, p, seed);
    if (kind != ResetScenarioKind::RoofBall || !roof_valid(a)) {
      ok = false;
      break;
    }
    const Vec3 bp = ball_pos_uu(a);
    const Vec3 bv = ball_vel_uu(a);
    min_bx = std::min(min_bx, bp.x);
    max_bx = std::max(max_bx, bp.x);
    min_by = std::min(min_by, bp.y);
    max_by = std::max(max_by, bp.y);
    min_bz = std::min(min_bz, bp.z);
    max_bz = std::max(max_bz, bp.z);
    min_vx = std::min(min_vx, bv.x);
    max_vx = std::max(max_vx, bv.x);
    min_vy = std::min(min_vy, bv.y);
    max_vy = std::max(max_vy, bv.y);
    min_vz = std::min(min_vz, bv.z);
    max_vz = std::max(max_vz, bv.z);
    min_boost = std::min(min_boost, a.cars[0].boost);
    max_boost = std::max(max_boost, a.cars[0].boost);
  }
  expect(ok, "roof ball one-hot states stay in reference ranges");
  expect(min_bx < -2100.f && max_bx > 2100.f &&
             min_by < -2450.f && max_by > 2450.f &&
             min_bz < 280.f && max_bz > 500.f,
         "roof ball positions cover reference extents");
  expect(min_vx < -140.f && max_vx > 140.f &&
             min_vy < -140.f && max_vy > 140.f &&
             min_vz < -108.f && max_vz > 168.f,
         "roof ball velocities cover reference extents");
  expect(min_boost < 13.f && max_boost > 77.f,
         "roof ball car boost covers reference extents");
}

void test_corner_defaults_unchanged() {
  const ResetConfig cfg = rsc::reset::make_reset_config();
  const ResetScenarioParams& corner = cfg.scenarios[4];
  expect(corner.kind == ResetScenarioKind::AwkwardCorner &&
             near(corner.mode_probability, 0.65f) &&
             near(corner.sign_probability, 0.5f) &&
             near(corner.aux_sign_probability, 0.5f),
         "corner default probabilities remain unchanged");
  const DeviceResetParams p = one_hot(cfg, ResetScenarioKind::AwkwardCorner);
  int32_t corner_modes = 0;
  const int32_t n = 8000;
  for (uint32_t seed = 1; seed <= static_cast<uint32_t>(n); ++seed) {
    Arena1v1 a;
    if (rsc::reset::reset_arena(a, cfg, p, seed) !=
        ResetScenarioKind::AwkwardCorner) {
      expect(false, "corner one-hot selection remains AwkwardCorner");
      return;
    }
    const Vec3 bp = ball_pos_uu(a);
    if (std::fabs(bp.x) > 2500.f) ++corner_modes;
  }
  const double freq = static_cast<double>(corner_modes) / n;
  expect(std::fabs(freq - 0.65) < 0.025,
         "corner default 0.65 corner-mode frequency unchanged");
}

void test_history_context_reset() {
  const ResetConfig cfg = rsc::reset::make_reset_config();
  const DeviceResetParams p = one_hot(cfg, ResetScenarioKind::AerialLift);
  Arena1v1 a;
  RlResetContext ctx;
  for (int32_t k = 0; k < 2; ++k) {
    ctx.prev_boost[k] = -7.f;
    ctx.prev_flip[k] = 9.f;
  }
  ctx.steps_since_touch = 123;
  ctx.episode_steps = 456;
  for (int32_t i = 0; i < 2 * rsc::env::kControlWidth; ++i) {
    ctx.prev_actions[i] = 5.f;
  }
  const ResetScenarioKind kind = rsc::reset::reset_arena(a, cfg, p, ctx, 777u);
  expect(kind == ResetScenarioKind::AerialLift,
         "context overload returns kind");
  bool history_ok = true;
  for (int32_t k = 0; k < 2; ++k) {
    if (ctx.prev_boost[k] != a.cars[k].boost) history_ok = false;
    if (ctx.prev_flip[k] != 0.f) history_ok = false;
  }
  if (ctx.steps_since_touch != 0 || ctx.episode_steps != 0) history_ok = false;
  for (int32_t i = 0; i < 2 * rsc::env::kControlWidth; ++i) {
    if (ctx.prev_actions[i] != 0.f) history_ok = false;
  }
  expect(history_ok, "history initialized from post-reset arena");
  a.cars[0].boost = 12.5f;
  a.cars[1].boost = 50.f;
  a.cars[0].is_flipping = true;
  a.cars[1].is_flipping = false;
  ctx.episode_steps = 11;
  ctx.steps_since_touch = 22;
  ctx.prev_actions[3] = 4.f;
  rsc::reset::reset_rl_context(ctx, a);
  expect(ctx.prev_boost[0] == 12.5f && ctx.prev_boost[1] == 50.f,
         "history tracks post-reset boost");
  expect(ctx.prev_flip[0] == 1.f && ctx.prev_flip[1] == 0.f,
         "history tracks post-reset flip flag");
  expect(ctx.steps_since_touch == 0 && ctx.episode_steps == 0 &&
             ctx.prev_actions[3] == 0.f,
         "history clears counters and actions");
  const RlResetContext made = rsc::reset::make_rl_reset_context(a);
  expect(made.prev_boost[0] == 12.5f && made.prev_boost[1] == 50.f &&
             made.prev_flip[0] == 1.f && made.prev_flip[1] == 0.f,
         "make_rl_reset_context matches in-place helper");
  RlResetContext cleared = ctx;
  rsc::reset::reset_rl_context(cleared);
  expect(cleared.prev_boost[0] == 0.f && cleared.prev_flip[0] == 0.f &&
             cleared.prev_actions[0] == 0.f,
         "standalone context reset clears all fields");
}

void test_dirty_arena_clears_pads_and_events() {
  const ResetConfig cfg = rsc::reset::make_reset_config();
  bool ok = true;
  for (int32_t ki = 0; ki < kKindCount; ++ki) {
    const ResetScenarioKind kind = kAllKinds[ki];
    const DeviceResetParams p = one_hot(cfg, kind);
    for (uint32_t seed = 1; seed <= 12; ++seed) {
      Arena1v1 dirty;
      dirty_arena(dirty);
      const ResetScenarioKind got = rsc::reset::reset_arena(dirty, cfg, p, seed);
      Arena1v1 clean;
      rsc::reset::reset_arena(clean, cfg, p, seed);
      if (got != kind) ok = false;
      if (std::memcmp(&dirty, &clean, sizeof(Arena1v1)) != 0) ok = false;
      if (!scenario_valid(kind, dirty)) ok = false;
    }
  }
  expect(ok, "dirty pads events cars and tick are fully cleared");
}

void corrupt_scenario(ResetScenarioParams& p) {
  const float q = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  p.mode_probability = q;
  p.sign_probability = 9.f;
  p.aux_sign_probability = -4.f;
  p.ball_pos_x = {q, inf};
  p.ball_pos_y = {-inf, q};
  p.ball_pos_z = {100000.f, -100000.f};
  p.ball_vel_x = {q, -inf};
  p.ball_vel_y = {-inf, inf};
  p.ball_vel_z = {inf, q};
  p.alt_ball_pos_x = {99999.f, -99999.f};
  p.alt_ball_pos_y = {q, 99999.f};
  p.alt_ball_pos_z = {-inf, inf};
  p.alt_ball_vel_x = {inf, -inf};
  p.alt_ball_vel_y = {q, q};
  p.alt_ball_vel_z = {70000.f, -70000.f};
  p.car_offset_x = {q, inf};
  p.car_offset_y = {-inf, q};
  p.car_speed = {70000.f, -70000.f};
  p.car_boost = {inf, -inf};
  p.defender_range_x = {q, -inf};
  p.defender_range_y = {inf, q};
  p.defender_boost = {-50.f, 500.f};
}

void zero_all_ranges(ResetScenarioParams& p) {
  p.ball_pos_x = {};
  p.ball_pos_y = {};
  p.ball_pos_z = {};
  p.ball_vel_x = {};
  p.ball_vel_y = {};
  p.ball_vel_z = {};
  p.alt_ball_pos_x = {};
  p.alt_ball_pos_y = {};
  p.alt_ball_pos_z = {};
  p.alt_ball_vel_x = {};
  p.alt_ball_vel_y = {};
  p.alt_ball_vel_z = {};
  p.car_offset_x = {};
  p.car_offset_y = {};
  p.car_speed = {};
  p.car_boost = {};
  p.defender_range_x = {};
  p.defender_range_y = {};
  p.defender_boost = {};
}

void test_zeroed_ranges_and_roof_sanitize() {
  const ResetConfig cfg = rsc::reset::make_reset_config();
  bool ok = true;
  for (int32_t ki = 1; ki < kKindCount; ++ki) {
    const ResetScenarioKind kind = kAllKinds[ki];
    DeviceResetParams p = one_hot(cfg, kind);
    const int32_t slot = kind_slot(cfg, kind);
    zero_all_ranges(p.scenarios[slot]);
    if (!rsc::reset::validate_device_reset_params(cfg, p)) ok = false;
    DeviceResetParams clean;
    rsc::reset::sanitize_device_reset_params(cfg, p, clean);
    if (!rsc::reset::validate_device_reset_params(cfg, clean)) ok = false;
    if (clean.scenarios[slot].kind != kind) ok = false;
    for (uint32_t seed = 1; seed <= 80; ++seed) {
      Arena1v1 a;
      const ResetScenarioKind got =
          rsc::reset::reset_arena(a, cfg, clean, seed);
      if (got != kind || !arena_common_valid(a)) {
        ok = false;
        break;
      }
    }
  }
  expect(ok, "zeroed device ranges validate sanitize and stay finite");
  const int32_t roof_slot = kind_slot(cfg, ResetScenarioKind::RoofBall);
  DeviceResetParams raw = one_hot(cfg, ResetScenarioKind::RoofBall);
  raw.scenarios[roof_slot].kind = ResetScenarioKind::Kickoff;
  raw.scenarios[roof_slot].weight = -3.f;
  corrupt_scenario(raw.scenarios[roof_slot]);
  DeviceResetParams clean;
  rsc::reset::sanitize_device_reset_params(cfg, raw, clean);
  expect(rsc::reset::validate_device_reset_params(cfg, clean),
         "sanitized roof params validate");
  expect(clean.scenarios[roof_slot].kind == ResetScenarioKind::RoofBall &&
             clean.scenarios[roof_slot].weight == 0.f,
         "sanitize locks roof kind and cleans weight");
  bool roof_ok = true;
  for (uint32_t seed = 1; seed <= 80; ++seed) {
    Arena1v1 a;
    const ResetScenarioKind got =
        rsc::reset::reset_arena(a, cfg, clean, seed);
    if (got != ResetScenarioKind::RoofBall || !arena_common_valid(a)) {
      roof_ok = false;
      break;
    }
  }
  expect(roof_ok, "sanitized roof params produce finite roof states");
}

void test_validation_defaults_and_rejects() {
  const ResetConfig cfg = rsc::reset::make_reset_config();
  expect(rsc::reset::validate_reset_config(cfg), "default config validates");
  const DeviceResetParams p = rsc::reset::make_device_reset_params(cfg);
  expect(rsc::reset::validate_device_reset_params(cfg, p),
         "default device reset params validate");
  expect(near(p.kickoff_weight, 0.25f) && near(p.weights[0], 0.25f) &&
             near(p.weights[1], 0.25f) && near(p.weights[2], 0.20f) &&
             near(p.weights[3], 0.15f) && near(p.weights[4], 0.15f) &&
             near(p.weights[5], 0.f),
         "default reset weights match reference probabilities");
  expect(cfg.scenarios[5].kind == ResetScenarioKind::RoofBall &&
             p.scenarios[5].kind == ResetScenarioKind::RoofBall,
         "default config and params carry RoofBall kind");
  const float q = std::numeric_limits<float>::quiet_NaN();
  ResetConfig bad = cfg;
  bad.num_scenarios = 0;
  expect(!rsc::reset::validate_reset_config(bad), "config rejects zero count");
  bad = cfg;
  bad.num_scenarios = 9;
  expect(!rsc::reset::validate_reset_config(bad), "config rejects excess count");
  bad = cfg;
  bad.scenarios[1].kind = static_cast<ResetScenarioKind>(77);
  expect(!rsc::reset::validate_reset_config(bad), "config rejects bad kind");
  bad = cfg;
  bad.scenarios[1].mode_probability = 1.5f;
  expect(!rsc::reset::validate_reset_config(bad),
         "config rejects bad probability");
  bad = cfg;
  bad.scenarios[1].ball_pos_z = {1000.f, 100.f};
  expect(!rsc::reset::validate_reset_config(bad), "config rejects inverted range");
  bad = cfg;
  bad.scenarios[1].ball_pos_x = {q, 1.f};
  expect(!rsc::reset::validate_reset_config(bad), "config rejects NaN range");
  DeviceResetParams badp = p;
  badp.kickoff_weight = -1.f;
  expect(!rsc::reset::validate_device_reset_params(cfg, badp),
         "params reject negative kickoff weight");
  badp = p;
  badp.weights[2] = q;
  expect(!rsc::reset::validate_device_reset_params(cfg, badp),
         "params reject NaN weight");
  badp = p;
  badp.scenarios[1].kind = ResetScenarioKind::SlowBall;
  expect(!rsc::reset::validate_device_reset_params(cfg, badp),
         "params reject locked-kind mismatch");
}

void test_sanitize_dirty_params() {
  const ResetConfig cfg = rsc::reset::make_reset_config();
  const DeviceResetParams p = rsc::reset::make_device_reset_params(cfg);
  const float q = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  DeviceResetParams raw = p;
  raw.kickoff_weight = q;
  raw.weights[0] = -4.f;
  raw.weights[1] = inf;
  raw.weights[2] = q;
  raw.weights[3] = -inf;
  raw.scenarios[1].kind = ResetScenarioKind::SlowBall;
  raw.scenarios[1].weight = -3.f;
  corrupt_scenario(raw.scenarios[1]);
  DeviceResetParams clean;
  rsc::reset::sanitize_device_reset_params(cfg, raw, clean);
  expect(rsc::reset::validate_device_reset_params(cfg, clean),
         "sanitized params validate");
  expect(clean.kickoff_weight == 0.f && clean.weights[0] == 0.f &&
             clean.weights[1] == 1000000.f && clean.weights[2] == 0.f &&
             clean.weights[3] == 0.f,
         "weights clamp and drop non-finite values");
  expect(clean.scenarios[1].kind == ResetScenarioKind::AerialLift &&
             clean.scenarios[1].weight == 0.f,
         "sanitize locks kind and cleans default weight");
  bool ok = true;
  for (uint32_t seed = 1; seed <= 80; ++seed) {
    Arena1v1 a;
    const ResetScenarioKind got = rsc::reset::reset_arena(a, cfg, clean, seed);
    if (got != ResetScenarioKind::AerialLift) ok = false;
    if (!arena_common_valid(a)) ok = false;
  }
  expect(ok, "sanitized params produce valid aerial states");
}

void test_bad_params_clamped_in_generator() {
  const ResetConfig cfg = rsc::reset::make_reset_config();
  bool ok = true;
  for (int32_t ki = 1; ki < kKindCount; ++ki) {
    const ResetScenarioKind kind = kAllKinds[ki];
    DeviceResetParams p = one_hot(cfg, kind);
    const int32_t slot = kind_slot(cfg, kind);
    corrupt_scenario(p.scenarios[slot]);
    p.scenarios[slot].weight = -9.f;
    for (uint32_t seed = 1; seed <= 150; ++seed) {
      Arena1v1 a;
      const ResetScenarioKind got = rsc::reset::reset_arena(a, cfg, p, seed);
      if (got != kind || !arena_common_valid(a)) {
        ok = false;
        break;
      }
    }
  }
  expect(ok, "generator clamps corrupt ranges and keeps states finite");
  const float q = std::numeric_limits<float>::quiet_NaN();
  DeviceResetParams zero = one_hot(cfg, ResetScenarioKind::Kickoff);
  zero.kickoff_weight = q;
  for (int32_t i = 0; i < rsc::reset::kMaxResetScenarios; ++i) {
    zero.weights[i] = i % 2 == 0 ? -1.f : q;
  }
  Arena1v1 a;
  const ResetScenarioKind got = rsc::reset::reset_arena(a, cfg, zero, 55u);
  Arena1v1 ref;
  rsc::env::reset_1v1_kickoff(ref, 55u);
  expect(got == ResetScenarioKind::Kickoff &&
             std::memcmp(&a, &ref, sizeof(Arena1v1)) == 0,
         "invalid weights fall back to deterministic kickoff");
}

void test_rng_helpers() {
  uint32_t s1 = 987654321u;
  uint32_t s2 = 987654321u;
  bool ok = true;
  for (int32_t i = 0; i < 4000; ++i) {
    const float v = rsc::reset::reset_uniform(s1, -2.5f, 3.5f);
    if (!(v >= -2.5f && v < 3.5f) || !finite_f(v)) ok = false;
    if (rsc::reset::reset_uniform01(s1) < 0.f ||
        rsc::reset::reset_uniform01(s1) >= 1.f) {
      ok = false;
    }
    const int32_t j = rsc::reset::reset_uniform_int(s1, -3, 7);
    if (j < -3 || j >= 7) ok = false;
  }
  expect(ok, "device rng helpers stay in range");
  s2 = s1;
  const float a = rsc::reset::reset_uniform01(s1);
  const float b = rsc::reset::reset_uniform01(s2);
  expect(a == b && s1 == s2, "rng helpers deterministic for same state");
  uint32_t s3 = 9u;
  expect(rsc::reset::reset_uniform(s3, 4.f, 4.f) == 4.f,
         "degenerate float range returns lo");
  expect(rsc::reset::reset_uniform_int(s3, 5, 5) == 5,
         "degenerate int range returns lo");
}

}  // namespace

int main() {
  test_force_kickoff_matches_reference();
  test_selected_kickoff_matches_reference();
  test_determinism_and_seed_variation();
  test_all_scenarios_valid_over_draws();
  test_zero_weights_disable_and_fallback();
  test_mutable_weight_frequencies();
  test_roof_ball_defaults_and_frequency();
  test_roof_ball_range_coverage();
  test_corner_defaults_unchanged();
  test_history_context_reset();
  test_dirty_arena_clears_pads_and_events();
  test_validation_defaults_and_rejects();
  test_sanitize_dirty_params();
  test_bad_params_clamped_in_generator();
  test_zeroed_ranges_and_roof_sanitize();
  test_rng_helpers();
  if (failures == 0) std::printf("rl_reset passed\n");
  return failures == 0 ? 0 : 1;
}
