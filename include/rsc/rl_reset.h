#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#include "rsc/env_step.h"
#include "rsc/hd.h"

namespace rsc::reset {

constexpr int32_t kMaxResetScenarios = 8;

enum class ResetScenarioKind : int32_t {
  Kickoff = 0,
  AerialLift = 1,
  BackboardAttack = 2,
  SlowBall = 3,
  AwkwardCorner = 4,
  RoofBall = 5,
  Count = 6,
};

constexpr int32_t kResetScenarioKindCount =
    static_cast<int32_t>(ResetScenarioKind::Count);

struct ResetRange {
  float lo = 0.f;
  float hi = 0.f;
};

struct ResetScenarioParams {
  ResetScenarioKind kind = ResetScenarioKind::Kickoff;
  float weight = 0.f;
  float mode_probability = 0.5f;
  float sign_probability = 0.5f;
  float aux_sign_probability = 0.5f;
  ResetRange ball_pos_x;
  ResetRange ball_pos_y;
  ResetRange ball_pos_z;
  ResetRange ball_vel_x;
  ResetRange ball_vel_y;
  ResetRange ball_vel_z;
  ResetRange alt_ball_pos_x;
  ResetRange alt_ball_pos_y;
  ResetRange alt_ball_pos_z;
  ResetRange alt_ball_vel_x;
  ResetRange alt_ball_vel_y;
  ResetRange alt_ball_vel_z;
  ResetRange car_offset_x;
  ResetRange car_offset_y;
  ResetRange car_speed;
  ResetRange car_boost;
  ResetRange defender_range_x;
  ResetRange defender_range_y;
  ResetRange defender_boost;
};

struct ResetConfig {
  int32_t num_scenarios = 0;
  ResetScenarioParams scenarios[kMaxResetScenarios] = {};
};

struct DeviceResetParams {
  float kickoff_weight = 1.f;
  float weights[kMaxResetScenarios] = {};
  ResetScenarioParams scenarios[kMaxResetScenarios] = {};
};

struct RlResetContext {
  float prev_boost[2] = {};
  float prev_flip[2] = {};
  int32_t steps_since_touch = 0;
  int32_t episode_steps = 0;
  float prev_actions[2 * env::kControlWidth] = {};
};

RSC_HD inline float reset_uniform01(uint32_t& state) {
  const uint32_t x = env::xorshift32(state);
  return static_cast<float>(x >> 8) * (1.f / 16777216.f);
}

RSC_HD inline float reset_uniform(uint32_t& state, float lo, float hi) {
  if (!(lo == lo)) lo = 0.f;
  if (!(hi == hi)) return lo;
  if (!(hi > lo)) return lo;
  const float v = lo + (hi - lo) * reset_uniform01(state);
  return v < hi ? v : lo;
}

RSC_HD inline int32_t reset_uniform_int(uint32_t& state, int32_t lo,
                                        int32_t hi) {
  if (hi <= lo) return lo;
  const uint32_t span = static_cast<uint32_t>(hi - lo);
  const uint32_t x = env::xorshift32(state);
  return lo + static_cast<int32_t>(x % span);
}

RSC_HD inline float reset_clamp(float v, float lo, float hi) {
  if (!(v == v)) return lo;
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

RSC_HD inline ResetRange sanitize_reset_range(const ResetRange& r,
                                              float safe_lo, float safe_hi) {
  ResetRange out;
  out.lo = reset_clamp(r.lo, safe_lo, safe_hi);
  out.hi = reset_clamp(r.hi, safe_lo, safe_hi);
  if (out.lo > out.hi) {
    const float tmp = out.lo;
    out.lo = out.hi;
    out.hi = tmp;
  }
  return out;
}

RSC_HD inline float reset_sample_range(uint32_t& state, const ResetRange& r,
                                       float safe_lo, float safe_hi) {
  const ResetRange clean = sanitize_reset_range(r, safe_lo, safe_hi);
  return reset_uniform(state, clean.lo, clean.hi);
}

RSC_HD inline float reset_safe_probability(float p) {
  if (!(p == p)) return 0.5f;
  if (p < 0.f) return 0.f;
  if (p > 1.f) return 1.f;
  return p;
}

RSC_HD inline float reset_safe_weight(float w) {
  if (!(w > 0.f)) return 0.f;
  return w > 1000000.f ? 1000000.f : w;
}

RSC_HD inline float reset_sign(uint32_t& state, float probability) {
  const float p = reset_safe_probability(probability);
  return reset_uniform01(state) < p ? 1.f : -1.f;
}

RSC_HD inline bool reset_kind_valid(ResetScenarioKind kind) {
  const int32_t value = static_cast<int32_t>(kind);
  return value >= 0 && value < kResetScenarioKindCount;
}

RSC_HD inline ResetScenarioParams reset_kickoff_defaults() {
  ResetScenarioParams p{};
  p.kind = ResetScenarioKind::Kickoff;
  p.weight = 0.25f;
  return p;
}

RSC_HD inline ResetScenarioParams reset_aerial_defaults() {
  ResetScenarioParams p{};
  p.kind = ResetScenarioKind::AerialLift;
  p.weight = 0.25f;
  p.mode_probability = 0.4f;
  p.sign_probability = 0.5f;
  p.ball_pos_x = {-2500.f, 2500.f};
  p.ball_pos_y = {-2500.f, 2500.f};
  p.ball_pos_z = {550.f, 1500.f};
  p.ball_vel_x = {-600.f, 600.f};
  p.ball_vel_y = {-600.f, 600.f};
  p.ball_vel_z = {100.f, 550.f};
  p.alt_ball_pos_x = {3750.f, 3750.f};
  p.alt_ball_pos_y = {-2000.f, 2000.f};
  p.alt_ball_pos_z = {550.f, 1100.f};
  p.alt_ball_vel_x = {200.f, 700.f};
  p.alt_ball_vel_y = {-500.f, 500.f};
  p.alt_ball_vel_z = {250.f, 650.f};
  p.car_offset_x = {-900.f, 900.f};
  p.car_offset_y = {700.f, 1800.f};
  p.car_speed = {600.f, 600.f};
  p.car_boost = {60.f, 100.f};
  return p;
}

RSC_HD inline ResetScenarioParams reset_backboard_defaults() {
  ResetScenarioParams p{};
  p.kind = ResetScenarioKind::BackboardAttack;
  p.weight = 0.20f;
  p.sign_probability = 0.5f;
  p.ball_pos_x = {-1500.f, 1500.f};
  p.ball_pos_y = {2200.f, 3600.f};
  p.ball_pos_z = {700.f, 1550.f};
  p.ball_vel_x = {-400.f, 400.f};
  p.ball_vel_y = {800.f, 1500.f};
  p.ball_vel_z = {-150.f, 450.f};
  p.car_offset_x = {-700.f, 700.f};
  p.car_offset_y = {800.f, 1600.f};
  p.car_speed = {800.f, 800.f};
  p.car_boost = {50.f, 100.f};
  p.defender_range_x = {-1200.f, 1200.f};
  p.defender_range_y = {4200.f, 4900.f};
  p.defender_boost = {45.f, 100.f};
  return p;
}

RSC_HD inline ResetScenarioParams reset_slow_ball_defaults() {
  ResetScenarioParams p{};
  p.kind = ResetScenarioKind::SlowBall;
  p.weight = 0.15f;
  p.sign_probability = 0.5f;
  p.ball_pos_x = {-1800.f, 1800.f};
  p.ball_pos_y = {-2000.f, 2000.f};
  p.ball_pos_z = {93.f, 93.f};
  p.ball_vel_x = {-120.f, 120.f};
  p.ball_vel_y = {50.f, 320.f};
  p.car_offset_x = {-120.f, 120.f};
  p.car_offset_y = {140.f, 260.f};
  p.car_boost = {30.f, 90.f};
  p.defender_range_x = {-500.f, 500.f};
  p.defender_range_y = {900.f, 2000.f};
  p.defender_boost = {30.f, 90.f};
  return p;
}

RSC_HD inline ResetScenarioParams reset_corner_defaults() {
  ResetScenarioParams p{};
  p.kind = ResetScenarioKind::AwkwardCorner;
  p.weight = 0.15f;
  p.mode_probability = 0.65f;
  p.sign_probability = 0.5f;
  p.aux_sign_probability = 0.5f;
  p.ball_pos_x = {-2200.f, 2200.f};
  p.ball_pos_y = {-2600.f, 2600.f};
  p.ball_pos_z = {260.f, 520.f};
  p.ball_vel_x = {-150.f, 150.f};
  p.ball_vel_y = {-150.f, 150.f};
  p.ball_vel_z = {-120.f, 180.f};
  p.alt_ball_pos_x = {2800.f, 3850.f};
  p.alt_ball_pos_y = {3400.f, 4800.f};
  p.alt_ball_pos_z = {93.f, 550.f};
  p.alt_ball_vel_x = {50.f, 450.f};
  p.alt_ball_vel_y = {50.f, 450.f};
  p.alt_ball_vel_z = {0.f, 300.f};
  p.car_offset_x = {-600.f, 600.f};
  p.car_offset_y = {300.f, 1100.f};
  p.car_speed = {100.f, 500.f};
  p.car_boost = {10.f, 80.f};
  return p;
}

RSC_HD inline ResetScenarioParams reset_roof_ball_defaults() {
  ResetScenarioParams p{};
  p.kind = ResetScenarioKind::RoofBall;
  p.weight = 0.f;
  p.ball_pos_x = {-2200.f, 2200.f};
  p.ball_pos_y = {-2600.f, 2600.f};
  p.ball_pos_z = {260.f, 520.f};
  p.ball_vel_x = {-150.f, 150.f};
  p.ball_vel_y = {-150.f, 150.f};
  p.ball_vel_z = {-120.f, 180.f};
  p.car_offset_x = {-600.f, 600.f};
  p.car_offset_y = {300.f, 1100.f};
  p.car_speed = {100.f, 500.f};
  p.car_boost = {10.f, 80.f};
  return p;
}

RSC_HD inline ResetConfig make_reset_config() {
  ResetConfig config{};
  config.num_scenarios = kResetScenarioKindCount;
  config.scenarios[0] = reset_kickoff_defaults();
  config.scenarios[1] = reset_aerial_defaults();
  config.scenarios[2] = reset_backboard_defaults();
  config.scenarios[3] = reset_slow_ball_defaults();
  config.scenarios[4] = reset_corner_defaults();
  config.scenarios[5] = reset_roof_ball_defaults();
  return config;
}

RSC_HD inline ResetScenarioParams sanitize_reset_scenario(
    ResetScenarioParams p) {
  p.kind = reset_kind_valid(p.kind) ? p.kind : ResetScenarioKind::Kickoff;
  p.weight = reset_safe_weight(p.weight);
  p.mode_probability = reset_safe_probability(p.mode_probability);
  p.sign_probability = reset_safe_probability(p.sign_probability);
  p.aux_sign_probability = reset_safe_probability(p.aux_sign_probability);
  p.ball_pos_x = sanitize_reset_range(p.ball_pos_x, -3900.f, 3900.f);
  p.ball_pos_y = sanitize_reset_range(p.ball_pos_y, -4900.f, 4900.f);
  p.ball_pos_z = sanitize_reset_range(p.ball_pos_z, 0.f, 2000.f);
  p.ball_vel_x = sanitize_reset_range(p.ball_vel_x, -3000.f, 3000.f);
  p.ball_vel_y = sanitize_reset_range(p.ball_vel_y, -3000.f, 3000.f);
  p.ball_vel_z = sanitize_reset_range(p.ball_vel_z, -3000.f, 3000.f);
  p.alt_ball_pos_x = sanitize_reset_range(p.alt_ball_pos_x, 0.f, 3850.f);
  p.alt_ball_pos_y = sanitize_reset_range(p.alt_ball_pos_y, -4900.f, 4900.f);
  p.alt_ball_pos_z = sanitize_reset_range(p.alt_ball_pos_z, 0.f, 2000.f);
  p.alt_ball_vel_x = sanitize_reset_range(p.alt_ball_vel_x, 0.f, 3000.f);
  p.alt_ball_vel_y = sanitize_reset_range(p.alt_ball_vel_y, -3000.f, 3000.f);
  p.alt_ball_vel_z = sanitize_reset_range(p.alt_ball_vel_z, -3000.f, 3000.f);
  p.car_offset_x = sanitize_reset_range(p.car_offset_x, -1500.f, 1500.f);
  p.car_offset_y = sanitize_reset_range(p.car_offset_y, 0.f, 5000.f);
  p.car_speed = sanitize_reset_range(p.car_speed, 0.f, 2300.f);
  p.car_boost = sanitize_reset_range(p.car_boost, 0.f, 100.f);
  p.defender_range_x =
      sanitize_reset_range(p.defender_range_x, -3700.f, 3700.f);
  p.defender_range_y = sanitize_reset_range(p.defender_range_y, 0.f, 5000.f);
  p.defender_boost = sanitize_reset_range(p.defender_boost, 0.f, 100.f);
  return p;
}

RSC_HD inline void sanitize_reset_config(const ResetConfig& in,
                                         ResetConfig& out) {
  ResetConfig clean{};
  int32_t count = in.num_scenarios;
  if (count < 0) count = 0;
  if (count > kMaxResetScenarios) count = kMaxResetScenarios;
  clean.num_scenarios = count;
  for (int32_t i = 0; i < kMaxResetScenarios; ++i) {
    clean.scenarios[i] = sanitize_reset_scenario(in.scenarios[i]);
  }
  out = clean;
}

RSC_HD inline void sanitize_device_reset_params(const ResetConfig& config,
                                                const DeviceResetParams& in,
                                                DeviceResetParams& out) {
  DeviceResetParams clean{};
  clean.kickoff_weight = reset_safe_weight(in.kickoff_weight);
  for (int32_t i = 0; i < kMaxResetScenarios; ++i) {
    clean.weights[i] = reset_safe_weight(in.weights[i]);
    ResetScenarioParams p = sanitize_reset_scenario(in.scenarios[i]);
    const ResetScenarioKind locked = config.scenarios[i].kind;
    p.kind = reset_kind_valid(locked) ? locked : ResetScenarioKind::Kickoff;
    clean.scenarios[i] = p;
  }
  out = clean;
}

RSC_HD inline DeviceResetParams make_device_reset_params(
    const ResetConfig& config) {
  DeviceResetParams params{};
  params.kickoff_weight = 0.f;
  int32_t count = config.num_scenarios;
  if (count < 0) count = 0;
  if (count > kMaxResetScenarios) count = kMaxResetScenarios;
  for (int32_t i = 0; i < kMaxResetScenarios; ++i) {
    params.scenarios[i] = config.scenarios[i];
    params.scenarios[i].kind = config.scenarios[i].kind;
    params.weights[i] = 0.f;
  }
  for (int32_t i = 0; i < count; ++i) {
    const ResetScenarioKind kind = config.scenarios[i].kind;
    if (!reset_kind_valid(kind)) continue;
    const float weight = reset_safe_weight(config.scenarios[i].weight);
    params.weights[i] = weight;
    if (kind == ResetScenarioKind::Kickoff) params.kickoff_weight = weight;
  }
  return params;
}

RSC_HD inline bool reset_range_valid(const ResetRange& r, float lo, float hi) {
  if (!(r.lo == r.lo) || !(r.hi == r.hi)) return false;
  if (!(r.lo >= lo && r.lo <= hi && r.hi >= lo && r.hi <= hi)) return false;
  return r.lo <= r.hi;
}

RSC_HD inline bool reset_scenario_params_valid(const ResetScenarioParams& p) {
  if (!reset_kind_valid(p.kind)) return false;
  if (!(p.weight == p.weight) || p.weight < 0.f || p.weight > 1000000.f) {
    return false;
  }
  if (!(p.mode_probability >= 0.f && p.mode_probability <= 1.f)) return false;
  if (!(p.sign_probability >= 0.f && p.sign_probability <= 1.f)) return false;
  if (!(p.aux_sign_probability >= 0.f && p.aux_sign_probability <= 1.f)) {
    return false;
  }
  if (!reset_range_valid(p.ball_pos_x, -3900.f, 3900.f)) return false;
  if (!reset_range_valid(p.ball_pos_y, -4900.f, 4900.f)) return false;
  if (!reset_range_valid(p.ball_pos_z, 0.f, 2000.f)) return false;
  if (!reset_range_valid(p.ball_vel_x, -3000.f, 3000.f)) return false;
  if (!reset_range_valid(p.ball_vel_y, -3000.f, 3000.f)) return false;
  if (!reset_range_valid(p.ball_vel_z, -3000.f, 3000.f)) return false;
  if (!reset_range_valid(p.alt_ball_pos_x, 0.f, 3850.f)) return false;
  if (!reset_range_valid(p.alt_ball_pos_y, -4900.f, 4900.f)) return false;
  if (!reset_range_valid(p.alt_ball_pos_z, 0.f, 2000.f)) return false;
  if (!reset_range_valid(p.alt_ball_vel_x, 0.f, 3000.f)) return false;
  if (!reset_range_valid(p.alt_ball_vel_y, -3000.f, 3000.f)) return false;
  if (!reset_range_valid(p.alt_ball_vel_z, -3000.f, 3000.f)) return false;
  if (!reset_range_valid(p.car_offset_x, -1500.f, 1500.f)) return false;
  if (!reset_range_valid(p.car_offset_y, 0.f, 5000.f)) return false;
  if (!reset_range_valid(p.car_speed, 0.f, 2300.f)) return false;
  if (!reset_range_valid(p.car_boost, 0.f, 100.f)) return false;
  if (!reset_range_valid(p.defender_range_x, -3700.f, 3700.f)) return false;
  if (!reset_range_valid(p.defender_range_y, 0.f, 5000.f)) return false;
  if (!reset_range_valid(p.defender_boost, 0.f, 100.f)) return false;
  return true;
}

RSC_HD inline bool validate_reset_config(const ResetConfig& config) {
  if (config.num_scenarios < 1 || config.num_scenarios > kMaxResetScenarios) {
    return false;
  }
  for (int32_t i = 0; i < config.num_scenarios; ++i) {
    if (!reset_scenario_params_valid(config.scenarios[i])) return false;
  }
  return true;
}

RSC_HD inline bool reset_weight_valid(float w) {
  return w == w && w >= 0.f && w <= 1000000.f;
}

RSC_HD inline bool validate_device_reset_params(
    const ResetConfig& config, const DeviceResetParams& params) {
  if (!validate_reset_config(config)) return false;
  if (!reset_weight_valid(params.kickoff_weight)) return false;
  for (int32_t i = 0; i < kMaxResetScenarios; ++i) {
    if (!reset_weight_valid(params.weights[i])) return false;
    if (i >= config.num_scenarios) continue;
    if (params.scenarios[i].kind != config.scenarios[i].kind) return false;
    if (!reset_scenario_params_valid(params.scenarios[i])) return false;
  }
  return true;
}

RSC_HD inline float reset_effective_weight(ResetScenarioKind kind, int32_t slot,
                                           const DeviceResetParams& params) {
  if (kind == ResetScenarioKind::Kickoff) {
    return reset_safe_weight(params.kickoff_weight);
  }
  if (slot < 0 || slot >= kMaxResetScenarios) return 0.f;
  return reset_safe_weight(params.weights[slot]);
}

RSC_HD inline int32_t select_reset_slot(uint32_t& state,
                                        const ResetConfig& config,
                                        const DeviceResetParams& params) {
  int32_t count = config.num_scenarios;
  if (count < 0) count = 0;
  if (count > kMaxResetScenarios) count = kMaxResetScenarios;
  float total = 0.f;
  for (int32_t i = 0; i < count; ++i) {
    const ResetScenarioKind kind = config.scenarios[i].kind;
    if (!reset_kind_valid(kind)) continue;
    total += reset_effective_weight(kind, i, params);
  }
  if (!(total > 0.f)) return -1;
  const float target = reset_uniform01(state) * total;
  float acc = 0.f;
  int32_t last = -1;
  for (int32_t i = 0; i < count; ++i) {
    const ResetScenarioKind kind = config.scenarios[i].kind;
    if (!reset_kind_valid(kind)) continue;
    const float weight = reset_effective_weight(kind, i, params);
    if (!(weight > 0.f)) continue;
    acc += weight;
    last = i;
    if (target < acc) return i;
  }
  return last;
}

RSC_HD inline ResetScenarioKind select_reset_scenario(
    uint32_t& state, const ResetConfig& config,
    const DeviceResetParams& params) {
  const int32_t slot = select_reset_slot(state, config, params);
  if (slot < 0) return ResetScenarioKind::Kickoff;
  const ResetScenarioKind kind = config.scenarios[slot].kind;
  return reset_kind_valid(kind) ? kind : ResetScenarioKind::Kickoff;
}

RSC_HD inline void reset_set_ground_car(car::State& car_state, Vec3 pos_uu,
                                        float yaw, Vec3 vel_uu, float boost) {
  car_state = car::State{};
  const float c = std::cos(yaw);
  const float s = std::sin(yaw);
  car_state.pos = pos_uu * kUuToBt;
  car_state.vel = vel_uu * kUuToBt;
  car_state.basis = {{c, s, 0.f}, {-s, c, 0.f}, {0.f, 0.f, 1.f}};
  car_state.boost = boost;
}

RSC_HD inline void reset_aerial_lift(uint32_t& state, env::Arena1v1& a,
                                     const ResetScenarioParams& p) {
  const float mode = reset_safe_probability(p.mode_probability);
  const bool wall = reset_uniform01(state) < mode;
  Vec3 bp;
  Vec3 bv;
  if (wall) {
    const float side = reset_sign(state, p.sign_probability);
    bp.x = side * reset_sample_range(state, p.alt_ball_pos_x, 0.f, 3750.f);
    bp.y = reset_sample_range(state, p.alt_ball_pos_y, -4900.f, 4900.f);
    bp.z = reset_sample_range(state, p.alt_ball_pos_z, 550.f, 1500.f);
    bv.x = -side * reset_sample_range(state, p.alt_ball_vel_x, 0.f, 3000.f);
    bv.y = reset_sample_range(state, p.alt_ball_vel_y, -3000.f, 3000.f);
    bv.z = reset_sample_range(state, p.alt_ball_vel_z, -3000.f, 3000.f);
  } else {
    bp.x = reset_sample_range(state, p.ball_pos_x, -3900.f, 3900.f);
    bp.y = reset_sample_range(state, p.ball_pos_y, -4900.f, 4900.f);
    bp.z = reset_sample_range(state, p.ball_pos_z, 550.f, 1500.f);
    bv.x = reset_sample_range(state, p.ball_vel_x, -3000.f, 3000.f);
    bv.y = reset_sample_range(state, p.ball_vel_y, -3000.f, 3000.f);
    bv.z = reset_sample_range(state, p.ball_vel_z, -3000.f, 3000.f);
  }
  a.ball = ball::from_uu(bp, bv, {});
  for (int32_t k = 0; k < 2; ++k) {
    const float dir = k == 0 ? -1.f : 1.f;
    Vec3 cp;
    cp.x = reset_clamp(
        bp.x + reset_sample_range(state, p.car_offset_x, -1500.f, 1500.f),
        -3500.f, 3500.f);
    cp.y = reset_clamp(
        bp.y + dir * reset_sample_range(state, p.car_offset_y, 0.f, 2500.f),
        -4500.f, 4500.f);
    cp.z = 17.f;
    const float yaw = std::atan2(bp.y - cp.y, bp.x - cp.x);
    const float speed = reset_sample_range(state, p.car_speed, 0.f, 2300.f);
    const Vec3 cv = {std::cos(yaw) * speed, std::sin(yaw) * speed, 0.f};
    const float boost = reset_sample_range(state, p.car_boost, 0.f, 100.f);
    reset_set_ground_car(a.cars[k], cp, yaw, cv, boost);
  }
}

RSC_HD inline void reset_backboard_attack(uint32_t& state, env::Arena1v1& a,
                                          const ResetScenarioParams& p) {
  const float atk_dir = reset_sign(state, p.sign_probability);
  Vec3 bp;
  Vec3 bv;
  bp.x = reset_sample_range(state, p.ball_pos_x, -3900.f, 3900.f);
  bp.y = atk_dir * reset_sample_range(state, p.ball_pos_y, 0.f, 4900.f);
  bp.z = reset_sample_range(state, p.ball_pos_z, 92.75f, 1600.f);
  bv.x = reset_sample_range(state, p.ball_vel_x, -3000.f, 3000.f);
  bv.y = atk_dir * reset_sample_range(state, p.ball_vel_y, 0.f, 3000.f);
  bv.z = reset_sample_range(state, p.ball_vel_z, -3000.f, 3000.f);
  a.ball = ball::from_uu(bp, bv, {});
  const int32_t def_idx = atk_dir > 0.f ? 1 : 0;
  const int32_t atk_idx = 1 - def_idx;
  Vec3 dp;
  dp.x = reset_clamp(
      reset_sample_range(state, p.defender_range_x, -3700.f, 3700.f), -3700.f,
      3700.f);
  dp.y = reset_clamp(
      atk_dir * reset_sample_range(state, p.defender_range_y, 0.f, 4900.f),
      -4900.f, 4900.f);
  dp.z = 17.f;
  const float dyaw = std::atan2(bp.y - dp.y, bp.x - dp.x);
  const float dboost = reset_sample_range(state, p.defender_boost, 0.f, 100.f);
  reset_set_ground_car(a.cars[def_idx], dp, dyaw, Vec3{}, dboost);
  Vec3 ap;
  ap.x = reset_clamp(
      bp.x + reset_sample_range(state, p.car_offset_x, -1500.f, 1500.f),
      -3200.f, 3200.f);
  ap.y = reset_clamp(
      bp.y - atk_dir * reset_sample_range(state, p.car_offset_y, 0.f, 5000.f),
      -4900.f, 4900.f);
  ap.z = 17.f;
  const float ayaw = std::atan2(bp.y - ap.y, bp.x - ap.x);
  const float speed = reset_sample_range(state, p.car_speed, 0.f, 2300.f);
  const Vec3 av = {std::cos(ayaw) * speed, std::sin(ayaw) * speed, 0.f};
  const float aboost = reset_sample_range(state, p.car_boost, 0.f, 100.f);
  reset_set_ground_car(a.cars[atk_idx], ap, ayaw, av, aboost);
}

RSC_HD inline void reset_slow_ball(uint32_t& state, env::Arena1v1& a,
                                   const ResetScenarioParams& p) {
  const float atk_dir = reset_sign(state, p.sign_probability);
  Vec3 bp;
  Vec3 bv;
  bp.x = reset_sample_range(state, p.ball_pos_x, -3900.f, 3900.f);
  bp.y = reset_sample_range(state, p.ball_pos_y, -4900.f, 4900.f);
  bp.z = reset_sample_range(state, p.ball_pos_z, 92.75f, 550.f);
  bv.x = reset_sample_range(state, p.ball_vel_x, -3000.f, 3000.f);
  bv.y = atk_dir * reset_sample_range(state, p.ball_vel_y, 0.f, 3000.f);
  bv.z = 0.f;
  a.ball = ball::from_uu(bp, bv, {});
  const int32_t carrier = atk_dir > 0.f ? 0 : 1;
  const int32_t defender = 1 - carrier;
  Vec3 cp;
  cp.x = reset_clamp(
      bp.x + reset_sample_range(state, p.car_offset_x, -1500.f, 1500.f),
      -3700.f, 3700.f);
  cp.y = reset_clamp(
      bp.y - atk_dir * reset_sample_range(state, p.car_offset_y, 0.f, 2500.f),
      -4900.f, 4900.f);
  cp.z = 17.f;
  const float cyaw = std::atan2(bp.y - cp.y, bp.x - cp.x);
  const float cboost = reset_sample_range(state, p.car_boost, 0.f, 100.f);
  reset_set_ground_car(a.cars[carrier], cp, cyaw, bv, cboost);
  Vec3 dp;
  dp.x = reset_clamp(
      bp.x + reset_sample_range(state, p.defender_range_x, -1500.f, 1500.f),
      -3200.f, 3200.f);
  dp.y =
      reset_clamp(bp.y + atk_dir * reset_sample_range(state, p.defender_range_y,
                                                      0.f, 5000.f),
                  -4600.f, 4600.f);
  dp.z = 17.f;
  const float dyaw = std::atan2(bp.y - dp.y, bp.x - dp.x);
  const float dboost = reset_sample_range(state, p.defender_boost, 0.f, 100.f);
  reset_set_ground_car(a.cars[defender], dp, dyaw, Vec3{}, dboost);
}

RSC_HD inline void reset_roof_ball_cars(uint32_t& state, env::Arena1v1& a,
                                        Vec3 bp,
                                        const ResetScenarioParams& p) {
  for (int32_t k = 0; k < 2; ++k) {
    const float dir = k == 0 ? -1.f : 1.f;
    Vec3 cp;
    cp.x = reset_clamp(
        bp.x + reset_sample_range(state, p.car_offset_x, -1500.f, 1500.f),
        -3700.f, 3700.f);
    cp.y = reset_clamp(
        bp.y + dir * reset_sample_range(state, p.car_offset_y, 0.f, 2500.f),
        -4700.f, 4700.f);
    cp.z = 17.f;
    const float yaw = std::atan2(bp.y - cp.y, bp.x - cp.x);
    const float speed_x = reset_sample_range(state, p.car_speed, 0.f, 2300.f);
    const float speed_y = reset_sample_range(state, p.car_speed, 0.f, 2300.f);
    const Vec3 cv = {std::cos(yaw) * speed_x, std::sin(yaw) * speed_y, 0.f};
    const float boost = reset_sample_range(state, p.car_boost, 0.f, 100.f);
    reset_set_ground_car(a.cars[k], cp, yaw, cv, boost);
  }
}

RSC_HD inline void reset_roof_ball(uint32_t& state, env::Arena1v1& a,
                                   const ResetScenarioParams& p) {
  Vec3 bp;
  Vec3 bv;
  bp.x = reset_sample_range(state, p.ball_pos_x, -3900.f, 3900.f);
  bp.y = reset_sample_range(state, p.ball_pos_y, -4900.f, 4900.f);
  bp.z = reset_sample_range(state, p.ball_pos_z, 92.75f, 550.f);
  bv.x = reset_sample_range(state, p.ball_vel_x, -3000.f, 3000.f);
  bv.y = reset_sample_range(state, p.ball_vel_y, -3000.f, 3000.f);
  bv.z = reset_sample_range(state, p.ball_vel_z, -3000.f, 3000.f);
  a.ball = ball::from_uu(bp, bv, {});
  reset_roof_ball_cars(state, a, bp, p);
}

RSC_HD inline void reset_awkward_corner(uint32_t& state, env::Arena1v1& a,
                                        const ResetScenarioParams& p) {
  const float mode = reset_safe_probability(p.mode_probability);
  const bool corner = reset_uniform01(state) < mode;
  Vec3 bp;
  Vec3 bv;
  if (corner) {
    const float sx = reset_sign(state, p.sign_probability);
    const float sy = reset_sign(state, p.aux_sign_probability);
    bp.x = sx * reset_sample_range(state, p.alt_ball_pos_x, 0.f, 3850.f);
    bp.y = sy * reset_sample_range(state, p.alt_ball_pos_y, 0.f, 4800.f);
    bp.z = reset_sample_range(state, p.alt_ball_pos_z, 92.75f, 550.f);
    bv.x = -sx * reset_sample_range(state, p.alt_ball_vel_x, 0.f, 3000.f);
    bv.y = -sy * reset_sample_range(state, p.alt_ball_vel_y, 0.f, 3000.f);
    bv.z = reset_sample_range(state, p.alt_ball_vel_z, -3000.f, 3000.f);
  } else {
    bp.x = reset_sample_range(state, p.ball_pos_x, -3900.f, 3900.f);
    bp.y = reset_sample_range(state, p.ball_pos_y, -4900.f, 4900.f);
    bp.z = reset_sample_range(state, p.ball_pos_z, 92.75f, 550.f);
    bv.x = reset_sample_range(state, p.ball_vel_x, -3000.f, 3000.f);
    bv.y = reset_sample_range(state, p.ball_vel_y, -3000.f, 3000.f);
    bv.z = reset_sample_range(state, p.ball_vel_z, -3000.f, 3000.f);
  }
  a.ball = ball::from_uu(bp, bv, {});
  reset_roof_ball_cars(state, a, bp, p);
}

RSC_HD inline void reset_init_scenario(env::Arena1v1& a, ResetScenarioKind kind,
                                       const ResetScenarioParams& p) {
  switch (kind) {
    case ResetScenarioKind::AerialLift:
      reset_aerial_lift(a.rng_state, a, p);
      break;
    case ResetScenarioKind::BackboardAttack:
      reset_backboard_attack(a.rng_state, a, p);
      break;
    case ResetScenarioKind::SlowBall:
      reset_slow_ball(a.rng_state, a, p);
      break;
    case ResetScenarioKind::AwkwardCorner:
      reset_awkward_corner(a.rng_state, a, p);
      break;
    case ResetScenarioKind::RoofBall:
      reset_roof_ball(a.rng_state, a, p);
      break;
    default:
      env::reset_1v1_kickoff(a, a.rng_state);
      break;
  }
}

RSC_HD inline ResetScenarioKind reset_arena(env::Arena1v1& a,
                                            const ResetConfig& config,
                                            const DeviceResetParams& params,
                                            uint32_t seed,
                                            bool force_kickoff = false) {
  std::memset(&a, 0, sizeof(a));
  a = env::Arena1v1{};
  if (force_kickoff) {
    env::reset_1v1_kickoff(a, seed);
    return ResetScenarioKind::Kickoff;
  }
  a.rng_state = seed != 0u ? seed : 1u;
  const int32_t slot = select_reset_slot(a.rng_state, config, params);
  if (slot < 0) {
    env::reset_1v1_kickoff(a, a.rng_state);
    return ResetScenarioKind::Kickoff;
  }
  const ResetScenarioKind kind = config.scenarios[slot].kind;
  if (kind == ResetScenarioKind::Kickoff) {
    env::reset_1v1_kickoff(a, a.rng_state);
    return kind;
  }
  reset_init_scenario(a, kind, params.scenarios[slot]);
  return kind;
}

RSC_HD inline void reset_rl_context(RlResetContext& ctx,
                                    const env::Arena1v1& a) {
  RlResetContext next{};
  for (int32_t k = 0; k < 2; ++k) {
    next.prev_boost[k] = a.cars[k].boost;
    next.prev_flip[k] = a.cars[k].is_flipping ? 1.f : 0.f;
  }
  ctx = next;
}

RSC_HD inline void reset_rl_context(RlResetContext& ctx) {
  ctx = RlResetContext{};
}

RSC_HD inline RlResetContext make_rl_reset_context(const env::Arena1v1& a) {
  RlResetContext ctx{};
  reset_rl_context(ctx, a);
  return ctx;
}

RSC_HD inline ResetScenarioKind reset_arena(env::Arena1v1& a,
                                            const ResetConfig& config,
                                            const DeviceResetParams& params,
                                            RlResetContext& ctx, uint32_t seed,
                                            bool force_kickoff = false) {
  const ResetScenarioKind kind =
      reset_arena(a, config, params, seed, force_kickoff);
  reset_rl_context(ctx, a);
  return kind;
}

}  // namespace rsc::reset
