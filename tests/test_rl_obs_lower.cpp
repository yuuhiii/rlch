#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "rsc/boost_pads.h"
#include "rsc/env_step.h"
#include "rsc/rl_obs.h"
#include "rsc/rl_obs_lower.h"
#include "rsc/rl_soa.h"
#include "rsc/rl_spec.h"

namespace {

using rsc::Vec3;
namespace bo = rsc::obs;
namespace rl = rsc::rl;
using rl::ObsField;
using rl::ObsProperty;
using rl::ObsSource;

int g_failures = 0;

void expect_true(bool condition, const char* label) {
  if (condition) return;
  if (g_failures < 60) std::printf("FAIL %s\n", label);
  ++g_failures;
}

void expect_near(float got, float want, float tolerance, const char* label) {
  if (std::fabs(got - want) <= tolerance) return;
  if (g_failures < 60) {
    std::printf("FAIL %s got=%.9g want=%.9g\n", label, got, want);
  }
  ++g_failures;
}

void expect_int(int64_t got, int64_t want, const char* label) {
  if (got == want) return;
  if (g_failures < 60) {
    std::printf("FAIL %s got=%lld want=%lld\n", label,
                static_cast<long long>(got), static_cast<long long>(want));
  }
  ++g_failures;
}

bool same_float_bits(float a, float b) {
  uint32_t x = 0;
  uint32_t y = 0;
  std::memcpy(&x, &a, sizeof(x));
  std::memcpy(&y, &b, sizeof(y));
  return x == y;
}

void expect_same_bits(float got, float want, const char* label) {
  if (same_float_bits(got, want)) return;
  if (g_failures < 60) {
    std::printf("FAIL %s got=%.9g want=%.9g\n", label, got, want);
  }
  ++g_failures;
}

bool same_vec_bits(Vec3 a, Vec3 b) {
  return same_float_bits(a.x, b.x) && same_float_bits(a.y, b.y) &&
         same_float_bits(a.z, b.z);
}

bool same_snapshot_bits(const bo::ObsSnapshot& a, const bo::ObsSnapshot& b) {
  if (!same_vec_bits(a.ball.pos, b.ball.pos) ||
      !same_vec_bits(a.ball.vel, b.ball.vel) ||
      !same_vec_bits(a.ball.ang_vel, b.ball.ang_vel)) {
    return false;
  }
  for (int32_t k = 0; k < bo::kObsCars; ++k) {
    const bo::ObsCar& x = a.cars[k];
    const bo::ObsCar& y = b.cars[k];
    if (!same_vec_bits(x.pos, y.pos) || !same_vec_bits(x.vel, y.vel) ||
        !same_vec_bits(x.ang_vel, y.ang_vel) ||
        !same_vec_bits(x.basis.c0, y.basis.c0) ||
        !same_vec_bits(x.basis.c1, y.basis.c1) ||
        !same_vec_bits(x.basis.c2, y.basis.c2) ||
        !same_float_bits(x.boost, y.boost) || x.flags != y.flags ||
        !same_vec_bits(x.flip_rel_torque, y.flip_rel_torque) ||
        !same_float_bits(x.jump_time, y.jump_time) ||
        !same_float_bits(x.flip_time, y.flip_time) ||
        !same_float_bits(x.air_time, y.air_time) ||
        !same_float_bits(x.air_time_since_jump, y.air_time_since_jump) ||
        !same_float_bits(x.boosting_time, y.boosting_time) ||
        !same_float_bits(x.time_since_boosted, y.time_since_boosted) ||
        !same_float_bits(x.supersonic_time, y.supersonic_time) ||
        !same_float_bits(x.handbrake_val, y.handbrake_val) ||
        !same_float_bits(x.demo_respawn_timer, y.demo_respawn_timer)) {
      return false;
    }
  }
  for (int32_t i = 0; i < bo::kObsPads; ++i) {
    const bo::ObsPad& x = a.pads[i];
    const bo::ObsPad& y = b.pads[i];
    if (!same_vec_bits(x.pos, y.pos) || !same_float_bits(x.size, y.size) ||
        !same_float_bits(x.cooldown, y.cooldown) || x.flags != y.flags) {
      return false;
    }
  }
  for (int32_t p = 0; p < bo::kObsCars; ++p) {
    for (int32_t lag = 0; lag < bo::kObsMaxActionLags; ++lag) {
      for (int32_t c = 0; c < bo::kObsActionComponents; ++c) {
        if (!same_float_bits(a.prev_actions[p][lag][c],
                             b.prev_actions[p][lag][c])) {
          return false;
        }
      }
    }
  }
  return a.episode_steps == b.episode_steps &&
         a.total_steps == b.total_steps &&
         a.steps_since_touch == b.steps_since_touch;
}

float urand(std::mt19937& rng, float lo, float hi) {
  return std::uniform_real_distribution<float>(lo, hi)(rng);
}

bool coin(std::mt19937& rng) { return (rng() & 1u) != 0u; }

Vec3 rand_vec(std::mt19937& rng, float range) {
  return {urand(rng, -range, range), urand(rng, -range, range),
          urand(rng, -range, range)};
}

rsc::car::Mat3 random_basis(std::mt19937& rng) {
  const float yaw = urand(rng, -3.14159f, 3.14159f);
  const float pitch = urand(rng, -1.2f, 1.2f);
  const float roll = urand(rng, -3.14159f, 3.14159f);
  const rsc::Quat qy = rsc::quat_axis_angle({0.f, 0.f, 1.f}, yaw);
  const rsc::Quat qp = rsc::quat_axis_angle({0.f, 1.f, 0.f}, pitch);
  const rsc::Quat qr = rsc::quat_axis_angle({1.f, 0.f, 0.f}, roll);
  return rsc::car::mat_from_quat(rsc::quat_mul(qy, rsc::quat_mul(qp, qr)));
}

void randomize_car_state(rsc::car::State& c, std::mt19937& rng,
                         bool random_pose) {
  if (random_pose) {
    c.pos = rand_vec(rng, 40.f);
    c.pos.z = urand(rng, -4.f, 10.f);
    c.vel = rand_vec(rng, 45.f);
    c.ang_vel = rand_vec(rng, 6.f);
    c.basis = random_basis(rng);
  }
  c.is_on_ground = coin(rng);
  c.has_jumped = coin(rng);
  c.set_double_jumped(coin(rng));
  c.has_flipped = coin(rng);
  c.is_flipping = coin(rng);
  c.is_jumping = coin(rng);
  c.set_boosting(coin(rng));
  c.is_supersonic = coin(rng);
  c.set_auto_flip(coin(rng) ? (coin(rng) ? 1 : -1) : 0);
  c.world_contact = coin(rng);
  c.is_demoed = coin(rng);
  c.world_normal = rand_vec(rng, 1.f);
  c.auto_flip_timer = urand(rng, -1.f, 3.f);
  c.set_last_jump(coin(rng));
  c.flip_rel_torque = rand_vec(rng, 1.5f);
  c.jump_time = urand(rng, -0.5f, 2.f);
  c.flip_time = urand(rng, -0.5f, 2.f);
  c.air_time = urand(rng, -0.5f, 3.f);
  c.air_time_since_jump = urand(rng, -0.5f, 2.f);
  c.boost = urand(rng, -2.f, 105.f);
  c.time_since_boosted = urand(rng, -0.5f, 4.f);
  c.boosting_time = urand(rng, -0.5f, 4.f);
  c.supersonic_time = urand(rng, -0.5f, 4.f);
  c.handbrake_val = urand(rng, -0.5f, 1.5f);
  c.demo_respawn_timer = urand(rng, -0.5f, 4.f);
  c.last_extra_tick = rng();
  c.car_contact_id = static_cast<int8_t>(rng() & 0xFFu);
  c.car_contact_cooldown = urand(rng, -0.1f, 0.5f);
  c.steer_angle = urand(rng, -0.6f, 0.6f);
  c.engine_force = urand(rng, -1000.f, 1000.f);
  c.brake = urand(rng, 0.f, 1.f);
  for (int32_t w = 0; w < 4; ++w) {
    c.wheels[w].lat_friction = urand(rng, 0.f, 2.f);
    c.wheels[w].long_friction = urand(rng, 0.f, 2.f);
    c.wheels[w].extra_pushback = urand(rng, -0.01f, 0.01f);
  }
}

rsc::env::Arena1v1 random_arena(std::mt19937& rng, uint32_t seed,
                                bool kickoff) {
  rsc::env::Arena1v1 a;
  rsc::env::reset_1v1_kickoff(a, seed);
  if (!kickoff) {
    a.ball.pos = rand_vec(rng, 40.f);
    a.ball.pos.z = urand(rng, 0.f, 12.f);
    a.ball.vel = rand_vec(rng, 50.f);
    a.ball.ang_vel = rand_vec(rng, 7.f);
  } else {
    a.ball.vel = rand_vec(rng, 3.f);
    a.ball.ang_vel = rand_vec(rng, 2.f);
  }
  for (int32_t k = 0; k < 2; ++k) {
    randomize_car_state(a.cars[k], rng, !kickoff);
    if (kickoff) {
      a.cars[k].vel = rand_vec(rng, 5.f);
      a.cars[k].ang_vel = rand_vec(rng, 1.f);
      a.cars[k].boost = urand(rng, 0.f, 100.f);
    }
  }
  for (int32_t i = 0; i < rsc::pads::kNumPads; ++i) {
    a.pads.cooldown[i] = (rng() % 5u) == 0u ? 0.f : urand(rng, 0.f, 10.f);
    a.pads.prev_locked[i] = static_cast<uint8_t>(rng() & 3u);
  }
  a.tick = rng();
  a.rng_state = rng() != 0u ? rng() : 1u;
  for (int32_t k = 0; k < 2; ++k) {
    a.goal = static_cast<int32_t>(rng() % 3u) - 1;
    a.touch[k] = static_cast<int32_t>(rng() % 17u);
    a.bump[k] = static_cast<int32_t>(rng() % 11u);
    a.demo[k] = static_cast<int32_t>(rng() % 7u);
    a.pickup[k] = static_cast<int32_t>(rng() % 13u);
  }
  return a;
}

void verify_snapshot_ball_cars(const rsc::env::Arena1v1& a,
                               const bo::ObsSnapshot& s, const char* label) {
  expect_true(same_vec_bits(s.ball.pos, a.ball.pos * rsc::kBtToUu), label);
  expect_true(same_vec_bits(s.ball.vel, a.ball.vel * rsc::kBtToUu), label);
  expect_true(same_vec_bits(s.ball.ang_vel, a.ball.ang_vel), label);
  for (int32_t k = 0; k < 2; ++k) {
    const rsc::car::State& c = a.cars[k];
    const bo::ObsCar& o = s.cars[k];
    expect_true(same_vec_bits(o.pos, c.pos * rsc::kBtToUu), label);
    expect_true(same_vec_bits(o.vel, c.vel * rsc::kBtToUu), label);
    expect_true(same_vec_bits(o.ang_vel, c.ang_vel), label);
    expect_true(same_vec_bits(o.basis.c0, c.basis.c0), label);
    expect_true(same_vec_bits(o.basis.c1, c.basis.c1), label);
    expect_true(same_vec_bits(o.basis.c2, c.basis.c2), label);
    expect_true(same_float_bits(o.boost, c.boost), label);
    expect_true(same_vec_bits(o.flip_rel_torque, c.flip_rel_torque), label);
    expect_true(same_float_bits(o.jump_time, c.jump_time), label);
    expect_true(same_float_bits(o.flip_time, c.flip_time), label);
    expect_true(same_float_bits(o.air_time, c.air_time), label);
    expect_true(same_float_bits(o.air_time_since_jump, c.air_time_since_jump),
                label);
    expect_true(same_float_bits(o.boosting_time, c.boosting_time), label);
    expect_true(same_float_bits(o.time_since_boosted, c.time_since_boosted),
                label);
    expect_true(same_float_bits(o.supersonic_time, c.supersonic_time), label);
    expect_true(same_float_bits(o.handbrake_val, c.handbrake_val), label);
    expect_true(same_float_bits(o.demo_respawn_timer, c.demo_respawn_timer),
                label);
    uint32_t flags = 0;
    if (c.is_on_ground) flags |= bo::kCarFlagOnGround;
    if (c.is_demoed) flags |= bo::kCarFlagDemoed;
    if (c.has_jumped) flags |= bo::kCarFlagHasJumped;
    if (c.has_double_jumped()) flags |= bo::kCarFlagHasDoubleJumped;
    if (c.has_flipped) flags |= bo::kCarFlagHasFlipped;
    if (c.is_flipping) flags |= bo::kCarFlagIsFlipping;
    if (c.is_jumping) flags |= bo::kCarFlagIsJumping;
    if (c.is_supersonic) flags |= bo::kCarFlagIsSupersonic;
    if (c.is_boosting()) flags |= bo::kCarFlagIsBoosting;
    if (c.world_contact) flags |= bo::kCarFlagWorldContact;
    expect_int(o.flags, flags, label);
  }
}

void verify_snapshot_pads(const rsc::env::Arena1v1& a, const bo::ObsSnapshot& s,
                          const char* label) {
  const rsc::pads::PadLayout layout = rsc::pads::make_pad_layout();
  for (int32_t i = 0; i < bo::kObsPads; ++i) {
    const bo::ObsPad& p = s.pads[i];
    expect_true(same_vec_bits(p.pos, layout.pos_uu[i]), label);
    expect_true(same_float_bits(p.size, i < rsc::pads::kNumBig ? 1.0f : 0.12f),
                label);
    expect_true(same_float_bits(p.cooldown, a.pads.cooldown[i]), label);
    uint32_t flags = 0;
    if (a.pads.cooldown[i] == 0.f) flags |= bo::kPadFlagActive;
    if (rsc::pads::is_big(i)) flags |= bo::kPadFlagBig;
    expect_int(p.flags, flags, label);
  }
}

void verify_snapshot_history(const bo::ObsSnapshot& s,
                             const rsc::env::RlStateSoa* state, int32_t arena,
                             const char* label) {
  if (state == nullptr) {
    for (int32_t p = 0; p < 2; ++p) {
      for (int32_t lag = 0; lag < bo::kObsMaxActionLags; ++lag) {
        for (int32_t c = 0; c < bo::kObsActionComponents; ++c) {
          expect_true(same_float_bits(s.prev_actions[p][lag][c], 0.f), label);
        }
      }
    }
    return;
  }
  const rsc::env::RlStateSoaView view = rsc::env::rl_state_view(*state, arena);
  for (int32_t p = 0; p < 2; ++p) {
    for (int32_t lag = 0; lag < bo::kObsMaxActionLags; ++lag) {
      for (int32_t c = 0; c < bo::kObsActionComponents; ++c) {
        expect_true(same_float_bits(s.prev_actions[p][lag][c],
                                    view.prev_action(p, lag, c)),
                    label);
      }
    }
  }
}

void set_random_prev_actions(std::mt19937& rng, rsc::env::RlStateSoa& soa,
                             int32_t arena) {
  rsc::env::RlStateSoaView view = rsc::env::rl_state_view(soa, arena);
  for (int32_t p = 0; p < 2; ++p) {
    for (int32_t lag = 0; lag < bo::kObsMaxActionLags; ++lag) {
      for (int32_t c = 0; c < bo::kObsActionComponents; ++c) {
        view.set_prev_action(p, lag, c, urand(rng, -2.5f, 2.5f));
      }
    }
  }
  view.set_steps_since_touch(static_cast<int32_t>(rng() % 100000));
}

void test_snapshot_parity_randomized() {
  const int32_t cap = 3;
  for (int trial = 0; trial < 48; ++trial) {
    std::mt19937 rng(static_cast<uint32_t>(1000 + trial));
    const int32_t arena = trial % cap;
    const bool kickoff = (trial % 2) == 0;
    const rsc::env::Arena1v1 a =
        random_arena(rng, static_cast<uint32_t>(trial + 7), kickoff);
    std::vector<uint32_t> arena_words(
        static_cast<size_t>(rsc::env::kArena1v1Words) * cap, 0xA5A5A5A5u);
    rsc::env::Arena1v1Soa arena_soa{arena_words.data(), cap};
    rsc::env::store_arena1v1(arena_soa, arena, a);
    std::vector<uint32_t> rl_words(
        static_cast<size_t>(rsc::env::soa::kRlStateWords) * cap, 0x5A5A5A5Au);
    rsc::env::RlStateSoa rl_soa{rl_words.data(), cap};
    const bool use_state = (trial % 7) != 0;
    int32_t want_steps_since_touch = 0;
    if (use_state) {
      set_random_prev_actions(rng, rl_soa, arena);
      want_steps_since_touch =
          rsc::env::rl_state_view(rl_soa, arena).steps_since_touch();
    }
    const int32_t episode_steps =
        (trial % 5) == 0 ? 0 : static_cast<int32_t>(rng() % 19);
    const int32_t total_steps = static_cast<int32_t>(rng() % 100000);
    bo::ObsSnapshot host{};
    bo::ObsSnapshot soa_out{};
    rl::fill_obs_snapshot(a, use_state ? &rl_soa : nullptr, arena,
                          episode_steps, total_steps, host);
    rl::fill_obs_snapshot_soa(arena_soa, use_state ? &rl_soa : nullptr, arena,
                              episode_steps, total_steps, soa_out);
    expect_true(same_snapshot_bits(host, soa_out), "snapshot_host_soa_bitwise");
    expect_int(host.episode_steps, episode_steps, "snapshot_episode_steps");
    expect_int(host.total_steps, total_steps, "snapshot_total_steps");
    expect_int(host.steps_since_touch, want_steps_since_touch,
               "snapshot_steps_since_touch");
    verify_snapshot_ball_cars(a, host, "snapshot_direct_ball_cars");
    verify_snapshot_pads(a, host, "snapshot_direct_pads");
    verify_snapshot_history(host, use_state ? &rl_soa : nullptr, arena,
                            "snapshot_direct_history");
    if (use_state) {
      const rsc::env::RlStateSoaView view =
          rsc::env::rl_state_view(rl_soa, arena);
      const bo::ObsSnapshot& s = host;
      for (int32_t p = 0; p < 2; ++p) {
        expect_true(same_vec_bits(s.cars[p].pos, a.cars[p].pos * rsc::kBtToUu),
                    "snapshot_direct_car_pos");
        expect_true(
            same_float_bits(s.prev_actions[p][0][3], view.prev_action(p, 0, 3)),
            "snapshot_prev_lag0");
      }
    }
  }
}

void verify_episode_ellipsis() {
  std::mt19937 rng(4242);
  rsc::env::Arena1v1 a = random_arena(rng, 33, false);
  std::vector<uint32_t> rl_words(
      static_cast<size_t>(rsc::env::soa::kRlStateWords), 0u);
  rsc::env::RlStateSoa rl_soa{rl_words.data(), 1};
  rsc::env::RlStateSoaView view = rsc::env::rl_state_view(rl_soa, 0);
  for (int32_t p = 0; p < 2; ++p) {
    for (int32_t lag = 0; lag < 4; ++lag) {
      for (int32_t c = 0; c < 8; ++c) {
        view.set_prev_action(p, lag, c,
                             static_cast<float>(p * 100 + lag * 10 + c + 1));
      }
    }
  }
  rl::ObsSpec spec;
  spec.outputs.push_back(
      rl::make_output_spec("hist", rl::OutputLayout::kActionHistory,
                           rl::make_output_dimension({2, 4, 8})));
  rl::ActionHistorySection section;
  section.output_id = 0;
  section.lags = 4;
  section.scope = rl::PlayerScope::kPerPlayer;
  section.reset_on_done = true;
  spec.sections.emplace_back(section);
  auto lowered = rl::lower_obs_spec(spec);
  expect_true(lowered.has_value(), "history_ellipsis_lower_ok");
  if (!lowered.has_value()) return;
  expect_int(lowered->action_histories.size(), 1, "history_desc_count");
  for (int32_t ep : {0, 1, 2, 4}) {
    bo::ObsSnapshot snapshot{};
    rl::fill_obs_snapshot(a, &rl_soa, 0, ep, 777, snapshot);
    float out[2][32];
    for (int32_t p = 0; p < 2; ++p) {
      for (float& v : out[p]) v = -9.f;
    }
    bo::ObsOutputView view_out{&out[0][0], 32, 32};
    const bo::ObsSectionList list = lowered->view();
    bo::evaluate_obs_spec(list, snapshot, &view_out, 1);
    for (int32_t p = 0; p < 2; ++p) {
      for (int32_t lag = 0; lag < 4; ++lag) {
        for (int32_t c = 0; c < 8; ++c) {
          const float want = lag < ep ? snapshot.prev_actions[p][lag][c] : 0.f;
          expect_true(same_float_bits(out[p][lag * 8 + c], want),
                      "history_episode_ellipsis");
        }
      }
    }
    const float got =
        bo::eval_property_at(snapshot, bo::ObsSource::kPrevAction,
                             bo::ObsProperty::kPrevAction, 1, 0, 0, 5);
    expect_true(
        same_float_bits(got, ep > 0 ? snapshot.prev_actions[1][0][5] : 0.f),
        "history_property_episode_ellipsis");
  }
}

void append_raw_ball(const bo::ObsBall& b, float*& out) {
  *out++ = b.pos.x;
  *out++ = b.pos.y;
  *out++ = b.pos.z;
  *out++ = b.vel.x;
  *out++ = b.vel.y;
  *out++ = b.vel.z;
  *out++ = b.ang_vel.x;
  *out++ = b.ang_vel.y;
  *out++ = b.ang_vel.z;
}

void append_raw_car(const bo::ObsCar& c, float*& out) {
  *out++ = c.pos.x;
  *out++ = c.pos.y;
  *out++ = c.pos.z;
  *out++ = c.vel.x;
  *out++ = c.vel.y;
  *out++ = c.vel.z;
  *out++ = c.basis.c0.x;
  *out++ = c.basis.c0.y;
  *out++ = c.basis.c0.z;
  *out++ = c.basis.c2.x;
  *out++ = c.basis.c2.y;
  *out++ = c.basis.c2.z;
  *out++ = c.ang_vel.x;
  *out++ = c.ang_vel.y;
  *out++ = c.ang_vel.z;
  *out++ = c.boost;
  *out++ = (c.flags & bo::kCarFlagDemoed) != 0u ? 1.f : 0.f;
  *out++ = (c.flags & bo::kCarFlagOnGround) != 0u ? 1.f : 0.f;
  *out++ = bo::car_has_flip_or_jump(c) ? 1.f : 0.f;
}

void rawflat_reference(const bo::ObsSnapshot& s, int32_t player,
                       float out[81]) {
  float* dst = out;
  append_raw_ball(s.ball, dst);
  append_raw_car(s.cars[player], dst);
  append_raw_car(s.cars[1 - player], dst);
  for (int32_t i = 0; i < bo::kObsPads; ++i) *dst++ = s.pads[i].cooldown;
}

void test_raw_flat_profile() {
  rl::ObsSpec spec = rl::make_raw_flat_obs_spec();
  auto valid = rl::validate_obs_spec(spec);
  expect_true(valid.has_value(), "raw_flat_spec_valid");
  auto lowered = rl::lower_obs_spec(spec);
  expect_true(lowered.has_value(), "raw_flat_lower_ok");
  if (!lowered.has_value()) return;
  expect_int(lowered->outputs.size(), 1, "raw_flat_output_count");
  expect_int(lowered->scalar_blocks.size(), 1, "raw_flat_scalar_count");
  if (!lowered->outputs.empty()) {
    const rl::LoweredObsOutput& out = lowered->outputs[0];
    expect_true(out.layout == rl::OutputLayout::kScalarFlat, "raw_flat_layout");
    expect_int(out.rank, 2, "raw_flat_rank");
    expect_int(out.sizes[0], 2, "raw_flat_shape0");
    expect_int(out.sizes[1], 81, "raw_flat_shape1");
    expect_int(out.scope_players, 2, "raw_flat_scope");
    expect_int(out.per_player_elements, 81, "raw_flat_per_player");
    expect_int(out.env_elements, 162, "raw_flat_env_elements");
  }
  expect_int(lowered->env_numel, 162, "raw_flat_env_numel");
  if (!lowered->scalar_blocks.empty()) {
    expect_int(lowered->scalar_blocks[0].field_count, 81,
               "raw_flat_field_count");
  }
  const int64_t arena_count = 3;
  expect_int(lowered->total_arena_floats(arena_count), 3 * 162,
             "raw_flat_total_floats");
  std::vector<float> buffer(
      static_cast<size_t>(lowered->total_arena_floats(arena_count)), -777.f);
  std::vector<bo::ObsOutputView> views(
      static_cast<size_t>(arena_count * lowered->outputs.size()));
  std::array<int64_t, 1> offsets{};
  rl::make_obs_output_views(*lowered, buffer.data(), arena_count, views.data(),
                            offsets.data());
  expect_int(offsets[0], 0, "raw_flat_offset");
  std::vector<bo::ObsSnapshot> snapshots(static_cast<size_t>(arena_count));
  std::mt19937 rng(99);
  for (int64_t a = 0; a < arena_count; ++a) {
    rsc::env::Arena1v1 arena =
        random_arena(rng, static_cast<uint32_t>(500 + a), (a % 2) == 0);
    rl::fill_obs_snapshot(arena, nullptr, static_cast<int32_t>(a),
                          static_cast<int32_t>(a + 2), 1000 + a,
                          snapshots[static_cast<size_t>(a)]);
    const bo::ObsOutputView& v =
        views[static_cast<size_t>(a * lowered->outputs.size())];
    expect_true(v.data == buffer.data() + a * 162, "raw_flat_arena_view");
    expect_int(v.width, 81, "raw_flat_view_width");
    expect_int(v.player_stride, 81, "raw_flat_view_stride");
  }
  for (int64_t a = 0; a < arena_count; ++a) {
    const bo::ObsSnapshot& snapshot = snapshots[static_cast<size_t>(a)];
    bo::evaluate_obs_spec(
        lowered->view(), snapshot,
        &views[static_cast<size_t>(a * lowered->outputs.size())], 1);
    for (int32_t p = 0; p < 2; ++p) {
      float ref[81];
      rawflat_reference(snapshot, p, ref);
      const float* got =
          views[static_cast<size_t>(a * lowered->outputs.size())].data + p * 81;
      for (int32_t i = 0; i < 81; ++i) {
        expect_true(same_float_bits(got[i], ref[i]), "raw_flat_feature_exact");
      }
    }
  }
}

constexpr float kNextoBoostLocs[34][3] = {
    {0.0f, -4240.0f, 70.0f},     {-1792.0f, -4184.0f, 70.0f},
    {1792.0f, -4184.0f, 70.0f},  {-3072.0f, -4096.0f, 73.0f},
    {3072.0f, -4096.0f, 73.0f},  {-940.0f, -3308.0f, 70.0f},
    {940.0f, -3308.0f, 70.0f},   {0.0f, -2816.0f, 70.0f},
    {-3584.0f, -2484.0f, 70.0f}, {3584.0f, -2484.0f, 70.0f},
    {-1788.0f, -2300.0f, 70.0f}, {1788.0f, -2300.0f, 70.0f},
    {-2048.0f, -1036.0f, 70.0f}, {0.0f, -1024.0f, 70.0f},
    {2048.0f, -1036.0f, 70.0f},  {-3584.0f, 0.0f, 73.0f},
    {-1024.0f, 0.0f, 70.0f},     {1024.0f, 0.0f, 70.0f},
    {3584.0f, 0.0f, 73.0f},      {-2048.0f, 1036.0f, 70.0f},
    {0.0f, 1024.0f, 70.0f},      {2048.0f, 1036.0f, 70.0f},
    {-1788.0f, 2300.0f, 70.0f},  {1788.0f, 2300.0f, 70.0f},
    {-3584.0f, 2484.0f, 70.0f},  {3584.0f, 2484.0f, 70.0f},
    {0.0f, 2816.0f, 70.0f},      {-940.0f, 3310.0f, 70.0f},
    {940.0f, 3308.0f, 70.0f},    {-3072.0f, 4096.0f, 73.0f},
    {3072.0f, 4096.0f, 73.0f},   {-1792.0f, 4184.0f, 70.0f},
    {1792.0f, 4184.0f, 70.0f},   {0.0f, 4240.0f, 70.0f}};

constexpr float kNextoInvert[24] = {
    1.f,  1.f, 1.f,  1.f,  1.f, -1.f, -1.f, 1.f, -1.f, -1.f, 1.f, -1.f,
    -1.f, 1.f, -1.f, -1.f, 1.f, -1.f, -1.f, 1.f, 1.f,  1.f,  1.f, 1.f};

constexpr float kNextoNorm[24] = {
    1.f,    1.f,    1.f,    1.f,  1.f, 2300.f, 2300.f, 2300.f,
    2300.f, 2300.f, 2300.f, 1.f,  1.f, 1.f,    1.f,    1.f,
    1.f,    5.5f,   5.5f,   5.5f, 1.f, 1.f,    1.f,    1.f};

void build_nexto_pad_map(const float locs[34][3],
                         const rsc::pads::PadLayout& layout, int out[34]) {
  for (int32_t k = 0; k < 34; ++k) {
    float best_d = 1e30f;
    int32_t best_j = 0;
    for (int32_t j = 0; j < 34; ++j) {
      const float dx = layout.pos_uu[j].x - locs[k][0];
      const float dy = layout.pos_uu[j].y - locs[k][1];
      const float d = dx * dx + dy * dy;
      if (d < best_d) {
        best_d = d;
        best_j = j;
      }
    }
    out[k] = best_j;
  }
}

bool nexto_has_flip_or_jump(const bo::ObsCar& car) {
  const bool on_ground = (car.flags & bo::kCarFlagOnGround) != 0u;
  const bool can_flip = (car.flags & bo::kCarFlagHasDoubleJumped) == 0u &&
                        (car.flags & bo::kCarFlagHasFlipped) == 0u &&
                        car.air_time_since_jump < 1.25f;
  return on_ground || can_flip;
}

void nexto_fill_car_row(float* row, const bo::ObsCar& c, bool is_self,
                        int team) {
  row[0] = is_self ? 1.f : 0.f;
  row[1] = team == 0 ? 1.f : 0.f;
  row[2] = team == 1 ? 1.f : 0.f;
  row[5] = c.pos.x;
  row[6] = c.pos.y;
  row[7] = c.pos.z;
  row[8] = c.vel.x;
  row[9] = c.vel.y;
  row[10] = c.vel.z;
  row[11] = c.basis.c0.x;
  row[12] = c.basis.c0.y;
  row[13] = c.basis.c0.z;
  row[14] = c.basis.c2.x;
  row[15] = c.basis.c2.y;
  row[16] = c.basis.c2.z;
  row[17] = c.ang_vel.x;
  row[18] = c.ang_vel.y;
  row[19] = c.ang_vel.z;
  row[20] = c.boost / 100.f;
  row[21] = (c.flags & bo::kCarFlagDemoed) != 0u ? 1.f : 0.f;
  row[22] = (c.flags & bo::kCarFlagOnGround) != 0u ? 1.f : 0.f;
  row[23] = nexto_has_flip_or_jump(c) ? 1.f : 0.f;
}

void nexto_fill_ball_row(float* row, const bo::ObsBall& b) {
  row[3] = 1.f;
  row[5] = b.pos.x;
  row[6] = b.pos.y;
  row[7] = b.pos.z;
  row[8] = b.vel.x;
  row[9] = b.vel.y;
  row[10] = b.vel.z;
  row[17] = b.ang_vel.x;
  row[18] = b.ang_vel.y;
  row[19] = b.ang_vel.z;
}

void nexto_fill_pad_rows(float* kv, const bo::ObsSnapshot& s,
                         const int pad_map[34]) {
  for (int32_t k = 0; k < 34; ++k) {
    const bo::ObsPad& pad = s.pads[pad_map[k]];
    float* row = kv + (3 + k) * 24;
    row[4] = 1.f;
    row[5] = pad.pos.x;
    row[6] = pad.pos.y;
    row[7] = pad.pos.z;
    row[20] = pad.size;
    row[21] = (pad.flags & bo::kPadFlagActive) != 0u ? 1.f : 0.f;
  }
}

void nexto_mirror_normalize(float* kv, int32_t p_idx) {
  if (p_idx == 1) {
    for (int32_t s = 0; s < 37; ++s) {
      float* row = kv + s * 24;
      for (int32_t j = 0; j < 24; ++j) row[j] *= kNextoInvert[j];
      std::swap(row[1], row[2]);
    }
  }
  for (int32_t s = 0; s < 37; ++s) {
    float* row = kv + s * 24;
    for (int32_t j = 0; j < 24; ++j) row[j] /= kNextoNorm[j];
  }
}

void nexto_yaw_localize(float* kv, float qpx, float qpy, float qpz, float ct,
                        float st) {
  for (int32_t s = 0; s < 37; ++s) {
    float* row = kv + s * 24;
    row[5] -= qpx;
    row[6] -= qpy;
    row[7] -= qpz;
    for (int32_t base : {5, 8, 11, 14, 17}) {
      const float x = row[base];
      const float y = row[base + 1];
      row[base] = ct * x - st * y;
      row[base + 1] = st * x + ct * y;
    }
  }
}

void nexto_reference(const bo::ObsSnapshot& s, const int pad_map[34],
                     int32_t p_idx, float q[32], float kv[37 * 24]) {
  std::memset(kv, 0, 37 * 24 * sizeof(float));
  std::memset(q, 0, 32 * sizeof(float));
  nexto_fill_car_row(kv + 0 * 24, s.cars[0], p_idx == 0, 0);
  nexto_fill_car_row(kv + 1 * 24, s.cars[1], p_idx == 1, 1);
  nexto_fill_ball_row(kv + 2 * 24, s.ball);
  nexto_fill_pad_rows(kv, s, pad_map);
  nexto_mirror_normalize(kv, p_idx);
  std::memcpy(q, kv + p_idx * 24, 24 * sizeof(float));
  for (int32_t j = 0; j < 8; ++j) q[24 + j] = s.prev_actions[p_idx][0][j];
  const float qpx = q[5];
  const float qpy = q[6];
  const float qpz = q[7];
  const float theta = std::atan2(q[11], q[12]);
  const float ct = std::cos(theta);
  const float st = std::sin(theta);
  nexto_yaw_localize(kv, qpx, qpy, qpz, ct, st);
}

void test_nexto_profile() {
  rl::ObsSpec spec = rl::make_nexto_obs_spec();
  auto valid = rl::validate_obs_spec(spec);
  expect_true(valid.has_value(), "nexto_spec_valid");
  auto lowered = rl::lower_obs_spec(spec);
  expect_true(lowered.has_value(), "nexto_lower_ok");
  if (!lowered.has_value()) return;
  expect_int(lowered->outputs.size(), 2, "nexto_output_count");
  expect_int(lowered->scalar_blocks.size(), 1, "nexto_scalar_count");
  expect_int(lowered->action_histories.size(), 1, "nexto_history_count");
  expect_int(lowered->entity_tokens.size(), 3, "nexto_entity_count");
  expect_int(lowered->pad_tokens.size(), 1, "nexto_pad_count");
  if (lowered->outputs.size() == 2) {
    const rl::LoweredObsOutput& qout = lowered->outputs[0];
    expect_true(qout.layout == rl::OutputLayout::kScalarFlat, "nexto_q_layout");
    expect_int(qout.rank, 2, "nexto_q_rank");
    expect_int(qout.sizes[0], 2, "nexto_q_shape0");
    expect_int(qout.sizes[1], 32, "nexto_q_shape1");
    expect_int(qout.per_player_elements, 32, "nexto_q_per_player");
    expect_int(qout.env_elements, 64, "nexto_q_env");
    const rl::LoweredObsOutput& kvout = lowered->outputs[1];
    expect_true(kvout.layout == rl::OutputLayout::kEntityToken,
                "nexto_kv_layout");
    expect_int(kvout.rank, 3, "nexto_kv_rank");
    expect_int(kvout.sizes[0], 2, "nexto_kv_shape0");
    expect_int(kvout.sizes[1], 37, "nexto_kv_shape1");
    expect_int(kvout.sizes[2], 24, "nexto_kv_shape2");
    expect_int(kvout.per_player_elements, 37 * 24, "nexto_kv_per_player");
    expect_int(kvout.env_elements, 2 * 37 * 24, "nexto_kv_env");
  }
  expect_int(lowered->env_numel, 64 + 2 * 37 * 24, "nexto_env_numel");
  int pad_map[34];
  const rsc::pads::PadLayout layout = rsc::pads::make_pad_layout();
  build_nexto_pad_map(kNextoBoostLocs, layout, pad_map);
  expect_int(lowered->pad_tokens.size(), 1, "nexto_pad_descriptor");
  if (!lowered->pad_tokens.empty()) {
    const bo::PadTokenSection& pad = lowered->pad_tokens[0];
    expect_int(pad.start, 72, "nexto_pad_start");
    expect_int(pad.stride, 24, "nexto_pad_stride");
    for (int32_t k = 0; k < 34; ++k) {
      expect_int(pad.pad_order[k], pad_map[k], "nexto_pad_order");
    }
    bool identity = true;
    for (int32_t k = 0; k < 34; ++k) {
      if (pad_map[k] != k) identity = false;
    }
    expect_true(!identity, "nexto_pad_order_not_identity");
  }
  const int64_t arena_count = 3;
  expect_int(lowered->total_arena_floats(arena_count),
             arena_count * (64 + 2 * 37 * 24), "nexto_total_floats");
  std::vector<float> buffer(
      static_cast<size_t>(lowered->total_arena_floats(arena_count)), -555.f);
  std::vector<bo::ObsOutputView> views(
      static_cast<size_t>(arena_count * lowered->outputs.size()));
  std::array<int64_t, 2> offsets{};
  rl::make_obs_output_views(*lowered, buffer.data(), arena_count, views.data(),
                            offsets.data());
  expect_int(offsets[0], 0, "nexto_offset_q");
  expect_int(offsets[1], arena_count * 64, "nexto_offset_kv");
  for (int64_t a = 1; a < arena_count; ++a) {
    expect_true(
        views[static_cast<size_t>(a * 2)].data == buffer.data() + a * 64,
        "nexto_q_view_arena");
    expect_true(views[static_cast<size_t>(a * 2 + 1)].data ==
                    buffer.data() + offsets[1] + a * 2 * 37 * 24,
                "nexto_kv_view_arena");
  }
  std::mt19937 rng(2025);
  float max_diff = 0.f;
  for (int32_t arena = 0; arena < arena_count; ++arena) {
    rsc::env::Arena1v1 raw =
        random_arena(rng, static_cast<uint32_t>(70 + arena), arena == 1);
    std::vector<uint32_t> rl_words(
        static_cast<size_t>(rsc::env::soa::kRlStateWords), 0xABu);
    rsc::env::RlStateSoa rl_soa{rl_words.data(), 1};
    set_random_prev_actions(rng, rl_soa, 0);
    bo::ObsSnapshot snapshot{};
    rl::fill_obs_snapshot(raw, &rl_soa, 0, arena + 1, 100 + arena, snapshot);
    bo::evaluate_obs_spec(lowered->view(), snapshot,
                          &views[static_cast<size_t>(arena * 2)], 2);
    const float* q_got = views[static_cast<size_t>(arena * 2)].data;
    const float* kv_got = views[static_cast<size_t>(arena * 2 + 1)].data;
    for (int32_t p = 0; p < 2; ++p) {
      float q_ref[32];
      float kv_ref[37 * 24];
      nexto_reference(snapshot, pad_map, p, q_ref, kv_ref);
      for (int32_t i = 0; i < 32; ++i) {
        const float d = std::fabs(q_got[p * 32 + i] - q_ref[i]);
        if (d > max_diff) max_diff = d;
      }
      for (int32_t i = 0; i < 37 * 24; ++i) {
        const float d = std::fabs(kv_got[p * 37 * 24 + i] - kv_ref[i]);
        if (d > max_diff) max_diff = d;
      }
      expect_near(kv_got[p * 37 * 24 + p * 24 + 5], 0.f, 1e-4f,
                  "nexto_kv_self_origin_zero");
      expect_true(q_got[p * 32 + 5] != 0.f, "nexto_q_self_pos_nonzero");
    }
  }
  std::printf("nexto_qkv_max_abs_diff=%.9g\n", max_diff);
  expect_true(max_diff <= 1e-5f, "nexto_qkv_tolerance_1e-5");
}

void pack_nexto_kv(const float* kv, float* kvp) {
  std::memcpy(kvp, kv, 3 * 24 * sizeof(float));
  constexpr int32_t kPadFields[5] = {5, 6, 7, 20, 21};
  for (int32_t k = 0; k < 34; ++k) {
    for (int32_t f = 0; f < 5; ++f) {
      kvp[72 + k * 5 + f] = kv[(3 + k) * 24 + kPadFields[f]];
    }
  }
}

void test_nexto_packed_profile() {
  const rl::ObsSpec spec = rl::make_nexto_packed_obs_spec();
  expect_true(rl::validate_obs_spec(spec).has_value(),
              "nexto_packed_spec_valid");
  auto lowered = rl::lower_obs_spec(spec);
  expect_true(lowered.has_value(), "nexto_packed_lower_ok");
  if (!lowered.has_value()) return;
  expect_int(lowered->outputs.size(), 2, "nexto_packed_output_count");
  expect_int(lowered->output_names.size(), 2, "nexto_packed_name_count");
  if (lowered->output_names.size() == 2) {
    expect_true(lowered->output_names[0] == "q", "nexto_packed_name_q");
    expect_true(lowered->output_names[1] == "kvp", "nexto_packed_name_kvp");
  }
  expect_int(lowered->scalar_blocks.size(), 3, "nexto_packed_scalar_count");
  expect_int(lowered->action_histories.size(), 1,
             "nexto_packed_history_count");
  expect_int(lowered->entity_tokens.size(), 0, "nexto_packed_entity_count");
  expect_int(lowered->pad_tokens.size(), 0, "nexto_packed_pad_count");
  if (lowered->outputs.size() == 2) {
    const rl::LoweredObsOutput& qout = lowered->outputs[0];
    expect_true(qout.layout == rl::OutputLayout::kScalarFlat,
                "nexto_packed_q_layout");
    expect_int(qout.rank, 2, "nexto_packed_q_rank");
    expect_int(qout.sizes[0], 2, "nexto_packed_q_shape0");
    expect_int(qout.sizes[1], 32, "nexto_packed_q_shape1");
    expect_int(qout.per_player_elements, 32, "nexto_packed_q_per_player");
    expect_int(qout.env_elements, 64, "nexto_packed_q_env");
    const rl::LoweredObsOutput& kvpout = lowered->outputs[1];
    expect_true(kvpout.layout == rl::OutputLayout::kScalarFlat,
                "nexto_packed_kvp_layout");
    expect_int(kvpout.rank, 2, "nexto_packed_kvp_rank");
    expect_int(kvpout.sizes[0], 2, "nexto_packed_kvp_shape0");
    expect_int(kvpout.sizes[1], 242, "nexto_packed_kvp_shape1");
    expect_int(kvpout.per_player_elements, 242,
               "nexto_packed_kvp_per_player");
    expect_int(kvpout.env_elements, 484, "nexto_packed_kvp_env");
  }
  expect_int(lowered->env_numel, 64 + 2 * 242, "nexto_packed_env_numel");
  bool seen[242] = {};
  int32_t kvp_sections = 0;
  for (const bo::ScalarBlockSection& section : lowered->scalar_blocks) {
    expect_true(section.field_count >= 1 &&
                    section.field_count <= bo::kObsMaxScalarFields,
                "nexto_packed_scalar_fields_limit");
    if (section.output_id != 1) continue;
    expect_int(section.start, kvp_sections == 0 ? 0 : 128,
               "nexto_packed_kvp_section_start");
    expect_int(section.field_count, kvp_sections == 0 ? 128 : 114,
               "nexto_packed_kvp_section_fields");
    for (int32_t i = 0; i < section.field_count; ++i) {
      const int32_t index = section.start + i;
      if (index >= 0 && index < 242) {
        expect_true(!seen[index], "nexto_packed_kvp_overlap");
        seen[index] = true;
      }
    }
    ++kvp_sections;
  }
  expect_int(kvp_sections, 2, "nexto_packed_kvp_section_count");
  bool all_covered = true;
  for (bool bit : seen) {
    if (!bit) all_covered = false;
  }
  expect_true(all_covered, "nexto_packed_scalar_coverage");
  const int64_t arena_count = 3;
  expect_int(lowered->total_arena_floats(arena_count),
             arena_count * (64 + 2 * 242),
             "nexto_packed_total_floats");
  std::vector<float> buffer(
      static_cast<size_t>(lowered->total_arena_floats(arena_count)), -555.f);
  std::vector<bo::ObsOutputView> views(
      static_cast<size_t>(arena_count * lowered->outputs.size()));
  std::array<int64_t, 2> offsets{};
  rl::make_obs_output_views(*lowered, buffer.data(), arena_count, views.data(),
                            offsets.data());
  expect_int(offsets[0], 0, "nexto_packed_offset_q");
  expect_int(offsets[1], arena_count * 64, "nexto_packed_offset_kvp");
  auto nexto_lowered = rl::lower_obs_spec(rl::make_nexto_obs_spec());
  expect_true(nexto_lowered.has_value(), "nexto_packed_base_nexto_lower");
  if (!nexto_lowered.has_value()) return;
  std::vector<float> nexto_buffer(
      static_cast<size_t>(nexto_lowered->total_arena_floats(arena_count)),
      -555.f);
  std::vector<bo::ObsOutputView> nexto_views(
      static_cast<size_t>(arena_count * nexto_lowered->outputs.size()));
  rl::make_obs_output_views(*nexto_lowered, nexto_buffer.data(), arena_count,
                            nexto_views.data(), nullptr);
  std::mt19937 rng(2026);
  for (int64_t arena = 0; arena < arena_count; ++arena) {
    rsc::env::Arena1v1 raw =
        random_arena(rng, static_cast<uint32_t>(170 + arena), arena == 1);
    std::vector<uint32_t> rl_words(
        static_cast<size_t>(rsc::env::soa::kRlStateWords), 0xCDu);
    rsc::env::RlStateSoa rl_soa{rl_words.data(), 1};
    set_random_prev_actions(rng, rl_soa, 0);
    bo::ObsSnapshot snapshot{};
    rl::fill_obs_snapshot(raw, &rl_soa, 0, arena + 3, 200 + arena, snapshot);
    bo::evaluate_obs_spec(nexto_lowered->view(), snapshot,
                          &nexto_views[static_cast<size_t>(arena * 2)], 2);
    bo::evaluate_obs_spec(lowered->view(), snapshot,
                          &views[static_cast<size_t>(arena * 2)], 2);
    const float* q_ref =
        nexto_views[static_cast<size_t>(arena * 2)].data;
    const float* kv_ref =
        nexto_views[static_cast<size_t>(arena * 2 + 1)].data;
    const float* q_got = views[static_cast<size_t>(arena * 2)].data;
    const float* kvp_got =
        views[static_cast<size_t>(arena * 2 + 1)].data;
    for (int32_t p = 0; p < 2; ++p) {
      for (int32_t i = 0; i < 32; ++i) {
        expect_true(same_float_bits(q_got[p * 32 + i], q_ref[p * 32 + i]),
                    "nexto_packed_q_bit_exact");
      }
      float packed_ref[242];
      pack_nexto_kv(kv_ref + p * 37 * 24, packed_ref);
      for (int32_t i = 0; i < 242; ++i) {
        expect_true(same_float_bits(kvp_got[p * 242 + i], packed_ref[i]),
                    "nexto_packed_kvp_bit_exact");
      }
    }
  }
  std::printf("nexto_packed_qkvp=bit_exact\n");
}

rl::ObsSpec make_pad_small_spec() {
  rl::ObsSpec spec;
  spec.outputs.push_back(rl::make_output_spec(
      "pads", rl::OutputLayout::kPadToken, rl::make_output_dimension({34, 3})));
  rl::PadTokenSection pad;
  pad.output_id = 0;
  pad.pad_order = rl::identity_pad_order();
  pad.feature_count = 3;
  pad.layout = rl::PadTokenLayout::kCooldownActiveSize;
  pad.scope = rl::PlayerScope::kShared;
  spec.sections.emplace_back(pad);
  return spec;
}

void expect_lower_error(const std::expected<rl::LoweredObs, rl::SpecError>& r,
                        rl::SpecErrorCode code, const char* label) {
  if (!r.has_value()) {
    if (r.error().code == code) return;
    if (g_failures < 60) {
      std::printf("FAIL %s code=%s want=%s detail=%s\n", label,
                  rl::spec_error_code_name(r.error().code),
                  rl::spec_error_code_name(code), r.error().detail.c_str());
    }
    ++g_failures;
    return;
  }
  if (g_failures < 60) std::printf("FAIL %s expected error but ok\n", label);
  ++g_failures;
}

void expect_validation_propagates(const rl::ObsSpec& spec, const char* label) {
  auto valid = rl::validate_obs_spec(spec);
  auto lowered = rl::lower_obs_spec(spec);
  const bool matched = !valid.has_value() && !lowered.has_value() &&
                       valid.error().code == lowered.error().code &&
                       valid.error().path == lowered.error().path &&
                       valid.error().detail == lowered.error().detail;
  if (!matched && g_failures < 60) {
    std::printf("FAIL %s validation propagation\n", label);
    if (valid.has_value())
      std::printf("  validate unexpectedly ok\n");
    else {
      std::printf("  validate %s\n",
                  rl::format_spec_error(valid.error()).c_str());
    }
    if (lowered.has_value())
      std::printf("  lower unexpectedly ok\n");
    else {
      std::printf("  lower %s\n",
                  rl::format_spec_error(lowered.error()).c_str());
    }
  }
  if (!matched) ++g_failures;
}

void test_validation_and_gaps() {
  {
    rl::ObsSpec spec = rl::make_raw_flat_obs_spec();
    std::get<rl::ScalarBlockSection>(spec.sections[0]).start_offset = -1;
    expect_validation_propagates(spec, "propagate_negative_start");
  }
  {
    rl::ObsSpec spec = rl::make_raw_flat_obs_spec();
    std::get<rl::ScalarBlockSection>(spec.sections[0]).start_offset =
        std::numeric_limits<int32_t>::max();
    expect_validation_propagates(spec, "propagate_huge_start");
  }
  {
    rl::ObsSpec spec = rl::make_raw_flat_obs_spec();
    spec.outputs[0].shape =
        rl::make_output_dimension({2, std::numeric_limits<int32_t>::max()});
    expect_validation_propagates(spec, "propagate_huge_shape");
  }
  {
    rl::ObsSpec spec = rl::make_raw_flat_obs_spec();
    spec.outputs[0].shape = rl::make_output_dimension({2, 0});
    expect_validation_propagates(spec, "propagate_zero_shape_axis");
  }
  {
    rl::ObsSpec spec = rl::make_raw_flat_obs_spec();
    spec.outputs[0].shape = rl::make_output_dimension({2});
    expect_validation_propagates(spec, "propagate_shape_rank_mismatch");
  }
  {
    rl::ObsSpec spec = rl::make_raw_flat_obs_spec();
    std::get<rl::ScalarBlockSection>(spec.sections[0]).fields[0].scale =
        std::numeric_limits<float>::quiet_NaN();
    expect_validation_propagates(spec, "propagate_nan_scale");
  }
  {
    rl::ObsSpec spec = rl::make_raw_flat_obs_spec();
    std::get<rl::ScalarBlockSection>(spec.sections[0]).fields[0].bias =
        std::numeric_limits<float>::infinity();
    expect_validation_propagates(spec, "propagate_inf_bias");
  }
  {
    rl::ObsSpec spec = rl::make_raw_flat_obs_spec();
    std::get<rl::ScalarBlockSection>(spec.sections[0]).fields[0].flags = 1u
                                                                         << 9;
    expect_validation_propagates(spec, "propagate_unknown_flag");
  }
  {
    rl::ObsSpec spec = rl::make_raw_flat_obs_spec();
    rl::ScalarBlockSection& sec =
        std::get<rl::ScalarBlockSection>(spec.sections[0]);
    while (sec.fields.size() <= static_cast<size_t>(rl::kMaxScalarFeatures)) {
      sec.fields.push_back(
          rl::make_obs_field(ObsSource::kStaticConstant, ObsProperty::kZero));
    }
    expect_validation_propagates(spec, "propagate_too_many_fields");
  }
  {
    rl::ObsSpec spec = rl::make_raw_flat_obs_spec();
    rl::ScalarBlockSection dup =
        std::get<rl::ScalarBlockSection>(spec.sections[0]);
    spec.sections.emplace_back(std::move(dup));
    expect_validation_propagates(spec, "propagate_overlap");
  }
  {
    rl::ObsSpec spec = rl::make_raw_flat_obs_spec();
    std::get<rl::ScalarBlockSection>(spec.sections[0]).fields[0].source =
        static_cast<ObsSource>(99);
    expect_validation_propagates(spec, "propagate_bad_source");
  }
  {
    rl::ObsSpec spec = rl::make_raw_flat_obs_spec();
    std::get<rl::ScalarBlockSection>(spec.sections[0]).fields[1].source =
        ObsSource::kSelfCar;
    expect_validation_propagates(spec, "propagate_source_property_mismatch");
  }
  {
    rl::ObsSpec spec = make_pad_small_spec();
    std::get<rl::PadTokenSection>(spec.sections[0]).pad_order.fill(0);
    expect_validation_propagates(spec, "propagate_bad_pad_order");
  }
  {
    rl::ObsSpec spec = make_pad_small_spec();
    std::get<rl::PadTokenSection>(spec.sections[0]).layout =
        static_cast<rl::PadTokenLayout>(7);
    expect_validation_propagates(spec, "propagate_bad_pad_layout");
  }
  {
    rl::StepperSpec stepper = rl::make_player_token_example_spec();
    rl::ObsSpec spec = stepper.obs;
    auto* entity = std::get_if<rl::EntityTokenSection>(&spec.sections[2]);
    if (entity != nullptr) {
      entity->features_per_token = rl::kMaxFeaturesPerToken + 1;
      expect_validation_propagates(spec, "propagate_too_many_features");
    }
  }
  {
    rl::ObsSpec spec = rl::make_nexto_obs_spec();
    auto* history = std::get_if<rl::ActionHistorySection>(&spec.sections[1]);
    if (history != nullptr) {
      history->lags = 5;
      expect_validation_propagates(spec, "propagate_bad_history_lags");
    }
  }
  {
    rl::ObsSpec spec = rl::make_raw_flat_obs_spec();
    std::get<rl::ScalarBlockSection>(spec.sections[0]).fields[0].source =
        ObsSource::kEventContext;
    std::get<rl::ScalarBlockSection>(spec.sections[0]).fields[0].property =
        ObsProperty::kStepsSinceTouch;
    expect_true(rl::validate_obs_spec(spec).has_value(),
                "steps_since_touch_host_valid");
    auto lowered = rl::lower_obs_spec(spec);
    expect_true(lowered.has_value(), "steps_since_touch_lower_ok");
    if (lowered.has_value()) {
      expect_true(lowered->scalar_blocks.size() == 1,
                  "steps_since_touch_scalar_descriptor");
      if (lowered->scalar_blocks.size() == 1) {
        expect_true(lowered->scalar_blocks[0].fields[0].property ==
                        bo::ObsProperty::kStepsSinceTouch,
                    "steps_since_touch_property_mapping");
      }
    }
  }
  {
    rl::ObsSpec spec = rl::make_nexto_obs_spec();
    auto* history = std::get_if<rl::ActionHistorySection>(&spec.sections[1]);
    if (history != nullptr) history->reset_on_done = false;
    expect_true(rl::validate_obs_spec(spec).has_value(),
                "reset_false_host_valid");
    auto lowered = rl::lower_obs_spec(spec);
    expect_true(lowered.has_value(), "reset_false_lower_ok");
    if (lowered.has_value() && lowered->action_histories.size() == 1) {
      expect_true(!lowered->action_histories[0].reset_on_done,
                  "reset_false_descriptor");
    }
  }
  {
    rl::ObsSpec spec = rl::make_raw_flat_obs_spec();
    auto& fields = std::get<rl::ScalarBlockSection>(spec.sections[0]).fields;
    fields[0].flags = rl::kObsFieldMirror;
    expect_true(rl::validate_obs_spec(spec).has_value(),
                "mirror_flag_host_valid");
    auto lowered = rl::lower_obs_spec(spec);
    expect_true(lowered.has_value(), "mirror_flag_lower_ok");
    if (lowered.has_value() && lowered->scalar_blocks.size() == 1) {
      expect_true((lowered->scalar_blocks[0].fields[0].flags &
                   bo::kFieldMirror) != 0u,
                  "mirror_flag_descriptor");
    }
  }
  {
    rl::ObsSpec spec = rl::make_raw_flat_obs_spec();
    auto& fields = std::get<rl::ScalarBlockSection>(spec.sections[0]).fields;
    for (ObsField& field : fields) {
      if (field.property == ObsProperty::kOnGround &&
          field.source == ObsSource::kSelfCar) {
        field.flags = rl::kObsFieldMask;
        break;
      }
    }
    expect_true(rl::validate_obs_spec(spec).has_value(),
                "mask_flag_host_valid");
    auto lowered = rl::lower_obs_spec(spec);
    expect_true(lowered.has_value(), "mask_flag_lower_ok");
    if (lowered.has_value() && lowered->scalar_blocks.size() == 1) {
      bool found = false;
      for (int32_t i = 0; i < lowered->scalar_blocks[0].field_count; ++i) {
        const bo::ObsField& field = lowered->scalar_blocks[0].fields[i];
        if (field.source == bo::ObsSource::kSelfCar &&
            field.property == bo::ObsProperty::kOnGround) {
          found = (field.flags & bo::kFieldMask) != 0u;
        }
      }
      expect_true(found, "mask_flag_descriptor");
    }
  }
  {
    rl::ObsSpec spec;
    spec.outputs.push_back(
        rl::make_output_spec("anchored", rl::OutputLayout::kScalarFlat,
                             rl::make_output_dimension({2, 3})));
    rl::ScalarBlockSection sec;
    sec.output_id = 0;
    sec.scope = rl::PlayerScope::kPerPlayer;
    sec.frame = rl::ObsFrame::kAnchorRelative;
    sec.anchor = rl::AnchorKind::kBlueGoal;
    sec.fields.assign(
        3, rl::make_obs_field(ObsSource::kSelfCar, ObsProperty::kPosX));
    spec.sections.emplace_back(sec);
    expect_true(rl::validate_obs_spec(spec).has_value(),
                "goal_anchor_host_valid");
    auto lowered = rl::lower_obs_spec(spec);
    expect_true(lowered.has_value(), "goal_anchor_lower_ok");
    if (lowered.has_value() && lowered->scalar_blocks.size() == 1) {
      expect_true(lowered->scalar_blocks[0].fields[0].anchor.kind ==
                      bo::ObsAnchorKind::kBlueGoal,
                  "goal_anchor_descriptor");
    }
    auto sec2 = sec;
    sec2.anchor = rl::AnchorKind::kOpponentCar;
    spec.sections[0] = sec2;
    expect_true(rl::validate_obs_spec(spec).has_value(),
                "car_anchor_host_valid");
    lowered = rl::lower_obs_spec(spec);
    expect_true(lowered.has_value(), "car_anchor_lower_ok");
    if (lowered.has_value() && lowered->scalar_blocks.size() == 1) {
      expect_true(lowered->scalar_blocks[0].fields[0].anchor.kind ==
                      bo::ObsAnchorKind::kOpponentCar,
                  "car_anchor_descriptor");
    }
    auto sec3 = sec;
    sec3.anchor = rl::AnchorKind::kBall;
    spec.sections[0] = sec3;
    expect_true(rl::validate_obs_spec(spec).has_value(),
                "ball_anchor_host_valid");
    expect_true(rl::lower_obs_spec(spec).has_value(), "ball_anchor_lower_ok");
  }
  {
    rl::StepperSpec stepper = rl::make_padded_table_example_spec();
    expect_true(rl::validate_stepper_spec(stepper).has_value(),
                "padded_table_host_valid");
    auto lowered = rl::lower_obs_spec(stepper.obs);
    expect_true(lowered.has_value(), "padded_table_lower_ok");
  }
  {
    rl::StepperSpec stepper = rl::make_player_token_example_spec();
    auto lowered = rl::lower_obs_spec(stepper.obs);
    expect_true(lowered.has_value(), "player_token_example_lowers");
    if (lowered.has_value()) {
      expect_int(lowered->outputs.size(), stepper.obs.outputs.size(),
                 "player_token_output_count");
      expect_true(lowered->entity_tokens.size() <=
                      static_cast<size_t>(bo::kObsMaxSections),
                  "player_token_descriptor_limit");
    }
  }
}

void test_generic_mapping() {
  rl::ObsSpec spec;
  spec.outputs.push_back(
      rl::make_output_spec("frames", rl::OutputLayout::kScalarFlat,
                           rl::make_output_dimension({2, 16})));
  {
    rl::ScalarBlockSection sec;
    sec.output_id = 0;
    sec.start_offset = 0;
    sec.scope = rl::PlayerScope::kPerPlayer;
    sec.team_mirror = true;
    sec.frame = rl::ObsFrame::kTeamMirror;
    sec.fields.push_back(rl::make_obs_field(ObsSource::kSelfCar,
                                            ObsProperty::kPosX, 0, 2.f, 3.f));
    sec.fields.push_back(rl::make_obs_field(ObsSource::kSelfCar,
                                            ObsProperty::kPosY, 0, 1.f, 0.f));
    sec.fields.push_back(rl::make_obs_field(ObsSource::kSelfCar,
                                            ObsProperty::kPosZ, 0, 1.f, 0.f));
    sec.fields.push_back(
        rl::make_obs_field(ObsSource::kSelfCar, ObsProperty::kHasFlip));
    spec.sections.emplace_back(std::move(sec));
  }
  {
    rl::ScalarBlockSection sec;
    sec.output_id = 0;
    sec.start_offset = 4;
    sec.scope = rl::PlayerScope::kPerPlayer;
    sec.frame = rl::ObsFrame::kCarLocal3D;
    sec.fields.push_back(
        rl::make_obs_field(ObsSource::kBall, ObsProperty::kBallPosX));
    sec.fields.push_back(
        rl::make_obs_field(ObsSource::kBall, ObsProperty::kBallPosY));
    sec.fields.push_back(
        rl::make_obs_field(ObsSource::kBall, ObsProperty::kBallPosZ));
    spec.sections.emplace_back(std::move(sec));
  }
  {
    rl::ScalarBlockSection sec;
    sec.output_id = 0;
    sec.start_offset = 7;
    sec.scope = rl::PlayerScope::kPerPlayer;
    sec.frame = rl::ObsFrame::kAnchorRelative;
    sec.anchor = rl::AnchorKind::kBall;
    sec.fields.push_back(
        rl::make_obs_field(ObsSource::kSelfCar, ObsProperty::kPosX));
    sec.fields.push_back(
        rl::make_obs_field(ObsSource::kSelfCar, ObsProperty::kPosY));
    sec.fields.push_back(
        rl::make_obs_field(ObsSource::kSelfCar, ObsProperty::kPosZ));
    spec.sections.emplace_back(std::move(sec));
  }
  {
    rl::ScalarBlockSection sec;
    sec.output_id = 0;
    sec.start_offset = 10;
    sec.scope = rl::PlayerScope::kPerPlayer;
    sec.frame = rl::ObsFrame::kYawLocal2D;
    sec.fields.push_back(
        rl::make_obs_field(ObsSource::kSelfCar, ObsProperty::kVelX));
    sec.fields.push_back(
        rl::make_obs_field(ObsSource::kSelfCar, ObsProperty::kVelY));
    sec.fields.push_back(
        rl::make_obs_field(ObsSource::kSelfCar, ObsProperty::kVelZ));
    spec.sections.emplace_back(std::move(sec));
  }
  {
    rl::ScalarBlockSection sec;
    sec.output_id = 0;
    sec.start_offset = 13;
    sec.scope = rl::PlayerScope::kPerPlayer;
    sec.frame = rl::ObsFrame::kWorld;
    sec.fields.push_back(rl::make_obs_field(
        ObsSource::kEventContext, ObsProperty::kIsBlue, 0, 2.f, -1.f));
    sec.fields.push_back(rl::make_obs_field(
        ObsSource::kEventContext, ObsProperty::kIsOrange, 0, 2.f, -1.f));
    sec.fields.push_back(rl::make_obs_field(ObsSource::kEventContext,
                                            ObsProperty::kEpisodeStep));
    spec.sections.emplace_back(std::move(sec));
  }
  spec.outputs.push_back(rl::make_output_spec(
      "pads", rl::OutputLayout::kPadToken, rl::make_output_dimension({34, 6})));
  {
    rl::PadTokenSection pad;
    pad.output_id = 1;
    pad.pad_order = rl::identity_pad_order();
    for (int32_t k = 0; k < 34; ++k) {
      pad.pad_order[static_cast<size_t>(k)] = (k + 5) % 34;
    }
    pad.feature_count = 6;
    pad.layout = rl::PadTokenLayout::kPositionCooldownActiveSize;
    pad.scope = rl::PlayerScope::kShared;
    spec.sections.emplace_back(pad);
  }
  auto lowered = rl::lower_obs_spec(spec);
  expect_true(lowered.has_value(), "generic_lower_ok");
  if (!lowered.has_value()) return;
  expect_int(lowered->outputs.size(), 2, "generic_output_count");
  expect_int(lowered->scalar_blocks.size(), 5, "generic_scalar_count");
  expect_int(lowered->pad_tokens.size(), 1, "generic_pad_count");
  std::mt19937 rng(808);
  rsc::env::Arena1v1 a = random_arena(rng, 12, false);
  bo::ObsSnapshot s{};
  rl::fill_obs_snapshot(a, nullptr, 0, 4, 321, s);
  std::vector<float> buf(static_cast<size_t>(lowered->total_arena_floats(1)),
                         -9.f);
  std::vector<bo::ObsOutputView> views(lowered->outputs.size());
  std::vector<int64_t> offsets(lowered->outputs.size(), -1);
  rl::make_obs_output_views(*lowered, buf.data(), 1, views.data(),
                            offsets.data());
  bo::evaluate_obs_spec(lowered->view(), s, views.data(), 2);
  const float* frames = views[0].data;
  const float* pads = views[1].data;
  for (int32_t p = 0; p < 2; ++p) {
    const bo::ObsCar& car = s.cars[p];
    const bool orange = p == 1;
    const float sx = orange ? -car.pos.x : car.pos.x;
    const float sy = orange ? -car.pos.y : car.pos.y;
    const float sz = car.pos.z;
    const float* row = frames + p * 16;
    expect_near(row[0], sx * 2.f + 3.f, 1e-5f, "generic_team_mirror_x");
    expect_near(row[1], sy, 0.f, "generic_team_mirror_y");
    expect_near(row[2], sz, 0.f, "generic_team_mirror_z");
    expect_near(row[3], bo::car_has_flip_or_jump(car) ? 1.f : 0.f, 0.f,
                "generic_has_flip_or_jump");
    const Vec3 local =
        rsc::car::apply_transposed(car.basis, s.ball.pos - car.pos);
    expect_near(row[4], local.x, 1e-5f, "generic_car_local_x");
    expect_near(row[5], local.y, 1e-5f, "generic_car_local_y");
    expect_near(row[6], local.z, 1e-5f, "generic_car_local_z");
    const Vec3 rel = car.pos - s.ball.pos;
    expect_near(row[7], orange ? -rel.x : rel.x, 1e-5f, "generic_anchor_x");
    expect_near(row[8], orange ? -rel.y : rel.y, 1e-5f, "generic_anchor_y");
    expect_near(row[9], rel.z, 1e-5f, "generic_anchor_z");
    const Vec3 fwd =
        orange ? Vec3{-car.basis.c0.x, -car.basis.c0.y, car.basis.c0.z}
               : car.basis.c0;
    const float theta = std::atan2(fwd.x, fwd.y);
    const float ct = std::cos(theta);
    const float st = std::sin(theta);
    const Vec3 vel_m =
        orange ? Vec3{-car.vel.x, -car.vel.y, car.vel.z} : car.vel;
    const Vec3 want_vel{ct * vel_m.x - st * vel_m.y,
                        st * vel_m.x + ct * vel_m.y, vel_m.z};
    expect_near(row[10], want_vel.x, 1e-5f, "generic_yaw_vel_x");
    expect_near(row[11], want_vel.y, 1e-5f, "generic_yaw_vel_y");
    expect_near(row[12], want_vel.z, 1e-5f, "generic_yaw_vel_z");
    const float blue = orange ? 0.f : 1.f;
    const float orange_ind = orange ? 1.f : 0.f;
    expect_near(row[13], blue * 2.f - 1.f, 0.f, "generic_is_blue");
    expect_near(row[14], orange_ind * 2.f - 1.f, 0.f, "generic_is_orange");
    expect_near(row[15], 4.f, 0.f, "generic_episode_step");
  }
  for (int32_t k = 0; k < 34; ++k) {
    const bo::ObsPad& pad = s.pads[(k + 5) % 34];
    const float* row = pads + k * 6;
    expect_near(row[0], pad.pos.x, 0.f, "generic_pad_pos_x");
    expect_near(row[1], pad.pos.y, 0.f, "generic_pad_pos_y");
    expect_near(row[2], pad.pos.z, 0.f, "generic_pad_pos_z");
    expect_near(row[3], pad.cooldown, 0.f, "generic_pad_cooldown");
    expect_near(row[4], (pad.flags & bo::kPadFlagActive) ? 1.f : 0.f, 0.f,
                "generic_pad_active");
    expect_near(row[5], pad.size, 0.f, "generic_pad_size");
  }
}

void test_snapshot_step_counters() {
  std::mt19937 rng(314);
  const rsc::env::Arena1v1 a = random_arena(rng, 314, false);
  std::vector<uint32_t> rl_words(
      static_cast<size_t>(rsc::env::soa::kRlStateWords) * 2, 0x12345678u);
  rsc::env::RlStateSoa state{rl_words.data(), 2};
  rsc::env::RlStateSoaView view = rsc::env::rl_state_view(state, 1);
  view.set_steps_since_touch(37);
  bo::ObsSnapshot snap_state{};
  bo::ObsSnapshot snap_none{};
  bo::ObsSnapshot snap_oob{};
  bo::ObsSnapshot snap_soa{};
  bo::ObsSnapshot snap_soa_none{};
  rl::fill_obs_snapshot(a, &state, 1, 5, 99, snap_state);
  rl::fill_obs_snapshot(a, nullptr, 1, 5, 99, snap_none);
  rl::fill_obs_snapshot(a, &state, 2, 5, 99, snap_oob);
  std::vector<uint32_t> arena_words(
      static_cast<size_t>(rsc::env::kArena1v1Words) * 2, 0u);
  rsc::env::Arena1v1Soa arena_soa{arena_words.data(), 2};
  rsc::env::store_arena1v1(arena_soa, 1, a);
  rl::fill_obs_snapshot_soa(arena_soa, &state, 1, 5, 99, snap_soa);
  rl::fill_obs_snapshot_soa(arena_soa, nullptr, 1, 5, 99, snap_soa_none);
  expect_int(snap_state.steps_since_touch, 37, "snapshot_state_steps_touch");
  expect_int(snap_none.steps_since_touch, 0, "snapshot_null_steps_touch");
  expect_int(snap_oob.steps_since_touch, 0, "snapshot_oob_steps_touch");
  expect_int(snap_soa.steps_since_touch, 37, "snapshot_soa_steps_touch");
  expect_int(snap_soa_none.steps_since_touch, 0,
             "snapshot_soa_null_steps_touch");
  expect_true(same_snapshot_bits(snap_state, snap_soa),
              "snapshot_state_soa_steps_parity");
  rl::ObsSpec spec;
  spec.outputs.push_back(rl::make_output_spec(
      "steps", rl::OutputLayout::kScalarFlat,
      rl::make_output_dimension({2, 1})));
  rl::ScalarBlockSection section;
  section.output_id = 0;
  section.scope = rl::PlayerScope::kPerPlayer;
  section.fields.push_back(rl::make_obs_field(
      ObsSource::kEventContext, ObsProperty::kStepsSinceTouch));
  spec.sections.emplace_back(section);
  expect_true(rl::validate_obs_spec(spec).has_value(),
              "steps_context_spec_valid");
  auto lowered = rl::lower_obs_spec(spec);
  expect_true(lowered.has_value(), "steps_context_lower_ok");
  if (!lowered.has_value()) return;
  for (int32_t p = 0; p < 2; ++p) {
    float row[1]{};
    bo::eval_scalar_block(lowered->scalar_blocks[0], snap_state, p, row, 1);
    expect_near(row[0], 37.f, 0.f, "steps_context_value");
    bo::eval_scalar_block(lowered->scalar_blocks[0], snap_none, p, row, 1);
    expect_near(row[0], 0.f, 0.f, "steps_context_null_value");
  }
}

void test_lowered_field_flags() {
  rl::ObsField mirror =
      rl::make_obs_field(ObsSource::kOpponentCar, ObsProperty::kPosX, 0, 2.f,
                         3.f);
  mirror.flags = rl::kObsFieldMirror;
  rl::ObsField mask =
      rl::make_obs_field(ObsSource::kSelfCar, ObsProperty::kOnGround, 0, 2.f,
                         5.f);
  mask.flags = rl::kObsFieldMask;
  rl::ObsField mirror_y =
      rl::make_obs_field(ObsSource::kSelfCar, ObsProperty::kPosY, 0, 0.5f,
                         -2.f);
  mirror_y.flags = rl::kObsFieldMirror;
  rl::ObsField mask_affine =
      rl::make_obs_field(ObsSource::kSelfCar, ObsProperty::kOnGround, 0, -1.f,
                         7.f);
  mask_affine.flags = rl::kObsFieldMask;
  rl::ObsSpec spec;
  spec.outputs.push_back(rl::make_output_spec(
      "flags", rl::OutputLayout::kScalarFlat,
      rl::make_output_dimension({2, 4})));
  rl::ScalarBlockSection section;
  section.output_id = 0;
  section.scope = rl::PlayerScope::kPerPlayer;
  section.fields = {mirror, mask, mirror_y, mask_affine};
  spec.sections.emplace_back(section);
  expect_true(rl::validate_obs_spec(spec).has_value(), "flags_host_valid");
  auto lowered = rl::lower_obs_spec(spec);
  expect_true(lowered.has_value(), "flags_lower_ok");
  if (!lowered.has_value()) return;
  expect_int(lowered->scalar_blocks.size(), 1, "flags_scalar_count");
  if (lowered->scalar_blocks.empty()) return;
  const bo::ScalarBlockSection& block = lowered->scalar_blocks[0];
  expect_true(block.fields[0].flags == bo::kFieldMirror,
              "lower_field_mirror_flag");
  expect_true(block.fields[1].flags == bo::kFieldMask,
              "lower_field_mask_flag");
  expect_true(block.fields[2].flags == bo::kFieldMirror,
              "lower_field_mirror_flag_y");
  expect_true(block.fields[3].flags == bo::kFieldMask,
              "lower_field_mask_flag_affine");
  std::mt19937 rng(2718);
  const rsc::env::Arena1v1 a = random_arena(rng, 2718, false);
  bo::ObsSnapshot snap{};
  rl::fill_obs_snapshot(a, nullptr, 0, 1, 2, snap);
  for (int32_t p = 0; p < 2; ++p) {
    const float persp = p == 1 ? -1.f : 1.f;
    const float on_ground =
        (snap.cars[p].flags & bo::kCarFlagOnGround) != 0u ? 1.f : 0.f;
    const float want0 = snap.cars[1 - p].pos.x * persp * 2.f + 3.f;
    const float want1 = on_ground * 2.f + 5.f;
    const float want2 = snap.cars[p].pos.y * persp * 0.5f - 2.f;
    const float want3 = on_ground * -1.f + 7.f;
    expect_near(bo::eval_obs_field(snap, block.fields[0], p), want0, 1e-4f,
                "lower_mirror_opponent_x");
    expect_near(bo::eval_obs_field(snap, block.fields[1], p), want1, 0.f,
                "lower_mask_on_ground");
    expect_near(bo::eval_obs_field(snap, block.fields[2], p), want2, 1e-4f,
                "lower_mirror_self_y");
    expect_near(bo::eval_obs_field(snap, block.fields[3], p), want3, 0.f,
                "lower_mask_affine");
  }
  rl::ObsSpec shared;
  shared.outputs.push_back(rl::make_output_spec(
      "shared_mirror", rl::OutputLayout::kScalarFlat,
      rl::make_output_dimension({1})));
  rl::ScalarBlockSection shared_section;
  shared_section.output_id = 0;
  shared_section.scope = rl::PlayerScope::kShared;
  rl::ObsField ball_mirror =
      rl::make_obs_field(ObsSource::kBall, ObsProperty::kBallPosX, 0, 2.f, 1.f);
  ball_mirror.flags = rl::kObsFieldMirror;
  shared_section.fields.push_back(ball_mirror);
  shared.sections.emplace_back(shared_section);
  expect_true(rl::validate_obs_spec(shared).has_value(),
              "shared_mirror_host_valid");
  auto shared_lowered = rl::lower_obs_spec(shared);
  expect_true(shared_lowered.has_value(), "shared_mirror_lower_ok");
  if (!shared_lowered.has_value()) return;
  float shared_out[1] = {-9.f};
  bo::ObsOutputView shared_view{shared_out, 1, 0};
  bo::evaluate_obs_spec(shared_lowered->view(), snap, &shared_view, 1);
  expect_near(shared_out[0], snap.ball.pos.x * 2.f + 1.f, 1e-4f,
              "shared_mirror_no_perspective");
}

rl::ObsSpec make_history_reset_spec(bool reset_on_done) {
  rl::ObsSpec spec;
  spec.outputs.push_back(rl::make_output_spec(
      "history", rl::OutputLayout::kActionHistory,
      rl::make_output_dimension({2, 4, 8})));
  rl::ActionHistorySection history;
  history.output_id = 0;
  history.lags = 4;
  history.scope = rl::PlayerScope::kPerPlayer;
  history.reset_on_done = reset_on_done;
  spec.sections.emplace_back(history);
  return spec;
}

void test_lowered_history_reset_modes() {
  rl::ObsSpec reset_spec = make_history_reset_spec(true);
  rl::ObsSpec persist_spec = make_history_reset_spec(false);
  expect_true(rl::validate_obs_spec(reset_spec).has_value(),
              "history_reset_host_valid");
  expect_true(rl::validate_obs_spec(persist_spec).has_value(),
              "history_persist_host_valid");
  auto reset_lowered = rl::lower_obs_spec(reset_spec);
  auto persist_lowered = rl::lower_obs_spec(persist_spec);
  expect_true(reset_lowered.has_value(), "history_reset_lower_ok");
  expect_true(persist_lowered.has_value(), "history_persist_lower_ok");
  if (!reset_lowered.has_value() || !persist_lowered.has_value()) return;
  expect_true(reset_lowered->action_histories.size() == 1 &&
                  reset_lowered->action_histories[0].reset_on_done,
              "history_reset_descriptor");
  expect_true(persist_lowered->action_histories.size() == 1 &&
                  !persist_lowered->action_histories[0].reset_on_done,
              "history_persist_descriptor");
  std::mt19937 rng(1618);
  const rsc::env::Arena1v1 a = random_arena(rng, 1618, true);
  std::vector<uint32_t> rl_words(rsc::env::soa::kRlStateWords, 0xA5A5A5A5u);
  rsc::env::RlStateSoa state{rl_words.data(), 1};
  set_random_prev_actions(rng, state, 0);
  for (int32_t episode_steps : {0, 2}) {
    bo::ObsSnapshot snap{};
    rl::fill_obs_snapshot(a, &state, 0, episode_steps, 55, snap);
    float reset_out[2][32];
    float persist_out[2][32];
    for (int32_t p = 0; p < 2; ++p) {
      for (int32_t i = 0; i < 32; ++i) {
        reset_out[p][i] = -9.f;
        persist_out[p][i] = -9.f;
      }
    }
    bo::ObsOutputView reset_view{&reset_out[0][0], 32, 32};
    bo::ObsOutputView persist_view{&persist_out[0][0], 32, 32};
    bo::evaluate_obs_spec(reset_lowered->view(), snap, &reset_view, 1);
    bo::evaluate_obs_spec(persist_lowered->view(), snap, &persist_view, 1);
    for (int32_t p = 0; p < 2; ++p) {
      for (int32_t lag = 0; lag < 4; ++lag) {
        for (int32_t c = 0; c < 8; ++c) {
          const float want_reset =
              lag < episode_steps ? snap.prev_actions[p][lag][c] : 0.f;
          const float want_persist = snap.prev_actions[p][lag][c];
          expect_same_bits(reset_out[p][lag * 8 + c], want_reset,
                           "history_reset_value");
          expect_same_bits(persist_out[p][lag * 8 + c], want_persist,
                           "history_persist_value");
        }
      }
    }
  }
  bo::ObsSnapshot snap_none{};
  rl::fill_obs_snapshot(a, nullptr, 0, 0, 55, snap_none);
  float persist_none[2][32];
  for (int32_t p = 0; p < 2; ++p) {
    for (int32_t i = 0; i < 32; ++i) persist_none[p][i] = -9.f;
  }
  bo::ObsOutputView persist_none_view{&persist_none[0][0], 32, 32};
  bo::evaluate_obs_spec(persist_lowered->view(), snap_none,
                        &persist_none_view, 1);
  for (int32_t p = 0; p < 2; ++p) {
    for (int32_t i = 0; i < 32; ++i) {
      expect_same_bits(persist_none[p][i], 0.f, "history_persist_no_state");
    }
  }
}

void test_lowered_anchor_kinds() {
  const rl::AnchorKind host_kinds[] = {
      rl::AnchorKind::kBall, rl::AnchorKind::kBlueGoal,
      rl::AnchorKind::kOrangeGoal, rl::AnchorKind::kSelfCar,
      rl::AnchorKind::kOpponentCar};
  const bo::ObsAnchorKind dev_kinds[] = {
      bo::ObsAnchorKind::kBall, bo::ObsAnchorKind::kBlueGoal,
      bo::ObsAnchorKind::kOrangeGoal, bo::ObsAnchorKind::kSelfCar,
      bo::ObsAnchorKind::kOpponentCar};
  rl::ObsSpec spec;
  spec.outputs.push_back(rl::make_output_spec(
      "anchors", rl::OutputLayout::kScalarFlat,
      rl::make_output_dimension({2, 10})));
  for (int32_t k = 0; k < 5; ++k) {
    rl::ScalarBlockSection section;
    section.output_id = 0;
    section.start_offset = k * 2;
    section.scope = rl::PlayerScope::kPerPlayer;
    section.frame = rl::ObsFrame::kAnchorRelative;
    section.anchor = host_kinds[k];
    section.fields.push_back(
        rl::make_obs_field(ObsSource::kSelfCar, ObsProperty::kPosX));
    section.fields.push_back(
        rl::make_obs_field(ObsSource::kSelfCar, ObsProperty::kVelX));
    spec.sections.emplace_back(section);
  }
  expect_true(rl::validate_obs_spec(spec).has_value(),
              "anchor_kinds_host_valid");
  auto lowered = rl::lower_obs_spec(spec);
  expect_true(lowered.has_value(), "anchor_kinds_lower_ok");
  if (!lowered.has_value()) return;
  expect_int(lowered->scalar_blocks.size(), 5, "anchor_kinds_scalar_count");
  if (lowered->scalar_blocks.size() != 5) return;
  for (int32_t k = 0; k < 5; ++k) {
    const bo::ScalarBlockSection& block = lowered->scalar_blocks[k];
    expect_true(block.fields[0].anchor.kind == dev_kinds[k],
                "anchor_kind_descriptor_x");
    expect_true(block.fields[1].anchor.kind == dev_kinds[k],
                "anchor_kind_descriptor_vel_x");
  }
  std::mt19937 rng(4242);
  const rsc::env::Arena1v1 a = random_arena(rng, 4242, false);
  bo::ObsSnapshot snap{};
  rl::fill_obs_snapshot(a, nullptr, 0, 3, 71, snap);
  for (int32_t p = 0; p < 2; ++p) {
    const bool orange = p == 1;
    const Vec3 anchors[5] = {
        snap.ball.pos,
        {0.f, -bo::kObsGoalCenterY, 0.f},
        {0.f, bo::kObsGoalCenterY, 0.f},
        snap.cars[p].pos,
        snap.cars[1 - p].pos,
    };
    float row[10]{};
    for (int32_t k = 0; k < 5; ++k) {
      bo::eval_scalar_block(lowered->scalar_blocks[k], snap, p, row, 10);
      const float want_x =
          orange ? -(snap.cars[p].pos.x - anchors[k].x)
                 : snap.cars[p].pos.x - anchors[k].x;
      const float want_v =
          orange ? -snap.cars[p].vel.x : snap.cars[p].vel.x;
      expect_near(row[k * 2], want_x, 1e-4f, "lower_anchor_point_x");
      expect_near(row[k * 2 + 1], want_v, 1e-4f, "lower_anchor_vector_x");
    }
  }
  rl::ObsSpec token_spec;
  token_spec.outputs.push_back(rl::make_output_spec(
      "anchor_kv", rl::OutputLayout::kEntityToken,
      rl::make_output_dimension({2, 1, 1})));
  rl::EntityTokenSection section;
  section.output_id = 0;
  section.token_count = 1;
  section.features_per_token = 1;
  section.scope = rl::PlayerScope::kPerPlayer;
  section.frame = rl::ObsFrame::kAnchorRelative;
  section.anchor = rl::AnchorKind::kOpponentCar;
  rl::EntityTokenRow row;
  row.entity = rl::TokenEntity::kBall;
  row.fields.push_back(
      rl::make_obs_field(ObsSource::kBall, ObsProperty::kBallPosY));
  section.tokens.push_back(row);
  token_spec.sections.emplace_back(section);
  expect_true(rl::validate_obs_spec(token_spec).has_value(),
              "anchor_token_host_valid");
  auto token_lowered = rl::lower_obs_spec(token_spec);
  expect_true(token_lowered.has_value(), "anchor_token_lower_ok");
  if (!token_lowered.has_value() || token_lowered->entity_tokens.empty()) {
    return;
  }
  expect_true(token_lowered->entity_tokens[0].fields[0].anchor.kind ==
                  bo::ObsAnchorKind::kOpponentCar,
              "anchor_token_descriptor");
  float token_out[2] = {-9.f, -9.f};
  bo::ObsOutputView token_view{token_out, 1, 1};
  bo::evaluate_obs_spec(token_lowered->view(), snap, &token_view, 1);
  for (int32_t p = 0; p < 2; ++p) {
    const Vec3 anchor = snap.cars[1 - p].pos;
    const float rel = snap.ball.pos.y - anchor.y;
    const float want = p == 1 ? -rel : rel;
    expect_near(token_out[p], want, 1e-4f, "anchor_token_value");
  }
}

}

int main() {
  test_snapshot_parity_randomized();
  verify_episode_ellipsis();
  test_raw_flat_profile();
  test_nexto_profile();
  test_nexto_packed_profile();
  test_validation_and_gaps();
  test_generic_mapping();
  test_snapshot_step_counters();
  test_lowered_field_flags();
  test_lowered_history_reset_modes();
  test_lowered_anchor_kinds();
  std::printf("failures=%d\n", g_failures);
  return g_failures == 0 ? 0 : 1;
}
