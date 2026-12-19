#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "rsc/env_step.h"
#include "rsc/rl_obs.h"
#include "rsc/rl_obs_lower.h"
#include "rsc/rl_obs_soa.h"
#include "rsc/rl_spec.h"

namespace {

using rsc::Vec3;
namespace bo = rsc::obs;
namespace rl = rsc::rl;
using rl::ObsProperty;
using rl::ObsSource;

int g_failures = 0;
float g_max_abs_diff = 0.f;

bool same_float_bits(float a, float b) {
  uint32_t x = 0;
  uint32_t y = 0;
  std::memcpy(&x, &a, sizeof(x));
  std::memcpy(&y, &b, sizeof(y));
  return x == y;
}

void fail(const char* label) {
  if (g_failures < 80) std::printf("FAIL %s\n", label);
  ++g_failures;
}

float random_range(std::mt19937& rng, float lo, float hi) {
  std::uniform_real_distribution<float> dist(lo, hi);
  return dist(rng);
}

bool random_bool(std::mt19937& rng) { return (rng() & 1u) != 0u; }

float random_air_time(std::mt19937& rng) {
  const float choices[8] = {-1.f, 0.f, 0.25f, 1.0f, 1.2499f,
                            1.25f, 1.2501f, 2.5f};
  if ((rng() & 3u) == 0u) return choices[rng() % 8u];
  return random_range(rng, 0.f, 3.f);
}

rsc::env::Arena1v1 make_random_arena(std::mt19937& rng) {
  rsc::env::Arena1v1 a{};
  a.ball.pos = {random_range(rng, -4500.f, 4500.f),
                random_range(rng, -4500.f, 4500.f),
                random_range(rng, 0.f, 5200.f)};
  a.ball.vel = {random_range(rng, -3000.f, 3000.f),
                random_range(rng, -3000.f, 3000.f),
                random_range(rng, -1500.f, 1500.f)};
  a.ball.ang_vel = {random_range(rng, -5.f, 5.f),
                    random_range(rng, -5.f, 5.f),
                    random_range(rng, -5.f, 5.f)};
  for (int32_t k = 0; k < 2; ++k) {
    rsc::car::State& c = a.cars[k];
    c.pos = {random_range(rng, -4096.f, 4096.f),
             random_range(rng, -5000.f, 5000.f),
             random_range(rng, 17.f, 2000.f)};
    c.vel = {random_range(rng, -2300.f, 2300.f),
             random_range(rng, -2300.f, 2300.f),
             random_range(rng, -1500.f, 1500.f)};
    c.ang_vel = {random_range(rng, -5.f, 5.f), random_range(rng, -5.f, 5.f),
                 random_range(rng, -5.f, 5.f)};
    c.basis.c0 = {random_range(rng, -1.f, 1.f),
                  random_range(rng, -1.f, 1.f),
                  random_range(rng, -1.f, 1.f)};
    c.basis.c1 = {random_range(rng, -1.f, 1.f),
                  random_range(rng, -1.f, 1.f),
                  random_range(rng, -1.f, 1.f)};
    c.basis.c2 = {random_range(rng, -1.f, 1.f),
                  random_range(rng, -1.f, 1.f),
                  random_range(rng, -1.f, 1.f)};
    c.is_on_ground = random_bool(rng);
    c.has_jumped = random_bool(rng);
    c.has_double_jumped = random_bool(rng);
    c.has_flipped = random_bool(rng);
    c.is_flipping = random_bool(rng);
    c.is_jumping = random_bool(rng);
    c.is_boosting = random_bool(rng);
    c.is_supersonic = random_bool(rng);
    c.is_auto_flipping = random_bool(rng);
    c.world_contact = random_bool(rng);
    c.last_jump = random_bool(rng);
    c.is_demoed = random_bool(rng);
    c.world_normal = {random_range(rng, -1.f, 1.f),
                      random_range(rng, -1.f, 1.f),
                      random_range(rng, 0.f, 1.f)};
    c.auto_flip_timer = random_range(rng, -1.f, 3.f);
    c.auto_flip_torque_scale = random_range(rng, -2.f, 2.f);
    c.flip_rel_torque = {random_range(rng, -5.f, 5.f),
                         random_range(rng, -5.f, 5.f),
                         random_range(rng, -5.f, 5.f)};
    c.jump_time = random_range(rng, 0.f, 1.f);
    c.flip_time = random_range(rng, 0.f, 1.f);
    c.air_time = random_range(rng, 0.f, 3.f);
    c.air_time_since_jump = random_air_time(rng);
    c.boost = random_range(rng, 0.f, 100.f);
    c.time_since_boosted = random_range(rng, 0.f, 5.f);
    c.boosting_time = random_range(rng, 0.f, 5.f);
    c.supersonic_time = random_range(rng, 0.f, 5.f);
    c.handbrake_val = random_range(rng, 0.f, 1.f);
    c.last_extra_tick = rng();
    c.demo_respawn_timer = random_range(rng, 0.f, 3.f);
    c.car_contact_id = rng();
    c.car_contact_cooldown = random_range(rng, 0.f, 1.f);
    for (int32_t w = 0; w < 4; ++w) {
      c.wheels[w].steer_angle = random_range(rng, -1.f, 1.f);
      c.wheels[w].engine_force = random_range(rng, -100.f, 100.f);
      c.wheels[w].brake = random_range(rng, 0.f, 1.f);
      c.wheels[w].lat_friction = random_range(rng, 0.f, 2.f);
      c.wheels[w].long_friction = random_range(rng, 0.f, 2.f);
      c.wheels[w].extra_pushback = random_range(rng, -1.f, 1.f);
    }
  }
  for (int32_t i = 0; i < rsc::pads::kNumPads; ++i) {
    if (i % 7 == 0) {
      a.pads.cooldown[i] = 0.f;
    } else if (i % 11 == 0) {
      a.pads.cooldown[i] = -0.f;
    } else {
      a.pads.cooldown[i] = random_range(rng, 0.01f, 10.f);
    }
    a.pads.prev_locked[i] = static_cast<uint8_t>(rng() & 0xFFu);
  }
  a.tick = 2u + rng() % 200000u;
  a.rng_state = rng() | 1u;
  a.goal = static_cast<int32_t>(rng() % 3u) - 1;
  for (int32_t k = 0; k < 2; ++k) {
    a.touch[k] = static_cast<int32_t>(rng() % 5u);
    a.bump[k] = static_cast<int32_t>(rng() % 4u);
    a.demo[k] = static_cast<int32_t>(rng() % 3u);
    a.pickup[k] = static_cast<int32_t>(rng() % 4u);
  }
  return a;
}

struct TestWorld {
  int32_t capacity = 5;
  std::vector<rsc::env::Arena1v1> raw;
  std::vector<uint32_t> arena_words;
  rsc::env::Arena1v1Soa arena_soa;
  std::vector<uint32_t> rl_words;
  rsc::env::RlStateSoa rl_soa;
  std::vector<int32_t> episodes;
  std::vector<int32_t> totals;
};

TestWorld make_world(uint32_t seed, int32_t capacity) {
  TestWorld w;
  w.capacity = capacity;
  std::mt19937 rng(seed);
  w.raw.resize(static_cast<size_t>(capacity));
  w.arena_words.assign(
      static_cast<size_t>(rsc::env::kArena1v1Words) * capacity, 0u);
  w.arena_soa = {w.arena_words.data(), capacity};
  w.rl_words.assign(
      static_cast<size_t>(rsc::env::soa::kRlStateWords) * capacity, 0u);
  w.rl_soa = {w.rl_words.data(), capacity};
  w.episodes.resize(static_cast<size_t>(capacity));
  w.totals.resize(static_cast<size_t>(capacity));
  for (int32_t a = 0; a < capacity; ++a) {
    w.raw[static_cast<size_t>(a)] = make_random_arena(rng);
    rsc::env::store_arena1v1(w.arena_soa, a, w.raw[static_cast<size_t>(a)]);
    rsc::env::RlStateSoaView view = rsc::env::rl_state_view(w.rl_soa, a);
    view.clear();
    view.set_prev_boost(0, random_range(rng, 0.f, 100.f));
    view.set_prev_boost(1, random_range(rng, 0.f, 100.f));
    view.set_prev_flip(0, random_bool(rng));
    view.set_prev_flip(1, random_bool(rng));
    view.set_steps_since_touch(static_cast<int32_t>(rng() % 500u));
    const int32_t episode_values[5] = {0, 1, 2, 4, 7};
    w.episodes[static_cast<size_t>(a)] =
        episode_values[static_cast<size_t>(a % 5)];
    w.totals[static_cast<size_t>(a)] =
        a % 2 == 0 ? static_cast<int32_t>(w.raw[static_cast<size_t>(a)].tick)
                   : static_cast<int32_t>(a * 137 + 11);
    view.set_episode_steps(w.episodes[static_cast<size_t>(a)]);
    view.set_rng_state(rng() | 1u);
    view.set_episode_count(rng());
    for (int32_t p = 0; p < 2; ++p) {
      for (int32_t lag = 0; lag < bo::kObsMaxActionLags; ++lag) {
        for (int32_t c = 0; c < bo::kObsActionComponents; ++c) {
          view.set_prev_action(p, lag, c,
                               random_range(rng, -10.f, 10.f));
        }
      }
      for (int32_t k = 0; k < rsc::env::soa::kRlGeneralHistoryWidth; ++k) {
        view.set_general_history(p, k, random_range(rng, -50.f, 50.f));
      }
    }
  }
  return w;
}

template <typename State, typename RawState>
void compare_serial_outputs(const State& state, const RawState& state_raw,
                            const rl::LoweredObs& lowered, int32_t arena,
                            std::vector<float>& got, std::vector<float>& ref,
                            std::vector<float>& raw_out,
                            std::vector<bo::ObsOutputView>& got_views,
                            std::vector<bo::ObsOutputView>& ref_views,
                            std::vector<bo::ObsOutputView>& raw_views,
                            const rsc::env::Arena1v1Soa& arena_soa,
                            const rsc::env::Arena1v1& raw_arena,
                            const rsc::env::RlStateSoa* rl_state,
                            int32_t episode, int32_t total,
                            const char* label) {
  const int32_t out_count = static_cast<int32_t>(lowered.outputs.size());
  bo::ObsSnapshot snapshot{};
  bo::ObsSnapshot snapshot_raw{};
  rl::fill_obs_snapshot_soa(arena_soa, rl_state, arena, episode, total,
                            snapshot);
  rl::fill_obs_snapshot(raw_arena, rl_state, arena, episode, total,
                        snapshot_raw);
  bo::partial_evaluate_obs_spec(lowered.view(), state,
                                &got_views[static_cast<size_t>(
                                    arena * out_count)],
                                out_count);
  bo::evaluate_obs_spec(lowered.view(), snapshot,
                        &ref_views[static_cast<size_t>(
                            arena * out_count)],
                        out_count);
  bo::partial_evaluate_obs_spec(lowered.view(), state_raw,
                                &raw_views[static_cast<size_t>(
                                    arena * out_count)],
                                out_count);
  bool reported = false;
  for (size_t i = 0; i < got.size(); ++i) {
    if (same_float_bits(got[i], ref[i]) &&
        same_float_bits(raw_out[i], ref[i])) {
      continue;
    }
    const float diff = std::max(std::fabs(got[i] - ref[i]),
                                std::fabs(raw_out[i] - ref[i]));
    if (diff > g_max_abs_diff) g_max_abs_diff = diff;
    if (!reported && g_failures < 80) {
      std::printf(
          "FAIL %s arena=%d idx=%zu got=%.9g raw=%.9g want=%.9g\n", label,
          arena, i, got[i], raw_out[i], ref[i]);
      reported = true;
    }
    ++g_failures;
  }
}

void run_lowered_parity(const rl::ObsSpec& spec, const char* label,
                        const TestWorld& w, bool test_null_state) {
  auto lowered_result = rl::lower_obs_spec(spec);
  if (!lowered_result.has_value()) {
    std::printf("FAIL %s lower=%s\n", label,
                rl::format_spec_error(lowered_result.error()).c_str());
    ++g_failures;
    return;
  }
  const rl::LoweredObs& lowered = *lowered_result;
  const int32_t out_count = static_cast<int32_t>(lowered.outputs.size());
  const int64_t total = lowered.total_arena_floats(w.capacity);
  const size_t views_count =
      static_cast<size_t>(w.capacity) * static_cast<size_t>(out_count);
  auto run_one = [&](const rsc::env::RlStateSoa* rl_state) {
    std::vector<float> got(static_cast<size_t>(total), -12345.5f);
    std::vector<float> ref(static_cast<size_t>(total), -12345.5f);
    std::vector<float> raw_out(static_cast<size_t>(total), -12345.5f);
    std::vector<bo::ObsOutputView> got_views(views_count);
    std::vector<bo::ObsOutputView> ref_views(views_count);
    std::vector<bo::ObsOutputView> raw_views(views_count);
    std::vector<int64_t> offsets(static_cast<size_t>(out_count), 0);
    std::vector<int64_t> raw_offsets(static_cast<size_t>(out_count), 0);
    rl::make_obs_output_views(lowered, got.data(), w.capacity,
                              got_views.data(), offsets.data());
    rl::make_obs_output_views(lowered, ref.data(), w.capacity,
                              ref_views.data(), raw_offsets.data());
    rl::make_obs_output_views(lowered, raw_out.data(), w.capacity,
                              raw_views.data(), raw_offsets.data());
    for (int32_t a = 0; a < w.capacity; ++a) {
      const int32_t episode = w.episodes[static_cast<size_t>(a)];
      const int32_t total_steps = w.totals[static_cast<size_t>(a)];
      const bo::ObsSoaState soa_state =
          bo::make_obs_soa_state(w.arena_soa, rl_state, a, episode,
                                 total_steps);
      const bo::ObsRawState raw_state = bo::make_obs_raw_state(
          w.raw[static_cast<size_t>(a)], rl_state, a, episode, total_steps);
      compare_serial_outputs(
          soa_state, raw_state, lowered, a, got, ref, raw_out, got_views,
          ref_views, raw_views, w.arena_soa,
          w.raw[static_cast<size_t>(a)], rl_state, episode, total_steps,
          label);
    }
  };
  run_one(&w.rl_soa);
  if (test_null_state) run_one(nullptr);
}

rl::ObsSpec make_custom_frames_spec() {
  rl::ObsSpec spec;
  spec.outputs.push_back(rl::make_output_spec(
      "frames", rl::OutputLayout::kScalarFlat,
      rl::make_output_dimension({2, 80})));
  {
    rl::ScalarBlockSection sec;
    sec.output_id = 0;
    sec.start_offset = 0;
    sec.scope = rl::PlayerScope::kPerPlayer;
    sec.team_mirror = true;
    sec.frame = rl::ObsFrame::kTeamMirror;
    const ObsProperty car_props[6] = {
        ObsProperty::kPosX, ObsProperty::kPosY, ObsProperty::kPosZ,
        ObsProperty::kVelX, ObsProperty::kVelY, ObsProperty::kVelZ};
    for (ObsProperty p : car_props) {
      sec.fields.push_back(rl::make_obs_field(ObsSource::kSelfCar, p, 0,
                                              1.25f, -0.5f));
    }
    const ObsProperty ball_props[3] = {
        ObsProperty::kBallPosX, ObsProperty::kBallPosY, ObsProperty::kBallPosZ};
    for (ObsProperty p : ball_props) {
      sec.fields.push_back(rl::make_obs_field(ObsSource::kBall, p));
    }
    sec.fields.push_back(rl::make_obs_field(ObsSource::kBoostPad,
                                            ObsProperty::kPadPosX, 7));
    sec.fields.push_back(rl::make_obs_field(ObsSource::kBoostPad,
                                            ObsProperty::kPadPosY, 7));
    sec.fields.push_back(rl::make_obs_field(ObsSource::kBoostPad,
                                            ObsProperty::kPadPosZ, 7));
    spec.sections.emplace_back(std::move(sec));
  }
  {
    rl::ScalarBlockSection sec;
    sec.output_id = 0;
    sec.start_offset = 12;
    sec.scope = rl::PlayerScope::kPerPlayer;
    sec.frame = rl::ObsFrame::kCarLocal3D;
    const ObsProperty ball_pos[3] = {
        ObsProperty::kBallPosX, ObsProperty::kBallPosY, ObsProperty::kBallPosZ};
    for (ObsProperty p : ball_pos) {
      sec.fields.push_back(rl::make_obs_field(ObsSource::kBall, p));
    }
    const ObsProperty ball_vel[3] = {
        ObsProperty::kBallVelX, ObsProperty::kBallVelY, ObsProperty::kBallVelZ};
    for (ObsProperty p : ball_vel) {
      sec.fields.push_back(rl::make_obs_field(ObsSource::kBall, p));
    }
    const ObsProperty car_pos[3] = {ObsProperty::kPosX, ObsProperty::kPosY,
                                    ObsProperty::kPosZ};
    for (ObsProperty p : car_pos) {
      sec.fields.push_back(rl::make_obs_field(ObsSource::kSelfCar, p));
    }
    const ObsProperty fwd[3] = {
        ObsProperty::kBasisForwardX, ObsProperty::kBasisForwardY,
        ObsProperty::kBasisForwardZ};
    for (ObsProperty p : fwd) {
      sec.fields.push_back(rl::make_obs_field(ObsSource::kSelfCar, p));
    }
    spec.sections.emplace_back(std::move(sec));
  }
  {
    rl::ScalarBlockSection sec;
    sec.output_id = 0;
    sec.start_offset = 24;
    sec.scope = rl::PlayerScope::kPerPlayer;
    sec.frame = rl::ObsFrame::kYawLocal2D;
    const ObsProperty self_props[9] = {
        ObsProperty::kVelX,    ObsProperty::kVelY,     ObsProperty::kVelZ,
        ObsProperty::kAngVelX, ObsProperty::kAngVelY,  ObsProperty::kAngVelZ,
        ObsProperty::kPosX,    ObsProperty::kPosY,     ObsProperty::kPosZ};
    for (ObsProperty p : self_props) {
      sec.fields.push_back(rl::make_obs_field(ObsSource::kSelfCar, p, 0,
                                              0.75f, 1.5f));
    }
    const ObsProperty ball_vel[3] = {
        ObsProperty::kBallVelX, ObsProperty::kBallVelY, ObsProperty::kBallVelZ};
    for (ObsProperty p : ball_vel) {
      sec.fields.push_back(rl::make_obs_field(ObsSource::kBall, p));
    }
    sec.fields.push_back(rl::make_obs_field(ObsSource::kBoostPad,
                                            ObsProperty::kPadPosX, 3));
    sec.fields.push_back(rl::make_obs_field(ObsSource::kBoostPad,
                                            ObsProperty::kPadPosY, 3));
    sec.fields.push_back(rl::make_obs_field(ObsSource::kBoostPad,
                                            ObsProperty::kPadPosZ, 3));
    spec.sections.emplace_back(std::move(sec));
  }
  {
    rl::ScalarBlockSection sec;
    sec.output_id = 0;
    sec.start_offset = 39;
    sec.scope = rl::PlayerScope::kPerPlayer;
    sec.frame = rl::ObsFrame::kAnchorRelative;
    sec.anchor = rl::AnchorKind::kBall;
    const ObsProperty self_pos[3] = {ObsProperty::kPosX, ObsProperty::kPosY,
                                     ObsProperty::kPosZ};
    for (ObsProperty p : self_pos) {
      sec.fields.push_back(rl::make_obs_field(ObsSource::kSelfCar, p));
    }
    const ObsProperty opp_pos[3] = {ObsProperty::kPosX, ObsProperty::kPosY,
                                    ObsProperty::kPosZ};
    for (ObsProperty p : opp_pos) {
      sec.fields.push_back(rl::make_obs_field(ObsSource::kOpponentCar, p));
    }
    const ObsProperty ball_pos[3] = {
        ObsProperty::kBallPosX, ObsProperty::kBallPosY, ObsProperty::kBallPosZ};
    for (ObsProperty p : ball_pos) {
      sec.fields.push_back(rl::make_obs_field(ObsSource::kBall, p));
    }
    const ObsProperty ball_vel[3] = {
        ObsProperty::kBallVelX, ObsProperty::kBallVelY, ObsProperty::kBallVelZ};
    for (ObsProperty p : ball_vel) {
      sec.fields.push_back(rl::make_obs_field(ObsSource::kBall, p));
    }
    spec.sections.emplace_back(std::move(sec));
  }
  {
    rl::ScalarBlockSection sec;
    sec.output_id = 0;
    sec.start_offset = 51;
    sec.scope = rl::PlayerScope::kPerPlayer;
    sec.frame = rl::ObsFrame::kWorld;
    sec.fields.push_back(rl::make_obs_field(ObsSource::kEventContext,
                                            ObsProperty::kIsBlue, 0, 2.f,
                                            -1.f));
    sec.fields.push_back(rl::make_obs_field(ObsSource::kEventContext,
                                            ObsProperty::kIsOrange, 0, 2.f,
                                            -1.f));
    sec.fields.push_back(rl::make_obs_field(ObsSource::kEventContext,
                                            ObsProperty::kEpisodeStep));
    sec.fields.push_back(rl::make_obs_field(ObsSource::kStaticConstant,
                                            ObsProperty::kZero, 0, 3.f,
                                            2.f));
    sec.fields.push_back(rl::make_obs_field(ObsSource::kStaticConstant,
                                            ObsProperty::kOne, 0, -2.f,
                                            0.25f));
    for (int32_t c = 0; c < rl::kActionWidth; ++c) {
      sec.fields.push_back(rl::make_obs_field(
          ObsSource::kPreviousAction,
          static_cast<ObsProperty>(
              static_cast<int32_t>(ObsProperty::kPrevAction0) + c),
          0, 0.5f, -1.f));
    }
    sec.fields.push_back(rl::make_obs_field(ObsSource::kBoostPad,
                                            ObsProperty::kPadCooldown, 12));
    sec.fields.push_back(rl::make_obs_field(ObsSource::kBoostPad,
                                            ObsProperty::kPadActive, 12));
    sec.fields.push_back(rl::make_obs_field(ObsSource::kBoostPad,
                                            ObsProperty::kPadSize, 12));
    sec.fields.push_back(rl::make_obs_field(ObsSource::kSelfCar,
                                            ObsProperty::kHasFlip));
    sec.fields.push_back(rl::make_obs_field(ObsSource::kSelfCar,
                                            ObsProperty::kOnGround, 0, 1.f,
                                            0.125f));
    sec.fields.push_back(rl::make_obs_field(ObsSource::kSelfCar,
                                            ObsProperty::kBoost));
    sec.fields.push_back(rl::make_obs_field(ObsSource::kSelfCar,
                                            ObsProperty::kHasJump));
    sec.fields.push_back(rl::make_obs_field(ObsSource::kSelfCar,
                                            ObsProperty::kIsFlipping));
    sec.fields.push_back(rl::make_obs_field(ObsSource::kSelfCar,
                                            ObsProperty::kHasDoubleJumped));
    sec.fields.push_back(rl::make_obs_field(ObsSource::kBall,
                                            ObsProperty::kBallPosX, 0, 1.f,
                                            0.5f));
    spec.sections.emplace_back(std::move(sec));
  }
  return spec;
}

rl::ObsSpec make_action_no_reset_spec() {
  rl::ObsSpec spec;
  spec.outputs.push_back(rl::make_output_spec(
      "history_no_reset", rl::OutputLayout::kActionHistory,
      rl::make_output_dimension({2, 4, 8})));
  rl::ActionHistorySection hist;
  hist.output_id = 0;
  hist.start_offset = 0;
  hist.lags = 4;
  hist.scope = rl::PlayerScope::kPerPlayer;
  hist.reset_on_done = false;
  spec.sections.emplace_back(hist);
  return spec;
}

rl::ObsSpec make_custom_tokens_spec() {
  rl::ObsSpec spec;
  spec.outputs.push_back(rl::make_output_spec(
      "tokens", rl::OutputLayout::kEntityToken,
      rl::make_output_dimension({2, 5, 8})));
  spec.outputs.push_back(rl::make_output_spec(
      "shared_tokens", rl::OutputLayout::kEntityToken,
      rl::make_output_dimension({3, 4})));
  spec.outputs.push_back(rl::make_output_spec(
      "pads_player", rl::OutputLayout::kPadToken,
      rl::make_output_dimension({2, 34, 6})));
  spec.outputs.push_back(rl::make_output_spec(
      "pads_shared", rl::OutputLayout::kPadToken,
      rl::make_output_dimension({34, 3})));
  spec.outputs.push_back(rl::make_output_spec(
      "history", rl::OutputLayout::kActionHistory,
      rl::make_output_dimension({2, 4, 8})));
  spec.outputs.push_back(rl::make_output_spec(
      "mixed", rl::OutputLayout::kScalarFlat,
      rl::make_output_dimension({2, 24})));
  auto field8 = [](ObsSource source, ObsProperty prop, int32_t slot) {
    return rl::make_obs_field(source, prop, slot, 1.125f, -0.25f);
  };
  {
    rl::EntityTokenSection sec;
    sec.output_id = 0;
    sec.token_count = 5;
    sec.features_per_token = 8;
    sec.scope = rl::PlayerScope::kPerPlayer;
    sec.frame = rl::ObsFrame::kYawLocal2D;
    rl::EntityTokenRow r0;
    r0.entity = rl::TokenEntity::kSelfCar;
    r0.slot = 0;
    r0.fields = {
        field8(ObsSource::kSelfCar, ObsProperty::kPosX, 0),
        field8(ObsSource::kOpponentCar, ObsProperty::kPosY, 0),
        field8(ObsSource::kCarSlot, ObsProperty::kPosZ, 0),
        field8(ObsSource::kBall, ObsProperty::kBallPosX, 0),
        field8(ObsSource::kSelfCar, ObsProperty::kBoost, 0),
        field8(ObsSource::kSelfCar, ObsProperty::kHasFlip, 0),
        field8(ObsSource::kBall, ObsProperty::kBallVelZ, 0),
        field8(ObsSource::kPreviousAction, ObsProperty::kPrevAction0, 0)};
    rl::EntityTokenRow r1;
    r1.entity = rl::TokenEntity::kOpponentCar;
    r1.slot = 0;
    r1.fields = {
        field8(ObsSource::kOpponentCar, ObsProperty::kVelX, 0),
        field8(ObsSource::kOpponentCar, ObsProperty::kVelY, 0),
        field8(ObsSource::kOpponentCar, ObsProperty::kVelZ, 0),
        field8(ObsSource::kSelfCar, ObsProperty::kPosX, 0),
        field8(ObsSource::kBoostPad, ObsProperty::kPadPosX, 2),
        field8(ObsSource::kBoostPad, ObsProperty::kPadActive, 2),
        field8(ObsSource::kEventContext, ObsProperty::kIsBlue, 0),
        field8(ObsSource::kPreviousAction, ObsProperty::kPrevAction3, 0)};
    rl::EntityTokenRow r2;
    r2.entity = rl::TokenEntity::kBall;
    r2.slot = 0;
    r2.fields = {
        field8(ObsSource::kBall, ObsProperty::kBallPosX, 0),
        field8(ObsSource::kBall, ObsProperty::kBallPosY, 0),
        field8(ObsSource::kBall, ObsProperty::kBallPosZ, 0),
        field8(ObsSource::kBall, ObsProperty::kBallAngVelX, 0),
        field8(ObsSource::kBall, ObsProperty::kBallAngVelY, 0),
        field8(ObsSource::kBall, ObsProperty::kBallAngVelZ, 0),
        field8(ObsSource::kSelfCar, ObsProperty::kBoost, 0),
        field8(ObsSource::kOpponentCar, ObsProperty::kPosX, 0)};
    rl::EntityTokenRow r3;
    r3.entity = rl::TokenEntity::kZeroPad;
    r3.slot = 0;
    r3.fields = r2.fields;
    rl::EntityTokenRow r4;
    r4.entity = rl::TokenEntity::kCarSlot;
    r4.slot = 7;
    r4.fields = r0.fields;
    sec.tokens = {r0, r1, r2, r3, r4};
    spec.sections.emplace_back(std::move(sec));
  }
  {
    rl::EntityTokenSection sec;
    sec.output_id = 1;
    sec.token_count = 3;
    sec.features_per_token = 4;
    sec.scope = rl::PlayerScope::kShared;
    sec.frame = rl::ObsFrame::kWorld;
    rl::EntityTokenRow r0;
    r0.entity = rl::TokenEntity::kBall;
    r0.slot = 0;
    r0.fields = {
        rl::make_obs_field(ObsSource::kBall, ObsProperty::kBallPosX),
        rl::make_obs_field(ObsSource::kBall, ObsProperty::kBallPosZ),
        rl::make_obs_field(ObsSource::kStaticConstant, ObsProperty::kOne),
        rl::make_obs_field(ObsSource::kBall, ObsProperty::kBallAngVelX)};
    rl::EntityTokenRow r1;
    r1.entity = rl::TokenEntity::kCarSlot;
    r1.slot = 0;
    r1.fields = {
        rl::make_obs_field(ObsSource::kCarSlot, ObsProperty::kPosX, 0),
        rl::make_obs_field(ObsSource::kCarSlot, ObsProperty::kVelX, 0),
        rl::make_obs_field(ObsSource::kCarSlot, ObsProperty::kBoost, 0),
        rl::make_obs_field(ObsSource::kCarSlot, ObsProperty::kOnGround, 0)};
    rl::EntityTokenRow r2;
    r2.entity = rl::TokenEntity::kBoostPad;
    r2.slot = 5;
    r2.fields = {
        rl::make_obs_field(ObsSource::kBoostPad, ObsProperty::kPadPosX, 5),
        rl::make_obs_field(ObsSource::kBoostPad, ObsProperty::kPadCooldown,
                           5),
        rl::make_obs_field(ObsSource::kBoostPad, ObsProperty::kPadActive, 5),
        rl::make_obs_field(ObsSource::kBoostPad, ObsProperty::kPadSize, 5)};
    sec.tokens = {r0, r1, r2};
    spec.sections.emplace_back(std::move(sec));
  }
  {
    rl::PadTokenSection pad;
    pad.output_id = 2;
    pad.feature_count = 6;
    pad.layout = rl::PadTokenLayout::kPositionCooldownActiveSize;
    pad.scope = rl::PlayerScope::kPerPlayer;
    for (int32_t k = 0; k < rl::kNumBoostPads; ++k) {
      pad.pad_order[static_cast<size_t>(k)] = (k * 7 + 3) % 34;
      if (k < 34) {
        bool used = false;
        for (int32_t j = 0; j < k; ++j) {
          if (pad.pad_order[static_cast<size_t>(j)] ==
              pad.pad_order[static_cast<size_t>(k)]) {
            used = true;
          }
        }
        if (used) {
          std::array<bool, 34> seen{};
          for (int32_t j = 0; j < k; ++j) seen[static_cast<size_t>(
              pad.pad_order[static_cast<size_t>(j)])] = true;
          for (int32_t v = 0; v < 34; ++v) {
            if (!seen[static_cast<size_t>(v)]) {
              pad.pad_order[static_cast<size_t>(k)] = v;
              break;
            }
          }
        }
      }
    }
    spec.sections.emplace_back(pad);
  }
  {
    rl::PadTokenSection pad;
    pad.output_id = 3;
    pad.feature_count = 3;
    pad.layout = rl::PadTokenLayout::kCooldownActiveSize;
    pad.scope = rl::PlayerScope::kShared;
    for (int32_t k = 0; k < rl::kNumBoostPads; ++k) {
      pad.pad_order[static_cast<size_t>(k)] = 33 - k;
    }
    spec.sections.emplace_back(pad);
  }
  {
    rl::ActionHistorySection hist;
    hist.output_id = 4;
    hist.start_offset = 0;
    hist.lags = 4;
    hist.scope = rl::PlayerScope::kPerPlayer;
    hist.reset_on_done = true;
    spec.sections.emplace_back(hist);
  }
  {
    rl::ScalarBlockSection sec;
    sec.output_id = 5;
    sec.start_offset = 0;
    sec.scope = rl::PlayerScope::kPerPlayer;
    sec.frame = rl::ObsFrame::kYawLocal2D;
    const ObsProperty self_pos[3] = {ObsProperty::kPosX, ObsProperty::kPosY,
                                     ObsProperty::kPosZ};
    for (ObsProperty p : self_pos) {
      sec.fields.push_back(rl::make_obs_field(ObsSource::kSelfCar, p));
    }
    const ObsProperty opp_pos[3] = {ObsProperty::kPosX, ObsProperty::kPosY,
                                    ObsProperty::kPosZ};
    for (ObsProperty p : opp_pos) {
      sec.fields.push_back(rl::make_obs_field(ObsSource::kOpponentCar, p));
    }
    const ObsProperty ball_pos[3] = {
        ObsProperty::kBallPosX, ObsProperty::kBallPosY, ObsProperty::kBallPosZ};
    for (ObsProperty p : ball_pos) {
      sec.fields.push_back(rl::make_obs_field(ObsSource::kBall, p));
    }
    sec.fields.push_back(rl::make_obs_field(ObsSource::kSelfCar,
                                            ObsProperty::kBoost));
    sec.fields.push_back(rl::make_obs_field(ObsSource::kSelfCar,
                                            ObsProperty::kJumpTime));
    sec.fields.push_back(rl::make_obs_field(ObsSource::kSelfCar,
                                            ObsProperty::kFlipTime));
    sec.fields.push_back(rl::make_obs_field(ObsSource::kSelfCar,
                                            ObsProperty::kAirTime));
    sec.fields.push_back(rl::make_obs_field(ObsSource::kOpponentCar,
                                            ObsProperty::kHasFlip));
    sec.fields.push_back(rl::make_obs_field(ObsSource::kOpponentCar,
                                            ObsProperty::kOnGround));
    sec.fields.push_back(rl::make_obs_field(ObsSource::kOpponentCar,
                                            ObsProperty::kDemoed));
    spec.sections.emplace_back(std::move(sec));
    rl::ActionHistorySection hist;
    hist.output_id = 5;
    hist.start_offset = 16;
    hist.lags = 1;
    hist.scope = rl::PlayerScope::kPerPlayer;
    hist.reset_on_done = true;
    spec.sections.emplace_back(hist);
  }
  return spec;
}

void test_direct_fields(const TestWorld& w, const char* label) {
  for (int32_t a = 0; a < w.capacity; ++a) {
    const int32_t episode = w.episodes[static_cast<size_t>(a)];
    const int32_t total = w.totals[static_cast<size_t>(a)];
    bo::ObsSnapshot snap{};
    bo::ObsSnapshot snap_raw{};
    rl::fill_obs_snapshot_soa(w.arena_soa, &w.rl_soa, a, episode, total,
                              snap);
    rl::fill_obs_snapshot(w.raw[static_cast<size_t>(a)], &w.rl_soa, a,
                          episode, total, snap_raw);
    const bo::ObsSoaState st =
        bo::make_obs_soa_state(w.arena_soa, &w.rl_soa, a, episode, total);
    const bo::ObsRawState st_raw = bo::make_obs_raw_state(
        w.raw[static_cast<size_t>(a)], &w.rl_soa, a, episode, total);
    for (int32_t player_index : {-1, 0, 1, 2}) {
      for (int32_t source_i = 0; source_i <= 15; ++source_i) {
        const bo::ObsSource source = static_cast<bo::ObsSource>(source_i);
        for (int32_t prop_i = 0; prop_i <= 63; ++prop_i) {
          const bo::ObsProperty prop =
              static_cast<bo::ObsProperty>(prop_i);
          for (int32_t frame_i = 0; frame_i <= 5; ++frame_i) {
            const bo::ObsFrame frame = static_cast<bo::ObsFrame>(frame_i);
            for (int32_t anchor_i = 0; anchor_i < 6; ++anchor_i) {
              for (int32_t flag_i = 0; flag_i < 8; ++flag_i) {
                bo::ObsField field{};
                field.source = source;
                field.property = prop;
                field.frame = frame;
                field.scale = (prop_i % 5 == 0) ? 0.f : 1.375f;
                field.bias = static_cast<float>(frame_i - 2) * 0.25f;
                field.flags = static_cast<uint32_t>(flag_i);
                field.pad_index =
                    static_cast<int32_t>((prop_i + frame_i + a) % 36) - 1;
                field.lag = static_cast<int32_t>((prop_i + a) % 5);
                field.component =
                    static_cast<int32_t>((prop_i + frame_i + source_i) % 9);
                field.anchor.kind = static_cast<bo::ObsAnchorKind>(anchor_i);
                field.anchor.pos = {
                    0.25f + static_cast<float>(prop_i) * 0.125f,
                    -0.5f + static_cast<float>(frame_i) * 0.3f,
                    1.5f - static_cast<float>(a)};
                const float got =
                    bo::partial_eval_field(st, field, player_index);
                const float ref =
                    bo::eval_obs_field(snap, field, player_index);
                const float got_raw =
                    bo::partial_eval_field(st_raw, field, player_index);
                const float ref_raw =
                    bo::eval_obs_field(snap_raw, field, player_index);
                if (!same_float_bits(got, ref) ||
                    !same_float_bits(got_raw, ref_raw)) {
                  if (g_failures < 20) {
                    std::printf(
                        "FAIL direct %s arena=%d player=%d source=%d prop=%d "
                        "frame=%d anchor=%d flags=%d got=%.9g ref=%.9g "
                        "raw=%.9g rawref=%.9g\n",
                        label, a, player_index, source_i, prop_i, frame_i,
                        anchor_i, flag_i, got, ref, got_raw, ref_raw);
                  }
                  ++g_failures;
                }
              }
            }
          }
        }
      }
    }
  }
}

void test_scalar_tile_simulation(const TestWorld& w, const rl::ObsSpec& spec,
                                 const char* label) {
  auto lowered_result = rl::lower_obs_spec(spec);
  if (!lowered_result.has_value() || lowered_result->scalar_blocks.empty()) {
    fail(label);
    return;
  }
  const rl::LoweredObs& lowered = *lowered_result;
  const int32_t out_count = static_cast<int32_t>(lowered.outputs.size());
  const int64_t total = lowered.total_arena_floats(w.capacity);
  std::vector<float> serial(static_cast<size_t>(total), -999.f);
  std::vector<float> tiled(static_cast<size_t>(total), -999.f);
  std::vector<bo::ObsOutputView> serial_views(
      static_cast<size_t>(w.capacity * out_count));
  std::vector<bo::ObsOutputView> tiled_views(
      static_cast<size_t>(w.capacity * out_count));
  std::vector<int64_t> offsets(static_cast<size_t>(out_count), 0);
  rl::make_obs_output_views(lowered, serial.data(), w.capacity,
                            serial_views.data(), offsets.data());
  rl::make_obs_output_views(lowered, tiled.data(), w.capacity,
                            tiled_views.data(), offsets.data());
  for (int32_t a = 0; a < w.capacity; ++a) {
    const bo::ObsSoaState st = bo::make_obs_soa_state(
        w.arena_soa, &w.rl_soa, a, w.episodes[static_cast<size_t>(a)],
        w.totals[static_cast<size_t>(a)]);
    bo::partial_evaluate_obs_spec(lowered.view(), st,
                                  &serial_views[static_cast<size_t>(
                                      a * out_count)],
                                  out_count);
  }
  constexpr int32_t kChunk = 32;
  for (const bo::ScalarBlockSection& section : lowered.scalar_blocks) {
    if (section.output_id < 0 || section.output_id >= out_count) continue;
    const rl::LoweredObsOutput& output_desc =
        lowered.outputs[static_cast<size_t>(section.output_id)];
    const int32_t width =
        static_cast<int32_t>(output_desc.per_player_elements);
    const int32_t stride = output_desc.scope_players == 2 ? width : 0;
    const int32_t field_count = bo::obs_clamp_int(
        section.field_count, 0, bo::kObsMaxScalarFields);
    const int32_t chunks = (field_count + kChunk - 1) / kChunk;
    for (int32_t chunk = 0; chunk < chunks; ++chunk) {
      const int32_t begin = chunk * kChunk;
      const int32_t n = std::min(kChunk, field_count - begin);
      for (int32_t player = 0; player < 2; ++player) {
        if (section.scope == bo::ObsScope::kShared && player != 0) continue;
        float tile[2][32][33] = {};
        for (int32_t lane = 0; lane < 32; ++lane) {
          const int32_t arena = lane;
          if (arena >= w.capacity) continue;
          const bo::ObsSoaState st = bo::make_obs_soa_state(
              w.arena_soa, &w.rl_soa, arena,
              w.episodes[static_cast<size_t>(arena)],
              w.totals[static_cast<size_t>(arena)]);
          for (int32_t f = 0; f < n; ++f) {
            const int32_t field_index = begin + f;
            const int32_t out_index = section.start + field_index;
            if (!bo::row_index_ok(out_index, width)) continue;
            tile[0][lane][f] = bo::partial_eval_field(
                st, section.fields[field_index], player);
          }
        }
        for (int32_t lane = 0; lane < n; ++lane) {
          if (!bo::row_index_ok(section.start + begin + lane, width)) {
            continue;
          }
          for (int32_t r = 0; r < 32; ++r) {
            if (r >= w.capacity) break;
            const int64_t base =
                offsets[static_cast<size_t>(section.output_id)] +
                static_cast<int64_t>(r) * output_desc.env_elements +
                static_cast<int64_t>(player) * stride;
            tiled[static_cast<size_t>(base + section.start + begin + lane)] =
                tile[0][r][lane];
          }
        }
      }
    }
  }
  for (size_t i = 0; i < serial.size(); ++i) {
    if (!same_float_bits(serial[i], tiled[i])) {
      if (g_failures < 20) {
        std::printf("FAIL tile %s idx=%zu serial=%.9g tiled=%.9g\n", label,
                    i, serial[i], tiled[i]);
      }
      ++g_failures;
    }
  }
}

}

int main() {
  std::printf("sizeof(ObsSnapshot)=%zu sizeof(Arena1v1)=%zu\n",
              sizeof(rsc::obs::ObsSnapshot), sizeof(rsc::env::Arena1v1));
  const TestWorld world = make_world(20261219u, 5);
  run_lowered_parity(rl::make_raw_flat_obs_spec(), "raw_flat", world, true);
  run_lowered_parity(rl::make_nexto_obs_spec(), "nexto", world, true);
  const rl::ObsSpec frames = make_custom_frames_spec();
  run_lowered_parity(frames, "custom_frames", world, true);
  const rl::ObsSpec tokens = make_custom_tokens_spec();
  run_lowered_parity(tokens, "custom_tokens", world, true);
  const rl::ObsSpec no_reset = make_action_no_reset_spec();
  run_lowered_parity(no_reset, "action_no_reset", world, true);
  test_direct_fields(world, "all_fields");
  test_scalar_tile_simulation(world, frames, "custom_frames_tile");
  test_scalar_tile_simulation(world, rl::make_raw_flat_obs_spec(),
                              "raw_flat_tile");
  std::printf("rl_obs_soa failures=%d max_abs_diff=%.9g\n", g_failures,
              g_max_abs_diff);
  return g_failures == 0 ? 0 : 1;
}
