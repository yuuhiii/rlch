#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "rsc/boost_pads.h"
#include "rsc/env_step.h"
#include "rsc/rl_obs.h"
#include "rsc/rl_obs_lower.h"
#include "rsc/rl_qm_profile.h"
#include "rsc/rl_spec.h"

namespace {

using rsc::Vec3;
namespace bo = rsc::obs;
namespace rl = rsc::rl;

int g_failures = 0;

void fail(const char* label, int32_t row, int32_t col) {
  if (g_failures < 60) {
    std::printf("FAIL %s row=%d col=%d\n", label, row, col);
    if (row < 0 && col < 0) std::printf("FAIL %s\n", label);
  }
  ++g_failures;
}

void expect_true(bool condition, const char* label) {
  if (!condition) fail(label, -1, -1);
}

void expect_int(int64_t got, int64_t want, const char* label) {
  if (got == want) return;
  if (g_failures < 60) {
    std::printf("FAIL %s got=%lld want=%lld\n", label,
                static_cast<long long>(got), static_cast<long long>(want));
  }
  ++g_failures;
}

void expect_near(float got, float want, float tolerance, const char* label,
                 int32_t row, int32_t col) {
  if (std::fabs(got - want) <= tolerance) return;
  if (g_failures < 60) {
    std::printf("FAIL %s row=%d col=%d got=%.9g want=%.9g\n", label, row,
                col, got, want);
  }
  ++g_failures;
}

constexpr float kQmPadLocs[34][3] = {
    {0.0f, -4240.0f, 70.0f},     {-1792.0f, -4184.0f, 70.0f},
    {1792.0f, -4184.0f, 70.0f},  {-940.0f, -3308.0f, 70.0f},
    {940.0f, -3308.0f, 70.0f},   {0.0f, -2816.0f, 70.0f},
    {-3584.0f, -2484.0f, 70.0f}, {3584.0f, -2484.0f, 70.0f},
    {-1788.0f, -2300.0f, 70.0f}, {1788.0f, -2300.0f, 70.0f},
    {-2048.0f, -1036.0f, 70.0f}, {0.0f, -1024.0f, 70.0f},
    {2048.0f, -1036.0f, 70.0f},  {-1024.0f, 0.0f, 70.0f},
    {1024.0f, 0.0f, 70.0f},      {-2048.0f, 1036.0f, 70.0f},
    {0.0f, 1024.0f, 70.0f},      {2048.0f, 1036.0f, 70.0f},
    {-1788.0f, 2300.0f, 70.0f},  {1788.0f, 2300.0f, 70.0f},
    {-3584.0f, 2484.0f, 70.0f},  {3584.0f, 2484.0f, 70.0f},
    {0.0f, 2816.0f, 70.0f},      {-940.0f, 3308.0f, 70.0f},
    {940.0f, 3308.0f, 70.0f},    {-1792.0f, 4184.0f, 70.0f},
    {1792.0f, 4184.0f, 70.0f},   {0.0f, 4240.0f, 70.0f},
    {-3584.0f, 0.0f, 73.0f},     {3584.0f, 0.0f, 73.0f},
    {-3072.0f, 4096.0f, 73.0f},  {3072.0f, 4096.0f, 73.0f},
    {-3072.0f, -4096.0f, 73.0f}, {3072.0f, -4096.0f, 73.0f}};

std::array<int32_t, rl::kNumBoostPads> direct_pad_order() {
  const rsc::pads::PadLayout layout = rsc::pads::make_pad_layout();
  std::array<int32_t, rl::kNumBoostPads> order{};
  for (int32_t k = 0; k < rl::kNumBoostPads; ++k) {
    float best_d = 1e30f;
    int32_t best_j = 0;
    for (int32_t j = 0; j < rl::kNumBoostPads; ++j) {
      const float dx = layout.pos_uu[j].x - kQmPadLocs[k][0];
      const float dy = layout.pos_uu[j].y - kQmPadLocs[k][1];
      const float d = dx * dx + dy * dy;
      if (d < best_d) {
        best_d = d;
        best_j = j;
      }
    }
    order[k] = best_j;
  }
  return order;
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

void randomize_car(rsc::car::State& c, std::mt19937& rng) {
  c.pos = rand_vec(rng, 40.f);
  c.pos.z = urand(rng, -4.f, 10.f);
  c.vel = rand_vec(rng, 45.f);
  c.ang_vel = rand_vec(rng, 6.f);
  c.basis = random_basis(rng);
  c.is_on_ground = coin(rng);
  c.has_jumped = coin(rng);
  c.has_double_jumped = coin(rng);
  c.has_flipped = coin(rng);
  c.is_flipping = coin(rng);
  c.is_jumping = coin(rng);
  c.is_boosting = coin(rng);
  c.is_supersonic = coin(rng);
  c.world_contact = coin(rng);
  c.is_demoed = coin(rng);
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
}

rsc::env::Arena1v1 random_arena(std::mt19937& rng, uint32_t seed) {
  rsc::env::Arena1v1 a;
  rsc::env::reset_1v1_kickoff(a, seed);
  a.ball.pos = rand_vec(rng, 40.f);
  a.ball.pos.z = urand(rng, 0.f, 12.f);
  a.ball.vel = rand_vec(rng, 50.f);
  a.ball.ang_vel = rand_vec(rng, 7.f);
  for (int32_t k = 0; k < 2; ++k) randomize_car(a.cars[k], rng);
  for (int32_t i = 0; i < rsc::pads::kNumPads; ++i) {
    a.pads.cooldown[i] = (rng() % 5u) == 0u ? 0.f : urand(rng, 0.f, 10.f);
    a.pads.prev_locked[i] = static_cast<uint8_t>(rng() & 3u);
  }
  a.tick = rng();
  a.rng_state = rng() != 0u ? rng() : 1u;
  return a;
}

void set_history(rsc::env::RlStateSoa& soa, int32_t arena,
                 std::mt19937& rng) {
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

struct QmReference {
  float players[8][56]{};
  float state[8][29]{};
  float ball[13]{};
  float pads[34][3]{};
  float game[7]{};
};

bool flag_set(const bo::ObsCar& car, uint32_t flag) {
  return (car.flags & flag) != 0u;
}

QmReference direct_reference(const bo::ObsSnapshot& s, int32_t tick_skip) {
  QmReference ref;
  for (int32_t c = 0; c < 2; ++c) {
    const bo::ObsCar& cs = s.cars[c];
    float* pr = ref.players[c];
    pr[0] = 1.f;
    pr[1] = static_cast<float>(c);
    pr[2] = cs.pos.x;
    pr[3] = cs.pos.y;
    pr[4] = cs.pos.z;
    pr[5] = cs.vel.x;
    pr[6] = cs.vel.y;
    pr[7] = cs.vel.z;
    pr[8] = cs.ang_vel.x;
    pr[9] = cs.ang_vel.y;
    pr[10] = cs.ang_vel.z;
    pr[14] = cs.basis.c0.x;
    pr[15] = cs.basis.c0.y;
    pr[16] = cs.basis.c0.z;
    pr[17] = cs.basis.c1.x;
    pr[18] = cs.basis.c1.y;
    pr[19] = cs.basis.c1.z;
    pr[20] = cs.basis.c2.x;
    pr[21] = cs.basis.c2.y;
    pr[22] = cs.basis.c2.z;
    pr[23] = cs.boost;
    pr[24] = flag_set(cs, bo::kCarFlagDemoed) ? cs.demo_respawn_timer : -1.f;
    pr[25] = flag_set(cs, bo::kCarFlagIsSupersonic) ? 1.f : 0.f;
    float air_st = 0.f;
    if (!flag_set(cs, bo::kCarFlagOnGround)) {
      if (flag_set(cs, bo::kCarFlagIsFlipping)) {
        air_st = 3.f;
      } else if (flag_set(cs, bo::kCarFlagIsJumping)) {
        air_st = 1.f;
      } else if (flag_set(cs, bo::kCarFlagHasDoubleJumped)) {
        air_st = 2.f;
      } else {
        air_st = 4.f;
      }
    }
    pr[26] = air_st;
    pr[27] = flag_set(cs, bo::kCarFlagHasJumped) ? 1.f : 0.f;
    pr[28] = flag_set(cs, bo::kCarFlagHasDoubleJumped) ? 1.f : 0.f;
    pr[29] = flag_set(cs, bo::kCarFlagHasFlipped) ? 1.f : 0.f;
    pr[30] = cs.flip_time;
    pr[31] = cs.flip_rel_torque.y;
    pr[32] = cs.flip_rel_torque.x;
    for (int32_t k = 0; k < 8; ++k) pr[47 + k] = s.prev_actions[c][0][k];
    pr[55] = std::max(0.f, 1.25f - cs.air_time_since_jump);

    float* sr = ref.state[c];
    sr[0] = 1.f;
    sr[1] = flag_set(cs, bo::kCarFlagHasJumped) ? 1.f : 0.f;
    sr[2] = flag_set(cs, bo::kCarFlagHasDoubleJumped) ? 1.f : 0.f;
    sr[3] = flag_set(cs, bo::kCarFlagHasFlipped) ? 1.f : 0.f;
    sr[4] = flag_set(cs, bo::kCarFlagIsJumping) ? 1.f : 0.f;
    sr[5] = flag_set(cs, bo::kCarFlagIsFlipping) ? 1.f : 0.f;
    sr[6] = (cs.boosting_time > 0.f && cs.boost > 0.f) ? 1.f : 0.f;
    sr[7] = flag_set(cs, bo::kCarFlagOnGround) ? 1.f : 0.f;
    sr[8] = cs.jump_time;
    sr[9] = cs.air_time;
    sr[10] = cs.air_time_since_jump;
    sr[11] = cs.flip_time;
    sr[12] = cs.boosting_time;
    sr[13] = cs.handbrake_val;
    sr[14] = cs.boost;
    sr[15] = cs.flip_rel_torque.x;
    sr[16] = cs.flip_rel_torque.y;
    sr[17] = cs.flip_rel_torque.z;
    sr[26] = flag_set(cs, bo::kCarFlagDemoed) ? 1.f : 0.f;
    sr[27] = cs.demo_respawn_timer;
    sr[28] = flag_set(cs, bo::kCarFlagOnGround) ? 1.f : 0.f;
  }
  float* br = ref.ball;
  br[0] = 1.f;
  br[1] = s.ball.pos.x;
  br[2] = s.ball.pos.y;
  br[3] = s.ball.pos.z;
  br[4] = s.ball.vel.x;
  br[5] = s.ball.vel.y;
  br[6] = s.ball.vel.z;
  br[7] = s.ball.ang_vel.x;
  br[8] = s.ball.ang_vel.y;
  br[9] = s.ball.ang_vel.z;

  const std::array<int32_t, 34> order = direct_pad_order();
  for (int32_t k = 0; k < 34; ++k) {
    const bo::ObsPad& ps = s.pads[order[k]];
    const bool active = (ps.flags & bo::kPadFlagActive) != 0u;
    const bool big = (ps.flags & bo::kPadFlagBig) != 0u;
    float* dr = ref.pads[k];
    dr[0] = active ? 0.f : (big ? (10.f - ps.cooldown) : (4.f - ps.cooldown));
    dr[1] = active ? 1.f : 0.f;
    dr[2] = big ? 1.f : 0.f;
  }
  float* gr = ref.game;
  gr[0] = 3.f;
  gr[1] = static_cast<float>(s.episode_steps * tick_skip) / 120.f;
  gr[2] = 300.f;
  gr[3] = 0.f;
  gr[4] = 0.f;
  gr[5] = 0.f;
  gr[6] = 0.f;
  return ref;
}

void verify_views(const rl::LoweredObs& lowered, const bo::ObsSnapshot& snap,
                  const bo::ObsOutputView* views, int32_t tick_skip,
                  const char* label) {
  const QmReference ref = direct_reference(snap, tick_skip);
  const int32_t widths[5] = {208, 136, 10, 68, 7};
  for (int32_t id = 0; id < 5; ++id) {
    expect_int(views[id].width, widths[id], label);
    expect_int(views[id].player_stride, 0, label);
  }
  const float* pout = views[0].data;
  for (int32_t row = 0; row < 8; ++row) {
    for (int32_t col = 0; col < rl::kQmPlayersSubsetWidth; ++col) {
      const float want =
          row < 2 ? ref.players[row][rl::kQmPlayersColumns[col]] : 0.f;
      expect_near(pout[row * rl::kQmPlayersSubsetWidth + col], want, 0.f, label,
                  row, col);
    }
  }
  const float* sout = views[1].data;
  for (int32_t row = 0; row < 8; ++row) {
    for (int32_t col = 0; col < rl::kQmStateSubsetWidth; ++col) {
      const float want =
          row < 2 ? ref.state[row][rl::kQmStateColumns[col]] : 0.f;
      expect_near(sout[row * rl::kQmStateSubsetWidth + col], want, 0.f, label,
                  row, col);
    }
  }
  for (int32_t col = 0; col < rl::kQmBallSubsetWidth; ++col) {
    expect_near(views[2].data[col], ref.ball[rl::kQmBallColumns[col]], 0.f,
                label, 0, col);
  }
  for (int32_t row = 0; row < 34; ++row) {
    for (int32_t col = 0; col < rl::kQmPadsSubsetWidth; ++col) {
      expect_near(views[3].data[row * rl::kQmPadsSubsetWidth + col],
                  ref.pads[row][rl::kQmPadsColumns[col]], 0.f, label, row,
                  col);
    }
  }
  for (int32_t col = 0; col < rl::kQmGameSubsetWidth; ++col) {
    expect_near(views[4].data[col], ref.game[col], 1e-6f, label, 0, col);
  }
}

void verify_snapshot(const rl::LoweredObs& lowered, const bo::ObsSnapshot& snap,
                     int32_t tick_skip, const char* label) {
  std::vector<float> buffer(static_cast<size_t>(lowered.env_numel), -777.f);
  bo::ObsOutputView views[5]{};
  int64_t offsets[5]{};
  rl::make_obs_output_views(lowered, buffer.data(), 1, views, offsets);
  bo::evaluate_obs_spec(lowered.view(), snap, views, 5);
  verify_views(lowered, snap, views, tick_skip, label);
  int64_t expected_offset = 0;
  for (int32_t id = 0; id < 5; ++id) {
    expect_int(offsets[id], expected_offset, label);
    expected_offset += lowered.outputs[id].env_elements;
  }
  expect_int(expected_offset, lowered.env_numel, label);
}

void test_structure() {
  const rl::ObsSpec spec = rl::make_questionmark_obs_spec();
  auto valid = rl::validate_obs_spec(spec);
  if (!valid.has_value()) {
    if (g_failures < 60) {
      std::printf("FAIL validate: %s\n",
                  rl::format_spec_error(valid.error()).c_str());
    }
    ++g_failures;
  }
  expect_int(spec.outputs.size(), 5, "qm_output_count");
  expect_int(spec.sections.size(), 5, "qm_section_count");
  const char* names[5] = {"players", "state", "ball", "pads", "game"};
  const rl::OutputLayout layouts[5] = {
      rl::OutputLayout::kEntityToken, rl::OutputLayout::kEntityToken,
      rl::OutputLayout::kScalarFlat, rl::OutputLayout::kEntityToken,
      rl::OutputLayout::kScalarFlat};
  const int64_t sizes[5][2] = {{8, 26}, {8, 17}, {10, 0}, {34, 2}, {7, 0}};
  for (int32_t id = 0; id < 5; ++id) {
    expect_true(spec.outputs[id].name == names[id], "qm_output_name");
    expect_true(spec.outputs[id].layout == layouts[id], "qm_output_layout");
    expect_int(spec.outputs[id].shape.sizes[0], sizes[id][0], "qm_shape0");
    expect_int(spec.outputs[id].shape.sizes[1], sizes[id][1], "qm_shape1");
  }
  auto lowered = rl::lower_obs_spec(spec);
  if (!lowered.has_value()) {
    if (g_failures < 60) {
      std::printf("FAIL lower: %s\n",
                  rl::format_spec_error(lowered.error()).c_str());
    }
    ++g_failures;
    return;
  }
  const int64_t elements[5] = {208, 136, 10, 68, 7};
  for (int32_t id = 0; id < 5; ++id) {
    const rl::LoweredObsOutput& out = lowered->outputs[id];
    expect_int(out.scope_players, 1, "qm_scope_players");
    expect_int(out.per_player_elements, elements[id], "qm_output_elements");
    expect_int(out.env_elements, elements[id], "qm_env_elements");
  }
  expect_int(lowered->env_numel, 429, "qm_env_numel");
  expect_int(lowered->scalar_blocks.size(), 2, "qm_scalar_blocks");
  expect_int(lowered->entity_tokens.size(), 4, "qm_entity_tokens");
  expect_int(lowered->pad_tokens.size(), 1, "qm_pad_tokens");
  expect_int(lowered->action_histories.size(), 0, "qm_action_histories");
  expect_true(lowered->pad_tokens[0].stride == 2, "qm_pad_stride");
  expect_true(lowered->pad_tokens[0].output_id == 3, "qm_pad_output");
  const std::array<int32_t, 34> order = rl::questionmark_pad_order();
  for (int32_t k = 0; k < 34; ++k) {
    expect_int(lowered->pad_tokens[0].pad_order[k], order[k], "qm_pad_order");
  }
  std::array<bool, 34> seen{};
  for (int32_t k = 0; k < 34; ++k) {
    expect_true(order[k] >= 0 && order[k] < 34, "qm_pad_range");
    if (order[k] >= 0 && order[k] < 34) seen[order[k]] = true;
  }
  for (int32_t k = 0; k < 34; ++k) {
    expect_true(seen[k], "qm_pad_permutation");
    expect_int(order[k], direct_pad_order()[k], "qm_pad_direct_order");
  }
}

void test_metadata() {
  const std::array<int32_t, 26> players = {
      0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 14, 15,
      16, 17, 18, 19, 20, 21, 22, 23, 25, 27, 28, 29, 30};
  const std::array<int32_t, 17> state = {0,  1,  2,  3,  4,  5,  7,  8,  9,
                                         10, 11, 12, 13, 14, 26, 27, 28};
  const std::array<int32_t, 10> ball = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  const std::array<int32_t, 2> pads = {1, 2};
  const std::array<int32_t, 7> game = {0, 1, 2, 3, 4, 5, 6};
  for (size_t i = 0; i < players.size(); ++i) {
    expect_int(rl::kQmPlayersColumns[i], players[i], "qm_players_columns");
  }
  for (size_t i = 0; i < state.size(); ++i) {
    expect_int(rl::kQmStateColumns[i], state[i], "qm_state_columns");
  }
  for (size_t i = 0; i < ball.size(); ++i) {
    expect_int(rl::kQmBallColumns[i], ball[i], "qm_ball_columns");
  }
  for (size_t i = 0; i < pads.size(); ++i) {
    expect_int(rl::kQmPadsColumns[i], pads[i], "qm_pads_columns");
  }
  for (size_t i = 0; i < game.size(); ++i) {
    expect_int(rl::kQmGameColumns[i], game[i], "qm_game_columns");
  }
  expect_true(rl::kQmPlayersColumns.size() + 30 == 56, "qm_players_gap_count");
  expect_true(rl::kQmStateColumns.size() + 12 == 29, "qm_state_gap_count");
  expect_true(rl::kQmBallColumns.size() + 3 == 13, "qm_ball_gap_count");
  expect_true(rl::kQmPadsColumns.size() + 1 == 3, "qm_pads_gap_count");
  expect_true(rl::kQmGameColumns.size() == 7, "qm_game_complete");
}

void test_handcrafted() {
  rsc::env::Arena1v1 a{};
  a.ball.pos = {1.f, -2.f, 3.f};
  a.ball.vel = {4.f, 5.f, -6.f};
  a.ball.ang_vel = {0.25f, -0.5f, 0.75f};
  a.cars[0].pos = {100.f, 200.f, 17.f};
  a.cars[0].vel = {1.f, 2.f, 3.f};
  a.cars[0].ang_vel = {-1.f, -2.f, -3.f};
  a.cars[0].basis = {{1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {0.f, 0.f, 1.f}};
  a.cars[0].boost = 33.f;
  a.cars[0].is_on_ground = true;
  a.cars[0].demo_respawn_timer = 9.f;
  a.cars[0].flip_time = 0.125f;
  a.cars[0].jump_time = 0.25f;
  a.cars[0].air_time = 0.375f;
  a.cars[0].air_time_since_jump = 0.5f;
  a.cars[0].boosting_time = 0.75f;
  a.cars[0].handbrake_val = 0.875f;
  a.cars[1].pos = {-300.f, 400.f, 50.f};
  a.cars[1].vel = {-7.f, 8.f, 9.f};
  a.cars[1].ang_vel = {0.5f, 0.25f, -0.125f};
  a.cars[1].basis = {{0.f, 1.f, 0.f}, {-1.f, 0.f, 0.f}, {0.f, 0.f, 1.f}};
  a.cars[1].boost = 0.f;
  a.cars[1].is_on_ground = false;
  a.cars[1].is_flipping = true;
  a.cars[1].is_supersonic = true;
  a.cars[1].is_demoed = true;
  a.cars[1].has_jumped = true;
  a.cars[1].has_flipped = true;
  a.cars[1].demo_respawn_timer = 2.5f;
  a.cars[1].flip_time = 1.25f;
  a.cars[1].air_time_since_jump = 0.625f;
  a.cars[1].boosting_time = 2.f;
  a.cars[1].flip_rel_torque = {3.f, 4.f, 5.f};
  for (int32_t i = 0; i < 34; ++i) {
    a.pads.cooldown[i] = i % 3 == 0 ? 0.f : static_cast<float>(i) * 0.25f;
  }
  std::vector<uint32_t> words(static_cast<size_t>(rsc::env::soa::kRlStateWords),
                              0u);
  rsc::env::RlStateSoa soa{words.data(), 1};
  rsc::env::RlStateSoaView view = rsc::env::rl_state_view(soa, 0);
  for (int32_t p = 0; p < 2; ++p) {
    for (int32_t c = 0; c < 8; ++c) {
      view.set_prev_action(p, 0, c, static_cast<float>(p * 10 + c + 1));
    }
  }
  const rl::ObsSpec spec = rl::make_questionmark_obs_spec();
  auto lowered = rl::lower_obs_spec(spec);
  expect_true(lowered.has_value(), "qm_handcrafted_lower");
  if (!lowered.has_value()) return;
  bo::ObsSnapshot snap{};
  rl::fill_obs_snapshot(a, &soa, 0, 15, 1234, snap);
  verify_snapshot(*lowered, snap, rl::kQmTickSkip, "qm_handcrafted");
  rl::ObsSpec scaled_spec = rl::make_questionmark_obs_spec(4);
  auto scaled = rl::lower_obs_spec(scaled_spec);
  expect_true(scaled.has_value(), "qm_tick4_lower");
  if (scaled.has_value()) {
    verify_snapshot(*scaled, snap, 4, "qm_handcrafted_tick4");
  }
}

void test_randomized() {
  const int32_t cap = 3;
  std::vector<std::array<rsc::env::Arena1v1, 3>> arena_sets;
  arena_sets.reserve(12);
  for (int32_t trial = 0; trial < 24; ++trial) {
    std::mt19937 rng(static_cast<uint32_t>(9301 + trial * 97));
    rsc::env::Arena1v1 a = random_arena(rng, static_cast<uint32_t>(trial + 3));
    std::vector<uint32_t> rl_words(
        static_cast<size_t>(rsc::env::soa::kRlStateWords) * cap, 0xA5A5A5A5u);
    rsc::env::RlStateSoa soa{rl_words.data(), cap};
    const int32_t arena = trial % cap;
    set_history(soa, arena, rng);
    const int32_t ep = trial % 5 == 0 ? 0 : static_cast<int32_t>(rng() % 200);
    const int32_t total = static_cast<int32_t>(rng() % 100000);
    const rl::ObsSpec spec = rl::make_questionmark_obs_spec();
    auto lowered = rl::lower_obs_spec(spec);
    expect_true(lowered.has_value(), "qm_random_lower");
    if (!lowered.has_value()) return;
    bo::ObsSnapshot snap{};
    rl::fill_obs_snapshot(a, &soa, arena, ep, total, snap);
    verify_snapshot(*lowered, snap, rl::kQmTickSkip, "qm_randomized");
  }

  const int32_t arena_count = 3;
  std::vector<uint32_t> rl_words(
      static_cast<size_t>(rsc::env::soa::kRlStateWords) * arena_count, 0u);
  rsc::env::RlStateSoa soa{rl_words.data(), arena_count};
  std::array<rsc::env::Arena1v1, 3> arenas;
  for (int32_t a = 0; a < arena_count; ++a) {
    std::mt19937 rng(static_cast<uint32_t>(4400 + a * 131));
    arenas[a] = random_arena(rng, static_cast<uint32_t>(19 + a));
    set_history(soa, a, rng);
  }
  const int32_t tick_skip = 6;
  auto lowered = rl::lower_obs_spec(rl::make_questionmark_obs_spec(tick_skip));
  expect_true(lowered.has_value(), "qm_multi_lower");
  if (!lowered.has_value()) return;
  std::vector<float> buffer(
      static_cast<size_t>(lowered->total_arena_floats(arena_count)), -777.f);
  std::vector<bo::ObsOutputView> views(
      static_cast<size_t>(arena_count * lowered->outputs.size()));
  std::vector<int64_t> offsets(lowered->outputs.size());
  rl::make_obs_output_views(*lowered, buffer.data(), arena_count, views.data(),
                            offsets.data());
  std::array<bo::ObsSnapshot, 3> snaps{};
  for (int32_t a = 0; a < arena_count; ++a) {
    rl::fill_obs_snapshot(arenas[a], &soa, a, 7 + a * 11, 500 + a, snaps[a]);
    bo::evaluate_obs_spec(lowered->view(), snaps[a],
                          views.data() + a * lowered->outputs.size(),
                          static_cast<int32_t>(lowered->outputs.size()));
  }
  for (int32_t a = 0; a < arena_count; ++a) {
    verify_views(*lowered, snaps[a],
                 views.data() + a * lowered->outputs.size(), tick_skip,
                 "qm_multi_arena");
    for (size_t id = 0; id < lowered->outputs.size(); ++id) {
      const int64_t base =
          offsets[id] + a * lowered->outputs[id].env_elements;
      expect_true(views[a * lowered->outputs.size() + id].data ==
                      buffer.data() + base,
                  "qm_multi_view_pointer");
    }
  }
}

}

int main() {
  test_structure();
  test_metadata();
  test_handcrafted();
  test_randomized();
  std::printf("failures=%d\n", g_failures);
  return g_failures == 0 ? 0 : 1;
}
