#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "rsc/rl_spec.h"

using namespace rsc::rl;

static_assert(sizeof(RlRuntimeParams) == 1408);
static_assert(std::is_trivially_copyable_v<RlRuntimeParams>);

namespace {

int g_failures = 0;

#define CHECK(cond)                                               \
  do {                                                            \
    if (!(cond)) {                                                \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                               \
    }                                                             \
  } while (false)

template <typename T>
void expect_ok(const std::expected<T, SpecError>& result, const char* what) {
  if (result.has_value()) return;
  std::printf("FAIL expected ok for %s, got %s\n", what,
              format_spec_error(result.error()).c_str());
  ++g_failures;
}

template <typename T>
void expect_error(const std::expected<T, SpecError>& result, SpecErrorCode code,
                  const char* what) {
  if (!result.has_value()) {
    if (result.error().code == code) return;
    std::printf("FAIL wrong code for %s: got %s at %s expected %s\n", what,
                spec_error_code_name(result.error().code),
                result.error().path.c_str(), spec_error_code_name(code));
    ++g_failures;
    return;
  }
  std::printf("FAIL expected error %s for %s but succeeded\n",
              spec_error_code_name(code), what);
  ++g_failures;
}

template <typename T>
void expect_values(const std::expected<T, SpecError>& result, T expected,
                   const char* what) {
  if (!result.has_value()) {
    std::printf("FAIL expected value for %s, got %s\n", what,
                format_spec_error(result.error()).c_str());
    ++g_failures;
    return;
  }
  if (*result != expected) {
    std::printf("FAIL wrong value for %s\n", what);
    ++g_failures;
  }
}

ObsSpec make_flat_obs() {
  ObsSpec obs;
  obs.outputs.push_back(make_output_spec("flat", OutputLayout::kScalarFlat,
                                         make_output_dimension({8})));
  ScalarBlockSection section;
  section.output_id = 0;
  section.scope = PlayerScope::kShared;
  section.fields.assign(
      static_cast<size_t>(8),
      make_obs_field(ObsSource::kStaticConstant, ObsProperty::kZero));
  obs.sections.emplace_back(std::move(section));
  return obs;
}

ObsSpec make_flat_per_player() {
  ObsSpec obs = make_flat_obs();
  obs.outputs[0].shape = make_output_dimension({2, 8});
  auto& section = std::get<ScalarBlockSection>(obs.sections[0]);
  section.scope = PlayerScope::kPerPlayer;
  return obs;
}

ObsSource source_for(ObsProperty property) {
  if (property >= ObsProperty::kBallPosX &&
      property <= ObsProperty::kBallAngVelZ) {
    return ObsSource::kBall;
  }
  if (property >= ObsProperty::kPadCooldown &&
      property <= ObsProperty::kPadPosZ) {
    return ObsSource::kBoostPad;
  }
  if (property == ObsProperty::kZero || property == ObsProperty::kOne) {
    return ObsSource::kStaticConstant;
  }
  if (property >= ObsProperty::kEpisodeStep &&
      property <= ObsProperty::kIsOrange) {
    return ObsSource::kEventContext;
  }
  if (property >= ObsProperty::kPrevAction0 &&
      property <= ObsProperty::kPrevAction7) {
    return ObsSource::kPreviousAction;
  }
  return ObsSource::kSelfCar;
}

ObsSpec flat_with_field(ObsField field) {
  ObsSpec obs = make_flat_obs();
  std::get<ScalarBlockSection>(obs.sections[0]).fields[0] = field;
  return obs;
}

ObsSpec flat_per_player_with_field(ObsField field) {
  ObsSpec obs = make_flat_per_player();
  std::get<ScalarBlockSection>(obs.sections[0]).fields[0] = field;
  return obs;
}

ObsSpec make_token_obs(int32_t tokens = 2, int32_t features = 3) {
  ObsSpec obs;
  obs.outputs.push_back(
      make_output_spec("tokens", OutputLayout::kEntityToken,
                       make_output_dimension({tokens, features})));
  EntityTokenSection section;
  section.output_id = 0;
  section.token_count = tokens;
  section.features_per_token = features;
  section.scope = PlayerScope::kShared;
  section.tokens.resize(static_cast<size_t>(tokens));
  for (int32_t t = 0; t < tokens; ++t) {
    auto& row = section.tokens[static_cast<size_t>(t)];
    row.entity = TokenEntity::kCarSlot;
    row.slot = t < kMaxPaddedCarSlots ? t : 0;
    row.fields.assign(
        static_cast<size_t>(features),
        make_obs_field(ObsSource::kStaticConstant, ObsProperty::kZero));
  }
  obs.sections.emplace_back(std::move(section));
  return obs;
}

ObsSpec make_pad_obs(
    int32_t features = 3, PlayerScope scope = PlayerScope::kShared,
    PadTokenLayout layout = PadTokenLayout::kCooldownActiveSize) {
  ObsSpec obs;
  const OutputDimension shape = scope == PlayerScope::kShared
                                    ? make_output_dimension({34, features})
                                    : make_output_dimension({2, 34, features});
  obs.outputs.push_back(
      make_output_spec("pads", OutputLayout::kPadToken, shape));
  PadTokenSection section;
  section.output_id = 0;
  section.pad_order = identity_pad_order();
  section.feature_count = features;
  section.layout = layout;
  section.scope = scope;
  obs.sections.emplace_back(section);
  return obs;
}

ObsSpec make_history_obs(int32_t lags = 1) {
  ObsSpec obs;
  obs.outputs.push_back(
      make_output_spec("history", OutputLayout::kActionHistory,
                       make_output_dimension({2, lags, kActionWidth})));
  ActionHistorySection section;
  section.output_id = 0;
  section.lags = lags;
  section.scope = PlayerScope::kPerPlayer;
  obs.sections.emplace_back(section);
  return obs;
}

RewardSpec make_reward_with_one() {
  RewardSpec spec;
  spec.terms.push_back(
      make_reward_term(RewardKind::kConstant, RewardTarget::kBoth, 1.0f));
  return spec;
}

ResetSpec make_reset_with_one() {
  ResetSpec spec;
  spec.scenarios.push_back(
      make_reset_scenario("kickoff", ResetKind::kKickoff, 1.0f));
  return spec;
}

template <typename F>
void mutate_obs(ObsSpec obs, F mutate, SpecErrorCode code, const char* what) {
  mutate(obs);
  expect_error(validate_obs_spec(obs), code, what);
}

template <typename F>
void mutate_reward(RewardSpec spec, F mutate, SpecErrorCode code,
                   const char* what) {
  mutate(spec);
  expect_error(validate_reward_spec(spec), code, what);
}

template <typename F>
void mutate_reset(ResetSpec spec, F mutate, SpecErrorCode code,
                  const char* what) {
  mutate(spec);
  expect_error(validate_reset_spec(spec), code, what);
}

void test_action_validation_and_table_size() {
  ActionSpec continuous = make_continuous_action_spec();
  expect_ok(validate_action_spec(continuous), "continuous action valid");
  CHECK(continuous.kind == ActionKind::kContinuous8);
  CHECK(continuous.rows == 0);
  ActionSpec bad_continuous = continuous;
  bad_continuous.rows = 1;
  expect_error(validate_action_spec(bad_continuous),
               SpecErrorCode::kActionRowsOutOfRange,
               "continuous action rows must be zero");
  ActionSpec bad_kind;
  bad_kind.kind = static_cast<ActionKind>(7);
  expect_error(validate_action_spec(bad_kind),
               SpecErrorCode::kInvalidActionKind, "invalid action kind");
  for (int32_t rows : {0, -1, kMaxActionTableRows + 1, -1000}) {
    expect_error(validate_action_spec(make_discrete_lookup_action_spec(rows)),
                 SpecErrorCode::kActionRowsOutOfRange,
                 "discrete rows outside bounds");
  }
  for (int32_t rows : {1, 108, kMaxActionTableRows}) {
    ActionSpec spec = make_discrete_lookup_action_spec(rows);
    expect_ok(validate_action_spec(spec), "discrete rows inside bounds");
    expect_values(action_table_floats(spec),
                  static_cast<int64_t>(rows) * kActionWidth,
                  "discrete table floats");
  }
  expect_values(action_table_floats(continuous), int64_t{0},
                "continuous table floats");
  expect_error(action_table_floats(make_discrete_lookup_action_spec(0)),
               SpecErrorCode::kActionRowsOutOfRange,
               "table floats invalid spec");
}

void test_discrete_action_index_mapping() {
  ActionSpec spec = make_discrete_lookup_action_spec(4);
  for (int64_t index : {int64_t{0}, int64_t{2}, int64_t{3}}) {
    auto row = encode_discrete_action_index(spec, index);
    expect_ok(row, "encode discrete index");
    if (row) CHECK(*row == static_cast<int32_t>(index));
    auto back = decode_discrete_action_index(spec, *row);
    expect_ok(back, "decode discrete row");
    if (back) CHECK(*back == index);
  }
  const int64_t max_i64 = std::numeric_limits<int64_t>::max();
  const int64_t min_i64 = std::numeric_limits<int64_t>::min();
  for (int64_t index : {int64_t{-1}, int64_t{4}, max_i64, min_i64}) {
    expect_error(encode_discrete_action_index(spec, index),
                 SpecErrorCode::kActionIndexOutOfRange,
                 "encoding rejects index without clamping");
  }
  for (int32_t row : {-1, 4, std::numeric_limits<int32_t>::min()}) {
    expect_error(decode_discrete_action_index(spec, row),
                 SpecErrorCode::kActionIndexOutOfRange,
                 "decoding rejects row outside table");
  }
  ActionSpec continuous = make_continuous_action_spec();
  expect_error(encode_discrete_action_index(continuous, 0),
               SpecErrorCode::kInvalidActionKind,
               "encode continuous is not discrete");
  expect_error(decode_discrete_action_index(continuous, 0),
               SpecErrorCode::kInvalidActionKind,
               "decode discrete on continuous");
  ActionSpec invalid = make_discrete_lookup_action_spec(0);
  expect_error(encode_discrete_action_index(invalid, 0),
               SpecErrorCode::kActionRowsOutOfRange,
               "encode validates spec first");
  expect_error(decode_discrete_action_index(invalid, 0),
               SpecErrorCode::kActionRowsOutOfRange,
               "decode discrete validates spec first");
}

void test_decode_action_continuous() {
  ActionSpec spec = make_continuous_action_spec();
  const std::array<float, kActionWidth> table = {1.0f, -1.0f, 0.5f, -0.25f,
                                                 0.0f, 1.0f,  0.0f, 1.0f};
  std::array<float, kActionWidth> out{};
  out.fill(-99.0f);
  expect_ok(decode_action(spec, 0, table, out.data()),
            "decode continuous raw row");
  CHECK(out == table);
  out.fill(-99.0f);
  expect_error(decode_action(spec, 1, table, out.data()),
               SpecErrorCode::kActionIndexOutOfRange,
               "continuous uses index zero");
  expect_error(decode_action(spec, 0, table, nullptr),
               SpecErrorCode::kNullOutput, "continuous null out");
  std::array<float, kActionWidth - 1> short_table{};
  out.fill(-7.0f);
  expect_error(decode_action(spec, 0, short_table, out.data()),
               SpecErrorCode::kActionTableTooSmall, "continuous short table");
  for (float value : out) CHECK(value == -7.0f);
  out.fill(-99.0f);
  expect_ok(decode_action(spec, 0, table.data(),
                          static_cast<int64_t>(table.size()), out.data()),
            "decode continuous pointer overload");
  CHECK(out == table);
  expect_error(decode_action(spec, 0, static_cast<const float*>(nullptr),
                             kActionWidth, out.data()),
               SpecErrorCode::kActionTableTooSmall,
               "continuous null table pointer");
}

void test_decode_action_discrete_no_clamp() {
  ActionSpec spec = make_discrete_lookup_action_spec(3);
  std::array<float, 3 * kActionWidth> table{};
  for (size_t r = 0; r < 3; ++r) {
    for (int32_t j = 0; j < kActionWidth; ++j) {
      table[r * kActionWidth + static_cast<size_t>(j)] =
          static_cast<float>(static_cast<int32_t>(r) * 100 + j);
    }
  }
  std::array<float, kActionWidth> out{};
  out.fill(-99.0f);
  expect_ok(decode_action(spec, 2, table, out.data()), "decode discrete row 2");
  for (int32_t j = 0; j < kActionWidth; ++j) {
    CHECK(out[static_cast<size_t>(j)] == 200.0f + static_cast<float>(j));
  }
  out.fill(-99.0f);
  for (int64_t index : {int64_t{-1}, int64_t{3}, int64_t{1000000},
                        std::numeric_limits<int64_t>::min()}) {
    expect_error(decode_action(spec, index, table, out.data()),
                 SpecErrorCode::kActionIndexOutOfRange,
                 "discrete decode rejects without clamp");
  }
  CHECK(out[0] == -99.0f);
  expect_error(decode_action(spec, 0, table, nullptr),
               SpecErrorCode::kNullOutput, "discrete null out");
  std::span<const float> short_table(table.data(), table.size() - 1);
  expect_error(decode_action(spec, 2, short_table, out.data()),
               SpecErrorCode::kActionTableTooSmall, "discrete short table");
  out.fill(-99.0f);
  expect_ok(decode_action(spec, 1, table.data(),
                          static_cast<int64_t>(table.size()), out.data()),
            "decode discrete pointer overload");
  CHECK(out[0] == 100.0f);
  CHECK(out[7] == 107.0f);
  expect_error(
      decode_action(make_discrete_lookup_action_spec(0), 0, table, out.data()),
      SpecErrorCode::kActionRowsOutOfRange, "decode validates action spec");
}

void test_decode_action_max_table() {
  ActionSpec spec = make_discrete_lookup_action_spec(kMaxActionTableRows);
  std::vector<float> table(static_cast<size_t>(kMaxActionTableRows) *
                           static_cast<size_t>(kActionWidth));
  for (size_t r = 0; r < static_cast<size_t>(kMaxActionTableRows); ++r) {
    for (int32_t j = 0; j < kActionWidth; ++j) {
      table[r * kActionWidth + static_cast<size_t>(j)] =
          static_cast<float>(r * 1000 + static_cast<size_t>(j));
    }
  }
  std::array<float, kActionWidth> out{};
  expect_ok(decode_action(spec, 0, table, out.data()),
            "decode 512-row table first row");
  CHECK(out[0] == 0.0f);
  CHECK(out[7] == 7.0f);
  expect_ok(decode_action(spec, kMaxActionTableRows - 1, table, out.data()),
            "decode 512-row table last row");
  CHECK(out[0] == static_cast<float>((kMaxActionTableRows - 1) * 1000));
  CHECK(out[7] == static_cast<float>((kMaxActionTableRows - 1) * 1000 + 7));
  expect_error(decode_action(spec, kMaxActionTableRows, table, out.data()),
               SpecErrorCode::kActionIndexOutOfRange,
               "index 512 rejected for 512-row table");
  expect_ok(encode_discrete_action_index(spec, kMaxActionTableRows - 1),
            "encode max row");
  expect_error(encode_discrete_action_index(spec, kMaxActionTableRows),
               SpecErrorCode::kActionIndexOutOfRange, "encode rejects row 512");
  table.resize(static_cast<size_t>(kMaxActionTableRows - 1) * kActionWidth);
  expect_error(decode_action(spec, kMaxActionTableRows - 1, table, out.data()),
               SpecErrorCode::kActionTableTooSmall, "511-row table too small");
}

void test_player_token_example_valid() {
  StepperSpec spec = make_player_token_example_spec();
  expect_ok(validate_stepper_spec(spec), "player token example valid");
  expect_ok(validate_action_spec(spec.action), "example action valid");
  CHECK(spec.action.kind == ActionKind::kDiscreteLookup);
  CHECK(spec.action.rows == 108);
  CHECK(spec.obs.outputs.size() == 3);
  CHECK(spec.obs.sections.size() == 4);
  CHECK(spec.obs.outputs[0].name == "query");
  CHECK(spec.obs.outputs[1].name == "key_value");
  CHECK(spec.obs.outputs[2].name == "token_mask");
  CHECK(spec.obs.outputs[0].shape.rank == 2);
  CHECK(spec.obs.outputs[0].shape.sizes[0] == 2);
  CHECK(spec.obs.outputs[0].shape.sizes[1] == 32);
  CHECK(spec.obs.outputs[1].shape.rank == 3);
  CHECK(spec.obs.outputs[1].shape.sizes[0] == 2);
  CHECK(spec.obs.outputs[1].shape.sizes[1] == 37);
  CHECK(spec.obs.outputs[1].shape.sizes[2] == 24);
  CHECK(spec.obs.outputs[2].shape.rank == 2);
  CHECK(spec.obs.outputs[2].shape.sizes[1] == 37);
  const auto* query = std::get_if<ScalarBlockSection>(&spec.obs.sections[0]);
  CHECK(query != nullptr);
  if (query != nullptr) {
    CHECK(query->fields.size() == 24);
    CHECK(query->frame == ObsFrame::kTeamMirror);
    CHECK(query->team_mirror);
    CHECK(query->scope == PlayerScope::kPerPlayer);
    CHECK(query->fields[1].property == ObsProperty::kIsBlue);
    CHECK(query->fields[2].property == ObsProperty::kIsOrange);
    CHECK(query->fields[5].scale == 1.0f / 2300.0f);
  }
  const auto* history =
      std::get_if<ActionHistorySection>(&spec.obs.sections[1]);
  CHECK(history != nullptr);
  if (history != nullptr) {
    CHECK(history->start_offset == 24);
    CHECK(history->lags == 1);
    CHECK(history->action_width == kActionWidth);
    CHECK(history->reset_on_done);
  }
  const auto* kv = std::get_if<EntityTokenSection>(&spec.obs.sections[2]);
  CHECK(kv != nullptr);
  if (kv != nullptr) {
    CHECK(kv->tokens.size() == 37);
    CHECK(kv->features_per_token == 24);
    CHECK(kv->frame == ObsFrame::kYawLocal2D);
    CHECK(kv->scope == PlayerScope::kPerPlayer);
    CHECK(kv->tokens[0].entity == TokenEntity::kSelfCar);
    CHECK(kv->tokens[1].entity == TokenEntity::kOpponentCar);
    CHECK(kv->tokens[2].entity == TokenEntity::kBall);
    CHECK(kv->tokens[3].entity == TokenEntity::kBoostPad);
    CHECK(kv->tokens[36].slot == 33);
    CHECK(kv->tokens[36].fields.size() == 24);
  }
  CHECK(std::get_if<PadTokenSection>(&spec.obs.sections[2]) == nullptr);
  CHECK(spec.reward.terms.size() == 9);
  CHECK(spec.reset.scenarios.size() == 5);
  CHECK(spec.ticks_per_step == 8);
  CHECK(spec.max_episode_steps == 900);
  CHECK(spec.max_steps_since_touch == 225);
}

void test_padded_table_example_valid() {
  StepperSpec spec = make_padded_table_example_spec();
  expect_ok(validate_stepper_spec(spec), "padded table example valid");
  CHECK(spec.action.kind == ActionKind::kContinuous8);
  CHECK(spec.action.rows == 0);
  CHECK(spec.obs.outputs.size() == 5);
  CHECK(spec.obs.sections.size() == 5);
  const char* names[] = {"players", "state", "ball", "pads", "game"};
  const OutputLayout layouts[] = {
      OutputLayout::kEntityToken, OutputLayout::kEntityToken,
      OutputLayout::kScalarFlat, OutputLayout::kPadToken,
      OutputLayout::kScalarFlat};
  for (size_t i = 0; i < 5; ++i) {
    CHECK(spec.obs.outputs[i].name == names[i]);
    CHECK(spec.obs.outputs[i].layout == layouts[i]);
  }
  CHECK(spec.obs.outputs[0].shape.rank == 2);
  CHECK(spec.obs.outputs[0].shape.sizes[0] == 8);
  CHECK(spec.obs.outputs[0].shape.sizes[1] == 56);
  CHECK(spec.obs.outputs[1].shape.sizes[0] == 8);
  CHECK(spec.obs.outputs[1].shape.sizes[1] == 29);
  CHECK(spec.obs.outputs[2].shape.rank == 1);
  CHECK(spec.obs.outputs[2].shape.sizes[0] == 13);
  CHECK(spec.obs.outputs[3].shape.rank == 2);
  CHECK(spec.obs.outputs[3].shape.sizes[0] == 34);
  CHECK(spec.obs.outputs[3].shape.sizes[1] == 3);
  CHECK(spec.obs.outputs[4].shape.rank == 1);
  CHECK(spec.obs.outputs[4].shape.sizes[0] == 7);
  const auto* players = std::get_if<EntityTokenSection>(&spec.obs.sections[0]);
  CHECK(players != nullptr);
  if (players != nullptr) {
    CHECK(players->scope == PlayerScope::kShared);
    CHECK(players->tokens.size() == 8);
    CHECK(players->tokens[7].entity == TokenEntity::kCarSlot);
    CHECK(players->tokens[7].slot == 7);
    CHECK(players->tokens[7].fields.size() == 56);
  }
  const auto* pads = std::get_if<PadTokenSection>(&spec.obs.sections[3]);
  CHECK(pads != nullptr);
  if (pads != nullptr) {
    CHECK(pads->feature_count == 3);
    CHECK(pads->pad_order == identity_pad_order());
    CHECK(pads->layout == PadTokenLayout::kCooldownActiveSize);
  }
  CHECK(spec.reward.terms.empty());
  CHECK(spec.reset.scenarios.empty());
}

void test_example_reward_and_reset_details() {
  RewardSpec reward = make_dense_shaping_example();
  expect_ok(validate_reward_spec(reward), "dense shaping example valid");
  CHECK(reward.terms.size() == 9);
  CHECK(reward.terms[0].kind == RewardKind::kGoalEvent);
  CHECK(reward.terms[0].target == RewardTarget::kZeroSum);
  CHECK(reward.terms[0].weight == 10.0f);
  CHECK(reward.terms[1].kind == RewardKind::kBallVelocityToGoal);
  CHECK(reward.terms[1].params[0] == 2300.0f);
  CHECK(reward.terms[2].kind == RewardKind::kTouchEvent);
  CHECK(reward.terms[2].weight == 0.15f);
  CHECK(reward.terms[3].modifier_mask ==
        (kRewardModAerial | kRewardModDirection));
  CHECK(reward.terms[4].modifier_mask ==
        (kRewardModAerial | kRewardModBackboard));
  CHECK(reward.terms[5].kind == RewardKind::kBoostPickup);
  CHECK(reward.terms[6].kind == RewardKind::kBoostBurnPenalty);
  CHECK(reward.terms[6].weight < 0.0f);
  CHECK(reward.terms[7].kind == RewardKind::kZonePosition);
  CHECK(reward.terms[8].kind == RewardKind::kSlowBallWhiff);
  CHECK(reward.terms[8].weight == -0.35f);
  ResetSpec reset = make_curriculum_reset_example();
  expect_ok(validate_reset_spec(reset), "curriculum reset example valid");
  CHECK(reset.scenarios.size() == 5);
  const char* names[] = {"kickoff", "aerial", "backboard", "slow_ball",
                         "corner"};
  const ResetKind kinds[] = {ResetKind::kKickoff, ResetKind::kAerial,
                             ResetKind::kBackboard, ResetKind::kSlowBall,
                             ResetKind::kCorner};
  float sum = 0.0f;
  for (size_t i = 0; i < 5; ++i) {
    CHECK(reset.scenarios[i].name == names[i]);
    CHECK(reset.scenarios[i].kind == kinds[i]);
    sum += reset.scenarios[i].weight;
  }
  CHECK(std::fabs(sum - 1.0f) < 1e-6f);
  CHECK(reset.scenarios[1].params[0] == 0.4f);
  CHECK(reset.scenarios[4].params[1] == 0.35f);
}

void test_obs_output_declaration_errors() {
  ObsSpec base = make_flat_obs();
  expect_ok(validate_obs_spec(base), "baseline flat obs valid");
  mutate_obs(
      base, [](ObsSpec& s) { s.outputs[0].name.clear(); },
      SpecErrorCode::kEmptyName, "empty output name");
  mutate_obs(
      base, [](ObsSpec& s) { s.outputs.push_back(s.outputs[0]); },
      SpecErrorCode::kDuplicateName, "duplicate output name");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        while (s.outputs.size() <= static_cast<size_t>(kMaxObsOutputs)) {
          OutputSpec extra = s.outputs[0];
          extra.name = "extra_" + std::to_string(s.outputs.size());
          s.outputs.push_back(extra);
        }
      },
      SpecErrorCode::kTooManyOutputs, "too many outputs");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        while (s.sections.size() <= static_cast<size_t>(kMaxSections)) {
          s.sections.push_back(s.sections[0]);
        }
      },
      SpecErrorCode::kTooManySections, "too many sections");
  mutate_obs(
      base,
      [](ObsSpec& s) { s.outputs[0].layout = static_cast<OutputLayout>(99); },
      SpecErrorCode::kInvalidOutputLayout, "invalid output layout");
  mutate_obs(
      base, [](ObsSpec& s) { s.outputs[0].shape.rank = 0; },
      SpecErrorCode::kInvalidOutputShape, "zero output rank");
  mutate_obs(
      base, [](ObsSpec& s) { s.outputs[0].shape.rank = 5; },
      SpecErrorCode::kInvalidOutputShape, "rank above maximum");
  mutate_obs(
      base, [](ObsSpec& s) { s.outputs[0].shape.sizes[0] = 0; },
      SpecErrorCode::kInvalidOutputShape, "zero axis size");
  mutate_obs(
      base, [](ObsSpec& s) { s.outputs[0].shape.sizes[0] = -4; },
      SpecErrorCode::kInvalidOutputShape, "negative axis size");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        s.outputs[0].shape = make_output_dimension({kMaxOutputElements + 1});
      },
      SpecErrorCode::kOutputShapeTooLarge, "output exceeds element cap");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        s.outputs[0].shape = make_output_dimension({200, 100, 100});
      },
      SpecErrorCode::kOutputShapeTooLarge, "rank3 product exceeds cap");
  mutate_obs(
      base, [](ObsSpec& s) { s.general_history_words = -1; },
      SpecErrorCode::kInvalidGeneralHistoryWords,
      "negative general history words");
  mutate_obs(
      base, [](ObsSpec& s) { s.general_history_words = kMaxHistorySlots + 1; },
      SpecErrorCode::kInvalidGeneralHistoryWords,
      "general history words above cap");
  mutate_obs(
      base, [](ObsSpec& s) { s.sections.clear(); },
      SpecErrorCode::kUnreferencedOutput, "unreferenced output");
}

void test_output_numel_helpers() {
  StepperSpec tokens = make_player_token_example_spec();
  expect_values(output_numel(tokens.obs.outputs[0]), int64_t{64},
                "query numel");
  expect_values(output_bytes(tokens.obs.outputs[0]), int64_t{256},
                "query bytes");
  expect_values(output_numel(tokens.obs.outputs[1]), int64_t{1776}, "kv numel");
  expect_values(output_bytes(tokens.obs.outputs[1]), int64_t{7104}, "kv bytes");
  expect_values(output_numel(tokens.obs.outputs[2]), int64_t{74}, "mask numel");
  OutputSpec bad = make_output_spec("bad", OutputLayout::kScalarFlat,
                                    make_output_dimension({}));
  expect_error(output_numel(bad), SpecErrorCode::kInvalidOutputShape,
               "numel rank zero");
  OutputSpec bad_layout = make_output_spec("bad", static_cast<OutputLayout>(77),
                                           make_output_dimension({4}));
  expect_error(output_bytes(bad_layout), SpecErrorCode::kInvalidOutputLayout,
               "bytes invalid layout");
  OutputSpec huge =
      make_output_spec("huge", OutputLayout::kScalarFlat,
                       make_output_dimension({kMaxOutputElements + 1}));
  expect_error(output_numel(huge), SpecErrorCode::kOutputShapeTooLarge,
               "numel too large");
  StepperSpec padded = make_padded_table_example_spec();
  const int64_t expected[] = {448, 232, 13, 102, 7};
  for (size_t i = 0; i < 5; ++i) {
    expect_values(output_numel(padded.obs.outputs[i]), expected[i],
                  "padded table output numel");
  }
}

void test_obs_summary_and_history_words() {
  StepperSpec tokens = make_player_token_example_spec();
  auto summary = summarize_obs_spec(tokens.obs);
  expect_ok(summary, "player token summary valid");
  if (summary) {
    CHECK(summary->output_count == 3);
    CHECK(summary->section_count == 4);
    CHECK(summary->env_numel == 64 + 1776 + 74);
    CHECK(summary->env_bytes == (64 + 1776 + 74) * 4);
    CHECK(summary->general_history_words == kMaxHistorySlots);
    CHECK(summary->max_action_lags == 1);
    CHECK(summary->prev_action_words_per_player == 8);
    CHECK(summary->history_words_per_player == 24);
    CHECK(summary->history_words_total == 48);
  }
  expect_values(history_words_per_player(tokens), int64_t{24},
                "example history words per player");
  StepperSpec padded = make_padded_table_example_spec();
  auto padded_summary = summarize_obs_spec(padded.obs);
  expect_ok(padded_summary, "padded table summary valid");
  if (padded_summary) {
    CHECK(padded_summary->env_numel == 448 + 232 + 13 + 102 + 7);
    CHECK(padded_summary->env_bytes == 802 * 4);
    CHECK(padded_summary->max_action_lags == 0);
    CHECK(padded_summary->prev_action_words_per_player == 0);
    CHECK(padded_summary->history_words_per_player == 0);
    CHECK(padded_summary->history_words_total == 0);
  }
  expect_values(history_words_per_player(padded), int64_t{0},
                "padded example history words");
  ObsSpec four = make_history_obs(kMaxPrevActionLags);
  four.general_history_words = kMaxHistorySlots;
  StepperSpec stepper;
  stepper.obs = four;
  auto summary4 = summarize_obs_spec(four);
  expect_ok(summary4, "four lag summary valid");
  if (summary4) {
    CHECK(summary4->max_action_lags == 4);
    CHECK(summary4->prev_action_words_per_player == 32);
    CHECK(summary4->history_words_per_player == 48);
    CHECK(summary4->history_words_total == 96);
  }
  expect_values(history_words_per_player(stepper), int64_t{48},
                "four lag history words per player");
  ObsSpec invalid = make_flat_obs();
  invalid.outputs[0].name.clear();
  expect_error(summarize_obs_spec(invalid), SpecErrorCode::kEmptyName,
               "summary validates obs spec");
  stepper.ticks_per_step = 0;
  expect_error(history_words_per_player(stepper),
               SpecErrorCode::kInvalidTicksPerStep,
               "history words validates stepper");
}

void test_scalar_binding_errors() {
  ObsSpec base = make_flat_obs();
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<ScalarBlockSection>(s.sections[0]).output_id = -1;
      },
      SpecErrorCode::kInvalidOutputId, "scalar negative output id");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<ScalarBlockSection>(s.sections[0]).output_id = 1;
      },
      SpecErrorCode::kInvalidOutputId, "scalar output id beyond outputs");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        s.outputs[0].layout = OutputLayout::kEntityToken;
        s.outputs[0].shape = make_output_dimension({2, 4});
      },
      SpecErrorCode::kOutputLayoutMismatch, "scalar targets entity output");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<ScalarBlockSection>(s.sections[0]).fields.clear();
      },
      SpecErrorCode::kEmptyFields, "scalar empty fields");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        auto& sec = std::get<ScalarBlockSection>(s.sections[0]);
        sec.fields.assign(
            static_cast<size_t>(kMaxScalarFeatures + 1),
            make_obs_field(ObsSource::kStaticConstant, ObsProperty::kZero));
      },
      SpecErrorCode::kTooManyFields, "scalar fields above 128");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<ScalarBlockSection>(s.sections[0]).start_offset = -1;
      },
      SpecErrorCode::kFieldRangeOutOfBounds, "scalar negative offset");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<ScalarBlockSection>(s.sections[0]).start_offset = 1;
      },
      SpecErrorCode::kFieldRangeOutOfBounds, "scalar offset one past width");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<ScalarBlockSection>(s.sections[0]).start_offset =
            std::numeric_limits<int32_t>::max();
      },
      SpecErrorCode::kFieldRangeOutOfBounds, "scalar offset overflow safe");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        ScalarBlockSection dup = std::get<ScalarBlockSection>(s.sections[0]);
        dup.start_offset = 4;
        dup.fields.resize(4);
        s.sections.emplace_back(std::move(dup));
      },
      SpecErrorCode::kOverlappingSections, "scalar overlapping ranges");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        ScalarBlockSection dup = std::get<ScalarBlockSection>(s.sections[0]);
        s.sections.emplace_back(std::move(dup));
      },
      SpecErrorCode::kOverlappingSections, "scalar duplicate full range");
}

void test_scalar_valid_variants() {
  ObsSpec base = make_flat_obs();
  auto& sec = std::get<ScalarBlockSection>(base.sections[0]);
  sec.fields.resize(4);
  sec.start_offset = 0;
  ScalarBlockSection second = sec;
  second.start_offset = 4;
  base.sections[0] = sec;
  base.sections.emplace_back(second);
  expect_ok(validate_obs_spec(base), "adjacent scalar blocks valid");
  ObsSpec local = make_flat_per_player();
  auto& lsec = std::get<ScalarBlockSection>(local.sections[0]);
  lsec.frame = ObsFrame::kYawLocal2D;
  expect_ok(validate_obs_spec(local), "per-player yaw local valid");
  lsec.frame = ObsFrame::kCarLocal3D;
  expect_ok(validate_obs_spec(local), "per-player car local valid");
  lsec.frame = ObsFrame::kAnchorRelative;
  lsec.anchor = AnchorKind::kSelfCar;
  expect_ok(validate_obs_spec(local), "per-player anchor self valid");
  lsec.anchor = AnchorKind::kOpponentCar;
  expect_ok(validate_obs_spec(local), "per-player anchor opponent valid");
  lsec.frame = ObsFrame::kTeamMirror;
  lsec.team_mirror = true;
  expect_ok(validate_obs_spec(local), "per-player team mirror valid");
  for (AnchorKind anchor :
       {AnchorKind::kBall, AnchorKind::kBlueGoal, AnchorKind::kOrangeGoal}) {
    ObsSpec anchored = make_flat_obs();
    auto& asec = std::get<ScalarBlockSection>(anchored.sections[0]);
    asec.frame = ObsFrame::kAnchorRelative;
    asec.anchor = anchor;
    expect_ok(validate_obs_spec(anchored), "shared anchor ball/goal valid");
  }
  ObsSpec maxed = make_flat_obs();
  maxed.outputs[0].shape = make_output_dimension({kMaxScalarFeatures});
  std::get<ScalarBlockSection>(maxed.sections[0])
      .fields.assign(
          static_cast<size_t>(kMaxScalarFeatures),
          make_obs_field(ObsSource::kStaticConstant, ObsProperty::kZero));
  expect_ok(validate_obs_spec(maxed), "128 scalar fields valid");
  maxed.general_history_words = kMaxHistorySlots;
  expect_ok(validate_obs_spec(maxed), "16 general history words valid");
  ObsSpec offset_end = make_flat_obs();
  auto& osec = std::get<ScalarBlockSection>(offset_end.sections[0]);
  osec.fields.resize(4);
  osec.start_offset = 4;
  expect_ok(validate_obs_spec(offset_end), "scalar block at tail valid");
}

void test_scalar_transform_compat_errors() {
  ObsSpec base = make_flat_obs();
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<ScalarBlockSection>(s.sections[0]).scope =
            static_cast<PlayerScope>(7);
      },
      SpecErrorCode::kInvalidPlayerScope, "invalid scalar scope");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<ScalarBlockSection>(s.sections[0]).frame =
            static_cast<ObsFrame>(99);
      },
      SpecErrorCode::kInvalidObsFrame, "invalid scalar frame");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<ScalarBlockSection>(s.sections[0]).anchor =
            static_cast<AnchorKind>(99);
      },
      SpecErrorCode::kInvalidAnchor, "invalid scalar anchor");
  for (ObsFrame frame :
       {ObsFrame::kCarLocal3D, ObsFrame::kYawLocal2D, ObsFrame::kTeamMirror}) {
    mutate_obs(
        base,
        [frame](ObsSpec& s) {
          std::get<ScalarBlockSection>(s.sections[0]).frame = frame;
        },
        SpecErrorCode::kTransformIncompatible,
        "shared scope cannot use local or team frame");
  }
  mutate_obs(
      base,
      [](ObsSpec& s) {
        auto& sec = std::get<ScalarBlockSection>(s.sections[0]);
        sec.frame = ObsFrame::kTeamMirror;
        sec.team_mirror = true;
      },
      SpecErrorCode::kTransformIncompatible,
      "shared scope cannot enable team mirror");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        auto& sec = std::get<ScalarBlockSection>(s.sections[0]);
        sec.frame = ObsFrame::kAnchorRelative;
        sec.anchor = AnchorKind::kSelfCar;
      },
      SpecErrorCode::kTransformIncompatible,
      "shared scope cannot anchor to self car");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        auto& sec = std::get<ScalarBlockSection>(s.sections[0]);
        sec.frame = ObsFrame::kAnchorRelative;
        sec.anchor = AnchorKind::kOpponentCar;
      },
      SpecErrorCode::kTransformIncompatible,
      "shared scope cannot anchor to opponent car");
  ObsSpec local = make_flat_per_player();
  mutate_obs(
      local,
      [](ObsSpec& s) {
        auto& sec = std::get<ScalarBlockSection>(s.sections[0]);
        sec.frame = ObsFrame::kTeamMirror;
        sec.team_mirror = false;
      },
      SpecErrorCode::kTransformIncompatible,
      "team mirror frame requires mirror flag");
  mutate_obs(
      local,
      [](ObsSpec& s) {
        auto& sec = std::get<ScalarBlockSection>(s.sections[0]);
        sec.frame = ObsFrame::kWorld;
        sec.team_mirror = true;
      },
      SpecErrorCode::kTransformIncompatible,
      "team mirror flag requires team mirror frame");
  mutate_obs(
      local,
      [](ObsSpec& s) {
        auto& sec = std::get<ScalarBlockSection>(s.sections[0]);
        sec.frame = ObsFrame::kCarLocal3D;
        sec.team_mirror = true;
      },
      SpecErrorCode::kTransformIncompatible,
      "team mirror flag incompatible with car local frame");
  mutate_obs(
      local,
      [](ObsSpec& s) { s.outputs[0].shape = make_output_dimension({8}); },
      SpecErrorCode::kOutputShapeMismatch,
      "per-player scalar requires rank two shape");
  mutate_obs(
      local,
      [](ObsSpec& s) { s.outputs[0].shape = make_output_dimension({3, 8}); },
      SpecErrorCode::kOutputShapeMismatch,
      "per-player scalar first axis must be two");
  mutate_obs(
      base,
      [](ObsSpec& s) { s.outputs[0].shape = make_output_dimension({2, 8}); },
      SpecErrorCode::kOutputShapeMismatch,
      "shared scalar rejects player axis shape");
  mutate_obs(
      base,
      [](ObsSpec& s) { s.outputs[0].shape = make_output_dimension({8, 1}); },
      SpecErrorCode::kOutputShapeMismatch, "shared scalar rejects rank two");
}

void test_scalar_field_source_and_slot_errors() {
  expect_error(validate_obs_spec(flat_with_field(make_obs_field(
                   static_cast<ObsSource>(99), ObsProperty::kZero))),
               SpecErrorCode::kInvalidObsSource, "invalid observation source");
  expect_error(validate_obs_spec(flat_with_field(make_obs_field(
                   ObsSource::kStaticConstant, static_cast<ObsProperty>(250)))),
               SpecErrorCode::kInvalidObsProperty,
               "invalid observation property");
  expect_error(validate_obs_spec(flat_with_field(make_obs_field(
                   ObsSource::kSelfCar, ObsProperty::kBallPosX))),
               SpecErrorCode::kSourcePropertyMismatch,
               "self car with ball property");
  expect_error(validate_obs_spec(flat_with_field(make_obs_field(
                   ObsSource::kStaticConstant, ObsProperty::kBoost))),
               SpecErrorCode::kSourcePropertyMismatch,
               "constant source with boost");
  expect_error(validate_obs_spec(flat_with_field(
                   make_obs_field(ObsSource::kBall, ObsProperty::kPosX))),
               SpecErrorCode::kSourcePropertyMismatch,
               "ball source with car pos");
  expect_error(validate_obs_spec(flat_with_field(make_obs_field(
                   ObsSource::kBoostPad, ObsProperty::kPrevAction0))),
               SpecErrorCode::kSourcePropertyMismatch,
               "pad source with prev action");
  expect_error(validate_obs_spec(flat_with_field(make_obs_field(
                   ObsSource::kEventContext, ObsProperty::kPadCooldown))),
               SpecErrorCode::kSourcePropertyMismatch,
               "context source with pad prop");
  expect_error(validate_obs_spec(flat_with_field(make_obs_field(
                   ObsSource::kPreviousAction, ObsProperty::kPrevAction0))),
               SpecErrorCode::kSourceScopeMismatch,
               "shared scope rejects prev action");
  expect_error(validate_obs_spec(flat_with_field(
                   make_obs_field(ObsSource::kSelfCar, ObsProperty::kPosX))),
               SpecErrorCode::kSourceScopeMismatch,
               "shared scope rejects self car");
  expect_error(validate_obs_spec(flat_with_field(make_obs_field(
                   ObsSource::kOpponentCar, ObsProperty::kPosX))),
               SpecErrorCode::kSourceScopeMismatch,
               "shared scope rejects opponent car");
  for (ObsProperty prop : {ObsProperty::kIsBlue, ObsProperty::kIsOrange}) {
    expect_error(validate_obs_spec(flat_with_field(
                     make_obs_field(ObsSource::kEventContext, prop))),
                 SpecErrorCode::kSourceScopeMismatch,
                 "shared scope rejects team indicator");
  }
  for (int32_t slot : {-1, kMaxPaddedCarSlots}) {
    expect_error(validate_obs_spec(flat_with_field(make_obs_field(
                     ObsSource::kCarSlot, ObsProperty::kPosX, slot))),
                 SpecErrorCode::kInvalidFieldSlot,
                 "car field slot outside range");
  }
  expect_error(
      validate_obs_spec(flat_with_field(make_obs_field(
          ObsSource::kBoostPad, ObsProperty::kPadPosX, kNumBoostPads))),
      SpecErrorCode::kInvalidFieldSlot, "pad field slot 34");
  expect_error(validate_obs_spec(flat_with_field(make_obs_field(
                   ObsSource::kBoostPad, ObsProperty::kPadActive, -1))),
               SpecErrorCode::kInvalidFieldSlot, "pad field slot negative");
}

void test_scalar_field_finite_and_flag_errors() {
  ObsField nan_scale =
      make_obs_field(ObsSource::kStaticConstant, ObsProperty::kZero);
  nan_scale.scale = std::numeric_limits<float>::quiet_NaN();
  expect_error(validate_obs_spec(flat_with_field(nan_scale)),
               SpecErrorCode::kNonFiniteValue, "NaN observation scale");
  ObsField inf_bias =
      make_obs_field(ObsSource::kStaticConstant, ObsProperty::kZero);
  inf_bias.bias = std::numeric_limits<float>::infinity();
  expect_error(validate_obs_spec(flat_with_field(inf_bias)),
               SpecErrorCode::kNonFiniteValue, "infinite observation bias");
  ObsField neg_inf =
      make_obs_field(ObsSource::kStaticConstant, ObsProperty::kZero);
  neg_inf.scale = -std::numeric_limits<float>::infinity();
  expect_error(validate_obs_spec(flat_with_field(neg_inf)),
               SpecErrorCode::kNonFiniteValue, "negative infinite scale");
  ObsField bad_flag =
      make_obs_field(ObsSource::kStaticConstant, ObsProperty::kZero);
  bad_flag.flags = 1u << 5;
  expect_error(validate_obs_spec(flat_with_field(bad_flag)),
               SpecErrorCode::kInvalidFieldFlag, "unknown field flag bit");
  ObsField nan_per_player =
      make_obs_field(ObsSource::kSelfCar, ObsProperty::kBoost);
  nan_per_player.scale = std::numeric_limits<float>::infinity();
  expect_error(validate_obs_spec(flat_per_player_with_field(nan_per_player)),
               SpecErrorCode::kNonFiniteValue,
               "non-finite field inside per-player section");
}

void test_scalar_flags_and_valid_fields() {
  expect_ok(validate_obs_spec(flat_per_player_with_field(
                make_obs_field(ObsSource::kSelfCar, ObsProperty::kHasFlip))),
            "derived has_flip valid on self car");
  expect_ok(validate_obs_spec(flat_per_player_with_field(make_obs_field(
                ObsSource::kOpponentCar, ObsProperty::kHasJump))),
            "derived has_jump valid on opponent car");
  expect_ok(validate_obs_spec(flat_per_player_with_field(make_obs_field(
                ObsSource::kPreviousAction, ObsProperty::kPrevAction7))),
            "previous action field valid per-player");
  expect_ok(validate_obs_spec(flat_with_field(
                make_obs_field(ObsSource::kCarSlot, ObsProperty::kPosX, 7))),
            "max shared car slot field valid");
  expect_ok(validate_obs_spec(flat_with_field(make_obs_field(
                ObsSource::kBoostPad, ObsProperty::kPadPosY, 33))),
            "max shared pad slot field valid");
  expect_ok(validate_obs_spec(flat_with_field(make_obs_field(
                ObsSource::kEventContext, ObsProperty::kEpisodeStep))),
            "shared context episode step valid");
  expect_ok(validate_obs_spec(flat_with_field(
                make_obs_field(ObsSource::kBall, ObsProperty::kBallAngVelZ))),
            "shared ball angular velocity valid");
  for (ObsProperty prop :
       {ObsProperty::kPosZ, ObsProperty::kBoost, ObsProperty::kBallPosZ,
        ObsProperty::kPadPosZ, ObsProperty::kOnGround}) {
    ObsField field = make_obs_field(source_for(prop), prop);
    if (prop == ObsProperty::kPadPosZ) field.slot = 0;
    field.flags = kObsFieldMirror;
    expect_error(validate_obs_spec(flat_per_player_with_field(field)),
                 SpecErrorCode::kTransformIncompatible,
                 "mirror flag rejected on non-mirrorable property");
  }
  for (ObsProperty prop :
       {ObsProperty::kPosX,          ObsProperty::kPosY,
        ObsProperty::kVelX,          ObsProperty::kVelY,
        ObsProperty::kAngVelX,       ObsProperty::kAngVelY,
        ObsProperty::kBasisForwardX, ObsProperty::kBasisForwardY,
        ObsProperty::kBasisRightX,   ObsProperty::kBasisRightY,
        ObsProperty::kBasisUpX,      ObsProperty::kBasisUpY,
        ObsProperty::kBallPosX,      ObsProperty::kBallPosY,
        ObsProperty::kBallVelX,      ObsProperty::kBallVelY,
        ObsProperty::kBallAngVelX,   ObsProperty::kBallAngVelY,
        ObsProperty::kPadPosX,       ObsProperty::kPadPosY}) {
    ObsField field = make_obs_field(source_for(prop), prop);
    field.flags = kObsFieldMirror;
    expect_ok(validate_obs_spec(flat_per_player_with_field(field)),
              "mirror flag accepted on signed XY spatial property");
  }
  for (ObsProperty prop :
       {ObsProperty::kOnGround, ObsProperty::kDemoed, ObsProperty::kHasJump,
        ObsProperty::kHasFlip, ObsProperty::kIsFlipping,
        ObsProperty::kIsJumping, ObsProperty::kIsSupersonic,
        ObsProperty::kHasJumped, ObsProperty::kHasFlipped,
        ObsProperty::kHasDoubleJumped, ObsProperty::kWorldContact,
        ObsProperty::kIsBoosting, ObsProperty::kPadActive}) {
    ObsField field = make_obs_field(source_for(prop), prop);
    field.flags = kObsFieldMask;
    expect_ok(validate_obs_spec(flat_per_player_with_field(field)),
              "mask flag accepted on boolean property");
  }
  for (ObsProperty prop : {ObsProperty::kPosX, ObsProperty::kBoost,
                           ObsProperty::kZero, ObsProperty::kEpisodeStep}) {
    ObsField field = make_obs_field(source_for(prop), prop);
    field.flags = kObsFieldMask;
    expect_error(validate_obs_spec(flat_per_player_with_field(field)),
                 SpecErrorCode::kTransformIncompatible,
                 "mask flag rejected on non-boolean property");
  }
  ObsField combined = make_obs_field(ObsSource::kSelfCar, ObsProperty::kPosY);
  combined.flags = kObsFieldMirror | kObsFieldMask;
  expect_error(validate_obs_spec(flat_per_player_with_field(combined)),
               SpecErrorCode::kTransformIncompatible,
               "mask flag still rejected when mirror flag also set");
}

void test_entity_token_errors() {
  ObsSpec base = make_token_obs();
  expect_ok(validate_obs_spec(base), "baseline token obs valid");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<EntityTokenSection>(s.sections[0]).output_id = 5;
      },
      SpecErrorCode::kInvalidOutputId, "token invalid output id");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        s.outputs[0].layout = OutputLayout::kScalarFlat;
        s.outputs[0].shape = make_output_dimension({6});
      },
      SpecErrorCode::kOutputLayoutMismatch, "token targets scalar output");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<EntityTokenSection>(s.sections[0]).scope =
            static_cast<PlayerScope>(7);
      },
      SpecErrorCode::kInvalidPlayerScope, "token invalid scope");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<EntityTokenSection>(s.sections[0]).frame =
            static_cast<ObsFrame>(99);
      },
      SpecErrorCode::kInvalidObsFrame, "token invalid frame");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<EntityTokenSection>(s.sections[0]).frame =
            ObsFrame::kYawLocal2D;
      },
      SpecErrorCode::kTransformIncompatible, "shared token local frame");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        auto& sec = std::get<EntityTokenSection>(s.sections[0]);
        sec.frame = ObsFrame::kAnchorRelative;
        sec.anchor = AnchorKind::kOpponentCar;
      },
      SpecErrorCode::kTransformIncompatible, "shared token perspective anchor");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        auto& sec = std::get<EntityTokenSection>(s.sections[0]);
        sec.frame = ObsFrame::kTeamMirror;
        sec.team_mirror = false;
      },
      SpecErrorCode::kTransformIncompatible, "token team mirror mismatch");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<EntityTokenSection>(s.sections[0]).token_count = 0;
      },
      SpecErrorCode::kInvalidTokenCount, "token count zero");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<EntityTokenSection>(s.sections[0]).token_count =
            kMaxTokens + 1;
      },
      SpecErrorCode::kInvalidTokenCount, "token count 65");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<EntityTokenSection>(s.sections[0]).features_per_token = 0;
      },
      SpecErrorCode::kFeaturesPerTokenOutOfRange, "token features zero");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<EntityTokenSection>(s.sections[0]).features_per_token =
            kMaxFeaturesPerToken + 1;
      },
      SpecErrorCode::kFeaturesPerTokenOutOfRange, "token features 129");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<EntityTokenSection>(s.sections[0]).tokens.pop_back();
      },
      SpecErrorCode::kTokenRowCountMismatch, "token rows fewer than count");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<EntityTokenSection>(s.sections[0]).tokens[0].fields.pop_back();
      },
      SpecErrorCode::kTokenFieldCountMismatch, "token row field count");
  mutate_obs(
      base,
      [](ObsSpec& s) { s.outputs[0].shape = make_output_dimension({3, 3}); },
      SpecErrorCode::kOutputShapeMismatch, "token output shape mismatch");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<EntityTokenSection>(s.sections[0]).scope =
            PlayerScope::kPerPlayer;
      },
      SpecErrorCode::kOutputShapeMismatch,
      "per-player token section requires rank3 shape");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<EntityTokenSection>(s.sections[0]).tokens[0].entity =
            static_cast<TokenEntity>(99);
      },
      SpecErrorCode::kInvalidTokenEntity, "invalid token entity");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        auto& row = std::get<EntityTokenSection>(s.sections[0]).tokens[0];
        row.slot = kMaxPaddedCarSlots;
      },
      SpecErrorCode::kInvalidTokenSlot, "car token slot 8");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        auto& row = std::get<EntityTokenSection>(s.sections[0]).tokens[0];
        row.slot = -1;
      },
      SpecErrorCode::kInvalidTokenSlot, "car token slot negative");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        auto& row = std::get<EntityTokenSection>(s.sections[0]).tokens[0];
        row.entity = TokenEntity::kBoostPad;
        row.slot = kNumBoostPads;
      },
      SpecErrorCode::kInvalidTokenSlot, "pad token slot 34");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<EntityTokenSection>(s.sections[0]).tokens[0].entity =
            TokenEntity::kSelfCar;
      },
      SpecErrorCode::kSourceScopeMismatch, "shared token self car row");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<EntityTokenSection>(s.sections[0]).tokens[1].entity =
            TokenEntity::kOpponentCar;
      },
      SpecErrorCode::kSourceScopeMismatch, "shared token opponent car row");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<EntityTokenSection>(s.sections[0]).tokens[0].fields[0].scale =
            std::numeric_limits<float>::quiet_NaN();
      },
      SpecErrorCode::kNonFiniteValue, "token row field validation propagates");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        EntityTokenSection dup = std::get<EntityTokenSection>(s.sections[0]);
        s.sections.emplace_back(std::move(dup));
      },
      SpecErrorCode::kOverlappingSections, "token duplicate section overlap");
}

void test_token_bounds_and_valid_variants() {
  ObsSpec shared = make_token_obs(1, 2);
  auto& row = std::get<EntityTokenSection>(shared.sections[0]).tokens[0];
  row.entity = TokenEntity::kZeroPad;
  expect_ok(validate_obs_spec(shared), "zero pad token row valid");
  row.entity = TokenEntity::kBoostPad;
  row.slot = kNumBoostPads - 1;
  expect_ok(validate_obs_spec(shared), "max pad token slot valid");
  row.entity = TokenEntity::kCarSlot;
  row.slot = kMaxPaddedCarSlots - 1;
  expect_ok(validate_obs_spec(shared), "max car token slot valid");
  ObsSpec per_player = make_token_obs(4, 2);
  per_player.outputs[0].shape = make_output_dimension({2, 4, 2});
  auto& section = std::get<EntityTokenSection>(per_player.sections[0]);
  section.scope = PlayerScope::kPerPlayer;
  section.frame = ObsFrame::kYawLocal2D;
  section.tokens[0].entity = TokenEntity::kSelfCar;
  section.tokens[1].entity = TokenEntity::kOpponentCar;
  section.tokens[2].entity = TokenEntity::kBall;
  section.tokens[3].entity = TokenEntity::kZeroPad;
  expect_ok(validate_obs_spec(per_player), "per-player token rows valid");
  section.frame = ObsFrame::kTeamMirror;
  section.team_mirror = true;
  expect_ok(validate_obs_spec(per_player), "per-player mirrored tokens valid");
  section.frame = ObsFrame::kAnchorRelative;
  section.team_mirror = false;
  section.anchor = AnchorKind::kSelfCar;
  expect_ok(validate_obs_spec(per_player),
            "per-player tokens with self anchor valid");
  ObsSpec maxed = make_token_obs(kMaxTokens, kMaxFeaturesPerToken);
  auto& max_section = std::get<EntityTokenSection>(maxed.sections[0]);
  for (auto& token : max_section.tokens) token.entity = TokenEntity::kZeroPad;
  expect_ok(validate_obs_spec(maxed), "64 tokens x 128 features valid");
  expect_values(output_numel(maxed.outputs[0]), int64_t{8192},
                "64 token output numel");
}

void test_pad_token_errors() {
  ObsSpec base = make_pad_obs();
  expect_ok(validate_obs_spec(base), "baseline pads valid");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<PadTokenSection>(s.sections[0]).output_id = -2;
      },
      SpecErrorCode::kInvalidOutputId, "pad invalid output id");
  mutate_obs(
      base, [](ObsSpec& s) { s.outputs[0].layout = OutputLayout::kScalarFlat; },
      SpecErrorCode::kOutputLayoutMismatch, "pad targets scalar output");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<PadTokenSection>(s.sections[0]).layout =
            static_cast<PadTokenLayout>(9);
      },
      SpecErrorCode::kInvalidPadLayout, "unknown pad layout");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<PadTokenSection>(s.sections[0]).pad_order.fill(0);
      },
      SpecErrorCode::kInvalidPadOrder, "zero pad order not permutation");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        auto& sec = std::get<PadTokenSection>(s.sections[0]);
        sec.pad_order[1] = sec.pad_order[0];
      },
      SpecErrorCode::kInvalidPadOrder, "duplicate pad order index");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<PadTokenSection>(s.sections[0]).pad_order[0] = kNumBoostPads;
      },
      SpecErrorCode::kInvalidPadOrder, "pad order index 34");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<PadTokenSection>(s.sections[0]).pad_order[17] = -1;
      },
      SpecErrorCode::kInvalidPadOrder, "negative pad order index");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<PadTokenSection>(s.sections[0]).feature_count = 2;
      },
      SpecErrorCode::kPadFeatureCountMismatch, "pad feature count mismatch");
  mutate_obs(
      make_pad_obs(3, PlayerScope::kShared,
                   PadTokenLayout::kPositionCooldownActiveSize),
      [](ObsSpec&) {}, SpecErrorCode::kPadFeatureCountMismatch,
      "position pad layout requires six features");
  mutate_obs(
      make_pad_obs(3, static_cast<PlayerScope>(7)), [](ObsSpec&) {},
      SpecErrorCode::kInvalidPlayerScope, "pad invalid scope");
  mutate_obs(
      base,
      [](ObsSpec& s) { s.outputs[0].shape = make_output_dimension({34, 4}); },
      SpecErrorCode::kOutputShapeMismatch, "pad output shape mismatch");
  mutate_obs(
      make_pad_obs(6, PlayerScope::kPerPlayer,
                   PadTokenLayout::kPositionCooldownActiveSize),
      [](ObsSpec& s) { s.outputs[0].shape = make_output_dimension({34, 6}); },
      SpecErrorCode::kOutputShapeMismatch,
      "per-player pads require rank3 shape");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        PadTokenSection dup = std::get<PadTokenSection>(s.sections[0]);
        s.sections.emplace_back(dup);
      },
      SpecErrorCode::kOverlappingSections, "pad duplicate section overlap");
}

void test_pad_token_valid_variants() {
  ObsSpec rotated = make_pad_obs();
  auto& order = std::get<PadTokenSection>(rotated.sections[0]).pad_order;
  for (int32_t k = 0; k < kNumBoostPads; ++k) {
    order[static_cast<size_t>(k)] = (k + 7) % kNumBoostPads;
  }
  expect_ok(validate_obs_spec(rotated), "rotated pad order valid");
  ObsSpec reversed = make_pad_obs();
  auto& rev = std::get<PadTokenSection>(reversed.sections[0]).pad_order;
  for (int32_t k = 0; k < kNumBoostPads; ++k) {
    rev[static_cast<size_t>(k)] = kNumBoostPads - 1 - k;
  }
  expect_ok(validate_obs_spec(reversed), "reversed pad order valid");
  ObsSpec per_player = make_pad_obs(
      pad_layout_feature_count(PadTokenLayout::kPositionCooldownActiveSize),
      PlayerScope::kPerPlayer, PadTokenLayout::kPositionCooldownActiveSize);
  expect_ok(validate_obs_spec(per_player), "per-player position pads valid");
  ObsSpec shared_pos = make_pad_obs(
      pad_layout_feature_count(PadTokenLayout::kPositionCooldownActiveSize),
      PlayerScope::kShared, PadTokenLayout::kPositionCooldownActiveSize);
  expect_ok(validate_obs_spec(shared_pos), "shared position pads valid");
}

void test_action_history_errors() {
  ObsSpec base = make_history_obs();
  expect_ok(validate_obs_spec(base), "baseline history valid");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<ActionHistorySection>(s.sections[0]).output_id = 7;
      },
      SpecErrorCode::kInvalidOutputId, "history invalid output id");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<ActionHistorySection>(s.sections[0]).scope =
            static_cast<PlayerScope>(9);
      },
      SpecErrorCode::kInvalidPlayerScope, "history invalid scope");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<ActionHistorySection>(s.sections[0]).scope =
            PlayerScope::kShared;
      },
      SpecErrorCode::kTransformIncompatible, "history shared scope rejected");
  for (int32_t lags : {0, -1, kMaxPrevActionLags + 1}) {
    mutate_obs(
        base,
        [lags](ObsSpec& s) {
          std::get<ActionHistorySection>(s.sections[0]).lags = lags;
        },
        SpecErrorCode::kInvalidHistoryLags, "history lags outside [1, 4]");
  }
  for (int32_t width : {0, 7, 9, kActionWidth * 2}) {
    mutate_obs(
        base,
        [width](ObsSpec& s) {
          std::get<ActionHistorySection>(s.sections[0]).action_width = width;
        },
        SpecErrorCode::kInvalidActionWidth, "history action width not eight");
  }
  mutate_obs(
      base,
      [](ObsSpec& s) { s.outputs[0].layout = OutputLayout::kEntityToken; },
      SpecErrorCode::kOutputLayoutMismatch, "history targets entity output");
  mutate_obs(
      make_history_obs(2),
      [](ObsSpec& s) {
        s.outputs[0].shape = make_output_dimension({2, 1, kActionWidth});
      },
      SpecErrorCode::kOutputShapeMismatch, "history shape lags mismatch");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<ActionHistorySection>(s.sections[0]).start_offset = 1;
      },
      SpecErrorCode::kFieldRangeOutOfBounds,
      "dedicated history offset must be zero");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        std::get<ActionHistorySection>(s.sections[0]).start_offset = -1;
      },
      SpecErrorCode::kFieldRangeOutOfBounds, "history negative offset");
  mutate_obs(
      base,
      [](ObsSpec& s) {
        ActionHistorySection dup =
            std::get<ActionHistorySection>(s.sections[0]);
        s.sections.emplace_back(dup);
      },
      SpecErrorCode::kOverlappingSections, "history duplicate section overlap");
  ObsSpec flat = make_history_obs();
  flat.outputs[0].layout = OutputLayout::kScalarFlat;
  flat.outputs[0].shape = make_output_dimension({2, kActionWidth});
  mutate_obs(
      flat,
      [](ObsSpec& s) {
        std::get<ActionHistorySection>(s.sections[0]).start_offset = 1;
      },
      SpecErrorCode::kFieldRangeOutOfBounds, "flat history range past width");
  ObsSpec flat_bad_shape = make_history_obs();
  flat_bad_shape.outputs[0].layout = OutputLayout::kScalarFlat;
  expect_error(validate_obs_spec(flat_bad_shape),
               SpecErrorCode::kOutputShapeMismatch,
               "flat history sink requires rank2 per-player");
}

void test_action_history_valid_variants() {
  for (int32_t lags = 1; lags <= kMaxPrevActionLags; ++lags) {
    ObsSpec obs = make_history_obs(lags);
    auto& sec = std::get<ActionHistorySection>(obs.sections[0]);
    sec.reset_on_done = lags % 2 == 0;
    expect_ok(validate_obs_spec(obs), "history lags inside [1, 4]");
  }
  ObsSpec combined;
  combined.outputs.push_back(make_output_spec("flat", OutputLayout::kScalarFlat,
                                              make_output_dimension({2, 16})));
  ScalarBlockSection scalar;
  scalar.output_id = 0;
  scalar.scope = PlayerScope::kPerPlayer;
  scalar.fields.assign(
      static_cast<size_t>(8),
      make_obs_field(ObsSource::kStaticConstant, ObsProperty::kZero));
  combined.sections.emplace_back(scalar);
  ActionHistorySection history;
  history.output_id = 0;
  history.start_offset = 8;
  history.lags = 1;
  history.scope = PlayerScope::kPerPlayer;
  history.reset_on_done = false;
  combined.sections.emplace_back(history);
  expect_ok(validate_obs_spec(combined),
            "history tail after scalar block in flat output valid");
  auto summary = summarize_obs_spec(combined);
  expect_ok(summary, "combined summary valid");
  if (summary) {
    CHECK(summary->max_action_lags == 1);
    CHECK(summary->prev_action_words_per_player == 8);
    CHECK(summary->history_words_per_player == 8);
  }
  ObsSpec flat_lags2 = make_history_obs(2);
  flat_lags2.outputs[0].layout = OutputLayout::kScalarFlat;
  flat_lags2.outputs[0].shape = make_output_dimension({2, 16});
  expect_ok(validate_obs_spec(flat_lags2), "flat history lags two valid");
}

void test_reward_valid_vocabulary() {
  RewardSpec spec;
  for (int32_t kind = 0; kind <= static_cast<int32_t>(RewardKind::kActionCost);
       ++kind) {
    RewardTerm term = make_reward_term(static_cast<RewardKind>(kind),
                                       static_cast<RewardTarget>(kind % 4),
                                       0.25f * static_cast<float>(kind + 1));
    term.params[static_cast<size_t>(kind % kMaxRewardParams)] =
        static_cast<float>(kind);
    term.conditions.push_back(make_reward_condition(
        static_cast<RewardConditionKind>(kind % 10), static_cast<float>(kind)));
    spec.terms.push_back(term);
  }
  expect_ok(validate_reward_spec(spec), "all reward kinds targets valid");
  CHECK(spec.terms.size() == 12);
  spec.terms[0].modifier_mask = kAllRewardModifiers;
  spec.terms[0].conditions.clear();
  for (int32_t c = 0; c < kMaxRewardConditions; ++c) {
    spec.terms[0].conditions.push_back(make_reward_condition(
        static_cast<RewardConditionKind>(c), static_cast<float>(c)));
  }
  expect_ok(validate_reward_spec(spec), "all modifiers and four conditions");
  for (int32_t kind = 0;
       kind <= static_cast<int32_t>(RewardConditionKind::kNoTouch); ++kind) {
    RewardSpec single = make_reward_with_one();
    single.terms[0].conditions.push_back(
        make_reward_condition(static_cast<RewardConditionKind>(kind), -1.5f));
    expect_ok(validate_reward_spec(single), "each condition kind valid");
  }
  RewardSpec empty;
  expect_ok(validate_reward_spec(empty), "empty reward spec valid");
  RewardSpec maxed;
  while (maxed.terms.size() < static_cast<size_t>(kMaxRewardTerms)) {
    maxed.terms.push_back(
        make_reward_term(RewardKind::kConstant, RewardTarget::kBlue, -1.0f));
  }
  expect_ok(validate_reward_spec(maxed), "24 reward terms valid");
  RewardSpec zero_weight = make_reward_with_one();
  zero_weight.terms[0].weight = 0.0f;
  expect_ok(validate_reward_spec(zero_weight), "zero reward weight valid");
}

void test_reward_public_extension_flags() {
  CHECK(kRewardModActionAbsolute == (1u << 16));
  CHECK(kRewardModTeamOrient == (1u << 17));
  CHECK(kRewardModInvertCondition == (1u << 18));
  CHECK(kRewardModTouchSnapshot == (1u << 19));
  CHECK(kAllRewardModifiers == 0xF00FFu);
  const uint32_t public_flags[] = {
      kRewardModActionAbsolute, kRewardModTeamOrient,
      kRewardModInvertCondition, kRewardModTouchSnapshot};
  uint32_t combined = 0u;
  for (uint32_t flag : public_flags) {
    combined |= flag;
    for (int32_t kind = 0;
         kind <= static_cast<int32_t>(RewardKind::kActionCost); ++kind) {
      RewardSpec spec = make_reward_with_one();
      spec.terms[0].kind = static_cast<RewardKind>(kind);
      spec.terms[0].modifier_mask = flag;
      expect_ok(validate_reward_spec(spec), "public modifier flag valid");
    }
    RewardSpec with_legacy = make_reward_with_one();
    with_legacy.terms[0].modifier_mask = flag | kRewardModEventEdge |
                                         kRewardModBoostBurn;
    expect_ok(validate_reward_spec(with_legacy),
              "public modifier combines with legacy flags");
  }
  CHECK(combined == (kAllRewardModifiers & ~0xFFu));
  RewardSpec all_new = make_reward_with_one();
  all_new.terms[0].modifier_mask = combined;
  expect_ok(validate_reward_spec(all_new), "all public modifier flags valid");
  RewardSpec all_known = make_reward_with_one();
  all_known.terms[0].modifier_mask = kAllRewardModifiers;
  expect_ok(validate_reward_spec(all_known), "full known modifier mask valid");
  RewardSpec base = make_reward_with_one();
  for (int32_t bit = 8; bit < 32; ++bit) {
    if (bit >= 16 && bit <= 19) continue;
    mutate_reward(
        base, [bit](RewardSpec& s) { s.terms[0].modifier_mask = 1u << bit; },
        SpecErrorCode::kInvalidRewardMask, "unknown modifier bit rejected");
  }
  mutate_reward(
      base,
      [](RewardSpec& s) {
        s.terms[0].modifier_mask = kRewardModTouchSnapshot | (1u << 20);
      },
      SpecErrorCode::kInvalidRewardMask,
      "unknown high bit with public flag rejected");
  mutate_reward(
      base,
      [](RewardSpec& s) {
        s.terms[0].modifier_mask = kAllRewardModifiers | (1u << 8);
      },
      SpecErrorCode::kInvalidRewardMask,
      "unknown gap bit with full known mask rejected");
}

void test_reward_error_bounds_and_enums() {
  RewardSpec base = make_reward_with_one();
  expect_ok(validate_reward_spec(base), "baseline reward valid");
  mutate_reward(
      base,
      [](RewardSpec& s) {
        while (s.terms.size() <= static_cast<size_t>(kMaxRewardTerms)) {
          s.terms.push_back(s.terms[0]);
        }
      },
      SpecErrorCode::kTooManyRewardTerms, "25 reward terms");
  mutate_reward(
      base,
      [](RewardSpec& s) { s.terms[0].kind = static_cast<RewardKind>(255); },
      SpecErrorCode::kInvalidRewardKind, "invalid reward kind");
  mutate_reward(
      base,
      [](RewardSpec& s) { s.terms[0].target = static_cast<RewardTarget>(9); },
      SpecErrorCode::kInvalidRewardTarget, "invalid reward target");
  mutate_reward(
      base, [](RewardSpec& s) { s.terms[0].modifier_mask = 1u << 8; },
      SpecErrorCode::kInvalidRewardMask, "unknown reward modifier bit");
  mutate_reward(
      base, [](RewardSpec& s) { s.terms[0].modifier_mask = 0xFFFFFFFFu; },
      SpecErrorCode::kInvalidRewardMask, "high unknown modifier bits");
  mutate_reward(
      base,
      [](RewardSpec& s) {
        s.terms[0].conditions.assign(
            static_cast<size_t>(kMaxRewardConditions + 1),
            make_reward_condition(RewardConditionKind::kAlways));
      },
      SpecErrorCode::kTooManyRewardConditions, "five reward conditions");
  mutate_reward(
      base,
      [](RewardSpec& s) {
        s.terms[0].conditions.push_back(
            make_reward_condition(static_cast<RewardConditionKind>(250)));
      },
      SpecErrorCode::kInvalidRewardCondition, "invalid condition kind");
  RewardSpec four = make_reward_with_one();
  four.terms[0].conditions.assign(
      static_cast<size_t>(kMaxRewardConditions),
      make_reward_condition(RewardConditionKind::kAlways));
  expect_ok(validate_reward_spec(four), "four reward conditions valid");
}

void test_reward_finite_errors() {
  RewardSpec base = make_reward_with_one();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  mutate_reward(
      base, [nan](RewardSpec& s) { s.terms[0].weight = nan; },
      SpecErrorCode::kNonFiniteValue, "NaN reward weight");
  mutate_reward(
      base, [inf](RewardSpec& s) { s.terms[0].weight = -inf; },
      SpecErrorCode::kNonFiniteValue, "infinite reward weight");
  for (size_t p = 0; p < static_cast<size_t>(kMaxRewardParams); ++p) {
    mutate_reward(
        base, [p, nan](RewardSpec& s) { s.terms[0].params[p] = nan; },
        SpecErrorCode::kNonFiniteValue, "NaN reward parameter slot");
  }
  mutate_reward(
      base, [inf](RewardSpec& s) { s.terms[0].params[3] = inf; },
      SpecErrorCode::kNonFiniteValue, "infinite reward parameter");
  mutate_reward(
      base,
      [nan](RewardSpec& s) {
        s.terms[0].conditions.push_back(
            make_reward_condition(RewardConditionKind::kBallAboveHeight, nan));
      },
      SpecErrorCode::kNonFiniteValue, "NaN condition threshold");
  mutate_reward(
      base,
      [inf](RewardSpec& s) {
        s.terms[0].conditions.push_back(
            make_reward_condition(RewardConditionKind::kBallSpeedAbove, inf));
      },
      SpecErrorCode::kNonFiniteValue, "infinite condition threshold");
}

void test_reset_validation_errors() {
  ResetSpec base = make_reset_with_one();
  expect_ok(validate_reset_spec(base), "baseline reset valid");
  ResetSpec empty;
  expect_ok(validate_reset_spec(empty), "empty reset spec valid");
  ResetSpec eight;
  for (int32_t k = 0; k < kMaxResetScenarios; ++k) {
    eight.scenarios.push_back(
        make_reset_scenario("scenario_" + std::to_string(k),
                            ResetKind::kKickoff, static_cast<float>(k)));
  }
  expect_ok(validate_reset_spec(eight), "eight reset scenarios valid");
  mutate_reset(
      base,
      [](ResetSpec& s) {
        while (s.scenarios.size() <= static_cast<size_t>(kMaxResetScenarios)) {
          ResetScenario extra = s.scenarios[0];
          extra.name = "extra_" + std::to_string(s.scenarios.size());
          s.scenarios.push_back(extra);
        }
      },
      SpecErrorCode::kTooManyResetScenarios, "nine reset scenarios");
  mutate_reset(
      base, [](ResetSpec& s) { s.scenarios[0].name.clear(); },
      SpecErrorCode::kEmptyName, "empty reset scenario name");
  mutate_reset(
      base,
      [](ResetSpec& s) {
        ResetScenario dup = s.scenarios[0];
        s.scenarios.push_back(dup);
      },
      SpecErrorCode::kDuplicateName, "duplicate reset scenario name");
  mutate_reset(
      base,
      [](ResetSpec& s) { s.scenarios[0].kind = static_cast<ResetKind>(250); },
      SpecErrorCode::kInvalidResetKind, "invalid reset kind");
  mutate_reset(
      base, [](ResetSpec& s) { s.scenarios[0].weight = -0.01f; },
      SpecErrorCode::kInvalidResetWeight, "negative reset weight");
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  mutate_reset(
      base, [nan](ResetSpec& s) { s.scenarios[0].weight = nan; },
      SpecErrorCode::kNonFiniteValue, "NaN reset weight");
  mutate_reset(
      base, [inf](ResetSpec& s) { s.scenarios[0].weight = inf; },
      SpecErrorCode::kNonFiniteValue, "infinite reset weight");
  for (size_t p = 0; p < static_cast<size_t>(kMaxResetParams); ++p) {
    mutate_reset(
        base, [p, nan](ResetSpec& s) { s.scenarios[0].params[p] = nan; },
        SpecErrorCode::kNonFiniteValue, "NaN reset parameter slot");
  }
  mutate_reset(
      base, [inf](ResetSpec& s) { s.scenarios[0].params[15] = -inf; },
      SpecErrorCode::kNonFiniteValue, "infinite reset parameter");
}

void test_reset_and_reset_scenario_helpers() {
  ResetScenario scenario =
      make_reset_scenario("custom", ResetKind::kRoofBall, 0.5f);
  CHECK(scenario.name == "custom");
  CHECK(scenario.kind == ResetKind::kRoofBall);
  CHECK(scenario.weight == 0.5f);
  for (float value : scenario.params) CHECK(value == 0.0f);
  RewardCondition condition =
      make_reward_condition(RewardConditionKind::kBallAboveHeight, 250.0f);
  CHECK(condition.kind == RewardConditionKind::kBallAboveHeight);
  CHECK(condition.threshold == 250.0f);
  RewardTerm term =
      make_reward_term(RewardKind::kTouchEvent, RewardTarget::kBoth, 2.0f);
  CHECK(term.kind == RewardKind::kTouchEvent);
  CHECK(term.target == RewardTarget::kBoth);
  CHECK(term.weight == 2.0f);
  CHECK(term.conditions.empty());
  CHECK(term.modifier_mask == 0);
  for (float value : term.params) CHECK(value == 0.0f);
}

void test_stepper_validation_errors() {
  StepperSpec base = make_player_token_example_spec();
  expect_ok(validate_stepper_spec(base), "baseline stepper valid");
  for (int32_t ticks : {1, kMaxTicksPerStep}) {
    StepperSpec spec = base;
    spec.ticks_per_step = ticks;
    expect_ok(validate_stepper_spec(spec), "ticks per step bounds valid");
  }
  for (int32_t ticks : {0, -1, kMaxTicksPerStep + 1, 256}) {
    StepperSpec spec = base;
    spec.ticks_per_step = ticks;
    expect_error(validate_stepper_spec(spec),
                 SpecErrorCode::kInvalidTicksPerStep,
                 "ticks per step outside [1, 255]");
  }
  for (int32_t steps : {0, -1, std::numeric_limits<int32_t>::min()}) {
    StepperSpec spec = base;
    spec.max_episode_steps = steps;
    expect_error(validate_stepper_spec(spec),
                 SpecErrorCode::kInvalidMaxEpisodeSteps,
                 "max episode steps below one");
  }
  StepperSpec zero_touch = base;
  zero_touch.max_steps_since_touch = 0;
  expect_ok(validate_stepper_spec(zero_touch),
            "zero steps since touch disables timeout");
  for (int32_t steps : {-1, -1000}) {
    StepperSpec spec = base;
    spec.max_steps_since_touch = steps;
    expect_error(validate_stepper_spec(spec),
                 SpecErrorCode::kInvalidMaxStepsSinceTouch,
                 "negative max steps since touch");
  }
  StepperSpec flags = base;
  flags.terminate_on_goal = false;
  flags.auto_reset = false;
  expect_ok(validate_stepper_spec(flags), "boolean stepper flags valid");
  StepperSpec bad_action = base;
  bad_action.action.rows = 0;
  expect_error(validate_stepper_spec(bad_action),
               SpecErrorCode::kActionRowsOutOfRange,
               "stepper propagates action error");
  StepperSpec bad_obs = base;
  bad_obs.obs.outputs[0].name.clear();
  expect_error(validate_stepper_spec(bad_obs), SpecErrorCode::kEmptyName,
               "stepper propagates obs error");
  StepperSpec bad_reward = base;
  bad_reward.reward.terms[0].weight = std::numeric_limits<float>::quiet_NaN();
  expect_error(validate_stepper_spec(bad_reward),
               SpecErrorCode::kNonFiniteValue,
               "stepper propagates reward error");
  StepperSpec bad_reset = base;
  bad_reset.reset.scenarios[0].weight = -1.0f;
  expect_error(validate_stepper_spec(bad_reset),
               SpecErrorCode::kInvalidResetWeight,
               "stepper propagates reset error");
}

void test_runtime_params_defaults_and_pod() {
  StepperSpec tokens = make_player_token_example_spec();
  RlRuntimeParams params = make_default_runtime_params(tokens);
  CHECK(params.reward_weights[0] == 10.0f);
  CHECK(params.reward_weights[1] == 0.08f);
  CHECK(params.reward_weights[8] == -0.35f);
  for (size_t t = tokens.reward.terms.size();
       t < static_cast<size_t>(kMaxRewardTerms); ++t) {
    CHECK(params.reward_weights[t] == 0.0f);
  }
  CHECK(params.reward_params[1][0] == 2300.0f);
  CHECK(params.reward_params[4][0] == 250.0f);
  CHECK(params.reward_params[4][4] == -3200.0f);
  CHECK(params.reward_params[5][0] == 100.0f);
  CHECK(params.reward_params[8][3] == 900.0f);
  CHECK(params.reset_weights[0] == 0.25f);
  CHECK(params.reset_weights[1] == 0.25f);
  CHECK(params.reset_weights[2] == 0.20f);
  CHECK(params.reset_weights[3] == 0.15f);
  CHECK(params.reset_weights[4] == 0.15f);
  for (size_t s = tokens.reset.scenarios.size();
       s < static_cast<size_t>(kMaxResetScenarios); ++s) {
    CHECK(params.reset_weights[s] == 0.0f);
  }
  CHECK(params.reset_params[1][0] == 0.4f);
  CHECK(params.reset_params[1][1] == 3750.0f);
  CHECK(params.reset_params[4][1] == 0.35f);
  expect_ok(validate_runtime_params(tokens, params),
            "default runtime params valid");
  RlRuntimeParams copied{};
  std::memcpy(&copied, &params, sizeof(params));
  CHECK(copied.reward_weights == params.reward_weights);
  CHECK(copied.reward_params == params.reward_params);
  CHECK(copied.reset_weights == params.reset_weights);
  CHECK(copied.reset_params == params.reset_params);
  StepperSpec padded = make_padded_table_example_spec();
  RlRuntimeParams empty = make_default_runtime_params(padded);
  for (float weight : empty.reward_weights) CHECK(weight == 0.0f);
  for (float weight : empty.reset_weights) CHECK(weight == 0.0f);
  expect_ok(validate_runtime_params(padded, empty),
            "empty reward and reset runtime params valid");
}

void test_runtime_params_validation_errors() {
  StepperSpec tokens = make_player_token_example_spec();
  RlRuntimeParams base = make_default_runtime_params(tokens);
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  {
    RlRuntimeParams p = base;
    p.reward_weights[0] = nan;
    expect_error(validate_runtime_params(tokens, p),
                 SpecErrorCode::kNonFiniteValue, "NaN runtime reward weight");
  }
  {
    RlRuntimeParams p = base;
    p.reward_weights[8] = inf;
    expect_error(validate_runtime_params(tokens, p),
                 SpecErrorCode::kNonFiniteValue,
                 "infinite runtime reward weight");
  }
  for (size_t t = 0; t < tokens.reward.terms.size(); ++t) {
    RlRuntimeParams p = base;
    p.reward_params[t][7] = nan;
    expect_error(validate_runtime_params(tokens, p),
                 SpecErrorCode::kNonFiniteValue,
                 "NaN runtime reward parameter");
  }
  {
    RlRuntimeParams p = base;
    p.reset_weights[2] = -0.1f;
    expect_error(validate_runtime_params(tokens, p),
                 SpecErrorCode::kInvalidResetWeight,
                 "negative runtime reset weight");
  }
  {
    RlRuntimeParams p = base;
    p.reset_weights[2] = nan;
    expect_error(validate_runtime_params(tokens, p),
                 SpecErrorCode::kNonFiniteValue, "NaN runtime reset weight");
  }
  {
    RlRuntimeParams p = base;
    p.reset_weights[4] = inf;
    expect_error(validate_runtime_params(tokens, p),
                 SpecErrorCode::kNonFiniteValue,
                 "infinite runtime reset weight");
  }
  for (size_t s = 0; s < tokens.reset.scenarios.size(); ++s) {
    RlRuntimeParams p = base;
    p.reset_params[s][15] = -inf;
    expect_error(validate_runtime_params(tokens, p),
                 SpecErrorCode::kNonFiniteValue,
                 "infinite runtime reset parameter");
  }
  StepperSpec bad = tokens;
  bad.ticks_per_step = 0;
  expect_error(validate_runtime_params(bad, base),
               SpecErrorCode::kInvalidTicksPerStep,
               "runtime validation validates stepper spec");
}

void test_helpers_and_error_names() {
  auto order = identity_pad_order();
  CHECK(order.size() == static_cast<size_t>(kNumBoostPads));
  std::array<bool, kNumBoostPads> seen{};
  for (size_t k = 0; k < order.size(); ++k) {
    CHECK(order[k] == static_cast<int32_t>(k));
    if (order[k] >= 0 && order[k] < kNumBoostPads) {
      CHECK(!seen[static_cast<size_t>(order[k])]);
      seen[static_cast<size_t>(order[k])] = true;
    }
  }
  CHECK(pad_layout_feature_count(PadTokenLayout::kCooldownActiveSize) == 3);
  CHECK(pad_layout_feature_count(PadTokenLayout::kPositionCooldownActiveSize) ==
        6);
  CHECK(pad_layout_feature_count(static_cast<PadTokenLayout>(77)) == 0);
  OutputDimension shape = make_output_dimension({2, 3, 4, 5, 6});
  CHECK(shape.rank == 5);
  CHECK(shape.sizes[0] == 2);
  CHECK(shape.sizes[3] == 5);
  size_t expected_index = 0;
  for (int32_t code = static_cast<int32_t>(SpecErrorCode::kNone);
       code <= static_cast<int32_t>(SpecErrorCode::kInvalidMaxStepsSinceTouch);
       ++code) {
    const std::string name =
        spec_error_code_name(static_cast<SpecErrorCode>(code));
    CHECK(name != "unknown");
    CHECK(name != "none" || code == 0);
    ++expected_index;
  }
  CHECK(expected_index ==
        static_cast<size_t>(SpecErrorCode::kInvalidMaxStepsSinceTouch) + 1);
  CHECK(std::string(spec_error_code_name(SpecErrorCode::kNone)) == "none");
  CHECK(std::string(spec_error_code_name(SpecErrorCode::kInvalidActionKind)) ==
        "invalid_action_kind");
  CHECK(std::string(spec_error_code_name(
            SpecErrorCode::kInvalidTicksPerStep)) == "invalid_ticks_per_step");
  CHECK(std::string(
            spec_error_code_name(SpecErrorCode::kInvalidMaxStepsSinceTouch)) ==
        "invalid_max_steps_since_touch");
  CHECK(std::string(spec_error_code_name(static_cast<SpecErrorCode>(250))) ==
        "unknown");
  auto bad = validate_action_spec(make_discrete_lookup_action_spec(0));
  CHECK(!bad.has_value());
  if (!bad.has_value()) {
    const std::string text = format_spec_error(bad.error());
    CHECK(text.find("action_rows_out_of_range") != std::string::npos);
    CHECK(text.find("action.rows") != std::string::npos);
  }
}

struct TestCase {
  const char* name;
  void (*fn)();
};

}  // namespace

int main() {
  const TestCase tests[] = {
      {"action_validation_and_table_size",
       test_action_validation_and_table_size},
      {"discrete_action_index_mapping", test_discrete_action_index_mapping},
      {"decode_action_continuous", test_decode_action_continuous},
      {"decode_action_discrete_no_clamp", test_decode_action_discrete_no_clamp},
      {"decode_action_max_table", test_decode_action_max_table},
      {"player_token_example_valid", test_player_token_example_valid},
      {"padded_table_example_valid", test_padded_table_example_valid},
      {"example_reward_and_reset_details",
       test_example_reward_and_reset_details},
      {"obs_output_declaration_errors", test_obs_output_declaration_errors},
      {"output_numel_helpers", test_output_numel_helpers},
      {"obs_summary_and_history_words", test_obs_summary_and_history_words},
      {"scalar_binding_errors", test_scalar_binding_errors},
      {"scalar_valid_variants", test_scalar_valid_variants},
      {"scalar_transform_compat_errors", test_scalar_transform_compat_errors},
      {"scalar_field_source_and_slot_errors",
       test_scalar_field_source_and_slot_errors},
      {"scalar_field_finite_and_flag_errors",
       test_scalar_field_finite_and_flag_errors},
      {"scalar_flags_and_valid_fields", test_scalar_flags_and_valid_fields},
      {"entity_token_errors", test_entity_token_errors},
      {"token_bounds_and_valid_variants", test_token_bounds_and_valid_variants},
      {"pad_token_errors", test_pad_token_errors},
      {"pad_token_valid_variants", test_pad_token_valid_variants},
      {"action_history_errors", test_action_history_errors},
      {"action_history_valid_variants", test_action_history_valid_variants},
      {"reward_valid_vocabulary", test_reward_valid_vocabulary},
      {"reward_public_extension_flags", test_reward_public_extension_flags},
      {"reward_error_bounds_and_enums", test_reward_error_bounds_and_enums},
      {"reward_finite_errors", test_reward_finite_errors},
      {"reset_validation_errors", test_reset_validation_errors},
      {"reset_and_reset_scenario_helpers",
       test_reset_and_reset_scenario_helpers},
      {"stepper_validation_errors", test_stepper_validation_errors},
      {"runtime_params_defaults_and_pod", test_runtime_params_defaults_and_pod},
      {"runtime_params_validation_errors",
       test_runtime_params_validation_errors},
      {"helpers_and_error_names", test_helpers_and_error_names},
  };
  for (const TestCase& test : tests) test.fn();
  if (g_failures != 0) {
    std::printf("%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("all %zu rl_spec tests passed\n",
              sizeof(tests) / sizeof(tests[0]));
  return 0;
}
