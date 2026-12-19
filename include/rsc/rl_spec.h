#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

namespace rsc::rl {

inline constexpr int32_t kMaxObsOutputs = 8;
inline constexpr int32_t kMaxSections = 16;
inline constexpr int32_t kMaxTokens = 64;
inline constexpr int32_t kMaxFeaturesPerToken = 128;
inline constexpr int32_t kMaxScalarFeatures = 128;
inline constexpr int32_t kMaxRewardTerms = 24;
inline constexpr int32_t kMaxHistorySlots = 16;
inline constexpr int32_t kMaxActionTableRows = 1024;
inline constexpr int32_t kMaxPrevActionLags = 4;
inline constexpr int32_t kActionWidth = 8;
inline constexpr int32_t kMaxPlayers = 2;
inline constexpr int32_t kMaxPaddedCarSlots = 8;
inline constexpr int32_t kNumBoostPads = 34;
inline constexpr int32_t kMaxRewardParams = 8;
inline constexpr int32_t kMaxRewardConditions = 4;
inline constexpr int32_t kMaxResetScenarios = 8;
inline constexpr int32_t kMaxResetParams = 16;
inline constexpr int32_t kMaxOutputRank = 4;
inline constexpr int32_t kMaxOutputElements =
    kMaxPlayers * kMaxTokens * kMaxFeaturesPerToken;
inline constexpr int32_t kMaxTicksPerStep = 255;

enum class SpecErrorCode : uint8_t {
  kNone = 0,
  kInvalidActionKind,
  kActionRowsOutOfRange,
  kNullOutput,
  kActionTableTooSmall,
  kActionIndexOutOfRange,
  kNonFiniteValue,
  kEmptyName,
  kDuplicateName,
  kTooManyOutputs,
  kTooManySections,
  kInvalidOutputLayout,
  kOutputLayoutMismatch,
  kInvalidOutputShape,
  kOutputShapeTooLarge,
  kOutputShapeMismatch,
  kInvalidOutputId,
  kUnreferencedOutput,
  kInvalidPlayerScope,
  kInvalidObsFrame,
  kInvalidAnchor,
  kTransformIncompatible,
  kEmptyFields,
  kTooManyFields,
  kInvalidObsSource,
  kInvalidObsProperty,
  kSourcePropertyMismatch,
  kSourceScopeMismatch,
  kInvalidFieldSlot,
  kInvalidFieldFlag,
  kFieldRangeOutOfBounds,
  kOverlappingSections,
  kInvalidTokenCount,
  kFeaturesPerTokenOutOfRange,
  kTokenRowCountMismatch,
  kTokenFieldCountMismatch,
  kInvalidTokenEntity,
  kInvalidTokenSlot,
  kInvalidPadOrder,
  kInvalidPadLayout,
  kPadFeatureCountMismatch,
  kInvalidHistoryLags,
  kInvalidActionWidth,
  kInvalidGeneralHistoryWords,
  kTooManyRewardTerms,
  kInvalidRewardKind,
  kInvalidRewardTarget,
  kInvalidRewardCondition,
  kTooManyRewardConditions,
  kInvalidRewardMask,
  kTooManyResetScenarios,
  kInvalidResetKind,
  kInvalidResetWeight,
  kInvalidTicksPerStep,
  kInvalidMaxEpisodeSteps,
  kInvalidMaxStepsSinceTouch,
};

struct SpecError {
  SpecErrorCode code = SpecErrorCode::kNone;
  std::string path;
  std::string detail;
  bool operator==(const SpecError&) const = default;
};

const char* spec_error_code_name(SpecErrorCode code) noexcept;
std::string format_spec_error(const SpecError& error);

enum class ActionKind : uint8_t {
  kContinuous8 = 0,
  kDiscreteLookup = 1,
};

struct ActionSpec {
  ActionKind kind = ActionKind::kContinuous8;
  int32_t rows = 0;
};

std::expected<void, SpecError> validate_action_spec(const ActionSpec& spec);
std::expected<int64_t, SpecError> action_table_floats(const ActionSpec& spec);
std::expected<int32_t, SpecError> encode_discrete_action_index(
    const ActionSpec& spec, int64_t action_index);
std::expected<int64_t, SpecError> decode_discrete_action_index(
    const ActionSpec& spec, int32_t table_row);
std::expected<void, SpecError> decode_action(const ActionSpec& spec,
                                             int64_t action_index,
                                             std::span<const float> table,
                                             float* out);
std::expected<void, SpecError> decode_action(const ActionSpec& spec,
                                             int64_t action_index,
                                             const float* table,
                                             int64_t table_floats, float* out);

enum class OutputLayout : uint8_t {
  kScalarFlat = 0,
  kEntityToken = 1,
  kPadToken = 2,
  kActionHistory = 3,
};

enum class PlayerScope : uint8_t {
  kShared = 0,
  kPerPlayer = 1,
};

enum class ObsFrame : uint8_t {
  kWorld = 0,
  kTeamMirror = 1,
  kCarLocal3D = 2,
  kYawLocal2D = 3,
  kAnchorRelative = 4,
};

enum class AnchorKind : uint8_t {
  kBall = 0,
  kBlueGoal = 1,
  kOrangeGoal = 2,
  kSelfCar = 3,
  kOpponentCar = 4,
};

enum class ObsSource : uint8_t {
  kSelfCar = 0,
  kOpponentCar = 1,
  kCarSlot = 2,
  kBall = 3,
  kBoostPad = 4,
  kEventContext = 5,
  kPreviousAction = 6,
  kStaticConstant = 7,
};

enum class ObsProperty : uint8_t {
  kZero = 0,
  kOne = 1,
  kPosX = 2,
  kPosY = 3,
  kPosZ = 4,
  kVelX = 5,
  kVelY = 6,
  kVelZ = 7,
  kAngVelX = 8,
  kAngVelY = 9,
  kAngVelZ = 10,
  kBasisForwardX = 11,
  kBasisForwardY = 12,
  kBasisForwardZ = 13,
  kBasisRightX = 14,
  kBasisRightY = 15,
  kBasisRightZ = 16,
  kBasisUpX = 17,
  kBasisUpY = 18,
  kBasisUpZ = 19,
  kBoost = 20,
  kOnGround = 21,
  kDemoed = 22,
  kHasJump = 23,
  kHasFlip = 24,
  kIsFlipping = 25,
  kIsJumping = 26,
  kIsSupersonic = 27,
  kHasJumped = 28,
  kHasFlipped = 29,
  kHasDoubleJumped = 30,
  kWorldContact = 31,
  kAirTime = 32,
  kAirTimeSinceJump = 33,
  kJumpTime = 34,
  kFlipTime = 35,
  kTimeSpentBoosting = 36,
  kIsBoosting = 37,
  kHandbrake = 38,
  kRespawnTimer = 39,
  kBallPosX = 40,
  kBallPosY = 41,
  kBallPosZ = 42,
  kBallVelX = 43,
  kBallVelY = 44,
  kBallVelZ = 45,
  kBallAngVelX = 46,
  kBallAngVelY = 47,
  kBallAngVelZ = 48,
  kPadCooldown = 49,
  kPadActive = 50,
  kPadSize = 51,
  kPadPosX = 52,
  kPadPosY = 53,
  kPadPosZ = 54,
  kEpisodeStep = 55,
  kStepsSinceTouch = 56,
  kIsBlue = 57,
  kIsOrange = 58,
  kPrevAction0 = 59,
  kPrevAction1 = 60,
  kPrevAction2 = 61,
  kPrevAction3 = 62,
  kPrevAction4 = 63,
  kPrevAction5 = 64,
  kPrevAction6 = 65,
  kPrevAction7 = 66,
};

enum ObsFieldFlag : uint32_t {
  kObsFieldNone = 0,
  kObsFieldMirror = 1u << 0,
  kObsFieldMask = 1u << 1,
};

inline constexpr uint32_t kObsFieldKnownFlags =
    static_cast<uint32_t>(kObsFieldMirror) |
    static_cast<uint32_t>(kObsFieldMask);

enum class TokenEntity : uint8_t {
  kZeroPad = 0,
  kSelfCar = 1,
  kOpponentCar = 2,
  kCarSlot = 3,
  kBall = 4,
  kBoostPad = 5,
};

enum class PadTokenLayout : uint8_t {
  kCooldownActiveSize = 0,
  kPositionCooldownActiveSize = 1,
};

struct OutputDimension {
  int32_t rank = 0;
  std::array<int32_t, kMaxOutputRank> sizes{};
};

struct OutputSpec {
  std::string name;
  OutputLayout layout = OutputLayout::kScalarFlat;
  OutputDimension shape;
};

struct ObsField {
  ObsSource source = ObsSource::kStaticConstant;
  ObsProperty property = ObsProperty::kZero;
  int32_t slot = 0;
  float scale = 1.0f;
  float bias = 0.0f;
  uint32_t flags = 0;
};

struct ScalarBlockSection {
  int32_t output_id = 0;
  int32_t start_offset = 0;
  PlayerScope scope = PlayerScope::kShared;
  bool team_mirror = false;
  ObsFrame frame = ObsFrame::kWorld;
  AnchorKind anchor = AnchorKind::kBall;
  std::vector<ObsField> fields;
};

struct EntityTokenRow {
  TokenEntity entity = TokenEntity::kZeroPad;
  int32_t slot = 0;
  std::vector<ObsField> fields;
};

struct EntityTokenSection {
  int32_t output_id = 0;
  int32_t token_count = 0;
  int32_t features_per_token = 0;
  PlayerScope scope = PlayerScope::kShared;
  bool team_mirror = false;
  ObsFrame frame = ObsFrame::kWorld;
  AnchorKind anchor = AnchorKind::kBall;
  std::vector<EntityTokenRow> tokens;
};

struct PadTokenSection {
  int32_t output_id = 0;
  std::array<int32_t, kNumBoostPads> pad_order{};
  int32_t feature_count = 0;
  PadTokenLayout layout = PadTokenLayout::kCooldownActiveSize;
  PlayerScope scope = PlayerScope::kShared;
};

struct ActionHistorySection {
  int32_t output_id = 0;
  int32_t start_offset = 0;
  int32_t lags = 1;
  int32_t action_width = kActionWidth;
  PlayerScope scope = PlayerScope::kPerPlayer;
  bool reset_on_done = true;
};

using ObsSection = std::variant<ScalarBlockSection, EntityTokenSection,
                                PadTokenSection, ActionHistorySection>;

struct ObsSpec {
  std::vector<OutputSpec> outputs;
  std::vector<ObsSection> sections;
  int32_t general_history_words = 0;
};

std::expected<void, SpecError> validate_obs_spec(const ObsSpec& spec);

struct ObsLayoutSummary {
  int64_t output_count = 0;
  int64_t section_count = 0;
  int64_t env_numel = 0;
  int64_t env_bytes = 0;
  int64_t general_history_words = 0;
  int64_t max_action_lags = 0;
  int64_t prev_action_words_per_player = 0;
  int64_t history_words_per_player = 0;
  int64_t history_words_total = 0;
};

std::expected<int64_t, SpecError> output_numel(const OutputSpec& output);
std::expected<int64_t, SpecError> output_bytes(const OutputSpec& output);
std::expected<ObsLayoutSummary, SpecError> summarize_obs_spec(
    const ObsSpec& spec);

std::array<int32_t, kNumBoostPads> identity_pad_order() noexcept;
int32_t pad_layout_feature_count(PadTokenLayout layout) noexcept;

enum class RewardKind : uint8_t {
  kGoalEvent = 0,
  kBallVelocityToGoal = 1,
  kTouchEvent = 2,
  kBoostPickup = 3,
  kBoostBurnPenalty = 4,
  kZonePosition = 5,
  kSlowBallWhiff = 6,
  kEventCount = 7,
  kStateDifference = 8,
  kDistanceCondition = 9,
  kConstant = 10,
  kActionCost = 11,
  kPlayerToBall = 12,
};

enum class RewardTarget : uint8_t {
  kBlue = 0,
  kOrange = 1,
  kBoth = 2,
  kZeroSum = 3,
};

enum class RewardConditionKind : uint8_t {
  kAlways = 0,
  kBallAboveHeight = 1,
  kBallBelowHeight = 2,
  kBallSpeedAbove = 3,
  kBallSpeedBelow = 4,
  kCarAirborne = 5,
  kCarOnGround = 6,
  kCarIsFlipping = 7,
  kTouchedBall = 8,
  kNoTouch = 9,
};

enum RewardModifier : uint32_t {
  kRewardModNone = 0,
  kRewardModAerial = 1u << 0,
  kRewardModBackboard = 1u << 1,
  kRewardModDirection = 1u << 2,
  kRewardModOwnHalf = 1u << 3,
  kRewardModGoalSide = 1u << 4,
  kRewardModBoostBurn = 1u << 5,
  kRewardModFlipWhiff = 1u << 6,
  kRewardModEventEdge = 1u << 7,
  kRewardModActionAbsolute = 1u << 16,
  kRewardModTeamOrient = 1u << 17,
  kRewardModInvertCondition = 1u << 18,
  kRewardModTouchSnapshot = 1u << 19,
};

inline constexpr uint32_t kAllRewardModifiers =
    static_cast<uint32_t>(kRewardModActionAbsolute) |
    static_cast<uint32_t>(kRewardModTeamOrient) |
    static_cast<uint32_t>(kRewardModInvertCondition) |
    static_cast<uint32_t>(kRewardModTouchSnapshot) | 0xFFu;

struct RewardCondition {
  RewardConditionKind kind = RewardConditionKind::kAlways;
  float threshold = 0.0f;
};

struct RewardTerm {
  RewardKind kind = RewardKind::kConstant;
  RewardTarget target = RewardTarget::kBoth;
  float weight = 0.0f;
  std::array<float, kMaxRewardParams> params{};
  std::vector<RewardCondition> conditions;
  uint32_t modifier_mask = 0;
};

struct RewardSpec {
  std::vector<RewardTerm> terms;
};

std::expected<void, SpecError> validate_reward_spec(const RewardSpec& spec);

enum class ResetKind : uint8_t {
  kKickoff = 0,
  kAerial = 1,
  kBackboard = 2,
  kSlowBall = 3,
  kCorner = 4,
  kRoofBall = 5,
};

struct ResetScenario {
  std::string name;
  ResetKind kind = ResetKind::kKickoff;
  float weight = 1.0f;
  std::array<float, kMaxResetParams> params{};
};

struct ResetSpec {
  std::vector<ResetScenario> scenarios;
};

std::expected<void, SpecError> validate_reset_spec(const ResetSpec& spec);

struct StepperSpec {
  ActionSpec action;
  ObsSpec obs;
  RewardSpec reward;
  ResetSpec reset;
  int32_t ticks_per_step = 8;
  int32_t max_episode_steps = 900;
  int32_t max_steps_since_touch = 225;
  bool terminate_on_goal = true;
  bool auto_reset = true;
};

struct RlRuntimeParams {
  std::array<float, kMaxRewardTerms> reward_weights{};
  std::array<std::array<float, kMaxRewardParams>, kMaxRewardTerms>
      reward_params{};
  std::array<float, kMaxResetScenarios> reset_weights{};
  std::array<std::array<float, kMaxResetParams>, kMaxResetScenarios>
      reset_params{};
};

static_assert(std::is_trivially_copyable_v<RlRuntimeParams>);
static_assert(std::is_standard_layout_v<RlRuntimeParams>);

std::expected<void, SpecError> validate_stepper_spec(const StepperSpec& spec);
std::expected<int64_t, SpecError> history_words_per_player(
    const StepperSpec& spec);
RlRuntimeParams make_default_runtime_params(const StepperSpec& spec);
std::expected<void, SpecError> validate_runtime_params(
    const StepperSpec& spec, const RlRuntimeParams& params);

ActionSpec make_continuous_action_spec() noexcept;
ActionSpec make_discrete_lookup_action_spec(int32_t rows) noexcept;
OutputDimension make_output_dimension(
    std::initializer_list<int32_t> sizes) noexcept;
OutputSpec make_output_spec(std::string name, OutputLayout layout,
                            OutputDimension shape);
ObsField make_obs_field(ObsSource source, ObsProperty property,
                        int32_t slot = 0, float scale = 1.0f,
                        float bias = 0.0f) noexcept;
RewardCondition make_reward_condition(RewardConditionKind kind,
                                      float threshold = 0.0f) noexcept;
RewardTerm make_reward_term(RewardKind kind, RewardTarget target,
                            float weight) noexcept;
ResetScenario make_reset_scenario(std::string name, ResetKind kind,
                                  float weight = 1.0f);

RewardSpec make_dense_shaping_example();
ResetSpec make_curriculum_reset_example();
StepperSpec make_player_token_example_spec();
StepperSpec make_padded_table_example_spec();

}  // namespace rsc::rl
