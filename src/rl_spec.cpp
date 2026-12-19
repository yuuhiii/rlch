#include "rsc/rl_spec.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace rsc::rl {
namespace {

std::unexpected<SpecError> make_error(SpecErrorCode code, std::string path,
                                      std::string detail) {
  return std::unexpected<SpecError>(
      SpecError{code, std::move(path), std::move(detail)});
}

bool is_finite(float value) noexcept { return std::isfinite(value); }

template <typename E>
bool in_enum(E value, E last) noexcept {
  return static_cast<uint8_t>(value) <= static_cast<uint8_t>(last);
}

bool valid_action_kind(ActionKind kind) noexcept {
  return kind == ActionKind::kContinuous8 ||
         kind == ActionKind::kDiscreteLookup;
}

bool valid_output_layout(OutputLayout layout) noexcept {
  return in_enum(layout, OutputLayout::kActionHistory);
}

bool valid_player_scope(PlayerScope scope) noexcept {
  return in_enum(scope, PlayerScope::kPerPlayer);
}

bool valid_obs_frame(ObsFrame frame) noexcept {
  return in_enum(frame, ObsFrame::kAnchorRelative);
}

bool valid_anchor(AnchorKind anchor) noexcept {
  return in_enum(anchor, AnchorKind::kOpponentCar);
}

bool valid_obs_source(ObsSource source) noexcept {
  return in_enum(source, ObsSource::kStaticConstant);
}

bool valid_obs_property(ObsProperty property) noexcept {
  return in_enum(property, ObsProperty::kPrevAction7);
}

bool valid_token_entity(TokenEntity entity) noexcept {
  return in_enum(entity, TokenEntity::kBoostPad);
}

bool valid_pad_layout(PadTokenLayout layout) noexcept {
  return in_enum(layout, PadTokenLayout::kPositionCooldownActiveSize);
}

bool valid_reward_kind(RewardKind kind) noexcept {
  return in_enum(kind, RewardKind::kPlayerToBall);
}

bool valid_reward_target(RewardTarget target) noexcept {
  return in_enum(target, RewardTarget::kZeroSum);
}

bool valid_reward_condition(RewardConditionKind kind) noexcept {
  return in_enum(kind, RewardConditionKind::kNoTouch);
}

bool valid_reset_kind(ResetKind kind) noexcept {
  return in_enum(kind, ResetKind::kRoofBall);
}

std::string indexed(std::string_view base, size_t index) {
  return std::string(base) + "[" + std::to_string(index) + "]";
}

std::string child(const std::string& base, std::string_view name) {
  return base + "." + std::string(name);
}

std::string section_path(size_t index) {
  return indexed("obs.sections", index);
}

enum class PropertyCategory : uint8_t {
  kCar,
  kBall,
  kPad,
  kContext,
  kPrevAction,
  kConstant,
};

PropertyCategory source_category(ObsSource source) noexcept {
  switch (source) {
    case ObsSource::kSelfCar:
    case ObsSource::kOpponentCar:
    case ObsSource::kCarSlot:
      return PropertyCategory::kCar;
    case ObsSource::kBall:
      return PropertyCategory::kBall;
    case ObsSource::kBoostPad:
      return PropertyCategory::kPad;
    case ObsSource::kEventContext:
      return PropertyCategory::kContext;
    case ObsSource::kPreviousAction:
      return PropertyCategory::kPrevAction;
    case ObsSource::kStaticConstant:
      return PropertyCategory::kConstant;
  }
  return PropertyCategory::kConstant;
}

PropertyCategory property_category(ObsProperty property) noexcept {
  if (property == ObsProperty::kZero || property == ObsProperty::kOne) {
    return PropertyCategory::kConstant;
  }
  if (property >= ObsProperty::kPosX &&
      property <= ObsProperty::kRespawnTimer) {
    return PropertyCategory::kCar;
  }
  if (property >= ObsProperty::kBallPosX &&
      property <= ObsProperty::kBallAngVelZ) {
    return PropertyCategory::kBall;
  }
  if (property >= ObsProperty::kPadCooldown &&
      property <= ObsProperty::kPadPosZ) {
    return PropertyCategory::kPad;
  }
  if (property >= ObsProperty::kEpisodeStep &&
      property <= ObsProperty::kIsOrange) {
    return PropertyCategory::kContext;
  }
  return PropertyCategory::kPrevAction;
}

bool is_boolean_property(ObsProperty property) noexcept {
  return (property >= ObsProperty::kOnGround &&
          property <= ObsProperty::kWorldContact) ||
         property == ObsProperty::kIsBoosting ||
         property == ObsProperty::kPadActive;
}

bool is_mirrorable_property(ObsProperty property) noexcept {
  switch (property) {
    case ObsProperty::kPosX:
    case ObsProperty::kPosY:
    case ObsProperty::kVelX:
    case ObsProperty::kVelY:
    case ObsProperty::kAngVelX:
    case ObsProperty::kAngVelY:
    case ObsProperty::kBasisForwardX:
    case ObsProperty::kBasisForwardY:
    case ObsProperty::kBasisRightX:
    case ObsProperty::kBasisRightY:
    case ObsProperty::kBasisUpX:
    case ObsProperty::kBasisUpY:
    case ObsProperty::kBallPosX:
    case ObsProperty::kBallPosY:
    case ObsProperty::kBallVelX:
    case ObsProperty::kBallVelY:
    case ObsProperty::kBallAngVelX:
    case ObsProperty::kBallAngVelY:
    case ObsProperty::kPadPosX:
    case ObsProperty::kPadPosY:
      return true;
    default:
      return false;
  }
}

bool is_perspective_context(ObsProperty property) noexcept {
  return property == ObsProperty::kIsBlue || property == ObsProperty::kIsOrange;
}

std::expected<void, SpecError> validate_obs_field(const ObsField& field,
                                                  PlayerScope scope,
                                                  const std::string& path) {
  if (!valid_obs_source(field.source)) {
    return make_error(SpecErrorCode::kInvalidObsSource, child(path, "source"),
                      "unknown observation source");
  }
  if (!valid_obs_property(field.property)) {
    return make_error(SpecErrorCode::kInvalidObsProperty,
                      child(path, "property"), "unknown observation property");
  }
  if (source_category(field.source) != property_category(field.property)) {
    return make_error(SpecErrorCode::kSourcePropertyMismatch,
                      child(path, "property"),
                      "property does not belong to the field source");
  }
  const bool needs_player = field.source == ObsSource::kSelfCar ||
                            field.source == ObsSource::kOpponentCar ||
                            field.source == ObsSource::kPreviousAction ||
                            is_perspective_context(field.property);
  if (needs_player && scope != PlayerScope::kPerPlayer) {
    return make_error(SpecErrorCode::kSourceScopeMismatch,
                      child(path, "source"),
                      "source requires per-player scope");
  }
  if (field.source == ObsSource::kCarSlot &&
      (field.slot < 0 || field.slot >= kMaxPaddedCarSlots)) {
    return make_error(SpecErrorCode::kInvalidFieldSlot, child(path, "slot"),
                      "car slot must be in [0, 7]");
  }
  if (field.source == ObsSource::kBoostPad &&
      (field.slot < 0 || field.slot >= kNumBoostPads)) {
    return make_error(SpecErrorCode::kInvalidFieldSlot, child(path, "slot"),
                      "pad slot must be in [0, 33]");
  }
  if (!is_finite(field.scale)) {
    return make_error(SpecErrorCode::kNonFiniteValue, child(path, "scale"),
                      "scale must be finite");
  }
  if (!is_finite(field.bias)) {
    return make_error(SpecErrorCode::kNonFiniteValue, child(path, "bias"),
                      "bias must be finite");
  }
  if ((field.flags & ~kObsFieldKnownFlags) != 0) {
    return make_error(SpecErrorCode::kInvalidFieldFlag, child(path, "flags"),
                      "unknown field flag bits");
  }
  if ((field.flags & static_cast<uint32_t>(kObsFieldMirror)) != 0 &&
      !is_mirrorable_property(field.property)) {
    return make_error(SpecErrorCode::kTransformIncompatible,
                      child(path, "flags"),
                      "mirror flag requires a signed XY spatial property");
  }
  if ((field.flags & static_cast<uint32_t>(kObsFieldMask)) != 0 &&
      !is_boolean_property(field.property)) {
    return make_error(SpecErrorCode::kTransformIncompatible,
                      child(path, "flags"),
                      "mask flag requires a boolean property");
  }
  return {};
}

std::expected<void, SpecError> validate_frame_compat(PlayerScope scope,
                                                     ObsFrame frame,
                                                     bool team_mirror,
                                                     AnchorKind anchor,
                                                     const std::string& path) {
  if (!valid_player_scope(scope)) {
    return make_error(SpecErrorCode::kInvalidPlayerScope, child(path, "scope"),
                      "unknown player scope");
  }
  if (!valid_obs_frame(frame)) {
    return make_error(SpecErrorCode::kInvalidObsFrame, child(path, "frame"),
                      "unknown observation frame");
  }
  if (!valid_anchor(anchor)) {
    return make_error(SpecErrorCode::kInvalidAnchor, child(path, "anchor"),
                      "unknown anchor");
  }
  if (team_mirror) {
    if (scope != PlayerScope::kPerPlayer || frame != ObsFrame::kTeamMirror) {
      return make_error(SpecErrorCode::kTransformIncompatible,
                        child(path, "team_mirror"),
                        "team_mirror requires per-player team-mirror frame");
    }
  } else if (frame == ObsFrame::kTeamMirror) {
    return make_error(SpecErrorCode::kTransformIncompatible,
                      child(path, "frame"),
                      "team-mirror frame requires team_mirror flag");
  }
  if (scope == PlayerScope::kShared) {
    if (frame == ObsFrame::kCarLocal3D || frame == ObsFrame::kYawLocal2D ||
        frame == ObsFrame::kTeamMirror) {
      return make_error(SpecErrorCode::kTransformIncompatible,
                        child(path, "frame"),
                        "shared scope cannot use a player-local frame");
    }
    if (frame == ObsFrame::kAnchorRelative &&
        (anchor == AnchorKind::kSelfCar ||
         anchor == AnchorKind::kOpponentCar)) {
      return make_error(SpecErrorCode::kTransformIncompatible,
                        child(path, "anchor"),
                        "shared scope cannot anchor to a perspective car");
    }
  }
  return {};
}

std::expected<int64_t, SpecError> check_output_shape(const OutputSpec& output,
                                                     const std::string& path) {
  if (!valid_output_layout(output.layout)) {
    return make_error(SpecErrorCode::kInvalidOutputLayout,
                      child(path, "layout"), "unknown output layout");
  }
  if (output.shape.rank < 1 || output.shape.rank > kMaxOutputRank) {
    return make_error(SpecErrorCode::kInvalidOutputShape,
                      child(path, "shape.rank"), "rank must be in [1, 4]");
  }
  int64_t numel = 1;
  for (int32_t axis = 0; axis < output.shape.rank; ++axis) {
    const int32_t size = output.shape.sizes[static_cast<size_t>(axis)];
    if (size <= 0) {
      return make_error(SpecErrorCode::kInvalidOutputShape,
                        child(path, "shape.sizes"),
                        "axis sizes must be positive");
    }
    numel *= static_cast<int64_t>(size);
    if (numel > kMaxOutputElements) {
      return make_error(SpecErrorCode::kOutputShapeTooLarge,
                        child(path, "shape"), "output exceeds element bound");
    }
  }
  return numel;
}

std::expected<void, SpecError> validate_output_declarations(
    const ObsSpec& spec) {
  if (spec.outputs.size() > static_cast<size_t>(kMaxObsOutputs)) {
    return make_error(SpecErrorCode::kTooManyOutputs, "obs.outputs",
                      "too many named outputs");
  }
  if (spec.sections.size() > static_cast<size_t>(kMaxSections)) {
    return make_error(SpecErrorCode::kTooManySections, "obs.sections",
                      "too many sections");
  }
  if (spec.general_history_words < 0 ||
      spec.general_history_words > kMaxHistorySlots) {
    return make_error(SpecErrorCode::kInvalidGeneralHistoryWords,
                      "obs.general_history_words",
                      "general history words must be in [0, 16]");
  }
  for (size_t i = 0; i < spec.outputs.size(); ++i) {
    const std::string path = indexed("obs.outputs", i);
    if (spec.outputs[i].name.empty()) {
      return make_error(SpecErrorCode::kEmptyName, child(path, "name"),
                        "output name must not be empty");
    }
    for (size_t j = 0; j < i; ++j) {
      if (spec.outputs[j].name == spec.outputs[i].name) {
        return make_error(SpecErrorCode::kDuplicateName, child(path, "name"),
                          "duplicate output name");
      }
    }
    auto shape = check_output_shape(spec.outputs[i], path);
    if (!shape) return std::unexpected(shape.error());
  }
  return {};
}

struct ObsValidationState {
  std::vector<uint8_t> used;
  std::vector<std::vector<uint8_t>> flat_coverage;
};

std::expected<void, SpecError> check_output_id(const ObsSpec& spec,
                                               int32_t output_id,
                                               const std::string& path) {
  if (output_id < 0 || output_id >= static_cast<int32_t>(spec.outputs.size())) {
    return make_error(SpecErrorCode::kInvalidOutputId, child(path, "output_id"),
                      "output id does not reference a named output");
  }
  return {};
}

std::expected<void, SpecError> mark_single_use(ObsValidationState& state,
                                               int32_t output_id,
                                               const std::string& path) {
  if (state.used[static_cast<size_t>(output_id)] != 0) {
    return make_error(SpecErrorCode::kOverlappingSections, path,
                      "output already written by another section");
  }
  state.used[static_cast<size_t>(output_id)] = 1;
  return {};
}

std::expected<void, SpecError> mark_flat_range(ObsValidationState& state,
                                               int32_t output_id, int32_t start,
                                               int32_t length, int32_t width,
                                               const std::string& path) {
  auto& coverage = state.flat_coverage[static_cast<size_t>(output_id)];
  if (coverage.empty()) coverage.assign(static_cast<size_t>(width), 0);
  for (int32_t j = 0; j < length; ++j) {
    if (coverage[static_cast<size_t>(start + j)] != 0) {
      return make_error(SpecErrorCode::kOverlappingSections,
                        child(path, "start_offset"),
                        "field range overlaps another section");
    }
  }
  for (int32_t j = 0; j < length; ++j) {
    coverage[static_cast<size_t>(start + j)] = 1;
  }
  state.used[static_cast<size_t>(output_id)] = 1;
  return {};
}

std::expected<void, SpecError> validate_scalar_section(
    const ObsSpec& spec, const ScalarBlockSection& section, size_t index,
    ObsValidationState& state) {
  const std::string path = section_path(index);
  auto id = check_output_id(spec, section.output_id, path);
  if (!id) return id;
  const OutputSpec& output =
      spec.outputs[static_cast<size_t>(section.output_id)];
  if (output.layout != OutputLayout::kScalarFlat) {
    return make_error(SpecErrorCode::kOutputLayoutMismatch,
                      child(path, "output_id"),
                      "scalar block requires scalar-flat output");
  }
  auto frame = validate_frame_compat(section.scope, section.frame,
                                     section.team_mirror, section.anchor, path);
  if (!frame) return frame;
  if (section.fields.empty()) {
    return make_error(SpecErrorCode::kEmptyFields, child(path, "fields"),
                      "scalar block requires at least one field");
  }
  if (section.fields.size() > static_cast<size_t>(kMaxScalarFeatures)) {
    return make_error(SpecErrorCode::kTooManyFields, child(path, "fields"),
                      "scalar block exceeds 128 fields");
  }
  int32_t width = 0;
  if (section.scope == PlayerScope::kShared) {
    if (output.shape.rank != 1) {
      return make_error(SpecErrorCode::kOutputShapeMismatch,
                        child(path, "output_id"),
                        "shared scalar output must have rank 1");
    }
    width = output.shape.sizes[0];
  } else {
    if (output.shape.rank != 2 || output.shape.sizes[0] != kMaxPlayers) {
      return make_error(SpecErrorCode::kOutputShapeMismatch,
                        child(path, "output_id"),
                        "per-player scalar output must be [2, D]");
    }
    width = output.shape.sizes[1];
  }
  const int64_t end = static_cast<int64_t>(section.start_offset) +
                      static_cast<int64_t>(section.fields.size());
  if (section.start_offset < 0 || end > width) {
    return make_error(SpecErrorCode::kFieldRangeOutOfBounds,
                      child(path, "start_offset"),
                      "scalar fields do not fit output width");
  }
  auto marked =
      mark_flat_range(state, section.output_id, section.start_offset,
                      static_cast<int32_t>(section.fields.size()), width, path);
  if (!marked) return marked;
  for (size_t j = 0; j < section.fields.size(); ++j) {
    auto field = validate_obs_field(section.fields[j], section.scope,
                                    indexed(child(path, "fields"), j));
    if (!field) return field;
  }
  return {};
}

std::expected<void, SpecError> validate_token_row(const EntityTokenRow& row,
                                                  int32_t features,
                                                  PlayerScope scope,
                                                  const std::string& path) {
  if (!valid_token_entity(row.entity)) {
    return make_error(SpecErrorCode::kInvalidTokenEntity, child(path, "entity"),
                      "unknown token entity");
  }
  if (row.fields.size() != static_cast<size_t>(features)) {
    return make_error(SpecErrorCode::kTokenFieldCountMismatch,
                      child(path, "fields"),
                      "token row fields must equal features_per_token");
  }
  if (row.entity == TokenEntity::kCarSlot &&
      (row.slot < 0 || row.slot >= kMaxPaddedCarSlots)) {
    return make_error(SpecErrorCode::kInvalidTokenSlot, child(path, "slot"),
                      "car token slot must be in [0, 7]");
  }
  if (row.entity == TokenEntity::kBoostPad &&
      (row.slot < 0 || row.slot >= kNumBoostPads)) {
    return make_error(SpecErrorCode::kInvalidTokenSlot, child(path, "slot"),
                      "pad token slot must be in [0, 33]");
  }
  if ((row.entity == TokenEntity::kSelfCar ||
       row.entity == TokenEntity::kOpponentCar) &&
      scope != PlayerScope::kPerPlayer) {
    return make_error(SpecErrorCode::kSourceScopeMismatch,
                      child(path, "entity"),
                      "perspective car token requires per-player scope");
  }
  for (size_t j = 0; j < row.fields.size(); ++j) {
    auto field = validate_obs_field(row.fields[j], scope,
                                    indexed(child(path, "fields"), j));
    if (!field) return field;
  }
  return {};
}

std::expected<void, SpecError> validate_entity_section(
    const ObsSpec& spec, const EntityTokenSection& section, size_t index,
    ObsValidationState& state) {
  const std::string path = section_path(index);
  auto id = check_output_id(spec, section.output_id, path);
  if (!id) return id;
  const OutputSpec& output =
      spec.outputs[static_cast<size_t>(section.output_id)];
  if (output.layout != OutputLayout::kEntityToken) {
    return make_error(SpecErrorCode::kOutputLayoutMismatch,
                      child(path, "output_id"),
                      "entity token section requires entity-token output");
  }
  auto frame = validate_frame_compat(section.scope, section.frame,
                                     section.team_mirror, section.anchor, path);
  if (!frame) return frame;
  if (section.token_count < 1 || section.token_count > kMaxTokens) {
    return make_error(SpecErrorCode::kInvalidTokenCount,
                      child(path, "token_count"),
                      "token count must be in [1, 64]");
  }
  if (section.features_per_token < 1 ||
      section.features_per_token > kMaxFeaturesPerToken) {
    return make_error(SpecErrorCode::kFeaturesPerTokenOutOfRange,
                      child(path, "features_per_token"),
                      "features per token must be in [1, 128]");
  }
  if (section.tokens.size() != static_cast<size_t>(section.token_count)) {
    return make_error(SpecErrorCode::kTokenRowCountMismatch,
                      child(path, "tokens"),
                      "token row count must equal token_count");
  }
  const bool shared = section.scope == PlayerScope::kShared;
  const bool shape_ok =
      shared
          ? (output.shape.rank == 2 &&
             output.shape.sizes[0] == section.token_count &&
             output.shape.sizes[1] == section.features_per_token)
          : (output.shape.rank == 3 && output.shape.sizes[0] == kMaxPlayers &&
             output.shape.sizes[1] == section.token_count &&
             output.shape.sizes[2] == section.features_per_token);
  if (!shape_ok) {
    return make_error(SpecErrorCode::kOutputShapeMismatch,
                      child(path, "output_id"),
                      "entity token shape does not match section");
  }
  auto marked = mark_single_use(state, section.output_id, path);
  if (!marked) return marked;
  for (size_t t = 0; t < section.tokens.size(); ++t) {
    auto row =
        validate_token_row(section.tokens[t], section.features_per_token,
                           section.scope, indexed(child(path, "tokens"), t));
    if (!row) return row;
  }
  return {};
}

std::expected<void, SpecError> validate_pad_order(
    const std::array<int32_t, kNumBoostPads>& order, const std::string& path) {
  std::array<uint8_t, kNumBoostPads> seen{};
  for (size_t k = 0; k < order.size(); ++k) {
    const int32_t value = order[k];
    if (value < 0 || value >= kNumBoostPads ||
        seen[static_cast<size_t>(value)] != 0) {
      return make_error(SpecErrorCode::kInvalidPadOrder, path,
                        "pad_order must be a permutation of [0, 33]");
    }
    seen[static_cast<size_t>(value)] = 1;
  }
  return {};
}

std::expected<void, SpecError> validate_pad_section(
    const ObsSpec& spec, const PadTokenSection& section, size_t index,
    ObsValidationState& state) {
  const std::string path = section_path(index);
  auto id = check_output_id(spec, section.output_id, path);
  if (!id) return id;
  const OutputSpec& output =
      spec.outputs[static_cast<size_t>(section.output_id)];
  if (output.layout != OutputLayout::kPadToken) {
    return make_error(SpecErrorCode::kOutputLayoutMismatch,
                      child(path, "output_id"),
                      "pad token section requires pad-token output");
  }
  auto order = validate_pad_order(section.pad_order, child(path, "pad_order"));
  if (!order) return order;
  if (!valid_pad_layout(section.layout)) {
    return make_error(SpecErrorCode::kInvalidPadLayout, child(path, "layout"),
                      "unknown pad token layout");
  }
  const int32_t expected = pad_layout_feature_count(section.layout);
  if (section.feature_count != expected) {
    return make_error(SpecErrorCode::kPadFeatureCountMismatch,
                      child(path, "feature_count"),
                      "feature count does not match pad layout");
  }
  if (!valid_player_scope(section.scope)) {
    return make_error(SpecErrorCode::kInvalidPlayerScope, child(path, "scope"),
                      "unknown player scope");
  }
  const bool shared = section.scope == PlayerScope::kShared;
  const bool shape_ok =
      shared
          ? (output.shape.rank == 2 && output.shape.sizes[0] == kNumBoostPads &&
             output.shape.sizes[1] == section.feature_count)
          : (output.shape.rank == 3 && output.shape.sizes[0] == kMaxPlayers &&
             output.shape.sizes[1] == kNumBoostPads &&
             output.shape.sizes[2] == section.feature_count);
  if (!shape_ok) {
    return make_error(SpecErrorCode::kOutputShapeMismatch,
                      child(path, "output_id"),
                      "pad token shape does not match section");
  }
  return mark_single_use(state, section.output_id, path);
}

std::expected<void, SpecError> validate_history_section(
    const ObsSpec& spec, const ActionHistorySection& section, size_t index,
    ObsValidationState& state) {
  const std::string path = section_path(index);
  auto id = check_output_id(spec, section.output_id, path);
  if (!id) return id;
  if (!valid_player_scope(section.scope)) {
    return make_error(SpecErrorCode::kInvalidPlayerScope, child(path, "scope"),
                      "unknown player scope");
  }
  if (section.scope != PlayerScope::kPerPlayer) {
    return make_error(SpecErrorCode::kTransformIncompatible,
                      child(path, "scope"),
                      "action history requires per-player scope");
  }
  if (section.lags < 1 || section.lags > kMaxPrevActionLags) {
    return make_error(SpecErrorCode::kInvalidHistoryLags, child(path, "lags"),
                      "history lags must be in [1, 4]");
  }
  if (section.action_width != kActionWidth) {
    return make_error(SpecErrorCode::kInvalidActionWidth,
                      child(path, "action_width"),
                      "history action width must be 8");
  }
  const OutputSpec& output =
      spec.outputs[static_cast<size_t>(section.output_id)];
  const int32_t total = section.lags * section.action_width;
  int32_t width = 0;
  if (output.layout == OutputLayout::kActionHistory) {
    const bool shape_ok = output.shape.rank == 3 &&
                          output.shape.sizes[0] == kMaxPlayers &&
                          output.shape.sizes[1] == section.lags &&
                          output.shape.sizes[2] == section.action_width;
    if (!shape_ok) {
      return make_error(SpecErrorCode::kOutputShapeMismatch,
                        child(path, "output_id"),
                        "history output must be [2, lags, 8]");
    }
    width = total;
  } else if (output.layout == OutputLayout::kScalarFlat) {
    if (output.shape.rank != 2 || output.shape.sizes[0] != kMaxPlayers) {
      return make_error(SpecErrorCode::kOutputShapeMismatch,
                        child(path, "output_id"),
                        "history sink must be per-player scalar [2, D]");
    }
    width = output.shape.sizes[1];
  } else {
    return make_error(SpecErrorCode::kOutputLayoutMismatch,
                      child(path, "output_id"),
                      "action history requires flat or history output");
  }
  const int64_t end = static_cast<int64_t>(section.start_offset) + total;
  if (section.start_offset < 0 || end > width) {
    return make_error(SpecErrorCode::kFieldRangeOutOfBounds,
                      child(path, "start_offset"),
                      "history range does not fit output width");
  }
  if (output.layout == OutputLayout::kActionHistory) {
    return mark_single_use(state, section.output_id, path);
  }
  return mark_flat_range(state, section.output_id, section.start_offset, total,
                         width, path);
}

std::expected<void, SpecError> validate_section(
    const ObsSpec& spec, const ScalarBlockSection& section, size_t index,
    ObsValidationState& state) {
  return validate_scalar_section(spec, section, index, state);
}

std::expected<void, SpecError> validate_section(
    const ObsSpec& spec, const EntityTokenSection& section, size_t index,
    ObsValidationState& state) {
  return validate_entity_section(spec, section, index, state);
}

std::expected<void, SpecError> validate_section(const ObsSpec& spec,
                                                const PadTokenSection& section,
                                                size_t index,
                                                ObsValidationState& state) {
  return validate_pad_section(spec, section, index, state);
}

std::expected<void, SpecError> validate_section(
    const ObsSpec& spec, const ActionHistorySection& section, size_t index,
    ObsValidationState& state) {
  return validate_history_section(spec, section, index, state);
}

std::expected<void, SpecError> validate_obs_sections(
    const ObsSpec& spec, ObsValidationState& state) {
  for (size_t i = 0; i < spec.sections.size(); ++i) {
    auto result = std::visit(
        [&](const auto& section) -> std::expected<void, SpecError> {
          return validate_section(spec, section, i, state);
        },
        spec.sections[i]);
    if (!result) return result;
  }
  for (size_t i = 0; i < spec.outputs.size(); ++i) {
    if (state.used[i] == 0) {
      return make_error(SpecErrorCode::kUnreferencedOutput,
                        indexed("obs.outputs", i),
                        "named output has no writing section");
    }
  }
  return {};
}

std::expected<void, SpecError> validate_reward_term(const RewardTerm& term,
                                                    const std::string& path) {
  if (!valid_reward_kind(term.kind)) {
    return make_error(SpecErrorCode::kInvalidRewardKind, child(path, "kind"),
                      "unknown reward kind");
  }
  if (!valid_reward_target(term.target)) {
    return make_error(SpecErrorCode::kInvalidRewardTarget,
                      child(path, "target"), "unknown reward target");
  }
  if (!is_finite(term.weight)) {
    return make_error(SpecErrorCode::kNonFiniteValue, child(path, "weight"),
                      "reward weight must be finite");
  }
  for (size_t p = 0; p < term.params.size(); ++p) {
    if (!is_finite(term.params[p])) {
      return make_error(SpecErrorCode::kNonFiniteValue,
                        indexed(child(path, "params"), p),
                        "reward parameter must be finite");
    }
  }
  if ((term.modifier_mask & ~kAllRewardModifiers) != 0) {
    return make_error(SpecErrorCode::kInvalidRewardMask,
                      child(path, "modifier_mask"),
                      "unknown reward modifier bits");
  }
  if (term.conditions.size() > static_cast<size_t>(kMaxRewardConditions)) {
    return make_error(SpecErrorCode::kTooManyRewardConditions,
                      child(path, "conditions"), "too many reward conditions");
  }
  for (size_t c = 0; c < term.conditions.size(); ++c) {
    const RewardCondition& condition = term.conditions[c];
    const std::string cpath = indexed(child(path, "conditions"), c);
    if (!valid_reward_condition(condition.kind)) {
      return make_error(SpecErrorCode::kInvalidRewardCondition,
                        child(cpath, "kind"), "unknown reward condition");
    }
    if (!is_finite(condition.threshold)) {
      return make_error(SpecErrorCode::kNonFiniteValue,
                        child(cpath, "threshold"),
                        "condition threshold must be finite");
    }
  }
  return {};
}

}  // namespace

const char* spec_error_code_name(SpecErrorCode code) noexcept {
  static constexpr const char* kNames[] = {
      "none",
      "invalid_action_kind",
      "action_rows_out_of_range",
      "null_output",
      "action_table_too_small",
      "action_index_out_of_range",
      "non_finite_value",
      "empty_name",
      "duplicate_name",
      "too_many_outputs",
      "too_many_sections",
      "invalid_output_layout",
      "output_layout_mismatch",
      "invalid_output_shape",
      "output_shape_too_large",
      "output_shape_mismatch",
      "invalid_output_id",
      "unreferenced_output",
      "invalid_player_scope",
      "invalid_obs_frame",
      "invalid_anchor",
      "transform_incompatible",
      "empty_fields",
      "too_many_fields",
      "invalid_obs_source",
      "invalid_obs_property",
      "source_property_mismatch",
      "source_scope_mismatch",
      "invalid_field_slot",
      "invalid_field_flag",
      "field_range_out_of_bounds",
      "overlapping_sections",
      "invalid_token_count",
      "features_per_token_out_of_range",
      "token_row_count_mismatch",
      "token_field_count_mismatch",
      "invalid_token_entity",
      "invalid_token_slot",
      "invalid_pad_order",
      "invalid_pad_layout",
      "pad_feature_count_mismatch",
      "invalid_history_lags",
      "invalid_action_width",
      "invalid_general_history_words",
      "too_many_reward_terms",
      "invalid_reward_kind",
      "invalid_reward_target",
      "invalid_reward_condition",
      "too_many_reward_conditions",
      "invalid_reward_mask",
      "too_many_reset_scenarios",
      "invalid_reset_kind",
      "invalid_reset_weight",
      "invalid_ticks_per_step",
      "invalid_max_episode_steps",
      "invalid_max_steps_since_touch",
  };
  const size_t index = static_cast<size_t>(static_cast<uint8_t>(code));
  if (index >= sizeof(kNames) / sizeof(kNames[0])) return "unknown";
  return kNames[index];
}

std::string format_spec_error(const SpecError& error) {
  std::string text = spec_error_code_name(error.code);
  if (!error.path.empty()) text += " at " + error.path;
  if (!error.detail.empty()) text += ": " + error.detail;
  return text;
}

std::expected<void, SpecError> validate_action_spec(const ActionSpec& spec) {
  if (!valid_action_kind(spec.kind)) {
    return make_error(SpecErrorCode::kInvalidActionKind, "action.kind",
                      "unknown action kind");
  }
  if (spec.kind == ActionKind::kContinuous8) {
    if (spec.rows != 0) {
      return make_error(SpecErrorCode::kActionRowsOutOfRange, "action.rows",
                        "continuous action spec requires zero rows");
    }
    return {};
  }
  if (spec.rows < 1 || spec.rows > kMaxActionTableRows) {
    return make_error(SpecErrorCode::kActionRowsOutOfRange, "action.rows",
                      "discrete action rows must be in [1, 1024]");
  }
  return {};
}

std::expected<int64_t, SpecError> action_table_floats(const ActionSpec& spec) {
  auto valid = validate_action_spec(spec);
  if (!valid) return std::unexpected(valid.error());
  if (spec.kind == ActionKind::kContinuous8) return 0;
  return static_cast<int64_t>(spec.rows) * kActionWidth;
}

std::expected<int32_t, SpecError> encode_discrete_action_index(
    const ActionSpec& spec, int64_t action_index) {
  auto valid = validate_action_spec(spec);
  if (!valid) return std::unexpected(valid.error());
  if (spec.kind != ActionKind::kDiscreteLookup) {
    return make_error(SpecErrorCode::kInvalidActionKind, "action.kind",
                      "discrete lookup action spec required");
  }
  if (action_index < 0 || action_index >= spec.rows) {
    return make_error(SpecErrorCode::kActionIndexOutOfRange, "action.index",
                      "action index outside lookup table; no clamping");
  }
  return static_cast<int32_t>(action_index);
}

std::expected<int64_t, SpecError> decode_discrete_action_index(
    const ActionSpec& spec, int32_t table_row) {
  auto valid = validate_action_spec(spec);
  if (!valid) return std::unexpected(valid.error());
  if (spec.kind != ActionKind::kDiscreteLookup) {
    return make_error(SpecErrorCode::kInvalidActionKind, "action.kind",
                      "discrete lookup action spec required");
  }
  if (table_row < 0 || table_row >= spec.rows) {
    return make_error(SpecErrorCode::kActionIndexOutOfRange, "action.row",
                      "table row outside discrete lookup table");
  }
  return static_cast<int64_t>(table_row);
}

std::expected<void, SpecError> decode_action(const ActionSpec& spec,
                                             int64_t action_index,
                                             std::span<const float> table,
                                             float* out) {
  if (out == nullptr) {
    return make_error(SpecErrorCode::kNullOutput, "action.out",
                      "output buffer must not be null");
  }
  auto valid = validate_action_spec(spec);
  if (!valid) return std::unexpected(valid.error());
  const bool continuous = spec.kind == ActionKind::kContinuous8;
  if (continuous && action_index != 0) {
    return make_error(SpecErrorCode::kActionIndexOutOfRange, "action.index",
                      "continuous action decode uses index zero");
  }
  if (!continuous && (action_index < 0 || action_index >= spec.rows)) {
    return make_error(SpecErrorCode::kActionIndexOutOfRange, "action.index",
                      "action index outside lookup table; no clamping");
  }
  const int64_t rows = continuous ? 1 : static_cast<int64_t>(spec.rows);
  const int64_t needed = rows * kActionWidth;
  if (static_cast<int64_t>(table.size()) < needed) {
    return make_error(SpecErrorCode::kActionTableTooSmall, "action.table",
                      "action table has fewer floats than required");
  }
  const size_t base =
      continuous ? 0 : static_cast<size_t>(action_index) * kActionWidth;
  for (int32_t j = 0; j < kActionWidth; ++j) {
    out[j] = table[base + static_cast<size_t>(j)];
  }
  return {};
}

std::expected<void, SpecError> decode_action(const ActionSpec& spec,
                                             int64_t action_index,
                                             const float* table,
                                             int64_t table_floats, float* out) {
  if (table == nullptr || table_floats < 0) {
    return make_error(SpecErrorCode::kActionTableTooSmall, "action.table",
                      "action table pointer or length is invalid");
  }
  return decode_action(
      spec, action_index,
      std::span<const float>(table, static_cast<size_t>(table_floats)), out);
}

std::expected<int64_t, SpecError> output_numel(const OutputSpec& output) {
  return check_output_shape(output, "output");
}

std::expected<int64_t, SpecError> output_bytes(const OutputSpec& output) {
  auto numel = output_numel(output);
  if (!numel) return std::unexpected(numel.error());
  return *numel * static_cast<int64_t>(sizeof(float));
}

std::expected<void, SpecError> validate_obs_spec(const ObsSpec& spec) {
  auto declarations = validate_output_declarations(spec);
  if (!declarations) return declarations;
  ObsValidationState state;
  state.used.assign(spec.outputs.size(), 0);
  state.flat_coverage.resize(spec.outputs.size());
  return validate_obs_sections(spec, state);
}

std::expected<ObsLayoutSummary, SpecError> summarize_obs_spec(
    const ObsSpec& spec) {
  auto valid = validate_obs_spec(spec);
  if (!valid) return std::unexpected(valid.error());
  ObsLayoutSummary summary;
  summary.output_count = static_cast<int64_t>(spec.outputs.size());
  summary.section_count = static_cast<int64_t>(spec.sections.size());
  for (size_t i = 0; i < spec.outputs.size(); ++i) {
    auto numel = check_output_shape(spec.outputs[i], indexed("obs.outputs", i));
    if (!numel) return std::unexpected(numel.error());
    summary.env_numel += *numel;
  }
  summary.env_bytes = summary.env_numel * static_cast<int64_t>(sizeof(float));
  summary.general_history_words = spec.general_history_words;
  for (const ObsSection& section : spec.sections) {
    const auto* history = std::get_if<ActionHistorySection>(&section);
    if (history != nullptr) {
      summary.max_action_lags = std::max(summary.max_action_lags,
                                         static_cast<int64_t>(history->lags));
    }
  }
  summary.prev_action_words_per_player = summary.max_action_lags * kActionWidth;
  summary.history_words_per_player =
      summary.general_history_words + summary.prev_action_words_per_player;
  summary.history_words_total = summary.history_words_per_player * kMaxPlayers;
  return summary;
}

std::array<int32_t, kNumBoostPads> identity_pad_order() noexcept {
  std::array<int32_t, kNumBoostPads> order{};
  for (int32_t k = 0; k < kNumBoostPads; ++k) order[static_cast<size_t>(k)] = k;
  return order;
}

int32_t pad_layout_feature_count(PadTokenLayout layout) noexcept {
  switch (layout) {
    case PadTokenLayout::kCooldownActiveSize:
      return 3;
    case PadTokenLayout::kPositionCooldownActiveSize:
      return 6;
  }
  return 0;
}

std::expected<void, SpecError> validate_reward_spec(const RewardSpec& spec) {
  if (spec.terms.size() > static_cast<size_t>(kMaxRewardTerms)) {
    return make_error(SpecErrorCode::kTooManyRewardTerms, "reward.terms",
                      "too many reward terms");
  }
  for (size_t i = 0; i < spec.terms.size(); ++i) {
    auto term = validate_reward_term(spec.terms[i], indexed("reward.terms", i));
    if (!term) return term;
  }
  return {};
}

std::expected<void, SpecError> validate_reset_spec(const ResetSpec& spec) {
  if (spec.scenarios.size() > static_cast<size_t>(kMaxResetScenarios)) {
    return make_error(SpecErrorCode::kTooManyResetScenarios, "reset.scenarios",
                      "too many reset scenarios");
  }
  for (size_t i = 0; i < spec.scenarios.size(); ++i) {
    const std::string path = indexed("reset.scenarios", i);
    const ResetScenario& scenario = spec.scenarios[i];
    if (scenario.name.empty()) {
      return make_error(SpecErrorCode::kEmptyName, child(path, "name"),
                        "scenario name must not be empty");
    }
    for (size_t j = 0; j < i; ++j) {
      if (spec.scenarios[j].name == scenario.name) {
        return make_error(SpecErrorCode::kDuplicateName, child(path, "name"),
                          "duplicate scenario name");
      }
    }
    if (!valid_reset_kind(scenario.kind)) {
      return make_error(SpecErrorCode::kInvalidResetKind, child(path, "kind"),
                        "unknown reset kind");
    }
    if (!is_finite(scenario.weight)) {
      return make_error(SpecErrorCode::kNonFiniteValue, child(path, "weight"),
                        "reset weight must be finite");
    }
    if (scenario.weight < 0.0f) {
      return make_error(SpecErrorCode::kInvalidResetWeight,
                        child(path, "weight"), "reset weight must be >= 0");
    }
    for (size_t p = 0; p < scenario.params.size(); ++p) {
      if (!is_finite(scenario.params[p])) {
        return make_error(SpecErrorCode::kNonFiniteValue,
                          indexed(child(path, "params"), p),
                          "reset parameter must be finite");
      }
    }
  }
  return {};
}

std::expected<void, SpecError> validate_stepper_spec(const StepperSpec& spec) {
  auto action = validate_action_spec(spec.action);
  if (!action) return action;
  auto obs = validate_obs_spec(spec.obs);
  if (!obs) return obs;
  auto reward = validate_reward_spec(spec.reward);
  if (!reward) return reward;
  auto reset = validate_reset_spec(spec.reset);
  if (!reset) return reset;
  if (spec.ticks_per_step < 1 || spec.ticks_per_step > kMaxTicksPerStep) {
    return make_error(SpecErrorCode::kInvalidTicksPerStep,
                      "stepper.ticks_per_step",
                      "ticks per step must be in [1, 255]");
  }
  if (spec.max_episode_steps < 1) {
    return make_error(SpecErrorCode::kInvalidMaxEpisodeSteps,
                      "stepper.max_episode_steps",
                      "max episode steps must be >= 1");
  }
  if (spec.max_steps_since_touch < 0) {
    return make_error(SpecErrorCode::kInvalidMaxStepsSinceTouch,
                      "stepper.max_steps_since_touch",
                      "max steps since touch must be >= 0");
  }
  return {};
}

std::expected<int64_t, SpecError> history_words_per_player(
    const StepperSpec& spec) {
  auto valid = validate_stepper_spec(spec);
  if (!valid) return std::unexpected(valid.error());
  auto summary = summarize_obs_spec(spec.obs);
  if (!summary) return std::unexpected(summary.error());
  return summary->history_words_per_player;
}

RlRuntimeParams make_default_runtime_params(const StepperSpec& spec) {
  RlRuntimeParams params{};
  const size_t terms =
      std::min(spec.reward.terms.size(), static_cast<size_t>(kMaxRewardTerms));
  for (size_t t = 0; t < terms; ++t) {
    params.reward_weights[t] = spec.reward.terms[t].weight;
    params.reward_params[t] = spec.reward.terms[t].params;
  }
  const size_t scenarios = std::min(spec.reset.scenarios.size(),
                                    static_cast<size_t>(kMaxResetScenarios));
  for (size_t s = 0; s < scenarios; ++s) {
    params.reset_weights[s] = spec.reset.scenarios[s].weight;
    params.reset_params[s] = spec.reset.scenarios[s].params;
  }
  return params;
}

std::expected<void, SpecError> validate_runtime_params(
    const StepperSpec& spec, const RlRuntimeParams& params) {
  auto valid = validate_stepper_spec(spec);
  if (!valid) return valid;
  const size_t terms =
      std::min(spec.reward.terms.size(), static_cast<size_t>(kMaxRewardTerms));
  for (size_t t = 0; t < terms; ++t) {
    if (!is_finite(params.reward_weights[t])) {
      return make_error(SpecErrorCode::kNonFiniteValue,
                        indexed("runtime.reward_weights", t),
                        "runtime reward weight must be finite");
    }
    for (size_t p = 0; p < static_cast<size_t>(kMaxRewardParams); ++p) {
      if (!is_finite(params.reward_params[t][p])) {
        return make_error(SpecErrorCode::kNonFiniteValue,
                          indexed("runtime.reward_params", t),
                          "runtime reward parameter must be finite");
      }
    }
  }
  const size_t scenarios = std::min(spec.reset.scenarios.size(),
                                    static_cast<size_t>(kMaxResetScenarios));
  for (size_t s = 0; s < scenarios; ++s) {
    const float weight = params.reset_weights[s];
    if (!is_finite(weight)) {
      return make_error(SpecErrorCode::kNonFiniteValue,
                        indexed("runtime.reset_weights", s),
                        "runtime reset weight must be finite");
    }
    if (weight < 0.0f) {
      return make_error(SpecErrorCode::kInvalidResetWeight,
                        indexed("runtime.reset_weights", s),
                        "runtime reset weight must be >= 0");
    }
    for (size_t p = 0; p < static_cast<size_t>(kMaxResetParams); ++p) {
      if (!is_finite(params.reset_params[s][p])) {
        return make_error(SpecErrorCode::kNonFiniteValue,
                          indexed("runtime.reset_params", s),
                          "runtime reset parameter must be finite");
      }
    }
  }
  return {};
}

ActionSpec make_continuous_action_spec() noexcept {
  return ActionSpec{ActionKind::kContinuous8, 0};
}

ActionSpec make_discrete_lookup_action_spec(int32_t rows) noexcept {
  return ActionSpec{ActionKind::kDiscreteLookup, rows};
}

OutputDimension make_output_dimension(
    std::initializer_list<int32_t> sizes) noexcept {
  OutputDimension shape;
  shape.rank = static_cast<int32_t>(sizes.size());
  int32_t axis = 0;
  for (int32_t size : sizes) {
    if (axis < kMaxOutputRank) shape.sizes[static_cast<size_t>(axis)] = size;
    ++axis;
  }
  return shape;
}

OutputSpec make_output_spec(std::string name, OutputLayout layout,
                            OutputDimension shape) {
  return OutputSpec{std::move(name), layout, shape};
}

ObsField make_obs_field(ObsSource source, ObsProperty property, int32_t slot,
                        float scale, float bias) noexcept {
  return ObsField{source, property, slot, scale, bias, kObsFieldNone};
}

RewardCondition make_reward_condition(RewardConditionKind kind,
                                      float threshold) noexcept {
  return RewardCondition{kind, threshold};
}

RewardTerm make_reward_term(RewardKind kind, RewardTarget target,
                            float weight) noexcept {
  RewardTerm term;
  term.kind = kind;
  term.target = target;
  term.weight = weight;
  return term;
}

ResetScenario make_reset_scenario(std::string name, ResetKind kind,
                                  float weight) {
  return ResetScenario{std::move(name), kind, weight, {}};
}

namespace {

constexpr float kExamplePosScale = 1.0f / 2300.0f;
constexpr float kExampleAngScale = 1.0f / 5.5f;

std::vector<ObsField> make_example_q_fields() {
  using S = ObsSource;
  using P = ObsProperty;
  std::vector<ObsField> fields;
  fields.reserve(24);
  fields.push_back(make_obs_field(S::kStaticConstant, P::kOne));
  fields.push_back(make_obs_field(S::kEventContext, P::kIsBlue));
  fields.push_back(make_obs_field(S::kEventContext, P::kIsOrange));
  fields.push_back(make_obs_field(S::kStaticConstant, P::kZero));
  fields.push_back(make_obs_field(S::kStaticConstant, P::kZero));
  const ObsProperty spatial[] = {
      P::kPosX,          P::kPosY,     P::kPosZ,          P::kVelX,
      P::kVelY,          P::kVelZ,     P::kBasisForwardX, P::kBasisForwardY,
      P::kBasisForwardZ, P::kBasisUpX, P::kBasisUpY,      P::kBasisUpZ,
      P::kAngVelX,       P::kAngVelY,  P::kAngVelZ,
  };
  const float scales[] = {
      kExamplePosScale,
      kExamplePosScale,
      kExamplePosScale,
      kExamplePosScale,
      kExamplePosScale,
      kExamplePosScale,
      1.0f,
      1.0f,
      1.0f,
      1.0f,
      1.0f,
      1.0f,
      kExampleAngScale,
      kExampleAngScale,
      kExampleAngScale,
  };
  for (size_t k = 0; k < sizeof(scales) / sizeof(scales[0]); ++k) {
    fields.push_back(make_obs_field(S::kSelfCar, spatial[k], 0, scales[k]));
  }
  fields.push_back(make_obs_field(S::kSelfCar, P::kBoost));
  fields.push_back(make_obs_field(S::kSelfCar, P::kDemoed));
  fields.push_back(make_obs_field(S::kSelfCar, P::kOnGround));
  fields.push_back(make_obs_field(S::kSelfCar, P::kHasFlip));
  return fields;
}

std::vector<ObsField> make_example_car_row_fields(ObsSource car,
                                                  bool self_row) {
  using S = ObsSource;
  using P = ObsProperty;
  std::vector<ObsField> fields;
  fields.reserve(24);
  fields.push_back(
      make_obs_field(S::kStaticConstant, self_row ? P::kOne : P::kZero));
  fields.push_back(make_obs_field(S::kEventContext, P::kIsBlue));
  fields.push_back(make_obs_field(S::kEventContext, P::kIsOrange));
  fields.push_back(make_obs_field(S::kStaticConstant, P::kZero));
  fields.push_back(make_obs_field(S::kStaticConstant, P::kZero));
  const ObsProperty spatial[] = {
      P::kPosX,          P::kPosY,     P::kPosZ,          P::kVelX,
      P::kVelY,          P::kVelZ,     P::kBasisForwardX, P::kBasisForwardY,
      P::kBasisForwardZ, P::kBasisUpX, P::kBasisUpY,      P::kBasisUpZ,
      P::kAngVelX,       P::kAngVelY,  P::kAngVelZ,
  };
  const float scales[] = {
      kExamplePosScale,
      kExamplePosScale,
      kExamplePosScale,
      kExamplePosScale,
      kExamplePosScale,
      kExamplePosScale,
      1.0f,
      1.0f,
      1.0f,
      1.0f,
      1.0f,
      1.0f,
      kExampleAngScale,
      kExampleAngScale,
      kExampleAngScale,
  };
  for (size_t k = 0; k < sizeof(scales) / sizeof(scales[0]); ++k) {
    fields.push_back(make_obs_field(car, spatial[k], 0, scales[k]));
  }
  fields.push_back(make_obs_field(car, P::kBoost));
  fields.push_back(make_obs_field(car, P::kDemoed));
  fields.push_back(make_obs_field(car, P::kOnGround));
  fields.push_back(make_obs_field(car, P::kHasFlip));
  return fields;
}

std::vector<ObsField> make_example_ball_row_fields() {
  using S = ObsSource;
  using P = ObsProperty;
  std::vector<ObsField> fields;
  fields.reserve(24);
  const ObsProperty zero_props[] = {
      P::kZero, P::kZero, P::kZero, P::kOne, P::kZero,
  };
  for (ObsProperty property : zero_props) {
    fields.push_back(make_obs_field(S::kStaticConstant, property));
  }
  const ObsProperty ball[] = {
      P::kBallPosX, P::kBallPosY, P::kBallPosZ,
      P::kBallVelX, P::kBallVelY, P::kBallVelZ,
  };
  for (ObsProperty property : ball) {
    fields.push_back(make_obs_field(S::kBall, property, 0, kExamplePosScale));
  }
  for (int32_t k = 0; k < 6; ++k) {
    fields.push_back(make_obs_field(S::kStaticConstant, P::kZero));
  }
  const ObsProperty ang[] = {
      P::kBallAngVelX,
      P::kBallAngVelY,
      P::kBallAngVelZ,
  };
  for (ObsProperty property : ang) {
    fields.push_back(make_obs_field(S::kBall, property, 0, kExampleAngScale));
  }
  for (int32_t k = 0; k < 4; ++k) {
    fields.push_back(make_obs_field(S::kStaticConstant, P::kZero));
  }
  return fields;
}

std::vector<ObsField> make_example_pad_row_fields(int32_t pad_slot) {
  using S = ObsSource;
  using P = ObsProperty;
  std::vector<ObsField> fields;
  fields.reserve(24);
  const ObsProperty prefix[] = {
      P::kZero, P::kZero, P::kZero, P::kZero, P::kOne,
  };
  for (ObsProperty property : prefix) {
    fields.push_back(make_obs_field(S::kStaticConstant, property));
  }
  const ObsProperty pos[] = {P::kPadPosX, P::kPadPosY, P::kPadPosZ};
  for (ObsProperty property : pos) {
    fields.push_back(
        make_obs_field(S::kBoostPad, property, pad_slot, kExamplePosScale));
  }
  for (int32_t k = 0; k < 12; ++k) {
    fields.push_back(make_obs_field(S::kStaticConstant, P::kZero));
  }
  fields.push_back(make_obs_field(S::kBoostPad, P::kPadSize, pad_slot));
  fields.push_back(make_obs_field(S::kBoostPad, P::kPadActive, pad_slot));
  fields.push_back(make_obs_field(S::kStaticConstant, P::kZero));
  fields.push_back(make_obs_field(S::kStaticConstant, P::kZero));
  return fields;
}

EntityTokenSection make_example_kv_section() {
  EntityTokenSection section;
  section.output_id = 1;
  section.token_count = 37;
  section.features_per_token = 24;
  section.scope = PlayerScope::kPerPlayer;
  section.frame = ObsFrame::kYawLocal2D;
  section.team_mirror = false;
  section.tokens.reserve(37);
  section.tokens.push_back(
      EntityTokenRow{TokenEntity::kSelfCar, 0,
                     make_example_car_row_fields(ObsSource::kSelfCar, true)});
  section.tokens.push_back(EntityTokenRow{
      TokenEntity::kOpponentCar, 0,
      make_example_car_row_fields(ObsSource::kOpponentCar, false)});
  section.tokens.push_back(
      EntityTokenRow{TokenEntity::kBall, 0, make_example_ball_row_fields()});
  for (int32_t k = 0; k < kNumBoostPads; ++k) {
    section.tokens.push_back(EntityTokenRow{TokenEntity::kBoostPad, k,
                                            make_example_pad_row_fields(k)});
  }
  return section;
}

std::vector<ObsField> make_shared_car_fields(int32_t slot, int32_t features) {
  using S = ObsSource;
  using P = ObsProperty;
  std::vector<ObsField> fields;
  fields.reserve(static_cast<size_t>(features));
  fields.push_back(make_obs_field(S::kStaticConstant, P::kOne));
  const ObsProperty props[] = {
      P::kPosX,          P::kPosY,          P::kPosZ,
      P::kVelX,          P::kVelY,          P::kVelZ,
      P::kAngVelX,       P::kAngVelY,       P::kAngVelZ,
      P::kBasisForwardX, P::kBasisForwardY, P::kBasisForwardZ,
      P::kBasisRightX,   P::kBasisRightY,   P::kBasisRightZ,
      P::kBasisUpX,      P::kBasisUpY,      P::kBasisUpZ,
      P::kBoost,         P::kDemoed,        P::kIsSupersonic,
      P::kOnGround,      P::kHasJump,       P::kHasFlip,
      P::kHasJumped,     P::kHasFlipped,    P::kHasDoubleJumped,
      P::kIsFlipping,    P::kIsJumping,     P::kWorldContact,
      P::kIsBoosting,    P::kAirTime,       P::kAirTimeSinceJump,
      P::kJumpTime,      P::kFlipTime,      P::kTimeSpentBoosting,
      P::kHandbrake,     P::kRespawnTimer,
  };
  for (ObsProperty property : props) {
    fields.push_back(make_obs_field(S::kCarSlot, property, slot));
  }
  while (fields.size() < static_cast<size_t>(features)) {
    fields.push_back(make_obs_field(S::kStaticConstant, P::kZero));
  }
  fields.resize(static_cast<size_t>(features));
  return fields;
}

EntityTokenSection make_padded_token_section(int32_t output_id, int32_t tokens,
                                             int32_t features) {
  EntityTokenSection section;
  section.output_id = output_id;
  section.token_count = tokens;
  section.features_per_token = features;
  section.scope = PlayerScope::kShared;
  section.frame = ObsFrame::kWorld;
  section.team_mirror = false;
  section.tokens.reserve(static_cast<size_t>(tokens));
  for (int32_t slot = 0; slot < tokens; ++slot) {
    section.tokens.push_back(EntityTokenRow{
        TokenEntity::kCarSlot, slot, make_shared_car_fields(slot, features)});
  }
  return section;
}

std::vector<ObsField> make_example_ball_scalar_fields() {
  using S = ObsSource;
  using P = ObsProperty;
  std::vector<ObsField> fields;
  fields.reserve(13);
  fields.push_back(make_obs_field(S::kStaticConstant, P::kOne));
  const ObsProperty ball[] = {
      P::kBallPosX,    P::kBallPosY,    P::kBallPosZ,
      P::kBallVelX,    P::kBallVelY,    P::kBallVelZ,
      P::kBallAngVelX, P::kBallAngVelY, P::kBallAngVelZ,
  };
  for (ObsProperty property : ball) {
    fields.push_back(make_obs_field(S::kBall, property));
  }
  for (int32_t k = 0; k < 3; ++k) {
    fields.push_back(make_obs_field(S::kStaticConstant, P::kZero));
  }
  return fields;
}

std::vector<ObsField> make_example_game_scalar_fields() {
  using S = ObsSource;
  using P = ObsProperty;
  std::vector<ObsField> fields;
  fields.reserve(7);
  fields.push_back(make_obs_field(S::kEventContext, P::kEpisodeStep));
  fields.push_back(make_obs_field(S::kEventContext, P::kStepsSinceTouch));
  for (int32_t k = 0; k < 5; ++k) {
    fields.push_back(make_obs_field(S::kStaticConstant, P::kZero));
  }
  return fields;
}

}  // namespace

RewardSpec make_dense_shaping_example() {
  RewardSpec spec;
  spec.terms.push_back(
      make_reward_term(RewardKind::kGoalEvent, RewardTarget::kZeroSum, 10.0f));
  RewardTerm velocity = make_reward_term(RewardKind::kBallVelocityToGoal,
                                         RewardTarget::kZeroSum, 0.08f);
  velocity.params[0] = 2300.0f;
  spec.terms.push_back(velocity);
  spec.terms.push_back(
      make_reward_term(RewardKind::kTouchEvent, RewardTarget::kBoth, 0.15f));
  RewardTerm aerial =
      make_reward_term(RewardKind::kTouchEvent, RewardTarget::kBoth, 2.0f);
  aerial.modifier_mask = kRewardModAerial | kRewardModDirection;
  aerial.params = {250.0f, 1400.0f, 1.2f, 0.4f, 0.5f, 2300.0f, 0.0f, 0.0f};
  spec.terms.push_back(aerial);
  RewardTerm backboard =
      make_reward_term(RewardKind::kTouchEvent, RewardTarget::kBoth, 1.5f);
  backboard.modifier_mask = kRewardModAerial | kRewardModBackboard;
  backboard.params = {250.0f,   1400.0f, 1.2f, 0.5f,
                      -3200.0f, 200.0f,  0.0f, 0.0f};
  spec.terms.push_back(backboard);
  RewardTerm pickup =
      make_reward_term(RewardKind::kBoostPickup, RewardTarget::kBoth, 0.15f);
  pickup.params[0] = 100.0f;
  spec.terms.push_back(pickup);
  RewardTerm burn = make_reward_term(RewardKind::kBoostBurnPenalty,
                                     RewardTarget::kBoth, -0.015f);
  burn.params[0] = 2200.0f;
  burn.modifier_mask = kRewardModBoostBurn;
  spec.terms.push_back(burn);
  RewardTerm zone =
      make_reward_term(RewardKind::kZonePosition, RewardTarget::kBoth, 0.004f);
  zone.params[0] = 800.0f;
  zone.modifier_mask = kRewardModOwnHalf | kRewardModGoalSide;
  spec.terms.push_back(zone);
  RewardTerm whiff =
      make_reward_term(RewardKind::kSlowBallWhiff, RewardTarget::kBoth, -0.35f);
  whiff.params = {450.0f, 220.0f, 350.0f, 900.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  whiff.modifier_mask = kRewardModFlipWhiff;
  spec.terms.push_back(whiff);
  return spec;
}

ResetSpec make_curriculum_reset_example() {
  ResetSpec spec;
  spec.scenarios.push_back(
      make_reset_scenario("kickoff", ResetKind::kKickoff, 0.25f));
  ResetScenario aerial =
      make_reset_scenario("aerial", ResetKind::kAerial, 0.25f);
  aerial.params[0] = 0.4f;
  aerial.params[1] = 3750.0f;
  spec.scenarios.push_back(aerial);
  ResetScenario backboard =
      make_reset_scenario("backboard", ResetKind::kBackboard, 0.20f);
  backboard.params[0] = 3600.0f;
  spec.scenarios.push_back(backboard);
  ResetScenario slow =
      make_reset_scenario("slow_ball", ResetKind::kSlowBall, 0.15f);
  slow.params[0] = 320.0f;
  spec.scenarios.push_back(slow);
  ResetScenario corner =
      make_reset_scenario("corner", ResetKind::kCorner, 0.15f);
  corner.params[0] = 0.65f;
  corner.params[1] = 0.35f;
  spec.scenarios.push_back(corner);
  return spec;
}

StepperSpec make_player_token_example_spec() {
  StepperSpec spec;
  spec.action = make_discrete_lookup_action_spec(108);
  spec.obs.outputs.push_back(make_output_spec(
      "query", OutputLayout::kScalarFlat, make_output_dimension({2, 32})));
  spec.obs.outputs.push_back(
      make_output_spec("key_value", OutputLayout::kEntityToken,
                       make_output_dimension({2, 37, 24})));
  spec.obs.outputs.push_back(make_output_spec(
      "token_mask", OutputLayout::kScalarFlat, make_output_dimension({2, 37})));
  ScalarBlockSection query;
  query.output_id = 0;
  query.scope = PlayerScope::kPerPlayer;
  query.team_mirror = true;
  query.frame = ObsFrame::kTeamMirror;
  query.fields = make_example_q_fields();
  spec.obs.sections.emplace_back(std::move(query));
  ActionHistorySection history;
  history.output_id = 0;
  history.start_offset = 24;
  history.lags = 1;
  history.scope = PlayerScope::kPerPlayer;
  history.reset_on_done = true;
  spec.obs.sections.emplace_back(history);
  spec.obs.sections.emplace_back(make_example_kv_section());
  ScalarBlockSection mask;
  mask.output_id = 2;
  mask.scope = PlayerScope::kPerPlayer;
  mask.fields.assign(
      static_cast<size_t>(37),
      make_obs_field(ObsSource::kStaticConstant, ObsProperty::kZero));
  spec.obs.sections.emplace_back(std::move(mask));
  spec.obs.general_history_words = kMaxHistorySlots;
  spec.reward = make_dense_shaping_example();
  spec.reset = make_curriculum_reset_example();
  return spec;
}

StepperSpec make_padded_table_example_spec() {
  StepperSpec spec;
  spec.action = make_continuous_action_spec();
  spec.obs.outputs.push_back(make_output_spec(
      "players", OutputLayout::kEntityToken, make_output_dimension({8, 56})));
  spec.obs.outputs.push_back(make_output_spec(
      "state", OutputLayout::kEntityToken, make_output_dimension({8, 29})));
  spec.obs.outputs.push_back(make_output_spec("ball", OutputLayout::kScalarFlat,
                                              make_output_dimension({13})));
  spec.obs.outputs.push_back(make_output_spec("pads", OutputLayout::kPadToken,
                                              make_output_dimension({34, 3})));
  spec.obs.outputs.push_back(make_output_spec("game", OutputLayout::kScalarFlat,
                                              make_output_dimension({7})));
  spec.obs.sections.emplace_back(make_padded_token_section(0, 8, 56));
  spec.obs.sections.emplace_back(make_padded_token_section(1, 8, 29));
  ScalarBlockSection ball;
  ball.output_id = 2;
  ball.scope = PlayerScope::kShared;
  ball.fields = make_example_ball_scalar_fields();
  spec.obs.sections.emplace_back(std::move(ball));
  PadTokenSection pads;
  pads.output_id = 3;
  pads.pad_order = identity_pad_order();
  pads.feature_count = 3;
  pads.layout = PadTokenLayout::kCooldownActiveSize;
  pads.scope = PlayerScope::kShared;
  spec.obs.sections.emplace_back(pads);
  ScalarBlockSection game;
  game.output_id = 4;
  game.scope = PlayerScope::kShared;
  game.fields = make_example_game_scalar_fields();
  spec.obs.sections.emplace_back(std::move(game));
  return spec;
}

}  // namespace rsc::rl
