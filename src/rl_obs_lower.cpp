#include "rsc/rl_obs_lower.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

#include "rsc/boost_pads.h"

namespace rsc::rl {
namespace {

std::unexpected<SpecError> lower_error(SpecErrorCode code, std::string path,
                                       std::string detail) {
  return std::unexpected<SpecError>(
      SpecError{code, std::move(path), std::move(detail)});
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

bool map_car_property(ObsProperty property,
                      rsc::obs::ObsProperty& out) noexcept {
  const int32_t value = static_cast<int32_t>(property);
  if (value >= static_cast<int32_t>(ObsProperty::kPosX) &&
      value <= static_cast<int32_t>(ObsProperty::kBasisUpZ)) {
    out = static_cast<rsc::obs::ObsProperty>(
        value - static_cast<int32_t>(ObsProperty::kPosX));
    return true;
  }
  switch (property) {
    case ObsProperty::kBoost:
      out = rsc::obs::ObsProperty::kBoost;
      return true;
    case ObsProperty::kOnGround:
      out = rsc::obs::ObsProperty::kOnGround;
      return true;
    case ObsProperty::kDemoed:
      out = rsc::obs::ObsProperty::kDemoed;
      return true;
    case ObsProperty::kHasJump:
      out = rsc::obs::ObsProperty::kHasJump;
      return true;
    case ObsProperty::kHasFlip:
      out = rsc::obs::ObsProperty::kHasFlipOrJump;
      return true;
    case ObsProperty::kIsFlipping:
      out = rsc::obs::ObsProperty::kIsFlipping;
      return true;
    case ObsProperty::kIsJumping:
      out = rsc::obs::ObsProperty::kIsJumping;
      return true;
    case ObsProperty::kIsSupersonic:
      out = rsc::obs::ObsProperty::kIsSupersonic;
      return true;
    case ObsProperty::kHasJumped:
      out = rsc::obs::ObsProperty::kHasJumped;
      return true;
    case ObsProperty::kHasFlipped:
      out = rsc::obs::ObsProperty::kHasFlipped;
      return true;
    case ObsProperty::kHasDoubleJumped:
      out = rsc::obs::ObsProperty::kHasDoubleJumped;
      return true;
    case ObsProperty::kWorldContact:
      out = rsc::obs::ObsProperty::kWorldContact;
      return true;
    case ObsProperty::kAirTime:
      out = rsc::obs::ObsProperty::kAirTime;
      return true;
    case ObsProperty::kAirTimeSinceJump:
      out = rsc::obs::ObsProperty::kAirTimeSinceJump;
      return true;
    case ObsProperty::kJumpTime:
      out = rsc::obs::ObsProperty::kJumpTime;
      return true;
    case ObsProperty::kFlipTime:
      out = rsc::obs::ObsProperty::kFlipTime;
      return true;
    case ObsProperty::kTimeSpentBoosting:
      out = rsc::obs::ObsProperty::kBoostingTime;
      return true;
    case ObsProperty::kIsBoosting:
      out = rsc::obs::ObsProperty::kIsBoosting;
      return true;
    case ObsProperty::kHandbrake:
      out = rsc::obs::ObsProperty::kHandbrakeVal;
      return true;
    case ObsProperty::kRespawnTimer:
      out = rsc::obs::ObsProperty::kDemoRespawnTimer;
      return true;
    default:
      return false;
  }
}

bool map_ball_property(ObsProperty property,
                       rsc::obs::ObsProperty& out) noexcept {
  const int32_t value = static_cast<int32_t>(property);
  if (value < static_cast<int32_t>(ObsProperty::kBallPosX) ||
      value > static_cast<int32_t>(ObsProperty::kBallAngVelZ)) {
    return false;
  }
  out = static_cast<rsc::obs::ObsProperty>(
      value - static_cast<int32_t>(ObsProperty::kBallPosX));
  return true;
}

bool map_pad_property(ObsProperty property,
                      rsc::obs::ObsProperty& out) noexcept {
  switch (property) {
    case ObsProperty::kPadCooldown:
      out = rsc::obs::ObsProperty::kPadCooldown;
      return true;
    case ObsProperty::kPadActive:
      out = rsc::obs::ObsProperty::kPadActive;
      return true;
    case ObsProperty::kPadSize:
      out = rsc::obs::ObsProperty::kPadSize;
      return true;
    case ObsProperty::kPadPosX:
      out = rsc::obs::ObsProperty::kPadX;
      return true;
    case ObsProperty::kPadPosY:
      out = rsc::obs::ObsProperty::kPadY;
      return true;
    case ObsProperty::kPadPosZ:
      out = rsc::obs::ObsProperty::kPadZ;
      return true;
    default:
      return false;
  }
}

struct SectionTransform {
  rsc::obs::ObsFrame frame = rsc::obs::ObsFrame::kWorld;
  rsc::obs::ObsAnchorSpec anchor{};
};

std::expected<SectionTransform, SpecError> make_transform(
    ObsFrame frame, AnchorKind anchor, const std::string& path) {
  SectionTransform transform;
  transform.frame =
      static_cast<rsc::obs::ObsFrame>(static_cast<uint8_t>(frame));
  switch (anchor) {
    case AnchorKind::kBall:
      transform.anchor.kind = rsc::obs::ObsAnchorKind::kBall;
      break;
    case AnchorKind::kBlueGoal:
      transform.anchor.kind = rsc::obs::ObsAnchorKind::kBlueGoal;
      break;
    case AnchorKind::kOrangeGoal:
      transform.anchor.kind = rsc::obs::ObsAnchorKind::kOrangeGoal;
      break;
    case AnchorKind::kSelfCar:
      transform.anchor.kind = rsc::obs::ObsAnchorKind::kSelfCar;
      break;
    case AnchorKind::kOpponentCar:
      transform.anchor.kind = rsc::obs::ObsAnchorKind::kOpponentCar;
      break;
    default:
      return lower_error(SpecErrorCode::kInvalidAnchor,
                         child(path, "anchor"), "unknown anchor kind");
  }
  transform.anchor.pos = {};
  return transform;
}

std::expected<rsc::obs::ObsField, SpecError> lower_field(
    const ObsField& in, const SectionTransform& transform,
    const std::string& path) {
  const uint32_t known_flags =
      static_cast<uint32_t>(kObsFieldMirror) |
      static_cast<uint32_t>(kObsFieldMask);
  if ((in.flags & ~known_flags) != 0u) {
    return lower_error(SpecErrorCode::kInvalidFieldFlag,
                       child(path, "flags"), "unknown field flag bits");
  }
  rsc::obs::ObsField out{};
  out.frame = transform.frame;
  out.anchor = transform.anchor;
  out.scale = in.scale;
  out.bias = in.bias;
  out.flags = 0u;
  if ((in.flags & static_cast<uint32_t>(kObsFieldMirror)) != 0u) {
    out.flags |= rsc::obs::kFieldMirror;
  }
  if ((in.flags & static_cast<uint32_t>(kObsFieldMask)) != 0u) {
    out.flags |= rsc::obs::kFieldMask;
  }
  bool ok = false;
  switch (in.source) {
    case ObsSource::kSelfCar:
      out.source = rsc::obs::ObsSource::kSelfCar;
      ok = map_car_property(in.property, out.property);
      break;
    case ObsSource::kOpponentCar:
      out.source = rsc::obs::ObsSource::kOpponentCar;
      ok = map_car_property(in.property, out.property);
      break;
    case ObsSource::kCarSlot:
      out.source = static_cast<rsc::obs::ObsSource>(
          static_cast<int32_t>(rsc::obs::ObsSource::kCarSlot0) + in.slot);
      ok = map_car_property(in.property, out.property);
      break;
    case ObsSource::kBall:
      out.source = rsc::obs::ObsSource::kBall;
      ok = map_ball_property(in.property, out.property);
      break;
    case ObsSource::kBoostPad:
      out.source = rsc::obs::ObsSource::kPad;
      out.pad_index = in.slot;
      ok = map_pad_property(in.property, out.property);
      break;
    case ObsSource::kEventContext:
      if (in.property == ObsProperty::kEpisodeStep) {
        out.source = rsc::obs::ObsSource::kConstant;
        out.property = rsc::obs::ObsProperty::kEpisodeSteps;
        ok = true;
      } else if (in.property == ObsProperty::kIsBlue) {
        out.source = rsc::obs::ObsSource::kOpponentCar;
        out.property = rsc::obs::ObsProperty::kTeamIndex;
        ok = true;
      } else if (in.property == ObsProperty::kIsOrange) {
        out.source = rsc::obs::ObsSource::kSelfCar;
        out.property = rsc::obs::ObsProperty::kTeamIndex;
        ok = true;
      } else if (in.property == ObsProperty::kStepsSinceTouch) {
        out.source = rsc::obs::ObsSource::kConstant;
        out.property = rsc::obs::ObsProperty::kStepsSinceTouch;
        ok = true;
      }
      break;
    case ObsSource::kPreviousAction:
      out.source = rsc::obs::ObsSource::kPrevAction;
      out.property = rsc::obs::ObsProperty::kPrevAction;
      out.lag = 0;
      out.component = static_cast<int32_t>(in.property) -
                      static_cast<int32_t>(ObsProperty::kPrevAction0);
      ok = out.component >= 0 && out.component < rsc::obs::kObsActionComponents;
      break;
    case ObsSource::kStaticConstant:
      out.source = rsc::obs::ObsSource::kConstant;
      out.property = in.property == ObsProperty::kOne
                         ? rsc::obs::ObsProperty::kOne
                         : rsc::obs::ObsProperty::kZero;
      ok =
          in.property == ObsProperty::kOne || in.property == ObsProperty::kZero;
      break;
  }
  if (!ok) {
    return lower_error(SpecErrorCode::kInvalidObsProperty,
                       child(path, "property"),
                       "observation field is not representable by "
                       "obs descriptors");
  }
  return out;
}

rsc::obs::ObsScope to_scope(PlayerScope scope) noexcept {
  return static_cast<rsc::obs::ObsScope>(static_cast<uint8_t>(scope));
}

std::expected<void, SpecError> lower_scalar(const ScalarBlockSection& section,
                                            size_t index, LoweredObs& lowered) {
  const std::string path = section_path(index);
  auto transform = make_transform(section.frame, section.anchor, path);
  if (!transform) return std::unexpected(transform.error());
  rsc::obs::ScalarBlockSection dst{};
  dst.output_id = section.output_id;
  dst.start = section.start_offset;
  dst.scope = to_scope(section.scope);
  dst.field_count = static_cast<int32_t>(section.fields.size());
  for (size_t j = 0; j < section.fields.size(); ++j) {
    auto field = lower_field(section.fields[j], *transform,
                             indexed(child(path, "fields"), j));
    if (!field) return std::unexpected(field.error());
    dst.fields[j] = *field;
  }
  lowered.scalar_blocks.push_back(dst);
  return {};
}

rsc::obs::ObsField pad_feature(rsc::obs::ObsProperty property) {
  rsc::obs::ObsField field{};
  field.source = rsc::obs::ObsSource::kPad;
  field.property = property;
  field.scale = 1.f;
  field.bias = 0.f;
  return field;
}

std::expected<void, SpecError> lower_pad(const PadTokenSection& section,
                                         size_t index, LoweredObs& lowered) {
  const std::string path = section_path(index);
  rsc::obs::PadTokenSection dst{};
  dst.output_id = section.output_id;
  dst.start = 0;
  dst.scope = to_scope(section.scope);
  dst.stride = section.feature_count;
  for (int32_t i = 0; i < rsc::obs::kObsPads; ++i) {
    dst.pad_order[i] =
        static_cast<uint8_t>(section.pad_order[static_cast<size_t>(i)]);
  }
  if (section.layout == PadTokenLayout::kCooldownActiveSize) {
    dst.fields[0] = pad_feature(rsc::obs::ObsProperty::kPadCooldown);
    dst.fields[1] = pad_feature(rsc::obs::ObsProperty::kPadActive);
    dst.fields[2] = pad_feature(rsc::obs::ObsProperty::kPadSize);
  } else if (section.layout == PadTokenLayout::kPositionCooldownActiveSize) {
    dst.fields[0] = pad_feature(rsc::obs::ObsProperty::kPadX);
    dst.fields[1] = pad_feature(rsc::obs::ObsProperty::kPadY);
    dst.fields[2] = pad_feature(rsc::obs::ObsProperty::kPadZ);
    dst.fields[3] = pad_feature(rsc::obs::ObsProperty::kPadCooldown);
    dst.fields[4] = pad_feature(rsc::obs::ObsProperty::kPadActive);
    dst.fields[5] = pad_feature(rsc::obs::ObsProperty::kPadSize);
  } else {
    return lower_error(SpecErrorCode::kInvalidPadLayout, child(path, "layout"),
                       "unknown pad token layout");
  }
  lowered.pad_tokens.push_back(dst);
  return {};
}

std::expected<void, SpecError> lower_history(
    const ActionHistorySection& section, size_t, LoweredObs& lowered) {
  rsc::obs::ActionHistorySection dst{};
  dst.output_id = section.output_id;
  dst.start = section.start_offset;
  dst.scope = to_scope(section.scope);
  dst.lag_count = section.lags;
  dst.reset_on_done = section.reset_on_done;
  for (int32_t i = 0; i < dst.lag_count; ++i) {
    dst.lag_order[i] = static_cast<uint8_t>(i);
  }
  lowered.action_histories.push_back(dst);
  return {};
}

bool token_row_present(const EntityTokenRow& row) noexcept {
  switch (row.entity) {
    case TokenEntity::kZeroPad:
      return false;
    case TokenEntity::kSelfCar:
    case TokenEntity::kOpponentCar:
    case TokenEntity::kBall:
    case TokenEntity::kBoostPad:
      return true;
    case TokenEntity::kCarSlot:
      return row.slot >= 0 && row.slot < rsc::obs::kObsCars;
  }
  return false;
}

rsc::obs::ObsTokenSlot token_slot_for_row(const EntityTokenRow& row) noexcept {
  switch (row.entity) {
    case TokenEntity::kCarSlot:
      if (row.slot == 0) return rsc::obs::ObsTokenSlot::kCarSlot0;
      if (row.slot == 1) return rsc::obs::ObsTokenSlot::kCarSlot1;
      return rsc::obs::ObsTokenSlot::kZero;
    case TokenEntity::kBall:
      return rsc::obs::ObsTokenSlot::kBall;
    case TokenEntity::kSelfCar:
    case TokenEntity::kOpponentCar:
    case TokenEntity::kBoostPad:
      return rsc::obs::ObsTokenSlot::kCarSlot0;
    case TokenEntity::kZeroPad:
      return rsc::obs::ObsTokenSlot::kZero;
  }
  return rsc::obs::ObsTokenSlot::kZero;
}

bool same_field(const rsc::obs::ObsField& a, const rsc::obs::ObsField& b,
                bool ignore_pad) noexcept {
  if (a.source != b.source || a.property != b.property || a.frame != b.frame ||
      a.scale != b.scale || a.bias != b.bias || a.flags != b.flags ||
      a.lag != b.lag || a.component != b.component ||
      a.anchor.kind != b.anchor.kind || a.anchor.pos.x != b.anchor.pos.x ||
      a.anchor.pos.y != b.anchor.pos.y || a.anchor.pos.z != b.anchor.pos.z) {
    return false;
  }
  return ignore_pad || a.pad_index == b.pad_index;
}

bool same_row_template(const std::vector<rsc::obs::ObsField>& a,
                       const std::vector<rsc::obs::ObsField>& b,
                       bool ignore_pad) noexcept {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!same_field(a[i], b[i], ignore_pad)) return false;
  }
  return true;
}

bool pad_block_start(const EntityTokenSection& section,
                     const std::vector<std::vector<rsc::obs::ObsField>>& rows,
                     int32_t start) {
  if (start < 0 || start + rsc::obs::kObsPads > section.token_count) {
    return false;
  }
  for (int32_t k = 0; k < rsc::obs::kObsPads; ++k) {
    const EntityTokenRow& row = section.tokens[static_cast<size_t>(start + k)];
    if (row.entity != TokenEntity::kBoostPad) return false;
    for (const ObsField& field : row.fields) {
      if (field.source == ObsSource::kBoostPad && field.slot != row.slot) {
        return false;
      }
    }
    if (k > 0 &&
        !same_row_template(rows[static_cast<size_t>(start)],
                           rows[static_cast<size_t>(start + k)], true)) {
      return false;
    }
  }
  return true;
}

void push_pad_block(const EntityTokenSection& section, int32_t start,
                    const std::vector<std::vector<rsc::obs::ObsField>>& rows,
                    LoweredObs& lowered) {
  rsc::obs::PadTokenSection dst{};
  dst.output_id = section.output_id;
  dst.start = start * section.features_per_token;
  dst.scope = to_scope(section.scope);
  dst.stride = section.features_per_token;
  for (int32_t k = 0; k < rsc::obs::kObsPads; ++k) {
    const EntityTokenRow& row = section.tokens[static_cast<size_t>(start + k)];
    dst.pad_order[k] = static_cast<uint8_t>(row.slot);
  }
  for (int32_t f = 0; f < section.features_per_token; ++f) {
    dst.fields[f] = rows[static_cast<size_t>(start)][static_cast<size_t>(f)];
  }
  lowered.pad_tokens.push_back(dst);
}

std::expected<void, SpecError> push_entity_groups(
    const EntityTokenSection& section, const SectionTransform& transform,
    const std::vector<std::vector<rsc::obs::ObsField>>& rows,
    const std::vector<uint8_t>& present, LoweredObs& lowered) {
  int32_t t = 0;
  while (t < section.token_count) {
    if (pad_block_start(section, rows, t)) {
      push_pad_block(section, t, rows, lowered);
      t += rsc::obs::kObsPads;
      continue;
    }
    int32_t end = t;
    std::vector<rsc::obs::ObsField> base;
    bool have_base = false;
    while (end < section.token_count) {
      if (pad_block_start(section, rows, end)) break;
      if (present[static_cast<size_t>(end)] != 0) {
        if (!have_base) {
          base = rows[static_cast<size_t>(end)];
          have_base = true;
        } else if (!same_row_template(base, rows[static_cast<size_t>(end)],
                                      false)) {
          break;
        }
      }
      ++end;
    }
    if (!have_base) base = rows[static_cast<size_t>(t)];
    const int32_t count = end - t;
    rsc::obs::EntityTokenSection dst{};
    dst.output_id = section.output_id;
    dst.start = t * section.features_per_token;
    dst.scope = to_scope(section.scope);
    dst.token_count = count;
    dst.stride = section.features_per_token;
    uint64_t mask = 0;
    for (int32_t i = 0; i < count; ++i) {
      const int32_t global = t + i;
      if (present[static_cast<size_t>(global)] != 0) {
        mask |= (uint64_t{1} << i);
        dst.token_slots[i] =
            token_slot_for_row(section.tokens[static_cast<size_t>(global)]);
      } else {
        dst.token_slots[i] = rsc::obs::ObsTokenSlot::kZero;
      }
    }
    dst.presence_mask = mask;
    for (int32_t f = 0; f < section.features_per_token; ++f) {
      dst.fields[f] = base[static_cast<size_t>(f)];
    }
    lowered.entity_tokens.push_back(dst);
    t = end;
  }
  return {};
}

std::expected<void, SpecError> lower_entity(const EntityTokenSection& section,
                                            size_t index, LoweredObs& lowered) {
  const std::string path = section_path(index);
  auto transform = make_transform(section.frame, section.anchor, path);
  if (!transform) return std::unexpected(transform.error());
  const int32_t tokens = section.token_count;
  const int32_t features = section.features_per_token;
  std::vector<std::vector<rsc::obs::ObsField>> rows(
      static_cast<size_t>(tokens));
  std::vector<uint8_t> present(static_cast<size_t>(tokens), 0);
  for (int32_t t = 0; t < tokens; ++t) {
    const EntityTokenRow& row = section.tokens[static_cast<size_t>(t)];
    present[static_cast<size_t>(t)] = token_row_present(row) ? 1 : 0;
    rows[static_cast<size_t>(t)].resize(static_cast<size_t>(features));
    const std::string row_path =
        indexed(child(path, "tokens"), static_cast<size_t>(t));
    for (int32_t f = 0; f < features; ++f) {
      auto field = lower_field(
          row.fields[static_cast<size_t>(f)], *transform,
          indexed(child(row_path, "fields"), static_cast<size_t>(f)));
      if (!field) return std::unexpected(field.error());
      rows[static_cast<size_t>(t)][static_cast<size_t>(f)] = *field;
    }
  }
  return push_entity_groups(section, *transform, rows, present, lowered);
}

std::expected<void, SpecError> check_descriptor_limits(
    const LoweredObs& lowered) {
  const size_t limit = static_cast<size_t>(rsc::obs::kObsMaxSections);
  if (lowered.scalar_blocks.size() > limit ||
      lowered.entity_tokens.size() > limit ||
      lowered.pad_tokens.size() > limit ||
      lowered.action_histories.size() > limit) {
    return lower_error(SpecErrorCode::kTooManySections, "obs.sections",
                       "lowering exceeds 16 observation sections of one kind");
  }
  return {};
}

std::expected<void, SpecError> check_descriptor_ranges(
    const LoweredObs& lowered) {
  for (const rsc::obs::ScalarBlockSection& section : lowered.scalar_blocks) {
    if (section.output_id < 0 ||
        static_cast<size_t>(section.output_id) >= lowered.outputs.size()) {
      return lower_error(SpecErrorCode::kInvalidOutputId, "obs.sections",
                         "scalar section references an invalid output");
    }
    const int64_t width =
        lowered.outputs[static_cast<size_t>(section.output_id)]
            .per_player_elements;
    const int64_t start = section.start;
    const int64_t count = section.field_count;
    if (count < 0 || count > rsc::obs::kObsMaxScalarFields || start < 0 ||
        start + count > width) {
      return lower_error(SpecErrorCode::kFieldRangeOutOfBounds, "obs.sections",
                         "lowered scalar section exceeds output width");
    }
  }
  for (const rsc::obs::EntityTokenSection& section : lowered.entity_tokens) {
    if (section.output_id < 0 ||
        static_cast<size_t>(section.output_id) >= lowered.outputs.size()) {
      return lower_error(SpecErrorCode::kInvalidOutputId, "obs.sections",
                         "token section references an invalid output");
    }
    const int64_t width =
        lowered.outputs[static_cast<size_t>(section.output_id)]
            .per_player_elements;
    const int64_t tokens = section.token_count;
    const int64_t stride = section.stride;
    if (tokens < 0 || tokens > rsc::obs::kObsMaxEntityTokens || stride < 0 ||
        stride > rsc::obs::kObsMaxTokenFeatures || section.start < 0 ||
        section.start + tokens * stride > width) {
      return lower_error(SpecErrorCode::kFieldRangeOutOfBounds, "obs.sections",
                         "lowered token section exceeds output width");
    }
  }
  for (const rsc::obs::PadTokenSection& section : lowered.pad_tokens) {
    if (section.output_id < 0 ||
        static_cast<size_t>(section.output_id) >= lowered.outputs.size()) {
      return lower_error(SpecErrorCode::kInvalidOutputId, "obs.sections",
                         "pad section references an invalid output");
    }
    const int64_t width =
        lowered.outputs[static_cast<size_t>(section.output_id)]
            .per_player_elements;
    const int64_t stride = section.stride;
    if (stride < 0 || stride > rsc::obs::kObsMaxTokenFeatures ||
        section.start < 0 ||
        section.start + static_cast<int64_t>(rsc::obs::kObsPads) * stride >
            width) {
      return lower_error(SpecErrorCode::kFieldRangeOutOfBounds, "obs.sections",
                         "lowered pad section exceeds output width");
    }
  }
  for (const rsc::obs::ActionHistorySection& section :
       lowered.action_histories) {
    if (section.output_id < 0 ||
        static_cast<size_t>(section.output_id) >= lowered.outputs.size()) {
      return lower_error(SpecErrorCode::kInvalidOutputId, "obs.sections",
                         "history section references an invalid output");
    }
    const int64_t width =
        lowered.outputs[static_cast<size_t>(section.output_id)]
            .per_player_elements;
    const int64_t count = section.lag_count;
    if (count < 0 || count > rsc::obs::kObsMaxActionLags || section.start < 0 ||
        section.start + count * rsc::obs::kObsActionComponents > width) {
      return lower_error(SpecErrorCode::kFieldRangeOutOfBounds, "obs.sections",
                         "lowered history section exceeds output width");
    }
  }
  return {};
}

int32_t output_scope_players(const OutputSpec& output) noexcept {
  switch (output.layout) {
    case OutputLayout::kActionHistory:
      return 2;
    case OutputLayout::kScalarFlat:
      return output.shape.rank == 1 ? 1 : 2;
    case OutputLayout::kEntityToken:
      return output.shape.rank == 2 ? 1 : 2;
    case OutputLayout::kPadToken:
      return output.shape.rank == 2 ? 1 : 2;
  }
  return 1;
}

std::expected<void, SpecError> build_outputs(const ObsSpec& spec,
                                             LoweredObs& lowered) {
  for (size_t i = 0; i < spec.outputs.size(); ++i) {
    const OutputSpec& output = spec.outputs[i];
    auto numel = output_numel(output);
    if (!numel) return std::unexpected(numel.error());
    LoweredObsOutput dst{};
    dst.output_id = static_cast<int32_t>(i);
    dst.layout = output.layout;
    dst.rank = output.shape.rank;
    for (int32_t a = 0; a < kMaxOutputRank; ++a) {
      dst.sizes[a] = output.shape.sizes[static_cast<size_t>(a)];
    }
    dst.scope_players = output_scope_players(output);
    dst.per_player_elements = *numel / dst.scope_players;
    dst.env_elements = *numel;
    lowered.outputs.push_back(dst);
    lowered.output_names.push_back(output.name);
    lowered.env_numel += *numel;
  }
  lowered.general_history_words = spec.general_history_words;
  return {};
}

uint32_t host_car_flags(const car::State& state) noexcept {
  uint32_t flags = 0;
  if (state.is_on_ground) flags |= rsc::obs::kCarFlagOnGround;
  if (state.is_demoed) flags |= rsc::obs::kCarFlagDemoed;
  if (state.has_jumped) flags |= rsc::obs::kCarFlagHasJumped;
  if (state.has_double_jumped()) flags |= rsc::obs::kCarFlagHasDoubleJumped;
  if (state.has_flipped) flags |= rsc::obs::kCarFlagHasFlipped;
  if (state.is_flipping) flags |= rsc::obs::kCarFlagIsFlipping;
  if (state.is_jumping) flags |= rsc::obs::kCarFlagIsJumping;
  if (state.is_supersonic) flags |= rsc::obs::kCarFlagIsSupersonic;
  if (state.is_boosting()) flags |= rsc::obs::kCarFlagIsBoosting;
  if (state.world_contact) flags |= rsc::obs::kCarFlagWorldContact;
  return flags;
}

uint32_t soa_car_flags(const env::Arena1v1SoaView& view, int32_t car) noexcept {
  uint32_t flags = 0;
  if (view.car_is_on_ground(car)) flags |= rsc::obs::kCarFlagOnGround;
  if (view.car_is_demoed(car)) flags |= rsc::obs::kCarFlagDemoed;
  if (view.car_has_jumped(car)) flags |= rsc::obs::kCarFlagHasJumped;
  if (view.car_has_double_jumped(car)) {
    flags |= rsc::obs::kCarFlagHasDoubleJumped;
  }
  if (view.car_has_flipped(car)) flags |= rsc::obs::kCarFlagHasFlipped;
  if (view.car_is_flipping(car)) flags |= rsc::obs::kCarFlagIsFlipping;
  if (view.car_is_jumping(car)) flags |= rsc::obs::kCarFlagIsJumping;
  if (view.car_is_supersonic(car)) flags |= rsc::obs::kCarFlagIsSupersonic;
  if (view.car_is_boosting(car)) flags |= rsc::obs::kCarFlagIsBoosting;
  if (view.car_world_contact(car)) flags |= rsc::obs::kCarFlagWorldContact;
  return flags;
}

void assign_car(obs::ObsCar& out, Vec3 pos_bt, Vec3 vel_bt, Vec3 ang_vel,
                const car::Mat3& basis, float boost, uint32_t flags,
                Vec3 flip_rel_torque, float jump_time, float flip_time,
                float air_time, float air_time_since_jump, float boosting_time,
                float time_since_boosted, float supersonic_time,
                float handbrake_val, float demo_respawn_timer) {
  out.pos = pos_bt * kBtToUu;
  out.vel = vel_bt * kBtToUu;
  out.ang_vel = ang_vel;
  out.basis = basis;
  out.boost = boost;
  out.flags = flags;
  out.flip_rel_torque = flip_rel_torque;
  out.jump_time = jump_time;
  out.flip_time = flip_time;
  out.air_time = air_time;
  out.air_time_since_jump = air_time_since_jump;
  out.boosting_time = boosting_time;
  out.time_since_boosted = time_since_boosted;
  out.supersonic_time = supersonic_time;
  out.handbrake_val = handbrake_val;
  out.demo_respawn_timer = demo_respawn_timer;
}

void fill_host_car(obs::ObsCar& out, const car::State& state) {
  assign_car(out, state.pos, state.vel, state.ang_vel, state.basis, state.boost,
             host_car_flags(state), state.flip_rel_torque, state.jump_time,
             state.flip_time, state.air_time, state.air_time_since_jump,
             state.boosting_time, state.time_since_boosted,
             state.supersonic_time, state.handbrake_val,
             state.demo_respawn_timer);
}

void fill_soa_car(obs::ObsCar& out, const env::Arena1v1SoaView& view,
                  int32_t car) {
  assign_car(out, view.car_pos(car), view.car_vel(car), view.car_ang_vel(car),
             view.car_basis(car), view.car_boost(car), soa_car_flags(view, car),
             view.car_flip_rel_torque(car), view.car_jump_time(car),
             view.car_flip_time(car), view.car_air_time(car),
             view.car_air_time_since_jump(car), view.car_boosting_time(car),
             view.car_time_since_boosted(car), view.car_supersonic_time(car),
             view.car_handbrake_val(car), view.car_demo_respawn_timer(car));
}

void fill_obs_pad(obs::ObsPad& pad, int32_t index,
                  const pads::PadLayout& layout, float cooldown) {
  pad.pos = layout.pos_uu[static_cast<size_t>(index)];
  pad.size = pads::is_big(index) ? 1.0f : 0.12f;
  pad.cooldown = cooldown;
  uint32_t flags = 0;
  if (cooldown == 0.f) flags |= rsc::obs::kPadFlagActive;
  if (pads::is_big(index)) flags |= rsc::obs::kPadFlagBig;
  pad.flags = flags;
}

void fill_prev_actions(obs::ObsSnapshot& out, const env::RlStateSoa* state,
                       int32_t arena) {
  if (state == nullptr || state->words == nullptr || arena < 0 ||
      arena >= state->capacity) {
    return;
  }
  const env::RlStateSoaView view = env::rl_state_view(*state, arena);
  for (int32_t p = 0; p < rsc::obs::kObsCars; ++p) {
    for (int32_t lag = 0; lag < rsc::obs::kObsMaxActionLags; ++lag) {
      for (int32_t c = 0; c < rsc::obs::kObsActionComponents; ++c) {
        out.prev_actions[p][lag][c] = view.prev_action(p, lag, c);
      }
    }
  }
}

constexpr float kNextoPadLocs[34][3] = {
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

std::array<int32_t, 34> nexto_pad_order() {
  const pads::PadLayout layout = pads::make_pad_layout();
  std::array<int32_t, 34> order{};
  for (int32_t k = 0; k < 34; ++k) {
    float best_d = 1e30f;
    int32_t best_j = 0;
    for (int32_t j = 0; j < 34; ++j) {
      const float dx =
          layout.pos_uu[static_cast<size_t>(j)].x - kNextoPadLocs[k][0];
      const float dy =
          layout.pos_uu[static_cast<size_t>(j)].y - kNextoPadLocs[k][1];
      const float d = dx * dx + dy * dy;
      if (d < best_d) {
        best_d = d;
        best_j = j;
      }
    }
    order[static_cast<size_t>(k)] = best_j;
  }
  return order;
}

std::vector<ObsField> raw_car_fields(ObsSource source) {
  using P = ObsProperty;
  const P props[19] = {
      P::kPosX,          P::kPosY,     P::kPosZ,          P::kVelX,
      P::kVelY,          P::kVelZ,     P::kBasisForwardX, P::kBasisForwardY,
      P::kBasisForwardZ, P::kBasisUpX, P::kBasisUpY,      P::kBasisUpZ,
      P::kAngVelX,       P::kAngVelY,  P::kAngVelZ,       P::kBoost,
      P::kDemoed,        P::kOnGround, P::kHasFlip};
  std::vector<ObsField> fields;
  fields.reserve(19);
  for (P prop : props) fields.push_back(make_obs_field(source, prop));
  return fields;
}

std::vector<ObsField> nexto_car_fields(int32_t slot, bool self_blue,
                                       bool opponent_orange) {
  using S = ObsSource;
  using P = ObsProperty;
  using F = rsc::rl::ObsFrame;
  std::vector<ObsField> fields(24,
                               make_obs_field(S::kStaticConstant, P::kZero));
  const S car = S::kCarSlot;
  fields[0] =
      make_obs_field(S::kEventContext, self_blue ? P::kIsBlue : P::kIsOrange);
  fields[1] = fields[0];
  fields[2] = make_obs_field(S::kEventContext,
                             opponent_orange ? P::kIsBlue : P::kIsOrange);
  const float inv_pos = 1.f / 2300.f;
  const float inv_ang = 1.f / 5.5f;
  const P pos[6] = {P::kPosX, P::kPosY, P::kPosZ, P::kVelX, P::kVelY, P::kVelZ};
  for (int32_t i = 0; i < 6; ++i) {
    fields[static_cast<size_t>(5 + i)] =
        make_obs_field(car, pos[i], slot, inv_pos);
  }
  const P fwd[3] = {P::kBasisForwardX, P::kBasisForwardY, P::kBasisForwardZ};
  for (int32_t i = 0; i < 3; ++i) {
    fields[static_cast<size_t>(11 + i)] = make_obs_field(car, fwd[i], slot);
  }
  const P up[3] = {P::kBasisUpX, P::kBasisUpY, P::kBasisUpZ};
  for (int32_t i = 0; i < 3; ++i) {
    fields[static_cast<size_t>(14 + i)] = make_obs_field(car, up[i], slot);
  }
  const P ang[3] = {P::kAngVelX, P::kAngVelY, P::kAngVelZ};
  for (int32_t i = 0; i < 3; ++i) {
    fields[static_cast<size_t>(17 + i)] =
        make_obs_field(car, ang[i], slot, inv_ang);
  }
  fields[20] = make_obs_field(car, P::kBoost, slot, 1.f / 100.f);
  fields[21] = make_obs_field(car, P::kDemoed, slot);
  fields[22] = make_obs_field(car, P::kOnGround, slot);
  fields[23] = make_obs_field(car, P::kHasFlip, slot);
  return fields;
}

std::vector<ObsField> nexto_ball_fields() {
  using S = ObsSource;
  using P = ObsProperty;
  std::vector<ObsField> fields(24,
                               make_obs_field(S::kStaticConstant, P::kZero));
  fields[3] = make_obs_field(S::kStaticConstant, P::kOne);
  const float inv_pos = 1.f / 2300.f;
  const float inv_ang = 1.f / 5.5f;
  const P pos[6] = {P::kBallPosX, P::kBallPosY, P::kBallPosZ,
                    P::kBallVelX, P::kBallVelY, P::kBallVelZ};
  for (int32_t i = 0; i < 6; ++i) {
    fields[static_cast<size_t>(5 + i)] =
        make_obs_field(S::kBall, pos[i], 0, inv_pos);
  }
  const P ang[3] = {P::kBallAngVelX, P::kBallAngVelY, P::kBallAngVelZ};
  for (int32_t i = 0; i < 3; ++i) {
    fields[static_cast<size_t>(17 + i)] =
        make_obs_field(S::kBall, ang[i], 0, inv_ang);
  }
  return fields;
}

std::vector<ObsField> nexto_pad_fields(int32_t physical_pad) {
  using S = ObsSource;
  using P = ObsProperty;
  std::vector<ObsField> fields(24,
                               make_obs_field(S::kStaticConstant, P::kZero));
  fields[4] = make_obs_field(S::kStaticConstant, P::kOne);
  const float inv_pos = 1.f / 2300.f;
  fields[5] = make_obs_field(S::kBoostPad, P::kPadPosX, physical_pad, inv_pos);
  fields[6] = make_obs_field(S::kBoostPad, P::kPadPosY, physical_pad, inv_pos);
  fields[7] = make_obs_field(S::kBoostPad, P::kPadPosZ, physical_pad, inv_pos);
  fields[20] = make_obs_field(S::kBoostPad, P::kPadSize, physical_pad);
  fields[21] = make_obs_field(S::kBoostPad, P::kPadActive, physical_pad);
  return fields;
}

std::vector<ObsField> nexto_q_fields() {
  using S = ObsSource;
  using P = ObsProperty;
  std::vector<ObsField> fields(24,
                               make_obs_field(S::kStaticConstant, P::kZero));
  fields[0] = make_obs_field(S::kStaticConstant, P::kOne);
  fields[1] = make_obs_field(S::kStaticConstant, P::kOne);
  const float inv_pos = 1.f / 2300.f;
  const float inv_ang = 1.f / 5.5f;
  const P pos[6] = {P::kPosX, P::kPosY, P::kPosZ, P::kVelX, P::kVelY, P::kVelZ};
  for (int32_t i = 0; i < 6; ++i) {
    fields[static_cast<size_t>(5 + i)] =
        make_obs_field(S::kSelfCar, pos[i], 0, inv_pos);
  }
  const P fwd[3] = {P::kBasisForwardX, P::kBasisForwardY, P::kBasisForwardZ};
  for (int32_t i = 0; i < 3; ++i) {
    fields[static_cast<size_t>(11 + i)] = make_obs_field(S::kSelfCar, fwd[i]);
  }
  const P up[3] = {P::kBasisUpX, P::kBasisUpY, P::kBasisUpZ};
  for (int32_t i = 0; i < 3; ++i) {
    fields[static_cast<size_t>(14 + i)] = make_obs_field(S::kSelfCar, up[i]);
  }
  const P ang[3] = {P::kAngVelX, P::kAngVelY, P::kAngVelZ};
  for (int32_t i = 0; i < 3; ++i) {
    fields[static_cast<size_t>(17 + i)] =
        make_obs_field(S::kSelfCar, ang[i], 0, inv_ang);
  }
  fields[20] = make_obs_field(S::kSelfCar, P::kBoost, 0, 1.f / 100.f);
  fields[21] = make_obs_field(S::kSelfCar, P::kDemoed);
  fields[22] = make_obs_field(S::kSelfCar, P::kOnGround);
  fields[23] = make_obs_field(S::kSelfCar, P::kHasFlip);
  return fields;
}

EntityTokenSection nexto_kv_section() {
  EntityTokenSection section;
  section.output_id = 1;
  section.token_count = 37;
  section.features_per_token = 24;
  section.scope = PlayerScope::kPerPlayer;
  section.team_mirror = false;
  section.frame = ObsFrame::kYawLocal2D;
  section.anchor = AnchorKind::kBall;
  section.tokens.reserve(37);
  section.tokens.push_back(EntityTokenRow{TokenEntity::kCarSlot, 0,
                                          nexto_car_fields(0, true, false)});
  section.tokens.push_back(EntityTokenRow{TokenEntity::kCarSlot, 1,
                                          nexto_car_fields(1, false, true)});
  section.tokens.push_back(
      EntityTokenRow{TokenEntity::kBall, 0, nexto_ball_fields()});
  const std::array<int32_t, 34> order = nexto_pad_order();
  for (int32_t k = 0; k < 34; ++k) {
    const int32_t physical = order[static_cast<size_t>(k)];
    section.tokens.push_back(EntityTokenRow{TokenEntity::kBoostPad, physical,
                                            nexto_pad_fields(physical)});
  }
  return section;
}

std::vector<ObsField> nexto_packed_pad_fields() {
  constexpr int32_t kPadFeatureIndices[5] = {5, 6, 7, 20, 21};
  std::vector<ObsField> fields;
  fields.reserve(static_cast<size_t>(kNumBoostPads) *
                 (sizeof(kPadFeatureIndices) / sizeof(kPadFeatureIndices[0])));
  for (int32_t physical : nexto_pad_order()) {
    const std::vector<ObsField> pad = nexto_pad_fields(physical);
    for (int32_t index : kPadFeatureIndices) {
      fields.push_back(pad[static_cast<size_t>(index)]);
    }
  }
  return fields;
}

ScalarBlockSection nexto_packed_scalar_section(int32_t start_offset,
                                               std::vector<ObsField> fields) {
  ScalarBlockSection section;
  section.output_id = 1;
  section.start_offset = start_offset;
  section.scope = PlayerScope::kPerPlayer;
  section.team_mirror = false;
  section.frame = ObsFrame::kYawLocal2D;
  section.anchor = AnchorKind::kBall;
  section.fields = std::move(fields);
  return section;
}

void append_fields(std::vector<ObsField>& dst,
                   const std::vector<ObsField>& src) {
  dst.insert(dst.end(), src.begin(), src.end());
}

}

rsc::obs::ObsSectionList LoweredObs::view() const {
  rsc::obs::ObsSectionList list{};
  if (!scalar_blocks.empty()) {
    list.scalar_blocks = scalar_blocks.data();
    list.scalar_block_count = static_cast<int32_t>(scalar_blocks.size());
  }
  if (!entity_tokens.empty()) {
    list.entity_tokens = entity_tokens.data();
    list.entity_token_count = static_cast<int32_t>(entity_tokens.size());
  }
  if (!pad_tokens.empty()) {
    list.pad_tokens = pad_tokens.data();
    list.pad_token_count = static_cast<int32_t>(pad_tokens.size());
  }
  if (!action_histories.empty()) {
    list.action_histories = action_histories.data();
    list.action_history_count = static_cast<int32_t>(action_histories.size());
  }
  return list;
}

const std::vector<LoweredObsOutput>& LoweredObs::output_descriptors() const {
  return outputs;
}

int64_t LoweredObs::total_arena_floats(int64_t arena_count) const {
  if (arena_count <= 0 || env_numel <= 0) return 0;
  return env_numel * arena_count;
}

std::expected<LoweredObs, SpecError> lower_obs_spec(const ObsSpec& spec) {
  auto valid = validate_obs_spec(spec);
  if (!valid) return std::unexpected(valid.error());
  LoweredObs lowered;
  lowered.scalar_blocks.reserve(spec.sections.size());
  lowered.entity_tokens.reserve(spec.sections.size());
  lowered.pad_tokens.reserve(spec.sections.size());
  lowered.action_histories.reserve(spec.sections.size());
  for (size_t i = 0; i < spec.sections.size(); ++i) {
    auto result = std::visit(
        [&](const auto& section) -> std::expected<void, SpecError> {
          using T = std::decay_t<decltype(section)>;
          if constexpr (std::is_same_v<T, ScalarBlockSection>) {
            return lower_scalar(section, i, lowered);
          } else if constexpr (std::is_same_v<T, EntityTokenSection>) {
            return lower_entity(section, i, lowered);
          } else if constexpr (std::is_same_v<T, PadTokenSection>) {
            return lower_pad(section, i, lowered);
          } else {
            return lower_history(section, i, lowered);
          }
        },
        spec.sections[i]);
    if (!result) return std::unexpected(result.error());
  }
  auto outputs = build_outputs(spec, lowered);
  if (!outputs) return std::unexpected(outputs.error());
  auto ranges = check_descriptor_ranges(lowered);
  if (!ranges) return std::unexpected(ranges.error());
  auto limits = check_descriptor_limits(lowered);
  if (!limits) return std::unexpected(limits.error());
  return lowered;
}

void make_obs_output_views(const LoweredObs& obs, float* base,
                           int64_t arena_count,
                           rsc::obs::ObsOutputView* out_views,
                           int64_t* output_env_offsets) {
  const int64_t count = static_cast<int64_t>(obs.outputs.size());
  int64_t offset = 0;
  for (int64_t o = 0; o < count; ++o) {
    const LoweredObsOutput& descriptor = obs.outputs[static_cast<size_t>(o)];
    if (output_env_offsets != nullptr) {
      output_env_offsets[static_cast<size_t>(o)] = offset;
    }
    if (out_views != nullptr) {
      for (int64_t arena = 0; arena < arena_count; ++arena) {
        rsc::obs::ObsOutputView& view = out_views[arena * count + o];
        view.data = base != nullptr
                        ? base + offset + arena * descriptor.env_elements
                        : nullptr;
        view.width = static_cast<int32_t>(descriptor.per_player_elements);
        view.player_stride =
            descriptor.scope_players == 2
                ? static_cast<int32_t>(descriptor.per_player_elements)
                : 0;
      }
    }
    if (arena_count > 0) offset += arena_count * descriptor.env_elements;
  }
}

void fill_obs_snapshot(const env::Arena1v1& a, const env::RlStateSoa* state,
                       int32_t arena, int32_t episode_steps,
                       int32_t total_steps, rsc::obs::ObsSnapshot& out) {
  out = rsc::obs::ObsSnapshot{};
  out.ball.pos = a.ball.pos * kBtToUu;
  out.ball.vel = a.ball.vel * kBtToUu;
  out.ball.ang_vel = a.ball.ang_vel;
  for (int32_t k = 0; k < rsc::obs::kObsCars; ++k) {
    fill_host_car(out.cars[k], a.cars[k]);
  }
  const pads::PadLayout layout = pads::make_pad_layout();
  for (int32_t i = 0; i < rsc::obs::kObsPads; ++i) {
    fill_obs_pad(out.pads[i], i, layout, a.pads.cooldown[i]);
  }
  fill_prev_actions(out, state, arena);
  out.episode_steps = episode_steps;
  out.total_steps = total_steps;
  if (state != nullptr && state->words != nullptr && arena >= 0 &&
      arena < state->capacity) {
    out.steps_since_touch =
        env::rl_state_view(*state, arena).steps_since_touch();
  }
}

void fill_obs_snapshot_soa(const env::Arena1v1Soa& soa,
                           const env::RlStateSoa* state, int32_t arena,
                           int32_t episode_steps, int32_t total_steps,
                           rsc::obs::ObsSnapshot& out) {
  out = rsc::obs::ObsSnapshot{};
  const env::Arena1v1SoaView view = env::arena1v1_view(soa, arena);
  out.ball.pos = view.ball_pos() * kBtToUu;
  out.ball.vel = view.ball_vel() * kBtToUu;
  out.ball.ang_vel = view.ball_ang_vel();
  for (int32_t k = 0; k < rsc::obs::kObsCars; ++k) {
    fill_soa_car(out.cars[k], view, k);
  }
  const pads::PadLayout layout = pads::make_pad_layout();
  for (int32_t i = 0; i < rsc::obs::kObsPads; ++i) {
    fill_obs_pad(out.pads[i], i, layout, view.pad_cooldown(i));
  }
  fill_prev_actions(out, state, arena);
  out.episode_steps = episode_steps;
  out.total_steps = total_steps;
  if (state != nullptr && state->words != nullptr && arena >= 0 &&
      arena < state->capacity) {
    out.steps_since_touch =
        env::rl_state_view(*state, arena).steps_since_touch();
  }
}

ObsSpec make_raw_flat_obs_spec() {
  ObsSpec spec;
  spec.outputs.push_back(make_output_spec("raw_flat", OutputLayout::kScalarFlat,
                                          make_output_dimension({2, 81})));
  ScalarBlockSection section;
  section.output_id = 0;
  section.start_offset = 0;
  section.scope = PlayerScope::kPerPlayer;
  section.frame = ObsFrame::kWorld;
  section.anchor = AnchorKind::kBall;
  using S = ObsSource;
  using P = ObsProperty;
  const P ball[9] = {P::kBallPosX,    P::kBallPosY,    P::kBallPosZ,
                     P::kBallVelX,    P::kBallVelY,    P::kBallVelZ,
                     P::kBallAngVelX, P::kBallAngVelY, P::kBallAngVelZ};
  for (P prop : ball) {
    section.fields.push_back(make_obs_field(S::kBall, prop));
  }
  for (ObsField field : raw_car_fields(S::kSelfCar)) {
    section.fields.push_back(std::move(field));
  }
  for (ObsField field : raw_car_fields(S::kOpponentCar)) {
    section.fields.push_back(std::move(field));
  }
  for (int32_t k = 0; k < kNumBoostPads; ++k) {
    section.fields.push_back(make_obs_field(S::kBoostPad, P::kPadCooldown, k));
  }
  spec.sections.emplace_back(std::move(section));
  return spec;
}

ObsSpec make_nexto_obs_spec() {
  ObsSpec spec;
  spec.outputs.push_back(make_output_spec("q", OutputLayout::kScalarFlat,
                                          make_output_dimension({2, 32})));
  spec.outputs.push_back(make_output_spec("kv", OutputLayout::kEntityToken,
                                          make_output_dimension({2, 37, 24})));
  ScalarBlockSection section;
  section.output_id = 0;
  section.start_offset = 0;
  section.scope = PlayerScope::kPerPlayer;
  section.team_mirror = true;
  section.frame = ObsFrame::kTeamMirror;
  section.anchor = AnchorKind::kBall;
  section.fields = nexto_q_fields();
  spec.sections.emplace_back(std::move(section));
  ActionHistorySection history;
  history.output_id = 0;
  history.start_offset = 24;
  history.lags = 1;
  history.action_width = kActionWidth;
  history.scope = PlayerScope::kPerPlayer;
  history.reset_on_done = true;
  spec.sections.emplace_back(std::move(history));
  spec.sections.emplace_back(nexto_kv_section());
  return spec;
}

ObsSpec make_nexto_packed_obs_spec() {
  ObsSpec spec;
  spec.outputs.push_back(make_output_spec("q", OutputLayout::kScalarFlat,
                                          make_output_dimension({2, 32})));
  spec.outputs.push_back(make_output_spec("kvp", OutputLayout::kScalarFlat,
                                          make_output_dimension({2, 242})));
  ScalarBlockSection q_section;
  q_section.output_id = 0;
  q_section.start_offset = 0;
  q_section.scope = PlayerScope::kPerPlayer;
  q_section.team_mirror = true;
  q_section.frame = ObsFrame::kTeamMirror;
  q_section.anchor = AnchorKind::kBall;
  q_section.fields = nexto_q_fields();
  spec.sections.emplace_back(std::move(q_section));
  ActionHistorySection history;
  history.output_id = 0;
  history.start_offset = 24;
  history.lags = 1;
  history.action_width = kActionWidth;
  history.scope = PlayerScope::kPerPlayer;
  history.reset_on_done = true;
  spec.sections.emplace_back(std::move(history));
  std::vector<ObsField> entity_fields;
  entity_fields.reserve(72);
  append_fields(entity_fields, nexto_car_fields(0, true, false));
  append_fields(entity_fields, nexto_car_fields(1, false, true));
  append_fields(entity_fields, nexto_ball_fields());
  const std::vector<ObsField> pad_fields = nexto_packed_pad_fields();
  std::vector<ObsField> kvp_fields;
  kvp_fields.reserve(entity_fields.size() + pad_fields.size());
  append_fields(kvp_fields, entity_fields);
  append_fields(kvp_fields, pad_fields);
  constexpr size_t kFieldsPerSection = kMaxScalarFeatures;
  for (size_t begin = 0; begin < kvp_fields.size();
       begin += kFieldsPerSection) {
    const size_t end =
        std::min(begin + kFieldsPerSection, kvp_fields.size());
    std::vector<ObsField> chunk(kvp_fields.begin() + begin,
                                kvp_fields.begin() + end);
    spec.sections.emplace_back(nexto_packed_scalar_section(
        static_cast<int32_t>(begin), std::move(chunk)));
  }
  return spec;
}

}
