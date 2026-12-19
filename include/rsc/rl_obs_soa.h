#pragma once

#include <cmath>
#include <cstdint>

#include "rsc/rl_device.h"
#include "rsc/rl_obs.h"
#include "rsc/rl_soa.h"

namespace rsc::obs {

struct SoaArenaReader {
  env::Arena1v1SoaView view{};

  RSC_HD inline uint32_t word(int32_t w) const { return view.get_word(w); }
};

struct RawArenaReader {
  const uint32_t* words = nullptr;

  RSC_HD inline uint32_t word(int32_t w) const { return words[w]; }
};

template <typename ArenaReader>
struct ObsPartialState {
  ArenaReader arena{};
  env::RlStateSoaView rl{};
  bool has_rl = false;
  int32_t episode_steps = 0;
  int32_t total_steps = 0;
  int32_t steps_since_touch = 0;
};

using ObsSoaState = ObsPartialState<SoaArenaReader>;
using ObsRawState = ObsPartialState<RawArenaReader>;

RSC_HD inline ObsSoaState make_obs_soa_state(const env::Arena1v1Soa& state,
                                             const env::RlStateSoa* rl_state,
                                             int32_t arena,
                                             int32_t episode_steps,
                                             int32_t total_steps) {
  ObsSoaState out{};
  out.arena.view = env::arena1v1_view(state, arena);
  if (rl_state != nullptr && rl_state->words != nullptr && arena >= 0 &&
      arena < rl_state->capacity) {
    out.rl = env::rl_state_view(*rl_state, arena);
    out.has_rl = true;
    out.steps_since_touch = out.rl.steps_since_touch();
  }
  out.episode_steps = episode_steps;
  out.total_steps = total_steps;
  return out;
}

RSC_HD inline ObsRawState make_obs_raw_state(const env::Arena1v1& state,
                                             const env::RlStateSoa* rl_state,
                                             int32_t arena,
                                             int32_t episode_steps,
                                             int32_t total_steps) {
  ObsRawState out{};
  out.arena.words = reinterpret_cast<const uint32_t*>(&state);
  if (rl_state != nullptr && rl_state->words != nullptr && arena >= 0 &&
      arena < rl_state->capacity) {
    out.rl = env::rl_state_view(*rl_state, arena);
    out.has_rl = true;
    out.steps_since_touch = out.rl.steps_since_touch();
  }
  out.episode_steps = episode_steps;
  out.total_steps = total_steps;
  return out;
}

template <typename ArenaReader>
RSC_HD inline float partial_read_f32(const ObsPartialState<ArenaReader>& state,
                                     int32_t word) {
  return env::soa::bits_float(state.arena.word(word));
}

template <typename ArenaReader>
RSC_HD inline bool partial_read_bool(
    const ObsPartialState<ArenaReader>& state, int32_t word, int32_t lane) {
  return env::soa::word_byte(state.arena.word(word), lane) != 0u;
}

RSC_HD inline int32_t partial_car_base(int32_t car) {
  return env::soa::kArenaCarsWord + car * env::soa::kCarStrideWords;
}

template <typename ArenaReader>
RSC_HD inline float partial_car_f32(const ObsPartialState<ArenaReader>& state,
                                    int32_t car, int32_t rel_word) {
  return partial_read_f32(state, partial_car_base(car) + rel_word);
}

template <typename ArenaReader>
RSC_HD inline bool partial_car_bool(
    const ObsPartialState<ArenaReader>& state, int32_t car,
    int32_t rel_word, int32_t lane) {
  return partial_read_bool(state, partial_car_base(car) + rel_word, lane);
}

template <typename ArenaReader>
RSC_HD inline bool partial_car_aux_bit(
    const ObsPartialState<ArenaReader>& state, int32_t car, uint8_t mask) {
  const uint32_t b = env::soa::word_byte(
      state.arena.word(partial_car_base(car) + env::soa::kCarAuxFlagsWord),
      env::soa::kCarAuxFlagsLane);
  return (b & static_cast<uint32_t>(mask)) != 0u;
}

RSC_HD inline ObsEntity partial_resolve_entity(
    int32_t episode_steps, ObsSource source,
    const ObsEvalContext& context) {
  ObsEntity entity{};
  const int32_t player = obs_player_index(context.player_index);
  switch (source) {
    case ObsSource::kSelfCar:
      entity.kind = ObsEntityKind::kCar;
      entity.index = player;
      break;
    case ObsSource::kOpponentCar:
      entity.kind = ObsEntityKind::kCar;
      entity.index = 1 - player;
      break;
    case ObsSource::kBall:
      entity.kind = ObsEntityKind::kBall;
      break;
    case ObsSource::kPad:
      if (context.pad_index >= 0 && context.pad_index < kObsPads) {
        entity.kind = ObsEntityKind::kPad;
        entity.index = context.pad_index;
      }
      break;
    case ObsSource::kPrevAction:
      if (context.lag >= 0 && context.lag < kObsMaxActionLags &&
          context.component >= 0 &&
          context.component < kObsActionComponents &&
          context.lag < episode_steps) {
        entity.kind = ObsEntityKind::kPrevAction;
      }
      break;
    case ObsSource::kConstant:
      entity.kind = ObsEntityKind::kConstant;
      break;
    default: {
      int32_t slot = 0;
      if (car_slot_from_source(source, slot) && slot < kObsCars) {
        entity.kind = ObsEntityKind::kCar;
        entity.index = slot;
      }
      break;
    }
  }
  return entity;
}

template <typename ArenaReader>
RSC_HD inline float partial_history_value(
    const ObsPartialState<ArenaReader>& state, int32_t player_index,
    int32_t lag, int32_t component, bool reset_on_done = true) {
  if (lag < 0 || lag >= kObsMaxActionLags || component < 0 ||
      component >= kObsActionComponents) {
    return 0.f;
  }
  if (reset_on_done && lag >= state.episode_steps) {
    return 0.f;
  }
  if (!state.has_rl) return 0.f;
  const int32_t player = obs_player_index(player_index);
  return state.rl.prev_action(player, lag, component);
}

template <typename ArenaReader>
RSC_HD inline float partial_anchor_component(
    const ObsPartialState<ArenaReader>& state, const ObsAnchorSpec& anchor,
    int32_t axis, int32_t player) {
  switch (anchor.kind) {
    case ObsAnchorKind::kBall:
      return partial_read_f32(state, env::soa::kBallPosWord + axis) * kBtToUu;
    case ObsAnchorKind::kWorldPoint:
      return component(anchor.pos, axis);
    case ObsAnchorKind::kBlueGoal:
      return component(Vec3{0.f, -kObsGoalCenterY, 0.f}, axis);
    case ObsAnchorKind::kOrangeGoal:
      return component(Vec3{0.f, kObsGoalCenterY, 0.f}, axis);
    case ObsAnchorKind::kSelfCar:
      return partial_car_f32(state, player, env::soa::kCarPosWord + axis) *
             kBtToUu;
    case ObsAnchorKind::kOpponentCar:
      return partial_car_f32(state, 1 - player,
                             env::soa::kCarPosWord + axis) *
             kBtToUu;
    default:
      return component(anchor.pos, axis);
  }
}

template <typename ArenaReader>
RSC_HD inline bool partial_car_has_flip(
    const ObsPartialState<ArenaReader>& state, int32_t car) {
  if (partial_car_aux_bit(state, car, car::kCarAuxDoubleJumped)) {
    return false;
  }
  if (partial_car_bool(state, car, env::soa::kCarHasFlippedWord,
                       env::soa::kCarHasFlippedLane)) {
    return false;
  }
  return partial_car_f32(state, car, env::soa::kCarAirTimeSinceJumpWord) <
         1.25f;
}

template <typename ArenaReader>
RSC_HD inline float partial_car_scalar(
    const ObsPartialState<ArenaReader>& state, int32_t car,
    ObsProperty property) {
  switch (property) {
    case ObsProperty::kOnGround:
      return partial_car_bool(state, car, env::soa::kCarIsOnGroundWord,
                              env::soa::kCarIsOnGroundLane)
                 ? 1.f
                 : 0.f;
    case ObsProperty::kDemoed:
      return partial_car_bool(state, car, env::soa::kCarIsDemoedWord,
                              env::soa::kCarIsDemoedLane)
                 ? 1.f
                 : 0.f;
    case ObsProperty::kHasJump:
      return partial_car_bool(state, car, env::soa::kCarHasJumpedWord,
                              env::soa::kCarHasJumpedLane)
                 ? 0.f
                 : 1.f;
    case ObsProperty::kHasFlip:
      return partial_car_has_flip(state, car) ? 1.f : 0.f;
    case ObsProperty::kHasFlipOrJump:
      if (partial_car_bool(state, car, env::soa::kCarIsOnGroundWord,
                           env::soa::kCarIsOnGroundLane)) {
        return 1.f;
      }
      return partial_car_has_flip(state, car) ? 1.f : 0.f;
    case ObsProperty::kHasJumped:
      return partial_car_bool(state, car, env::soa::kCarHasJumpedWord,
                              env::soa::kCarHasJumpedLane)
                 ? 1.f
                 : 0.f;
    case ObsProperty::kHasFlipped:
      return partial_car_bool(state, car, env::soa::kCarHasFlippedWord,
                              env::soa::kCarHasFlippedLane)
                 ? 1.f
                 : 0.f;
    case ObsProperty::kHasDoubleJumped:
      return partial_car_aux_bit(state, car, car::kCarAuxDoubleJumped) ? 1.f
                                                                       : 0.f;
    case ObsProperty::kIsJumping:
      return partial_car_bool(state, car, env::soa::kCarIsJumpingWord,
                              env::soa::kCarIsJumpingLane)
                 ? 1.f
                 : 0.f;
    case ObsProperty::kIsFlipping:
      return partial_car_bool(state, car, env::soa::kCarIsFlippingWord,
                              env::soa::kCarIsFlippingLane)
                 ? 1.f
                 : 0.f;
    case ObsProperty::kIsSupersonic:
      return partial_car_bool(state, car, env::soa::kCarIsSupersonicWord,
                              env::soa::kCarIsSupersonicLane)
                 ? 1.f
                 : 0.f;
    case ObsProperty::kIsBoosting:
      return partial_car_aux_bit(state, car, car::kCarAuxBoosting) ? 1.f : 0.f;
    case ObsProperty::kWorldContact:
      return partial_car_bool(state, car, env::soa::kCarWorldContactWord,
                              env::soa::kCarWorldContactLane)
                 ? 1.f
                 : 0.f;
    case ObsProperty::kBoost:
      return partial_car_f32(state, car, env::soa::kCarBoostWord);
    case ObsProperty::kFlipRelTorqueX:
      return partial_car_f32(state, car, env::soa::kCarFlipRelTorqueWord);
    case ObsProperty::kFlipRelTorqueY:
      return partial_car_f32(state, car, env::soa::kCarFlipRelTorqueWord + 1);
    case ObsProperty::kFlipRelTorqueZ:
      return partial_car_f32(state, car, env::soa::kCarFlipRelTorqueWord + 2);
    case ObsProperty::kJumpTime:
      return partial_car_f32(state, car, env::soa::kCarJumpTimeWord);
    case ObsProperty::kFlipTime:
      return partial_car_f32(state, car, env::soa::kCarFlipTimeWord);
    case ObsProperty::kAirTime:
      return partial_car_f32(state, car, env::soa::kCarAirTimeWord);
    case ObsProperty::kAirTimeSinceJump:
      return partial_car_f32(state, car, env::soa::kCarAirTimeSinceJumpWord);
    case ObsProperty::kBoostingTime:
      return partial_car_f32(state, car, env::soa::kCarBoostingTimeWord);
    case ObsProperty::kTimeSinceBoosted:
      return partial_car_f32(state, car, env::soa::kCarTimeSinceBoostedWord);
    case ObsProperty::kSupersonicTime:
      return partial_car_f32(state, car, env::soa::kCarSupersonicTimeWord);
    case ObsProperty::kHandbrakeVal:
      return partial_car_f32(state, car, env::soa::kCarHandbrakeValWord);
    case ObsProperty::kDemoRespawnTimer:
      return partial_car_f32(state, car, env::soa::kCarDemoRespawnTimerWord);
    default:
      return 0.f;
  }
}

template <typename ArenaReader>
RSC_HD inline float partial_pad_scalar(
    const ObsPartialState<ArenaReader>& state, int32_t pad,
    ObsProperty property) {
  switch (property) {
    case ObsProperty::kPadActive:
      return partial_read_f32(state, env::soa::kPadCooldownWord + pad) == 0.f
                 ? 1.f
                 : 0.f;
    case ObsProperty::kPadCooldown:
      return partial_read_f32(state, env::soa::kPadCooldownWord + pad);
    case ObsProperty::kPadBig:
      return pads::is_big(pad) ? 1.f : 0.f;
    case ObsProperty::kPadSmall:
      return pads::is_big(pad) ? 0.f : 1.f;
    case ObsProperty::kPadSize:
      return pads::is_big(pad) ? 1.f : 0.12f;
    default:
      return 0.f;
  }
}

RSC_HD inline bool partial_vector_supported(const ObsEntity& entity,
                                            int32_t group) {
  if (group == kObsVecPos) {
    return entity.kind == ObsEntityKind::kCar ||
           entity.kind == ObsEntityKind::kBall ||
           entity.kind == ObsEntityKind::kPad;
  }
  if (group == kObsVecPadPos) return entity.kind == ObsEntityKind::kPad;
  if (entity.kind == ObsEntityKind::kCar) {
    return group == kObsVecVel || group == kObsVecAngVel ||
           (group >= kObsVecForward && group <= kObsVecUp);
  }
  if (entity.kind == ObsEntityKind::kBall) {
    return group == kObsVecVel || group == kObsVecAngVel;
  }
  return false;
}

template <typename ArenaReader>
RSC_HD inline bool partial_raw_vector_axis(
    const ObsPartialState<ArenaReader>& state, const ObsEntity& entity,
    int32_t group, int32_t axis, float& out) {
  if (axis < 0 || axis > 2) return false;
  if (group == kObsVecPos) {
    if (entity.kind == ObsEntityKind::kCar) {
      out = partial_car_f32(state, entity.index,
                            env::soa::kCarPosWord + axis) *
            kBtToUu;
      return true;
    }
    if (entity.kind == ObsEntityKind::kBall) {
      out = partial_read_f32(state, env::soa::kBallPosWord + axis) * kBtToUu;
      return true;
    }
    if (entity.kind == ObsEntityKind::kPad) {
      out = component(rl::device_pad_pos_uu(entity.index), axis);
      return true;
    }
    return false;
  }
  if (group == kObsVecPadPos) {
    if (entity.kind != ObsEntityKind::kPad) return false;
    out = component(rl::device_pad_pos_uu(entity.index), axis);
    return true;
  }
  if (entity.kind == ObsEntityKind::kCar) {
    if (group == kObsVecVel) {
      out = partial_car_f32(state, entity.index,
                            env::soa::kCarVelWord + axis) *
            kBtToUu;
      return true;
    }
    if (group == kObsVecAngVel) {
      out = partial_car_f32(state, entity.index,
                            env::soa::kCarAngVelWord + axis);
      return true;
    }
    if (group >= kObsVecForward && group <= kObsVecUp) {
      const int32_t row = group - kObsVecForward;
      out = partial_car_f32(state, entity.index,
                            env::soa::kCarBasisWord + row * 3 + axis);
      return true;
    }
    return false;
  }
  if (entity.kind == ObsEntityKind::kBall) {
    if (group == kObsVecVel) {
      out = partial_read_f32(state, env::soa::kBallVelWord + axis) * kBtToUu;
      return true;
    }
    if (group == kObsVecAngVel) {
      out = partial_read_f32(state, env::soa::kBallAngVelWord + axis);
      return true;
    }
  }
  return false;
}

template <typename ArenaReader>
RSC_HD inline bool partial_vector_component(
    const ObsPartialState<ArenaReader>& state, const ObsEntity& entity,
    ObsValueKind kind, ObsProperty property, ObsFrame frame,
    const ObsAnchorSpec& anchor, int32_t player_index, float& out) {
  int32_t group = 0;
  int32_t axis = 0;
  if (!vector_group(property, group, axis)) return false;
  if (!partial_vector_supported(entity, group)) return false;
  const int32_t player = obs_player_index(player_index);
  const bool orange = player == 1;
  if (frame == ObsFrame::kWorld) {
    return partial_raw_vector_axis(state, entity, group, axis, out);
  }
  if (frame == ObsFrame::kCarLocal3D) {
    float vx = 0.f;
    float vy = 0.f;
    float vz = 0.f;
    if (!partial_raw_vector_axis(state, entity, group, 0, vx) ||
        !partial_raw_vector_axis(state, entity, group, 1, vy) ||
        !partial_raw_vector_axis(state, entity, group, 2, vz)) {
      return false;
    }
    if (kind == ObsValueKind::kPoint) {
      vx = vx - partial_car_f32(state, player, env::soa::kCarPosWord) *
                    kBtToUu;
      vy = vy - partial_car_f32(state, player,
                                env::soa::kCarPosWord + 1) *
                    kBtToUu;
      vz = vz - partial_car_f32(state, player,
                                env::soa::kCarPosWord + 2) *
                    kBtToUu;
    }
    const int32_t row_base = partial_car_base(player) +
                             env::soa::kCarBasisWord + axis * 3;
    const Vec3 row{partial_read_f32(state, row_base),
                   partial_read_f32(state, row_base + 1),
                   partial_read_f32(state, row_base + 2)};
    out = dot(row, Vec3{vx, vy, vz});
    return true;
  }
  if (frame == ObsFrame::kYawLocal2D) {
    if (axis == 2) {
      float vz = 0.f;
      if (!partial_raw_vector_axis(state, entity, group, 2, vz)) return false;
      if (kind == ObsValueKind::kPoint) {
        vz = vz - partial_car_f32(state, player,
                                  env::soa::kCarPosWord + 2) *
                      kBtToUu;
      }
      out = vz;
      return true;
    }
    float vx = 0.f;
    float vy = 0.f;
    if (!partial_raw_vector_axis(state, entity, group, 0, vx) ||
        !partial_raw_vector_axis(state, entity, group, 1, vy)) {
      return false;
    }
    const int32_t fwd_base =
        partial_car_base(player) + env::soa::kCarBasisWord;
    float fx = partial_read_f32(state, fwd_base);
    float fy = partial_read_f32(state, fwd_base + 1);
    if (orange) {
      fx = -fx;
      fy = -fy;
    }
    const float theta = std::atan2(fx, fy);
    float mx = orange ? -vx : vx;
    float my = orange ? -vy : vy;
    if (kind == ObsValueKind::kPoint) {
      const int32_t pos_base =
          partial_car_base(player) + env::soa::kCarPosWord;
      float ox = partial_read_f32(state, pos_base) * kBtToUu;
      float oy = partial_read_f32(state, pos_base + 1) * kBtToUu;
      if (orange) {
        ox = -ox;
        oy = -oy;
      }
      mx = mx - ox;
      my = my - oy;
    }
    const Vec3 rotated = rotate_yaw_xy(Vec3{mx, my, 0.f}, theta);
    out = component(rotated, axis);
    return true;
  }
  if (frame == ObsFrame::kTeamMirror) {
    float raw = 0.f;
    if (!partial_raw_vector_axis(state, entity, group, axis, raw)) {
      return false;
    }
    if (orange && axis < 2) raw = -raw;
    out = raw;
    return true;
  }
  if (frame == ObsFrame::kAnchorRelative) {
    float raw = 0.f;
    if (!partial_raw_vector_axis(state, entity, group, axis, raw)) {
      return false;
    }
    if (kind == ObsValueKind::kPoint) {
      const float anchor_component =
          partial_anchor_component(state, anchor, axis, player);
      raw = raw - anchor_component;
    }
    if (orange && axis < 2) raw = -raw;
    out = raw;
    return true;
  }
  return partial_raw_vector_axis(state, entity, group, axis, out);
}

template <typename ArenaReader>
RSC_HD inline float partial_scalar_property(
    const ObsPartialState<ArenaReader>& state, ObsSource source,
    const ObsEntity& entity, ObsProperty property,
    const ObsEvalContext& context) {
  if (property == ObsProperty::kEpisodeSteps) {
    return static_cast<float>(state.episode_steps);
  }
  if (property == ObsProperty::kTotalSteps) {
    return static_cast<float>(state.total_steps);
  }
  if (property == ObsProperty::kStepsSinceTouch) {
    return static_cast<float>(state.steps_since_touch);
  }
  if (entity.kind == ObsEntityKind::kNone) return 0.f;
  const int32_t player = obs_player_index(context.player_index);
  if (source == ObsSource::kConstant) {
    return property == ObsProperty::kOne ? 1.f : 0.f;
  }
  if (property == ObsProperty::kPrevAction) {
    if (entity.kind != ObsEntityKind::kPrevAction) return 0.f;
    return partial_history_value(state, player, context.lag,
                                 context.component);
  }
  float meta = 0.f;
  if (eval_meta(entity, property, player, meta)) return meta;
  if (property == ObsProperty::kZero) return 0.f;
  if (property == ObsProperty::kOne) return 1.f;
  if (property_kind(property) != ObsValueKind::kScalar) {
    int32_t group = 0;
    int32_t axis = 0;
    if (!vector_group(property, group, axis)) return 0.f;
    float raw = 0.f;
    if (!partial_raw_vector_axis(state, entity, group, axis, raw)) {
      return 0.f;
    }
    return raw;
  }
  if (entity.kind == ObsEntityKind::kCar) {
    return partial_car_scalar(state, entity.index, property);
  }
  if (entity.kind == ObsEntityKind::kPad) {
    return partial_pad_scalar(state, entity.index, property);
  }
  return 0.f;
}

template <typename ArenaReader>
RSC_HD inline float partial_eval_field_ctx(
    const ObsPartialState<ArenaReader>& state, const ObsField& field,
    ObsSource source, const ObsEvalContext& context) {
  if ((field.flags & kFieldDisabled) != 0u) return 0.f;
  const ObsEntity entity =
      partial_resolve_entity(state.episode_steps, source, context);
  if (entity.kind == ObsEntityKind::kNone) return 0.f;
  const ObsValueKind kind = property_kind(field.property);
  float value = 0.f;
  if (kind == ObsValueKind::kScalar || source == ObsSource::kConstant ||
      entity.kind == ObsEntityKind::kConstant ||
      entity.kind == ObsEntityKind::kPrevAction) {
    value = partial_scalar_property(state, source, entity, field.property,
                                    context);
  } else if (!partial_vector_component(
                 state, entity, kind, field.property, field.frame,
                 field.anchor, context.player_index, value)) {
    return 0.f;
  }
  if ((field.flags & kFieldMask) != 0u) {
    value = value != 0.f ? 1.f : 0.f;
  }
  if ((field.flags & kFieldMirror) != 0u &&
      obs_player_index(context.player_index) == 1) {
    value = -value;
  }
  return value * field.scale + field.bias;
}

template <typename ArenaReader>
RSC_HD inline float partial_eval_field(
    const ObsPartialState<ArenaReader>& state, const ObsField& field,
    int32_t player_index) {
  const ObsEvalContext context = field_context(field, player_index);
  return partial_eval_field_ctx(state, field, field.source, context);
}

template <typename ArenaReader>
RSC_HD inline void partial_eval_scalar_block(
    const ScalarBlockSection& section,
    const ObsPartialState<ArenaReader>& state, int32_t player_index,
    float* out_row, int32_t row_width = -1) {
  if (out_row == nullptr) return;
  const int32_t count =
      obs_clamp_int(section.field_count, 0, kObsMaxScalarFields);
  for (int32_t i = 0; i < count; ++i) {
    const int32_t index = section.start + i;
    if (!row_index_ok(index, row_width)) continue;
    out_row[index] = partial_eval_field(state, section.fields[i],
                                        player_index);
  }
}

template <typename ArenaReader>
RSC_HD inline void partial_eval_entity_token_row(
    const EntityTokenSection& section,
    const ObsPartialState<ArenaReader>& state, int32_t player_index,
    int32_t token_index, int32_t stride, float* out_row,
    int32_t row_width) {
  const ObsTokenSlot slot = section.token_slots[token_index];
  const uint64_t bit = uint64_t{1} << token_index;
  const bool present =
      (section.presence_mask & bit) != 0u && token_slot_valid(slot);
  const ObsSource token_source = token_source_for_slot(slot);
  for (int32_t f = 0; f < stride; ++f) {
    const int32_t index = section.start + token_index * stride + f;
    if (!row_index_ok(index, row_width)) continue;
    float value = 0.f;
    if (present) {
      const ObsField& field = section.fields[f];
      const ObsSource source =
          field.source == ObsSource::kToken ? token_source : field.source;
      const ObsEvalContext context = field_context(field, player_index);
      value = partial_eval_field_ctx(state, field, source, context);
    }
    out_row[index] = value;
  }
}

template <typename ArenaReader>
RSC_HD inline void partial_eval_entity_token(
    const EntityTokenSection& section,
    const ObsPartialState<ArenaReader>& state, int32_t player_index,
    float* out_row, int32_t row_width = -1) {
  if (out_row == nullptr) return;
  const int32_t tokens =
      obs_clamp_int(section.token_count, 0, kObsMaxEntityTokens);
  const int32_t stride =
      obs_clamp_int(section.stride, 0, kObsMaxTokenFeatures);
  for (int32_t t = 0; t < tokens; ++t) {
    partial_eval_entity_token_row(section, state, player_index, t, stride,
                                  out_row, row_width);
  }
}

template <typename ArenaReader>
RSC_HD inline void partial_eval_pad_token_row(
    const PadTokenSection& section,
    const ObsPartialState<ArenaReader>& state, int32_t player_index,
    int32_t token, int32_t stride, float* out_row, int32_t row_width) {
  const int32_t pad_index =
      static_cast<int32_t>(section.pad_order[token]);
  const bool valid = pad_index >= 0 && pad_index < kObsPads;
  for (int32_t f = 0; f < stride; ++f) {
    const int32_t index = section.start + token * stride + f;
    if (!row_index_ok(index, row_width)) continue;
    float value = 0.f;
    if (valid) {
      const ObsField& field = section.fields[f];
      const ObsSource source =
          field.source == ObsSource::kToken ? ObsSource::kPad : field.source;
      ObsEvalContext context = field_context(field, player_index);
      context.pad_index = pad_index;
      value = partial_eval_field_ctx(state, field, source, context);
    }
    out_row[index] = value;
  }
}

template <typename ArenaReader>
RSC_HD inline void partial_eval_pad_token(
    const PadTokenSection& section,
    const ObsPartialState<ArenaReader>& state, int32_t player_index,
    float* out_row, int32_t row_width = -1) {
  if (out_row == nullptr) return;
  const int32_t stride =
      obs_clamp_int(section.stride, 0, kObsMaxTokenFeatures);
  for (int32_t token = 0; token < kObsPads; ++token) {
    partial_eval_pad_token_row(section, state, player_index, token, stride,
                               out_row, row_width);
  }
}

template <typename ArenaReader>
RSC_HD inline void partial_eval_action_history(
    const ActionHistorySection& section,
    const ObsPartialState<ArenaReader>& state, int32_t player_index,
    float* out_row, int32_t row_width = -1) {
  if (out_row == nullptr) return;
  const int32_t player = obs_player_index(player_index);
  const int32_t lags =
      obs_clamp_int(section.lag_count, 0, kObsMaxActionLags);
  for (int32_t slot = 0; slot < lags; ++slot) {
    const int32_t lag = static_cast<int32_t>(section.lag_order[slot]);
    for (int32_t component = 0; component < kObsActionComponents;
         ++component) {
      const int32_t index =
          section.start + slot * kObsActionComponents + component;
      if (!row_index_ok(index, row_width)) continue;
      out_row[index] = partial_history_value(state, player, lag, component,
                                             section.reset_on_done);
    }
  }
}

template <typename ArenaReader>
RSC_HD inline void partial_eval_scalar_section_output(
    const ScalarBlockSection& section,
    const ObsPartialState<ArenaReader>& state, const ObsOutputView& view) {
  if (view.data == nullptr) return;
  if (section.scope == ObsScope::kShared) {
    partial_eval_scalar_block(section, state, 0, view.data, view.width);
    return;
  }
  partial_eval_scalar_block(section, state, 0, view.data, view.width);
  partial_eval_scalar_block(section, state, 1,
                            view.data + view.player_stride, view.width);
}

template <typename ArenaReader>
RSC_HD inline void partial_eval_entity_section_output(
    const EntityTokenSection& section,
    const ObsPartialState<ArenaReader>& state, const ObsOutputView& view) {
  if (view.data == nullptr) return;
  if (section.scope == ObsScope::kShared) {
    partial_eval_entity_token(section, state, 0, view.data, view.width);
    return;
  }
  partial_eval_entity_token(section, state, 0, view.data, view.width);
  partial_eval_entity_token(section, state, 1,
                            view.data + view.player_stride, view.width);
}

template <typename ArenaReader>
RSC_HD inline void partial_eval_pad_section_output(
    const PadTokenSection& section,
    const ObsPartialState<ArenaReader>& state, const ObsOutputView& view) {
  if (view.data == nullptr) return;
  if (section.scope == ObsScope::kShared) {
    partial_eval_pad_token(section, state, 0, view.data, view.width);
    return;
  }
  partial_eval_pad_token(section, state, 0, view.data, view.width);
  partial_eval_pad_token(section, state, 1, view.data + view.player_stride,
                         view.width);
}

template <typename ArenaReader>
RSC_HD inline void partial_eval_action_section_output(
    const ActionHistorySection& section,
    const ObsPartialState<ArenaReader>& state, const ObsOutputView& view) {
  if (view.data == nullptr) return;
  if (section.scope == ObsScope::kShared) {
    partial_eval_action_history(section, state, 0, view.data, view.width);
    return;
  }
  partial_eval_action_history(section, state, 0, view.data, view.width);
  partial_eval_action_history(section, state, 1,
                              view.data + view.player_stride, view.width);
}

template <typename ArenaReader>
RSC_HD inline void partial_evaluate_obs_spec(
    const ObsSectionList& sections,
    const ObsPartialState<ArenaReader>& state, const ObsOutputView* outputs,
    int32_t output_count) {
  if (sections.scalar_blocks != nullptr) {
    const int32_t count =
        obs_clamp_int(sections.scalar_block_count, 0, kObsMaxSections);
    for (int32_t i = 0; i < count; ++i) {
      const ScalarBlockSection& section = sections.scalar_blocks[i];
      const ObsOutputView* view =
          select_output(outputs, output_count, section.output_id);
      if (view == nullptr) continue;
      partial_eval_scalar_section_output(section, state, *view);
    }
  }
  if (sections.entity_tokens != nullptr) {
    const int32_t count =
        obs_clamp_int(sections.entity_token_count, 0, kObsMaxSections);
    for (int32_t i = 0; i < count; ++i) {
      const EntityTokenSection& section = sections.entity_tokens[i];
      const ObsOutputView* view =
          select_output(outputs, output_count, section.output_id);
      if (view == nullptr) continue;
      partial_eval_entity_section_output(section, state, *view);
    }
  }
  if (sections.pad_tokens != nullptr) {
    const int32_t count =
        obs_clamp_int(sections.pad_token_count, 0, kObsMaxSections);
    for (int32_t i = 0; i < count; ++i) {
      const PadTokenSection& section = sections.pad_tokens[i];
      const ObsOutputView* view =
          select_output(outputs, output_count, section.output_id);
      if (view == nullptr) continue;
      partial_eval_pad_section_output(section, state, *view);
    }
  }
  if (sections.action_histories != nullptr) {
    const int32_t count =
        obs_clamp_int(sections.action_history_count, 0, kObsMaxSections);
    for (int32_t i = 0; i < count; ++i) {
      const ActionHistorySection& section = sections.action_histories[i];
      const ObsOutputView* view =
          select_output(outputs, output_count, section.output_id);
      if (view == nullptr) continue;
      partial_eval_action_section_output(section, state, *view);
    }
  }
}

}
