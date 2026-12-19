#pragma once

#include <cmath>
#include <cstdint>

#include "rsc/car_state.h"
#include "rsc/hd.h"
#include "rsc/vec3.h"

namespace rsc::obs {

inline constexpr int32_t kObsCars = 2;
inline constexpr int32_t kObsCarSlots = 8;
inline constexpr int32_t kObsPads = 34;
inline constexpr int32_t kObsActionComponents = 8;
inline constexpr int32_t kObsMaxActionLags = 4;
inline constexpr int32_t kObsMaxScalarFields = 128;
inline constexpr int32_t kObsMaxEntityTokens = 64;
inline constexpr int32_t kObsMaxTokenFeatures = 128;
inline constexpr int32_t kObsMaxSections = 16;
inline constexpr int32_t kObsMaxOutputs = 8;
inline constexpr float kObsGoalCenterY = 5124.25f;

enum ObsCarFlag : uint32_t {
  kCarFlagOnGround = 1u << 0,
  kCarFlagDemoed = 1u << 1,
  kCarFlagHasJumped = 1u << 2,
  kCarFlagHasDoubleJumped = 1u << 3,
  kCarFlagHasFlipped = 1u << 4,
  kCarFlagIsFlipping = 1u << 5,
  kCarFlagIsJumping = 1u << 6,
  kCarFlagIsSupersonic = 1u << 7,
  kCarFlagIsBoosting = 1u << 8,
  kCarFlagWorldContact = 1u << 9,
};

enum ObsPadFlag : uint32_t {
  kPadFlagActive = 1u << 0,
  kPadFlagBig = 1u << 1,
};

enum ObsFieldFlag : uint32_t {
  kFieldDisabled = 1u << 0,
  kFieldMirror = 1u << 1,
  kFieldMask = 1u << 2,
};

enum class ObsScope : uint8_t {
  kShared = 0,
  kPerPlayer = 1,
  kCount = 2,
};

enum class ObsSource : uint8_t {
  kSelfCar = 0,
  kOpponentCar = 1,
  kCarSlot0 = 2,
  kCarSlot1 = 3,
  kCarSlot2 = 4,
  kCarSlot3 = 5,
  kCarSlot4 = 6,
  kCarSlot5 = 7,
  kCarSlot6 = 8,
  kCarSlot7 = 9,
  kBall = 10,
  kPad = 11,
  kPrevAction = 12,
  kConstant = 13,
  kToken = 14,
  kCount = 15,
};

enum class ObsProperty : uint16_t {
  kPosX = 0,
  kPosY = 1,
  kPosZ = 2,
  kVelX = 3,
  kVelY = 4,
  kVelZ = 5,
  kAngVelX = 6,
  kAngVelY = 7,
  kAngVelZ = 8,
  kForwardX = 9,
  kForwardY = 10,
  kForwardZ = 11,
  kRightX = 12,
  kRightY = 13,
  kRightZ = 14,
  kUpX = 15,
  kUpY = 16,
  kUpZ = 17,
  kBoost = 18,
  kOnGround = 19,
  kDemoed = 20,
  kHasJump = 21,
  kHasFlip = 22,
  kHasFlipOrJump = 23,
  kHasJumped = 24,
  kHasFlipped = 25,
  kHasDoubleJumped = 26,
  kIsJumping = 27,
  kIsFlipping = 28,
  kIsSupersonic = 29,
  kIsBoosting = 30,
  kWorldContact = 31,
  kFlipRelTorqueX = 32,
  kFlipRelTorqueY = 33,
  kFlipRelTorqueZ = 34,
  kJumpTime = 35,
  kFlipTime = 36,
  kAirTime = 37,
  kAirTimeSinceJump = 38,
  kBoostingTime = 39,
  kTimeSinceBoosted = 40,
  kSupersonicTime = 41,
  kHandbrakeVal = 42,
  kDemoRespawnTimer = 43,
  kPadActive = 44,
  kPadCooldown = 45,
  kPadBig = 46,
  kPadSmall = 47,
  kPadSize = 48,
  kPadX = 49,
  kPadY = 50,
  kPadZ = 51,
  kEpisodeSteps = 52,
  kTotalSteps = 53,
  kPrevAction = 54,
  kPresent = 55,
  kIsSelf = 56,
  kIsSelfTeam = 57,
  kIsOpponentTeam = 58,
  kTeamIndex = 59,
  kIsBall = 60,
  kZero = 61,
  kOne = 62,
  kStepsSinceTouch = 63,
  kCount = 64,
};

enum class ObsFrame : uint8_t {
  kWorld = 0,
  kTeamMirror = 1,
  kCarLocal3D = 2,
  kYawLocal2D = 3,
  kAnchorRelative = 4,
  kCount = 5,
};

enum class ObsAnchorKind : uint8_t {
  kBall = 0,
  kWorldPoint = 1,
  kBlueGoal = 2,
  kOrangeGoal = 3,
  kSelfCar = 4,
  kOpponentCar = 5,
};

enum class ObsTokenSlot : uint8_t {
  kCarSlot0 = 0,
  kCarSlot1 = 1,
  kCarSlot2 = 2,
  kCarSlot3 = 3,
  kCarSlot4 = 4,
  kCarSlot5 = 5,
  kCarSlot6 = 6,
  kCarSlot7 = 7,
  kBall = 8,
  kZero = 9,
  kCount = 10,
};

enum class ObsValueKind : uint8_t {
  kScalar = 0,
  kPoint = 1,
  kVector = 2,
};

enum class ObsEntityKind : uint8_t {
  kNone = 0,
  kCar = 1,
  kBall = 2,
  kPad = 3,
  kPrevAction = 4,
  kConstant = 5,
};

enum ObsVectorGroup : int32_t {
  kObsVecPos = 0,
  kObsVecVel = 1,
  kObsVecAngVel = 2,
  kObsVecForward = 3,
  kObsVecRight = 4,
  kObsVecUp = 5,
  kObsVecPadPos = 6,
};

struct ObsBall {
  Vec3 pos{};
  Vec3 vel{};
  Vec3 ang_vel{};
};

struct ObsCar {
  Vec3 pos{};
  Vec3 vel{};
  Vec3 ang_vel{};
  car::Mat3 basis{};
  float boost = 0.f;
  uint32_t flags = 0;
  Vec3 flip_rel_torque{};
  float jump_time = 0.f;
  float flip_time = 0.f;
  float air_time = 0.f;
  float air_time_since_jump = 0.f;
  float boosting_time = 0.f;
  float time_since_boosted = 0.f;
  float supersonic_time = 0.f;
  float handbrake_val = 0.f;
  float demo_respawn_timer = 0.f;
};

struct ObsPad {
  Vec3 pos{};
  float size = 0.f;
  float cooldown = 0.f;
  uint32_t flags = 0;
};

struct ObsSnapshot {
  ObsBall ball{};
  ObsCar cars[kObsCars]{};
  ObsPad pads[kObsPads]{};
  float prev_actions[kObsCars][kObsMaxActionLags][kObsActionComponents]{};
  int32_t episode_steps = 0;
  int32_t total_steps = 0;
  int32_t steps_since_touch = 0;
};

struct ObsAnchorSpec {
  ObsAnchorKind kind = ObsAnchorKind::kBall;
  Vec3 pos{};
};

struct ObsEvalContext {
  int32_t player_index = 0;
  int32_t pad_index = 0;
  int32_t lag = 0;
  int32_t component = 0;
};

struct ObsField {
  ObsSource source = ObsSource::kConstant;
  ObsProperty property = ObsProperty::kZero;
  ObsFrame frame = ObsFrame::kWorld;
  float scale = 1.f;
  float bias = 0.f;
  uint32_t flags = 0;
  int32_t pad_index = 0;
  int32_t lag = 0;
  int32_t component = 0;
  ObsAnchorSpec anchor{};
};

struct ScalarBlockSection {
  int32_t output_id = 0;
  int32_t start = 0;
  ObsScope scope = ObsScope::kShared;
  int32_t field_count = 0;
  ObsField fields[kObsMaxScalarFields]{};
};

struct EntityTokenSection {
  int32_t output_id = 0;
  int32_t start = 0;
  ObsScope scope = ObsScope::kPerPlayer;
  int32_t token_count = 0;
  int32_t stride = 0;
  ObsTokenSlot token_slots[kObsMaxEntityTokens]{};
  uint64_t presence_mask = ~uint64_t{0};
  ObsField fields[kObsMaxTokenFeatures]{};
};

struct PadTokenSection {
  int32_t output_id = 0;
  int32_t start = 0;
  ObsScope scope = ObsScope::kPerPlayer;
  int32_t stride = 0;
  uint8_t pad_order[kObsPads]{};
  ObsField fields[kObsMaxTokenFeatures]{};
};

struct ActionHistorySection {
  int32_t output_id = 0;
  int32_t start = 0;
  ObsScope scope = ObsScope::kPerPlayer;
  int32_t lag_count = 0;
  uint8_t lag_order[kObsMaxActionLags]{};
  bool reset_on_done = true;
};

struct ObsOutputView {
  float* data = nullptr;
  int32_t width = 0;
  int32_t player_stride = 0;
};

struct ObsSectionList {
  const ScalarBlockSection* scalar_blocks = nullptr;
  int32_t scalar_block_count = 0;
  const EntityTokenSection* entity_tokens = nullptr;
  int32_t entity_token_count = 0;
  const PadTokenSection* pad_tokens = nullptr;
  int32_t pad_token_count = 0;
  const ActionHistorySection* action_histories = nullptr;
  int32_t action_history_count = 0;
};

struct ObsEntity {
  ObsEntityKind kind = ObsEntityKind::kNone;
  int32_t index = 0;
};

RSC_HD inline int32_t obs_player_index(int32_t player_index) {
  return player_index == 1 ? 1 : 0;
}

RSC_HD inline int32_t obs_clamp_int(int32_t value, int32_t lo, int32_t hi) {
  return value < lo ? lo : (value > hi ? hi : value);
}

RSC_HD inline Vec3 mirror_xy(Vec3 value, bool mirror) {
  if (!mirror) return value;
  return {-value.x, -value.y, value.z};
}

RSC_HD inline Vec3 rotate_yaw_xy(Vec3 value, float theta) {
  const float ct = std::cos(theta);
  const float st = std::sin(theta);
  return {ct * value.x - st * value.y, st * value.x + ct * value.y, value.z};
}

RSC_HD inline bool car_flag_set(const ObsCar& car, uint32_t flag) {
  return (car.flags & flag) != 0u;
}

RSC_HD inline bool car_has_flip(const ObsCar& car) {
  return !car_flag_set(car, kCarFlagHasDoubleJumped) &&
         !car_flag_set(car, kCarFlagHasFlipped) &&
         car.air_time_since_jump < 1.25f;
}

RSC_HD inline bool car_has_flip_or_jump(const ObsCar& car) {
  return car_flag_set(car, kCarFlagOnGround) || car_has_flip(car);
}

RSC_HD inline bool vector_group(ObsProperty property, int32_t& group,
                                int32_t& axis) {
  const int32_t value = static_cast<int32_t>(property);
  const int32_t pos0 = static_cast<int32_t>(ObsProperty::kPosX);
  const int32_t upz = static_cast<int32_t>(ObsProperty::kUpZ);
  if (value >= pos0 && value <= upz) {
    const int32_t rel = value - pos0;
    group = rel / 3;
    axis = rel % 3;
    return true;
  }
  const int32_t pad0 = static_cast<int32_t>(ObsProperty::kPadX);
  const int32_t padz = static_cast<int32_t>(ObsProperty::kPadZ);
  if (value >= pad0 && value <= padz) {
    group = kObsVecPadPos;
    axis = value - pad0;
    return true;
  }
  return false;
}

RSC_HD inline ObsValueKind property_kind(ObsProperty property) {
  int32_t group = 0;
  int32_t axis = 0;
  if (!vector_group(property, group, axis)) return ObsValueKind::kScalar;
  if (group == kObsVecPos || group == kObsVecPadPos) {
    return ObsValueKind::kPoint;
  }
  return ObsValueKind::kVector;
}

RSC_HD inline bool raw_property_vector(const ObsSnapshot& snapshot,
                                       const ObsEntity& entity,
                                       ObsProperty property, Vec3& out,
                                       int32_t& axis) {
  int32_t group = 0;
  if (!vector_group(property, group, axis)) return false;
  if (group == kObsVecPos) {
    if (entity.kind == ObsEntityKind::kCar) {
      out = snapshot.cars[entity.index].pos;
      return true;
    }
    if (entity.kind == ObsEntityKind::kBall) {
      out = snapshot.ball.pos;
      return true;
    }
    if (entity.kind == ObsEntityKind::kPad) {
      out = snapshot.pads[entity.index].pos;
      return true;
    }
    return false;
  }
  if (group == kObsVecPadPos) {
    if (entity.kind != ObsEntityKind::kPad) return false;
    out = snapshot.pads[entity.index].pos;
    return true;
  }
  if (entity.kind == ObsEntityKind::kCar) {
    const ObsCar& car = snapshot.cars[entity.index];
    if (group == kObsVecVel) {
      out = car.vel;
    } else if (group == kObsVecAngVel) {
      out = car.ang_vel;
    } else if (group == kObsVecForward) {
      out = car.basis.c0;
    } else if (group == kObsVecRight) {
      out = car.basis.c1;
    } else if (group == kObsVecUp) {
      out = car.basis.c2;
    } else {
      return false;
    }
    return true;
  }
  if (entity.kind == ObsEntityKind::kBall) {
    if (group == kObsVecVel) {
      out = snapshot.ball.vel;
      return true;
    }
    if (group == kObsVecAngVel) {
      out = snapshot.ball.ang_vel;
      return true;
    }
  }
  return false;
}

RSC_HD inline Vec3 anchor_position(const ObsSnapshot& snapshot,
                                   const ObsAnchorSpec& anchor,
                                   int32_t player_index) {
  const int32_t player = obs_player_index(player_index);
  switch (anchor.kind) {
    case ObsAnchorKind::kBall:
      return snapshot.ball.pos;
    case ObsAnchorKind::kWorldPoint:
      return anchor.pos;
    case ObsAnchorKind::kBlueGoal:
      return {0.f, -kObsGoalCenterY, 0.f};
    case ObsAnchorKind::kOrangeGoal:
      return {0.f, kObsGoalCenterY, 0.f};
    case ObsAnchorKind::kSelfCar:
      return snapshot.cars[player].pos;
    case ObsAnchorKind::kOpponentCar:
      return snapshot.cars[1 - player].pos;
  }
  return anchor.pos;
}

RSC_HD inline Vec3 apply_transform(const ObsSnapshot& snapshot,
                                   ObsValueKind kind, Vec3 value,
                                   ObsFrame frame, int32_t player_index,
                                   ObsAnchorSpec anchor = ObsAnchorSpec{}) {
  const int32_t player = obs_player_index(player_index);
  const bool orange = player == 1;
  const ObsCar& self = snapshot.cars[player];
  if (frame == ObsFrame::kWorld || kind == ObsValueKind::kScalar) {
    return value;
  }
  if (frame == ObsFrame::kCarLocal3D) {
    const Vec3 local = kind == ObsValueKind::kPoint ? value - self.pos : value;
    return car::apply_transposed(self.basis, local);
  }
  if (frame == ObsFrame::kYawLocal2D) {
    const Vec3 origin = mirror_xy(self.pos, orange);
    const Vec3 forward = mirror_xy(self.basis.c0, orange);
    const float theta = std::atan2(forward.x, forward.y);
    const Vec3 mirrored = mirror_xy(value, orange);
    if (kind == ObsValueKind::kPoint) {
      return rotate_yaw_xy(mirrored - origin, theta);
    }
    return rotate_yaw_xy(mirrored, theta);
  }
  if (frame == ObsFrame::kTeamMirror) {
    if (kind == ObsValueKind::kPoint || kind == ObsValueKind::kVector) {
      return mirror_xy(value, orange);
    }
    return value;
  }
  if (frame == ObsFrame::kAnchorRelative) {
    const Vec3 anchor_pos = anchor_position(snapshot, anchor, player);
    if (kind == ObsValueKind::kPoint) {
      return mirror_xy(value - anchor_pos, orange);
    }
    return mirror_xy(value, orange);
  }
  return value;
}

RSC_HD inline bool car_slot_from_source(ObsSource source, int32_t& slot) {
  const int32_t base = static_cast<int32_t>(ObsSource::kCarSlot0);
  const int32_t value = static_cast<int32_t>(source);
  if (value < base || value >= base + kObsCarSlots) return false;
  slot = value - base;
  return true;
}

RSC_HD inline ObsEntity resolve_entity(const ObsSnapshot& snapshot,
                                       ObsSource source,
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
          context.component >= 0 && context.component < kObsActionComponents &&
          context.lag < snapshot.episode_steps) {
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

RSC_HD inline float history_value(const ObsSnapshot& snapshot, int32_t player,
                                  int32_t lag, int32_t component,
                                  bool reset_on_done = true) {
  if (lag < 0 || lag >= kObsMaxActionLags || component < 0 ||
      component >= kObsActionComponents) {
    return 0.f;
  }
  if (reset_on_done && lag >= snapshot.episode_steps) {
    return 0.f;
  }
  return snapshot.prev_actions[player][lag][component];
}

RSC_HD inline bool eval_car_flag(const ObsCar& car, ObsProperty property,
                                 float& out) {
  switch (property) {
    case ObsProperty::kOnGround:
      out = car_flag_set(car, kCarFlagOnGround) ? 1.f : 0.f;
      return true;
    case ObsProperty::kDemoed:
      out = car_flag_set(car, kCarFlagDemoed) ? 1.f : 0.f;
      return true;
    case ObsProperty::kHasJump:
      out = car_flag_set(car, kCarFlagHasJumped) ? 0.f : 1.f;
      return true;
    case ObsProperty::kHasFlip:
      out = car_has_flip(car) ? 1.f : 0.f;
      return true;
    case ObsProperty::kHasFlipOrJump:
      out = car_has_flip_or_jump(car) ? 1.f : 0.f;
      return true;
    case ObsProperty::kHasJumped:
      out = car_flag_set(car, kCarFlagHasJumped) ? 1.f : 0.f;
      return true;
    case ObsProperty::kHasFlipped:
      out = car_flag_set(car, kCarFlagHasFlipped) ? 1.f : 0.f;
      return true;
    case ObsProperty::kHasDoubleJumped:
      out = car_flag_set(car, kCarFlagHasDoubleJumped) ? 1.f : 0.f;
      return true;
    case ObsProperty::kIsJumping:
      out = car_flag_set(car, kCarFlagIsJumping) ? 1.f : 0.f;
      return true;
    case ObsProperty::kIsFlipping:
      out = car_flag_set(car, kCarFlagIsFlipping) ? 1.f : 0.f;
      return true;
    case ObsProperty::kIsSupersonic:
      out = car_flag_set(car, kCarFlagIsSupersonic) ? 1.f : 0.f;
      return true;
    case ObsProperty::kIsBoosting:
      out = car_flag_set(car, kCarFlagIsBoosting) ? 1.f : 0.f;
      return true;
    case ObsProperty::kWorldContact:
      out = car_flag_set(car, kCarFlagWorldContact) ? 1.f : 0.f;
      return true;
    default:
      return false;
  }
}

RSC_HD inline bool eval_car_timer(const ObsCar& car, ObsProperty property,
                                  float& out) {
  switch (property) {
    case ObsProperty::kBoost:
      out = car.boost;
      return true;
    case ObsProperty::kFlipRelTorqueX:
      out = car.flip_rel_torque.x;
      return true;
    case ObsProperty::kFlipRelTorqueY:
      out = car.flip_rel_torque.y;
      return true;
    case ObsProperty::kFlipRelTorqueZ:
      out = car.flip_rel_torque.z;
      return true;
    case ObsProperty::kJumpTime:
      out = car.jump_time;
      return true;
    case ObsProperty::kFlipTime:
      out = car.flip_time;
      return true;
    case ObsProperty::kAirTime:
      out = car.air_time;
      return true;
    case ObsProperty::kAirTimeSinceJump:
      out = car.air_time_since_jump;
      return true;
    case ObsProperty::kBoostingTime:
      out = car.boosting_time;
      return true;
    case ObsProperty::kTimeSinceBoosted:
      out = car.time_since_boosted;
      return true;
    case ObsProperty::kSupersonicTime:
      out = car.supersonic_time;
      return true;
    case ObsProperty::kHandbrakeVal:
      out = car.handbrake_val;
      return true;
    case ObsProperty::kDemoRespawnTimer:
      out = car.demo_respawn_timer;
      return true;
    default:
      return false;
  }
}

RSC_HD inline float eval_car_scalar(const ObsCar& car, ObsProperty property) {
  float out = 0.f;
  if (eval_car_flag(car, property, out)) return out;
  if (eval_car_timer(car, property, out)) return out;
  return 0.f;
}

RSC_HD inline float eval_pad_scalar(const ObsPad& pad, ObsProperty property) {
  switch (property) {
    case ObsProperty::kPadActive:
      return (pad.flags & kPadFlagActive) != 0u ? 1.f : 0.f;
    case ObsProperty::kPadCooldown:
      return pad.cooldown;
    case ObsProperty::kPadBig:
      return (pad.flags & kPadFlagBig) != 0u ? 1.f : 0.f;
    case ObsProperty::kPadSmall:
      return (pad.flags & kPadFlagBig) != 0u ? 0.f : 1.f;
    case ObsProperty::kPadSize:
      return pad.size;
    default:
      return 0.f;
  }
}

RSC_HD inline bool eval_meta(const ObsEntity& entity, ObsProperty property,
                             int32_t player, float& out) {
  const bool car = entity.kind == ObsEntityKind::kCar;
  switch (property) {
    case ObsProperty::kPresent:
      out = car || entity.kind == ObsEntityKind::kBall ||
                    entity.kind == ObsEntityKind::kPad
                ? 1.f
                : 0.f;
      return true;
    case ObsProperty::kIsSelf:
      out = car && entity.index == player ? 1.f : 0.f;
      return true;
    case ObsProperty::kIsSelfTeam:
      out = car && entity.index == player ? 1.f : 0.f;
      return true;
    case ObsProperty::kIsOpponentTeam:
      out = car && entity.index != player ? 1.f : 0.f;
      return true;
    case ObsProperty::kTeamIndex:
      out = car ? static_cast<float>(entity.index) : 0.f;
      return true;
    case ObsProperty::kIsBall:
      out = entity.kind == ObsEntityKind::kBall ? 1.f : 0.f;
      return true;
    default:
      return false;
  }
}

RSC_HD inline float eval_property_ctx(const ObsSnapshot& snapshot,
                                      ObsSource source, ObsProperty property,
                                      const ObsEvalContext& context) {
  if (property == ObsProperty::kEpisodeSteps) {
    return static_cast<float>(snapshot.episode_steps);
  }
  if (property == ObsProperty::kTotalSteps) {
    return static_cast<float>(snapshot.total_steps);
  }
  if (property == ObsProperty::kStepsSinceTouch) {
    return static_cast<float>(snapshot.steps_since_touch);
  }
  const ObsEntity entity = resolve_entity(snapshot, source, context);
  if (entity.kind == ObsEntityKind::kNone) return 0.f;
  if (source == ObsSource::kConstant) {
    return property == ObsProperty::kOne ? 1.f : 0.f;
  }
  const int32_t player = obs_player_index(context.player_index);
  if (property == ObsProperty::kPrevAction) {
    if (entity.kind != ObsEntityKind::kPrevAction) return 0.f;
    return history_value(snapshot, player, context.lag, context.component);
  }
  float meta = 0.f;
  if (eval_meta(entity, property, player, meta)) return meta;
  if (property == ObsProperty::kZero) return 0.f;
  if (property == ObsProperty::kOne) return 1.f;
  if (property_kind(property) != ObsValueKind::kScalar) {
    Vec3 value{};
    int32_t axis = 0;
    if (!raw_property_vector(snapshot, entity, property, value, axis)) {
      return 0.f;
    }
    return component(value, axis);
  }
  if (entity.kind == ObsEntityKind::kCar) {
    return eval_car_scalar(snapshot.cars[entity.index], property);
  }
  if (entity.kind == ObsEntityKind::kPad) {
    return eval_pad_scalar(snapshot.pads[entity.index], property);
  }
  return 0.f;
}

RSC_HD inline float eval_property_at(const ObsSnapshot& snapshot,
                                     ObsSource source, ObsProperty property,
                                     int32_t player_index, int32_t pad_index,
                                     int32_t lag, int32_t component) {
  ObsEvalContext context{};
  context.player_index = player_index;
  context.pad_index = pad_index;
  context.lag = lag;
  context.component = component;
  return eval_property_ctx(snapshot, source, property, context);
}

RSC_HD inline float eval_property(const ObsSnapshot& snapshot, ObsSource source,
                                  ObsProperty property, int32_t player_index) {
  return eval_property_at(snapshot, source, property, player_index, 0, 0, 0);
}

RSC_HD inline ObsEvalContext field_context(const ObsField& field,
                                           int32_t player_index) {
  ObsEvalContext context{};
  context.player_index = player_index;
  context.pad_index = field.pad_index;
  context.lag = field.lag;
  context.component = field.component;
  return context;
}

RSC_HD inline float eval_field_ctx(const ObsSnapshot& snapshot,
                                   const ObsField& field, ObsSource source,
                                   const ObsEvalContext& context) {
  if ((field.flags & kFieldDisabled) != 0u) return 0.f;
  const ObsEntity entity = resolve_entity(snapshot, source, context);
  if (entity.kind == ObsEntityKind::kNone) return 0.f;
  const ObsValueKind kind = property_kind(field.property);
  float value = 0.f;
  if (kind == ObsValueKind::kScalar || source == ObsSource::kConstant ||
      entity.kind == ObsEntityKind::kConstant ||
      entity.kind == ObsEntityKind::kPrevAction) {
    value = eval_property_ctx(snapshot, source, field.property, context);
  } else {
    Vec3 raw{};
    int32_t axis = 0;
    if (!raw_property_vector(snapshot, entity, field.property, raw, axis)) {
      return 0.f;
    }
    const Vec3 transformed = apply_transform(
        snapshot, kind, raw, field.frame, context.player_index, field.anchor);
    value = component(transformed, axis);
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

RSC_HD inline float eval_obs_field(const ObsSnapshot& snapshot,
                                   const ObsField& field,
                                   int32_t player_index) {
  const ObsEvalContext context = field_context(field, player_index);
  return eval_field_ctx(snapshot, field, field.source, context);
}

RSC_HD inline bool row_index_ok(int32_t index, int32_t width) {
  if (index < 0) return false;
  return width < 0 || index < width;
}

RSC_HD inline void eval_scalar_block(const ScalarBlockSection& section,
                                     const ObsSnapshot& snapshot,
                                     int32_t player_index, float* out_row,
                                     int32_t row_width = -1) {
  if (out_row == nullptr) return;
  const int32_t count =
      obs_clamp_int(section.field_count, 0, kObsMaxScalarFields);
  for (int32_t i = 0; i < count; ++i) {
    const int32_t index = section.start + i;
    if (!row_index_ok(index, row_width)) continue;
    out_row[index] = eval_obs_field(snapshot, section.fields[i], player_index);
  }
}

RSC_HD inline bool token_slot_valid(ObsTokenSlot slot) {
  return slot == ObsTokenSlot::kCarSlot0 || slot == ObsTokenSlot::kCarSlot1 ||
         slot == ObsTokenSlot::kBall;
}

RSC_HD inline ObsSource token_source_for_slot(ObsTokenSlot slot) {
  const int32_t value = static_cast<int32_t>(slot);
  if (value >= 0 && value < kObsCarSlots) {
    return static_cast<ObsSource>(static_cast<int32_t>(ObsSource::kCarSlot0) +
                                  value);
  }
  if (slot == ObsTokenSlot::kBall) return ObsSource::kBall;
  return ObsSource::kToken;
}

RSC_HD inline void eval_entity_token_row(const EntityTokenSection& section,
                                         const ObsSnapshot& snapshot,
                                         int32_t player_index,
                                         int32_t token_index, int32_t stride,
                                         float* out_row, int32_t row_width) {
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
      value = eval_field_ctx(snapshot, field, source, context);
    }
    out_row[index] = value;
  }
}

RSC_HD inline void eval_entity_token(const EntityTokenSection& section,
                                     const ObsSnapshot& snapshot,
                                     int32_t player_index, float* out_row,
                                     int32_t row_width = -1) {
  if (out_row == nullptr) return;
  const int32_t tokens =
      obs_clamp_int(section.token_count, 0, kObsMaxEntityTokens);
  const int32_t stride = obs_clamp_int(section.stride, 0, kObsMaxTokenFeatures);
  for (int32_t t = 0; t < tokens; ++t) {
    eval_entity_token_row(section, snapshot, player_index, t, stride, out_row,
                          row_width);
  }
}

RSC_HD inline void eval_pad_token_row(const PadTokenSection& section,
                                      const ObsSnapshot& snapshot,
                                      int32_t player_index, int32_t token,
                                      int32_t stride, float* out_row,
                                      int32_t row_width) {
  const int32_t pad_index = static_cast<int32_t>(section.pad_order[token]);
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
      value = eval_field_ctx(snapshot, field, source, context);
    }
    out_row[index] = value;
  }
}

RSC_HD inline void eval_pad_token(const PadTokenSection& section,
                                  const ObsSnapshot& snapshot,
                                  int32_t player_index, float* out_row,
                                  int32_t row_width = -1) {
  if (out_row == nullptr) return;
  const int32_t stride = obs_clamp_int(section.stride, 0, kObsMaxTokenFeatures);
  for (int32_t token = 0; token < kObsPads; ++token) {
    eval_pad_token_row(section, snapshot, player_index, token, stride, out_row,
                       row_width);
  }
}

RSC_HD inline void eval_action_history(const ActionHistorySection& section,
                                       const ObsSnapshot& snapshot,
                                       int32_t player_index, float* out_row,
                                       int32_t row_width = -1) {
  if (out_row == nullptr) return;
  const int32_t player = obs_player_index(player_index);
  const int32_t lags = obs_clamp_int(section.lag_count, 0, kObsMaxActionLags);
  for (int32_t slot = 0; slot < lags; ++slot) {
    const int32_t lag = static_cast<int32_t>(section.lag_order[slot]);
    for (int32_t component = 0; component < kObsActionComponents; ++component) {
      const int32_t index =
          section.start + slot * kObsActionComponents + component;
      if (!row_index_ok(index, row_width)) continue;
      out_row[index] = history_value(snapshot, player, lag, component,
                                     section.reset_on_done);
    }
  }
}

RSC_HD inline void eval_scalar_section_output(const ScalarBlockSection& section,
                                              const ObsSnapshot& snapshot,
                                              const ObsOutputView& view) {
  if (view.data == nullptr) return;
  if (section.scope == ObsScope::kShared) {
    eval_scalar_block(section, snapshot, 0, view.data, view.width);
    return;
  }
  eval_scalar_block(section, snapshot, 0, view.data, view.width);
  eval_scalar_block(section, snapshot, 1, view.data + view.player_stride,
                    view.width);
}

RSC_HD inline void eval_entity_section_output(const EntityTokenSection& section,
                                              const ObsSnapshot& snapshot,
                                              const ObsOutputView& view) {
  if (view.data == nullptr) return;
  if (section.scope == ObsScope::kShared) {
    eval_entity_token(section, snapshot, 0, view.data, view.width);
    return;
  }
  eval_entity_token(section, snapshot, 0, view.data, view.width);
  eval_entity_token(section, snapshot, 1, view.data + view.player_stride,
                    view.width);
}

RSC_HD inline void eval_pad_section_output(const PadTokenSection& section,
                                           const ObsSnapshot& snapshot,
                                           const ObsOutputView& view) {
  if (view.data == nullptr) return;
  if (section.scope == ObsScope::kShared) {
    eval_pad_token(section, snapshot, 0, view.data, view.width);
    return;
  }
  eval_pad_token(section, snapshot, 0, view.data, view.width);
  eval_pad_token(section, snapshot, 1, view.data + view.player_stride,
                 view.width);
}

RSC_HD inline void eval_action_section_output(
    const ActionHistorySection& section, const ObsSnapshot& snapshot,
    const ObsOutputView& view) {
  if (view.data == nullptr) return;
  if (section.scope == ObsScope::kShared) {
    eval_action_history(section, snapshot, 0, view.data, view.width);
    return;
  }
  eval_action_history(section, snapshot, 0, view.data, view.width);
  eval_action_history(section, snapshot, 1, view.data + view.player_stride,
                      view.width);
}

RSC_HD inline const ObsOutputView* select_output(const ObsOutputView* outputs,
                                                 int32_t output_count,
                                                 int32_t output_id) {
  if (outputs == nullptr || output_id < 0 || output_id >= output_count ||
      output_id >= kObsMaxOutputs) {
    return nullptr;
  }
  return &outputs[output_id];
}

RSC_HD inline void run_scalar_sections(const ObsSectionList& sections,
                                       const ObsSnapshot& snapshot,
                                       const ObsOutputView* outputs,
                                       int32_t output_count) {
  if (sections.scalar_blocks == nullptr) return;
  const int32_t count =
      obs_clamp_int(sections.scalar_block_count, 0, kObsMaxSections);
  for (int32_t i = 0; i < count; ++i) {
    const ScalarBlockSection& section = sections.scalar_blocks[i];
    const ObsOutputView* view =
        select_output(outputs, output_count, section.output_id);
    if (view == nullptr) continue;
    eval_scalar_section_output(section, snapshot, *view);
  }
}

RSC_HD inline void run_entity_sections(const ObsSectionList& sections,
                                       const ObsSnapshot& snapshot,
                                       const ObsOutputView* outputs,
                                       int32_t output_count) {
  if (sections.entity_tokens == nullptr) return;
  const int32_t count =
      obs_clamp_int(sections.entity_token_count, 0, kObsMaxSections);
  for (int32_t i = 0; i < count; ++i) {
    const EntityTokenSection& section = sections.entity_tokens[i];
    const ObsOutputView* view =
        select_output(outputs, output_count, section.output_id);
    if (view == nullptr) continue;
    eval_entity_section_output(section, snapshot, *view);
  }
}

RSC_HD inline void run_pad_sections(const ObsSectionList& sections,
                                    const ObsSnapshot& snapshot,
                                    const ObsOutputView* outputs,
                                    int32_t output_count) {
  if (sections.pad_tokens == nullptr) return;
  const int32_t count =
      obs_clamp_int(sections.pad_token_count, 0, kObsMaxSections);
  for (int32_t i = 0; i < count; ++i) {
    const PadTokenSection& section = sections.pad_tokens[i];
    const ObsOutputView* view =
        select_output(outputs, output_count, section.output_id);
    if (view == nullptr) continue;
    eval_pad_section_output(section, snapshot, *view);
  }
}

RSC_HD inline void run_action_sections(const ObsSectionList& sections,
                                       const ObsSnapshot& snapshot,
                                       const ObsOutputView* outputs,
                                       int32_t output_count) {
  if (sections.action_histories == nullptr) return;
  const int32_t count =
      obs_clamp_int(sections.action_history_count, 0, kObsMaxSections);
  for (int32_t i = 0; i < count; ++i) {
    const ActionHistorySection& section = sections.action_histories[i];
    const ObsOutputView* view =
        select_output(outputs, output_count, section.output_id);
    if (view == nullptr) continue;
    eval_action_section_output(section, snapshot, *view);
  }
}

RSC_HD inline void evaluate_obs_spec(const ObsSectionList& sections,
                                     const ObsSnapshot& snapshot,
                                     const ObsOutputView* outputs,
                                     int32_t output_count) {
  run_scalar_sections(sections, snapshot, outputs, output_count);
  run_entity_sections(sections, snapshot, outputs, output_count);
  run_pad_sections(sections, snapshot, outputs, output_count);
  run_action_sections(sections, snapshot, outputs, output_count);
}

}
