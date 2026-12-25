#include "rl_binding.h"

#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "env_kernel.h"
#include "rl_kernel.h"
#include "rl_obs_kernel_opt.h"
#include "rsc/arena_geom.h"
#include "rsc/boost_pads.h"
#include "rsc/broadphase.h"
#include "rsc/cmf.h"
#include "rsc/grid_bp.h"
#include "rsc/interior_box.h"
#include "rsc/rl_obs_lower.h"
#include "rsc/rl_reward_lower.h"
#include "rsc/zone_build.h"

namespace rsc::rl {
namespace {

static_assert(std::is_trivially_copyable_v<rsc::rl::StepAccum>);
static_assert(std::is_trivially_copyable_v<rsc::env::Arena1v1>);
static_assert(std::is_trivially_copyable_v<rsc::reward::RewardConfig>);
static_assert(std::is_trivially_copyable_v<rsc::reset::ResetConfig>);
static_assert(std::is_trivially_copyable_v<rsc::reset::DeviceResetParams>);
static_assert(alignof(rsc::rl::StepAccum) <= alignof(std::max_align_t));

template <class T>
torch::Tensor upload(const std::vector<T>& values,
                     const torch::Device& device) {
  const int64_t bytes = std::max<int64_t>(sizeof(T) * values.size(), 1);
  torch::Tensor host = torch::zeros({bytes}, torch::kUInt8);
  if (!values.empty()) {
    std::memcpy(host.data_ptr(), values.data(), sizeof(T) * values.size());
  }
  return host.to(device);
}

template <class T>
const T* device_ptr(const torch::Tensor& tensor) {
  return reinterpret_cast<const T*>(tensor.data_ptr());
}

template <class T>
T expect_value(std::expected<T, rsc::rl::SpecError> result, const char* what) {
  if (!result) {
    TORCH_CHECK(false, what, ": ", rsc::rl::format_spec_error(result.error()));
  }
  return std::move(*result);
}

void expect_ok(std::expected<void, rsc::rl::SpecError> result,
               const char* what) {
  if (!result) {
    TORCH_CHECK(false, what, ": ", rsc::rl::format_spec_error(result.error()));
  }
}

std::string py_type_name(PyObject* obj) {
  if (obj == nullptr) return "<null>";
  PyTypeObject* type = Py_TYPE(obj);
  return type != nullptr && type->tp_name != nullptr ? type->tp_name
                                                     : "<unknown>";
}

std::string unicode_string(PyObject* obj, const std::string& path) {
  Py_ssize_t size = 0;
  const char* text = PyUnicode_AsUTF8AndSize(obj, &size);
  if (text == nullptr) {
    PyErr_Clear();
    TORCH_CHECK(false, path, ": string is not valid UTF-8");
    return {};
  }
  return std::string(text, static_cast<size_t>(size));
}

std::string schema_index_path(const std::string& base, size_t index) {
  return base + "[" + std::to_string(index) + "]";
}

std::string schema_join_names(const std::vector<const char*>& names) {
  std::string out;
  for (size_t i = 0; i < names.size(); ++i) {
    if (i != 0) out += ", ";
    out += names[i];
  }
  return out;
}

py::object schema_to_dict(py::handle obj, const char* name) {
  if (PyDict_Check(obj.ptr())) {
    return py::reinterpret_borrow<py::object>(obj);
  }
  if (py::hasattr(obj, "to_dict")) {
    py::object fn = obj.attr("to_dict");
    TORCH_CHECK(PyCallable_Check(fn.ptr()), name, ".to_dict must be callable");
    py::object result = fn();
    TORCH_CHECK(PyDict_Check(result.ptr()), name,
                ".to_dict() must return a dict, got ",
                py_type_name(result.ptr()));
    return result;
  }
  TORCH_CHECK(false, name,
              " must be a dict or a schema object providing to_dict(), got ",
              py_type_name(obj.ptr()));
  return {};
}

class SchemaDict {
 public:
  SchemaDict(py::handle obj, std::string path,
             std::initializer_list<const char*> allowed)
      : path_(std::move(path)), allowed_(allowed) {
    TORCH_CHECK(PyDict_Check(obj.ptr()), path_, ": expected dict, got ",
                py_type_name(obj.ptr()));
    dict_ = py::reinterpret_borrow<py::object>(obj);
    validate_keys();
  }

  py::object at(const char* key) const {
    PyObject* value = PyDict_GetItemString(dict_.ptr(), key);
    TORCH_CHECK(value != nullptr, path_, ": missing required key '", key, "'");
    return py::reinterpret_borrow<py::object>(value);
  }

  std::string child(const char* key) const { return path_ + "." + key; }
  const std::string& path() const { return path_; }

 private:
  void validate_keys() const {
    PyObject* key = nullptr;
    PyObject* value = nullptr;
    Py_ssize_t pos = 0;
    while (PyDict_Next(dict_.ptr(), &pos, &key, &value)) {
      (void)value;
      TORCH_CHECK(PyUnicode_Check(key), path_,
                  ": dictionary keys must be str, got ", py_type_name(key));
      const std::string name = unicode_string(key, path_);
      bool known = false;
      for (const char* allowed : allowed_) {
        if (name == allowed) {
          known = true;
          break;
        }
      }
      TORCH_CHECK(known, path_, ": unknown key '", name,
                  "' (allowed: ", schema_join_names(allowed_), ")");
    }
    for (const char* allowed : allowed_) {
      TORCH_CHECK(PyDict_GetItemString(dict_.ptr(), allowed) != nullptr, path_,
                  ": missing required key '", allowed, "'");
    }
  }

  py::object dict_;
  std::string path_;
  std::vector<const char*> allowed_;
};

py::object schema_list_item(const py::list& list, size_t index) {
  return py::reinterpret_borrow<py::object>(
      PyList_GET_ITEM(list.ptr(), static_cast<Py_ssize_t>(index)));
}

std::string schema_string(py::handle obj, const std::string& path) {
  TORCH_CHECK(PyUnicode_Check(obj.ptr()), path, ": expected str, got ",
              py_type_name(obj.ptr()));
  return unicode_string(obj.ptr(), path);
}

bool schema_bool(py::handle obj, const std::string& path) {
  TORCH_CHECK(PyBool_Check(obj.ptr()), path, ": expected bool, got ",
              py_type_name(obj.ptr()));
  return obj.ptr() == Py_True;
}

int64_t schema_int(py::handle obj, const std::string& path, int64_t lo,
                   int64_t hi) {
  TORCH_CHECK(PyLong_Check(obj.ptr()) && !PyBool_Check(obj.ptr()), path,
              ": expected int, got ", py_type_name(obj.ptr()));
  int overflow = 0;
  const long long value = PyLong_AsLongLongAndOverflow(obj.ptr(), &overflow);
  if (PyErr_Occurred() != nullptr) {
    PyErr_Clear();
    TORCH_CHECK(false, path, ": int value is not representable");
    return 0;
  }
  TORCH_CHECK(overflow == 0 && value >= lo && value <= hi, path,
              ": int value out of range [", lo, ", ", hi, "]");
  return static_cast<int64_t>(value);
}

int32_t schema_int32(py::handle obj, const std::string& path) {
  return static_cast<int32_t>(schema_int(obj, path,
                                         std::numeric_limits<int32_t>::min(),
                                         std::numeric_limits<int32_t>::max()));
}

uint32_t schema_uint32(py::handle obj, const std::string& path) {
  return static_cast<uint32_t>(
      schema_int(obj, path, 0, std::numeric_limits<uint32_t>::max()));
}

float schema_float(py::handle obj, const std::string& path) {
  const bool is_number = PyFloat_Check(obj.ptr()) ||
                         (PyLong_Check(obj.ptr()) && !PyBool_Check(obj.ptr()));
  TORCH_CHECK(is_number, path, ": expected number (int or float), got ",
              py_type_name(obj.ptr()));
  const double value = PyFloat_AsDouble(obj.ptr());
  if (PyErr_Occurred() != nullptr) {
    PyErr_Clear();
    TORCH_CHECK(false, path, ": number cannot be converted to float");
    return 0.0f;
  }
  return static_cast<float>(value);
}

py::list schema_list(py::handle obj, const std::string& path) {
  TORCH_CHECK(PyList_Check(obj.ptr()), path, ": expected list, got ",
              py_type_name(obj.ptr()));
  return py::reinterpret_borrow<py::list>(obj);
}

template <size_t N>
void schema_float_array(py::handle obj, const std::string& path,
                        const char* what, std::array<float, N>& out) {
  const py::list items = schema_list(obj, path);
  const size_t count = static_cast<size_t>(items.size());
  TORCH_CHECK(count == N, path, ": ", what, " must have exactly ", N,
              " elements, got ", count);
  for (size_t i = 0; i < N; ++i) {
    out[i] =
        schema_float(schema_list_item(items, i), schema_index_path(path, i));
  }
}

template <size_t N>
void schema_int32_array(py::handle obj, const std::string& path,
                        const char* what, std::array<int32_t, N>& out) {
  const py::list items = schema_list(obj, path);
  const size_t count = static_cast<size_t>(items.size());
  TORCH_CHECK(count == N, path, ": ", what, " must have exactly ", N,
              " elements, got ", count);
  for (size_t i = 0; i < N; ++i) {
    out[i] =
        schema_int32(schema_list_item(items, i), schema_index_path(path, i));
  }
}

template <typename E>
struct EnumChoice {
  E value;
  const char* canonical;
  const char* enumerator;
};

template <typename E, size_t N>
std::string enum_choice_names(const EnumChoice<E> (&choices)[N]) {
  std::vector<const char*> names;
  names.reserve(N);
  for (const EnumChoice<E>& choice : choices) names.push_back(choice.canonical);
  return schema_join_names(names);
}

template <typename E, size_t N>
E schema_enum(py::handle obj, const std::string& path, const char* what,
              const EnumChoice<E> (&choices)[N]) {
  if (PyUnicode_Check(obj.ptr())) {
    const std::string text = schema_string(obj, path);
    for (const EnumChoice<E>& choice : choices) {
      if (text == choice.canonical || text == choice.enumerator) {
        return choice.value;
      }
      if (choice.enumerator[0] == 'k' && text == choice.enumerator + 1) {
        return choice.value;
      }
    }
    TORCH_CHECK(false, path, ": unknown ", what, " '", text,
                "' (expected one of: ", enum_choice_names(choices), ")");
  } else if (PyLong_Check(obj.ptr()) && !PyBool_Check(obj.ptr())) {
    const int64_t raw =
        schema_int(obj, path, std::numeric_limits<int32_t>::min(),
                   std::numeric_limits<int32_t>::max());
    for (const EnumChoice<E>& choice : choices) {
      if (static_cast<int64_t>(choice.value) == raw) return choice.value;
    }
    TORCH_CHECK(false, path, ": unknown ", what, " integer ", raw,
                " (expected one of: ", enum_choice_names(choices), ")");
  } else {
    TORCH_CHECK(false, path, ": expected ", what, " name (str) or int, got ",
                py_type_name(obj.ptr()));
  }
  return choices[0].value;
}

struct FlagChoice {
  uint32_t bit;
  const char* canonical;
  const char* enumerator;
};

template <size_t N>
std::string flag_choice_names(const FlagChoice (&choices)[N]) {
  std::vector<const char*> names;
  names.reserve(N);
  for (const FlagChoice& choice : choices) names.push_back(choice.canonical);
  return schema_join_names(names);
}

template <size_t N>
uint32_t schema_flag_mask(py::handle obj, const std::string& path,
                          const char* what, const FlagChoice (&choices)[N]) {
  if (PyLong_Check(obj.ptr()) && !PyBool_Check(obj.ptr())) {
    return schema_uint32(obj, path);
  }
  if (PyList_Check(obj.ptr())) {
    const py::list items = schema_list(obj, path);
    const size_t count = static_cast<size_t>(items.size());
    uint32_t mask = 0;
    for (size_t i = 0; i < count; ++i) {
      const std::string item_path = schema_index_path(path, i);
      const std::string text =
          schema_string(schema_list_item(items, i), item_path);
      bool found = false;
      for (const FlagChoice& choice : choices) {
        if (text == choice.canonical || text == choice.enumerator ||
            (choice.enumerator[0] == 'k' && text == choice.enumerator + 1)) {
          mask |= choice.bit;
          found = true;
          break;
        }
      }
      TORCH_CHECK(found, item_path, ": unknown ", what, " '", text,
                  "' (expected one of: ", flag_choice_names(choices), ")");
    }
    return mask;
  }
  TORCH_CHECK(false, path, ": expected int bitmask or list of ", what,
              " names, got ", py_type_name(obj.ptr()));
  return 0;
}

ActionKind parse_action_kind(py::handle obj, const std::string& path) {
  static constexpr EnumChoice<ActionKind> kChoices[] = {
      {ActionKind::kContinuous8, "continuous8", "kContinuous8"},
      {ActionKind::kDiscreteLookup, "discrete_lookup", "kDiscreteLookup"}};
  return schema_enum(obj, path, "ActionKind", kChoices);
}

OutputLayout parse_output_layout(py::handle obj, const std::string& path) {
  static constexpr EnumChoice<OutputLayout> kChoices[] = {
      {OutputLayout::kScalarFlat, "scalar_flat", "kScalarFlat"},
      {OutputLayout::kEntityToken, "entity_token", "kEntityToken"},
      {OutputLayout::kPadToken, "pad_token", "kPadToken"},
      {OutputLayout::kActionHistory, "action_history", "kActionHistory"}};
  return schema_enum(obj, path, "OutputLayout", kChoices);
}

PlayerScope parse_player_scope(py::handle obj, const std::string& path) {
  static constexpr EnumChoice<PlayerScope> kChoices[] = {
      {PlayerScope::kShared, "shared", "kShared"},
      {PlayerScope::kPerPlayer, "per_player", "kPerPlayer"}};
  return schema_enum(obj, path, "PlayerScope", kChoices);
}

ObsFrame parse_obs_frame(py::handle obj, const std::string& path) {
  static constexpr EnumChoice<ObsFrame> kChoices[] = {
      {ObsFrame::kWorld, "world", "kWorld"},
      {ObsFrame::kTeamMirror, "team_mirror", "kTeamMirror"},
      {ObsFrame::kCarLocal3D, "car_local3d", "kCarLocal3D"},
      {ObsFrame::kYawLocal2D, "yaw_local2d", "kYawLocal2D"},
      {ObsFrame::kAnchorRelative, "anchor_relative", "kAnchorRelative"}};
  return schema_enum(obj, path, "ObsFrame", kChoices);
}

AnchorKind parse_anchor_kind(py::handle obj, const std::string& path) {
  static constexpr EnumChoice<AnchorKind> kChoices[] = {
      {AnchorKind::kBall, "ball", "kBall"},
      {AnchorKind::kBlueGoal, "blue_goal", "kBlueGoal"},
      {AnchorKind::kOrangeGoal, "orange_goal", "kOrangeGoal"},
      {AnchorKind::kSelfCar, "self_car", "kSelfCar"},
      {AnchorKind::kOpponentCar, "opponent_car", "kOpponentCar"}};
  return schema_enum(obj, path, "AnchorKind", kChoices);
}

ObsSource parse_obs_source(py::handle obj, const std::string& path) {
  static constexpr EnumChoice<ObsSource> kChoices[] = {
      {ObsSource::kSelfCar, "self_car", "kSelfCar"},
      {ObsSource::kOpponentCar, "opponent_car", "kOpponentCar"},
      {ObsSource::kCarSlot, "car_slot", "kCarSlot"},
      {ObsSource::kBall, "ball", "kBall"},
      {ObsSource::kBoostPad, "boost_pad", "kBoostPad"},
      {ObsSource::kEventContext, "event_context", "kEventContext"},
      {ObsSource::kPreviousAction, "previous_action", "kPreviousAction"},
      {ObsSource::kStaticConstant, "static_constant", "kStaticConstant"}};
  return schema_enum(obj, path, "ObsSource", kChoices);
}

ObsProperty parse_obs_property(py::handle obj, const std::string& path) {
  static constexpr EnumChoice<ObsProperty> kChoices[] = {
      {ObsProperty::kZero, "zero", "kZero"},
      {ObsProperty::kOne, "one", "kOne"},
      {ObsProperty::kPosX, "pos_x", "kPosX"},
      {ObsProperty::kPosY, "pos_y", "kPosY"},
      {ObsProperty::kPosZ, "pos_z", "kPosZ"},
      {ObsProperty::kVelX, "vel_x", "kVelX"},
      {ObsProperty::kVelY, "vel_y", "kVelY"},
      {ObsProperty::kVelZ, "vel_z", "kVelZ"},
      {ObsProperty::kAngVelX, "ang_vel_x", "kAngVelX"},
      {ObsProperty::kAngVelY, "ang_vel_y", "kAngVelY"},
      {ObsProperty::kAngVelZ, "ang_vel_z", "kAngVelZ"},
      {ObsProperty::kBasisForwardX, "basis_forward_x", "kBasisForwardX"},
      {ObsProperty::kBasisForwardY, "basis_forward_y", "kBasisForwardY"},
      {ObsProperty::kBasisForwardZ, "basis_forward_z", "kBasisForwardZ"},
      {ObsProperty::kBasisRightX, "basis_right_x", "kBasisRightX"},
      {ObsProperty::kBasisRightY, "basis_right_y", "kBasisRightY"},
      {ObsProperty::kBasisRightZ, "basis_right_z", "kBasisRightZ"},
      {ObsProperty::kBasisUpX, "basis_up_x", "kBasisUpX"},
      {ObsProperty::kBasisUpY, "basis_up_y", "kBasisUpY"},
      {ObsProperty::kBasisUpZ, "basis_up_z", "kBasisUpZ"},
      {ObsProperty::kBoost, "boost", "kBoost"},
      {ObsProperty::kOnGround, "on_ground", "kOnGround"},
      {ObsProperty::kDemoed, "demoed", "kDemoed"},
      {ObsProperty::kHasJump, "has_jump", "kHasJump"},
      {ObsProperty::kHasFlip, "has_flip", "kHasFlip"},
      {ObsProperty::kIsFlipping, "is_flipping", "kIsFlipping"},
      {ObsProperty::kIsJumping, "is_jumping", "kIsJumping"},
      {ObsProperty::kIsSupersonic, "is_supersonic", "kIsSupersonic"},
      {ObsProperty::kHasJumped, "has_jumped", "kHasJumped"},
      {ObsProperty::kHasFlipped, "has_flipped", "kHasFlipped"},
      {ObsProperty::kHasDoubleJumped, "has_double_jumped", "kHasDoubleJumped"},
      {ObsProperty::kWorldContact, "world_contact", "kWorldContact"},
      {ObsProperty::kAirTime, "air_time", "kAirTime"},
      {ObsProperty::kAirTimeSinceJump, "air_time_since_jump",
       "kAirTimeSinceJump"},
      {ObsProperty::kJumpTime, "jump_time", "kJumpTime"},
      {ObsProperty::kFlipTime, "flip_time", "kFlipTime"},
      {ObsProperty::kTimeSpentBoosting, "time_spent_boosting",
       "kTimeSpentBoosting"},
      {ObsProperty::kIsBoosting, "is_boosting", "kIsBoosting"},
      {ObsProperty::kHandbrake, "handbrake", "kHandbrake"},
      {ObsProperty::kRespawnTimer, "respawn_timer", "kRespawnTimer"},
      {ObsProperty::kBallPosX, "ball_pos_x", "kBallPosX"},
      {ObsProperty::kBallPosY, "ball_pos_y", "kBallPosY"},
      {ObsProperty::kBallPosZ, "ball_pos_z", "kBallPosZ"},
      {ObsProperty::kBallVelX, "ball_vel_x", "kBallVelX"},
      {ObsProperty::kBallVelY, "ball_vel_y", "kBallVelY"},
      {ObsProperty::kBallVelZ, "ball_vel_z", "kBallVelZ"},
      {ObsProperty::kBallAngVelX, "ball_ang_vel_x", "kBallAngVelX"},
      {ObsProperty::kBallAngVelY, "ball_ang_vel_y", "kBallAngVelY"},
      {ObsProperty::kBallAngVelZ, "ball_ang_vel_z", "kBallAngVelZ"},
      {ObsProperty::kPadCooldown, "pad_cooldown", "kPadCooldown"},
      {ObsProperty::kPadActive, "pad_active", "kPadActive"},
      {ObsProperty::kPadSize, "pad_size", "kPadSize"},
      {ObsProperty::kPadPosX, "pad_pos_x", "kPadPosX"},
      {ObsProperty::kPadPosY, "pad_pos_y", "kPadPosY"},
      {ObsProperty::kPadPosZ, "pad_pos_z", "kPadPosZ"},
      {ObsProperty::kEpisodeStep, "episode_step", "kEpisodeStep"},
      {ObsProperty::kStepsSinceTouch, "steps_since_touch", "kStepsSinceTouch"},
      {ObsProperty::kIsBlue, "is_blue", "kIsBlue"},
      {ObsProperty::kIsOrange, "is_orange", "kIsOrange"},
      {ObsProperty::kPrevAction0, "prev_action_0", "kPrevAction0"},
      {ObsProperty::kPrevAction1, "prev_action_1", "kPrevAction1"},
      {ObsProperty::kPrevAction2, "prev_action_2", "kPrevAction2"},
      {ObsProperty::kPrevAction3, "prev_action_3", "kPrevAction3"},
      {ObsProperty::kPrevAction4, "prev_action_4", "kPrevAction4"},
      {ObsProperty::kPrevAction5, "prev_action_5", "kPrevAction5"},
      {ObsProperty::kPrevAction6, "prev_action_6", "kPrevAction6"},
      {ObsProperty::kPrevAction7, "prev_action_7", "kPrevAction7"}};
  return schema_enum(obj, path, "ObsProperty", kChoices);
}

TokenEntity parse_token_entity(py::handle obj, const std::string& path) {
  static constexpr EnumChoice<TokenEntity> kChoices[] = {
      {TokenEntity::kZeroPad, "zero_pad", "kZeroPad"},
      {TokenEntity::kSelfCar, "self_car", "kSelfCar"},
      {TokenEntity::kOpponentCar, "opponent_car", "kOpponentCar"},
      {TokenEntity::kCarSlot, "car_slot", "kCarSlot"},
      {TokenEntity::kBall, "ball", "kBall"},
      {TokenEntity::kBoostPad, "boost_pad", "kBoostPad"}};
  return schema_enum(obj, path, "TokenEntity", kChoices);
}

PadTokenLayout parse_pad_layout(py::handle obj, const std::string& path) {
  static constexpr EnumChoice<PadTokenLayout> kChoices[] = {
      {PadTokenLayout::kCooldownActiveSize, "cooldown_active_size",
       "kCooldownActiveSize"},
      {PadTokenLayout::kPositionCooldownActiveSize,
       "position_cooldown_active_size", "kPositionCooldownActiveSize"}};
  return schema_enum(obj, path, "PadTokenLayout", kChoices);
}

RewardKind parse_reward_kind(py::handle obj, const std::string& path) {
  static constexpr EnumChoice<RewardKind> kChoices[] = {
      {RewardKind::kGoalEvent, "goal_event", "kGoalEvent"},
      {RewardKind::kBallVelocityToGoal, "ball_velocity_to_goal",
       "kBallVelocityToGoal"},
      {RewardKind::kTouchEvent, "touch_event", "kTouchEvent"},
      {RewardKind::kBoostPickup, "boost_pickup", "kBoostPickup"},
      {RewardKind::kBoostBurnPenalty, "boost_burn_penalty",
       "kBoostBurnPenalty"},
      {RewardKind::kZonePosition, "zone_position", "kZonePosition"},
      {RewardKind::kSlowBallWhiff, "slow_ball_whiff", "kSlowBallWhiff"},
      {RewardKind::kEventCount, "event_count", "kEventCount"},
      {RewardKind::kStateDifference, "state_difference", "kStateDifference"},
      {RewardKind::kDistanceCondition, "distance_condition",
       "kDistanceCondition"},
      {RewardKind::kConstant, "constant", "kConstant"},
      {RewardKind::kPlayerToBall, "player_to_ball", "kPlayerToBall"},
      {RewardKind::kActionCost, "action_cost", "kActionCost"}};
  return schema_enum(obj, path, "RewardKind", kChoices);
}

RewardTarget parse_reward_target(py::handle obj, const std::string& path) {
  static constexpr EnumChoice<RewardTarget> kChoices[] = {
      {RewardTarget::kBlue, "blue", "kBlue"},
      {RewardTarget::kOrange, "orange", "kOrange"},
      {RewardTarget::kBoth, "both", "kBoth"},
      {RewardTarget::kZeroSum, "zero_sum", "kZeroSum"}};
  return schema_enum(obj, path, "RewardTarget", kChoices);
}

RewardConditionKind parse_reward_condition_kind(py::handle obj,
                                                const std::string& path) {
  static constexpr EnumChoice<RewardConditionKind> kChoices[] = {
      {RewardConditionKind::kAlways, "always", "kAlways"},
      {RewardConditionKind::kBallAboveHeight, "ball_above_height",
       "kBallAboveHeight"},
      {RewardConditionKind::kBallBelowHeight, "ball_below_height",
       "kBallBelowHeight"},
      {RewardConditionKind::kBallSpeedAbove, "ball_speed_above",
       "kBallSpeedAbove"},
      {RewardConditionKind::kBallSpeedBelow, "ball_speed_below",
       "kBallSpeedBelow"},
      {RewardConditionKind::kCarAirborne, "car_airborne", "kCarAirborne"},
      {RewardConditionKind::kCarOnGround, "car_on_ground", "kCarOnGround"},
      {RewardConditionKind::kCarIsFlipping, "car_is_flipping",
       "kCarIsFlipping"},
      {RewardConditionKind::kTouchedBall, "touched_ball", "kTouchedBall"},
      {RewardConditionKind::kNoTouch, "no_touch", "kNoTouch"}};
  return schema_enum(obj, path, "RewardConditionKind", kChoices);
}

ResetKind parse_reset_kind(py::handle obj, const std::string& path) {
  static constexpr EnumChoice<ResetKind> kChoices[] = {
      {ResetKind::kKickoff, "kickoff", "kKickoff"},
      {ResetKind::kAerial, "aerial", "kAerial"},
      {ResetKind::kBackboard, "backboard", "kBackboard"},
      {ResetKind::kSlowBall, "slow_ball", "kSlowBall"},
      {ResetKind::kCorner, "corner", "kCorner"},
      {ResetKind::kRoofBall, "roof_ball", "kRoofBall"}};
  return schema_enum(obj, path, "ResetKind", kChoices);
}

uint32_t parse_obs_field_flags(py::handle obj, const std::string& path) {
  static constexpr FlagChoice kChoices[] = {
      {static_cast<uint32_t>(kObsFieldNone), "none", "kObsFieldNone"},
      {static_cast<uint32_t>(kObsFieldMirror), "mirror", "kObsFieldMirror"},
      {static_cast<uint32_t>(kObsFieldMask), "mask", "kObsFieldMask"}};
  return schema_flag_mask(obj, path, "ObsFieldFlag", kChoices);
}

uint32_t parse_reward_modifier_mask(py::handle obj, const std::string& path) {
  static constexpr FlagChoice kChoices[] = {
      {static_cast<uint32_t>(kRewardModNone), "none", "kRewardModNone"},
      {static_cast<uint32_t>(kRewardModAerial), "aerial", "kRewardModAerial"},
      {static_cast<uint32_t>(kRewardModBackboard), "backboard",
       "kRewardModBackboard"},
      {static_cast<uint32_t>(kRewardModDirection), "direction",
       "kRewardModDirection"},
      {static_cast<uint32_t>(kRewardModOwnHalf), "own_half",
       "kRewardModOwnHalf"},
      {static_cast<uint32_t>(kRewardModGoalSide), "goal_side",
       "kRewardModGoalSide"},
      {static_cast<uint32_t>(kRewardModBoostBurn), "boost_burn",
       "kRewardModBoostBurn"},
      {static_cast<uint32_t>(kRewardModFlipWhiff), "flip_whiff",
       "kRewardModFlipWhiff"},
      {static_cast<uint32_t>(kRewardModEventEdge), "event_edge",
       "kRewardModEventEdge"},
      {static_cast<uint32_t>(kRewardModActionAbsolute), "action_absolute",
       "kRewardModActionAbsolute"},
      {static_cast<uint32_t>(kRewardModTeamOrient), "team_orient",
       "kRewardModTeamOrient"},
      {static_cast<uint32_t>(kRewardModInvertCondition), "invert_condition",
       "kRewardModInvertCondition"},
      {static_cast<uint32_t>(kRewardModTouchSnapshot), "touch_snapshot",
       "kRewardModTouchSnapshot"},
      {static_cast<uint32_t>(kAllRewardModifiers), "all",
       "kAllRewardModifiers"}};
  return schema_flag_mask(obj, path, "RewardModifier", kChoices);
}

ActionSpec parse_action_spec(py::handle obj, const std::string& path) {
  SchemaDict d(obj, path, {"kind", "rows"});
  ActionSpec out;
  out.kind = parse_action_kind(d.at("kind"), d.child("kind"));
  out.rows = schema_int32(d.at("rows"), d.child("rows"));
  return out;
}

OutputDimension parse_output_dimension(py::handle obj,
                                       const std::string& path) {
  SchemaDict d(obj, path, {"rank", "sizes"});
  OutputDimension out;
  out.rank = schema_int32(d.at("rank"), d.child("rank"));
  const std::string sizes_path = d.child("sizes");
  const py::list sizes = schema_list(d.at("sizes"), sizes_path);
  const size_t count = static_cast<size_t>(sizes.size());
  if (out.rank >= 0 && out.rank <= kMaxOutputRank) {
    TORCH_CHECK(count == static_cast<size_t>(out.rank), sizes_path,
                ": expected ", out.rank, " sizes for rank, got ", count);
  } else {
    TORCH_CHECK(count <= out.sizes.size(), sizes_path, ": expected at most ",
                out.sizes.size(), " sizes, got ", count);
  }
  for (size_t i = 0; i < count && i < out.sizes.size(); ++i) {
    out.sizes[i] = schema_int32(schema_list_item(sizes, i),
                                schema_index_path(sizes_path, i));
  }
  return out;
}

OutputSpec parse_output_spec(py::handle obj, const std::string& path) {
  SchemaDict d(obj, path, {"name", "layout", "shape"});
  OutputSpec out;
  out.name = schema_string(d.at("name"), d.child("name"));
  out.layout = parse_output_layout(d.at("layout"), d.child("layout"));
  out.shape = parse_output_dimension(d.at("shape"), d.child("shape"));
  return out;
}

ObsField parse_obs_field(py::handle obj, const std::string& path) {
  SchemaDict d(obj, path,
               {"source", "property", "slot", "scale", "bias", "flags"});
  ObsField out;
  out.source = parse_obs_source(d.at("source"), d.child("source"));
  out.property = parse_obs_property(d.at("property"), d.child("property"));
  out.slot = schema_int32(d.at("slot"), d.child("slot"));
  out.scale = schema_float(d.at("scale"), d.child("scale"));
  out.bias = schema_float(d.at("bias"), d.child("bias"));
  out.flags = parse_obs_field_flags(d.at("flags"), d.child("flags"));
  return out;
}

std::vector<ObsField> parse_obs_fields(py::handle obj,
                                       const std::string& path) {
  const py::list items = schema_list(obj, path);
  const size_t count = static_cast<size_t>(items.size());
  std::vector<ObsField> out;
  out.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    out.push_back(parse_obs_field(schema_list_item(items, i),
                                  schema_index_path(path, i)));
  }
  return out;
}

ScalarBlockSection parse_scalar_section(py::handle obj,
                                        const std::string& path) {
  SchemaDict d(obj, path,
               {"kind", "output_id", "start_offset", "scope", "team_mirror",
                "frame", "anchor", "fields"});
  ScalarBlockSection out;
  out.output_id = schema_int32(d.at("output_id"), d.child("output_id"));
  out.start_offset =
      schema_int32(d.at("start_offset"), d.child("start_offset"));
  out.scope = parse_player_scope(d.at("scope"), d.child("scope"));
  out.team_mirror = schema_bool(d.at("team_mirror"), d.child("team_mirror"));
  out.frame = parse_obs_frame(d.at("frame"), d.child("frame"));
  out.anchor = parse_anchor_kind(d.at("anchor"), d.child("anchor"));
  out.fields = parse_obs_fields(d.at("fields"), d.child("fields"));
  return out;
}

EntityTokenRow parse_entity_token_row(py::handle obj, const std::string& path) {
  SchemaDict d(obj, path, {"entity", "slot", "fields"});
  EntityTokenRow out;
  out.entity = parse_token_entity(d.at("entity"), d.child("entity"));
  out.slot = schema_int32(d.at("slot"), d.child("slot"));
  out.fields = parse_obs_fields(d.at("fields"), d.child("fields"));
  return out;
}

EntityTokenSection parse_entity_section(py::handle obj,
                                        const std::string& path) {
  SchemaDict d(obj, path,
               {"kind", "output_id", "token_count", "features_per_token",
                "scope", "team_mirror", "frame", "anchor", "tokens"});
  EntityTokenSection out;
  out.output_id = schema_int32(d.at("output_id"), d.child("output_id"));
  out.token_count = schema_int32(d.at("token_count"), d.child("token_count"));
  out.features_per_token =
      schema_int32(d.at("features_per_token"), d.child("features_per_token"));
  out.scope = parse_player_scope(d.at("scope"), d.child("scope"));
  out.team_mirror = schema_bool(d.at("team_mirror"), d.child("team_mirror"));
  out.frame = parse_obs_frame(d.at("frame"), d.child("frame"));
  out.anchor = parse_anchor_kind(d.at("anchor"), d.child("anchor"));
  const std::string tokens_path = d.child("tokens");
  const py::list tokens = schema_list(d.at("tokens"), tokens_path);
  const size_t count = static_cast<size_t>(tokens.size());
  out.tokens.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    out.tokens.push_back(parse_entity_token_row(
        schema_list_item(tokens, i), schema_index_path(tokens_path, i)));
  }
  return out;
}

PadTokenSection parse_pad_section(py::handle obj, const std::string& path) {
  SchemaDict d(
      obj, path,
      {"kind", "output_id", "pad_order", "feature_count", "layout", "scope"});
  PadTokenSection out;
  out.output_id = schema_int32(d.at("output_id"), d.child("output_id"));
  schema_int32_array(d.at("pad_order"), d.child("pad_order"), "pad_order",
                     out.pad_order);
  out.feature_count =
      schema_int32(d.at("feature_count"), d.child("feature_count"));
  out.layout = parse_pad_layout(d.at("layout"), d.child("layout"));
  out.scope = parse_player_scope(d.at("scope"), d.child("scope"));
  return out;
}

ActionHistorySection parse_history_section(py::handle obj,
                                           const std::string& path) {
  SchemaDict d(obj, path,
               {"kind", "output_id", "start_offset", "lags", "action_width",
                "scope", "reset_on_done"});
  ActionHistorySection out;
  out.output_id = schema_int32(d.at("output_id"), d.child("output_id"));
  out.start_offset =
      schema_int32(d.at("start_offset"), d.child("start_offset"));
  out.lags = schema_int32(d.at("lags"), d.child("lags"));
  out.action_width =
      schema_int32(d.at("action_width"), d.child("action_width"));
  out.scope = parse_player_scope(d.at("scope"), d.child("scope"));
  out.reset_on_done =
      schema_bool(d.at("reset_on_done"), d.child("reset_on_done"));
  return out;
}

ObsSection parse_obs_section(py::handle obj, const std::string& path) {
  TORCH_CHECK(PyDict_Check(obj.ptr()), path, ": expected dict, got ",
              py_type_name(obj.ptr()));
  PyObject* kind_value = PyDict_GetItemString(obj.ptr(), "kind");
  TORCH_CHECK(kind_value != nullptr, path,
              ": missing required key 'kind' (section discriminator)");
  const std::string kind_path = path + ".kind";
  const std::string text =
      schema_string(py::reinterpret_borrow<py::object>(kind_value), kind_path);
  if (text == "scalar" || text == "scalar_block" ||
      text == "scalar_block_section") {
    return parse_scalar_section(obj, path);
  }
  if (text == "entity_token" || text == "entity" ||
      text == "entity_token_section") {
    return parse_entity_section(obj, path);
  }
  if (text == "pad_token" || text == "pad" || text == "pad_token_section") {
    return parse_pad_section(obj, path);
  }
  if (text == "action_history" || text == "history" ||
      text == "action_history_section") {
    return parse_history_section(obj, path);
  }
  TORCH_CHECK(false, kind_path, ": unknown section kind '", text,
              "' (expected scalar, entity_token, pad_token or action_history)");
  return ScalarBlockSection{};
}

ObsSpec parse_obs_spec(py::handle obj, const std::string& path) {
  SchemaDict d(obj, path, {"outputs", "sections", "general_history_words"});
  ObsSpec out;
  out.general_history_words = schema_int32(d.at("general_history_words"),
                                           d.child("general_history_words"));
  const std::string outputs_path = d.child("outputs");
  const py::list outputs = schema_list(d.at("outputs"), outputs_path);
  const size_t output_count = static_cast<size_t>(outputs.size());
  out.outputs.reserve(output_count);
  for (size_t i = 0; i < output_count; ++i) {
    out.outputs.push_back(parse_output_spec(
        schema_list_item(outputs, i), schema_index_path(outputs_path, i)));
  }
  const std::string sections_path = d.child("sections");
  const py::list sections = schema_list(d.at("sections"), sections_path);
  const size_t section_count = static_cast<size_t>(sections.size());
  out.sections.reserve(section_count);
  for (size_t i = 0; i < section_count; ++i) {
    out.sections.emplace_back(parse_obs_section(
        schema_list_item(sections, i), schema_index_path(sections_path, i)));
  }
  return out;
}

RewardCondition parse_reward_condition(py::handle obj,
                                       const std::string& path) {
  SchemaDict d(obj, path, {"kind", "threshold"});
  RewardCondition out;
  out.kind = parse_reward_condition_kind(d.at("kind"), d.child("kind"));
  out.threshold = schema_float(d.at("threshold"), d.child("threshold"));
  return out;
}

RewardTerm parse_reward_term(py::handle obj, const std::string& path) {
  SchemaDict d(
      obj, path,
      {"kind", "target", "weight", "params", "conditions", "modifier_mask"});
  RewardTerm out;
  out.kind = parse_reward_kind(d.at("kind"), d.child("kind"));
  out.target = parse_reward_target(d.at("target"), d.child("target"));
  out.weight = schema_float(d.at("weight"), d.child("weight"));
  schema_float_array(d.at("params"), d.child("params"), "params", out.params);
  const std::string conditions_path = d.child("conditions");
  const py::list conditions = schema_list(d.at("conditions"), conditions_path);
  const size_t count = static_cast<size_t>(conditions.size());
  out.conditions.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    out.conditions.push_back(
        parse_reward_condition(schema_list_item(conditions, i),
                               schema_index_path(conditions_path, i)));
  }
  out.modifier_mask = parse_reward_modifier_mask(d.at("modifier_mask"),
                                                 d.child("modifier_mask"));
  return out;
}

RewardSpec parse_reward_spec(py::handle obj, const std::string& path) {
  SchemaDict d(obj, path, {"terms"});
  RewardSpec out;
  const std::string terms_path = d.child("terms");
  const py::list terms = schema_list(d.at("terms"), terms_path);
  const size_t count = static_cast<size_t>(terms.size());
  out.terms.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    out.terms.push_back(parse_reward_term(schema_list_item(terms, i),
                                          schema_index_path(terms_path, i)));
  }
  return out;
}

ResetScenario parse_reset_scenario(py::handle obj, const std::string& path) {
  SchemaDict d(obj, path, {"name", "kind", "weight", "params"});
  ResetScenario out;
  out.name = schema_string(d.at("name"), d.child("name"));
  out.kind = parse_reset_kind(d.at("kind"), d.child("kind"));
  out.weight = schema_float(d.at("weight"), d.child("weight"));
  schema_float_array(d.at("params"), d.child("params"), "params", out.params);
  return out;
}

ResetSpec parse_reset_spec(py::handle obj, const std::string& path) {
  SchemaDict d(obj, path, {"scenarios"});
  ResetSpec out;
  const std::string scenarios_path = d.child("scenarios");
  const py::list scenarios = schema_list(d.at("scenarios"), scenarios_path);
  const size_t count = static_cast<size_t>(scenarios.size());
  out.scenarios.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    out.scenarios.push_back(parse_reset_scenario(
        schema_list_item(scenarios, i), schema_index_path(scenarios_path, i)));
  }
  return out;
}

std::optional<ObsSpec> parse_optional_obs_spec(py::handle obj) {
  if (obj.is_none()) return std::nullopt;
  return parse_obs_spec(schema_to_dict(obj, "obs_spec"), "obs_spec");
}

std::optional<RewardSpec> parse_optional_reward_spec(py::handle obj) {
  if (obj.is_none()) return std::nullopt;
  return parse_reward_spec(schema_to_dict(obj, "reward_spec"), "reward_spec");
}

std::optional<ResetSpec> parse_optional_reset_spec(py::handle obj) {
  if (obj.is_none()) return std::nullopt;
  return parse_reset_spec(schema_to_dict(obj, "reset_spec"), "reset_spec");
}

std::optional<ActionSpec> parse_optional_action_spec(py::handle obj) {
  if (obj.is_none()) return std::nullopt;
  return parse_action_spec(schema_to_dict(obj, "action_spec"), "action_spec");
}

rsc::ZoneTable upload_zone(const rsc::ZoneLists& lists,
                           const torch::Device& device,
                           torch::Tensor& cells, torch::Tensor& tris) {
  cells = upload(lists.cells, device);
  tris = upload(lists.tris, device);
  rsc::ZoneTable zone = lists.shape;
  zone.cells = device_ptr<uint32_t>(cells);
  zone.tris = device_ptr<uint16_t>(tris);
  return zone;
}

struct GeometryBuffers {
  rsc::env::Shared shared;
  torch::Tensor tris, edges, tri_local, leaves, subtrees, meshes;
  torch::Tensor cell_mask, static_lo, static_hi, perm, layout;
  torch::Tensor grid_offsets, grid_tris, grid_mesh_offsets;
  torch::Tensor ray_cells, ray_tris, ball_cells, ball_tris;
  torch::Tensor car_cells, car_tris;

  void init(const std::string& soccar_dir, const std::string& physics,
            const torch::Device& device) {
    TORCH_CHECK(physics == "rocketsim" || physics == "real_game",
                "unknown physics '", physics,
                "' (expected rocketsim or real_game)");
    if (physics == "real_game") rsc::car::enable_real_game(shared.cfg);
    auto meshes_cpu = rsc::load_arena_meshes(soccar_dir);
    TORCH_CHECK(meshes_cpu.has_value(), "failed to load arena meshes from ",
                soccar_dir);
    const rsc::ArenaGeom geom = rsc::build_arena_geom(*meshes_cpu);
    const rsc::Broadphase bp = rsc::build_broadphase(*meshes_cpu);
    const rsc::ArenaGrid grid = rsc::build_arena_grid(geom);
    tris = upload(geom.tris, device);
    edges = upload(geom.edges, device);
    tri_local = upload(geom.tri_local, device);
    leaves = upload(geom.leaves, device);
    subtrees = upload(geom.subtrees, device);
    meshes = upload(geom.meshes, device);
    cell_mask = upload(bp.cell_mask, device);
    static_lo = upload(bp.static_lo, device);
    static_hi = upload(bp.static_hi, device);
    perm = upload(bp.quicksort_perm, device);
    layout =
        upload(std::vector<rsc::pads::PadLayout>{rsc::pads::make_pad_layout()},
               device);
    grid_offsets = upload(grid.cell_offsets, device);
    grid_tris = upload(grid.cell_tris, device);
    grid_mesh_offsets = upload(grid.mesh_tri_offsets, device);
    rsc::ArenaView& v = shared.arena;
    v.tris = device_ptr<rsc::Tri>(tris);
    v.edges = device_ptr<rsc::EdgeInfo>(edges);
    v.tri_local = device_ptr<int32_t>(tri_local);
    v.leaves = device_ptr<rsc::QBox>(leaves);
    v.subtrees = device_ptr<rsc::SubtreeRange>(subtrees);
    v.meshes = device_ptr<rsc::MeshQuant>(meshes);
    v.num_meshes = static_cast<int32_t>(geom.meshes.size());
    v.flat = geom.flat;
    for (int32_t i = 0; i < rsc::kNumFlatBoxes; ++i)
      v.flat_boxes[i] = geom.flat_boxes[i];
    v.grid = grid.view();
    v.grid.cell_offsets = device_ptr<uint32_t>(grid_offsets);
    v.grid.cell_tris = device_ptr<uint16_t>(grid_tris);
    v.grid.mesh_tri_offsets = device_ptr<int32_t>(grid_mesh_offsets);
    const auto zones = rsc::build_arena_zones(geom, shared.cfg);
    TORCH_CHECK(zones.has_value(), "arena zone tables overflow their packing");
    v.zones.ray = upload_zone(zones->ray, device, ray_cells, ray_tris);
    v.zones.ball = upload_zone(zones->ball, device, ball_cells, ball_tris);
    v.zones.car = upload_zone(zones->car, device, car_cells, car_tris);
    shared.bp = bp.params;
    shared.bp.cell_mask = device_ptr<uint32_t>(cell_mask);
    shared.bp.static_lo = device_ptr<rsc::Vec3>(static_lo);
    shared.bp.static_hi = device_ptr<rsc::Vec3>(static_hi);
    shared.bp.quicksort_perm = device_ptr<uint8_t>(perm);
    shared.layout = device_ptr<rsc::pads::PadLayout>(layout);
    rsc::env::fill_interior_boxes(shared, geom.tris.data(),
                                  static_cast<int32_t>(geom.tris.size()));
  }
};

ObsSpec select_obs_spec(const std::string& profile,
                        const std::optional<ObsSpec>& custom) {
  if (custom.has_value()) return *custom;
  if (profile == "raw_flat") return rsc::rl::make_raw_flat_obs_spec();
  if (profile == "nexto") return rsc::rl::make_nexto_obs_spec();
  if (profile == "nexto_packed") return rsc::rl::make_nexto_packed_obs_spec();
  TORCH_CHECK(false, "unknown obs_profile '", profile,
              "' (expected raw_flat, nexto or nexto_packed)");
  return ObsSpec{};
}

RewardSpec select_reward_spec(const std::string& profile,
                              const std::optional<RewardSpec>& custom) {
  if (custom.has_value()) return *custom;
  if (profile == "nexto") return rsc::rl::make_nexto_reward_spec();
  if (profile == "zero") return rsc::rl::RewardSpec{};
  TORCH_CHECK(false, "unknown reward_profile '", profile,
              "' (expected nexto or zero)");
  return RewardSpec{};
}

ResetSpec select_reset_spec(const std::string& profile,
                            const std::optional<ResetSpec>& custom) {
  if (custom.has_value()) return *custom;
  if (profile == "default") return rsc::rl::make_default_reset_spec();
  if (profile == "none") return rsc::rl::ResetSpec{};
  TORCH_CHECK(false, "unknown reset_profile '", profile,
              "' (expected default or none)");
  return ResetSpec{};
}

ActionSpec select_action_spec(const std::string& profile,
                              const std::optional<ActionSpec>& custom,
                              bool discrete, int32_t action_rows) {
  if (custom.has_value()) return *custom;
  if (profile == "continuous") {
    TORCH_CHECK(!discrete && action_rows == 0,
                "continuous action_profile cannot use a discrete table");
    return rsc::rl::make_continuous_action_spec();
  }
  if (profile == "discrete") {
    TORCH_CHECK(discrete && action_rows >= 1,
                "discrete action_profile requires action_table");
    return rsc::rl::make_discrete_lookup_action_spec(action_rows);
  }
  TORCH_CHECK(false, "unknown action_profile '", profile,
              "' (expected continuous or discrete)");
  return ActionSpec{};
}

class TrainStepper {
 public:
  TrainStepper(const std::string& soccar_dir, int64_t count,
               int64_t device_index, int64_t seed,
               const std::string& obs_profile,
               const std::string& reward_profile,
               const std::string& reset_profile,
               const std::string& action_profile, py::object action_table,
               int64_t ticks, int64_t max_episode_steps,
               int64_t max_steps_since_touch, bool collect_final_obs,
               py::object obs_spec, py::object reward_spec,
               py::object reset_spec, py::object action_spec,
               const std::string& physics)
      : count_(count),
        count32_(static_cast<int32_t>(count)),
        seed_(static_cast<uint32_t>(seed)),
        device_(torch::kCUDA, static_cast<c10::DeviceIndex>(device_index)) {
    TORCH_CHECK(count > 0 && count <= std::numeric_limits<int32_t>::max(),
                "count must be positive and fit in int32");
    const std::optional<ObsSpec> custom_obs = parse_optional_obs_spec(obs_spec);
    const std::optional<RewardSpec> custom_reward =
        parse_optional_reward_spec(reward_spec);
    const std::optional<ResetSpec> custom_reset =
        parse_optional_reset_spec(reset_spec);
    const std::optional<ActionSpec> custom_action =
        parse_optional_action_spec(action_spec);
    geom_.init(soccar_dir, physics, device_);
    init_action_table(action_profile, custom_action, action_table);
    configure(obs_profile, reward_profile, reset_profile, action_profile,
              custom_obs, custom_reward, custom_reset, custom_action, ticks,
              max_episode_steps, max_steps_since_touch, collect_final_obs);
    init_runtime_buffers();
    reset(py::none(), py::none());
  }

  ~TrainStepper() { release_graphs(); }

  TrainStepper(const TrainStepper&) = delete;
  TrainStepper& operator=(const TrainStepper&) = delete;

  void reset(py::object mask_obj, py::object seed_obj) {
    const uint8_t* mask_ptr = nullptr;
    torch::Tensor mask_u8;
    if (!mask_obj.is_none()) {
      mask_u8 = mask_obj.cast<torch::Tensor>();
      TORCH_CHECK(mask_u8.is_cuda() && mask_u8.numel() == count_,
                  "mask must be a CUDA tensor with N elements");
      mask_u8 = mask_u8.to(torch::kUInt8).contiguous();
      TORCH_CHECK(mask_u8.device() == device_,
                  "mask must be on the same CUDA device");
      mask_ptr = mask_u8.data_ptr<uint8_t>();
    }
    const uint32_t use_seed =
        seed_obj.is_none() ? ++seed_ : seed_obj.cast<uint32_t>();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const cudaError_t err = rsc::rl::launch_rl_reset(
        state_view(), rl_state_view(), reset_cfg_ptr(), reset_params_ptr(),
        use_seed, mask_ptr, count32_, stream);
    TORCH_CHECK(err == cudaSuccess,
                "rl reset failed: ", cudaGetErrorString(err));
    refresh_state_observations("rl reset", stream);
  }

  void set_state(const torch::Tensor& ball, const torch::Tensor& cars,
                 py::object flags_obj, py::object pads_obj,
                 py::object mask_obj) {
    TORCH_CHECK(
        ball.is_cuda() && ball.device() == device_ && ball.is_contiguous() &&
            ball.scalar_type() == torch::kFloat32 &&
            ball.sizes() ==
                torch::IntArrayRef({count_, rsc::env::kExport1v1BallWidth}),
        "ball must be cuda float32 [N,9]");
    TORCH_CHECK(
        cars.is_cuda() && cars.device() == device_ && cars.is_contiguous() &&
            cars.scalar_type() == torch::kFloat32 &&
            cars.sizes() ==
                torch::IntArrayRef({count_, 2, rsc::env::kExport1v1CarWidth}),
        "cars must be cuda float32 [N,2,20]");
    const int32_t* flags_ptr = nullptr;
    torch::Tensor flags_t;
    if (!flags_obj.is_none()) {
      flags_t = flags_obj.cast<torch::Tensor>();
      TORCH_CHECK(flags_t.is_cuda() && flags_t.device() == device_ &&
                      flags_t.is_contiguous() &&
                      flags_t.scalar_type() == torch::kInt32 &&
                      flags_t.sizes() == torch::IntArrayRef({count_, 2}),
                  "car_flags must be cuda int32 [N,2]");
      flags_ptr = flags_t.data_ptr<int32_t>();
    }
    const float* pads_ptr = nullptr;
    torch::Tensor pads_t;
    if (!pads_obj.is_none()) {
      pads_t = pads_obj.cast<torch::Tensor>();
      TORCH_CHECK(pads_t.is_cuda() && pads_t.device() == device_ &&
                      pads_t.is_contiguous() &&
                      pads_t.scalar_type() == torch::kFloat32 &&
                      pads_t.sizes() ==
                          torch::IntArrayRef({count_, rsc::pads::kNumPads}),
                  "pads must be cuda float32 [N,34]");
      pads_ptr = pads_t.data_ptr<float>();
    }
    const uint8_t* mask_ptr = nullptr;
    torch::Tensor mask_u8;
    if (!mask_obj.is_none()) {
      mask_u8 = mask_obj.cast<torch::Tensor>();
      TORCH_CHECK(mask_u8.is_cuda() && mask_u8.numel() == count_,
                  "mask must be CUDA with N elements");
      mask_u8 = mask_u8.to(torch::kUInt8).contiguous();
      TORCH_CHECK(mask_u8.device() == device_,
                  "mask must be on the same CUDA device");
      mask_ptr = mask_u8.data_ptr<uint8_t>();
    }
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaError_t err = rsc::env::launch_set_state_1v1(
        state_view(), ball.data_ptr<float>(), cars.data_ptr<float>(), flags_ptr,
        pads_ptr, mask_ptr, count32_, stream);
    TORCH_CHECK(err == cudaSuccess,
                "set_state failed: ", cudaGetErrorString(err));
    err = rsc::rl::launch_rl_init_history(state_view(), rl_state_view(),
                                          count32_, stream);
    TORCH_CHECK(err == cudaSuccess,
                "rl init_history failed: ", cudaGetErrorString(err));
    refresh_state_observations("set_state", stream);
  }

  void set_action_delay(int64_t delay) {
    TORCH_CHECK(delay >= 0 && delay < ticks_,
                "action delay must be in [0, ticks)");
    const cudaError_t err = cudaDeviceSynchronize();
    TORCH_CHECK(err == cudaSuccess, "action delay sync failed: ",
                cudaGetErrorString(err));
    release_graphs();
    held_controls_ = controls_.clone();
    action_delay_ = static_cast<int32_t>(delay);
  }

  int64_t action_delay() const { return action_delay_; }

  py::dict step(const torch::Tensor& actions, py::object ticks_obj) {
    int64_t ticks = ticks_;
    if (!ticks_obj.is_none()) ticks = ticks_obj.cast<int64_t>();
    TORCH_CHECK(ticks >= 1 && ticks <= rsc::rl::kMaxTicksPerStep,
                "ticks must be in [1,255]");
    TORCH_CHECK(action_delay_ < ticks, "action delay must be below ticks");
    validate_actions(actions);
    const int32_t tick_arg = static_cast<int32_t>(ticks);
    const torch::ScalarType actions_dtype = actions.scalar_type();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    size_t copy_bytes = 0;
    const void* src = nullptr;
    void* dst = nullptr;
    if (discrete_ && actions_dtype == torch::kInt64) {
      copy_bytes = static_cast<size_t>(count_) * 2 * sizeof(int64_t);
      src = static_cast<const void*>(actions.data_ptr<int64_t>());
      dst = static_cast<void*>(indices_i64_.data_ptr<int64_t>());
    } else if (discrete_) {
      copy_bytes = static_cast<size_t>(count_) * 2 * sizeof(int32_t);
      src = static_cast<const void*>(actions.data_ptr<int32_t>());
      dst = static_cast<void*>(indices_.data_ptr<int32_t>());
    } else {
      copy_bytes = static_cast<size_t>(count_) * 2 *
                   static_cast<size_t>(rsc::rl::kActionWidth) * sizeof(float);
      src = static_cast<const void*>(actions.data_ptr<float>());
      dst = static_cast<void*>(controls_.data_ptr<float>());
    }
    cudaError_t err =
        cudaMemcpyAsync(dst, src, copy_bytes, cudaMemcpyDeviceToDevice, stream);
    cudaGraphExec_t exec = nullptr;
    if (err == cudaSuccess && !graph_disabled_) {
      exec = find_graph(tick_arg, actions_dtype);
      if (exec == nullptr) {
        GraphEntry entry;
        if (try_capture_graph(tick_arg, actions_dtype, entry)) {
          graphs_.push_back(entry);
          exec = entry.exec;
        } else {
          graph_disabled_ = true;
        }
      }
    }
    if (err == cudaSuccess) {
      err = exec != nullptr ? cudaGraphLaunch(exec, stream)
                            : launch_sequence(tick_arg, actions_dtype, stream);
    }
    if (err != cudaSuccess) cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess,
                "rl step failed: ", cudaGetErrorString(err));
    py::dict result;
    result["obs"] = make_obs_dict(obs_names_, obs_views_);
    result["rewards"] = rewards_;
    result["terminated"] = terminated_;
    result["truncated"] = truncated_;
    result["done"] = done_;
    return result;
  }

  py::dict pop_stats() {
    torch::Tensor cpu = stats_.cpu();
    stats_.zero_();
    const int64_t* s = cpu.data_ptr<int64_t>();
    py::dict d;
    d["steps"] = s[rsc::rl::kRlStatSteps];
    d["terminated"] = s[rsc::rl::kRlStatTerminated];
    d["truncated"] = s[rsc::rl::kRlStatTruncated];
    d["resets"] = s[rsc::rl::kRlStatResets];
    d["ticks"] = s[rsc::rl::kRlStatTicks];
    return d;
  }

  py::dict reset_weights() const {
    py::dict d;
    d["kickoff_weight"] = reset_params_host_.kickoff_weight;
    py::list weights;
    for (int32_t i = 0; i < rsc::reset::kMaxResetScenarios; ++i) {
      weights.append(reset_params_host_.weights[i]);
    }
    d["weights"] = weights;
    return d;
  }

  py::dict reward_weights() const {
    py::dict d;
    d["term_count"] = reward_cfg_host_.term_count;
    py::list weights;
    for (uint32_t i = 0; i < reward_cfg_host_.term_count; ++i) {
      weights.append(reward_cfg_host_.terms[i].weight);
    }
    d["weights"] = weights;
    return d;
  }

  py::dict set_reward_weights(py::object weights_obj) {
    TORCH_CHECK(!weights_obj.is_none(),
                "weights must be an iterable of finite float32 numbers");
    PyObject* raw_iter = PyObject_GetIter(weights_obj.ptr());
    if (raw_iter == nullptr) {
      PyErr_Clear();
      TORCH_CHECK(false,
                  "weights must be an iterable of finite float32 numbers");
    }
    py::object iter_owner = py::reinterpret_steal<py::object>(raw_iter);
    rsc::reward::RewardConfig next = reward_cfg_host_;
    uint32_t index = 0;
    while (true) {
      py::object item =
          py::reinterpret_steal<py::object>(PyIter_Next(iter_owner.ptr()));
      if (item.ptr() == nullptr) {
        if (PyErr_Occurred()) {
          PyErr_Clear();
          TORCH_CHECK(false, "weights iteration failed");
        }
        break;
      }
      TORCH_CHECK(index < next.term_count,
                  "weights length must equal term_count (", next.term_count,
                  ")");
      next.terms[index].weight =
          parse_reward_weight(item, "weights[" + std::to_string(index) + "]");
      ++index;
    }
    TORCH_CHECK(index == next.term_count,
                "weights length must equal term_count (", next.term_count,
                "), got ", index);
    const uint32_t invalid = rsc::reward::validate_reward_config(next);
    TORCH_CHECK(invalid == 0u,
                "set_reward_weights produced invalid reward config: ", invalid);
    const rsc::reward::RewardConfig previous = reward_cfg_host_;
    reward_cfg_host_ = next;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const cudaError_t err = cudaMemcpyAsync(
        reward_cfg_dev_.data_ptr(), &reward_cfg_host_,
        sizeof(rsc::reward::RewardConfig), cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) {
      reward_cfg_host_ = previous;
      cudaGetLastError();
      TORCH_CHECK(
          false, "set_reward_weights upload failed: ", cudaGetErrorString(err));
    }
    return reward_weights();
  }

  py::dict set_reset_weights(py::object kickoff_weight_obj,
                             py::object weights_obj) {
    rsc::reset::DeviceResetParams next = reset_params_host_;
    if (!kickoff_weight_obj.is_none()) {
      next.kickoff_weight =
          parse_reset_weight(kickoff_weight_obj, "kickoff_weight");
    }
    if (!weights_obj.is_none()) {
      PyObject* raw_iter = PyObject_GetIter(weights_obj.ptr());
      if (raw_iter == nullptr) {
        PyErr_Clear();
        TORCH_CHECK(
            false, "weights must be an iterable of finite nonnegative numbers");
      }
      py::object iter_owner = py::reinterpret_steal<py::object>(raw_iter);
      size_t index = 0;
      while (true) {
        py::object item =
            py::reinterpret_steal<py::object>(PyIter_Next(iter_owner.ptr()));
        if (item.ptr() == nullptr) {
          if (PyErr_Occurred()) {
            PyErr_Clear();
            TORCH_CHECK(false, "weights iteration failed");
          }
          break;
        }
        TORCH_CHECK(index < static_cast<size_t>(rsc::reset::kMaxResetScenarios),
                    "weights length must be at most ",
                    rsc::reset::kMaxResetScenarios);
        next.weights[index] =
            parse_reset_weight(item, "weights[" + std::to_string(index) + "]");
        ++index;
      }
    }
    const rsc::reset::DeviceResetParams previous = reset_params_host_;
    reset_params_host_ = next;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaError_t err = cudaMemcpyAsync(
        reset_params_dev_.data_ptr(), &reset_params_host_,
        sizeof(rsc::reset::DeviceResetParams), cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) {
      reset_params_host_ = previous;
      cudaGetLastError();
      TORCH_CHECK(false,
                  "set_reset_weights upload failed: ", cudaGetErrorString(err));
    }
    return reset_weights();
  }

  py::dict obs() const { return make_obs_dict(obs_names_, obs_views_); }

  py::dict terminal_obs() const {
    return make_obs_dict(obs_names_, terminal_obs_views_);
  }

  torch::Tensor rewards() const { return rewards_; }
  torch::Tensor terminated() const { return terminated_; }
  torch::Tensor truncated() const { return truncated_; }
  torch::Tensor done() const { return done_; }

  torch::Tensor reset_mask() const {
    TORCH_CHECK(reset_mask_.defined(),
                "reset_mask requires collect_final_obs=True");
    return reset_mask_;
  }

  int64_t numel() const { return obs_storage_.numel(); }
  int64_t obs_numel() const { return env_numel_; }
  int64_t count() const { return count_; }
  int64_t ticks() const { return ticks_; }
  bool collect_final_obs() const { return collect_final_obs_; }

  py::list obs_names() const {
    py::list names;
    for (const std::string& name : obs_names_) names.append(py::str(name));
    return names;
  }

  py::dict obs_shapes() const {
    py::dict shapes;
    for (size_t i = 0; i < obs_names_.size(); ++i) {
      shapes[py::str(obs_names_[i])] = py::cast(obs_shapes_[i]);
    }
    return shapes;
  }

  py::list obs_shape_list() const {
    py::list shapes;
    for (const std::vector<int64_t>& shape : obs_shapes_) {
      shapes.append(py::cast(shape));
    }
    return shapes;
  }

 private:
  struct GraphEntry {
    int32_t ticks = 0;
    torch::ScalarType actions_dtype = torch::kFloat32;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
  };

  float parse_reset_weight(py::handle obj, const std::string& what) const {
    const double value = PyFloat_AsDouble(obj.ptr());
    if (value == -1.0 && PyErr_Occurred()) {
      PyErr_Clear();
      TORCH_CHECK(false, what, " must be a finite nonnegative number");
    }
    TORCH_CHECK(std::isfinite(value), what, " must be finite");
    TORCH_CHECK(value >= 0.0, what, " must be nonnegative");
    TORCH_CHECK(value <= 1000000.0, what, " must be at most 1000000");
    return static_cast<float>(value);
  }

  float parse_reward_weight(py::handle obj, const std::string& what) const {
    const double value = PyFloat_AsDouble(obj.ptr());
    if (value == -1.0 && PyErr_Occurred()) {
      PyErr_Clear();
      TORCH_CHECK(false, what, " must be a finite float32 number");
    }
    TORCH_CHECK(std::isfinite(value) &&
                    std::abs(value) <= std::numeric_limits<float>::max(),
                what, " must be finite in float32");
    return static_cast<float>(value);
  }

  void load_discrete_table(py::object table_obj) {
    const torch::Tensor table = table_obj.cast<torch::Tensor>();
    TORCH_CHECK(table.is_cuda() && table.device() == device_ &&
                    table.is_contiguous() &&
                    table.scalar_type() == torch::kFloat32 &&
                    table.dim() == 2 && table.size(1) == rsc::rl::kActionWidth,
                "action_table must be cuda contiguous float32 [rows,8]");
    const int64_t rows = table.size(0);
    TORCH_CHECK(rows >= 1 && rows <= rsc::rl::kMaxActionTableRows,
                "action_table rows must be in [1,1024]");
    action_rows_ = static_cast<int32_t>(rows);
    discrete_ = true;
    action_table_ = table.clone();
  }

  void init_action_table(const std::string& profile,
                         const std::optional<ActionSpec>& action_spec,
                         py::object table_obj) {
    if (action_spec.has_value()) {
      expect_ok(rsc::rl::validate_action_spec(*action_spec), "action_spec");
      if (action_spec->kind == ActionKind::kContinuous8) {
        TORCH_CHECK(table_obj.is_none(),
                    "action_table must be None for Continuous8 action_spec");
        discrete_ = false;
        action_rows_ = 0;
        return;
      }
      TORCH_CHECK(!table_obj.is_none(),
                  "discrete action_spec requires action_table");
      load_discrete_table(std::move(table_obj));
      TORCH_CHECK(action_rows_ == action_spec->rows, "action_table rows (",
                  action_rows_, ") must match action_spec.rows (",
                  action_spec->rows, ")");
      return;
    }
    if (profile == "continuous") {
      TORCH_CHECK(table_obj.is_none(),
                  "action_table must be None for continuous action_profile");
      discrete_ = false;
      action_rows_ = 0;
      return;
    }
    TORCH_CHECK(profile == "discrete", "unknown action_profile '", profile,
                "' (expected continuous or discrete)");
    TORCH_CHECK(!table_obj.is_none(),
                "discrete action_profile requires action_table");
    load_discrete_table(std::move(table_obj));
  }

  rsc::rl::StepperSpec make_spec(const std::string& obs_profile,
                                 const std::string& reward_profile,
                                 const std::string& reset_profile,
                                 const std::string& action_profile,
                                 const std::optional<ObsSpec>& obs_spec,
                                 const std::optional<RewardSpec>& reward_spec,
                                 const std::optional<ResetSpec>& reset_spec,
                                 const std::optional<ActionSpec>& action_spec,
                                 int64_t ticks, int64_t max_episode_steps,
                                 int64_t max_steps_since_touch) const {
    TORCH_CHECK(ticks >= 1 && ticks <= rsc::rl::kMaxTicksPerStep,
                "ticks must be in [1,255]");
    TORCH_CHECK(max_episode_steps >= 1 &&
                    max_episode_steps <= std::numeric_limits<int32_t>::max(),
                "max_episode_steps must be in [1, 2^31-1]");
    TORCH_CHECK(
        max_steps_since_touch >= 0 &&
            max_steps_since_touch <= std::numeric_limits<int32_t>::max(),
        "max_steps_since_touch must be in [0, 2^31-1]");
    rsc::rl::StepperSpec spec;
    spec.obs = select_obs_spec(obs_profile, obs_spec);
    spec.reward = select_reward_spec(reward_profile, reward_spec);
    spec.reset = select_reset_spec(reset_profile, reset_spec);
    spec.action = select_action_spec(action_profile, action_spec, discrete_,
                                     action_rows_);
    spec.ticks_per_step = static_cast<int32_t>(ticks);
    spec.max_episode_steps = static_cast<int32_t>(max_episode_steps);
    spec.max_steps_since_touch = static_cast<int32_t>(max_steps_since_touch);
    spec.terminate_on_goal = true;
    spec.auto_reset = true;
    return spec;
  }

  void configure(const std::string& obs_profile,
                 const std::string& reward_profile,
                 const std::string& reset_profile,
                 const std::string& action_profile,
                 const std::optional<ObsSpec>& obs_spec,
                 const std::optional<RewardSpec>& reward_spec,
                 const std::optional<ResetSpec>& reset_spec,
                 const std::optional<ActionSpec>& action_spec, int64_t ticks,
                 int64_t max_episode_steps, int64_t max_steps_since_touch,
                 bool collect_final_obs) {
    const rsc::rl::StepperSpec spec =
        make_spec(obs_profile, reward_profile, reset_profile, action_profile,
                  obs_spec, reward_spec, reset_spec, action_spec, ticks,
                  max_episode_steps, max_steps_since_touch);
    ticks_ = ticks;
    collect_final_obs_ = collect_final_obs;
    expect_ok(rsc::rl::validate_stepper_spec(spec), "stepper spec");
    const rsc::rl::LoweredObs lowered_obs =
        expect_value(rsc::rl::lower_obs_spec(spec.obs),
                     obs_spec.has_value() ? "obs_spec" : "obs_profile");
    reward_cfg_host_ = expect_value(
        rsc::rl::lower_stepper_reward(spec),
        reward_spec.has_value() ? "reward_spec" : "reward_profile");
    const rsc::rl::LoweredReset lowered_reset =
        expect_value(rsc::rl::lower_reset_spec(spec.reset),
                     reset_spec.has_value() ? "reset_spec" : "reset_profile");
    reward_cfg_dev_ = upload(
        std::vector<rsc::reward::RewardConfig>{reward_cfg_host_}, device_);
    reset_cfg_dev_ = upload(
        std::vector<rsc::reset::ResetConfig>{lowered_reset.config}, device_);
    reset_params_host_ = lowered_reset.params;
    reset_params_dev_ =
        upload(std::vector<rsc::reset::DeviceResetParams>{reset_params_host_},
               device_);
    init_obs(lowered_obs);
  }

  void init_obs(const rsc::rl::LoweredObs& lowered) {
    TORCH_CHECK(!lowered.outputs.empty() &&
                    lowered.outputs.size() <=
                        static_cast<size_t>(rsc::rl::kMaxObsOutputs),
                "lowered obs must have between 1 and kMaxObsOutputs outputs");
    TORCH_CHECK(lowered.output_names.size() == lowered.outputs.size(),
                "lowered obs output names mismatch");
    if (!lowered.scalar_blocks.empty()) {
      obs_scalar_ = upload(lowered.scalar_blocks, device_);
      obs_sections_.scalar_blocks =
          reinterpret_cast<const rsc::obs::ScalarBlockSection*>(
              obs_scalar_.data_ptr());
      obs_sections_.scalar_block_count =
          static_cast<int32_t>(lowered.scalar_blocks.size());
    }
    if (!lowered.entity_tokens.empty()) {
      obs_entity_ = upload(lowered.entity_tokens, device_);
      obs_sections_.entity_tokens =
          reinterpret_cast<const rsc::obs::EntityTokenSection*>(
              obs_entity_.data_ptr());
      obs_sections_.entity_token_count =
          static_cast<int32_t>(lowered.entity_tokens.size());
    }
    if (!lowered.pad_tokens.empty()) {
      obs_pad_ = upload(lowered.pad_tokens, device_);
      obs_sections_.pad_tokens =
          reinterpret_cast<const rsc::obs::PadTokenSection*>(
              obs_pad_.data_ptr());
      obs_sections_.pad_token_count =
          static_cast<int32_t>(lowered.pad_tokens.size());
    }
    if (!lowered.action_histories.empty()) {
      obs_action_ = upload(lowered.action_histories, device_);
      obs_sections_.action_histories =
          reinterpret_cast<const rsc::obs::ActionHistorySection*>(
              obs_action_.data_ptr());
      obs_sections_.action_history_count =
          static_cast<int32_t>(lowered.action_histories.size());
    }
    std::vector<rsc::rl::RlObsOutputDesc> descs;
    descs.reserve(lowered.outputs.size());
    for (const rsc::rl::LoweredObsOutput& o : lowered.outputs) {
      rsc::rl::RlObsOutputDesc d;
      d.output_id = o.output_id;
      d.layout = static_cast<int32_t>(o.layout);
      d.rank = o.rank;
      for (int32_t a = 0; a < rsc::rl::kMaxOutputRank; ++a) {
        d.sizes[a] = o.sizes[a];
      }
      d.scope_players = o.scope_players;
      d.per_player_elements = o.per_player_elements;
      d.env_elements = o.env_elements;
      descs.push_back(d);
    }
    std::vector<int64_t> offsets(lowered.outputs.size(), 0);
    rsc::rl::make_obs_output_views(lowered, nullptr, count_, nullptr,
                                   offsets.data());
    output_count_ = static_cast<int32_t>(descs.size());
    obs_outputs_dev_ = upload(descs, device_);
    obs_offsets_dev_ = upload(offsets, device_);
    const int64_t total = lowered.total_arena_floats(count_);
    TORCH_CHECK(total > 0, "obs storage must be non-empty");
    env_numel_ = lowered.env_numel;
    const auto f32 =
        torch::TensorOptions().dtype(torch::kFloat32).device(device_);
    obs_storage_ = torch::zeros({total}, f32);
    build_views(lowered, offsets, obs_storage_, obs_views_, obs_shapes_);
    obs_names_ = lowered.output_names;
    if (collect_final_obs_) {
      terminal_obs_storage_ = torch::zeros({total}, f32);
      std::vector<std::vector<int64_t>> terminal_shapes;
      build_views(lowered, offsets, terminal_obs_storage_, terminal_obs_views_,
                  terminal_shapes);
      TORCH_CHECK(terminal_shapes == obs_shapes_,
                  "terminal obs shape mismatch");
    }
  }

  void build_views(const rsc::rl::LoweredObs& lowered,
                   const std::vector<int64_t>& offsets,
                   const torch::Tensor& storage,
                   std::vector<torch::Tensor>& views,
                   std::vector<std::vector<int64_t>>& shapes) {
    views.clear();
    shapes.clear();
    for (size_t i = 0; i < lowered.outputs.size(); ++i) {
      const rsc::rl::LoweredObsOutput& o = lowered.outputs[i];
      std::vector<int64_t> shape;
      shape.push_back(count_);
      int64_t expected = count_;
      for (int32_t a = 0; a < o.rank; ++a) {
        shape.push_back(o.sizes[a]);
        expected *= static_cast<int64_t>(o.sizes[a]);
      }
      const int64_t len = count_ * o.env_elements;
      TORCH_CHECK(expected == len, "obs output shape mismatch");
      torch::Tensor flat = storage.narrow(0, offsets[i], len);
      views.push_back(flat.view(torch::IntArrayRef(shape)));
      shapes.push_back(std::move(shape));
    }
  }

  void init_runtime_buffers() {
    const auto f32 =
        torch::TensorOptions().dtype(torch::kFloat32).device(device_);
    const auto i32 =
        torch::TensorOptions().dtype(torch::kInt32).device(device_);
    const auto u8 = torch::TensorOptions().dtype(torch::kUInt8).device(device_);
    const auto i64 =
        torch::TensorOptions().dtype(torch::kInt64).device(device_);
    state_ = torch::zeros(
        {static_cast<int64_t>(rsc::env::kArena1v1Words), count_}, i32);
    rl_state_ = torch::zeros(
        {static_cast<int64_t>(rsc::env::soa::kRlStateWords), count_}, i32);
    accum_ = torch::zeros(
        {count_ * static_cast<int64_t>(sizeof(rsc::rl::StepAccum))}, u8);
    work_ = torch::zeros({count_, int64_t{rsc::rl::kWorkWords}}, i32);
    queues_ = torch::zeros({count_, int64_t{rsc::rl::kQueueWords}}, i32);
    counters_ = torch::zeros({static_cast<int64_t>(rsc::rl::rl_counter_words(
                                 rsc::rl::kMaxTicksPerStep))},
                             i32);
    controls_ = torch::zeros({count_, 2, rsc::env::kControlWidth}, f32);
    rewards_ = torch::zeros({count_, 2}, f32);
    terminated_ = torch::zeros({count_}, u8);
    truncated_ = torch::zeros({count_}, u8);
    done_ = torch::zeros({count_}, u8);
    stats_ = torch::zeros({static_cast<int64_t>(rsc::rl::kRlStatCount)}, i64);
    if (discrete_) {
      indices_ = torch::zeros({count_, 2}, i32);
      indices_i64_ = torch::zeros({count_, 2}, i64);
    }
    if (collect_final_obs_) {
      rl_state_terminal_ = torch::zeros(
          {static_cast<int64_t>(rsc::env::soa::kRlStateWords), count_}, i32);
      terminal_state_ = torch::zeros(
          {count_ * static_cast<int64_t>(sizeof(rsc::env::Arena1v1))}, u8);
      reset_mask_ = torch::zeros({count_}, u8);
    }
  }

  void validate_actions(const torch::Tensor& actions) const {
    if (discrete_) {
      TORCH_CHECK(actions.is_cuda() && actions.device() == device_ &&
                      actions.is_contiguous() &&
                      (actions.scalar_type() == torch::kInt32 ||
                       actions.scalar_type() == torch::kInt64) &&
                      actions.sizes() == torch::IntArrayRef({count_, 2}),
                  "actions must be a contiguous cuda int32 or int64 [N,2] "
                  "tensor");
    } else {
      TORCH_CHECK(
          actions.is_cuda() && actions.device() == device_ &&
              actions.is_contiguous() &&
              actions.scalar_type() == torch::kFloat32 &&
              actions.sizes() ==
                  torch::IntArrayRef({count_, 2, rsc::rl::kActionWidth}),
          "actions must be a contiguous cuda float32 [N,2,8] tensor");
    }
  }

  rsc::env::Arena1v1Soa state_view() {
    return {reinterpret_cast<uint32_t*>(state_.data_ptr<int32_t>()), count32_};
  }

  rsc::env::RlStateSoa rl_state_view() {
    return {reinterpret_cast<uint32_t*>(rl_state_.data_ptr<int32_t>()),
            count32_};
  }

  rsc::env::RlStateSoa rl_state_terminal_view() {
    if (!collect_final_obs_ || !rl_state_terminal_.defined()) {
      return rsc::env::RlStateSoa{};
    }
    return {reinterpret_cast<uint32_t*>(rl_state_terminal_.data_ptr<int32_t>()),
            count32_};
  }

  rsc::rl::StepAccum* accum_ptr() {
    return reinterpret_cast<rsc::rl::StepAccum*>(accum_.data_ptr<uint8_t>());
  }

  rsc::rl::RlStepScratch scratch_view() {
    rsc::rl::RlStepScratch s;
    s.work = reinterpret_cast<uint32_t*>(work_.data_ptr<int32_t>());
    s.queues = reinterpret_cast<uint32_t*>(queues_.data_ptr<int32_t>());
    s.counters = reinterpret_cast<uint32_t*>(counters_.data_ptr<int32_t>());
    s.max_ticks = rsc::rl::kMaxTicksPerStep;
    return s;
  }

  const rsc::reward::RewardConfig* reward_cfg_ptr() const {
    return reinterpret_cast<const rsc::reward::RewardConfig*>(
        reward_cfg_dev_.data_ptr());
  }

  const rsc::reset::ResetConfig* reset_cfg_ptr() const {
    return reinterpret_cast<const rsc::reset::ResetConfig*>(
        reset_cfg_dev_.data_ptr());
  }

  const rsc::reset::DeviceResetParams* reset_params_ptr() const {
    return reinterpret_cast<const rsc::reset::DeviceResetParams*>(
        reset_params_dev_.data_ptr());
  }

  const rsc::rl::RlObsOutputDesc* obs_outputs_ptr() const {
    return reinterpret_cast<const rsc::rl::RlObsOutputDesc*>(
        obs_outputs_dev_.data_ptr());
  }

  const int64_t* obs_offsets_ptr() const {
    return reinterpret_cast<const int64_t*>(obs_offsets_dev_.data_ptr());
  }

  unsigned long long* stats_ptr() {
    return reinterpret_cast<unsigned long long*>(stats_.data_ptr<int64_t>());
  }

  rsc::env::Arena1v1* terminal_state_ptr() {
    return collect_final_obs_ ? reinterpret_cast<rsc::env::Arena1v1*>(
                                    terminal_state_.data_ptr<uint8_t>())
                              : nullptr;
  }

  uint8_t* reset_mask_ptr() {
    return collect_final_obs_ ? reset_mask_.data_ptr<uint8_t>() : nullptr;
  }

  void refresh_state_observations(const char* what, cudaStream_t stream) {
    cudaError_t err = rsc::rl::launch_rl_obs_opt(
        state_view(), rl_state_view(), obs_sections_, obs_outputs_ptr(),
        output_count_, obs_offsets_ptr(), nullptr,
        obs_storage_.data_ptr<float>(), count32_, stream);
    TORCH_CHECK(err == cudaSuccess, what,
                " obs failed: ", cudaGetErrorString(err));
    if (!collect_final_obs_) return;
    err = cudaMemsetAsync(
        terminal_obs_storage_.data_ptr<float>(), 0,
        static_cast<size_t>(terminal_obs_storage_.numel()) * sizeof(float),
        stream);
    TORCH_CHECK(err == cudaSuccess, what,
                " terminal_obs clear failed: ", cudaGetErrorString(err));
    err =
        cudaMemsetAsync(reset_mask_.data_ptr<uint8_t>(), 0,
                        static_cast<size_t>(count_) * sizeof(uint8_t), stream);
    TORCH_CHECK(err == cudaSuccess, what,
                " reset_mask clear failed: ", cudaGetErrorString(err));
  }

  cudaError_t launch_sequence(int32_t ticks, torch::ScalarType actions_dtype,
                              cudaStream_t stream) {
    cudaError_t err = cudaSuccess;
    if (discrete_) {
      if (actions_dtype == torch::kInt64) {
        err = rsc::rl::launch_rl_decode_actions_i64(
            indices_i64_.data_ptr<int64_t>(), action_table_.data_ptr<float>(),
            controls_.data_ptr<float>(), action_rows_, count32_, stream);
      } else {
        err = rsc::rl::launch_rl_decode_actions(
            indices_.data_ptr<int32_t>(), action_table_.data_ptr<float>(),
            controls_.data_ptr<float>(), action_rows_, count32_, stream);
      }
    }
    if (err == cudaSuccess && action_delay_ > 0) {
      err = rsc::rl::launch_rl_hold_controls(
          rl_state_view(), controls_.data_ptr<float>(),
          held_controls_.data_ptr<float>(), count32_, stream);
    }
    if (err == cudaSuccess) {
      err = rsc::rl::launch_rl_step(
          state_view(), controls_.data_ptr<float>(), geom_.shared, accum_ptr(),
          scratch_view(), count32_, ticks,
          action_delay_ > 0 ? held_controls_.data_ptr<float>() : nullptr,
          action_delay_, stream);
    }
    if (err == cudaSuccess && action_delay_ > 0) {
      err = cudaMemcpyAsync(
          held_controls_.data_ptr<float>(), controls_.data_ptr<float>(),
          static_cast<size_t>(controls_.numel()) * sizeof(float),
          cudaMemcpyDeviceToDevice, stream);
    }
    if (err == cudaSuccess) {
      err = rsc::rl::launch_rl_finalize(
          state_view(), rl_state_view(), rl_state_terminal_view(), accum_ptr(),
          controls_.data_ptr<float>(), reward_cfg_ptr(), reset_cfg_ptr(),
          reset_params_ptr(), rewards_.data_ptr<float>(),
          terminated_.data_ptr<uint8_t>(), truncated_.data_ptr<uint8_t>(),
          done_.data_ptr<uint8_t>(), terminal_state_ptr(), reset_mask_ptr(),
          stats_ptr(), count32_, stream);
    }
    if (err == cudaSuccess) {
      err = rsc::rl::launch_rl_obs_opt(
          state_view(), rl_state_view(), obs_sections_, obs_outputs_ptr(),
          output_count_, obs_offsets_ptr(), nullptr,
          obs_storage_.data_ptr<float>(), count32_, stream);
    }
    if (err == cudaSuccess && collect_final_obs_) {
      err = rsc::rl::launch_rl_obs_terminal_opt(
          terminal_state_ptr(), reset_mask_ptr(), rl_state_terminal_view(),
          obs_sections_, obs_outputs_ptr(), output_count_, obs_offsets_ptr(),
          nullptr, terminal_obs_storage_.data_ptr<float>(), count32_, stream);
    }
    return err;
  }

  cudaGraphExec_t find_graph(int32_t ticks,
                             torch::ScalarType actions_dtype) const {
    for (const GraphEntry& entry : graphs_) {
      if (entry.ticks == ticks && entry.actions_dtype == actions_dtype) {
        return entry.exec;
      }
    }
    return nullptr;
  }

  bool try_capture_graph(int32_t ticks, torch::ScalarType actions_dtype,
                         GraphEntry& out) {
    cudaStream_t cap_stream = nullptr;
    if (cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking) !=
        cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    if (cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal) !=
        cudaSuccess) {
      cudaGetLastError();
      cudaStreamDestroy(cap_stream);
      return false;
    }
    const cudaError_t err = launch_sequence(ticks, actions_dtype, cap_stream);
    cudaGraph_t graph = nullptr;
    const cudaError_t end_err = cudaStreamEndCapture(cap_stream, &graph);
    cudaStreamDestroy(cap_stream);
    if (err != cudaSuccess || end_err != cudaSuccess || graph == nullptr) {
      if (graph != nullptr) cudaGraphDestroy(graph);
      cudaGetLastError();
      return false;
    }
    cudaGraphExec_t exec = nullptr;
    const cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, 0);
    if (inst_err != cudaSuccess || exec == nullptr) {
      if (exec != nullptr) cudaGraphExecDestroy(exec);
      cudaGraphDestroy(graph);
      cudaGetLastError();
      return false;
    }
    out.ticks = ticks;
    out.actions_dtype = actions_dtype;
    out.graph = graph;
    out.exec = exec;
    return true;
  }

  void release_graphs() {
    for (GraphEntry& entry : graphs_) {
      if (entry.exec != nullptr) {
        cudaGraphExecDestroy(entry.exec);
        entry.exec = nullptr;
      }
      if (entry.graph != nullptr) {
        cudaGraphDestroy(entry.graph);
        entry.graph = nullptr;
      }
    }
    graphs_.clear();
  }

  py::dict make_obs_dict(const std::vector<std::string>& names,
                         const std::vector<torch::Tensor>& views) const {
    py::dict d;
    for (size_t i = 0; i < names.size() && i < views.size(); ++i) {
      d[py::str(names[i])] = views[i];
    }
    return d;
  }

  int64_t count_ = 0;
  int32_t count32_ = 0;
  uint32_t seed_ = 0;
  torch::Device device_{torch::kCUDA, 0};
  GeometryBuffers geom_;
  bool discrete_ = false;
  int32_t action_rows_ = 0;
  int32_t action_delay_ = 0;
  int64_t ticks_ = 8;
  bool collect_final_obs_ = false;
  bool graph_disabled_ = false;
  int32_t output_count_ = 0;
  int64_t env_numel_ = 0;
  size_t scan_bytes_ = 0;
  rsc::reward::RewardConfig reward_cfg_host_{};
  rsc::reset::DeviceResetParams reset_params_host_;
  torch::Tensor reward_cfg_dev_, reset_cfg_dev_, reset_params_dev_;
  torch::Tensor obs_scalar_, obs_entity_, obs_pad_, obs_action_;
  rsc::obs::ObsSectionList obs_sections_;
  torch::Tensor obs_outputs_dev_, obs_offsets_dev_;
  torch::Tensor state_, rl_state_, rl_state_terminal_;
  torch::Tensor accum_, work_, queues_, counters_;
  torch::Tensor controls_, held_controls_;
  torch::Tensor indices_, indices_i64_, action_table_, rewards_;
  torch::Tensor terminated_, truncated_, done_;
  torch::Tensor reset_mask_, stats_, terminal_state_;
  torch::Tensor obs_storage_, terminal_obs_storage_;
  std::vector<torch::Tensor> obs_views_, terminal_obs_views_;
  std::vector<std::string> obs_names_;
  std::vector<std::vector<int64_t>> obs_shapes_;
  std::vector<GraphEntry> graphs_;
};

}  // namespace

void register_rl(pybind11::module_& m) {
  py::class_<TrainStepper>(m, "TrainStepper")
      .def(py::init<const std::string&, int64_t, int64_t, int64_t,
                    const std::string&, const std::string&, const std::string&,
                    const std::string&, py::object, int64_t, int64_t, int64_t,
                    bool, py::object, py::object, py::object, py::object,
                    const std::string&>(),
           py::arg("soccar_dir"), py::arg("count"), py::arg("device_index") = 0,
           py::arg("seed") = 0, py::arg("obs_profile") = "raw_flat",
           py::arg("reward_profile") = "nexto",
           py::arg("reset_profile") = "default",
           py::arg("action_profile") = "continuous",
           py::arg("action_table") = py::none(), py::arg("ticks") = 8,
           py::arg("max_episode_steps") = 900,
           py::arg("max_steps_since_touch") = 225,
           py::arg("collect_final_obs") = false,
           py::arg("obs_spec") = py::none(),
           py::arg("reward_spec") = py::none(),
           py::arg("reset_spec") = py::none(),
           py::arg("action_spec") = py::none(),
           py::arg("physics") = "rocketsim")
      .def("reset", &TrainStepper::reset, py::arg("mask") = py::none(),
           py::arg("seed") = py::none())
      .def("set_state", &TrainStepper::set_state, py::arg("ball"),
           py::arg("cars"), py::arg("car_flags") = py::none(),
           py::arg("pads") = py::none(), py::arg("mask") = py::none())
      .def("set_state", &TrainStepper::set_state, py::arg("ball"),
           py::arg("cars"), py::arg("flags") = py::none(),
           py::arg("pads") = py::none(), py::arg("mask") = py::none())
      .def("step", &TrainStepper::step, py::arg("actions"),
           py::arg("ticks") = py::none())
      .def("set_action_delay", &TrainStepper::set_action_delay,
           py::arg("delay"))
      .def_property_readonly("action_delay", &TrainStepper::action_delay)
      .def("pop_stats", &TrainStepper::pop_stats)
      .def("set_reset_weights", &TrainStepper::set_reset_weights,
           py::arg("kickoff_weight") = py::none(),
           py::arg("weights") = py::none())
      .def("reset_weights", &TrainStepper::reset_weights)
      .def("set_reward_weights", &TrainStepper::set_reward_weights,
           py::arg("weights"))
      .def("reward_weights", &TrainStepper::reward_weights)
      .def_property_readonly("obs", &TrainStepper::obs)
      .def_property_readonly("terminal_obs", &TrainStepper::terminal_obs)
      .def_property_readonly("rewards", &TrainStepper::rewards)
      .def_property_readonly("terminated", &TrainStepper::terminated)
      .def_property_readonly("truncated", &TrainStepper::truncated)
      .def_property_readonly("done", &TrainStepper::done)
      .def_property_readonly("reset_mask", &TrainStepper::reset_mask)
      .def_property_readonly("numel", &TrainStepper::numel)
      .def_property_readonly("obs_numel", &TrainStepper::obs_numel)
      .def_property_readonly("count", &TrainStepper::count)
      .def_property_readonly("obs_names", &TrainStepper::obs_names)
      .def_property_readonly("obs_shapes", &TrainStepper::obs_shapes)
      .def_property_readonly("obs_shape_list", &TrainStepper::obs_shape_list)
      .def_property_readonly("ticks", &TrainStepper::ticks)
      .def_property_readonly("collect_final_obs",
                             &TrainStepper::collect_final_obs);
}

}  // namespace rsc::rl
