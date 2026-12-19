#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>

#include "rsc/boost_pads.h"
#include "rsc/rl_obs.h"

using namespace rsc;
using namespace rsc::obs;

namespace {

int g_failures = 0;

void expect_true(bool condition, const char* label) {
  if (!condition) {
    std::printf("FAIL %s\n", label);
    ++g_failures;
  }
}

void expect_near(float got, float want, float tolerance, const char* label) {
  if (!(std::fabs(got - want) <= tolerance)) {
    if (g_failures < 40) {
      std::printf("FAIL %s got=%.9g want=%.9g\n", label, got, want);
    }
    ++g_failures;
  }
}

void expect_vec(Vec3 got, Vec3 want, float tolerance, const char* label) {
  const float dx = got.x - want.x;
  const float dy = got.y - want.y;
  const float dz = got.z - want.z;
  if (!(std::fabs(dx) <= tolerance && std::fabs(dy) <= tolerance &&
        std::fabs(dz) <= tolerance)) {
    if (g_failures < 40) {
      std::printf("FAIL %s got=(%.9g,%.9g,%.9g) want=(%.9g,%.9g,%.9g)\n", label,
                  got.x, got.y, got.z, want.x, want.y, want.z);
    }
    ++g_failures;
  }
}

car::Mat3 euler_basis(float yaw, float pitch, float roll) {
  const Quat qy = quat_axis_angle({0.f, 0.f, 1.f}, yaw);
  const Quat qp = quat_axis_angle({0.f, 1.f, 0.f}, pitch);
  const Quat qr = quat_axis_angle({1.f, 0.f, 0.f}, roll);
  return car::mat_from_quat(quat_mul(qy, quat_mul(qp, qr)));
}

ObsCar make_car(Vec3 pos, Vec3 vel, Vec3 ang_vel, float boost, uint32_t flags,
                float yaw, float pitch, float roll) {
  ObsCar car{};
  car.pos = pos;
  car.vel = vel;
  car.ang_vel = ang_vel;
  car.basis = euler_basis(yaw, pitch, roll);
  car.boost = boost;
  car.flags = flags;
  return car;
}

void fill_timers(ObsCar& car, float base) {
  car.flip_rel_torque = {base * 0.11f, -base * 0.22f, base * 0.33f};
  car.jump_time = base * 0.12f;
  car.flip_time = base * 0.23f;
  car.air_time = base * 1.34f;
  car.air_time_since_jump = base * 0.45f;
  car.boosting_time = base * 0.56f;
  car.time_since_boosted = base * 0.67f;
  car.supersonic_time = base * 0.78f;
  car.handbrake_val = base * 0.89f;
  car.demo_respawn_timer = base * 1.5f;
}

void fill_pads(ObsSnapshot& snapshot) {
  const pads::PadLayout layout = pads::make_pad_layout();
  for (int32_t i = 0; i < kObsPads; ++i) {
    ObsPad& pad = snapshot.pads[i];
    pad.pos = layout.pos_uu[i];
    pad.size = static_cast<float>(i) + 0.25f;
    pad.cooldown = 0.5f * static_cast<float>(i);
    pad.flags = 0u;
    if ((i % 4) != 1) pad.flags |= kPadFlagActive;
    if (i < 6) pad.flags |= kPadFlagBig;
  }
}

void fill_history(ObsSnapshot& snapshot) {
  for (int32_t p = 0; p < kObsCars; ++p) {
    for (int32_t lag = 0; lag < kObsMaxActionLags; ++lag) {
      for (int32_t c = 0; c < kObsActionComponents; ++c) {
        snapshot.prev_actions[p][lag][c] = 0.25f +
                                           0.5f * static_cast<float>(p) +
                                           0.0625f * static_cast<float>(lag) +
                                           0.0078125f * static_cast<float>(c);
      }
    }
  }
  snapshot.episode_steps = 3;
  snapshot.total_steps = 4321;
  snapshot.steps_since_touch = 17;
}

ObsSnapshot make_main_snapshot() {
  ObsSnapshot snapshot{};
  snapshot.ball.pos = {1234.5f, -678.25f, 345.75f};
  snapshot.ball.vel = {-412.25f, 733.5f, -120.75f};
  snapshot.ball.ang_vel = {1.25f, -2.5f, 3.75f};
  const uint32_t f0 = kCarFlagDemoed | kCarFlagHasJumped | kCarFlagIsJumping |
                      kCarFlagIsBoosting | kCarFlagWorldContact;
  snapshot.cars[0] =
      make_car({-1234.5f, 567.75f, 123.25f}, {456.5f, -321.25f, 88.75f},
               {-3.25f, 4.5f, -5.75f}, 62.5f, f0, 0.7f, 0.25f, -0.3f);
  fill_timers(snapshot.cars[0], 1.f);
  const uint32_t f1 = kCarFlagOnGround | kCarFlagHasJumped |
                      kCarFlagHasDoubleJumped | kCarFlagHasFlipped |
                      kCarFlagIsFlipping | kCarFlagIsSupersonic;
  snapshot.cars[1] =
      make_car({987.25f, -1543.5f, 222.75f}, {-512.75f, 654.5f, -77.25f},
               {2.25f, -3.75f, 4.5f}, 87.5f, f1, -1.1f, -0.2f, 0.4f);
  fill_timers(snapshot.cars[1], 10.f);
  fill_pads(snapshot);
  fill_history(snapshot);
  return snapshot;
}

struct RefEnt {
  int kind = 0;
  int index = 0;
};

RefEnt ref_resolve(const ObsSnapshot& snapshot, ObsSource source, int player,
                   int pad, int lag, int component) {
  RefEnt e{};
  const int p = player == 1 ? 1 : 0;
  const int sv = static_cast<int>(source);
  const int slot_base = static_cast<int>(ObsSource::kCarSlot0);
  if (sv == static_cast<int>(ObsSource::kSelfCar)) {
    e.kind = 1;
    e.index = p;
  } else if (sv == static_cast<int>(ObsSource::kOpponentCar)) {
    e.kind = 1;
    e.index = 1 - p;
  } else if (sv == static_cast<int>(ObsSource::kBall)) {
    e.kind = 2;
  } else if (sv == static_cast<int>(ObsSource::kPad)) {
    if (pad >= 0 && pad < kObsPads) {
      e.kind = 3;
      e.index = pad;
    }
  } else if (sv == static_cast<int>(ObsSource::kPrevAction)) {
    if (lag >= 0 && lag < kObsMaxActionLags && component >= 0 &&
        component < kObsActionComponents && lag < snapshot.episode_steps) {
      e.kind = 4;
    }
  } else if (sv == static_cast<int>(ObsSource::kConstant)) {
    e.kind = 5;
  } else if (sv >= slot_base && sv < slot_base + kObsCarSlots) {
    const int slot = sv - slot_base;
    if (slot < kObsCars) {
      e.kind = 1;
      e.index = slot;
    }
  }
  return e;
}

float axis_value(Vec3 value, int axis) {
  return axis == 0 ? value.x : (axis == 1 ? value.y : value.z);
}

float ref_car_flag(const ObsCar& car, ObsProperty prop, bool& ok) {
  const uint32_t f = car.flags;
  const bool on_ground = (f & kCarFlagOnGround) != 0u;
  const bool can_flip = (f & kCarFlagHasDoubleJumped) == 0u &&
                        (f & kCarFlagHasFlipped) == 0u &&
                        car.air_time_since_jump < 1.25f;
  ok = true;
  switch (prop) {
    case ObsProperty::kOnGround:
      return on_ground ? 1.f : 0.f;
    case ObsProperty::kDemoed:
      return (f & kCarFlagDemoed) != 0u ? 1.f : 0.f;
    case ObsProperty::kHasJump:
      return (f & kCarFlagHasJumped) != 0u ? 0.f : 1.f;
    case ObsProperty::kHasFlip:
      return can_flip ? 1.f : 0.f;
    case ObsProperty::kHasFlipOrJump:
      return (on_ground || can_flip) ? 1.f : 0.f;
    case ObsProperty::kHasJumped:
      return (f & kCarFlagHasJumped) != 0u ? 1.f : 0.f;
    case ObsProperty::kHasFlipped:
      return (f & kCarFlagHasFlipped) != 0u ? 1.f : 0.f;
    case ObsProperty::kHasDoubleJumped:
      return (f & kCarFlagHasDoubleJumped) != 0u ? 1.f : 0.f;
    case ObsProperty::kIsJumping:
      return (f & kCarFlagIsJumping) != 0u ? 1.f : 0.f;
    case ObsProperty::kIsFlipping:
      return (f & kCarFlagIsFlipping) != 0u ? 1.f : 0.f;
    case ObsProperty::kIsSupersonic:
      return (f & kCarFlagIsSupersonic) != 0u ? 1.f : 0.f;
    case ObsProperty::kIsBoosting:
      return (f & kCarFlagIsBoosting) != 0u ? 1.f : 0.f;
    case ObsProperty::kWorldContact:
      return (f & kCarFlagWorldContact) != 0u ? 1.f : 0.f;
    default:
      ok = false;
      return 0.f;
  }
}

float ref_car_timer(const ObsCar& c, ObsProperty prop, bool& ok) {
  ok = true;
  switch (prop) {
    case ObsProperty::kBoost:
      return c.boost;
    case ObsProperty::kFlipRelTorqueX:
      return c.flip_rel_torque.x;
    case ObsProperty::kFlipRelTorqueY:
      return c.flip_rel_torque.y;
    case ObsProperty::kFlipRelTorqueZ:
      return c.flip_rel_torque.z;
    case ObsProperty::kJumpTime:
      return c.jump_time;
    case ObsProperty::kFlipTime:
      return c.flip_time;
    case ObsProperty::kAirTime:
      return c.air_time;
    case ObsProperty::kAirTimeSinceJump:
      return c.air_time_since_jump;
    case ObsProperty::kBoostingTime:
      return c.boosting_time;
    case ObsProperty::kTimeSinceBoosted:
      return c.time_since_boosted;
    case ObsProperty::kSupersonicTime:
      return c.supersonic_time;
    case ObsProperty::kHandbrakeVal:
      return c.handbrake_val;
    case ObsProperty::kDemoRespawnTimer:
      return c.demo_respawn_timer;
    default:
      ok = false;
      return 0.f;
  }
}

bool ref_vec_prop(const ObsSnapshot& s, RefEnt e, ObsProperty prop,
                  float& out) {
  const int v = static_cast<int>(prop);
  const int pos0 = static_cast<int>(ObsProperty::kPosX);
  const int upz = static_cast<int>(ObsProperty::kUpZ);
  if (v >= pos0 && v <= upz) {
    const int rel = v - pos0;
    const int group = rel / 3;
    const int axis = rel % 3;
    Vec3 vec{};
    if (group == 0) {
      if (e.kind == 1) {
        vec = s.cars[e.index].pos;
      } else if (e.kind == 2) {
        vec = s.ball.pos;
      } else if (e.kind == 3) {
        vec = s.pads[e.index].pos;
      } else {
        return false;
      }
    } else if (group == 1 || group == 2) {
      if (e.kind == 1) {
        vec = group == 1 ? s.cars[e.index].vel : s.cars[e.index].ang_vel;
      } else if (e.kind == 2) {
        vec = group == 1 ? s.ball.vel : s.ball.ang_vel;
      } else {
        return false;
      }
    } else {
      if (e.kind != 1) return false;
      const ObsCar& c = s.cars[e.index];
      vec = group == 3 ? c.basis.c0 : (group == 4 ? c.basis.c1 : c.basis.c2);
    }
    out = axis_value(vec, axis);
    return true;
  }
  const int pad0 = static_cast<int>(ObsProperty::kPadX);
  const int padz = static_cast<int>(ObsProperty::kPadZ);
  if (v >= pad0 && v <= padz) {
    if (e.kind != 3) return false;
    out = axis_value(s.pads[e.index].pos, v - pad0);
    return true;
  }
  return false;
}

float ref_pad_scalar(const ObsPad& pad, ObsProperty prop) {
  const uint32_t f = pad.flags;
  if (prop == ObsProperty::kPadActive) return (f & kPadFlagActive) ? 1.f : 0.f;
  if (prop == ObsProperty::kPadCooldown) return pad.cooldown;
  if (prop == ObsProperty::kPadBig) return (f & kPadFlagBig) ? 1.f : 0.f;
  if (prop == ObsProperty::kPadSmall) return (f & kPadFlagBig) ? 0.f : 1.f;
  if (prop == ObsProperty::kPadSize) return pad.size;
  return 0.f;
}

float ref_property_at(const ObsSnapshot& s, ObsSource source, ObsProperty prop,
                      int player, int pad, int lag, int component) {
  if (prop == ObsProperty::kEpisodeSteps) {
    return static_cast<float>(s.episode_steps);
  }
  if (prop == ObsProperty::kTotalSteps) {
    return static_cast<float>(s.total_steps);
  }
  if (prop == ObsProperty::kStepsSinceTouch) {
    return static_cast<float>(s.steps_since_touch);
  }
  const int p = player == 1 ? 1 : 0;
  const RefEnt e = ref_resolve(s, source, player, pad, lag, component);
  if (e.kind == 0) return 0.f;
  if (source == ObsSource::kConstant) {
    return prop == ObsProperty::kOne ? 1.f : 0.f;
  }
  if (prop == ObsProperty::kPrevAction) {
    if (e.kind != 4) return 0.f;
    return s.prev_actions[p][lag][component];
  }
  if (prop == ObsProperty::kPresent) {
    return (e.kind >= 1 && e.kind <= 3) ? 1.f : 0.f;
  }
  if (prop == ObsProperty::kIsSelf) {
    return e.kind == 1 && e.index == p ? 1.f : 0.f;
  }
  if (prop == ObsProperty::kIsSelfTeam) {
    return e.kind == 1 && e.index == p ? 1.f : 0.f;
  }
  if (prop == ObsProperty::kIsOpponentTeam) {
    return e.kind == 1 && e.index != p ? 1.f : 0.f;
  }
  if (prop == ObsProperty::kTeamIndex) {
    return e.kind == 1 ? static_cast<float>(e.index) : 0.f;
  }
  if (prop == ObsProperty::kIsBall) return e.kind == 2 ? 1.f : 0.f;
  if (prop == ObsProperty::kZero) return 0.f;
  if (prop == ObsProperty::kOne) return 1.f;
  float v = 0.f;
  if (ref_vec_prop(s, e, prop, v)) return v;
  if (e.kind == 1) {
    bool ok = false;
    v = ref_car_flag(s.cars[e.index], prop, ok);
    if (ok) return v;
    v = ref_car_timer(s.cars[e.index], prop, ok);
    if (ok) return v;
    return 0.f;
  }
  if (e.kind == 3) return ref_pad_scalar(s.pads[e.index], prop);
  return 0.f;
}

void check_property(const ObsSnapshot& s, ObsSource src, ObsProperty prop,
                    int p, int pad, int lag, int comp) {
  const float got = eval_property_at(s, src, prop, p, pad, lag, comp);
  const float want = ref_property_at(s, src, prop, p, pad, lag, comp);
  if (!(std::fabs(got - want) <= 0.f)) {
    if (g_failures < 40) {
      std::printf(
          "FAIL src=%d prop=%d p=%d pad=%d lag=%d comp=%d got=%.9g want=%.9g\n",
          static_cast<int>(src), static_cast<int>(prop), p, pad, lag, comp, got,
          want);
    }
    ++g_failures;
  }
}

void test_all_property_sources() {
  const ObsSnapshot s = make_main_snapshot();
  for (int si = 0; si < static_cast<int>(ObsSource::kCount); ++si) {
    const ObsSource src = static_cast<ObsSource>(si);
    for (int pi = 0; pi < static_cast<int>(ObsProperty::kCount); ++pi) {
      const ObsProperty prop = static_cast<ObsProperty>(pi);
      for (int p = 0; p < 2; ++p) {
        check_property(s, src, prop, p, 0, 0, 0);
      }
    }
  }
}

void test_pad_property_contexts() {
  const ObsSnapshot s = make_main_snapshot();
  const int count = static_cast<int>(ObsProperty::kCount);
  for (int pad = 0; pad < kObsPads; ++pad) {
    for (int pi = 0; pi < count; ++pi) {
      const ObsProperty prop = static_cast<ObsProperty>(pi);
      for (int p = 0; p < 2; ++p) {
        check_property(s, ObsSource::kPad, prop, p, pad, 0, 0);
      }
    }
  }
  check_property(s, ObsSource::kPad, ObsProperty::kPadActive, 0, -1, 0, 0);
  check_property(s, ObsSource::kPad, ObsProperty::kPadActive, 0, 34, 0, 0);
}

void test_prev_action_properties() {
  const ObsSnapshot s = make_main_snapshot();
  const int count = static_cast<int>(ObsProperty::kCount);
  for (int p = 0; p < 2; ++p) {
    for (int lag = 0; lag < kObsMaxActionLags; ++lag) {
      for (int comp = 0; comp < kObsActionComponents; ++comp) {
        for (int pi = 0; pi < count; ++pi) {
          check_property(s, ObsSource::kPrevAction,
                         static_cast<ObsProperty>(pi), p, 0, lag, comp);
        }
      }
    }
  }
  expect_near(eval_property_at(s, ObsSource::kPrevAction,
                               ObsProperty::kPrevAction, 0, 0, 0, 8),
              0.f, 0.f, "prev_action_bad_component");
  expect_near(eval_property_at(s, ObsSource::kPrevAction,
                               ObsProperty::kPrevAction, 0, 0, 4, 0),
              0.f, 0.f, "prev_action_bad_lag");
}

void test_flag_predicates() {
  ObsSnapshot s{};
  ObsCar& c = s.cars[0];
  c.flags = kCarFlagHasJumped;
  c.air_time_since_jump = 0.5f;
  expect_near(eval_property(s, ObsSource::kSelfCar, ObsProperty::kHasJump, 0),
              0.f, 0.f, "has_jump_false");
  expect_near(eval_property(s, ObsSource::kSelfCar, ObsProperty::kHasFlip, 0),
              1.f, 0.f, "has_flip_true");
  c.air_time_since_jump = 1.25f;
  expect_near(eval_property(s, ObsSource::kSelfCar, ObsProperty::kHasFlip, 0),
              0.f, 0.f, "has_flip_at_timeout");
  expect_near(
      eval_property(s, ObsSource::kSelfCar, ObsProperty::kHasFlipOrJump, 0),
      0.f, 0.f, "has_flip_or_jump_timeout");
  c.air_time_since_jump = 1.2499f;
  expect_near(eval_property(s, ObsSource::kSelfCar, ObsProperty::kHasFlip, 0),
              1.f, 0.f, "has_flip_below_timeout");
  c.flags |= kCarFlagHasDoubleJumped;
  expect_near(eval_property(s, ObsSource::kSelfCar, ObsProperty::kHasFlip, 0),
              0.f, 0.f, "has_flip_double_jumped");
  c.flags &= ~kCarFlagHasDoubleJumped;
  c.flags |= kCarFlagHasFlipped;
  expect_near(eval_property(s, ObsSource::kSelfCar, ObsProperty::kHasFlip, 0),
              0.f, 0.f, "has_flip_flipped");
  c.flags |= kCarFlagOnGround;
  expect_near(
      eval_property(s, ObsSource::kSelfCar, ObsProperty::kHasFlipOrJump, 0),
      1.f, 0.f, "has_flip_or_jump_grounded");
  expect_near(eval_property(s, ObsSource::kSelfCar, ObsProperty::kHasFlip, 0),
              0.f, 0.f, "has_flip_grounded_still_flipped");
  c.flags = kCarFlagDemoed | kCarFlagHasDoubleJumped | kCarFlagHasFlipped |
            kCarFlagIsFlipping | kCarFlagIsJumping | kCarFlagIsSupersonic |
            kCarFlagIsBoosting | kCarFlagWorldContact;
  const ObsProperty flags[] = {
      ObsProperty::kOnGround,      ObsProperty::kDemoed,
      ObsProperty::kHasJump,       ObsProperty::kHasFlip,
      ObsProperty::kHasFlipOrJump, ObsProperty::kHasJumped,
      ObsProperty::kHasFlipped,    ObsProperty::kHasDoubleJumped,
      ObsProperty::kIsJumping,     ObsProperty::kIsFlipping,
      ObsProperty::kIsSupersonic,  ObsProperty::kIsBoosting,
      ObsProperty::kWorldContact};
  const float wanted[] = {0.f, 1.f, 1.f, 0.f, 0.f, 0.f, 1.f,
                          1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
  for (int i = 0; i < 13; ++i) {
    expect_near(eval_property(s, ObsSource::kSelfCar, flags[i], 0), wanted[i],
                0.f, "flag_predicate_serialization");
  }
}

Vec3 local_ref(const car::Mat3& basis, Vec3 value) {
  return {dot(basis.c0, value), dot(basis.c1, value), dot(basis.c2, value)};
}

Vec3 mirror_ref(Vec3 value, bool mirror) {
  return mirror ? Vec3{-value.x, -value.y, value.z} : value;
}

Vec3 yaw_rotate_ref(Vec3 value, float theta) {
  const float ct = std::cos(theta);
  const float st = std::sin(theta);
  return {ct * value.x - st * value.y, st * value.x + ct * value.y, value.z};
}

void test_frames_world_mirror() {
  const ObsSnapshot s = make_main_snapshot();
  const Vec3 point = {321.5f, -654.25f, 77.75f};
  const Vec3 vec = {123.5f, -77.25f, 44.5f};
  for (int p = 0; p < 2; ++p) {
    const bool orange = p == 1;
    expect_vec(
        apply_transform(s, ObsValueKind::kPoint, point, ObsFrame::kWorld, p),
        point, 0.f, "world_point");
    expect_vec(
        apply_transform(s, ObsValueKind::kVector, vec, ObsFrame::kWorld, p),
        vec, 0.f, "world_vector");
    expect_vec(apply_transform(s, ObsValueKind::kPoint, point,
                               ObsFrame::kTeamMirror, p),
               mirror_ref(point, orange), 0.f, "team_mirror_point");
    expect_vec(apply_transform(s, ObsValueKind::kVector, vec,
                               ObsFrame::kTeamMirror, p),
               mirror_ref(vec, orange), 0.f, "team_mirror_vector");
    const Vec3 vectors[] = {s.cars[p].basis.c0, s.cars[p].basis.c1,
                            s.cars[p].basis.c2, s.cars[p].ang_vel, s.ball.vel};
    for (int i = 0; i < 5; ++i) {
      expect_vec(apply_transform(s, ObsValueKind::kVector, vectors[i],
                                 ObsFrame::kTeamMirror, p),
                 mirror_ref(vectors[i], orange), 0.f, "team_mirror_fields");
    }
  }
}

void test_frame_car_local() {
  const ObsSnapshot s = make_main_snapshot();
  for (int p = 0; p < 2; ++p) {
    const ObsCar& self = s.cars[p];
    const Vec3 point = s.ball.pos;
    const Vec3 rotated_point = local_ref(self.basis, point - self.pos);
    expect_vec(apply_transform(s, ObsValueKind::kPoint, point,
                               ObsFrame::kCarLocal3D, p),
               rotated_point, 1e-5f, "car_local_point");
    const Vec3 vector = s.cars[1 - p].vel;
    const Vec3 rotated_vector = local_ref(self.basis, vector);
    expect_vec(apply_transform(s, ObsValueKind::kVector, vector,
                               ObsFrame::kCarLocal3D, p),
               rotated_vector, 1e-5f, "car_local_vector");
    expect_vec(apply_transform(s, ObsValueKind::kVector, self.basis.c0,
                               ObsFrame::kCarLocal3D, p),
               {1.f, 0.f, 0.f}, 1e-5f, "car_local_self_forward");
    expect_vec(apply_transform(s, ObsValueKind::kVector, self.basis.c1,
                               ObsFrame::kCarLocal3D, p),
               {0.f, 1.f, 0.f}, 1e-5f, "car_local_self_right");
    expect_vec(apply_transform(s, ObsValueKind::kVector, self.basis.c2,
                               ObsFrame::kCarLocal3D, p),
               {0.f, 0.f, 1.f}, 1e-5f, "car_local_self_up");
    expect_vec(apply_transform(s, ObsValueKind::kPoint, self.pos,
                               ObsFrame::kCarLocal3D, p),
               {0.f, 0.f, 0.f}, 1e-5f, "car_local_self_origin");
  }
}

void test_frame_yaw_local() {
  ObsSnapshot hand{};
  for (int k = 0; k < 2; ++k) {
    hand.cars[k].pos = {100.f, 200.f, 30.f};
    hand.cars[k].basis = {
        {0.6f, 0.8f, 0.f}, {-0.8f, 0.6f, 0.f}, {0.f, 0.f, 1.f}};
  }
  const Vec3 forward = {0.6f, 0.8f, 0.f};
  const Vec3 right = {-0.8f, 0.6f, 0.f};
  const Vec3 up = {0.f, 0.f, 1.f};
  const Vec3 local_point = forward * 10.f + right * -3.f + up * 4.f;
  const Vec3 local_vec = forward * 10.f + right * -3.f;
  for (int p = 0; p < 2; ++p) {
    expect_vec(apply_transform(hand, ObsValueKind::kPoint,
                               hand.cars[p].pos + local_point,
                               ObsFrame::kYawLocal2D, p),
               {3.f, 10.f, 4.f}, 1e-5f, "yaw_local_hand_point");
    expect_vec(apply_transform(hand, ObsValueKind::kVector, local_vec,
                               ObsFrame::kYawLocal2D, p),
               {3.f, 10.f, 0.f}, 1e-5f, "yaw_local_hand_vector");
    expect_vec(apply_transform(hand, ObsValueKind::kVector, up,
                               ObsFrame::kYawLocal2D, p),
               {0.f, 0.f, 1.f}, 1e-5f, "yaw_local_hand_up");
  }
  const ObsSnapshot s = make_main_snapshot();
  const Vec3 world_point = s.ball.pos;
  const Vec3 world_vec = s.ball.vel;
  for (int p = 0; p < 2; ++p) {
    const bool orange = p == 1;
    const ObsCar& self = s.cars[p];
    const Vec3 origin = mirror_ref(self.pos, orange);
    const Vec3 fwd = mirror_ref(self.basis.c0, orange);
    const float theta = std::atan2(fwd.x, fwd.y);
    const Vec3 point_m = mirror_ref(world_point, orange);
    expect_vec(apply_transform(s, ObsValueKind::kPoint, world_point,
                               ObsFrame::kYawLocal2D, p),
               yaw_rotate_ref(point_m - origin, theta), 1e-5f,
               "yaw_local_point");
    expect_vec(apply_transform(s, ObsValueKind::kVector, world_vec,
                               ObsFrame::kYawLocal2D, p),
               yaw_rotate_ref(mirror_ref(world_vec, orange), theta), 1e-5f,
               "yaw_local_vector");
    expect_vec(apply_transform(s, ObsValueKind::kVector, self.basis.c0,
                               ObsFrame::kYawLocal2D, p),
               {0.f,
                std::sqrt(self.basis.c0.x * self.basis.c0.x +
                          self.basis.c0.y * self.basis.c0.y),
                self.basis.c0.z},
               1e-5f, "yaw_local_self_forward");
  }
}

void test_frame_anchor() {
  const ObsSnapshot s = make_main_snapshot();
  const Vec3 custom = {2500.f, -3000.f, 250.f};
  const Vec3 point = s.cars[0].pos;
  const Vec3 vec = s.ball.vel;
  for (int p = 0; p < 2; ++p) {
    const bool orange = p == 1;
    const ObsAnchorSpec ball{ObsAnchorKind::kBall, {}};
    expect_vec(apply_transform(s, ObsValueKind::kPoint, point,
                               ObsFrame::kAnchorRelative, p, ball),
               mirror_ref(point - s.ball.pos, orange), 1e-5f,
               "anchor_ball_point");
    expect_vec(apply_transform(s, ObsValueKind::kVector, vec,
                               ObsFrame::kAnchorRelative, p, ball),
               mirror_ref(vec, orange), 1e-5f, "anchor_ball_vector");
    const ObsAnchorSpec world{ObsAnchorKind::kWorldPoint, custom};
    expect_vec(apply_transform(s, ObsValueKind::kPoint, point,
                               ObsFrame::kAnchorRelative, p, world),
               mirror_ref(point - custom, orange), 1e-5f,
               "anchor_custom_point");
    expect_vec(apply_transform(s, ObsValueKind::kVector, vec,
                               ObsFrame::kAnchorRelative, p, world),
               mirror_ref(vec, orange), 1e-5f, "anchor_custom_vector");
  }
  const ObsAnchorSpec anchors[] = {
      {ObsAnchorKind::kBall, {}},
      {ObsAnchorKind::kWorldPoint, custom},
      {ObsAnchorKind::kBlueGoal, {}},
      {ObsAnchorKind::kOrangeGoal, {}},
      {ObsAnchorKind::kSelfCar, {}},
      {ObsAnchorKind::kOpponentCar, {}},
  };
  for (int p = 0; p < 2; ++p) {
    const bool orange = p == 1;
    const Vec3 positions[] = {
        s.ball.pos,
        custom,
        {0.f, -kObsGoalCenterY, 0.f},
        {0.f, kObsGoalCenterY, 0.f},
        s.cars[p].pos,
        s.cars[1 - p].pos,
    };
    for (int i = 0; i < 6; ++i) {
      expect_vec(anchor_position(s, anchors[i], p), positions[i], 0.f,
                 "anchor_position_kind");
      expect_vec(apply_transform(s, ObsValueKind::kPoint, point,
                                 ObsFrame::kAnchorRelative, p, anchors[i]),
                 mirror_ref(point - positions[i], orange), 1e-5f,
                 "anchor_kind_point");
      expect_vec(apply_transform(s, ObsValueKind::kVector, vec,
                                 ObsFrame::kAnchorRelative, p, anchors[i]),
                 mirror_ref(vec, orange), 1e-5f, "anchor_kind_vector");
    }
  }
  expect_near(kObsGoalCenterY, 5124.25f, 0.f, "anchor_goal_center_y");
}

ObsField make_field(ObsSource source, ObsProperty property,
                    ObsFrame frame = ObsFrame::kWorld, float scale = 1.f,
                    float bias = 0.f) {
  ObsField field{};
  field.source = source;
  field.property = property;
  field.frame = frame;
  field.scale = scale;
  field.bias = bias;
  return field;
}

void test_scalar_field_affine_masks() {
  const ObsSnapshot s = make_main_snapshot();
  const ObsField mirrored =
      make_field(ObsSource::kOpponentCar, ObsProperty::kPosX,
                 ObsFrame::kTeamMirror, 2.f, 3.f);
  expect_near(eval_obs_field(s, mirrored, 0), s.cars[1].pos.x * 2.f + 3.f,
              1e-5f, "field_opp_blue");
  expect_near(eval_obs_field(s, mirrored, 1), -s.cars[0].pos.x * 2.f + 3.f,
              1e-5f, "field_opp_orange");
  ObsField disabled = make_field(ObsSource::kSelfCar, ObsProperty::kPosX,
                                 ObsFrame::kWorld, 2.f, 7.f);
  disabled.flags = kFieldDisabled;
  expect_near(eval_obs_field(s, disabled, 0), 0.f, 0.f, "field_disabled");
  const ObsField bad_slot = make_field(ObsSource::kCarSlot3, ObsProperty::kPosX,
                                       ObsFrame::kAnchorRelative, 1.f, 99.f);
  expect_near(eval_obs_field(s, bad_slot, 0), 0.f, 0.f,
              "field_out_of_range_slot");
  const ObsField bad_slot7 = make_field(ObsSource::kCarSlot7, ObsProperty::kOne,
                                        ObsFrame::kWorld, 1.f, 99.f);
  expect_near(eval_obs_field(s, bad_slot7, 0), 0.f, 0.f,
              "field_out_of_range_slot7");
  const ObsField const_zero = make_field(
      ObsSource::kConstant, ObsProperty::kZero, ObsFrame::kWorld, 1.f, 0.f);
  expect_near(eval_obs_field(s, const_zero, 0), 0.f, 0.f,
              "field_constant_zero");
  const ObsField const_one = make_field(ObsSource::kConstant, ObsProperty::kOne,
                                        ObsFrame::kWorld, 2.f, 3.f);
  expect_near(eval_obs_field(s, const_one, 0), 5.f, 0.f,
              "field_constant_one_affine");
  ObsField anchored = make_field(ObsSource::kOpponentCar, ObsProperty::kPosX,
                                 ObsFrame::kAnchorRelative);
  anchored.anchor = {ObsAnchorKind::kWorldPoint, {100.f, -200.f, 50.f}};
  expect_near(eval_obs_field(s, anchored, 0), s.cars[1].pos.x - 100.f, 1e-5f,
              "field_anchor_blue");
  expect_near(eval_obs_field(s, anchored, 1), -(s.cars[0].pos.x - 100.f), 1e-5f,
              "field_anchor_orange");
  ObsField pad_field = make_field(ObsSource::kPad, ObsProperty::kPadActive);
  pad_field.pad_index = 17;
  const float pad_want = (s.pads[17].flags & kPadFlagActive) != 0u ? 1.f : 0.f;
  expect_near(eval_obs_field(s, pad_field, 0), pad_want, 0.f,
              "field_pad_context");
  ObsField history_field =
      make_field(ObsSource::kPrevAction, ObsProperty::kPrevAction);
  history_field.lag = 1;
  history_field.component = 3;
  expect_near(eval_obs_field(s, history_field, 1), s.prev_actions[1][1][3], 0.f,
              "field_history_context");
  ObsField mirror_flag =
      make_field(ObsSource::kOpponentCar, ObsProperty::kPosX,
                 ObsFrame::kWorld, 2.f, 3.f);
  mirror_flag.flags = kFieldMirror;
  expect_near(eval_obs_field(s, mirror_flag, 0), s.cars[1].pos.x * 2.f + 3.f,
              1e-5f, "field_mirror_flag_blue");
  expect_near(eval_obs_field(s, mirror_flag, 1),
              -s.cars[0].pos.x * 2.f + 3.f, 1e-5f,
              "field_mirror_flag_orange");
  ObsField double_mirror =
      make_field(ObsSource::kSelfCar, ObsProperty::kPosX,
                 ObsFrame::kTeamMirror, 1.f, 0.f);
  double_mirror.flags = kFieldMirror;
  expect_near(eval_obs_field(s, double_mirror, 0), s.cars[0].pos.x, 1e-5f,
              "field_double_mirror_blue");
  expect_near(eval_obs_field(s, double_mirror, 1), s.cars[1].pos.x, 1e-5f,
              "field_double_mirror_orange");
  ObsField mask_flag = make_field(ObsSource::kSelfCar, ObsProperty::kOnGround,
                                  ObsFrame::kWorld, 2.f, 5.f);
  mask_flag.flags = kFieldMask;
  expect_near(eval_obs_field(s, mask_flag, 0), 5.f, 0.f,
              "field_mask_flag_blue");
  expect_near(eval_obs_field(s, mask_flag, 1), 7.f, 0.f,
              "field_mask_flag_orange");
  ObsField mask_nonbool = make_field(ObsSource::kSelfCar, ObsProperty::kBoost,
                                     ObsFrame::kWorld, 2.f, 5.f);
  mask_nonbool.flags = kFieldMask;
  expect_near(eval_obs_field(s, mask_nonbool, 0), 7.f, 0.f,
              "field_mask_canonical_blue");
  expect_near(eval_obs_field(s, mask_nonbool, 1), 7.f, 0.f,
              "field_mask_canonical_orange");
  ObsField both_flags = mask_nonbool;
  both_flags.flags = kFieldMask | kFieldMirror;
  expect_near(eval_obs_field(s, both_flags, 0), 7.f, 0.f,
              "field_mask_mirror_blue");
  expect_near(eval_obs_field(s, both_flags, 1), 3.f, 0.f,
              "field_mask_mirror_orange");
}

void test_scalar_block_rows() {
  const ObsSnapshot s = make_main_snapshot();
  ScalarBlockSection section{};
  section.output_id = 0;
  section.start = 3;
  section.scope = ObsScope::kShared;
  section.field_count = 5;
  section.fields[0] = make_field(ObsSource::kConstant, ObsProperty::kOne);
  section.fields[1] = make_field(ObsSource::kSelfCar, ObsProperty::kPosX);
  ObsField disabled = make_field(ObsSource::kSelfCar, ObsProperty::kPosX,
                                 ObsFrame::kWorld, 2.f, 7.f);
  disabled.flags = kFieldDisabled;
  section.fields[2] = disabled;
  section.fields[3] = make_field(ObsSource::kCarSlot3, ObsProperty::kPosX,
                                 ObsFrame::kAnchorRelative, 1.f, 99.f);
  ObsField pad_field = make_field(ObsSource::kPad, ObsProperty::kPadActive);
  pad_field.pad_index = 17;
  const float pad_want = (s.pads[17].flags & kPadFlagActive) != 0u ? 1.f : 0.f;
  section.fields[4] = pad_field;
  float row[12];
  for (float& v : row) v = -7.f;
  eval_scalar_block(section, s, 0, row, 12);
  expect_near(row[0], -7.f, 0.f, "block_prefix_untouched");
  expect_near(row[2], -7.f, 0.f, "block_before_start_untouched");
  expect_near(row[3], 1.f, 0.f, "block_constant_one");
  expect_near(row[4], s.cars[0].pos.x, 0.f, "block_blue_self");
  expect_near(row[5], 0.f, 0.f, "block_disabled_zero");
  expect_near(row[6], 0.f, 0.f, "block_bad_slot_zero");
  expect_near(row[7], pad_want, 0.f, "block_pad_context");
  expect_near(row[8], -7.f, 0.f, "block_after_untouched");
  eval_scalar_block(section, s, 1, row, 12);
  expect_near(row[4], s.cars[1].pos.x, 0.f, "block_orange_self");
  row[6] = -7.f;
  eval_scalar_block(section, s, 0, row, 6);
  expect_near(row[6], -7.f, 0.f, "block_width_guard");
}

void test_host_scope_layout() {
  const ObsSnapshot s = make_main_snapshot();
  ScalarBlockSection sections[2]{};
  sections[0].output_id = 0;
  sections[0].start = 2;
  sections[0].scope = ObsScope::kShared;
  sections[0].field_count = 1;
  sections[0].fields[0] = make_field(ObsSource::kSelfCar, ObsProperty::kPosX);
  sections[1].output_id = 1;
  sections[1].start = 1;
  sections[1].scope = ObsScope::kPerPlayer;
  sections[1].field_count = 1;
  sections[1].fields[0] = make_field(ObsSource::kSelfCar, ObsProperty::kPosZ);
  float shared[8]{};
  float per_player[2][8]{};
  ObsOutputView views[2]{};
  views[0] = {shared, 8, 0};
  views[1] = {&per_player[0][0], 8, 8};
  ObsSectionList list{};
  list.scalar_blocks = sections;
  list.scalar_block_count = 2;
  evaluate_obs_spec(list, s, views, 2);
  expect_near(shared[2], s.cars[0].pos.x, 0.f, "host_shared_value");
  expect_near(shared[0], 0.f, 0.f, "host_shared_prefix_zero");
  expect_near(per_player[0][1], s.cars[0].pos.z, 0.f, "host_player0_value");
  expect_near(per_player[1][1], s.cars[1].pos.z, 0.f, "host_player1_value");
  expect_near(per_player[0][0], 0.f, 0.f, "host_player_prefix_zero");
}

void build_entity_token_section(EntityTokenSection& section) {
  section.output_id = 0;
  section.start = 2;
  section.scope = ObsScope::kPerPlayer;
  section.token_count = 6;
  section.stride = 7;
  section.token_slots[0] = ObsTokenSlot::kCarSlot0;
  section.token_slots[1] = ObsTokenSlot::kCarSlot1;
  section.token_slots[2] = ObsTokenSlot::kCarSlot2;
  section.token_slots[3] = ObsTokenSlot::kCarSlot7;
  section.token_slots[4] = ObsTokenSlot::kBall;
  section.token_slots[5] = ObsTokenSlot::kZero;
  section.fields[0] = make_field(ObsSource::kToken, ObsProperty::kPresent);
  section.fields[1] = make_field(ObsSource::kToken, ObsProperty::kIsSelf);
  section.fields[2] = make_field(ObsSource::kToken, ObsProperty::kIsSelfTeam);
  section.fields[3] =
      make_field(ObsSource::kToken, ObsProperty::kIsOpponentTeam);
  section.fields[4] = make_field(ObsSource::kToken, ObsProperty::kTeamIndex);
  section.fields[5] = make_field(ObsSource::kToken, ObsProperty::kPosX);
  section.fields[6] = make_field(ObsSource::kConstant, ObsProperty::kOne,
                                 ObsFrame::kWorld, 1.f, 5.f);
}

void test_entity_tokens() {
  const ObsSnapshot s = make_main_snapshot();
  EntityTokenSection section{};
  build_entity_token_section(section);
  const int width = 2 + 6 * 7;
  float row[width + 2];
  for (int p = 0; p < 2; ++p) {
    for (float& v : row) v = -9.f;
    eval_entity_token(section, s, p, row, width + 2);
    expect_near(row[0], -9.f, 0.f, "entity_prefix_untouched");
    expect_near(row[1], -9.f, 0.f, "entity_before_start_untouched");
    const int c0 = 2;
    const int c1 = 2 + 7;
    const int ball = 2 + 4 * 7;
    expect_near(row[c0 + 0], 1.f, 0.f, "entity_car0_present");
    expect_near(row[c0 + 1], p == 0 ? 1.f : 0.f, 0.f, "entity_car0_self");
    expect_near(row[c0 + 2], p == 0 ? 1.f : 0.f, 0.f, "entity_car0_self_team");
    expect_near(row[c0 + 3], p == 0 ? 0.f : 1.f, 0.f, "entity_car0_opp_team");
    expect_near(row[c0 + 4], 0.f, 0.f, "entity_car0_team_index");
    expect_near(row[c0 + 5], s.cars[0].pos.x, 0.f, "entity_car0_posx");
    expect_near(row[c0 + 6], 6.f, 0.f, "entity_car0_affine");
    expect_near(row[c1 + 1], p == 1 ? 1.f : 0.f, 0.f, "entity_car1_self");
    expect_near(row[c1 + 2], p == 1 ? 1.f : 0.f, 0.f, "entity_car1_self_team");
    expect_near(row[c1 + 3], p == 1 ? 0.f : 1.f, 0.f, "entity_car1_opp_team");
    expect_near(row[c1 + 4], 1.f, 0.f, "entity_car1_team_index");
    expect_near(row[c1 + 5], s.cars[1].pos.x, 0.f, "entity_car1_posx");
    for (int t = 2; t < 6; ++t) {
      if (t == 4) continue;
      for (int f = 0; f < 7; ++f) {
        expect_near(row[2 + t * 7 + f], 0.f, 0.f, "entity_zero_pad_row");
      }
    }
    expect_near(row[ball + 0], 1.f, 0.f, "entity_ball_present");
    expect_near(row[ball + 1], 0.f, 0.f, "entity_ball_not_self");
    expect_near(row[ball + 5], s.ball.pos.x, 0.f, "entity_ball_posx");
    expect_near(row[ball + 6], 6.f, 0.f, "entity_ball_affine");
    expect_near(row[2 + 6 * 7], -9.f, 0.f, "entity_tail_untouched");
    expect_near(row[2 + 6 * 7 + 1], -9.f, 0.f, "entity_tail_untouched2");
  }
  section.presence_mask = (uint64_t{1} << 0) | (uint64_t{1} << 4);
  for (float& v : row) v = -9.f;
  eval_entity_token(section, s, 0, row, width + 2);
  expect_near(row[2], 1.f, 0.f, "mask_keeps_car0");
  expect_near(row[2 + 7 + 6], 0.f, 0.f, "mask_zeroes_car1_row");
  expect_near(row[2 + 4 * 7 + 0], 1.f, 0.f, "mask_keeps_ball");
  section.presence_mask = 0;
  eval_entity_token(section, s, 0, row, width + 2);
  for (int t = 0; t < 6; ++t) {
    for (int f = 0; f < 7; ++f) {
      expect_near(row[2 + t * 7 + f], 0.f, 0.f, "zero_mask_all_rows");
    }
  }
}

void test_pad_tokens() {
  const ObsSnapshot s = make_main_snapshot();
  PadTokenSection section{};
  section.output_id = 0;
  section.start = 1;
  section.scope = ObsScope::kPerPlayer;
  section.stride = 8;
  for (int t = 0; t < kObsPads; ++t) {
    section.pad_order[t] = static_cast<uint8_t>(33 - t);
  }
  section.fields[0] = make_field(ObsSource::kPad, ObsProperty::kPadActive);
  section.fields[1] = make_field(ObsSource::kPad, ObsProperty::kPadBig);
  section.fields[2] = make_field(ObsSource::kPad, ObsProperty::kPadSmall);
  section.fields[3] = make_field(ObsSource::kPad, ObsProperty::kPadX);
  section.fields[4] = make_field(ObsSource::kPad, ObsProperty::kPadY);
  section.fields[5] = make_field(ObsSource::kPad, ObsProperty::kPadZ);
  section.fields[6] = make_field(ObsSource::kToken, ObsProperty::kPadCooldown);
  section.fields[7] = make_field(ObsSource::kPad, ObsProperty::kPadSize);
  const int width = 1 + kObsPads * 8;
  float row[width + 1];
  for (int p = 0; p < 2; ++p) {
    for (float& v : row) v = -9.f;
    eval_pad_token(section, s, p, row, width + 1);
    expect_near(row[0], -9.f, 0.f, "pad_prefix_untouched");
    expect_near(row[width], -9.f, 0.f, "pad_tail_untouched");
    for (int t = 0; t < kObsPads; ++t) {
      const ObsPad& pad = s.pads[33 - t];
      const bool big = (pad.flags & kPadFlagBig) != 0u;
      const bool active = (pad.flags & kPadFlagActive) != 0u;
      const int base = 1 + t * 8;
      expect_near(row[base + 0], active ? 1.f : 0.f, 0.f, "pad_active");
      expect_near(row[base + 1], big ? 1.f : 0.f, 0.f, "pad_big");
      expect_near(row[base + 2], big ? 0.f : 1.f, 0.f, "pad_small");
      expect_near(row[base + 3], pad.pos.x, 0.f, "pad_x");
      expect_near(row[base + 4], pad.pos.y, 0.f, "pad_y");
      expect_near(row[base + 5], pad.pos.z, 0.f, "pad_z");
      expect_near(row[base + 6], pad.cooldown, 0.f, "pad_cooldown");
      expect_near(row[base + 7], pad.size, 0.f, "pad_size");
    }
  }
  PadTokenSection invalid{};
  invalid.stride = 1;
  invalid.fields[0] = make_field(ObsSource::kConstant, ObsProperty::kOne,
                                 ObsFrame::kWorld, 1.f, 5.f);
  invalid.pad_order[0] = 200;
  invalid.pad_order[1] = 0;
  float bad[2];
  eval_pad_token(invalid, s, 0, bad, 2);
  expect_near(bad[0], 0.f, 0.f, "pad_invalid_order_zero");
  expect_near(bad[1], 6.f, 0.f, "pad_valid_order_affine");
}

void test_field_flags_shared_and_tokens() {
  const ObsSnapshot s = make_main_snapshot();
  ScalarBlockSection shared{};
  shared.output_id = 0;
  shared.start = 0;
  shared.scope = ObsScope::kShared;
  shared.field_count = 1;
  shared.fields[0] =
      make_field(ObsSource::kBall, ObsProperty::kPosX,
                 ObsFrame::kWorld, 2.f, 1.f);
  shared.fields[0].flags = kFieldMirror;
  float shared_row[1]{};
  eval_scalar_section_output(shared, s, {shared_row, 1, 0});
  expect_near(shared_row[0], s.ball.pos.x * 2.f + 1.f, 1e-5f,
              "field_mirror_shared_no_sign_effect");
  EntityTokenSection entity{};
  entity.output_id = 0;
  entity.start = 0;
  entity.scope = ObsScope::kPerPlayer;
  entity.token_count = 1;
  entity.stride = 1;
  entity.token_slots[0] = ObsTokenSlot::kCarSlot0;
  entity.fields[0] =
      make_field(ObsSource::kToken, ObsProperty::kPosX, ObsFrame::kWorld);
  entity.fields[0].flags = kFieldMirror;
  float token_row[1]{};
  eval_entity_token(entity, s, 0, token_row, 1);
  expect_near(token_row[0], s.cars[0].pos.x, 1e-5f,
              "field_mirror_token_blue");
  eval_entity_token(entity, s, 1, token_row, 1);
  expect_near(token_row[0], -s.cars[0].pos.x, 1e-5f,
              "field_mirror_token_orange");
  PadTokenSection pad{};
  pad.output_id = 0;
  pad.start = 0;
  pad.scope = ObsScope::kPerPlayer;
  pad.stride = 1;
  pad.fields[0] = make_field(ObsSource::kToken, ObsProperty::kPadActive);
  pad.fields[0].flags = kFieldMask;
  pad.fields[0].scale = 2.f;
  pad.fields[0].bias = -1.f;
  float pad_row[1]{};
  eval_pad_token(pad, s, 0, pad_row, 1);
  const float active = (s.pads[0].flags & kPadFlagActive) != 0u ? 1.f : 0.f;
  expect_near(pad_row[0], active * 2.f - 1.f, 0.f,
              "field_mask_pad_token");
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

constexpr float kNextoInvert[24] = {
    1.f,  1.f, 1.f,  1.f,  1.f, -1.f, -1.f, 1.f, -1.f, -1.f, 1.f, -1.f,
    -1.f, 1.f, -1.f, -1.f, 1.f, -1.f, -1.f, 1.f, 1.f,  1.f,  1.f, 1.f};

constexpr float kNextoNorm[24] = {
    1.f,    1.f,    1.f,    1.f,  1.f, 2300.f, 2300.f, 2300.f,
    2300.f, 2300.f, 2300.f, 1.f,  1.f, 1.f,    1.f,    1.f,
    1.f,    5.5f,   5.5f,   5.5f, 1.f, 1.f,    1.f,    1.f};

void build_pad_map(const float locs[34][3], const pads::PadLayout& layout,
                   int out[34]) {
  for (int k = 0; k < kObsPads; ++k) {
    float best_d = 1e30f;
    int best_j = 0;
    for (int j = 0; j < kObsPads; ++j) {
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

void test_qm_pad_order() {
  const ObsSnapshot s = make_main_snapshot();
  const pads::PadLayout layout = pads::make_pad_layout();
  int order[34];
  build_pad_map(kQmPadLocs, layout, order);
  bool seen[34]{};
  for (int t = 0; t < 34; ++t) seen[order[t]] = true;
  for (int j = 0; j < 34; ++j) {
    expect_true(seen[j], "qm_pad_order_is_permutation");
  }
  PadTokenSection section{};
  section.stride = 3;
  for (int t = 0; t < 34; ++t) {
    section.pad_order[t] = static_cast<uint8_t>(order[t]);
  }
  section.fields[0] = make_field(ObsSource::kPad, ObsProperty::kPadX);
  section.fields[1] = make_field(ObsSource::kPad, ObsProperty::kPadY);
  section.fields[2] = make_field(ObsSource::kPad, ObsProperty::kPadZ);
  float row[34 * 3];
  eval_pad_token(section, s, 0, row, 34 * 3);
  for (int t = 0; t < 34; ++t) {
    expect_near(row[t * 3 + 0], kQmPadLocs[t][0], 0.f, "qm_pad_x");
    expect_near(row[t * 3 + 1], kQmPadLocs[t][1], 0.f, "qm_pad_y");
    expect_near(row[t * 3 + 2], kQmPadLocs[t][2], 0.f, "qm_pad_z");
  }
}

void test_action_history() {
  ObsSnapshot s = make_main_snapshot();
  s.episode_steps = 2;
  ActionHistorySection section{};
  section.output_id = 0;
  section.start = 2;
  section.scope = ObsScope::kPerPlayer;
  section.lag_count = 4;
  section.lag_order[0] = 0;
  section.lag_order[1] = 1;
  section.lag_order[2] = 2;
  section.lag_order[3] = 3;
  const int width = 2 + 4 * 8 + 2;
  float out[2][width];
  for (int p = 0; p < 2; ++p) {
    for (float& v : out[p]) v = -9.f;
    eval_action_history(section, s, p, out[p], width);
    expect_near(out[p][0], -9.f, 0.f, "history_prefix_untouched");
    expect_near(out[p][1], -9.f, 0.f, "history_before_start_untouched");
    for (int slot = 0; slot < 4; ++slot) {
      for (int c = 0; c < 8; ++c) {
        const float want = slot < 2 ? s.prev_actions[p][slot][c] : 0.f;
        expect_near(out[p][2 + slot * 8 + c], want, 0.f, "history_lag");
      }
    }
    expect_near(out[p][width - 2], -9.f, 0.f, "history_tail_untouched");
    expect_near(out[p][width - 1], -9.f, 0.f, "history_tail_untouched2");
  }
  section.lag_count = 3;
  section.lag_order[0] = 1;
  section.lag_order[1] = 0;
  section.lag_order[2] = 3;
  float reordered[2 + 3 * 8];
  eval_action_history(section, s, 1, reordered, 2 + 3 * 8);
  for (int c = 0; c < 8; ++c) {
    expect_near(reordered[2 + c], s.prev_actions[1][1][c], 0.f,
                "history_reorder_lag1");
    expect_near(reordered[2 + 8 + c], s.prev_actions[1][0][c], 0.f,
                "history_reorder_lag0");
    expect_near(reordered[2 + 16 + c], 0.f, 0.f, "history_reorder_invalid");
  }
}

void test_action_history_reset() {
  ObsSnapshot s = make_main_snapshot();
  ActionHistorySection section{};
  section.output_id = 0;
  section.start = 2;
  section.scope = ObsScope::kPerPlayer;
  section.lag_count = 4;
  section.lag_order[0] = 0;
  section.lag_order[1] = 1;
  section.lag_order[2] = 2;
  section.lag_order[3] = 3;
  s.episode_steps = 0;
  float reset_buf[2 + 4 * 8];
  for (float& v : reset_buf) v = -9.f;
  eval_action_history(section, s, 0, reset_buf, 2 + 4 * 8);
  for (int i = 2; i < 2 + 32; ++i) {
    expect_near(reset_buf[i], 0.f, 0.f, "history_reset_zero");
  }
  expect_near(eval_property_at(s, ObsSource::kPrevAction,
                               ObsProperty::kPrevAction, 0, 0, 0, 0),
              0.f, 0.f, "history_property_reset_zero");
  s.episode_steps = 1;
  eval_action_history(section, s, 0, reset_buf, 2 + 4 * 8);
  for (int c = 0; c < 8; ++c) {
    expect_near(reset_buf[2 + c], s.prev_actions[0][0][c], 0.f,
                "history_one_decision_lag0");
    expect_near(reset_buf[2 + 8 + c], 0.f, 0.f,
                "history_one_decision_stale_lag1_zero");
  }
  expect_near(eval_property_at(s, ObsSource::kPrevAction,
                               ObsProperty::kPrevAction, 0, 0, 1, 0),
              0.f, 0.f, "history_property_stale_lag1_zero");
  section.reset_on_done = false;
  s.episode_steps = 0;
  float persistent[2 + 4 * 8];
  for (float& v : persistent) v = -9.f;
  eval_action_history(section, s, 1, persistent, 2 + 4 * 8);
  for (int lag = 0; lag < 4; ++lag) {
    for (int c = 0; c < 8; ++c) {
      expect_near(persistent[2 + lag * 8 + c], s.prev_actions[1][lag][c], 0.f,
                  "history_persistent_lag");
    }
  }
  s.episode_steps = 2;
  eval_action_history(section, s, 0, persistent, 2 + 4 * 8);
  for (int lag = 0; lag < 4; ++lag) {
    for (int c = 0; c < 8; ++c) {
      expect_near(persistent[2 + lag * 8 + c], s.prev_actions[0][lag][c], 0.f,
                  "history_persistent_across_reset");
    }
  }
  s.episode_steps = 0;
  ObsField prev_field =
      make_field(ObsSource::kPrevAction, ObsProperty::kPrevAction);
  prev_field.lag = 1;
  prev_field.component = 4;
  expect_near(eval_obs_field(s, prev_field, 0), 0.f, 0.f,
              "history_field_resets_on_done");
}

void fill_nexto_q_fields(ObsField* f) {
  const ObsSource self = ObsSource::kSelfCar;
  const ObsFrame mir = ObsFrame::kTeamMirror;
  const float inv2300 = 1.f / 2300.f;
  const float inv55 = 1.f / 5.5f;
  f[0] = make_field(self, ObsProperty::kIsSelf);
  f[1] = make_field(self, ObsProperty::kIsSelfTeam);
  f[2] = make_field(self, ObsProperty::kIsOpponentTeam);
  f[5] = make_field(self, ObsProperty::kPosX, mir, inv2300);
  f[6] = make_field(self, ObsProperty::kPosY, mir, inv2300);
  f[7] = make_field(self, ObsProperty::kPosZ, mir, inv2300);
  f[8] = make_field(self, ObsProperty::kVelX, mir, inv2300);
  f[9] = make_field(self, ObsProperty::kVelY, mir, inv2300);
  f[10] = make_field(self, ObsProperty::kVelZ, mir, inv2300);
  f[11] = make_field(self, ObsProperty::kForwardX, mir);
  f[12] = make_field(self, ObsProperty::kForwardY, mir);
  f[13] = make_field(self, ObsProperty::kForwardZ, mir);
  f[14] = make_field(self, ObsProperty::kUpX, mir);
  f[15] = make_field(self, ObsProperty::kUpY, mir);
  f[16] = make_field(self, ObsProperty::kUpZ, mir);
  f[17] = make_field(self, ObsProperty::kAngVelX, mir, inv55);
  f[18] = make_field(self, ObsProperty::kAngVelY, mir, inv55);
  f[19] = make_field(self, ObsProperty::kAngVelZ, mir, inv55);
  f[20] = make_field(self, ObsProperty::kBoost, ObsFrame::kWorld, 1.f / 100.f);
  f[21] = make_field(self, ObsProperty::kDemoed);
  f[22] = make_field(self, ObsProperty::kOnGround);
  f[23] = make_field(self, ObsProperty::kHasFlipOrJump);
}

void fill_nexto_car_fields(ObsField* f) {
  const ObsSource tok = ObsSource::kToken;
  const ObsFrame yaw = ObsFrame::kYawLocal2D;
  const float inv2300 = 1.f / 2300.f;
  const float inv55 = 1.f / 5.5f;
  f[0] = make_field(tok, ObsProperty::kIsSelf);
  f[1] = make_field(tok, ObsProperty::kIsSelfTeam);
  f[2] = make_field(tok, ObsProperty::kIsOpponentTeam);
  f[5] = make_field(tok, ObsProperty::kPosX, yaw, inv2300);
  f[6] = make_field(tok, ObsProperty::kPosY, yaw, inv2300);
  f[7] = make_field(tok, ObsProperty::kPosZ, yaw, inv2300);
  f[8] = make_field(tok, ObsProperty::kVelX, yaw, inv2300);
  f[9] = make_field(tok, ObsProperty::kVelY, yaw, inv2300);
  f[10] = make_field(tok, ObsProperty::kVelZ, yaw, inv2300);
  f[11] = make_field(tok, ObsProperty::kForwardX, yaw);
  f[12] = make_field(tok, ObsProperty::kForwardY, yaw);
  f[13] = make_field(tok, ObsProperty::kForwardZ, yaw);
  f[14] = make_field(tok, ObsProperty::kUpX, yaw);
  f[15] = make_field(tok, ObsProperty::kUpY, yaw);
  f[16] = make_field(tok, ObsProperty::kUpZ, yaw);
  f[17] = make_field(tok, ObsProperty::kAngVelX, yaw, inv55);
  f[18] = make_field(tok, ObsProperty::kAngVelY, yaw, inv55);
  f[19] = make_field(tok, ObsProperty::kAngVelZ, yaw, inv55);
  f[20] = make_field(tok, ObsProperty::kBoost, ObsFrame::kWorld, 1.f / 100.f);
  f[21] = make_field(tok, ObsProperty::kDemoed);
  f[22] = make_field(tok, ObsProperty::kOnGround);
  f[23] = make_field(tok, ObsProperty::kHasFlipOrJump);
}

void fill_nexto_ball_fields(ObsField* f) {
  const ObsSource tok = ObsSource::kToken;
  const ObsFrame yaw = ObsFrame::kYawLocal2D;
  const float inv2300 = 1.f / 2300.f;
  const float inv55 = 1.f / 5.5f;
  f[3] = make_field(ObsSource::kConstant, ObsProperty::kOne);
  f[5] = make_field(tok, ObsProperty::kPosX, yaw, inv2300);
  f[6] = make_field(tok, ObsProperty::kPosY, yaw, inv2300);
  f[7] = make_field(tok, ObsProperty::kPosZ, yaw, inv2300);
  f[8] = make_field(tok, ObsProperty::kVelX, yaw, inv2300);
  f[9] = make_field(tok, ObsProperty::kVelY, yaw, inv2300);
  f[10] = make_field(tok, ObsProperty::kVelZ, yaw, inv2300);
  f[17] = make_field(tok, ObsProperty::kAngVelX, yaw, inv55);
  f[18] = make_field(tok, ObsProperty::kAngVelY, yaw, inv55);
  f[19] = make_field(tok, ObsProperty::kAngVelZ, yaw, inv55);
}

void fill_nexto_pad_fields(ObsField* f) {
  const ObsSource pad = ObsSource::kPad;
  const ObsFrame yaw = ObsFrame::kYawLocal2D;
  const float inv2300 = 1.f / 2300.f;
  f[4] = make_field(ObsSource::kConstant, ObsProperty::kOne);
  f[5] = make_field(pad, ObsProperty::kPadX, yaw, inv2300);
  f[6] = make_field(pad, ObsProperty::kPadY, yaw, inv2300);
  f[7] = make_field(pad, ObsProperty::kPadZ, yaw, inv2300);
  f[20] = make_field(pad, ObsProperty::kPadBig, ObsFrame::kWorld, 0.88f, 0.12f);
  f[21] = make_field(pad, ObsProperty::kPadActive);
}

struct NextoSpec {
  ScalarBlockSection q_scalar;
  ActionHistorySection q_action;
  EntityTokenSection entities[2];
  PadTokenSection pads;
  int pad_map[34]{};
};

void build_nexto_spec(NextoSpec& spec) {
  build_pad_map(kNextoBoostLocs, pads::make_pad_layout(), spec.pad_map);
  spec.q_scalar.output_id = 0;
  spec.q_scalar.start = 0;
  spec.q_scalar.scope = ObsScope::kPerPlayer;
  spec.q_scalar.field_count = 24;
  fill_nexto_q_fields(spec.q_scalar.fields);
  spec.q_action.output_id = 0;
  spec.q_action.start = 24;
  spec.q_action.scope = ObsScope::kPerPlayer;
  spec.q_action.lag_count = 1;
  spec.q_action.lag_order[0] = 0;
  spec.entities[0].output_id = 1;
  spec.entities[0].start = 0;
  spec.entities[0].scope = ObsScope::kPerPlayer;
  spec.entities[0].token_count = 2;
  spec.entities[0].stride = 24;
  spec.entities[0].token_slots[0] = ObsTokenSlot::kCarSlot0;
  spec.entities[0].token_slots[1] = ObsTokenSlot::kCarSlot1;
  fill_nexto_car_fields(spec.entities[0].fields);
  spec.entities[1].output_id = 1;
  spec.entities[1].start = 48;
  spec.entities[1].scope = ObsScope::kPerPlayer;
  spec.entities[1].token_count = 1;
  spec.entities[1].stride = 24;
  spec.entities[1].token_slots[0] = ObsTokenSlot::kBall;
  fill_nexto_ball_fields(spec.entities[1].fields);
  spec.pads.output_id = 1;
  spec.pads.start = 72;
  spec.pads.scope = ObsScope::kPerPlayer;
  spec.pads.stride = 24;
  for (int k = 0; k < 34; ++k) {
    spec.pads.pad_order[k] = static_cast<uint8_t>(spec.pad_map[k]);
  }
  fill_nexto_pad_fields(spec.pads.fields);
}

bool nexto_has_flip_or_jump(const ObsCar& car) {
  const bool on_ground = (car.flags & kCarFlagOnGround) != 0u;
  const bool can_flip = (car.flags & kCarFlagHasDoubleJumped) == 0u &&
                        (car.flags & kCarFlagHasFlipped) == 0u &&
                        car.air_time_since_jump < 1.25f;
  return on_ground || can_flip;
}

void nexto_fill_car_row(float* row, const ObsCar& c, bool is_self, int team) {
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
  row[21] = (c.flags & kCarFlagDemoed) != 0u ? 1.f : 0.f;
  row[22] = (c.flags & kCarFlagOnGround) != 0u ? 1.f : 0.f;
  row[23] = nexto_has_flip_or_jump(c) ? 1.f : 0.f;
}

void nexto_fill_ball_row(float* row, const ObsBall& b) {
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

void nexto_fill_pad_rows(float* kv, const ObsSnapshot& s,
                         const int pad_map[34]) {
  for (int k = 0; k < 34; ++k) {
    float* row = kv + (3 + k) * 24;
    row[4] = 1.f;
    row[5] = kNextoBoostLocs[k][0];
    row[6] = kNextoBoostLocs[k][1];
    row[7] = kNextoBoostLocs[k][2];
    row[20] = (kNextoBoostLocs[k][2] > 72.f) ? 1.0f : 0.12f;
    const bool active = (s.pads[pad_map[k]].flags & kPadFlagActive) != 0u;
    row[21] = active ? 1.0f : 0.0f;
  }
}

void nexto_mirror_normalize(float* kv, int p_idx) {
  if (p_idx == 1) {
    for (int s = 0; s < 37; ++s) {
      float* row = kv + s * 24;
      for (int j = 0; j < 24; ++j) row[j] *= kNextoInvert[j];
      std::swap(row[1], row[2]);
    }
  }
  for (int s = 0; s < 37; ++s) {
    float* row = kv + s * 24;
    for (int j = 0; j < 24; ++j) row[j] /= kNextoNorm[j];
  }
}

void nexto_yaw_localize(float* kv, float qpx, float qpy, float qpz, float ct,
                        float st) {
  for (int s = 0; s < 37; ++s) {
    float* row = kv + s * 24;
    row[5] -= qpx;
    row[6] -= qpy;
    row[7] -= qpz;
    for (int base : {5, 8, 11, 14, 17}) {
      const float x = row[base];
      const float y = row[base + 1];
      row[base] = ct * x - st * y;
      row[base + 1] = st * x + ct * y;
    }
  }
}

void nexto_reference(const ObsSnapshot& s, const int pad_map[34], int p_idx,
                     float q[32], float kv[37 * 24]) {
  std::memset(kv, 0, 37 * 24 * sizeof(float));
  std::memset(q, 0, 32 * sizeof(float));
  nexto_fill_car_row(kv + 0 * 24, s.cars[0], p_idx == 0, 0);
  nexto_fill_car_row(kv + 1 * 24, s.cars[1], p_idx == 1, 1);
  nexto_fill_ball_row(kv + 2 * 24, s.ball);
  nexto_fill_pad_rows(kv, s, pad_map);
  nexto_mirror_normalize(kv, p_idx);
  std::memcpy(q, kv + p_idx * 24, 24 * sizeof(float));
  for (int j = 0; j < 8; ++j) q[24 + j] = s.prev_actions[p_idx][0][j];
  const float qpx = q[5];
  const float qpy = q[6];
  const float qpz = q[7];
  const float theta = std::atan2(q[11], q[12]);
  const float ct = std::cos(theta);
  const float st = std::sin(theta);
  nexto_yaw_localize(kv, qpx, qpy, qpz, ct, st);
}

void test_nexto_qkv() {
  ObsSnapshot s = make_main_snapshot();
  NextoSpec spec{};
  build_nexto_spec(spec);
  for (int k = 0; k < kObsPads; ++k) {
    s.pads[spec.pad_map[k]].pos = {kNextoBoostLocs[k][0], kNextoBoostLocs[k][1],
                                   kNextoBoostLocs[k][2]};
  }
  float q[2][32]{};
  float kv[2][37 * 24]{};
  ObsOutputView outputs[2]{};
  outputs[0] = {&q[0][0], 32, 32};
  outputs[1] = {&kv[0][0], 37 * 24, 37 * 24};
  ObsSectionList list{};
  list.scalar_blocks = &spec.q_scalar;
  list.scalar_block_count = 1;
  list.entity_tokens = spec.entities;
  list.entity_token_count = 2;
  list.pad_tokens = &spec.pads;
  list.pad_token_count = 1;
  list.action_histories = &spec.q_action;
  list.action_history_count = 1;
  evaluate_obs_spec(list, s, outputs, 2);
  float max_diff = 0.f;
  float q_ref[32];
  float kv_ref[37 * 24];
  for (int p = 0; p < 2; ++p) {
    nexto_reference(s, spec.pad_map, p, q_ref, kv_ref);
    for (int i = 0; i < 32; ++i) {
      const float d = std::fabs(q[p][i] - q_ref[i]);
      if (d > max_diff) max_diff = d;
    }
    for (int i = 0; i < 37 * 24; ++i) {
      const float d = std::fabs(kv[p][i] - kv_ref[i]);
      if (d > max_diff) max_diff = d;
    }
  }
  std::printf("nexto_qkv_max_abs_diff=%.9g\n", max_diff);
  expect_true(max_diff <= 1e-5f, "nexto_qkv_tolerance_1e-5");
  expect_true(kv[0][5] == 0.f && kv[1][29] == 0.f, "nexto_kv_self_origin_zero");
  expect_true(q[0][5] != 0.f && q[1][5] != 0.f, "nexto_q_self_pos_nonzero");
}

void fill_raw_car_fields(ObsField* f, ObsSource source) {
  const ObsProperty props[19] = {
      ObsProperty::kPosX,         ObsProperty::kPosY,
      ObsProperty::kPosZ,         ObsProperty::kVelX,
      ObsProperty::kVelY,         ObsProperty::kVelZ,
      ObsProperty::kForwardX,     ObsProperty::kForwardY,
      ObsProperty::kForwardZ,     ObsProperty::kUpX,
      ObsProperty::kUpY,          ObsProperty::kUpZ,
      ObsProperty::kAngVelX,      ObsProperty::kAngVelY,
      ObsProperty::kAngVelZ,      ObsProperty::kBoost,
      ObsProperty::kDemoed,       ObsProperty::kOnGround,
      ObsProperty::kHasFlipOrJump};
  for (int i = 0; i < 19; ++i) f[i] = make_field(source, props[i]);
}

void fill_rawflat_fields(ObsField* f) {
  const ObsProperty ball[9] = {
      ObsProperty::kPosX,    ObsProperty::kPosY,    ObsProperty::kPosZ,
      ObsProperty::kVelX,    ObsProperty::kVelY,    ObsProperty::kVelZ,
      ObsProperty::kAngVelX, ObsProperty::kAngVelY, ObsProperty::kAngVelZ};
  for (int i = 0; i < 9; ++i) {
    f[i] = make_field(ObsSource::kBall, ball[i]);
  }
  fill_raw_car_fields(f + 9, ObsSource::kSelfCar);
  fill_raw_car_fields(f + 28, ObsSource::kOpponentCar);
}

void fill_rawflat_pad(PadTokenSection& pad) {
  pad.output_id = 0;
  pad.start = 47;
  pad.scope = ObsScope::kPerPlayer;
  pad.stride = 1;
  for (int i = 0; i < 34; ++i) pad.pad_order[i] = static_cast<uint8_t>(i);
  pad.fields[0] = make_field(ObsSource::kPad, ObsProperty::kPadCooldown);
}

bool raw_can_flip(const ObsCar& c) {
  return (c.flags & kCarFlagHasDoubleJumped) == 0u &&
         (c.flags & kCarFlagHasFlipped) == 0u && c.air_time_since_jump < 1.25f;
}

void append_raw_ball(const ObsBall& ball, float*& out) {
  *out++ = ball.pos.x;
  *out++ = ball.pos.y;
  *out++ = ball.pos.z;
  *out++ = ball.vel.x;
  *out++ = ball.vel.y;
  *out++ = ball.vel.z;
  *out++ = ball.ang_vel.x;
  *out++ = ball.ang_vel.y;
  *out++ = ball.ang_vel.z;
}

void append_raw_car(const ObsCar& car, float*& out) {
  *out++ = car.pos.x;
  *out++ = car.pos.y;
  *out++ = car.pos.z;
  *out++ = car.vel.x;
  *out++ = car.vel.y;
  *out++ = car.vel.z;
  *out++ = car.basis.c0.x;
  *out++ = car.basis.c0.y;
  *out++ = car.basis.c0.z;
  *out++ = car.basis.c2.x;
  *out++ = car.basis.c2.y;
  *out++ = car.basis.c2.z;
  *out++ = car.ang_vel.x;
  *out++ = car.ang_vel.y;
  *out++ = car.ang_vel.z;
  *out++ = car.boost;
  *out++ = (car.flags & kCarFlagDemoed) != 0u ? 1.f : 0.f;
  *out++ = (car.flags & kCarFlagOnGround) != 0u ? 1.f : 0.f;
  const bool on_ground = (car.flags & kCarFlagOnGround) != 0u;
  *out++ = (on_ground || raw_can_flip(car)) ? 1.f : 0.f;
}

void rawflat_reference(const ObsSnapshot& s, int p, float out[81]) {
  float* dst = out;
  append_raw_ball(s.ball, dst);
  append_raw_car(s.cars[p], dst);
  append_raw_car(s.cars[1 - p], dst);
  for (int i = 0; i < 34; ++i) *dst++ = s.pads[i].cooldown;
}

void test_rawflat_exact() {
  const ObsSnapshot s = make_main_snapshot();
  ScalarBlockSection scalar{};
  scalar.output_id = 0;
  scalar.start = 0;
  scalar.scope = ObsScope::kPerPlayer;
  scalar.field_count = 47;
  fill_rawflat_fields(scalar.fields);
  PadTokenSection pad{};
  fill_rawflat_pad(pad);
  float out[2][81]{};
  ObsOutputView view{&out[0][0], 81, 81};
  ObsSectionList list{};
  list.scalar_blocks = &scalar;
  list.scalar_block_count = 1;
  list.pad_tokens = &pad;
  list.pad_token_count = 1;
  evaluate_obs_spec(list, s, &view, 1);
  float max_diff = 0.f;
  for (int p = 0; p < 2; ++p) {
    float ref[81]{};
    rawflat_reference(s, p, ref);
    for (int i = 0; i < 81; ++i) {
      const float d = std::fabs(out[p][i] - ref[i]);
      if (d > max_diff) max_diff = d;
    }
  }
  std::printf("rawflat_max_abs_diff=%.9g\n", max_diff);
  expect_true(max_diff == 0.f, "rawflat_exact");
}

}

int main() {
  test_all_property_sources();
  test_pad_property_contexts();
  test_prev_action_properties();
  test_flag_predicates();
  test_frames_world_mirror();
  test_frame_car_local();
  test_frame_yaw_local();
  test_frame_anchor();
  test_scalar_field_affine_masks();
  test_scalar_block_rows();
  test_host_scope_layout();
  test_entity_tokens();
  test_pad_tokens();
  test_field_flags_shared_and_tokens();
  test_qm_pad_order();
  test_action_history();
  test_action_history_reset();
  test_nexto_qkv();
  test_rawflat_exact();
  std::printf("failures=%d\n", g_failures);
  return g_failures == 0 ? 0 : 1;
}
