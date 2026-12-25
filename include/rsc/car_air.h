#pragma once

#include "rsc/car_state.h"

namespace rsc::car {

constexpr float kBoostMax = 100.f;
constexpr float kBoostUsedPerSecond = kBoostMax / 3.f;
constexpr float kBoostMinTime = 0.1f;
constexpr float kBoostAccelGround = 2975.f / 3.f;
constexpr float kBoostAccelAir = 3175.f / 3.f;
constexpr float kPowerslideRiseRate = 5.f;
constexpr float kPowerslideFallRate = 2.f;
constexpr float kThrottleAirAccel = 200.f / 3.f;
constexpr float kJumpAccel = 4375.f / 3.f;
constexpr float kJumpImmediateForce = 875.f / 3.f;
constexpr float kJumpMinTime = 0.025f;
constexpr float kJumpMaxTime = 0.2f;
constexpr float kJumpResetTimePad = 1.f / 40.f;
constexpr float kJumpPreMinAccelScale = 0.62f;
constexpr float kRealJumpFirstAccelScale = 0.335f;
constexpr float kRealJumpResetTime = 12.5f / 120.f;
constexpr float kRealFlipPitchlockEnd = 115.5f / 120.f;
constexpr float kRealFlipTorqueTime = 79.5f / 120.f;
constexpr float kRealFlipZDampStart = 18.5f / 120.f;
constexpr float kRealFlipZDampEnd = 26.5f / 120.f;
constexpr float kRealFlipCancelStart = 5.5f / 120.f;
constexpr float kDoubleJumpMaxDelay = 1.25f;
constexpr float kFlipZDamp = 0.35f;
constexpr float kFlipZDampStart = 0.15f;
constexpr float kFlipZDampEnd = 0.21f;
constexpr float kFlipTorqueTime = 0.65f;
constexpr float kFlipPitchlockExtraTime = 0.3f;
constexpr float kFlipInitialVelScale = 500.f;
constexpr float kFlipTorqueX = 260.f;
constexpr float kFlipTorqueY = 224.f;
constexpr float kFlipForwardMaxSpeedScale = 1.f;
constexpr float kFlipSideMaxSpeedScale = 1.9f;
constexpr float kFlipBackwardMaxSpeedScale = 2.5f;
constexpr float kFlipBackwardScaleX = 16.f / 15.f;
constexpr float kSupersonicStart = 2200.f;
constexpr float kSupersonicMaintain = kSupersonicStart - 100.f;
constexpr float kSupersonicMaintainMaxTime = 1.f;
constexpr float kTorqueScale =
    static_cast<float>(2.0 * 3.14159265358979323846 / (1 << 16) * 1000.0);
constexpr float kAutoFlipImpulse = 200.f;
constexpr float kAutoFlipTorque = 50.f;
constexpr float kAutoFlipTime = 0.4f;
constexpr float kAutoFlipNormalZ = 0.70710678118654752440f;
constexpr float kAutoFlipRollThreshold = 2.8f;
constexpr float kAirTorquePitch = 130.f;
constexpr float kAirTorqueYaw = 95.f;
constexpr float kAirTorqueRoll = 400.f;
constexpr float kAirDampingPitch = 30.f;
constexpr float kAirDampingYaw = 20.f;
constexpr float kAirDampingRoll = 50.f;

template <class Car>
RSC_HD inline void update_handbrake(Car& s, const Controls& c, float dt) {
  s.handbrake_val +=
      (c.handbrake ? kPowerslideRiseRate : -kPowerslideFallRate) * dt;
  s.handbrake_val = s.handbrake_val < 0.f
                        ? 0.f
                        : (s.handbrake_val > 1.f ? 1.f : s.handbrake_val);
}

template <class Car>
RSC_HD inline bool apply_flip_torque(const Car& s, const Controls& c,
                                     Vec3 inertia, bool can_cancel,
                                     Forces& f) {
  Vec3 rel = s.flip_rel_torque;
  if (is_zero(rel)) return true;
  float pitch_scale = 1.f;
  bool air_control = false;
  if (can_cancel && rel.y != 0.f && c.pitch != 0.f &&
      sgn(rel.y) == sgn(c.pitch)) {
    const float ap = abs_f(c.pitch);
    pitch_scale = 1.f - (ap < 1.f ? ap : 1.f);
    air_control = true;
  }
  rel.y *= pitch_scale;
  const Vec3 dodge = mul(rel, {kFlipTorqueX, kFlipTorqueY, 0.f});
  f.torque += world_inertia_apply(s.basis, inertia, apply(s.basis, dodge));
  return air_control;
}

RSC_HD inline float jump_reset_time(bool real_game) {
  return real_game ? kRealJumpResetTime : kJumpMinTime + kJumpResetTimePad;
}

RSC_HD inline float pitchlock_end(bool real_game) {
  return real_game ? kRealFlipPitchlockEnd
                   : kFlipTorqueTime + kFlipPitchlockExtraTime;
}

template <class Car>
RSC_HD inline void apply_air_control(const Car& s, const Controls& c,
                                     Vec3 inertia, bool real_game,
                                     Forces& f) {
  const Vec3 pitch_dir = -right(s);
  const Vec3 yaw_dir = up(s);
  const Vec3 roll_dir = -forward(s);
  float pitch_scale = 1.f;
  Vec3 torque;
  if (c.pitch != 0.f || c.yaw != 0.f || c.roll != 0.f) {
    if (s.is_flipping) {
      pitch_scale = 0.f;
    } else if (s.has_flipped && s.flip_time < pitchlock_end(real_game)) {
      pitch_scale = 0.f;
    }
    torque = (pitch_dir * c.pitch * pitch_scale * kAirTorquePitch) +
             (yaw_dir * c.yaw * kAirTorqueYaw) +
             (roll_dir * c.roll * kAirTorqueRoll);
  }
  const float damp_pitch = dot(pitch_dir, s.ang_vel) * kAirDampingPitch *
                           (1.f - abs_f(c.pitch * pitch_scale));
  const float damp_yaw =
      dot(yaw_dir, s.ang_vel) * kAirDampingYaw * (1.f - abs_f(c.yaw));
  const float damp_roll = dot(roll_dir, s.ang_vel) * kAirDampingRoll;
  const Vec3 damping =
      (yaw_dir * damp_yaw) + (pitch_dir * damp_pitch) + (roll_dir * damp_roll);
  f.torque +=
      world_inertia_apply(s.basis, inertia, torque - damping) * kTorqueScale;
}

RSC_HD inline float flip_torque_time(bool real_game) {
  return real_game ? kRealFlipTorqueTime : kFlipTorqueTime;
}

template <class Car>
RSC_HD inline bool damps_flip_rise(const Car& s, bool real_game) {
  const float start = real_game ? kRealFlipZDampStart : kFlipZDampStart;
  const float end = real_game ? kRealFlipZDampEnd : kFlipZDampEnd;
  return s.flip_time >= start && (s.vel.z < 0.f || s.flip_time < end) &&
         s.flip_time <= flip_torque_time(real_game);
}

template <class Car>
RSC_HD inline void update_air_torque(Car& s, const Controls& c, Vec3 inertia,
                                     bool update_control, bool real_game,
                                     Forces& f) {
  bool air_control = false;
  if (s.is_flipping) {
    s.is_flipping = s.has_flipped && s.flip_time < flip_torque_time(real_game);
  }
  if (s.is_flipping) {
    const bool can_cancel = !real_game || s.flip_time > kRealFlipCancelStart;
    air_control = apply_flip_torque(s, c, inertia, can_cancel, f) || real_game;
  } else {
    air_control = true;
  }
  air_control = air_control && !s.is_auto_flipping() && update_control;
  if (air_control) apply_air_control(s, c, inertia, real_game, f);
  const bool boost_only =
      real_game && s.boost > 0.f && (c.boost || s.is_boosting());
  if (c.throttle != 0.f && !boost_only) {
    f.force += forward(s) * c.throttle * kThrottleAirAccel * kUuToBt * kMass;
  }
}

template <class Car>
RSC_HD inline void update_jump(Car& s, const Controls& c, bool pressed,
                               float dt, bool real_game, Forces& f) {
  if (s.is_on_ground && !s.is_jumping) {
    if (!(s.has_jumped && s.jump_time < jump_reset_time(real_game))) {
      s.has_jumped = false;
      s.jump_time = 0.f;
    }
  }
  if (s.is_jumping) {
    s.is_jumping =
        s.jump_time < kJumpMinTime || (c.jump && s.jump_time < kJumpMaxTime);
  } else if (s.is_on_ground && pressed) {
    s.is_jumping = true;
    s.jump_time = 0.f;
    s.vel += up(s) * kJumpImmediateForce * kUuToBt * kMass * kInvMass;
  }
  if (s.is_jumping) {
    s.has_jumped = true;
    Vec3 total = up(s) * kJumpAccel;
    if (real_game) {
      if (s.jump_time == 0.f) total = total * kRealJumpFirstAccelScale;
    } else if (s.jump_time < kJumpMinTime) {
      total = total * kJumpPreMinAccelScale;
    }
    f.force += total * kUuToBt * kMass;
  }
  if (s.is_jumping || s.has_jumped) s.jump_time += dt;
}

RSC_HD inline Vec3 dodge_direction(const Controls& c) {
  Vec3 dir = {-c.pitch, c.yaw + c.roll, 0.f};
  if (abs_f(c.yaw + c.roll) < 0.1f && abs_f(c.pitch) < 0.1f) return {};
  const float l2 = length2(dir);
  return l2 >= FLT_EPSILON * FLT_EPSILON ? dir / std::sqrt(l2)
                                         : Vec3{1.f, 0.f, 0.f};
}

template <class Car>
RSC_HD inline void begin_flip(Car& s, const Controls& c, float fwd_speed_uu) {
  s.flip_time = 0.f;
  s.has_flipped = true;
  s.is_flipping = true;
  Vec3 dir = dodge_direction(c);
  s.flip_rel_torque = {-dir.y, dir.x, 0.f};
  if (abs_f(dir.x) < 0.1f) dir.x = 0.f;
  if (abs_f(dir.y) < 0.1f) dir.y = 0.f;
  if (length2(dir) < FLT_EPSILON * FLT_EPSILON) return;
  const bool backwards = abs_f(fwd_speed_uu) < 100.f
                             ? dir.x < 0.f
                             : (dir.x >= 0.f) != (fwd_speed_uu >= 0.f);
  const float ratio = abs_f(fwd_speed_uu) / kMaxSpeed;
  Vec3 initial = dir * kFlipInitialVelScale;
  const float max_x =
      backwards ? kFlipBackwardMaxSpeedScale : kFlipForwardMaxSpeedScale;
  initial.x *= ((max_x - 1.f) * ratio) + 1.f;
  initial.y *= ((kFlipSideMaxSpeedScale - 1.f) * ratio) + 1.f;
  if (backwards) initial.x *= kFlipBackwardScaleX;
  Vec3 fwd2d = forward(s);
  fwd2d.z = 0.f;
  fwd2d = normalized(fwd2d);
  const Vec3 right2d = {-fwd2d.y, fwd2d.x, 0.f};
  const Vec3 delta = initial.x * fwd2d + initial.y * right2d;
  s.vel += delta * kUuToBt * kMass * kInvMass;
}

template <class Car>
RSC_HD inline void update_double_jump_or_flip(Car& s, const Controls& c,
                                              const Config& cfg, bool pressed,
                                              float fwd_speed_uu, float dt) {
  if (s.is_on_ground) {
    s.set_double_jumped(false);
    s.has_flipped = false;
    s.air_time = 0.f;
    s.air_time_since_jump = 0.f;
    s.flip_time = 0.f;
  } else {
    s.air_time += dt;
    s.air_time_since_jump =
        (s.has_jumped && !s.is_jumping) ? s.air_time_since_jump + dt : 0.f;
    if (pressed && s.air_time_since_jump < kDoubleJumpMaxDelay) {
      const float input = abs_f(c.yaw) + abs_f(c.pitch) + abs_f(c.roll);
      const bool can_use =
          !s.has_double_jumped() && !s.has_flipped && !s.is_auto_flipping();
      if (can_use && input >= cfg.dodge_deadzone) {
        begin_flip(s, c, fwd_speed_uu);
      } else if (can_use) {
        s.vel += up(s) * kJumpImmediateForce * kUuToBt * kMass * kInvMass;
        s.set_double_jumped(true);
      }
    }
  }
  if (s.is_flipping) {
    s.flip_time += dt;
    if (damps_flip_rise(s, cfg.real_game)) {
      s.vel.z *= std::pow(1.f - kFlipZDamp, dt / (1.f / 120.f));
    }
  } else if (s.has_flipped) {
    s.flip_time += dt;
  }
}

template <class Car>
RSC_HD inline void update_boost(Car& s, const Controls& c, float dt,
                                bool ground_push, Forces& f) {
  if (s.boost > 0.f) {
    if (s.is_boosting()) {
      s.set_boosting(c.boost || s.boosting_time < kBoostMinTime);
    } else if (c.boost) {
      s.set_boosting(true);
    }
  } else {
    s.set_boosting(false);
  }
  s.boosting_time = s.is_boosting() ? s.boosting_time + dt : 0.f;
  if (s.is_boosting()) {
    const float used = s.boost - kBoostUsedPerSecond * dt;
    s.boost = used > 0.f ? used : 0.f;
    const float accel = ground_push ? kBoostAccelGround : kBoostAccelAir;
    f.force += forward(s) * (accel * kUuToBt) * kMass;
    s.time_since_boosted = 0.f;
  } else {
    s.time_since_boosted += dt;
  }
  s.boost = s.boost < kBoostMax ? s.boost : kBoostMax;
}

RSC_HD inline void integrate_pose(Vec3& pos, Mat3& basis, Vec3 vel,
                                  Vec3 ang_vel, float dt) {
  pos += vel * dt;
  const float angle2 = length2(ang_vel);
  float angle = angle2 > FLT_EPSILON ? std::sqrt(angle2) : 0.f;
  if (angle * dt > kAngularMotionThreshold) {
    angle = kAngularMotionThreshold / dt;
  }
  const Vec3 axis =
      angle < 0.001f ? ang_vel * (0.5f * dt - (dt * dt * dt) * 0.020833333333f *
                                                  angle * angle)
                     : ang_vel * (std::sin(0.5f * angle * dt) / angle);
  const Quat dorn = {axis.x, axis.y, axis.z, std::cos(angle * dt * 0.5f)};
  Quat q = quat_mul(dorn, quat_from_mat(basis));
  const float l2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
  if (l2 > FLT_EPSILON) {
    const float inv = 1.f / std::sqrt(l2);
    q = {q.x * inv, q.y * inv, q.z * inv, q.w * inv};
    basis = mat_from_quat(q);
  }
}

template <class Car>
RSC_HD inline void integrate_transform(Car& s, float dt) {
  integrate_pose(s.pos, s.basis, s.vel, s.ang_vel, dt);
}

template <class Car>
RSC_HD inline void update_supersonic(Car& s) {
  const float speed2 = length2(s.vel) * kBtToUu * kBtToUu;
  const float start = kSupersonicStart * kSupersonicStart;
  const float keep = kSupersonicMaintain * kSupersonicMaintain;
  const bool maintain =
      s.is_supersonic && s.supersonic_time < kSupersonicMaintainMaxTime;
  s.is_supersonic = maintain ? speed2 >= keep : speed2 >= start;
  s.supersonic_time = s.is_supersonic ? s.supersonic_time + 1.f / 120.f : 0.f;
}

template <class Car>
RSC_HD inline void finish_tick(Car& s) {
  update_supersonic(s);
  const float max_speed = kMaxSpeed * kUuToBt;
  if (length2(s.vel) > max_speed * max_speed) {
    s.vel = normalized(s.vel) * max_speed;
  }
  if (length2(s.ang_vel) > kMaxAngSpeed * kMaxAngSpeed) {
    s.ang_vel = normalized(s.ang_vel) * kMaxAngSpeed;
  }
}

}  // namespace rsc::car
