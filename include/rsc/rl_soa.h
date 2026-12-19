#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "rsc/env_step.h"
#include "rsc/hd.h"
#include "rsc/vec3.h"

namespace rsc::env::soa {

constexpr int32_t kArenaBytes = static_cast<int32_t>(sizeof(Arena1v1));
constexpr int32_t kArenaBallWord =
    static_cast<int32_t>(offsetof(Arena1v1, ball) / 4);
constexpr int32_t kArenaCarsWord =
    static_cast<int32_t>(offsetof(Arena1v1, cars) / 4);
constexpr int32_t kArenaPadsWord =
    static_cast<int32_t>(offsetof(Arena1v1, pads) / 4);
constexpr int32_t kArenaTickWord =
    static_cast<int32_t>(offsetof(Arena1v1, tick) / 4);
constexpr int32_t kArenaRngStateWord =
    static_cast<int32_t>(offsetof(Arena1v1, rng_state) / 4);
constexpr int32_t kArenaGoalWord =
    static_cast<int32_t>(offsetof(Arena1v1, goal) / 4);
constexpr int32_t kArenaTouchWord =
    static_cast<int32_t>(offsetof(Arena1v1, touch) / 4);
constexpr int32_t kArenaBumpWord =
    static_cast<int32_t>(offsetof(Arena1v1, bump) / 4);
constexpr int32_t kArenaDemoWord =
    static_cast<int32_t>(offsetof(Arena1v1, demo) / 4);
constexpr int32_t kArenaPickupWord =
    static_cast<int32_t>(offsetof(Arena1v1, pickup) / 4);

constexpr int32_t kBallPosWord =
    kArenaBallWord + static_cast<int32_t>(offsetof(ball::BallState, pos) / 4);
constexpr int32_t kBallVelWord =
    kArenaBallWord + static_cast<int32_t>(offsetof(ball::BallState, vel) / 4);
constexpr int32_t kBallAngVelWord =
    kArenaBallWord +
    static_cast<int32_t>(offsetof(ball::BallState, ang_vel) / 4);

constexpr int32_t kCarStrideWords =
    static_cast<int32_t>(sizeof(car::State) / 4);
constexpr int32_t kCarPosWord =
    static_cast<int32_t>(offsetof(car::State, pos) / 4);
constexpr int32_t kCarVelWord =
    static_cast<int32_t>(offsetof(car::State, vel) / 4);
constexpr int32_t kCarAngVelWord =
    static_cast<int32_t>(offsetof(car::State, ang_vel) / 4);
constexpr int32_t kCarBasisWord =
    static_cast<int32_t>(offsetof(car::State, basis) / 4);
constexpr int32_t kCarWorldNormalWord =
    static_cast<int32_t>(offsetof(car::State, world_normal) / 4);
constexpr int32_t kCarAutoFlipTimerWord =
    static_cast<int32_t>(offsetof(car::State, auto_flip_timer) / 4);
constexpr int32_t kCarFlipRelTorqueWord =
    static_cast<int32_t>(offsetof(car::State, flip_rel_torque) / 4);
constexpr int32_t kCarJumpTimeWord =
    static_cast<int32_t>(offsetof(car::State, jump_time) / 4);
constexpr int32_t kCarFlipTimeWord =
    static_cast<int32_t>(offsetof(car::State, flip_time) / 4);
constexpr int32_t kCarAirTimeWord =
    static_cast<int32_t>(offsetof(car::State, air_time) / 4);
constexpr int32_t kCarAirTimeSinceJumpWord =
    static_cast<int32_t>(offsetof(car::State, air_time_since_jump) / 4);
constexpr int32_t kCarBoostWord =
    static_cast<int32_t>(offsetof(car::State, boost) / 4);
constexpr int32_t kCarTimeSinceBoostedWord =
    static_cast<int32_t>(offsetof(car::State, time_since_boosted) / 4);
constexpr int32_t kCarBoostingTimeWord =
    static_cast<int32_t>(offsetof(car::State, boosting_time) / 4);
constexpr int32_t kCarSupersonicTimeWord =
    static_cast<int32_t>(offsetof(car::State, supersonic_time) / 4);
constexpr int32_t kCarHandbrakeValWord =
    static_cast<int32_t>(offsetof(car::State, handbrake_val) / 4);
constexpr int32_t kCarLastExtraTickWord =
    static_cast<int32_t>(offsetof(car::State, last_extra_tick) / 4);
constexpr int32_t kCarDemoRespawnTimerWord =
    static_cast<int32_t>(offsetof(car::State, demo_respawn_timer) / 4);
constexpr int32_t kCarContactIdWord =
    static_cast<int32_t>(offsetof(car::State, car_contact_id) / 4);
constexpr int32_t kCarContactIdLane =
    static_cast<int32_t>(offsetof(car::State, car_contact_id) % 4);
constexpr int32_t kCarContactCooldownWord =
    static_cast<int32_t>(offsetof(car::State, car_contact_cooldown) / 4);
constexpr int32_t kCarSteerWord =
    static_cast<int32_t>(offsetof(car::State, steer_angle) / 4);
constexpr int32_t kCarEngineForceWord =
    static_cast<int32_t>(offsetof(car::State, engine_force) / 4);
constexpr int32_t kCarBrakeWord =
    static_cast<int32_t>(offsetof(car::State, brake) / 4);
constexpr int32_t kCarWheelsWord =
    static_cast<int32_t>(offsetof(car::State, wheels) / 4);

constexpr int32_t kCarIsOnGroundWord =
    static_cast<int32_t>(offsetof(car::State, is_on_ground) / 4);
constexpr int32_t kCarIsOnGroundLane =
    static_cast<int32_t>(offsetof(car::State, is_on_ground) % 4);
constexpr int32_t kCarHasJumpedWord =
    static_cast<int32_t>(offsetof(car::State, has_jumped) / 4);
constexpr int32_t kCarHasJumpedLane =
    static_cast<int32_t>(offsetof(car::State, has_jumped) % 4);
constexpr int32_t kCarHasFlippedWord =
    static_cast<int32_t>(offsetof(car::State, has_flipped) / 4);
constexpr int32_t kCarHasFlippedLane =
    static_cast<int32_t>(offsetof(car::State, has_flipped) % 4);
constexpr int32_t kCarIsFlippingWord =
    static_cast<int32_t>(offsetof(car::State, is_flipping) / 4);
constexpr int32_t kCarIsFlippingLane =
    static_cast<int32_t>(offsetof(car::State, is_flipping) % 4);
constexpr int32_t kCarIsJumpingWord =
    static_cast<int32_t>(offsetof(car::State, is_jumping) / 4);
constexpr int32_t kCarIsJumpingLane =
    static_cast<int32_t>(offsetof(car::State, is_jumping) % 4);
constexpr int32_t kCarIsSupersonicWord =
    static_cast<int32_t>(offsetof(car::State, is_supersonic) / 4);
constexpr int32_t kCarIsSupersonicLane =
    static_cast<int32_t>(offsetof(car::State, is_supersonic) % 4);
constexpr int32_t kCarWorldContactWord =
    static_cast<int32_t>(offsetof(car::State, world_contact) / 4);
constexpr int32_t kCarWorldContactLane =
    static_cast<int32_t>(offsetof(car::State, world_contact) % 4);
constexpr int32_t kCarAuxFlagsWord =
    static_cast<int32_t>(offsetof(car::State, aux_flags) / 4);
constexpr int32_t kCarAuxFlagsLane =
    static_cast<int32_t>(offsetof(car::State, aux_flags) % 4);
constexpr int32_t kCarIsDemoedWord =
    static_cast<int32_t>(offsetof(car::State, is_demoed) / 4);
constexpr int32_t kCarIsDemoedLane =
    static_cast<int32_t>(offsetof(car::State, is_demoed) % 4);

constexpr int32_t kMatC0Word =
    static_cast<int32_t>(offsetof(car::Mat3, c0) / 4);
constexpr int32_t kMatC1Word =
    static_cast<int32_t>(offsetof(car::Mat3, c1) / 4);
constexpr int32_t kMatC2Word =
    static_cast<int32_t>(offsetof(car::Mat3, c2) / 4);

constexpr int32_t kWheelStrideWords =
    static_cast<int32_t>(sizeof(car::Wheel) / 4);
constexpr int32_t kWheelLatFrictionWord =
    static_cast<int32_t>(offsetof(car::Wheel, lat_friction) / 4);
constexpr int32_t kWheelLongFrictionWord =
    static_cast<int32_t>(offsetof(car::Wheel, long_friction) / 4);
constexpr int32_t kWheelExtraPushbackWord =
    static_cast<int32_t>(offsetof(car::Wheel, extra_pushback) / 4);

constexpr int32_t kPadCooldownWord =
    kArenaPadsWord +
    static_cast<int32_t>(offsetof(pads::PadState, cooldown) / 4);
constexpr int32_t kPadPrevLockedWord =
    kArenaPadsWord +
    static_cast<int32_t>(offsetof(pads::PadState, prev_locked) / 4);

constexpr int32_t kRlPrevBoostWord = 0;
constexpr int32_t kRlPrevFlipWord = kRlPrevBoostWord + 2;
constexpr int32_t kRlStepsSinceTouchWord = kRlPrevFlipWord + 2;
constexpr int32_t kRlEpisodeStepsWord = kRlStepsSinceTouchWord + 1;
constexpr int32_t kRlRngStateWord = kRlEpisodeStepsWord + 1;
constexpr int32_t kRlEpisodeCountWord = kRlRngStateWord + 1;
constexpr int32_t kRlPrevActionWord = kRlEpisodeCountWord + 1;
constexpr int32_t kRlPrevActionLags = 4;
constexpr int32_t kRlPrevActionWidth = 8;
constexpr int32_t kRlGeneralHistoryWord =
    kRlPrevActionWord + 2 * kRlPrevActionLags * kRlPrevActionWidth;
constexpr int32_t kRlGeneralHistoryWidth = 16;
constexpr int32_t kRlStateWords =
    kRlGeneralHistoryWord + 2 * kRlGeneralHistoryWidth;

static_assert(sizeof(uint32_t) == 4);
static_assert(sizeof(float) == 4);
static_assert(sizeof(bool) == 1);
static_assert(sizeof(uint8_t) == 1);
static_assert(alignof(uint32_t) == 4);
static_assert(alignof(float) == 4);
static_assert(sizeof(Vec3) == 12);
static_assert(alignof(Vec3) == 4);
static_assert(sizeof(ball::BallState) == 36);
static_assert(alignof(ball::BallState) == 4);
static_assert(sizeof(car::Mat3) == 36);
static_assert(alignof(car::Mat3) == 4);
static_assert(sizeof(car::Wheel) == 12);
static_assert(alignof(car::Wheel) == 4);
static_assert(sizeof(car::State) == kCarStrideWords * 4);
static_assert(alignof(car::State) == 4);
static_assert(sizeof(Arena1v1) == kArenaBytes);
static_assert(alignof(Arena1v1) == 4);
static_assert(kArena1v1Words == static_cast<int32_t>(sizeof(Arena1v1) / 4));
static_assert(sizeof(pads::PadState) % 4 == 0);
static_assert(offsetof(pads::PadState, prev_locked) % 4 == 0);
static_assert(kRlStateWords <= 128);
static_assert(kRlPrevBoostWord == 0);
static_assert(kRlPrevActionWord == 8);
static_assert(kRlGeneralHistoryWord == 72);
static_assert(kRlStateWords == 104);

RSC_HD inline constexpr uint32_t word_byte(uint32_t word, int32_t lane) {
  return (word >> (static_cast<uint32_t>(lane & 3) * 8u)) & 0xFFu;
}

RSC_HD inline constexpr uint32_t put_word_byte(uint32_t word, int32_t lane,
                                               uint32_t value) {
  const uint32_t shift = static_cast<uint32_t>(lane & 3) * 8u;
  const uint32_t mask = 0xFFu << shift;
  return (word & ~mask) | ((value & 0xFFu) << shift);
}

RSC_HD inline uint32_t float_bits(float v) {
#if defined(__CUDA_ARCH__)
  return __float_as_uint(v);
#else
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  return u;
#endif
}

RSC_HD inline float bits_float(uint32_t u) {
#if defined(__CUDA_ARCH__)
  return __uint_as_float(u);
#else
  float v = 0.f;
  std::memcpy(&v, &u, sizeof(v));
  return v;
#endif
}

}

namespace rsc::env {

struct RlStateSoa {
  uint32_t* words = nullptr;
  int32_t capacity = 0;
};

struct SoaWordView {
  uint32_t* words = nullptr;
  int32_t capacity = 0;
  int32_t index = 0;

  RSC_HD uint32_t get_word(int32_t w) const {
    return words[w * capacity + index];
  }

  RSC_HD void set_word(int32_t w, uint32_t v) {
    words[w * capacity + index] = v;
  }

  RSC_HD float get_f32(int32_t w) const { return soa::bits_float(get_word(w)); }

  RSC_HD void set_f32(int32_t w, float v) { set_word(w, soa::float_bits(v)); }

  RSC_HD int32_t get_i32(int32_t w) const {
    return static_cast<int32_t>(get_word(w));
  }

  RSC_HD void set_i32(int32_t w, int32_t v) {
    set_word(w, static_cast<uint32_t>(v));
  }

  RSC_HD uint32_t get_u8(int32_t w, int32_t lane) const {
    return soa::word_byte(get_word(w), lane);
  }

  RSC_HD void set_u8(int32_t w, int32_t lane, uint32_t v) {
    set_word(w, soa::put_word_byte(get_word(w), lane, v));
  }

  RSC_HD bool get_bool(int32_t w, int32_t lane) const {
    return get_u8(w, lane) != 0;
  }

  RSC_HD void set_bool(int32_t w, int32_t lane, bool v) {
    set_u8(w, lane, v ? 1u : 0u);
  }

  RSC_HD Vec3 get_vec3(int32_t w) const {
    return {get_f32(w), get_f32(w + 1), get_f32(w + 2)};
  }

  RSC_HD void set_vec3(int32_t w, Vec3 v) {
    set_f32(w, v.x);
    set_f32(w + 1, v.y);
    set_f32(w + 2, v.z);
  }

  RSC_HD car::Mat3 get_mat3(int32_t w) const {
    return {get_vec3(w + soa::kMatC0Word), get_vec3(w + soa::kMatC1Word),
            get_vec3(w + soa::kMatC2Word)};
  }

  RSC_HD void set_mat3(int32_t w, const car::Mat3& m) {
    set_vec3(w + soa::kMatC0Word, m.c0);
    set_vec3(w + soa::kMatC1Word, m.c1);
    set_vec3(w + soa::kMatC2Word, m.c2);
  }
};

struct Arena1v1SoaView : SoaWordView {
  RSC_HD int32_t car_base(int32_t car) const {
    return soa::kArenaCarsWord + car * soa::kCarStrideWords;
  }

  RSC_HD Vec3 ball_pos() const { return get_vec3(soa::kBallPosWord); }

  RSC_HD void set_ball_pos(Vec3 v) { set_vec3(soa::kBallPosWord, v); }

  RSC_HD Vec3 ball_vel() const { return get_vec3(soa::kBallVelWord); }

  RSC_HD void set_ball_vel(Vec3 v) { set_vec3(soa::kBallVelWord, v); }

  RSC_HD Vec3 ball_ang_vel() const { return get_vec3(soa::kBallAngVelWord); }

  RSC_HD void set_ball_ang_vel(Vec3 v) { set_vec3(soa::kBallAngVelWord, v); }

  RSC_HD ball::BallState ball_state() const {
    return ball::BallState{ball_pos(), ball_vel(), ball_ang_vel()};
  }

  RSC_HD void set_ball_state(const ball::BallState& b) {
    set_ball_pos(b.pos);
    set_ball_vel(b.vel);
    set_ball_ang_vel(b.ang_vel);
  }

  RSC_HD Vec3 car_pos(int32_t car) const {
    return get_vec3(car_base(car) + soa::kCarPosWord);
  }

  RSC_HD void set_car_pos(int32_t car, Vec3 v) {
    set_vec3(car_base(car) + soa::kCarPosWord, v);
  }

  RSC_HD Vec3 car_vel(int32_t car) const {
    return get_vec3(car_base(car) + soa::kCarVelWord);
  }

  RSC_HD void set_car_vel(int32_t car, Vec3 v) {
    set_vec3(car_base(car) + soa::kCarVelWord, v);
  }

  RSC_HD Vec3 car_ang_vel(int32_t car) const {
    return get_vec3(car_base(car) + soa::kCarAngVelWord);
  }

  RSC_HD void set_car_ang_vel(int32_t car, Vec3 v) {
    set_vec3(car_base(car) + soa::kCarAngVelWord, v);
  }

  RSC_HD car::Mat3 car_basis(int32_t car) const {
    return get_mat3(car_base(car) + soa::kCarBasisWord);
  }

  RSC_HD void set_car_basis(int32_t car, const car::Mat3& m) {
    set_mat3(car_base(car) + soa::kCarBasisWord, m);
  }

  RSC_HD Vec3 car_world_normal(int32_t car) const {
    return get_vec3(car_base(car) + soa::kCarWorldNormalWord);
  }

  RSC_HD void set_car_world_normal(int32_t car, Vec3 v) {
    set_vec3(car_base(car) + soa::kCarWorldNormalWord, v);
  }

  RSC_HD Vec3 car_flip_rel_torque(int32_t car) const {
    return get_vec3(car_base(car) + soa::kCarFlipRelTorqueWord);
  }

  RSC_HD void set_car_flip_rel_torque(int32_t car, Vec3 v) {
    set_vec3(car_base(car) + soa::kCarFlipRelTorqueWord, v);
  }

  RSC_HD float car_boost(int32_t car) const {
    return get_f32(car_base(car) + soa::kCarBoostWord);
  }

  RSC_HD void set_car_boost(int32_t car, float v) {
    set_f32(car_base(car) + soa::kCarBoostWord, v);
  }

  RSC_HD float car_demo_respawn_timer(int32_t car) const {
    return get_f32(car_base(car) + soa::kCarDemoRespawnTimerWord);
  }

  RSC_HD void set_car_demo_respawn_timer(int32_t car, float v) {
    set_f32(car_base(car) + soa::kCarDemoRespawnTimerWord, v);
  }

  RSC_HD float car_air_time(int32_t car) const {
    return get_f32(car_base(car) + soa::kCarAirTimeWord);
  }

  RSC_HD void set_car_air_time(int32_t car, float v) {
    set_f32(car_base(car) + soa::kCarAirTimeWord, v);
  }

  RSC_HD float car_air_time_since_jump(int32_t car) const {
    return get_f32(car_base(car) + soa::kCarAirTimeSinceJumpWord);
  }

  RSC_HD void set_car_air_time_since_jump(int32_t car, float v) {
    set_f32(car_base(car) + soa::kCarAirTimeSinceJumpWord, v);
  }

  RSC_HD float car_jump_time(int32_t car) const {
    return get_f32(car_base(car) + soa::kCarJumpTimeWord);
  }

  RSC_HD void set_car_jump_time(int32_t car, float v) {
    set_f32(car_base(car) + soa::kCarJumpTimeWord, v);
  }

  RSC_HD float car_flip_time(int32_t car) const {
    return get_f32(car_base(car) + soa::kCarFlipTimeWord);
  }

  RSC_HD void set_car_flip_time(int32_t car, float v) {
    set_f32(car_base(car) + soa::kCarFlipTimeWord, v);
  }

  RSC_HD float car_boosting_time(int32_t car) const {
    return get_f32(car_base(car) + soa::kCarBoostingTimeWord);
  }

  RSC_HD void set_car_boosting_time(int32_t car, float v) {
    set_f32(car_base(car) + soa::kCarBoostingTimeWord, v);
  }

  RSC_HD float car_time_since_boosted(int32_t car) const {
    return get_f32(car_base(car) + soa::kCarTimeSinceBoostedWord);
  }

  RSC_HD void set_car_time_since_boosted(int32_t car, float v) {
    set_f32(car_base(car) + soa::kCarTimeSinceBoostedWord, v);
  }

  RSC_HD float car_handbrake_val(int32_t car) const {
    return get_f32(car_base(car) + soa::kCarHandbrakeValWord);
  }

  RSC_HD void set_car_handbrake_val(int32_t car, float v) {
    set_f32(car_base(car) + soa::kCarHandbrakeValWord, v);
  }

  RSC_HD float car_auto_flip_timer(int32_t car) const {
    return get_f32(car_base(car) + soa::kCarAutoFlipTimerWord);
  }

  RSC_HD void set_car_auto_flip_timer(int32_t car, float v) {
    set_f32(car_base(car) + soa::kCarAutoFlipTimerWord, v);
  }

  RSC_HD uint8_t car_aux_flags(int32_t car) const {
    return static_cast<uint8_t>(
        get_u8(car_base(car) + soa::kCarAuxFlagsWord, soa::kCarAuxFlagsLane));
  }

  RSC_HD void set_car_aux_flags(int32_t car, uint8_t v) {
    set_u8(car_base(car) + soa::kCarAuxFlagsWord, soa::kCarAuxFlagsLane, v);
  }

  RSC_HD float car_auto_flip_torque_scale(int32_t car) const {
    const uint8_t f = car_aux_flags(car);
    if ((f & car::kCarAuxAutoFlipPos) != 0u) return 1.f;
    if ((f & car::kCarAuxAutoFlipNeg) != 0u) return -1.f;
    return 0.f;
  }

  RSC_HD void set_car_auto_flip_torque_scale(int32_t car, float v) {
    const uint8_t base =
        static_cast<uint8_t>(car_aux_flags(car) & ~car::kCarAuxAutoFlipMask);
    const uint8_t next =
        v > 0.f ? static_cast<uint8_t>(base | car::kCarAuxAutoFlipPos)
                : (v < 0.f ? static_cast<uint8_t>(base | car::kCarAuxAutoFlipNeg)
                           : base);
    set_car_aux_flags(car, next);
  }

  RSC_HD float car_supersonic_time(int32_t car) const {
    return get_f32(car_base(car) + soa::kCarSupersonicTimeWord);
  }

  RSC_HD void set_car_supersonic_time(int32_t car, float v) {
    set_f32(car_base(car) + soa::kCarSupersonicTimeWord, v);
  }

  RSC_HD uint32_t car_last_extra_tick(int32_t car) const {
    return get_word(car_base(car) + soa::kCarLastExtraTickWord);
  }

  RSC_HD void set_car_last_extra_tick(int32_t car, uint32_t v) {
    set_word(car_base(car) + soa::kCarLastExtraTickWord, v);
  }

  RSC_HD int8_t car_car_contact_id(int32_t car) const {
    return static_cast<int8_t>(
        get_u8(car_base(car) + soa::kCarContactIdWord, soa::kCarContactIdLane));
  }

  RSC_HD void set_car_car_contact_id(int32_t car, int8_t v) {
    set_u8(car_base(car) + soa::kCarContactIdWord, soa::kCarContactIdLane,
           static_cast<uint8_t>(v));
  }

  RSC_HD float car_car_contact_cooldown(int32_t car) const {
    return get_f32(car_base(car) + soa::kCarContactCooldownWord);
  }

  RSC_HD void set_car_car_contact_cooldown(int32_t car, float v) {
    set_f32(car_base(car) + soa::kCarContactCooldownWord, v);
  }

  RSC_HD car::Wheel car_wheel(int32_t car, int32_t wheel) const {
    const int32_t w =
        car_base(car) + soa::kCarWheelsWord + wheel * soa::kWheelStrideWords;
    return {get_f32(w + soa::kWheelLatFrictionWord),
            get_f32(w + soa::kWheelLongFrictionWord),
            get_f32(w + soa::kWheelExtraPushbackWord)};
  }

  RSC_HD void set_car_wheel(int32_t car, int32_t wheel, const car::Wheel& s) {
    const int32_t w =
        car_base(car) + soa::kCarWheelsWord + wheel * soa::kWheelStrideWords;
    set_f32(w + soa::kWheelLatFrictionWord, s.lat_friction);
    set_f32(w + soa::kWheelLongFrictionWord, s.long_friction);
    set_f32(w + soa::kWheelExtraPushbackWord, s.extra_pushback);
  }

  RSC_HD bool car_is_on_ground(int32_t car) const {
    return get_bool(car_base(car) + soa::kCarIsOnGroundWord,
                    soa::kCarIsOnGroundLane);
  }

  RSC_HD void set_car_is_on_ground(int32_t car, bool v) {
    set_bool(car_base(car) + soa::kCarIsOnGroundWord, soa::kCarIsOnGroundLane,
             v);
  }

  RSC_HD bool car_has_jumped(int32_t car) const {
    return get_bool(car_base(car) + soa::kCarHasJumpedWord,
                    soa::kCarHasJumpedLane);
  }

  RSC_HD void set_car_has_jumped(int32_t car, bool v) {
    set_bool(car_base(car) + soa::kCarHasJumpedWord, soa::kCarHasJumpedLane, v);
  }

  RSC_HD bool car_has_double_jumped(int32_t car) const {
    return (car_aux_flags(car) & car::kCarAuxDoubleJumped) != 0u;
  }

  RSC_HD void set_car_has_double_jumped(int32_t car, bool v) {
    const uint8_t f = car_aux_flags(car);
    set_car_aux_flags(
        car, v ? static_cast<uint8_t>(f | car::kCarAuxDoubleJumped)
               : static_cast<uint8_t>(f & ~car::kCarAuxDoubleJumped));
  }

  RSC_HD bool car_has_flipped(int32_t car) const {
    return get_bool(car_base(car) + soa::kCarHasFlippedWord,
                    soa::kCarHasFlippedLane);
  }

  RSC_HD void set_car_has_flipped(int32_t car, bool v) {
    set_bool(car_base(car) + soa::kCarHasFlippedWord, soa::kCarHasFlippedLane,
             v);
  }

  RSC_HD bool car_is_flipping(int32_t car) const {
    return get_bool(car_base(car) + soa::kCarIsFlippingWord,
                    soa::kCarIsFlippingLane);
  }

  RSC_HD void set_car_is_flipping(int32_t car, bool v) {
    set_bool(car_base(car) + soa::kCarIsFlippingWord, soa::kCarIsFlippingLane,
             v);
  }

  RSC_HD bool car_is_jumping(int32_t car) const {
    return get_bool(car_base(car) + soa::kCarIsJumpingWord,
                    soa::kCarIsJumpingLane);
  }

  RSC_HD void set_car_is_jumping(int32_t car, bool v) {
    set_bool(car_base(car) + soa::kCarIsJumpingWord, soa::kCarIsJumpingLane, v);
  }

  RSC_HD bool car_is_boosting(int32_t car) const {
    return (car_aux_flags(car) & car::kCarAuxBoosting) != 0u;
  }

  RSC_HD void set_car_is_boosting(int32_t car, bool v) {
    const uint8_t f = car_aux_flags(car);
    set_car_aux_flags(car, v ? static_cast<uint8_t>(f | car::kCarAuxBoosting)
                             : static_cast<uint8_t>(f & ~car::kCarAuxBoosting));
  }

  RSC_HD bool car_is_supersonic(int32_t car) const {
    return get_bool(car_base(car) + soa::kCarIsSupersonicWord,
                    soa::kCarIsSupersonicLane);
  }

  RSC_HD void set_car_is_supersonic(int32_t car, bool v) {
    set_bool(car_base(car) + soa::kCarIsSupersonicWord,
             soa::kCarIsSupersonicLane, v);
  }

  RSC_HD bool car_is_auto_flipping(int32_t car) const {
    return (car_aux_flags(car) & car::kCarAuxAutoFlipMask) != 0u;
  }

  RSC_HD void set_car_is_auto_flipping(int32_t car, bool v) {
    if (!v) {
      set_car_aux_flags(
          car, static_cast<uint8_t>(car_aux_flags(car) &
                                    ~car::kCarAuxAutoFlipMask));
    } else if (!car_is_auto_flipping(car)) {
      set_car_aux_flags(
          car, static_cast<uint8_t>(car_aux_flags(car) |
                                    car::kCarAuxAutoFlipPos));
    }
  }

  RSC_HD bool car_world_contact(int32_t car) const {
    return get_bool(car_base(car) + soa::kCarWorldContactWord,
                    soa::kCarWorldContactLane);
  }

  RSC_HD void set_car_world_contact(int32_t car, bool v) {
    set_bool(car_base(car) + soa::kCarWorldContactWord,
             soa::kCarWorldContactLane, v);
  }

  RSC_HD bool car_last_jump(int32_t car) const {
    return (car_aux_flags(car) & car::kCarAuxLastJump) != 0u;
  }

  RSC_HD void set_car_last_jump(int32_t car, bool v) {
    const uint8_t f = car_aux_flags(car);
    set_car_aux_flags(car, v ? static_cast<uint8_t>(f | car::kCarAuxLastJump)
                             : static_cast<uint8_t>(f & ~car::kCarAuxLastJump));
  }

  RSC_HD bool car_is_demoed(int32_t car) const {
    return get_bool(car_base(car) + soa::kCarIsDemoedWord,
                    soa::kCarIsDemoedLane);
  }

  RSC_HD void set_car_is_demoed(int32_t car, bool v) {
    set_bool(car_base(car) + soa::kCarIsDemoedWord, soa::kCarIsDemoedLane, v);
  }

  RSC_HD int32_t car_flags(int32_t car) const {
    int32_t f = 0;
    if (car_is_on_ground(car)) f |= kFlagOnGround;
    if (car_has_jumped(car)) f |= kFlagHasJumped;
    if (car_has_double_jumped(car)) f |= kFlagHasDoubleJumped;
    if (car_has_flipped(car)) f |= kFlagHasFlipped;
    if (car_is_flipping(car)) f |= kFlagIsFlipping;
    if (car_is_jumping(car)) f |= kFlagIsJumping;
    if (car_is_supersonic(car)) f |= kFlagIsSupersonic;
    if (car_is_demoed(car)) f |= kFlagIsDemoed;
    if (car_world_contact(car)) f |= kFlagWorldContact;
    return f;
  }

  RSC_HD void set_car_flags(int32_t car, int32_t f) {
    set_car_is_on_ground(car, (f & kFlagOnGround) != 0);
    set_car_has_jumped(car, (f & kFlagHasJumped) != 0);
    set_car_has_double_jumped(car, (f & kFlagHasDoubleJumped) != 0);
    set_car_has_flipped(car, (f & kFlagHasFlipped) != 0);
    set_car_is_flipping(car, (f & kFlagIsFlipping) != 0);
    set_car_is_jumping(car, (f & kFlagIsJumping) != 0);
    set_car_is_supersonic(car, (f & kFlagIsSupersonic) != 0);
    set_car_is_demoed(car, (f & kFlagIsDemoed) != 0);
    set_car_world_contact(car, (f & kFlagWorldContact) != 0);
  }

  RSC_HD car::State car_state(int32_t car) const {
    car::State out{};
    uint32_t* dst = reinterpret_cast<uint32_t*>(&out);
    const int32_t base = car_base(car);
    for (int32_t w = 0; w < soa::kCarStrideWords; ++w) {
      dst[w] = get_word(base + w);
    }
    return out;
  }

  RSC_HD void set_car_state(int32_t car, const car::State& s) {
    const uint32_t* src = reinterpret_cast<const uint32_t*>(&s);
    const int32_t base = car_base(car);
    for (int32_t w = 0; w < soa::kCarStrideWords; ++w) {
      set_word(base + w, src[w]);
    }
  }

  RSC_HD float pad_cooldown(int32_t pad) const {
    return get_f32(soa::kPadCooldownWord + pad);
  }

  RSC_HD void set_pad_cooldown(int32_t pad, float v) {
    set_f32(soa::kPadCooldownWord + pad, v);
  }

  RSC_HD uint32_t pad_prev_locked(int32_t pad) const {
    return get_u8(soa::kPadPrevLockedWord + (pad >> 2), pad & 3);
  }

  RSC_HD void set_pad_prev_locked(int32_t pad, uint32_t v) {
    set_u8(soa::kPadPrevLockedWord + (pad >> 2), pad & 3, v);
  }

  RSC_HD uint32_t tick() const { return get_word(soa::kArenaTickWord); }

  RSC_HD void set_tick(uint32_t v) { set_word(soa::kArenaTickWord, v); }

  RSC_HD uint32_t rng_state() const {
    return get_word(soa::kArenaRngStateWord);
  }

  RSC_HD void set_rng_state(uint32_t v) {
    set_word(soa::kArenaRngStateWord, v);
  }

  RSC_HD int32_t goal() const { return get_i32(soa::kArenaGoalWord); }

  RSC_HD void set_goal(int32_t v) { set_i32(soa::kArenaGoalWord, v); }

  RSC_HD int32_t touch(int32_t car) const {
    return get_i32(soa::kArenaTouchWord + car);
  }

  RSC_HD void set_touch(int32_t car, int32_t v) {
    set_i32(soa::kArenaTouchWord + car, v);
  }

  RSC_HD int32_t bump(int32_t car) const {
    return get_i32(soa::kArenaBumpWord + car);
  }

  RSC_HD void set_bump(int32_t car, int32_t v) {
    set_i32(soa::kArenaBumpWord + car, v);
  }

  RSC_HD int32_t demo(int32_t car) const {
    return get_i32(soa::kArenaDemoWord + car);
  }

  RSC_HD void set_demo(int32_t car, int32_t v) {
    set_i32(soa::kArenaDemoWord + car, v);
  }

  RSC_HD int32_t pickup(int32_t car) const {
    return get_i32(soa::kArenaPickupWord + car);
  }

  RSC_HD void set_pickup(int32_t car, int32_t v) {
    set_i32(soa::kArenaPickupWord + car, v);
  }
};

struct RlStateSoaView : SoaWordView {
  RSC_HD void clear() {
    for (int32_t w = 0; w < soa::kRlStateWords; ++w) set_word(w, 0u);
  }

  RSC_HD float prev_boost(int32_t player) const {
    return get_f32(soa::kRlPrevBoostWord + player);
  }

  RSC_HD void set_prev_boost(int32_t player, float v) {
    set_f32(soa::kRlPrevBoostWord + player, v);
  }

  RSC_HD bool prev_flip(int32_t player) const {
    return get_bool(soa::kRlPrevFlipWord + player, 0);
  }

  RSC_HD void set_prev_flip(int32_t player, bool v) {
    set_bool(soa::kRlPrevFlipWord + player, 0, v);
  }

  RSC_HD int32_t steps_since_touch() const {
    return get_i32(soa::kRlStepsSinceTouchWord);
  }

  RSC_HD void set_steps_since_touch(int32_t v) {
    set_i32(soa::kRlStepsSinceTouchWord, v);
  }

  RSC_HD int32_t episode_steps() const {
    return get_i32(soa::kRlEpisodeStepsWord);
  }

  RSC_HD void set_episode_steps(int32_t v) {
    set_i32(soa::kRlEpisodeStepsWord, v);
  }

  RSC_HD uint32_t rng_state() const { return get_word(soa::kRlRngStateWord); }

  RSC_HD void set_rng_state(uint32_t v) { set_word(soa::kRlRngStateWord, v); }

  RSC_HD uint32_t episode_count() const {
    return get_word(soa::kRlEpisodeCountWord);
  }

  RSC_HD void set_episode_count(uint32_t v) {
    set_word(soa::kRlEpisodeCountWord, v);
  }

  RSC_HD float prev_action(int32_t player, int32_t lag,
                           int32_t component) const {
    return get_f32(soa::kRlPrevActionWord +
                   (player * soa::kRlPrevActionLags + lag) *
                       soa::kRlPrevActionWidth +
                   component);
  }

  RSC_HD void set_prev_action(int32_t player, int32_t lag, int32_t component,
                              float v) {
    set_f32(
        soa::kRlPrevActionWord +
            (player * soa::kRlPrevActionLags + lag) * soa::kRlPrevActionWidth +
            component,
        v);
  }

  RSC_HD float general_history(int32_t player, int32_t k) const {
    return get_f32(soa::kRlGeneralHistoryWord +
                   player * soa::kRlGeneralHistoryWidth + k);
  }

  RSC_HD void set_general_history(int32_t player, int32_t k, float v) {
    set_f32(
        soa::kRlGeneralHistoryWord + player * soa::kRlGeneralHistoryWidth + k,
        v);
  }

  RSC_HD car::Controls prev_action_controls(int32_t player, int32_t lag) const {
    car::Controls c;
    c.throttle = prev_action(player, lag, 0);
    c.steer = prev_action(player, lag, 1);
    c.pitch = prev_action(player, lag, 2);
    c.yaw = prev_action(player, lag, 3);
    c.roll = prev_action(player, lag, 4);
    c.jump = prev_action(player, lag, 5) > 0.5f;
    c.boost = prev_action(player, lag, 6) > 0.5f;
    c.handbrake = prev_action(player, lag, 7) > 0.5f;
    return c;
  }

  RSC_HD void set_prev_action_controls(int32_t player, int32_t lag,
                                       const car::Controls& c) {
    set_prev_action(player, lag, 0, c.throttle);
    set_prev_action(player, lag, 1, c.steer);
    set_prev_action(player, lag, 2, c.pitch);
    set_prev_action(player, lag, 3, c.yaw);
    set_prev_action(player, lag, 4, c.roll);
    set_prev_action(player, lag, 5, c.jump ? 1.f : 0.f);
    set_prev_action(player, lag, 6, c.boost ? 1.f : 0.f);
    set_prev_action(player, lag, 7, c.handbrake ? 1.f : 0.f);
  }
};

RSC_HD inline Arena1v1SoaView arena1v1_view(const Arena1v1Soa& soa, int32_t i) {
  Arena1v1SoaView v;
  v.words = soa.words;
  v.capacity = soa.capacity;
  v.index = i;
  return v;
}

RSC_HD inline RlStateSoaView rl_state_view(const RlStateSoa& soa, int32_t i) {
  RlStateSoaView v;
  v.words = soa.words;
  v.capacity = soa.capacity;
  v.index = i;
  return v;
}

}
