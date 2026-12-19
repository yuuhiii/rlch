#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "rsc/rl_soa.h"

using namespace rsc;
using namespace rsc::env;

namespace {

constexpr int32_t kCap = 4;
constexpr int32_t kGuardWords = 16;
constexpr uint32_t kGuard = 0xA5A5A5A5u;

int g_checks = 0;
int g_failures = 0;

void expect(bool ok, const char* what) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    if (g_failures <= 40) std::printf("FAIL: %s\n", what);
  }
}

uint32_t next_u32(uint32_t& rng) { return xorshift32(rng); }

bool same_f(float a, float b) {
  return soa::float_bits(a) == soa::float_bits(b);
}

bool same_v(Vec3 a, Vec3 b) {
  return same_f(a.x, b.x) && same_f(a.y, b.y) && same_f(a.z, b.z);
}

bool same_m(const car::Mat3& a, const car::Mat3& b) {
  return same_v(a.c0, b.c0) && same_v(a.c1, b.c1) && same_v(a.c2, b.c2);
}

bool same_wheel(const car::Wheel& a, const car::Wheel& b) {
  return same_f(a.lat_friction, b.lat_friction) &&
         same_f(a.long_friction, b.long_friction) &&
         same_f(a.extra_pushback, b.extra_pushback);
}

bool same_car_state(const car::State& a, const car::State& b) {
  const uint32_t* aw = reinterpret_cast<const uint32_t*>(&a);
  const uint32_t* bw = reinterpret_cast<const uint32_t*>(&b);
  for (int32_t w = 0; w < soa::kCarStrideWords; ++w) {
    if (aw[w] != bw[w]) return false;
  }
  return true;
}

float random_f32(uint32_t& rng) {
  const uint32_t raw = next_u32(rng);
  const uint32_t exp = ((raw >> 23) % 254u) + 1u;
  return soa::bits_float((raw & 0x807FFFFFu) | (exp << 23));
}

Vec3 random_vec(uint32_t& rng) {
  return {random_f32(rng), random_f32(rng), random_f32(rng)};
}

car::Mat3 random_mat(uint32_t& rng) {
  return {random_vec(rng), random_vec(rng), random_vec(rng)};
}

car::Wheel random_wheel(uint32_t& rng) {
  return {random_f32(rng), random_f32(rng), random_f32(rng)};
}

void fill_raw(Arena1v1Raw& raw, uint32_t& rng) {
  for (int32_t w = 0; w < kArena1v1Words; ++w) {
    raw.words[w] = next_u32(rng);
  }
  Arena1v1& a = raw_arena(raw);
  for (int32_t k = 0; k < 2; ++k) {
    car::State& c = a.cars[k];
    c.is_on_ground = (next_u32(rng) & 1u) != 0;
    c.has_jumped = (next_u32(rng) & 1u) != 0;
    c.has_flipped = (next_u32(rng) & 1u) != 0;
    c.is_flipping = (next_u32(rng) & 1u) != 0;
    c.is_jumping = (next_u32(rng) & 1u) != 0;
    c.is_supersonic = (next_u32(rng) & 1u) != 0;
    c.world_contact = (next_u32(rng) & 1u) != 0;
    c.aux_flags = 0u;
    c.set_double_jumped((next_u32(rng) & 1u) != 0);
    c.set_boosting((next_u32(rng) & 1u) != 0);
    c.set_last_jump((next_u32(rng) & 1u) != 0);
    const int32_t af = static_cast<int32_t>(next_u32(rng) % 3u) - 1;
    c.set_auto_flip(static_cast<int8_t>(af));
    c.is_demoed = (next_u32(rng) & 1u) != 0;
  }
}

bool buffer_matches(const Arena1v1Soa& soa, const Arena1v1Raw* raws,
                    int32_t cap, int32_t guard) {
  for (int32_t i = 0; i < cap; ++i) {
    for (int32_t w = 0; w < kArena1v1Words; ++w) {
      if (soa.words[w * cap + i] != raws[i].words[w]) return false;
    }
    for (int32_t w = kArena1v1Words; w < kArena1v1Words + guard; ++w) {
      if (soa.words[w * cap + i] != kGuard) return false;
    }
  }
  return true;
}

bool rl_guard_ok(const std::vector<uint32_t>& words) {
  for (int32_t i = 0; i < kCap; ++i) {
    for (int32_t w = soa::kRlStateWords; w < soa::kRlStateWords + kGuardWords;
         ++w) {
      if (words[static_cast<size_t>(w) * kCap + i] != kGuard) return false;
    }
  }
  return true;
}

#define CHECK_SET(what, raw_assign, view_set, read_check)       \
  do {                                                          \
    raw_assign;                                                 \
    view_set;                                                   \
    expect(read_check, what);                                   \
    expect(buffer_matches(soa, raws, kCap, kGuardWords), what); \
  } while (false)

void check_generic_getters(const Arena1v1SoaView& v, Arena1v1Raw& raw) {
  const Arena1v1& a = raw_arena(raw);
  bool words_ok = true;
  for (int32_t w = 0; w < kArena1v1Words; ++w) {
    if (v.get_word(w) != raw.words[w]) words_ok = false;
  }
  expect(words_ok, "get_word");
  expect(same_f(v.get_f32(soa::kBallPosWord), a.ball.pos.x), "get_f32 bits");
  expect(v.get_f32(soa::kBallPosWord) == a.ball.pos.x, "get_f32 value");
  expect(v.get_i32(soa::kArenaGoalWord) == a.goal, "get_i32");
  const int32_t bool_word = soa::kArenaCarsWord + soa::kCarIsOnGroundWord;
  bool bytes_ok = true;
  bool bools_ok = true;
  for (int32_t lane = 0; lane < 4; ++lane) {
    if (v.get_u8(bool_word, lane) !=
        soa::word_byte(raw.words[bool_word], lane)) {
      bytes_ok = false;
    }
    if (v.get_bool(bool_word, lane) !=
        (soa::word_byte(raw.words[bool_word], lane) != 0)) {
      bools_ok = false;
    }
  }
  expect(bytes_ok, "get_u8 lanes");
  expect(bools_ok, "get_bool lanes");
  expect(same_v(v.get_vec3(soa::kBallVelWord), a.ball.vel), "get_vec3");
  const int32_t basis_word = soa::kArenaCarsWord + soa::kCarBasisWord;
  expect(same_m(v.get_mat3(basis_word), a.cars[0].basis), "get_mat3");
}

void check_ball_getters(const Arena1v1SoaView& v, Arena1v1Raw& raw) {
  const Arena1v1& a = raw_arena(raw);
  expect(same_v(v.ball_pos(), a.ball.pos), "ball_pos");
  expect(same_v(v.ball_vel(), a.ball.vel), "ball_vel");
  expect(same_v(v.ball_ang_vel(), a.ball.ang_vel), "ball_ang_vel");
  const ball::BallState b = v.ball_state();
  expect(same_v(b.pos, a.ball.pos) && same_v(b.vel, a.ball.vel) &&
             same_v(b.ang_vel, a.ball.ang_vel),
         "ball_state");
}

void check_car_vector_getters(const Arena1v1SoaView& v, int32_t k,
                              const car::State& c) {
  expect(same_v(v.car_pos(k), c.pos), "car_pos");
  expect(same_v(v.car_vel(k), c.vel), "car_vel");
  expect(same_v(v.car_ang_vel(k), c.ang_vel), "car_ang_vel");
  expect(same_m(v.car_basis(k), c.basis), "car_basis");
  expect(same_v(v.car_world_normal(k), c.world_normal), "car_world_normal");
  expect(same_v(v.car_flip_rel_torque(k), c.flip_rel_torque),
         "car_flip_rel_torque");
  for (int32_t wheel = 0; wheel < 4; ++wheel) {
    expect(same_wheel(v.car_wheel(k, wheel), c.wheels[wheel]), "car_wheel");
  }
}

void check_car_scalar_getters(const Arena1v1SoaView& v, int32_t k,
                              const car::State& c) {
  expect(same_f(v.car_boost(k), c.boost), "car_boost");
  expect(same_f(v.car_demo_respawn_timer(k), c.demo_respawn_timer),
         "car_demo_respawn_timer");
  expect(same_f(v.car_air_time(k), c.air_time), "car_air_time");
  expect(same_f(v.car_air_time_since_jump(k), c.air_time_since_jump),
         "car_air_time_since_jump");
  expect(same_f(v.car_jump_time(k), c.jump_time), "car_jump_time");
  expect(same_f(v.car_flip_time(k), c.flip_time), "car_flip_time");
  expect(same_f(v.car_boosting_time(k), c.boosting_time), "car_boosting_time");
  expect(same_f(v.car_time_since_boosted(k), c.time_since_boosted),
         "car_time_since_boosted");
  expect(same_f(v.car_handbrake_val(k), c.handbrake_val), "car_handbrake_val");
  expect(same_f(v.car_auto_flip_timer(k), c.auto_flip_timer),
         "car_auto_flip_timer");
  expect(same_f(v.car_auto_flip_torque_scale(k), c.auto_flip_torque_scale()),
         "car_auto_flip_torque_scale");
  expect(same_f(v.car_supersonic_time(k), c.supersonic_time),
         "car_supersonic_time");
  expect(v.car_last_extra_tick(k) == c.last_extra_tick, "car_last_extra_tick");
  expect(v.car_car_contact_id(k) == c.car_contact_id, "car_car_contact_id");
  expect(same_f(v.car_car_contact_cooldown(k), c.car_contact_cooldown),
         "car_car_contact_cooldown");
}

void check_car_bool_getters(const Arena1v1SoaView& v, int32_t k,
                            const car::State& c) {
  expect(v.car_is_on_ground(k) == c.is_on_ground, "car_is_on_ground");
  expect(v.car_has_jumped(k) == c.has_jumped, "car_has_jumped");
  expect(v.car_has_double_jumped(k) == c.has_double_jumped(),
         "car_has_double_jumped");
  expect(v.car_has_flipped(k) == c.has_flipped, "car_has_flipped");
  expect(v.car_is_flipping(k) == c.is_flipping, "car_is_flipping");
  expect(v.car_is_jumping(k) == c.is_jumping, "car_is_jumping");
  expect(v.car_is_boosting(k) == c.is_boosting(), "car_is_boosting");
  expect(v.car_is_supersonic(k) == c.is_supersonic, "car_is_supersonic");
  expect(v.car_is_auto_flipping(k) == c.is_auto_flipping(),
         "car_is_auto_flipping");
  expect(v.car_world_contact(k) == c.world_contact, "car_world_contact");
  expect(v.car_last_jump(k) == c.last_jump(), "car_last_jump");
  expect(v.car_is_demoed(k) == c.is_demoed, "car_is_demoed");
  expect(v.car_flags(k) == encode_car_flags(c), "car_flags");
}

void check_car_getters(const Arena1v1SoaView& v, int32_t k,
                       const car::State& c) {
  check_car_vector_getters(v, k, c);
  check_car_scalar_getters(v, k, c);
  check_car_bool_getters(v, k, c);
  expect(same_car_state(v.car_state(k), c), "car_state");
}

void check_pad_event_getters(const Arena1v1SoaView& v, const Arena1v1& a) {
  bool pads_ok = true;
  for (int32_t p = 0; p < pads::kNumPads; ++p) {
    if (!same_f(v.pad_cooldown(p), a.pads.cooldown[p])) pads_ok = false;
    if (v.pad_prev_locked(p) != static_cast<uint32_t>(a.pads.prev_locked[p])) {
      pads_ok = false;
    }
  }
  expect(pads_ok, "pads");
  expect(v.tick() == a.tick, "tick");
  expect(v.rng_state() == a.rng_state, "rng_state");
  expect(v.goal() == a.goal, "goal");
  bool events_ok = true;
  for (int32_t k = 0; k < 2; ++k) {
    if (v.touch(k) != a.touch[k]) events_ok = false;
    if (v.bump(k) != a.bump[k]) events_ok = false;
    if (v.demo(k) != a.demo[k]) events_ok = false;
    if (v.pickup(k) != a.pickup[k]) events_ok = false;
  }
  expect(events_ok, "events");
}

void check_generic_setters(const Arena1v1Soa& soa, int32_t idx,
                           Arena1v1Raw* raws, uint32_t& rng) {
  Arena1v1SoaView v = arena1v1_view(soa, idx);
  Arena1v1& a = raw_arena(raws[idx]);
  const uint32_t uw = next_u32(rng);
  CHECK_SET("set_word", raws[idx].words[soa::kArenaBumpWord] = uw,
            v.set_word(soa::kArenaBumpWord, uw),
            v.get_word(soa::kArenaBumpWord) == uw);
  const float fv = random_f32(rng);
  CHECK_SET(
      "set_f32", a.cars[1].boost = fv,
      v.set_f32(v.car_base(1) + soa::kCarBoostWord, fv),
      same_f(v.get_f32(v.car_base(1) + soa::kCarBoostWord), a.cars[1].boost));
  const int32_t iv = static_cast<int32_t>(next_u32(rng));
  CHECK_SET("set_i32", a.goal = iv, v.set_i32(soa::kArenaGoalWord, iv),
            v.get_i32(soa::kArenaGoalWord) == a.goal);
  const int32_t pad = 7;
  const uint32_t byte = next_u32(rng) & 0xFFu;
  CHECK_SET("set_u8", a.pads.prev_locked[pad] = static_cast<uint8_t>(byte),
            v.set_u8(soa::kPadPrevLockedWord + (pad >> 2), pad & 3, byte),
            v.get_u8(soa::kPadPrevLockedWord + (pad >> 2), pad & 3) ==
                static_cast<uint32_t>(a.pads.prev_locked[pad]));
  const bool bv = !a.cars[1].is_on_ground;
  const int32_t bword = v.car_base(1) + soa::kCarIsOnGroundWord;
  CHECK_SET(
      "set_bool", a.cars[1].is_on_ground = bv,
      v.set_bool(bword, soa::kCarIsOnGroundLane, bv),
      v.get_bool(bword, soa::kCarIsOnGroundLane) == a.cars[1].is_on_ground &&
          v.car_is_on_ground(1) == a.cars[1].is_on_ground);
  const Vec3 nv = random_vec(rng);
  CHECK_SET("set_vec3", a.ball.ang_vel = nv,
            v.set_vec3(soa::kBallAngVelWord, nv),
            same_v(v.get_vec3(soa::kBallAngVelWord), a.ball.ang_vel));
  const car::Mat3 nm = random_mat(rng);
  const int32_t mword = soa::kArenaCarsWord + soa::kCarBasisWord;
  CHECK_SET("set_mat3", a.cars[0].basis = nm, v.set_mat3(mword, nm),
            same_m(v.get_mat3(mword), a.cars[0].basis));
}

void check_ball_setters(const Arena1v1Soa& soa, int32_t idx, Arena1v1Raw* raws,
                        uint32_t& rng) {
  Arena1v1SoaView v = arena1v1_view(soa, idx);
  Arena1v1& a = raw_arena(raws[idx]);
  const Vec3 p = random_vec(rng);
  CHECK_SET("set_ball_pos", a.ball.pos = p, v.set_ball_pos(p),
            same_v(v.ball_pos(), a.ball.pos));
  const Vec3 l = random_vec(rng);
  CHECK_SET("set_ball_vel", a.ball.vel = l, v.set_ball_vel(l),
            same_v(v.ball_vel(), a.ball.vel));
  const Vec3 w = random_vec(rng);
  CHECK_SET("set_ball_ang_vel", a.ball.ang_vel = w, v.set_ball_ang_vel(w),
            same_v(v.ball_ang_vel(), a.ball.ang_vel));
  const ball::BallState nb = {random_vec(rng), random_vec(rng),
                              random_vec(rng)};
  CHECK_SET("set_ball_state", a.ball = nb, v.set_ball_state(nb),
            same_v(v.ball_state().pos, a.ball.pos) &&
                same_v(v.ball_state().vel, a.ball.vel) &&
                same_v(v.ball_state().ang_vel, a.ball.ang_vel));
}

void check_car_motion_setters(const Arena1v1Soa& soa, int32_t idx,
                              Arena1v1Raw* raws, uint32_t& rng) {
  Arena1v1SoaView v = arena1v1_view(soa, idx);
  Arena1v1& a = raw_arena(raws[idx]);
  for (int32_t k = 0; k < 2; ++k) {
    car::State& c = a.cars[k];
    const Vec3 p = random_vec(rng);
    CHECK_SET("set_car_pos", c.pos = p, v.set_car_pos(k, p),
              same_v(v.car_pos(k), c.pos));
    const Vec3 l = random_vec(rng);
    CHECK_SET("set_car_vel", c.vel = l, v.set_car_vel(k, l),
              same_v(v.car_vel(k), c.vel));
    const Vec3 w = random_vec(rng);
    CHECK_SET("set_car_ang_vel", c.ang_vel = w, v.set_car_ang_vel(k, w),
              same_v(v.car_ang_vel(k), c.ang_vel));
    const car::Mat3 m = random_mat(rng);
    CHECK_SET("set_car_basis", c.basis = m, v.set_car_basis(k, m),
              same_m(v.car_basis(k), c.basis));
    const Vec3 wn = random_vec(rng);
    CHECK_SET("set_car_world_normal", c.world_normal = wn,
              v.set_car_world_normal(k, wn),
              same_v(v.car_world_normal(k), c.world_normal));
    const Vec3 ft = random_vec(rng);
    CHECK_SET("set_car_flip_rel_torque", c.flip_rel_torque = ft,
              v.set_car_flip_rel_torque(k, ft),
              same_v(v.car_flip_rel_torque(k), c.flip_rel_torque));
    const float bv = random_f32(rng);
    CHECK_SET("set_car_boost", c.boost = bv, v.set_car_boost(k, bv),
              same_f(v.car_boost(k), c.boost));
    for (int32_t wheel = 0; wheel < 4; ++wheel) {
      const car::Wheel nw = random_wheel(rng);
      CHECK_SET("set_car_wheel", c.wheels[wheel] = nw,
                v.set_car_wheel(k, wheel, nw),
                same_wheel(v.car_wheel(k, wheel), c.wheels[wheel]));
    }
  }
}

void check_car_timer_setters_a(const Arena1v1Soa& soa, int32_t idx,
                               Arena1v1Raw* raws, uint32_t& rng) {
  Arena1v1SoaView v = arena1v1_view(soa, idx);
  Arena1v1& a = raw_arena(raws[idx]);
  for (int32_t k = 0; k < 2; ++k) {
    car::State& c = a.cars[k];
    const float t = random_f32(rng);
    CHECK_SET("set_car_demo_respawn_timer", c.demo_respawn_timer = t,
              v.set_car_demo_respawn_timer(k, t),
              same_f(v.car_demo_respawn_timer(k), c.demo_respawn_timer));
    const float at = random_f32(rng);
    CHECK_SET("set_car_air_time", c.air_time = at, v.set_car_air_time(k, at),
              same_f(v.car_air_time(k), c.air_time));
    const float aj = random_f32(rng);
    CHECK_SET("set_car_air_time_since_jump", c.air_time_since_jump = aj,
              v.set_car_air_time_since_jump(k, aj),
              same_f(v.car_air_time_since_jump(k), c.air_time_since_jump));
    const float jt = random_f32(rng);
    CHECK_SET("set_car_jump_time", c.jump_time = jt, v.set_car_jump_time(k, jt),
              same_f(v.car_jump_time(k), c.jump_time));
    const float ft = random_f32(rng);
    CHECK_SET("set_car_flip_time", c.flip_time = ft, v.set_car_flip_time(k, ft),
              same_f(v.car_flip_time(k), c.flip_time));
    const float bt = random_f32(rng);
    CHECK_SET("set_car_boosting_time", c.boosting_time = bt,
              v.set_car_boosting_time(k, bt),
              same_f(v.car_boosting_time(k), c.boosting_time));
  }
}

void check_car_timer_setters_b(const Arena1v1Soa& soa, int32_t idx,
                               Arena1v1Raw* raws, uint32_t& rng) {
  Arena1v1SoaView v = arena1v1_view(soa, idx);
  Arena1v1& a = raw_arena(raws[idx]);
  for (int32_t k = 0; k < 2; ++k) {
    car::State& c = a.cars[k];
    const float ts = random_f32(rng);
    CHECK_SET("set_car_time_since_boosted", c.time_since_boosted = ts,
              v.set_car_time_since_boosted(k, ts),
              same_f(v.car_time_since_boosted(k), c.time_since_boosted));
    const float hv = random_f32(rng);
    CHECK_SET("set_car_handbrake_val", c.handbrake_val = hv,
              v.set_car_handbrake_val(k, hv),
              same_f(v.car_handbrake_val(k), c.handbrake_val));
    const float af = random_f32(rng);
    CHECK_SET("set_car_auto_flip_timer", c.auto_flip_timer = af,
              v.set_car_auto_flip_timer(k, af),
              same_f(v.car_auto_flip_timer(k), c.auto_flip_timer));
    const int8_t af_dir =
        static_cast<int8_t>(static_cast<int32_t>(next_u32(rng) % 3u) - 1);
    const float ats = static_cast<float>(af_dir);
    CHECK_SET(
        "set_car_auto_flip_torque_scale", c.set_auto_flip(af_dir),
        v.set_car_auto_flip_torque_scale(k, ats),
        same_f(v.car_auto_flip_torque_scale(k), c.auto_flip_torque_scale()));
    const float st = random_f32(rng);
    CHECK_SET("set_car_supersonic_time", c.supersonic_time = st,
              v.set_car_supersonic_time(k, st),
              same_f(v.car_supersonic_time(k), c.supersonic_time));
    const uint32_t et = next_u32(rng);
    CHECK_SET("set_car_last_extra_tick", c.last_extra_tick = et,
              v.set_car_last_extra_tick(k, et),
              v.car_last_extra_tick(k) == c.last_extra_tick);
    const int8_t cid = static_cast<int8_t>(next_u32(rng) & 0xFFu);
    CHECK_SET("set_car_car_contact_id", c.car_contact_id = cid,
              v.set_car_car_contact_id(k, cid),
              v.car_car_contact_id(k) == c.car_contact_id);
    const float cc = random_f32(rng);
    CHECK_SET("set_car_car_contact_cooldown", c.car_contact_cooldown = cc,
              v.set_car_car_contact_cooldown(k, cc),
              same_f(v.car_car_contact_cooldown(k), c.car_contact_cooldown));
  }
}

void apply_flags(car::State& c, int32_t f) {
  c.is_on_ground = (f & kFlagOnGround) != 0;
  c.has_jumped = (f & kFlagHasJumped) != 0;
  c.set_double_jumped((f & kFlagHasDoubleJumped) != 0);
  c.has_flipped = (f & kFlagHasFlipped) != 0;
  c.is_flipping = (f & kFlagIsFlipping) != 0;
  c.is_jumping = (f & kFlagIsJumping) != 0;
  c.is_supersonic = (f & kFlagIsSupersonic) != 0;
  c.is_demoed = (f & kFlagIsDemoed) != 0;
  c.world_contact = (f & kFlagWorldContact) != 0;
}

void check_car_bool_setters_a(const Arena1v1Soa& soa, int32_t idx,
                              Arena1v1Raw* raws, uint32_t& rng) {
  Arena1v1SoaView v = arena1v1_view(soa, idx);
  Arena1v1& a = raw_arena(raws[idx]);
  for (int32_t k = 0; k < 2; ++k) {
    car::State& c = a.cars[k];
    const bool on_ground = (next_u32(rng) & 1u) != 0;
    CHECK_SET("set_car_is_on_ground", c.is_on_ground = on_ground,
              v.set_car_is_on_ground(k, on_ground),
              v.car_is_on_ground(k) == c.is_on_ground);
    const bool has_jumped = (next_u32(rng) & 1u) != 0;
    CHECK_SET("set_car_has_jumped", c.has_jumped = has_jumped,
              v.set_car_has_jumped(k, has_jumped),
              v.car_has_jumped(k) == c.has_jumped);
    const bool has_double = (next_u32(rng) & 1u) != 0;
    CHECK_SET("set_car_has_double_jumped", c.set_double_jumped(has_double),
              v.set_car_has_double_jumped(k, has_double),
              v.car_has_double_jumped(k) == c.has_double_jumped());
    const bool has_flipped = (next_u32(rng) & 1u) != 0;
    CHECK_SET("set_car_has_flipped", c.has_flipped = has_flipped,
              v.set_car_has_flipped(k, has_flipped),
              v.car_has_flipped(k) == c.has_flipped);
    const bool is_flipping = (next_u32(rng) & 1u) != 0;
    CHECK_SET("set_car_is_flipping", c.is_flipping = is_flipping,
              v.set_car_is_flipping(k, is_flipping),
              v.car_is_flipping(k) == c.is_flipping);
    const bool is_jumping = (next_u32(rng) & 1u) != 0;
    CHECK_SET("set_car_is_jumping", c.is_jumping = is_jumping,
              v.set_car_is_jumping(k, is_jumping),
              v.car_is_jumping(k) == c.is_jumping);
  }
}

void check_car_bool_setters_b(const Arena1v1Soa& soa, int32_t idx,
                              Arena1v1Raw* raws, uint32_t& rng) {
  Arena1v1SoaView v = arena1v1_view(soa, idx);
  Arena1v1& a = raw_arena(raws[idx]);
  for (int32_t k = 0; k < 2; ++k) {
    car::State& c = a.cars[k];
    const bool is_boosting = (next_u32(rng) & 1u) != 0;
    CHECK_SET("set_car_is_boosting", c.set_boosting(is_boosting),
              v.set_car_is_boosting(k, is_boosting),
              v.car_is_boosting(k) == c.is_boosting());
    const bool is_supersonic = (next_u32(rng) & 1u) != 0;
    CHECK_SET("set_car_is_supersonic", c.is_supersonic = is_supersonic,
              v.set_car_is_supersonic(k, is_supersonic),
              v.car_is_supersonic(k) == c.is_supersonic);
    const bool is_auto = (next_u32(rng) & 1u) != 0;
    CHECK_SET("set_car_is_auto_flipping",
              if (!is_auto) c.set_auto_flip(0);
              else if (!c.is_auto_flipping()) c.set_auto_flip(1),
              v.set_car_is_auto_flipping(k, is_auto),
              v.car_is_auto_flipping(k) == c.is_auto_flipping());
    const bool world_contact = (next_u32(rng) & 1u) != 0;
    CHECK_SET("set_car_world_contact", c.world_contact = world_contact,
              v.set_car_world_contact(k, world_contact),
              v.car_world_contact(k) == c.world_contact);
    const bool last_jump = (next_u32(rng) & 1u) != 0;
    CHECK_SET("set_car_last_jump", c.set_last_jump(last_jump),
              v.set_car_last_jump(k, last_jump),
              v.car_last_jump(k) == c.last_jump());
    const bool is_demoed = (next_u32(rng) & 1u) != 0;
    CHECK_SET("set_car_is_demoed", c.is_demoed = is_demoed,
              v.set_car_is_demoed(k, is_demoed),
              v.car_is_demoed(k) == c.is_demoed);
    const int32_t flags = static_cast<int32_t>(next_u32(rng) & 0x1FFu);
    CHECK_SET("set_car_flags", apply_flags(c, flags), v.set_car_flags(k, flags),
              v.car_flags(k) == encode_car_flags(c));
    const car::State ns = v.car_state(1 - k);
    CHECK_SET("set_car_state", c = ns, v.set_car_state(k, ns),
              same_car_state(v.car_state(k), c));
  }
}

void check_pad_event_setters(const Arena1v1Soa& soa, int32_t idx,
                             Arena1v1Raw* raws, uint32_t& rng) {
  Arena1v1SoaView v = arena1v1_view(soa, idx);
  Arena1v1& a = raw_arena(raws[idx]);
  for (int32_t p = 0; p < pads::kNumPads; ++p) {
    const float cd = random_f32(rng);
    CHECK_SET("set_pad_cooldown", a.pads.cooldown[p] = cd,
              v.set_pad_cooldown(p, cd),
              same_f(v.pad_cooldown(p), a.pads.cooldown[p]));
    const uint32_t lock = next_u32(rng) & 0xFFu;
    CHECK_SET(
        "set_pad_prev_locked",
        a.pads.prev_locked[p] = static_cast<uint8_t>(lock),
        v.set_pad_prev_locked(p, lock),
        v.pad_prev_locked(p) == static_cast<uint32_t>(a.pads.prev_locked[p]));
  }
  const uint32_t tick = next_u32(rng);
  CHECK_SET("set_tick", a.tick = tick, v.set_tick(tick), v.tick() == a.tick);
  const uint32_t rng_state = next_u32(rng);
  CHECK_SET("set_rng_state", a.rng_state = rng_state,
            v.set_rng_state(rng_state), v.rng_state() == a.rng_state);
  const int32_t goal = static_cast<int32_t>(next_u32(rng));
  CHECK_SET("set_goal", a.goal = goal, v.set_goal(goal), v.goal() == a.goal);
  for (int32_t k = 0; k < 2; ++k) {
    const int32_t touch = static_cast<int32_t>(next_u32(rng));
    CHECK_SET("set_touch", a.touch[k] = touch, v.set_touch(k, touch),
              v.touch(k) == a.touch[k]);
    const int32_t bump = static_cast<int32_t>(next_u32(rng));
    CHECK_SET("set_bump", a.bump[k] = bump, v.set_bump(k, bump),
              v.bump(k) == a.bump[k]);
    const int32_t demo = static_cast<int32_t>(next_u32(rng));
    CHECK_SET("set_demo", a.demo[k] = demo, v.set_demo(k, demo),
              v.demo(k) == a.demo[k]);
    const int32_t pickup = static_cast<int32_t>(next_u32(rng));
    CHECK_SET("set_pickup", a.pickup[k] = pickup, v.set_pickup(k, pickup),
              v.pickup(k) == a.pickup[k]);
  }
}

void check_rl_clear(const std::vector<uint32_t>& initial, uint32_t& rng) {
  std::vector<uint32_t> words = initial;
  const RlStateSoa rs{words.data(), kCap};
  const int32_t idx = 2;
  RlStateSoaView v = rl_state_view(rs, idx);
  v.clear();
  bool zero_ok = true;
  bool other_ok = true;
  for (int32_t w = 0; w < soa::kRlStateWords; ++w) {
    for (int32_t i = 0; i < kCap; ++i) {
      const size_t at = static_cast<size_t>(w) * kCap + i;
      if (i == idx) {
        if (words[at] != 0u) zero_ok = false;
      } else if (words[at] != initial[at]) {
        other_ok = false;
      }
    }
  }
  expect(zero_ok, "rl clear target");
  expect(other_ok, "rl clear isolation");
  expect(rl_guard_ok(words), "rl clear guard");
  v.set_episode_steps(static_cast<int32_t>(next_u32(rng)));
  v.set_prev_boost(0, random_f32(rng));
  v.set_prev_boost(1, random_f32(rng));
  v.set_steps_since_touch(static_cast<int32_t>(next_u32(rng)));
  v.set_rng_state(next_u32(rng));
  v.set_episode_count(next_u32(rng));
  v.set_prev_flip(0, true);
  v.set_prev_flip(1, false);
  v.clear();
  bool clear_ok = true;
  for (int32_t w = 0; w < soa::kRlStateWords; ++w) {
    if (words[static_cast<size_t>(w) * kCap + idx] != 0u) clear_ok = false;
  }
  expect(clear_ok, "rl clear after writes");
  expect(rl_guard_ok(words), "rl clear after writes guard");
}

float check_rl_scalar_fields(const RlStateSoa& rs, int32_t idx, uint32_t& rng) {
  RlStateSoaView v = rl_state_view(rs, idx);
  const float b0 = random_f32(rng);
  const float b1 = random_f32(rng);
  v.set_prev_boost(0, b0);
  v.set_prev_boost(1, b1);
  expect(same_f(v.prev_boost(0), b0), "rl prev_boost 0");
  expect(same_f(v.prev_boost(1), b1), "rl prev_boost 1");
  expect(rs.words[soa::kRlPrevBoostWord * kCap + idx] == soa::float_bits(b0),
         "rl prev_boost raw 0");
  expect(
      rs.words[(soa::kRlPrevBoostWord + 1) * kCap + idx] == soa::float_bits(b1),
      "rl prev_boost raw 1");
  v.set_prev_flip(0, true);
  v.set_prev_flip(1, false);
  expect(v.prev_flip(0), "rl prev_flip 0");
  expect(!v.prev_flip(1), "rl prev_flip 1");
  expect(rs.words[soa::kRlPrevFlipWord * kCap + idx] == 1u,
         "rl prev_flip raw 0");
  expect(rs.words[(soa::kRlPrevFlipWord + 1) * kCap + idx] == 0u,
         "rl prev_flip raw 1");
  const int32_t steps = static_cast<int32_t>(next_u32(rng));
  v.set_steps_since_touch(steps);
  expect(v.steps_since_touch() == steps, "rl steps_since_touch");
  const int32_t episode_steps = static_cast<int32_t>(next_u32(rng));
  v.set_episode_steps(episode_steps);
  expect(v.episode_steps() == episode_steps, "rl episode_steps");
  const uint32_t rng_state = next_u32(rng);
  v.set_rng_state(rng_state);
  expect(v.rng_state() == rng_state, "rl rng_state");
  const uint32_t count = next_u32(rng);
  v.set_episode_count(count);
  expect(v.episode_count() == count, "rl episode_count");
  return random_f32(rng);
}

void check_rl_history(const RlStateSoa& rs, int32_t idx, uint32_t& rng) {
  RlStateSoaView v = rl_state_view(rs, idx);
  float pa[2][soa::kRlPrevActionLags][soa::kRlPrevActionWidth];
  float gh[2][soa::kRlGeneralHistoryWidth];
  for (int32_t p = 0; p < 2; ++p) {
    for (int32_t lag = 0; lag < soa::kRlPrevActionLags; ++lag) {
      for (int32_t c = 0; c < soa::kRlPrevActionWidth; ++c) {
        pa[p][lag][c] = random_f32(rng);
        v.set_prev_action(p, lag, c, pa[p][lag][c]);
      }
    }
    for (int32_t k = 0; k < soa::kRlGeneralHistoryWidth; ++k) {
      gh[p][k] = random_f32(rng);
      v.set_general_history(p, k, gh[p][k]);
    }
  }
  bool ok = true;
  bool raw_ok = true;
  for (int32_t p = 0; p < 2; ++p) {
    for (int32_t lag = 0; lag < soa::kRlPrevActionLags; ++lag) {
      for (int32_t c = 0; c < soa::kRlPrevActionWidth; ++c) {
        if (!same_f(v.prev_action(p, lag, c), pa[p][lag][c])) ok = false;
        const int32_t w =
            soa::kRlPrevActionWord +
            (p * soa::kRlPrevActionLags + lag) * soa::kRlPrevActionWidth + c;
        if (rs.words[w * kCap + idx] != soa::float_bits(pa[p][lag][c])) {
          raw_ok = false;
        }
      }
    }
    for (int32_t k = 0; k < soa::kRlGeneralHistoryWidth; ++k) {
      if (!same_f(v.general_history(p, k), gh[p][k])) ok = false;
      const int32_t w =
          soa::kRlGeneralHistoryWord + p * soa::kRlGeneralHistoryWidth + k;
      if (rs.words[w * kCap + idx] != soa::float_bits(gh[p][k])) {
        raw_ok = false;
      }
    }
  }
  expect(ok, "rl history readback");
  expect(raw_ok, "rl history raw layout");
}

void check_rl_controls(const RlStateSoa& rs, int32_t idx, uint32_t& rng) {
  RlStateSoaView v = rl_state_view(rs, idx);
  car::Controls c;
  c.throttle = random_f32(rng);
  c.steer = random_f32(rng);
  c.pitch = random_f32(rng);
  c.yaw = random_f32(rng);
  c.roll = random_f32(rng);
  c.jump = (next_u32(rng) & 1u) != 0;
  c.boost = (next_u32(rng) & 1u) != 0;
  c.handbrake = (next_u32(rng) & 1u) != 0;
  v.set_prev_action_controls(1, 2, c);
  const car::Controls r = v.prev_action_controls(1, 2);
  expect(same_f(r.throttle, c.throttle) && same_f(r.steer, c.steer) &&
             same_f(r.pitch, c.pitch) && same_f(r.yaw, c.yaw) &&
             same_f(r.roll, c.roll),
         "rl prev_action_controls floats");
  expect(r.jump == c.jump && r.boost == c.boost && r.handbrake == c.handbrake,
         "rl prev_action_controls bools");
  expect(same_f(v.prev_action(1, 2, 5), c.jump ? 1.f : 0.f) &&
             same_f(v.prev_action(1, 2, 6), c.boost ? 1.f : 0.f) &&
             same_f(v.prev_action(1, 2, 7), c.handbrake ? 1.f : 0.f),
         "rl prev_action_controls encoding");
}

void check_rl_state(uint32_t& rng) {
  std::vector<uint32_t> words(
      static_cast<size_t>(soa::kRlStateWords + kGuardWords) * kCap, kGuard);
  for (int32_t w = 0; w < soa::kRlStateWords; ++w) {
    for (int32_t i = 0; i < kCap; ++i) {
      words[static_cast<size_t>(w) * kCap + i] = next_u32(rng);
    }
  }
  const std::vector<uint32_t> initial = words;
  check_rl_clear(initial, rng);
  for (int32_t i = 0; i < kCap; ++i) {
    RlStateSoaView v = rl_state_view(RlStateSoa{words.data(), kCap}, i);
    v.clear();
    bool zero_ok = true;
    for (int32_t w = 0; w < soa::kRlStateWords; ++w) {
      if (words[static_cast<size_t>(w) * kCap + i] != 0u) zero_ok = false;
    }
    expect(zero_ok, "rl init zero");
  }
  const RlStateSoa rs{words.data(), kCap};
  for (int32_t i = 0; i < kCap; ++i) {
    check_rl_scalar_fields(rs, i, rng);
    check_rl_history(rs, i, rng);
    check_rl_controls(rs, i, rng);
  }
  expect(rl_guard_ok(words), "rl guard");
}

void check_arena_getters(const Arena1v1Soa& soa, Arena1v1Raw* raws) {
  for (int32_t i = 0; i < kCap; ++i) {
    const Arena1v1SoaView v = arena1v1_view(soa, i);
    Arena1v1Raw& raw = raws[i];
    const Arena1v1& a = raw_arena(raw);
    check_generic_getters(v, raw);
    check_ball_getters(v, raw);
    for (int32_t k = 0; k < 2; ++k) check_car_getters(v, k, a.cars[k]);
    check_pad_event_getters(v, a);
  }
}

void check_arena_setters(const Arena1v1Soa& soa, Arena1v1Raw* raws,
                         uint32_t& rng) {
  const int32_t idx = 1;
  check_generic_setters(soa, idx, raws, rng);
  check_ball_setters(soa, idx, raws, rng);
  check_car_motion_setters(soa, idx, raws, rng);
  check_car_timer_setters_a(soa, idx, raws, rng);
  check_car_timer_setters_b(soa, idx, raws, rng);
  check_car_bool_setters_a(soa, idx, raws, rng);
  check_car_bool_setters_b(soa, idx, raws, rng);
  check_pad_event_setters(soa, idx, raws, rng);
}

}

int main() {
  uint32_t rng = 0x12345678u;
  Arena1v1Raw raws[kCap];
  for (int32_t i = 0; i < kCap; ++i) fill_raw(raws[i], rng);
  std::vector<uint32_t> words(
      static_cast<size_t>((kArena1v1Words + kGuardWords) * kCap), kGuard);
  const Arena1v1Soa soa{words.data(), kCap};
  for (int32_t i = 0; i < kCap; ++i) {
    store_arena1v1(soa, i, raw_arena(raws[i]));
  }
  expect(buffer_matches(soa, raws, kCap, kGuardWords), "initial layout");
  check_arena_getters(soa, raws);
  check_arena_setters(soa, raws, rng);
  expect(buffer_matches(soa, raws, kCap, kGuardWords), "final layout");
  check_rl_state(rng);
  expect(soa::kRlStateWords == 104, "kRlStateWords");
  std::printf("%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
