#include <cstdint>
#include <cstdio>
#include <vector>

#include "rsc/boost_pads.h"
#include "rsc/rl_device.h"
#include "rsc/rl_obs_lower.h"
#include "rsc/rl_reward_lower.h"

using namespace rsc;
using namespace rsc::env;
using namespace rsc::rl;

namespace {

constexpr int32_t kCap = 4;
constexpr int32_t kGuardWords = 8;
constexpr uint32_t kGuard = 0xA5A5A5A5u;

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const char* what) {
  ++g_checks;
  if (ok) return;
  ++g_failures;
  if (g_failures <= 60) std::printf("FAIL: %s\n", what);
}

struct Rng {
  uint32_t state;

  uint32_t next() {
    uint32_t x = state != 0u ? state : 0x9e3779b9u;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
  }

  float unit() { return static_cast<float>(next() >> 8) * (1.f / 16777216.f); }

  float range(float lo, float hi) { return lo + (hi - lo) * unit(); }

  int32_t int_range(int32_t lo, int32_t hi) {
    return lo +
           static_cast<int32_t>(next() % static_cast<uint32_t>(hi - lo + 1));
  }

  bool coin() { return (next() & 1u) != 0u; }
};

bool same_f(float a, float b) {
  return soa::float_bits(a) == soa::float_bits(b);
}

bool same_v(Vec3 a, Vec3 b) {
  return same_f(a.x, b.x) && same_f(a.y, b.y) && same_f(a.z, b.z);
}

Vec3 random_vec(Rng& rng, float range) {
  return {rng.range(-range, range), rng.range(-range, range),
          rng.range(-range, range)};
}

bool same_obs_car(const obs::ObsCar& a, const obs::ObsCar& b) {
  return same_v(a.pos, b.pos) && same_v(a.vel, b.vel) &&
         same_v(a.ang_vel, b.ang_vel) && same_v(a.basis.c0, b.basis.c0) &&
         same_v(a.basis.c1, b.basis.c1) && same_v(a.basis.c2, b.basis.c2) &&
         same_f(a.boost, b.boost) && a.flags == b.flags &&
         same_v(a.flip_rel_torque, b.flip_rel_torque) &&
         same_f(a.jump_time, b.jump_time) && same_f(a.flip_time, b.flip_time) &&
         same_f(a.air_time, b.air_time) &&
         same_f(a.air_time_since_jump, b.air_time_since_jump) &&
         same_f(a.boosting_time, b.boosting_time) &&
         same_f(a.time_since_boosted, b.time_since_boosted) &&
         same_f(a.supersonic_time, b.supersonic_time) &&
         same_f(a.handbrake_val, b.handbrake_val) &&
         same_f(a.demo_respawn_timer, b.demo_respawn_timer);
}

bool same_obs_snapshot(const obs::ObsSnapshot& a, const obs::ObsSnapshot& b) {
  if (!same_v(a.ball.pos, b.ball.pos) || !same_v(a.ball.vel, b.ball.vel) ||
      !same_v(a.ball.ang_vel, b.ball.ang_vel)) {
    return false;
  }
  for (int32_t k = 0; k < obs::kObsCars; ++k) {
    if (!same_obs_car(a.cars[k], b.cars[k])) return false;
  }
  for (int32_t i = 0; i < obs::kObsPads; ++i) {
    const obs::ObsPad& x = a.pads[i];
    const obs::ObsPad& y = b.pads[i];
    if (!same_v(x.pos, y.pos) || !same_f(x.size, y.size) ||
        !same_f(x.cooldown, y.cooldown) || x.flags != y.flags) {
      return false;
    }
  }
  for (int32_t p = 0; p < obs::kObsCars; ++p) {
    for (int32_t lag = 0; lag < obs::kObsMaxActionLags; ++lag) {
      for (int32_t c = 0; c < obs::kObsActionComponents; ++c) {
        if (!same_f(a.prev_actions[p][lag][c], b.prev_actions[p][lag][c])) {
          return false;
        }
      }
    }
  }
  return a.episode_steps == b.episode_steps &&
         a.total_steps == b.total_steps &&
         a.steps_since_touch == b.steps_since_touch;
}

bool same_history(const reward::RlHistory& a, const reward::RlHistory& b) {
  for (int32_t p = 0; p < 2; ++p) {
    if (!same_f(a.prev_boost[p], b.prev_boost[p]) ||
        a.prev_flip[p] != b.prev_flip[p]) {
      return false;
    }
    for (int32_t c = 0; c < 8; ++c) {
      if (!same_f(a.prev_actions[p][c], b.prev_actions[p][c])) return false;
    }
    for (int32_t axis = 0; axis < 3; ++axis) {
      if (!same_f(a.prev_car_pos[p][axis], b.prev_car_pos[p][axis]) ||
          !same_f(a.prev_car_vel[p][axis], b.prev_car_vel[p][axis])) {
        return false;
      }
    }
  }
  for (int32_t axis = 0; axis < 3; ++axis) {
    if (!same_f(a.prev_ball_pos[axis], b.prev_ball_pos[axis]) ||
        !same_f(a.prev_ball_vel[axis], b.prev_ball_vel[axis])) {
      return false;
    }
  }
  return a.steps_since_touch == b.steps_since_touch &&
         a.episode_steps == b.episode_steps;
}

bool same_events(const reward::RlEvents& a, const reward::RlEvents& b) {
  if (!same_f(a.goal, b.goal) || a.touch_state_mask != b.touch_state_mask ||
      a.goal_tick != b.goal_tick || a.bump_count != b.bump_count ||
      a.demo_count != b.demo_count ||
      !same_f(a.pickup_amount, b.pickup_amount)) {
    return false;
  }
  for (int32_t k = 0; k < 2; ++k) {
    if (a.touch[k] != b.touch[k] || a.bump[k] != b.bump[k] ||
        a.demo[k] != b.demo[k] || a.pickup[k] != b.pickup[k] ||
        !same_f(a.touch_max_ball_z[k], b.touch_max_ball_z[k])) {
      return false;
    }
    for (int32_t axis = 0; axis < 3; ++axis) {
      if (!same_f(a.touch_ball_pos[k][axis], b.touch_ball_pos[k][axis]) ||
          !same_f(a.touch_ball_vel[k][axis], b.touch_ball_vel[k][axis])) {
        return false;
      }
    }
  }
  return true;
}

bool same_reward_snapshot(const reward::RewardSnapshot& a,
                          const reward::RewardSnapshot& b) {
  for (int32_t axis = 0; axis < 3; ++axis) {
    if (!same_f(a.ball.pos[axis], b.ball.pos[axis]) ||
        !same_f(a.ball.vel[axis], b.ball.vel[axis])) {
      return false;
    }
    for (int32_t k = 0; k < 2; ++k) {
      if (!same_f(a.cars[k].pos[axis], b.cars[k].pos[axis]) ||
          !same_f(a.cars[k].vel[axis], b.cars[k].vel[axis])) {
        return false;
      }
    }
  }
  for (int32_t k = 0; k < 2; ++k) {
    if (!same_f(a.cars[k].boost, b.cars[k].boost) ||
        a.cars[k].is_flipping != b.cars[k].is_flipping) {
      return false;
    }
  }
  return same_events(a.events, b.events) && same_history(a.history, b.history);
}

void randomize_raw_arena(Arena1v1Raw& raw, Rng& rng) {
  for (int32_t w = 0; w < kArena1v1Words; ++w) raw.words[w] = rng.next();
  Arena1v1& a = raw_arena(raw);
  a.ball.pos = random_vec(rng, 600.f);
  a.ball.vel = random_vec(rng, 300.f);
  a.ball.ang_vel = random_vec(rng, 20.f);
  for (int32_t k = 0; k < 2; ++k) {
    car::State& c = a.cars[k];
    c.pos = random_vec(rng, 600.f);
    c.vel = random_vec(rng, 300.f);
    c.ang_vel = random_vec(rng, 20.f);
    c.basis = {random_vec(rng, 1.f), random_vec(rng, 1.f),
               random_vec(rng, 1.f)};
    c.world_normal = random_vec(rng, 1.f);
    c.flip_rel_torque = random_vec(rng, 2.f);
    c.jump_time = rng.range(-0.5f, 2.f);
    c.flip_time = rng.range(-0.5f, 2.f);
    c.air_time = rng.range(-0.5f, 4.f);
    c.air_time_since_jump = rng.range(-0.5f, 3.f);
    c.boosting_time = rng.range(-0.5f, 4.f);
    c.time_since_boosted = rng.range(-0.5f, 4.f);
    c.supersonic_time = rng.range(-0.5f, 4.f);
    c.handbrake_val = rng.range(-0.5f, 1.5f);
    c.demo_respawn_timer = rng.range(-0.5f, 4.f);
    c.boost = rng.range(-5.f, 110.f);
    c.is_on_ground = rng.coin();
    c.is_demoed = rng.coin();
    c.has_jumped = rng.coin();
    c.set_double_jumped(rng.coin());
    c.has_flipped = rng.coin();
    c.is_flipping = rng.coin();
    c.is_jumping = rng.coin();
    c.is_supersonic = rng.coin();
    c.set_boosting(rng.coin());
    c.set_auto_flip(rng.coin() ? (rng.coin() ? 1 : -1) : 0);
    c.world_contact = rng.coin();
    c.set_last_jump(rng.coin());
  }
  for (int32_t i = 0; i < pads::kNumPads; ++i) {
    const uint32_t pick = rng.next() % 6u;
    if (pick == 0u) {
      a.pads.cooldown[i] = 0.f;
    } else if (pick == 1u) {
      a.pads.cooldown[i] = -0.f;
    } else {
      a.pads.cooldown[i] = rng.range(-1.f, 11.f);
    }
  }
  a.goal = rng.int_range(-2, 2);
  for (int32_t k = 0; k < 2; ++k) {
    a.pickup[k] = rng.int_range(-3, 10);
    a.touch[k] = rng.int_range(-3, 20);
    a.bump[k] = rng.int_range(-3, 10);
    a.demo[k] = rng.int_range(-3, 5);
  }
}

void randomize_accum(StepAccum& acc, Rng& rng) {
  acc = StepAccum{};
  acc.goal = rng.int_range(-1, 2);
  acc.goal_tick = rng.coin() ? rng.int_range(-3, 5000) : -1;
  acc.ticks_run = rng.int_range(0, 8);
  for (int32_t k = 0; k < 2; ++k) {
    acc.touch_max_ball_z[k] = rng.range(0.f, 2500.f);
    acc.touch_ball_pos[k] = random_vec(rng, 4000.f);
    acc.touch_ball_vel[k] = random_vec(rng, 3000.f);
    acc.pickup_amount[k] = rng.range(-10.f, 90.f);
    acc.touch_count[k] = rng.int_range(-2, 8);
    acc.bump_count[k] = rng.int_range(-2, 5);
    acc.demo_count[k] = rng.int_range(-2, 4);
  }
}

void randomize_state_words(std::vector<uint32_t>& words, Rng& rng) {
  words.assign(static_cast<size_t>(soa::kRlStateWords + kGuardWords) * kCap,
               kGuard);
  for (int32_t w = 0; w < soa::kRlStateWords; ++w) {
    for (int32_t i = 0; i < kCap; ++i) {
      uint32_t value = 0u;
      if (w == soa::kRlPrevFlipWord || w == soa::kRlPrevFlipWord + 1) {
        value = (rng.next() & 0xFFFFFF00u) | (rng.next() & 1u);
      } else if (w >= soa::kRlStepsSinceTouchWord &&
                 w <= soa::kRlEpisodeCountWord) {
        value = rng.next();
      } else {
        value = soa::float_bits(rng.range(-5000.f, 5000.f));
      }
      words[static_cast<size_t>(w) * kCap + i] = value;
    }
  }
}

void build_arena_words(Arena1v1Raw raws[kCap], Rng& rng,
                       std::vector<uint32_t>& words) {
  words.assign(static_cast<size_t>((kArena1v1Words + kGuardWords) * kCap),
               kGuard);
  for (int32_t i = 0; i < kCap; ++i) {
    randomize_raw_arena(raws[i], rng);
    for (int32_t w = 0; w < kArena1v1Words; ++w) {
      words[static_cast<size_t>(w) * kCap + i] = raws[i].words[w];
    }
  }
}

void randomize_snapshot(reward::RewardSnapshot& snap, Rng& rng) {
  snap = reward::RewardSnapshot{};
  for (int32_t axis = 0; axis < 3; ++axis) {
    snap.ball.pos[axis] = rng.range(-4000.f, 4000.f);
    snap.ball.vel[axis] = rng.range(-3000.f, 3000.f);
    for (int32_t k = 0; k < 2; ++k) {
      snap.cars[k].pos[axis] = rng.range(-4000.f, 4000.f);
      snap.cars[k].vel[axis] = rng.range(-3000.f, 3000.f);
    }
  }
  for (int32_t k = 0; k < 2; ++k) {
    snap.cars[k].boost = rng.range(0.f, 100.f);
    snap.cars[k].is_flipping = rng.next() & 3u;
    snap.history.prev_boost[k] = rng.range(-5.f, 105.f);
    snap.history.prev_flip[k] = rng.next();
    for (int32_t c = 0; c < 8; ++c) {
      snap.history.prev_actions[k][c] = rng.range(-2.f, 2.f);
      snap.events.touch_max_ball_z[k] = rng.range(0.f, 2000.f);
    }
    for (int32_t axis = 0; axis < 3; ++axis) {
      snap.history.prev_car_pos[k][axis] = rng.range(-4000.f, 4000.f);
      snap.history.prev_car_vel[k][axis] = rng.range(-3000.f, 3000.f);
      snap.events.touch_ball_pos[k][axis] = rng.range(-4000.f, 4000.f);
      snap.events.touch_ball_vel[k][axis] = rng.range(-3000.f, 3000.f);
    }
    snap.events.touch[k] = rng.next();
    snap.events.bump[k] = rng.next();
    snap.events.demo[k] = rng.next();
    snap.events.pickup[k] = rng.next();
  }
  for (int32_t axis = 0; axis < 3; ++axis) {
    snap.history.prev_ball_pos[axis] = rng.range(-4000.f, 4000.f);
    snap.history.prev_ball_vel[axis] = rng.range(-3000.f, 3000.f);
  }
  snap.history.steps_since_touch = rng.next();
  snap.history.episode_steps = rng.next();
}

void randomize_history(reward::RlHistory& hist, Rng& rng, bool raw_flip) {
  for (int32_t p = 0; p < 2; ++p) {
    hist.prev_boost[p] = rng.range(-20.f, 120.f);
    hist.prev_flip[p] = raw_flip ? rng.next() : (rng.next() & 1u);
    for (int32_t c = 0; c < 8; ++c) {
      hist.prev_actions[p][c] = rng.range(-2.f, 2.f);
    }
    for (int32_t axis = 0; axis < 3; ++axis) {
      hist.prev_car_pos[p][axis] = rng.range(-4000.f, 4000.f);
      hist.prev_car_vel[p][axis] = rng.range(-3000.f, 3000.f);
    }
  }
  for (int32_t axis = 0; axis < 3; ++axis) {
    hist.prev_ball_pos[axis] = rng.range(-4000.f, 4000.f);
    hist.prev_ball_vel[axis] = rng.range(-3000.f, 3000.f);
  }
  hist.steps_since_touch = raw_flip ? rng.next() : rng.next() % 500u;
  hist.episode_steps = raw_flip ? rng.next() : rng.next() % 1500u;
}

void check_obs_case(const Arena1v1& raw_a, const Arena1v1Soa& soa,
                    const env::RlStateSoa* state, int32_t arena, int32_t ep,
                    int32_t total, const char* what) {
  obs::ObsSnapshot host{};
  obs::ObsSnapshot dev{};
  obs::ObsSnapshot host_raw{};
  obs::ObsSnapshot dev_raw{};
  fill_obs_snapshot_soa(soa, state, arena, ep, total, host);
  fill_obs_snapshot_soa_device(soa, state, arena, ep, total, dev);
  fill_obs_snapshot(raw_a, state, arena, ep, total, host_raw);
  fill_obs_snapshot_device(raw_a, state, arena, ep, total, dev_raw);
  check(same_obs_snapshot(host, dev), what);
  check(same_obs_snapshot(host_raw, dev_raw), what);
  check(same_obs_snapshot(host, host_raw), what);
}

void test_obs_randomized(Rng& rng) {
  for (int32_t trial = 0; trial < 16; ++trial) {
    Arena1v1Raw raws[kCap];
    std::vector<uint32_t> arena_words;
    build_arena_words(raws, rng, arena_words);
    std::vector<uint32_t> state_words;
    randomize_state_words(state_words, rng);
    const Arena1v1Soa soa{arena_words.data(), kCap};
    const env::RlStateSoa state{state_words.data(), kCap};
    for (int32_t i = 0; i < kCap; ++i) {
      const int32_t ep = rng.int_range(-5, 5000);
      const int32_t total = rng.int_range(-5, 1000000);
      check_obs_case(raw_arena(raws[i]), soa, &state, i, ep, total,
                     "obs snapshot parity");
    }
    const int32_t i = static_cast<int32_t>(rng.next() % kCap);
    check_obs_case(raw_arena(raws[i]), soa, nullptr, i, 11, 22,
                   "obs null state parity");
    const env::RlStateSoa null_words{nullptr, kCap};
    check_obs_case(raw_arena(raws[i]), soa, &null_words, i, 3, 4,
                   "obs null state words parity");
    const env::RlStateSoa partial_state{state_words.data(), i};
    check_obs_case(raw_arena(raws[i]), soa, &partial_state, i, 5, 6,
                   "obs state arena outside capacity parity");
  }
}

void check_reward_case(const Arena1v1& raw_a, const Arena1v1Soa& soa,
                       const StepAccum* acc, const env::RlStateSoa* state,
                       int32_t arena, int32_t ep, int32_t sst,
                       const char* what) {
  reward::RewardSnapshot host{};
  reward::RewardSnapshot dev{};
  if (acc != nullptr) {
    host = build_reward_snapshot(raw_a, *acc, state, arena, ep, sst);
  } else {
    const StepAccum zero{};
    host = build_reward_snapshot(raw_a, zero, state, arena, ep, sst);
  }
  fill_reward_snapshot_soa_device(soa, acc, state, arena, ep, sst, dev);
  check(same_reward_snapshot(host, dev), what);
}

void test_reward_randomized(Rng& rng) {
  for (int32_t trial = 0; trial < 16; ++trial) {
    Arena1v1Raw raws[kCap];
    std::vector<uint32_t> arena_words;
    build_arena_words(raws, rng, arena_words);
    std::vector<uint32_t> state_words;
    randomize_state_words(state_words, rng);
    const Arena1v1Soa soa{arena_words.data(), kCap};
    const env::RlStateSoa state{state_words.data(), kCap};
    StepAccum acc{};
    for (int32_t i = 0; i < kCap; ++i) {
      randomize_accum(acc, rng);
      const int32_t ep = rng.int_range(-5, 5000);
      const int32_t sst = rng.int_range(-5, 1000);
      check_reward_case(raw_arena(raws[i]), soa, &acc, &state, i, ep, sst,
                        "reward snapshot parity");
    }
    const int32_t i = static_cast<int32_t>(rng.next() % kCap);
    randomize_accum(acc, rng);
    check_reward_case(raw_arena(raws[i]), soa, nullptr, &state, i, 17, 23,
                      "reward null acc parity");
    check_reward_case(raw_arena(raws[i]), soa, nullptr, nullptr, i, 0, 0,
                      "reward null acc and state zero");
    check_reward_case(raw_arena(raws[i]), soa, &acc, nullptr, i, 17, 23,
                      "reward null state parity");
    const env::RlStateSoa partial_state{state_words.data(), i};
    check_reward_case(raw_arena(raws[i]), soa, &acc, &partial_state, i, 4, 5,
                      "reward state arena outside capacity parity");
    const env::RlStateSoa null_words{nullptr, kCap};
    check_reward_case(raw_arena(raws[i]), soa, &acc, &null_words, i, 8, 9,
                      "reward null state words parity");
  }
}

void test_reward_null_zero(Rng& rng) {
  Arena1v1Raw raw;
  randomize_raw_arena(raw, rng);
  Arena1v1& a = raw_arena(raw);
  a.goal = 1;
  for (int32_t k = 0; k < 2; ++k) a.pickup[k] = 3;
  StepAccum zero{};
  reward::RewardSnapshot host =
      build_reward_snapshot(a, zero, nullptr, 0, 0, 0);
  std::vector<uint32_t> words(
      static_cast<size_t>((kArena1v1Words + kGuardWords) * kCap), kGuard);
  const Arena1v1Soa soa{words.data(), kCap};
  store_arena1v1(soa, 0, a);
  reward::RewardSnapshot dev{};
  fill_reward_snapshot_soa_device(soa, nullptr, nullptr, 0, 0, 0, dev);
  check(same_events(host.events, dev.events), "null acc and state events");
  check(same_history(host.history, dev.history), "null acc and state history");
  reward::RlHistory expected{};
  reward::rl_zero_history(expected);
  check(same_history(dev.history, expected), "null history is zeroed");
}

void test_history_roundtrip(Rng& rng) {
  for (int32_t trial = 0; trial < 12; ++trial) {
    std::vector<uint32_t> initial;
    randomize_state_words(initial, rng);
    for (int32_t i = 0; i < kCap; ++i) {
      const int32_t ep = rng.int_range(-4, 4000);
      const int32_t sst = rng.int_range(-4, 900);
      const env::RlStateSoa cstate{initial.data(), kCap};
      const reward::RlHistory host_load =
          load_reward_history(cstate, i, ep, sst);
      const reward::RlHistory dev_load =
          load_reward_history_soa(cstate, i, ep, sst);
      check(same_history(host_load, dev_load), "load history parity");
      reward::RlHistory hist{};
      randomize_history(hist, rng, false);
      std::vector<uint32_t> host_words = initial;
      std::vector<uint32_t> dev_words = initial;
      env::RlStateSoa host_state{host_words.data(), kCap};
      env::RlStateSoa dev_state{dev_words.data(), kCap};
      store_reward_history(host_state, i, hist);
      store_reward_history_soa(dev_state, i, hist);
      check(host_words == dev_words, "store history buffer parity");
      const reward::RlHistory roundtrip = load_reward_history_soa(
          dev_state, i, static_cast<int32_t>(hist.episode_steps),
          static_cast<int32_t>(hist.steps_since_touch));
      check(same_history(roundtrip, hist), "history roundtrip");
    }
    for (int32_t bad : {-1, kCap}) {
      const env::RlStateSoa cstate{initial.data(), kCap};
      check(same_history(load_reward_history(cstate, bad, 4, 5),
                         load_reward_history_soa(cstate, bad, 4, 5)),
            "invalid arena load history parity");
      std::vector<uint32_t> words = initial;
      env::RlStateSoa state{words.data(), kCap};
      reward::RlHistory hist{};
      randomize_history(hist, rng, true);
      store_reward_history_soa(state, bad, hist);
      check(words == initial, "invalid arena store leaves state unchanged");
    }
  }
  env::RlStateSoa null_state{};
  const reward::RlHistory zero_loaded =
      load_reward_history_soa(null_state, 0, 4, 5);
  check(zero_loaded.episode_steps == 4u && zero_loaded.steps_since_touch == 5u,
        "invalid state load counters");
  const env::RlStateSoa null_words{nullptr, kCap};
  check(same_history(load_reward_history(null_words, 0, -2, -3),
                     load_reward_history_soa(null_words, 0, -2, -3)),
        "null state words load parity");
  store_reward_history_soa(null_state, 0, reward::RlHistory{});
  std::vector<uint32_t> words;
  randomize_state_words(words, rng);
  const std::vector<uint32_t> before = words;
  env::RlStateSoa state{words.data(), kCap};
  store_reward_history_soa(state, -1, reward::RlHistory{});
  store_reward_history_soa(state, kCap, reward::RlHistory{});
  check(words == before, "invalid store guards");
}

void test_history_initialize(Rng& rng) {
  for (int32_t trial = 0; trial < 12; ++trial) {
    Arena1v1Raw raws[kCap];
    std::vector<uint32_t> arena_words;
    build_arena_words(raws, rng, arena_words);
    std::vector<uint32_t> initial;
    randomize_state_words(initial, rng);
    const Arena1v1Soa soa{arena_words.data(), kCap};
    for (int32_t i = 0; i < kCap; ++i) {
      std::vector<uint32_t> host_words = initial;
      std::vector<uint32_t> dev_words = initial;
      env::RlStateSoa host_state{host_words.data(), kCap};
      env::RlStateSoa dev_state{dev_words.data(), kCap};
      initialize_history_from_state(host_state, i, raw_arena(raws[i]));
      initialize_history_from_state_soa(dev_state, i, soa, i);
      check(host_words == dev_words, "initialize from arena state parity");
      reward::RewardSnapshot snap{};
      randomize_snapshot(snap, rng);
      host_words = initial;
      dev_words = initial;
      env::RlStateSoa host_state2{host_words.data(), kCap};
      env::RlStateSoa dev_state2{dev_words.data(), kCap};
      initialize_history_from_state(host_state2, i, snap);
      initialize_history_from_snapshot_soa(dev_state2, i, snap);
      check(host_words == dev_words, "initialize from snapshot parity");
    }
  }
  std::vector<uint32_t> words;
  randomize_state_words(words, rng);
  env::RlStateSoa state{words.data(), kCap};
  const env::Arena1v1Soa empty_arena{};
  initialize_history_from_state_soa(state, 0, empty_arena, 0);
  const reward::RlHistory zero = load_reward_history_soa(state, 0, 0, 0);
  reward::RlHistory expected{};
  reward::rl_zero_history(expected);
  check(same_history(zero, expected),
        "initialize from null arena zeros history");
}

void test_pad_table(Rng& rng) {
  const pads::PadLayout layout = pads::make_pad_layout();
  for (int32_t i = 0; i < pads::kNumPads; ++i) {
    check(same_v(device_pad_pos_uu(i), layout.pos_uu[i]), "pad position table");
    for (int32_t mode = 0; mode < 3; ++mode) {
      float cd = 0.f;
      if (mode == 1) cd = -0.f;
      if (mode == 2) cd = rng.range(0.01f, 10.f);
      obs::ObsPad pad{};
      fill_obs_pad_device(pad, i, cd);
      check(same_v(pad.pos, layout.pos_uu[i]), "pad pos");
      check(same_f(pad.cooldown, cd), "pad cooldown");
      const bool active = cd == 0.f;
      const bool big = i < 6;
      check(((pad.flags & obs::kPadFlagActive) != 0u) == active, "pad active");
      check(((pad.flags & obs::kPadFlagBig) != 0u) == big, "pad big");
      check(same_f(pad.size, big ? 1.0f : 0.12f), "pad size");
    }
  }
  Arena1v1Raw raw;
  randomize_raw_arena(raw, rng);
  Arena1v1& a = raw_arena(raw);
  for (int32_t i = 0; i < pads::kNumPads; ++i) a.pads.cooldown[i] = 0.f;
  std::vector<uint32_t> words(
      static_cast<size_t>((kArena1v1Words + kGuardWords) * kCap), kGuard);
  const Arena1v1Soa soa{words.data(), kCap};
  store_arena1v1(soa, 0, a);
  obs::ObsSnapshot host{};
  obs::ObsSnapshot dev{};
  fill_obs_snapshot_soa(soa, nullptr, 0, 1, 2, host);
  fill_obs_snapshot_soa_device(soa, nullptr, 0, 1, 2, dev);
  check(same_obs_snapshot(host, dev), "all active pads parity");
  for (int32_t i = 0; i < pads::kNumPads; ++i) {
    check((dev.pads[i].flags & obs::kPadFlagActive) != 0u, "all pads active");
  }
}

}  // namespace

int main() {
  Rng rng{0x0BADF00Du};
  test_pad_table(rng);
  test_obs_randomized(rng);
  test_reward_randomized(rng);
  test_reward_null_zero(rng);
  test_history_roundtrip(rng);
  test_history_initialize(rng);
  std::printf("rl_device tests: %d checks, %d failures\n", g_checks,
              g_failures);
  return g_failures == 0 ? 0 : 1;
}
