#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "rsc/arena_geom.h"
#include "rsc/boost_pads.h"
#include "rsc/broadphase.h"
#include "rsc/cmf.h"
#include "rsc/env_step.h"
#include "rsc/rl_host_env.h"
#include "rsc/rl_obs_lower.h"
#include "rsc/rl_reward_lower.h"
#include "rsc/rl_spec.h"

using namespace rsc;
using namespace rsc::rl;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const char* what) {
  ++g_checks;
  if (ok) return;
  ++g_failures;
  if (g_failures <= 80) std::printf("FAIL: %s\n", what);
}

void near_f(float got, float want, float tol, const char* what) {
  ++g_checks;
  if (std::fabs(got - want) <= tol) return;
  ++g_failures;
  if (g_failures <= 80) {
    std::printf("FAIL: %s got=%.9g want=%.9g\n", what, got, want);
  }
}

void expect_u32(uint32_t got, uint32_t want, const char* what) {
  check(got == want, what);
}

void expect_u64(uint64_t got, uint64_t want, const char* what) {
  ++g_checks;
  if (got == want) return;
  ++g_failures;
  if (g_failures <= 80) {
    std::printf("FAIL: %s got=%llu want=%llu\n", what,
                static_cast<unsigned long long>(got),
                static_cast<unsigned long long>(want));
  }
}

void expect_int(int64_t got, int64_t want, const char* what) {
  ++g_checks;
  if (got == want) return;
  ++g_failures;
  if (g_failures <= 80) {
    std::printf("FAIL: %s got=%lld want=%lld\n", what,
                static_cast<long long>(got), static_cast<long long>(want));
  }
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

  bool coin() { return (next() & 1u) != 0u; }
};

struct Geometry {
  ArenaGeom geom;
  Broadphase bp;
  pads::PadLayout layout;
  car::Config cfg;

  explicit Geometry(const std::vector<TriMesh>& meshes)
      : geom(build_arena_geom(meshes)),
        bp(build_broadphase(meshes)),
        layout(pads::make_pad_layout()) {}
};

StepperSpec make_raw_flat_spec() {
  StepperSpec spec;
  spec.action = make_continuous_action_spec();
  spec.obs = make_raw_flat_obs_spec();
  spec.reward = make_nexto_reward_spec();
  spec.reset = make_default_reset_spec();
  spec.ticks_per_step = 8;
  spec.max_episode_steps = 900;
  spec.max_steps_since_touch = 225;
  spec.terminate_on_goal = true;
  spec.auto_reset = true;
  return spec;
}

StepperSpec make_nexto_spec() {
  StepperSpec spec = make_raw_flat_spec();
  spec.obs = make_nexto_obs_spec();
  return spec;
}

StepperSpec make_constant_reward_spec(float weight) {
  StepperSpec spec = make_raw_flat_spec();
  spec.reward = RewardSpec{};
  spec.reward.terms.push_back(
      make_reward_term(RewardKind::kConstant, RewardTarget::kBoth, weight));
  return spec;
}

std::unique_ptr<HostRlEnv> create_env(const StepperSpec& spec,
                                      const Geometry& g,
                                      std::span<const float> table = {},
                                      bool collect = true) {
  auto created =
      HostRlEnv::create(spec, g.geom, g.bp, g.layout, g.cfg, table, collect);
  ++g_checks;
  if (created.has_value()) return std::move(*created);
  ++g_failures;
  std::printf("FAIL: create env: %s\n",
              format_spec_error(created.error()).c_str());
  return nullptr;
}

template <class T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
  if (a.size() != b.size()) return false;
  if (a.empty()) return true;
  return std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

bool same_obs_bits(const HostRlObsMap& a, const HostRlObsMap& b) {
  if (a.size() != b.size()) return false;
  for (auto ia = a.begin(), ib = b.begin(); ia != a.end(); ++ia, ++ib) {
    if (ia->first != ib->first) return false;
    if (ia->second.shape != ib->second.shape) return false;
    if (!same_bits(ia->second.data, ib->second.data)) return false;
  }
  return true;
}

bool finite_obs(const HostRlObsMap& obs) {
  for (const auto& entry : obs) {
    for (float v : entry.second.data) {
      if (!std::isfinite(v)) return false;
    }
  }
  return true;
}

bool same_f(float a, float b) {
  return std::memcmp(&a, &b, sizeof(float)) == 0;
}

bool same_v(Vec3 a, Vec3 b) {
  return same_f(a.x, b.x) && same_f(a.y, b.y) && same_f(a.z, b.z);
}

bool same_wheel(const car::Wheel& a, const car::Wheel& b) {
  return same_f(a.lat_friction, b.lat_friction) &&
         same_f(a.long_friction, b.long_friction) &&
         same_f(a.extra_pushback, b.extra_pushback);
}

bool same_car_state(const car::State& a, const car::State& b) {
  if (!same_v(a.pos, b.pos) || !same_v(a.vel, b.vel) ||
      !same_v(a.ang_vel, b.ang_vel) || !same_v(a.basis.c0, b.basis.c0) ||
      !same_v(a.basis.c1, b.basis.c1) || !same_v(a.basis.c2, b.basis.c2) ||
      a.is_on_ground != b.is_on_ground || a.has_jumped != b.has_jumped ||
      a.has_double_jumped() != b.has_double_jumped() ||
      a.has_flipped != b.has_flipped || a.is_flipping != b.is_flipping ||
      a.is_jumping != b.is_jumping || a.is_boosting() != b.is_boosting() ||
      a.is_supersonic != b.is_supersonic ||
      a.is_auto_flipping() != b.is_auto_flipping() ||
      a.world_contact != b.world_contact ||
      !same_v(a.world_normal, b.world_normal) ||
      !same_f(a.auto_flip_timer, b.auto_flip_timer) ||
      !same_f(a.auto_flip_torque_scale(), b.auto_flip_torque_scale()) ||
      a.last_jump() != b.last_jump() ||
      !same_f(a.steer_angle, b.steer_angle) ||
      !same_f(a.engine_force, b.engine_force) || !same_f(a.brake, b.brake) ||
      !same_v(a.flip_rel_torque, b.flip_rel_torque) ||
      !same_f(a.jump_time, b.jump_time) || !same_f(a.flip_time, b.flip_time) ||
      !same_f(a.air_time, b.air_time) ||
      !same_f(a.air_time_since_jump, b.air_time_since_jump) ||
      !same_f(a.boost, b.boost) ||
      !same_f(a.time_since_boosted, b.time_since_boosted) ||
      !same_f(a.boosting_time, b.boosting_time) ||
      !same_f(a.supersonic_time, b.supersonic_time) ||
      !same_f(a.handbrake_val, b.handbrake_val) ||
      a.last_extra_tick != b.last_extra_tick || a.is_demoed != b.is_demoed ||
      !same_f(a.demo_respawn_timer, b.demo_respawn_timer) ||
      a.car_contact_id != b.car_contact_id ||
      !same_f(a.car_contact_cooldown, b.car_contact_cooldown)) {
    return false;
  }
  for (int32_t w = 0; w < 4; ++w) {
    if (!same_wheel(a.wheels[w], b.wheels[w])) return false;
  }
  return true;
}

bool same_arena_bits(const env::Arena1v1& a, const env::Arena1v1& b) {
  if (!same_v(a.ball.pos, b.ball.pos) || !same_v(a.ball.vel, b.ball.vel) ||
      !same_v(a.ball.ang_vel, b.ball.ang_vel)) {
    return false;
  }
  for (int32_t k = 0; k < 2; ++k) {
    if (!same_car_state(a.cars[k], b.cars[k])) return false;
    if (a.touch[k] != b.touch[k] || a.bump[k] != b.bump[k] ||
        a.demo[k] != b.demo[k] || a.pickup[k] != b.pickup[k]) {
      return false;
    }
  }
  for (int32_t j = 0; j < pads::kNumPads; ++j) {
    if (!same_f(a.pads.cooldown[j], b.pads.cooldown[j]) ||
        a.pads.prev_locked[j] != b.pads.prev_locked[j]) {
      return false;
    }
  }
  return a.tick == b.tick && a.rng_state == b.rng_state && a.goal == b.goal;
}

std::vector<uint32_t> snapshot_rl_words(const HostRlEnv& env) {
  std::vector<uint32_t> words(static_cast<size_t>(env::soa::kRlStateWords));
  const env::RlStateSoaView view = env.rl_view();
  for (int32_t w = 0; w < env::soa::kRlStateWords; ++w) {
    words[static_cast<size_t>(w)] = view.get_word(w);
  }
  return words;
}

void check_obs_layout(const HostRlObsMap& obs,
                      const std::map<std::string, std::vector<int32_t>>& shapes,
                      const char* what) {
  check(obs.size() == shapes.size(), what);
  for (const auto& entry : shapes) {
    auto it = obs.find(entry.first);
    check(it != obs.end(), what);
    if (it == obs.end()) continue;
    check(it->second.shape == entry.second, what);
    int64_t numel = 1;
    for (int32_t dim : entry.second) numel *= dim;
    expect_int(static_cast<int64_t>(it->second.data.size()), numel, what);
    check(finite_obs(HostRlObsMap{{entry.first, it->second}}), what);
  }
}

void check_raw_shapes(const HostRlObsMap& obs, const char* what) {
  check_obs_layout(obs, {{"raw_flat", {2, 81}}}, what);
}

void check_nexto_shapes(const HostRlObsMap& obs, const char* what) {
  check_obs_layout(obs, {{"q", {2, 32}}, {"kv", {2, 37, 24}}}, what);
}

void check_nexto_origin(const HostRlObsMap& obs, const char* what) {
  auto it = obs.find("kv");
  if (it == obs.end() || it->second.data.size() != 2u * 37u * 24u) {
    check(false, what);
    return;
  }
  for (int32_t p = 0; p < 2; ++p) {
    const size_t base =
        static_cast<size_t>(p) * 37u * 24u + static_cast<size_t>(p) * 24u;
    near_f(it->second.data[base + 5], 0.f, 1e-4f, what);
    near_f(it->second.data[base + 6], 0.f, 1e-4f, what);
    near_f(it->second.data[base + 7], 0.f, 1e-4f, what);
  }
}

void check_q_history(const HostRlObsMap& obs, const float actions[2][8],
                     const char* what) {
  auto it = obs.find("q");
  if (it == obs.end() || it->second.data.size() != 64u) {
    check(false, what);
    return;
  }
  for (int32_t p = 0; p < 2; ++p) {
    for (int32_t c = 0; c < 8; ++c) {
      const float got = it->second.data[static_cast<size_t>(p * 32 + 24 + c)];
      const float want = actions[p][c];
      check(std::memcmp(&got, &want, sizeof(float)) == 0, what);
    }
  }
}

void check_q_history_zero(const HostRlObsMap& obs, const char* what) {
  const float zeros[2][8] = {};
  check_q_history(obs, zeros, what);
}

std::optional<HostRlObsMap> reference_obs(const StepperSpec& spec,
                                          const env::Arena1v1& a,
                                          const std::vector<uint32_t>& words,
                                          int32_t episode_steps,
                                          int32_t total_steps) {
  auto lowered = lower_obs_spec(spec.obs);
  if (!lowered) return std::nullopt;
  env::RlStateSoa state{const_cast<uint32_t*>(words.data()), 1};
  obs::ObsSnapshot snapshot{};
  fill_obs_snapshot(a, &state, 0, episode_steps, total_steps, snapshot);
  HostRlObsMap out;
  std::vector<obs::ObsOutputView> views(lowered->outputs.size());
  for (size_t i = 0; i < lowered->outputs.size(); ++i) {
    const LoweredObsOutput& desc = lowered->outputs[i];
    HostRlObs& tensor = out[lowered->output_names[i]];
    tensor.shape.assign(desc.sizes, desc.sizes + desc.rank);
    tensor.data.assign(static_cast<size_t>(desc.env_elements), 0.f);
    const int32_t width = static_cast<int32_t>(desc.per_player_elements);
    views[i].data = tensor.data.data();
    views[i].width = width;
    views[i].player_stride = desc.scope_players == 2 ? width : 0;
  }
  obs::evaluate_obs_spec(lowered->view(), snapshot, views.data(),
                         static_cast<int32_t>(views.size()));
  return out;
}

void random_actions(Rng& rng, float out[2][8]) {
  for (int32_t p = 0; p < 2; ++p) {
    out[p][0] = rng.range(-1.f, 1.f);
    out[p][1] = rng.range(-1.f, 1.f);
    out[p][2] = rng.range(-1.f, 1.f);
    out[p][3] = rng.range(-1.f, 1.f);
    out[p][4] = rng.range(-1.f, 1.f);
    out[p][5] = rng.coin() ? 1.f : 0.f;
    out[p][6] = rng.coin() ? 1.f : 0.f;
    out[p][7] = rng.coin() ? 1.f : 0.f;
  }
}

std::span<const float> action_span(const float actions[2][8]) {
  return std::span<const float>(&actions[0][0], 16u);
}

void test_shapes_origin_history(const Geometry& g) {
  StepperSpec spec = make_nexto_spec();
  spec.ticks_per_step = 4;
  spec.max_episode_steps = 200;
  spec.max_steps_since_touch = 0;
  auto env = create_env(spec, g);
  if (!env) return;
  check(env->reset(1234u).has_value(), "reset ok");
  check_nexto_shapes(env->obs(), "reset nexto shapes finite");
  check_nexto_origin(env->obs(), "reset self origin");
  check_q_history_zero(env->obs(), "reset history zero");
  Rng rng{0x13579bdfu};
  float actions[2][8];
  for (int32_t step = 0; step < 5; ++step) {
    random_actions(rng, actions);
    auto res = env->step(action_span(actions));
    check(res.has_value(), "history step ok");
    if (!res) return;
    check(!res->done, "history step not done");
    check_nexto_shapes(res->obs, "step nexto shapes finite");
    check_nexto_origin(res->obs, "step self origin");
    check_q_history(res->obs, actions, "prev action lag zero");
    expect_int(env->rl_view().episode_steps(), step + 1, "episode steps");
  }
  check(env->reset(99u).has_value(), "second reset ok");
  check_q_history_zero(env->obs(), "reset clears history");
  const env::RlStateSoaView view = env->rl_view();
  for (int32_t p = 0; p < 2; ++p) {
    for (int32_t c = 0; c < 8; ++c) {
      check(view.prev_action(p, 0, c) == 0.f, "reset prev action zero");
    }
  }
  expect_int(view.episode_steps(), 0, "reset episode steps zero");
  expect_int(view.steps_since_touch(), 0, "reset touch steps zero");
  expect_u32(view.episode_count(), 0u, "reset episode count zero");
  for (int32_t p = 0; p < 2; ++p) {
    check(view.prev_boost(p) == env->arena().cars[p].boost,
          "reset prev boost initialized");
  }
}

void test_goal_near_threshold(const Geometry& g) {
  StepperSpec spec = make_raw_flat_spec();
  auto env = create_env(spec, g);
  if (!env) return;
  check(env->reset(7u).has_value(), "goal reset");
  env::Arena1v1 scene = env->arena();
  scene.ball.pos = {0.f, (5124.25f + 91.25f - 1.f) * kUuToBt, 600.f * kUuToBt};
  scene.ball.vel = {0.f, 900.f * kUuToBt, 0.f};
  scene.ball.ang_vel = {};
  check(env->set_state(scene).has_value(), "goal set state");
  const env::Arena1v1 pre = env->arena();
  const std::vector<uint32_t> pre_words = snapshot_rl_words(*env);
  const int32_t pre_ep = env->rl_view().episode_steps();
  const env::Arena1v1 post = [&]() {
    env::Arena1v1 a = pre;
    env::clear_1v1_events(a);
    StepAccum acc{};
    clear_step_accum(acc);
    car::Controls controls[2] = {};
    (void)step_cold_progress(a, controls, env->shared(), spec.ticks_per_step,
                             acc);
    return a;
  }();
  float actions[2][8] = {};
  auto res = env->step(action_span(actions));
  check(res.has_value(), "goal step ok");
  if (!res) return;
  check(res->terminated && !res->truncated && res->done, "goal flags");
  check(res->reward[0] > 10.f && res->reward[0] < 10.5f,
        "goal blue reward includes goal 10 plus velocity");
  check(res->reward[1] < -10.f && res->reward[1] > -10.5f,
        "goal orange reward includes -10 minus velocity");
  near_f(res->reward[0] + res->reward[1], 0.f, 1e-4f, "goal reward zero sum");
  check(res->terminal_obs.has_value(), "goal terminal obs present");
  if (res->terminal_obs) {
    auto want = reference_obs(spec, post, pre_words, pre_ep,
                              static_cast<int32_t>(post.tick));
    check(want.has_value(), "goal reference obs ok");
    if (want)
      check(same_obs_bits(*res->terminal_obs, *want),
            "terminal obs pre-reset and pre-finalize history");
    auto timg = res->terminal_obs->find("raw_flat");
    check(timg != res->terminal_obs->end(), "terminal raw_flat present");
    if (timg != res->terminal_obs->end() && timg->second.data.size() == 162u) {
      check(std::fabs(timg->second.data[1]) > 5215.f, "terminal ball at goal");
    }
  }
  check(res->obs.at("raw_flat").data[1] == 0.f, "post-reset ball y zero");
  near_f(res->obs.at("raw_flat").data[2], 92.75f, 1e-4f,
         "post-reset ball kickoff z");
  check(env->arena().goal == 0, "auto reset cleared goal");
  expect_int(env->rl_view().episode_steps(), 0, "terminal reset episode");
  expect_u32(env->rl_view().episode_count(), 1u, "terminal episode count");
  uint32_t seed_state = 1u;
  const uint32_t want_seed = env::xorshift32(seed_state);
  expect_u32(env->rl_view().rng_state(), want_seed != 0u ? want_seed : 1u,
             "goal next seed from zero stored");
  const HostRlStats stats = env->pop_stats();
  expect_u64(stats.steps, 1u, "goal stats steps");
  expect_u64(stats.terminated, 1u, "goal stats terminated");
  expect_u64(stats.truncated, 0u, "goal stats truncated");
  expect_u64(stats.resets, 1u, "goal stats resets");
  expect_u64(stats.ticks, 1u, "goal stats early stop ticks");
  expect_u64(env->stats().steps, 0u, "pop stats clears");
}

void test_episode_truncation(const Geometry& g) {
  StepperSpec spec = make_constant_reward_spec(2.5f);
  spec.max_episode_steps = 1;
  spec.ticks_per_step = 8;
  auto env = create_env(spec, g);
  if (!env) return;
  check(env->reset(42u).has_value(), "trunc reset");
  float actions[2][8] = {};
  auto res = env->step(action_span(actions));
  check(res.has_value(), "trunc step ok");
  if (!res) return;
  check(!res->terminated && res->truncated && res->done, "trunc flags");
  check(res->truncated_by_steps && !res->truncated_by_touch,
        "trunc by steps only");
  near_f(res->reward[0], 2.5f, 1e-6f, "trunc reward blue");
  near_f(res->reward[1], 2.5f, 1e-6f, "trunc reward orange");
  check(res->terminal_obs.has_value(), "trunc terminal obs present");
  expect_int(env->rl_view().episode_steps(), 0, "trunc reset episode steps");
  expect_u32(env->rl_view().episode_count(), 1u, "trunc episode count");
  const HostRlStats stats = env->pop_stats();
  expect_u64(stats.steps, 1u, "trunc stats steps");
  expect_u64(stats.truncated, 1u, "trunc stats truncated");
  expect_u64(stats.terminated, 0u, "trunc stats terminated");
  expect_u64(stats.resets, 1u, "trunc stats resets");
  expect_u64(stats.ticks, 8u, "trunc stats ticks");
  spec.max_episode_steps = 2;
  auto env2 = create_env(spec, g);
  if (!env2) return;
  check(env2->reset(42u).has_value(), "two-step reset");
  auto first = env2->step(action_span(actions));
  check(first.has_value() && !first->done, "episode step one alive");
  if (first && !first->done) {
    expect_int(env2->rl_view().episode_steps(), 1, "episode step one count");
    check(!first->terminal_obs.has_value(), "non-done terminal absent");
  }
  auto second = env2->step(action_span(actions));
  check(second.has_value() && second->truncated && second->done,
        "episode step two truncated");
  const HostRlStats stats2 = env2->stats();
  expect_u64(stats2.steps, 2u, "two-step stats steps");
  expect_u64(stats2.truncated, 1u, "two-step stats truncated");
  expect_u64(stats2.resets, 1u, "two-step stats resets");
  expect_u64(stats2.ticks, 16u, "two-step stats ticks");
}

void test_timeout_truncation(const Geometry& g) {
  StepperSpec spec = make_raw_flat_spec();
  spec.ticks_per_step = 4;
  spec.max_steps_since_touch = 3;
  spec.max_episode_steps = 900;
  auto env = create_env(spec, g);
  if (!env) return;
  check(env->reset(15u).has_value(), "timeout reset");
  float actions[2][8] = {};
  for (int32_t step = 1; step <= 3; ++step) {
    auto res = env->step(action_span(actions));
    check(res.has_value(), "timeout step ok");
    if (!res) return;
    check(finite_obs(res->obs), "timeout obs finite");
    check(std::isfinite(res->reward[0]) && std::isfinite(res->reward[1]),
          "timeout reward finite");
    if (step < 3) {
      check(!res->done, "timeout not done early");
      expect_int(env->rl_view().steps_since_touch(), step,
                 "steps since touch increments");
    } else {
      check(!res->terminated && res->truncated && res->done,
            "timeout truncated");
      check(res->truncated_by_touch && !res->truncated_by_steps,
            "timeout touch flag");
    }
  }
  expect_int(env->rl_view().steps_since_touch(), 0, "timeout reset touch");
  expect_int(env->rl_view().episode_steps(), 0, "timeout reset episode");
  expect_u32(env->rl_view().episode_count(), 1u, "timeout episode count");
  const HostRlStats stats = env->stats();
  expect_u64(stats.steps, 3u, "timeout stats steps");
  expect_u64(stats.truncated, 1u, "timeout stats truncated");
  expect_u64(stats.resets, 1u, "timeout stats resets");
  expect_u64(stats.ticks, 12u, "timeout stats ticks");
}

void check_episode_random(const Geometry& g, bool discrete) {
  StepperSpec spec = discrete ? make_raw_flat_spec() : make_nexto_spec();
  spec.ticks_per_step = 4;
  spec.max_episode_steps = 12;
  spec.max_steps_since_touch = 8;
  const float table[6][8] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
                             {1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
                             {1.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f},
                             {-1.f, -1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f},
                             {1.f, 0.5f, 1.f, 0.f, 0.f, 1.f, 1.f, 0.f},
                             {-0.5f, 0.2f, -1.f, 1.f, -1.f, 0.f, 0.f, 1.f}};
  if (discrete) {
    spec.action = make_discrete_lookup_action_spec(6);
  }
  auto env = create_env(spec, g,
                        discrete ? std::span<const float>(&table[0][0], 48u)
                                 : std::span<const float>());
  if (!env) return;
  Rng rng{discrete ? 0x55aa1234u : 0x1234abcdu};
  int32_t dones = 0;
  for (int32_t episode = 0; episode < 6; ++episode) {
    check(env->reset(static_cast<uint32_t>(100 + episode)).has_value(),
          "random reset ok");
    for (int32_t step = 0; step < 12; ++step) {
      float actions[2][8];
      int32_t indices[2] = {};
      if (discrete) {
        indices[0] = static_cast<int32_t>(rng.next() % 6u);
        indices[1] = static_cast<int32_t>(rng.next() % 6u);
        actions[0][0] = 0.f;
        for (int32_t c = 0; c < 8; ++c) {
          actions[0][c] = table[indices[0]][c];
          actions[1][c] = table[indices[1]][c];
        }
        auto res = env->step_discrete(indices);
        check(res.has_value(), "discrete random step ok");
        if (!res) return;
        check_raw_shapes(res->obs, "discrete random shapes finite");
        check(std::isfinite(res->reward[0]) && std::isfinite(res->reward[1]),
              "discrete random reward finite");
        check(!(res->terminated && res->truncated), "discrete flags exclusive");
        check(res->done == (res->terminated || res->truncated),
              "discrete done flag");
        if (res->done) {
          ++dones;
          check(res->terminal_obs.has_value(),
                "discrete done terminal obs present");
          expect_int(env->rl_view().episode_steps(), 0,
                     "discrete reset episode steps");
          break;
        }
      } else {
        random_actions(rng, actions);
        auto res = env->step(action_span(actions));
        check(res.has_value(), "continuous random step ok");
        if (!res) return;
        check_nexto_shapes(res->obs, "continuous random shapes finite");
        check_nexto_origin(res->obs, "continuous random self origin");
        check(std::isfinite(res->reward[0]) && std::isfinite(res->reward[1]),
              "continuous random reward finite");
        check(!(res->terminated && res->truncated), "continuous flags excl");
        check(res->done == (res->terminated || res->truncated),
              "continuous done flag");
        if (res->done) {
          ++dones;
          check_q_history_zero(res->obs, "continuous done history reset");
          check(res->terminal_obs.has_value(),
                "continuous done terminal obs present");
          expect_int(env->rl_view().episode_steps(), 0,
                     "continuous reset episode steps");
          break;
        }
        check_q_history(res->obs, actions, "continuous random prev action");
      }
    }
  }
  check(dones == 6, "random episodes auto-reset all");
  const HostRlStats stats = env->stats();
  expect_u64(stats.resets, 6u, "random stats resets");
  check(stats.steps >= 6u, "random stats steps present");
  check(stats.ticks >= stats.steps && stats.ticks <= stats.steps * 4u,
        "random stats ticks range");
}

void test_randomized_episodes(const Geometry& g) {
  check_episode_random(g, false);
  check_episode_random(g, true);
}

void check_parity_step(HostRlEnv& cont, HostRlEnv& disc, Rng& rng,
                       const float table[5][8], int32_t tick_arg,
                       const char* what) {
  int32_t idx0 = static_cast<int32_t>(rng.next() % 5u);
  int32_t idx1 = static_cast<int32_t>(rng.next() % 5u);
  float actions[2][8];
  for (int32_t c = 0; c < 8; ++c) {
    actions[0][c] = table[idx0][c];
    actions[1][c] = table[idx1][c];
  }
  int32_t indices[2] = {idx0, idx1};
  auto rc = cont.step(action_span(actions), tick_arg);
  auto rd = disc.step_discrete(indices, tick_arg);
  check(rc.has_value() && rd.has_value(), what);
  if (!rc || !rd) return;
  check(same_obs_bits(rc->obs, rd->obs), what);
  check(same_bits(std::vector<float>(rc->reward.begin(), rc->reward.end()),
                  std::vector<float>(rd->reward.begin(), rd->reward.end())),
        what);
  check(rc->terminated == rd->terminated && rc->truncated == rd->truncated &&
            rc->done == rd->done,
        what);
  check(rc->truncated_by_touch == rd->truncated_by_touch &&
            rc->truncated_by_steps == rd->truncated_by_steps,
        what);
  check(rc->terminal_obs.has_value() == rd->terminal_obs.has_value(), what);
  if (rc->terminal_obs && rd->terminal_obs) {
    check(same_obs_bits(*rc->terminal_obs, *rd->terminal_obs), what);
  }
  check(same_arena_bits(cont.arena(), disc.arena()), what);
  check(snapshot_rl_words(cont) == snapshot_rl_words(disc), what);
}

void test_action_decode_parity(const Geometry& g) {
  const float table[5][8] = {
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.2f, 0.4f, 0.9f},
      {1.f, 0.5f, 0.f, 0.f, 0.f, 0.7f, 0.6f, 0.1f},
      {1.f, -0.5f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f},
      {-1.f, 0.f, 1.f, 0.f, 0.f, 1.f, 0.f, 0.f},
      {0.25f, 0.75f, -1.f, 0.5f, -0.5f, 0.5f, 0.5f, 0.5f}};
  StepperSpec cont_spec = make_raw_flat_spec();
  cont_spec.max_episode_steps = 10;
  cont_spec.max_steps_since_touch = 6;
  StepperSpec disc_spec = cont_spec;
  disc_spec.action = make_discrete_lookup_action_spec(5);
  auto cont = create_env(cont_spec, g);
  auto disc =
      create_env(disc_spec, g, std::span<const float>(&table[0][0], 40u));
  if (!cont || !disc) return;
  check(cont->reset(777u).has_value(), "parity cont reset");
  check(disc->reset(777u).has_value(), "parity disc reset");
  check(same_obs_bits(cont->obs(), disc->obs()), "parity reset obs");
  check(same_arena_bits(cont->arena(), disc->arena()), "parity reset arena");
  Rng rng{0xfeedfaceu};
  for (int32_t step = 0; step < 25; ++step) {
    const int32_t tick_arg = step % 3 == 0 ? 3 : -1;
    check_parity_step(*cont, *disc, rng, table, tick_arg,
                      "continuous discrete action parity");
  }
  expect_u64(cont->stats().steps, 25u, "parity steps");
  expect_u64(disc->stats().steps, 25u, "parity disc steps");
  check(cont->stats().ticks == disc->stats().ticks, "parity tick counts");
}

void test_action_validation(const Geometry& g) {
  StepperSpec cont_spec = make_raw_flat_spec();
  auto cont = create_env(cont_spec, g);
  if (!cont) return;
  float actions[2][8] = {};
  int32_t indices[2] = {0, 0};
  auto wrong_discrete = cont->step_discrete(indices);
  check(!wrong_discrete.has_value() &&
            wrong_discrete.error().code == SpecErrorCode::kInvalidActionKind,
        "continuous rejects discrete action");
  std::array<float, 8> dummy_table{};
  auto bad_table = cont->set_action_table(dummy_table);
  check(!bad_table.has_value() &&
            bad_table.error().code == SpecErrorCode::kInvalidActionKind,
        "continuous rejects nonempty table");
  check(!cont->step(action_span(actions), 0).has_value(),
        "zero ticks rejected");
  check(!cont->step(action_span(actions), 256).has_value(),
        "ticks above 255 rejected");
  check(cont->reset(1u).has_value(), "validation reset");
  const env::Arena1v1 before = cont->arena();
  const std::vector<uint32_t> words_before = snapshot_rl_words(*cont);
  auto bad_ticks = cont->step(action_span(actions), 0);
  check(!bad_ticks.has_value() &&
            bad_ticks.error().code == SpecErrorCode::kInvalidTicksPerStep,
        "bad ticks error code");
  check(same_arena_bits(before, cont->arena()), "bad ticks no mutation");
  check(snapshot_rl_words(*cont) == words_before, "bad ticks rl no mutation");
  StepperSpec disc_spec = make_raw_flat_spec();
  disc_spec.action = make_discrete_lookup_action_spec(2);
  const float small_table[16] = {};
  auto disc =
      create_env(disc_spec, g, std::span<const float>(small_table, 16u));
  if (!disc) return;
  auto wrong_cont = disc->step(action_span(actions));
  check(!wrong_cont.has_value() &&
            wrong_cont.error().code == SpecErrorCode::kInvalidActionKind,
        "discrete rejects continuous action");
  check(disc->reset(2u).has_value(), "disc validation reset");
  const env::Arena1v1 dbefore = disc->arena();
  int32_t bad_idx[2] = {2, 0};
  auto oor = disc->step_discrete(bad_idx);
  check(!oor.has_value() &&
            oor.error().code == SpecErrorCode::kActionIndexOutOfRange,
        "discrete out of range rejected");
  int32_t neg_idx[2] = {-1, 0};
  auto oneg = disc->step_discrete(neg_idx);
  check(!oneg.has_value() &&
            oneg.error().code == SpecErrorCode::kActionIndexOutOfRange,
        "discrete negative rejected");
  check(same_arena_bits(dbefore, disc->arena()), "bad index no mutation");
  StepperSpec bad_rows = disc_spec;
  bad_rows.action = make_discrete_lookup_action_spec(0);
  auto bad_spec = HostRlEnv::create(bad_rows, g.geom, g.bp, g.layout, g.cfg);
  check(!bad_spec.has_value() &&
            bad_spec.error().code == SpecErrorCode::kActionRowsOutOfRange,
        "discrete zero rows spec rejected");
  auto short_table = HostRlEnv::create(disc_spec, g.geom, g.bp, g.layout, g.cfg,
                                       std::span<const float>(small_table, 8u));
  check(!short_table.has_value() &&
            short_table.error().code == SpecErrorCode::kActionTableTooSmall,
        "short action table rejected");
}

void test_determinism(const Geometry& g) {
  StepperSpec spec = make_nexto_spec();
  spec.ticks_per_step = 4;
  spec.max_episode_steps = 5;
  spec.max_steps_since_touch = 4;
  auto a = create_env(spec, g);
  auto b = create_env(spec, g);
  auto c = create_env(spec, g);
  if (!a || !b || !c) return;
  const uint32_t seed = 987654321u;
  check(a->reset(seed).has_value() && b->reset(seed).has_value() &&
            c->reset(seed).has_value(),
        "determinism resets");
  check(same_obs_bits(a->obs(), b->obs()), "same seed reset obs");
  check(same_arena_bits(a->arena(), b->arena()), "same seed reset arena");
  Rng actions_rng{0xabcdef01u};
  Rng reset_probe{0xabcdef01u};
  int32_t done_count = 0;
  for (int32_t step = 0; step < 30; ++step) {
    float actions[2][8];
    random_actions(actions_rng, actions);
    (void)reset_probe.next();
    auto ra = a->step(action_span(actions));
    auto rb = b->step(action_span(actions));
    auto rc = c->step(action_span(actions));
    check(ra.has_value() && rb.has_value() && rc.has_value(),
          "determinism step ok");
    if (!ra || !rb || !rc) return;
    check(same_obs_bits(ra->obs, rb->obs), "determinism obs parity");
    check(same_obs_bits(ra->obs, rc->obs), "determinism fresh replay obs");
    check(same_bits(std::vector<float>(ra->reward.begin(), ra->reward.end()),
                    std::vector<float>(rb->reward.begin(), rb->reward.end())),
          "determinism reward parity");
    check(ra->reward == rc->reward, "determinism fresh reward");
    check(ra->terminated == rb->terminated && ra->done == rb->done &&
              rb->done == rc->done,
          "determinism flags parity");
    check(ra->terminal_obs.has_value() == rb->terminal_obs.has_value() &&
              rb->terminal_obs.has_value() == rc->terminal_obs.has_value(),
          "determinism terminal presence");
    if (ra->terminal_obs && rb->terminal_obs && rc->terminal_obs) {
      check(same_obs_bits(*ra->terminal_obs, *rb->terminal_obs),
            "determinism terminal parity");
      check(same_obs_bits(*ra->terminal_obs, *rc->terminal_obs),
            "determinism fresh terminal");
    }
    check(same_arena_bits(a->arena(), b->arena()), "determinism arena parity");
    check(same_arena_bits(a->arena(), c->arena()), "determinism fresh arena");
    check(snapshot_rl_words(*a) == snapshot_rl_words(*b),
          "determinism rl state parity");
    check(snapshot_rl_words(*a) == snapshot_rl_words(*c),
          "determinism fresh rl state");
    if (ra->done) ++done_count;
  }
  check(done_count >= 6, "determinism exercises auto resets");
  check(a->stats().steps == 30u && b->stats().steps == 30u &&
            c->stats().steps == 30u,
        "determinism stats steps");
  check(a->stats().resets == b->stats().resets &&
            b->stats().resets == c->stats().resets &&
            a->stats().resets == static_cast<uint64_t>(done_count),
        "determinism stats resets");
  check(a->stats().ticks == b->stats().ticks &&
            b->stats().ticks == c->stats().ticks,
        "determinism stats ticks");
}

void test_stats_pop_and_explicit_reset(const Geometry& g) {
  StepperSpec spec = make_constant_reward_spec(1.25f);
  spec.ticks_per_step = 3;
  spec.max_episode_steps = 2;
  spec.max_steps_since_touch = 10;
  auto env = create_env(spec, g);
  if (!env) return;
  float actions[2][8] = {};
  check(env->reset(11u).has_value(), "stats reset one");
  auto s1 = env->step(action_span(actions));
  check(s1.has_value() && !s1->done, "stats step one");
  check(env->reset(12u).has_value(), "stats explicit reset");
  check(env->stats().steps == 1u && env->stats().resets == 0u,
        "explicit reset not counted");
  expect_int(env->rl_view().episode_steps(), 0, "explicit reset episode");
  expect_u32(env->rl_view().episode_count(), 0u, "explicit reset count");
  auto s2 = env->step(action_span(actions));
  auto s3 = env->step(action_span(actions));
  check(s2.has_value() && !s2->done, "stats step two alive");
  check(s3.has_value() && s3->truncated && s3->done, "stats step three done");
  auto s4 = env->step(action_span(actions));
  check(s4.has_value() && !s4->done, "stats step four after auto reset");
  near_f(s4->reward[0], 1.25f, 1e-6f, "stats reward after reset");
  const HostRlStats stats = env->pop_stats();
  expect_u64(stats.steps, 4u, "stats pop steps");
  expect_u64(stats.terminated, 0u, "stats pop terminated");
  expect_u64(stats.truncated, 1u, "stats pop truncated");
  expect_u64(stats.resets, 1u, "stats pop resets");
  expect_u64(stats.ticks, 12u, "stats pop ticks");
  expect_u64(env->stats().steps, 0u, "stats pop zero steps");
  expect_u64(env->stats().ticks, 0u, "stats pop zero ticks");
}

void test_set_state_variants(const Geometry& g) {
  StepperSpec spec = make_raw_flat_spec();
  auto env = create_env(spec, g);
  if (!env) return;
  check(env->reset(31u).has_value(), "set_state reset");
  env::Arena1v1 custom = env->arena();
  custom.ball.pos = {300.f * kUuToBt, -200.f * kUuToBt, 400.f * kUuToBt};
  custom.ball.vel = {100.f * kUuToBt, 50.f * kUuToBt, -20.f * kUuToBt};
  custom.cars[0].pos = {-100.f * kUuToBt, 200.f * kUuToBt, 17.f * kUuToBt};
  custom.cars[1].pos = {900.f * kUuToBt, 300.f * kUuToBt, 17.f * kUuToBt};
  custom.cars[0].boost = 77.f;
  custom.goal = 1;
  custom.touch[0] = 5;
  check(env->set_state(custom).has_value(), "full set_state ok");
  check(same_arena_bits(env->arena(), custom), "full set_state copies arena");
  check(env->rl_view().rng_state() == 0u, "full set_state clears rng");
  expect_u32(env->rl_view().episode_count(), 0u, "full set_state clears count");
  for (int32_t p = 0; p < 2; ++p) {
    for (int32_t c = 0; c < 8; ++c) {
      check(env->rl_view().prev_action(p, 0, c) == 0.f,
            "full set_state clears prev actions");
    }
    check(env->rl_view().prev_boost(p) == custom.cars[p].boost,
          "full set_state prev boost");
  }
  const std::vector<float>& raw = env->obs().at("raw_flat").data;
  near_f(raw[0], 300.f, 1e-4f, "full set_state obs ball x");
  near_f(raw[2], 400.f, 1e-4f, "full set_state obs ball z");
  std::array<float, 9> ball{};
  std::array<float, 40> cars{};
  const env::Arena1v1& s = custom;
  ball[0] = s.ball.pos.x * kBtToUu;
  ball[1] = s.ball.pos.y * kBtToUu;
  ball[2] = s.ball.pos.z * kBtToUu;
  ball[3] = s.ball.vel.x * kBtToUu;
  ball[4] = s.ball.vel.y * kBtToUu;
  ball[5] = s.ball.vel.z * kBtToUu;
  ball[6] = s.ball.ang_vel.x;
  ball[7] = s.ball.ang_vel.y;
  ball[8] = s.ball.ang_vel.z;
  for (int32_t k = 0; k < 2; ++k) {
    const car::State& c = s.cars[k];
    float* out = cars.data() + static_cast<size_t>(k) * 20u;
    out[0] = c.pos.x * kBtToUu;
    out[1] = c.pos.y * kBtToUu;
    out[2] = c.pos.z * kBtToUu;
    out[3] = c.vel.x * kBtToUu;
    out[4] = c.vel.y * kBtToUu;
    out[5] = c.vel.z * kBtToUu;
    out[6] = c.ang_vel.x;
    out[7] = c.ang_vel.y;
    out[8] = c.ang_vel.z;
    out[9] = c.basis.c0.x;
    out[10] = c.basis.c0.y;
    out[11] = c.basis.c0.z;
    out[12] = c.basis.c1.x;
    out[13] = c.basis.c1.y;
    out[14] = c.basis.c1.z;
    out[15] = c.basis.c2.x;
    out[16] = c.basis.c2.y;
    out[17] = c.basis.c2.z;
    out[18] = c.boost;
    out[19] = c.demo_respawn_timer;
  }
  cars[3] = 2300.f;
  cars[4] = 0.f;
  cars[5] = 0.f;
  cars[23] = 100.f;
  cars[24] = 0.f;
  cars[25] = 0.f;
  std::array<int32_t, 2> flags = {env::kFlagOnGround | env::kFlagHasJumped |
                                      env::kFlagIsFlipping | env::kFlagIsDemoed,
                                  env::kFlagHasJumped | env::kFlagWorldContact};
  std::array<float, 34> pads{};
  for (int32_t j = 0; j < 34; ++j) pads[static_cast<size_t>(j)] = 0.25f + j;
  check(env->set_state(ball, cars, flags, pads).has_value(),
        "partial set_state ok");
  near_f(env->arena().ball.pos.x * kBtToUu, ball[0], 1e-4f, "partial ball pos");
  near_f(env->arena().cars[0].pos.y * kBtToUu, cars[1], 1e-4f,
         "partial car pos");
  check(env->arena().cars[0].is_on_ground && env->arena().cars[0].has_jumped &&
            env->arena().cars[0].is_flipping &&
            env->arena().cars[0].is_demoed &&
            !env->arena().cars[0].world_contact,
        "partial car flags set");
  check(env->arena().cars[1].has_jumped && env->arena().cars[1].world_contact &&
            !env->arena().cars[1].is_on_ground,
        "partial car flags second");
  check(env->arena().pads.cooldown[0] == 0.25f &&
            env->arena().pads.cooldown[33] == 33.25f &&
            env->arena().pads.prev_locked[0] == 0,
        "partial pads set");
  check(env->arena().goal == 0 && env->arena().touch[0] == 0,
        "partial clears events");
  near_f(env->obs().at("raw_flat").data[0], ball[0], 1e-4f,
         "partial obs ball x");
  std::array<float, 8> short_ball{};
  auto bad = env->set_state(short_ball, cars);
  check(!bad.has_value() && bad.error().code == SpecErrorCode::kNullOutput,
        "partial bad ball length");
  check(env->set_state(ball, cars).has_value(), "partial no flags ok");
  check(
      env->arena().cars[0].is_supersonic && !env->arena().cars[1].is_supersonic,
      "partial auto supersonic");
}

void test_terminal_disabled(const Geometry& g) {
  StepperSpec spec = make_constant_reward_spec(1.f);
  spec.max_episode_steps = 1;
  spec.ticks_per_step = 2;
  auto env = create_env(spec, g, {}, false);
  if (!env) return;
  check(env->reset(3u).has_value(), "terminal disabled reset");
  float actions[2][8] = {};
  auto res = env->step(action_span(actions));
  check(res.has_value() && res->truncated && res->done,
        "terminal disabled trunc");
  if (res) check(!res->terminal_obs.has_value(), "terminal disabled absent");
}

void test_seed_reset_semantics(const Geometry& g) {
  StepperSpec spec = make_raw_flat_spec();
  auto env = create_env(spec, g);
  if (!env) return;
  check(env->reset(123u).has_value(), "seed reset ok");
  const uint32_t mixed = 123u ^ 0x9e3779b9u;
  expect_u32(env->rl_view().rng_state(), mixed, "reset mixed seed");
  expect_u32(env->rl_view().episode_count(), 0u, "reset zero episode count");
  env::Arena1v1 expected;
  env::reset_1v1_kickoff(expected, mixed);
  check(env->reset(123u, true).has_value(), "force kickoff reset ok");
  check(same_arena_bits(env->arena(), expected), "force kickoff arena exact");
  expect_u32(env->rl_view().rng_state(), mixed, "force kickoff rl rng");
  for (int32_t p = 0; p < 2; ++p) {
    for (int32_t c = 0; c < 8; ++c) {
      check(env->rl_view().prev_action(p, 0, c) == 0.f,
            "force kickoff history zero");
    }
  }
  check(env->reset(0u).has_value(), "zero seed reset ok");
  expect_u32(env->rl_view().rng_state(), 0x9e3779b9u,
             "zero seed normalized mixed nonzero");
  expect_int(env->rl_view().episode_steps(), 0, "zero seed episode steps");
}

ObsSpec make_frame_spec() {
  ObsSpec spec;
  const std::array<const char*, 5> names = {"world", "mirror", "local", "yaw",
                                            "anchor"};
  const std::array<ObsFrame, 5> frames = {
      ObsFrame::kWorld, ObsFrame::kTeamMirror, ObsFrame::kCarLocal3D,
      ObsFrame::kYawLocal2D, ObsFrame::kAnchorRelative};
  for (size_t i = 0; i < names.size(); ++i) {
    spec.outputs.push_back(make_output_spec(names[i], OutputLayout::kScalarFlat,
                                            make_output_dimension({2, 3})));
    ScalarBlockSection section;
    section.output_id = static_cast<int32_t>(i);
    section.start_offset = 0;
    section.scope = PlayerScope::kPerPlayer;
    section.team_mirror = frames[i] == ObsFrame::kTeamMirror;
    section.frame = frames[i];
    section.anchor = AnchorKind::kBall;
    if (frames[i] == ObsFrame::kWorld || frames[i] == ObsFrame::kTeamMirror ||
        frames[i] == ObsFrame::kAnchorRelative) {
      section.fields.push_back(
          make_obs_field(ObsSource::kSelfCar, ObsProperty::kPosX));
      section.fields.push_back(
          make_obs_field(ObsSource::kSelfCar, ObsProperty::kPosY));
      section.fields.push_back(
          make_obs_field(ObsSource::kSelfCar, ObsProperty::kPosZ));
    } else {
      section.fields.push_back(
          make_obs_field(ObsSource::kBall, ObsProperty::kBallPosX));
      section.fields.push_back(
          make_obs_field(ObsSource::kBall, ObsProperty::kBallPosY));
      section.fields.push_back(
          make_obs_field(ObsSource::kBall, ObsProperty::kBallPosZ));
    }
    spec.sections.emplace_back(std::move(section));
  }
  return spec;
}

void check_frame_values(const HostRlObsMap& obs, const env::Arena1v1& a,
                        const char* what) {
  const Vec3 ball_uu = a.ball.pos * kBtToUu;
  for (int32_t p = 0; p < 2; ++p) {
    const bool orange = p == 1;
    const car::State& car = a.cars[p];
    const Vec3 car_uu = car.pos * kBtToUu;
    const Vec3 world = obs.at("world").data.size() == 6u
                           ? Vec3{obs.at("world").data[p * 3 + 0],
                                  obs.at("world").data[p * 3 + 1],
                                  obs.at("world").data[p * 3 + 2]}
                           : Vec3{};
    near_f(world.x, car_uu.x, 1e-3f, what);
    near_f(world.y, car_uu.y, 1e-3f, what);
    near_f(world.z, car_uu.z, 1e-3f, what);
    const Vec3 mir = obs::mirror_xy(car_uu, orange);
    const std::vector<float>& mo = obs.at("mirror").data;
    near_f(mo[p * 3 + 0], mir.x, 1e-3f, what);
    near_f(mo[p * 3 + 1], mir.y, 1e-3f, what);
    near_f(mo[p * 3 + 2], mir.z, 1e-3f, what);
    const Vec3 local = car::apply_transposed(car.basis, ball_uu - car_uu);
    const std::vector<float>& lo = obs.at("local").data;
    near_f(lo[p * 3 + 0], local.x, 1e-3f, what);
    near_f(lo[p * 3 + 1], local.y, 1e-3f, what);
    near_f(lo[p * 3 + 2], local.z, 1e-3f, what);
    const Vec3 fwd = obs::mirror_xy(car.basis.c0, orange);
    const float theta = std::atan2(fwd.x, fwd.y);
    const Vec3 origin = obs::mirror_xy(car_uu, orange);
    const Vec3 ball_m = obs::mirror_xy(ball_uu, orange);
    const Vec3 yaw = obs::rotate_yaw_xy(ball_m - origin, theta);
    const std::vector<float>& yo = obs.at("yaw").data;
    near_f(yo[p * 3 + 0], yaw.x, 1e-2f, what);
    near_f(yo[p * 3 + 1], yaw.y, 1e-2f, what);
    near_f(yo[p * 3 + 2], yaw.z, 1e-2f, what);
    const Vec3 anchor = obs::mirror_xy(car_uu - ball_uu, orange);
    const std::vector<float>& ao = obs.at("anchor").data;
    near_f(ao[p * 3 + 0], anchor.x, 1e-3f, what);
    near_f(ao[p * 3 + 1], anchor.y, 1e-3f, what);
    near_f(ao[p * 3 + 2], anchor.z, 1e-3f, what);
  }
}

void test_frames_and_mirror(const Geometry& g) {
  StepperSpec spec = make_constant_reward_spec(0.f);
  spec.obs = make_frame_spec();
  auto env = create_env(spec, g);
  if (!env) return;
  env::Arena1v1 a;
  env::reset_1v1_kickoff(a, 55u);
  a.cars[0].pos = {-1200.f * kUuToBt, 300.f * kUuToBt, 17.f * kUuToBt};
  a.cars[1].pos = {2300.f * kUuToBt, -1800.f * kUuToBt, 17.f * kUuToBt};
  const float yaw0 = 0.4f;
  const float yaw1 = -1.1f;
  a.cars[0].basis = {{std::cos(yaw0), std::sin(yaw0), 0.f},
                     {-std::sin(yaw0), std::cos(yaw0), 0.f},
                     {0.f, 0.f, 1.f}};
  a.cars[1].basis = {{std::cos(yaw1), std::sin(yaw1), 0.f},
                     {-std::sin(yaw1), std::cos(yaw1), 0.f},
                     {0.f, 0.f, 1.f}};
  a.ball.pos = {700.f * kUuToBt, -500.f * kUuToBt, 350.f * kUuToBt};
  a.ball.vel = {};
  check(env->set_state(a).has_value(), "frame set_state");
  for (const char* name : {"world", "mirror", "local", "yaw", "anchor"}) {
    auto it = env->obs().find(name);
    check(it != env->obs().end(), "frame output present");
    if (it != env->obs().end()) {
      check(it->second.shape == std::vector<int32_t>({2, 3}),
            "frame output shape");
      check(it->second.data.size() == 6u, "frame output size");
    }
  }
  check_frame_values(env->obs(), a, "frame mirror transforms");
  const std::vector<float>& w = env->obs().at("world").data;
  const std::vector<float>& m = env->obs().at("mirror").data;
  near_f(m[0], w[0], 1e-4f, "blue mirror x unchanged");
  near_f(m[3], -w[3], 1e-4f, "orange mirror x negated");
  near_f(m[4], -w[4], 1e-4f, "orange mirror y negated");
  near_f(m[5], w[5], 1e-4f, "orange mirror z preserved");
}

}  // namespace

int main() {
  auto meshes = load_arena_meshes("E:/rl-bot/collision_meshes/soccar");
  if (!meshes) {
    std::printf("mesh load failed\n");
    return 1;
  }
  const Geometry g(*meshes);
  test_shapes_origin_history(g);
  test_goal_near_threshold(g);
  test_episode_truncation(g);
  test_timeout_truncation(g);
  test_randomized_episodes(g);
  test_action_decode_parity(g);
  test_action_validation(g);
  test_determinism(g);
  test_stats_pop_and_explicit_reset(g);
  test_set_state_variants(g);
  test_terminal_disabled(g);
  test_seed_reset_semantics(g);
  test_frames_and_mirror(g);
  std::printf("rl_host_env tests: %d checks, %d failures\n", g_checks,
              g_failures);
  return g_failures == 0 ? 0 : 1;
}
