#include <array>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "rl_kernel.h"
#include "rsc/arena_geom.h"
#include "rsc/boost_pads.h"
#include "rsc/broadphase.h"
#include "rsc/cmf.h"
#include "rsc/grid_bp.h"
#include "rsc/rl_host_env.h"
#include "rsc/rl_obs_lower.h"
#include "rsc/rl_reward_lower.h"
#include "rsc/zone_build.h"

namespace {

using rsc::env::Arena1v1;
using rsc::env::Arena1v1Raw;
using rsc::env::Arena1v1Soa;
using rsc::env::RlStateSoa;
using rsc::rl::HostRlEnv;
using rsc::rl::HostRlObsMap;
using rsc::rl::StepAccum;
using rsc::rl::StepperSpec;

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const char* what) {
  ++g_checks;
  if (ok) return;
  ++g_failures;
  if (g_failures <= 80) std::printf("FAIL: %s\n", what);
}

std::string context(const char* scenario, int step, int i, const char* what) {
  char buf[512];
  std::snprintf(buf, sizeof(buf), "%s step %d env %d: %s", scenario, step, i,
                what);
  return std::string(buf);
}

template <class T>
T take(std::expected<T, rsc::rl::SpecError> value, const char* what) {
  if (!value) {
    std::printf("setup failure %s: %s\n", what,
                rsc::rl::format_spec_error(value.error()).c_str());
    std::exit(2);
  }
  return std::move(*value);
}

void check_ok(std::expected<void, rsc::rl::SpecError> value, const char* what) {
  if (!value) {
    std::printf("operation failure %s: %s\n", what,
                rsc::rl::format_spec_error(value.error()).c_str());
    std::exit(2);
  }
}

Arena1v1Raw arena_words(const Arena1v1& a) {
  Arena1v1Raw raw{};
  std::memcpy(raw.words, &a, sizeof(a));
  auto mask_bytes = [&](size_t offset, size_t count) {
    if (count != 0) {
      std::memset(reinterpret_cast<uint8_t*>(raw.words) + offset, 0, count);
    }
  };
  constexpr size_t kCarsBegin = offsetof(Arena1v1, cars);
  constexpr size_t kCarsEnd = offsetof(Arena1v1, pads);
  constexpr size_t kCarsUsed = kCarsBegin + 2 * sizeof(rsc::car::State);
  mask_bytes(kCarsUsed, kCarsEnd - kCarsUsed);
  constexpr size_t kPadLockTail =
      offsetof(Arena1v1, pads) + offsetof(rsc::pads::PadState, prev_locked) +
      rsc::pads::kNumPads;
  constexpr size_t kPadEnd =
      offsetof(Arena1v1, pads) + sizeof(rsc::pads::PadState);
  mask_bytes(kPadLockTail, kPadEnd - kPadLockTail);
  return raw;
}

bool same_arena(const Arena1v1& a, const Arena1v1& b) {
  const Arena1v1Raw x = arena_words(a);
  const Arena1v1Raw y = arena_words(b);
  return std::memcmp(x.words, y.words, sizeof(x.words)) == 0;
}

void print_arena_diff(const Arena1v1& got, const Arena1v1& want) {
  if (g_failures > 25) return;
  const Arena1v1Raw g = arena_words(got);
  const Arena1v1Raw h = arena_words(want);
  int shown = 0;
  for (int w = 0; w < rsc::env::kArena1v1Words && shown < 12; ++w) {
    if (g.words[w] != h.words[w]) {
      std::printf("  terminal diff word %d want=%08x got=%08x\n", w, h.words[w],
                  g.words[w]);
      ++shown;
    }
  }
}

bool same_vec3(const rsc::Vec3& a, const rsc::Vec3& b) {
  return std::memcmp(&a, &b, sizeof(a)) == 0;
}

bool same_accum(const StepAccum& a, const StepAccum& b) {
  if (a.goal != b.goal || a.goal_tick != b.goal_tick ||
      a.ticks_run != b.ticks_run) {
    return false;
  }
  for (int k = 0; k < 2; ++k) {
    if (std::memcmp(&a.touch_max_ball_z[k], &b.touch_max_ball_z[k],
                    sizeof(float)) != 0 ||
        !same_vec3(a.touch_ball_pos[k], b.touch_ball_pos[k]) ||
        !same_vec3(a.touch_ball_vel[k], b.touch_ball_vel[k]) ||
        std::memcmp(&a.pickup_amount[k], &b.pickup_amount[k], sizeof(float)) !=
            0 ||
        a.touch_count[k] != b.touch_count[k] ||
        a.bump_count[k] != b.bump_count[k] ||
        a.demo_count[k] != b.demo_count[k]) {
      return false;
    }
  }
  return true;
}

rsc::ArenaZones build_zones(const rsc::ArenaGeom& geom,
                            const rsc::car::Config& cfg) {
  auto zones = rsc::build_arena_zones(geom, cfg, 2.f);
  if (!zones) {
    std::printf("setup failure: zone tables overflow their packing\n");
    std::exit(2);
  }
  return std::move(*zones);
}

struct Fixture {
  rsc::ArenaGeom geom;
  rsc::Broadphase bp;
  rsc::ArenaGrid grid;
  rsc::ArenaZones zones;
  rsc::pads::PadLayout layout;
  rsc::env::Shared shared;
  rsc::car::Config cfg;
  rsc::Vec3 bounds_pad;

  explicit Fixture(const std::vector<rsc::TriMesh>& meshes,
                   const rsc::car::Config& car_cfg = rsc::car::Config{})
      : geom(rsc::build_arena_geom(meshes)),
        bp(rsc::build_broadphase(meshes)),
        grid(rsc::build_arena_grid(geom)),
        zones(build_zones(geom, car_cfg)),
        layout(rsc::pads::make_pad_layout()),
        cfg(car_cfg) {
    shared.arena = geom.view();
    shared.arena.grid = grid.view();
    shared.arena.zones = zones.view();
    shared.bp = bp.view();
    shared.layout = &layout;
    shared.cfg = cfg;
  }
};

constexpr int32_t kSimMaxTicks = 300;

struct KernelRunner {
  int32_t n = 0;
  StepperSpec spec;
  rsc::rl::LoweredObs lowered;
  rsc::reward::RewardConfig reward_cfg{};
  rsc::reset::ResetConfig reset_cfg{};
  rsc::reset::DeviceResetParams reset_params{};
  rsc::obs::ObsSectionList sections{};
  std::vector<rsc::rl::RlObsOutputDesc> descs;
  std::vector<int64_t> offsets;
  std::vector<uint32_t> arena_words;
  std::vector<uint32_t> rl_words;
  std::vector<uint32_t> rl_terminal_words;
  std::vector<StepAccum> accum;
  std::vector<uint32_t> work;
  std::vector<uint32_t> queues;
  std::vector<uint32_t> counters;
  std::vector<float> controls;
  std::vector<float> rewards;
  std::vector<uint8_t> terminated;
  std::vector<uint8_t> truncated;
  std::vector<uint8_t> done;
  std::vector<uint8_t> reset_mask;
  std::vector<Arena1v1> terminal_state;
  std::array<unsigned long long, rsc::rl::kRlStatCount> stats{};
  std::vector<float> obs;
  std::vector<float> terminal_obs;
  Arena1v1Soa state;
  RlStateSoa rl_state;
  RlStateSoa rl_terminal_state;
  rsc::rl::RlStepScratch scratch;
  int64_t total_floats = 0;
  const rsc::env::Shared* shared = nullptr;

  KernelRunner(const StepperSpec& s, int32_t count)
      : n(count),
        spec(s),
        lowered(take(rsc::rl::lower_obs_spec(s.obs), "lower_obs_spec")),
        reward_cfg(take(rsc::rl::lower_stepper_reward(s), "reward")),
        reset_params(),
        accum(static_cast<size_t>(count)) {
    const rsc::rl::LoweredReset reset =
        take(rsc::rl::lower_reset_spec(s.reset), "reset");
    reset_cfg = reset.config;
    reset_params = reset.params;
    sections = lowered.view();
    for (size_t o = 0; o < lowered.outputs.size(); ++o) {
      const rsc::rl::LoweredObsOutput& in = lowered.outputs[o];
      rsc::rl::RlObsOutputDesc d;
      d.output_id = in.output_id;
      d.layout = static_cast<int32_t>(in.layout);
      d.rank = in.rank;
      for (int a = 0; a < rsc::rl::kMaxOutputRank; ++a) {
        d.sizes[a] = in.sizes[a];
      }
      d.scope_players = in.scope_players;
      d.per_player_elements = in.per_player_elements;
      d.env_elements = in.env_elements;
      descs.push_back(d);
    }
    offsets.assign(descs.size(), 0);
    rsc::rl::make_obs_output_views(lowered, nullptr, n, nullptr,
                                   offsets.data());
    total_floats = lowered.total_arena_floats(n);
    obs.assign(static_cast<size_t>(total_floats), 0.f);
    terminal_obs.assign(static_cast<size_t>(total_floats), 0.f);
    arena_words.assign(
        static_cast<size_t>(rsc::env::kArena1v1Words) * n, 0u);
    rl_words.assign(static_cast<size_t>(rsc::env::soa::kRlStateWords) * n, 0u);
    rl_terminal_words.assign(
        static_cast<size_t>(rsc::env::soa::kRlStateWords) * n, 0u);
    state = Arena1v1Soa{arena_words.data(), n};
    rl_state = RlStateSoa{rl_words.data(), n};
    rl_terminal_state = RlStateSoa{rl_terminal_words.data(), n};
    work.assign(static_cast<size_t>(n) * rsc::rl::kWorkWords, 0u);
    queues.assign(static_cast<size_t>(n) * rsc::rl::kQueueWords, 0u);
    counters.assign(rsc::rl::rl_counter_words(kSimMaxTicks), 0u);
    controls.assign(static_cast<size_t>(n) * 2 * rsc::env::kControlWidth, 0.f);
    rewards.assign(static_cast<size_t>(n) * 2, 0.f);
    terminated.assign(n, 0);
    truncated.assign(n, 0);
    done.assign(n, 0);
    reset_mask.assign(n, 0);
    terminal_state.resize(n);
    scratch.work = work.data();
    scratch.queues = queues.data();
    scratch.counters = counters.data();
    scratch.max_ticks = kSimMaxTicks;
  }

  cudaError_t reset(uint32_t seed) {
    const cudaError_t err = rsc::rl::launch_rl_reset(
        state, rl_state, &reset_cfg, &reset_params, seed, nullptr, n, nullptr);
    if (err != cudaSuccess) return err;
    return refresh_obs();
  }

  cudaError_t init_history() {
    cudaError_t err = rsc::rl::launch_rl_init_history(state, rl_state, n,
                                                       nullptr);
    if (err != cudaSuccess) return err;
    return refresh_obs();
  }

  cudaError_t refresh_obs() {
    return rsc::rl::launch_rl_obs(
        state, rl_state, sections, descs.data(),
        static_cast<int32_t>(descs.size()), offsets.data(), nullptr,
        obs.data(), n, nullptr);
  }

  cudaError_t step(int32_t ticks, bool collect_terminal = true) {
    cudaError_t err = rsc::rl::launch_rl_step(
        state, controls.data(), *shared, accum.data(), scratch, n, ticks,
        nullptr, 0, nullptr);
    if (err != cudaSuccess) return err;
    err = rsc::rl::launch_rl_finalize(
        state, rl_state, rl_terminal_state, accum.data(), controls.data(),
        &reward_cfg, &reset_cfg, &reset_params, rewards.data(),
        terminated.data(), truncated.data(), done.data(),
        terminal_state.data(), reset_mask.data(), stats.data(), n, nullptr);
    if (err != cudaSuccess) return err;
    err = refresh_obs();
    if (err != cudaSuccess || !collect_terminal) return err;
    return rsc::rl::launch_rl_obs_terminal(
        terminal_state.data(), reset_mask.data(), rl_terminal_state, sections,
        descs.data(), static_cast<int32_t>(descs.size()), offsets.data(),
        nullptr, terminal_obs.data(), n, nullptr);
  }

};

std::vector<std::unique_ptr<HostRlEnv>> make_refs(
    const StepperSpec& spec, const Fixture& fx, int32_t n) {
  std::vector<std::unique_ptr<HostRlEnv>> refs;
  for (int32_t i = 0; i < n; ++i) {
    refs.push_back(take(HostRlEnv::create(spec, fx.geom, fx.bp, fx.layout,
                                          fx.cfg, {}, true),
                        "HostRlEnv::create"));
  }
  return refs;
}

uint32_t host_reset_seed_for_env(uint32_t base, int32_t i) {
  const uint32_t mixed =
      base ^ static_cast<uint32_t>((static_cast<uint64_t>(i) + 1u) *
                                   0x9e3779b9ull);
  return mixed ^ 0x9e3779b9u;
}

void compare_obs(KernelRunner& k, int32_t i, const HostRlObsMap& host,
                 const std::vector<float>& storage, int step,
                 const char* scenario, const char* label) {
  for (size_t o = 0; o < k.descs.size(); ++o) {
    const std::string& name = k.lowered.output_names[o];
    const auto it = host.find(name);
    check(it != host.end(), context(scenario, step, i, label).c_str());
    if (it == host.end()) continue;
    const rsc::rl::RlObsOutputDesc& d = k.descs[o];
    check(static_cast<int64_t>(it->second.data.size()) == d.env_elements,
          context(scenario, step, i, label).c_str());
    if (static_cast<int64_t>(it->second.data.size()) != d.env_elements) {
      continue;
    }
    const float* got = storage.data() + k.offsets[o] +
                       static_cast<int64_t>(i) * d.env_elements;
    const bool same =
        std::memcmp(got, it->second.data.data(),
                    static_cast<size_t>(d.env_elements) * sizeof(float)) == 0;
    check(same, context(scenario, step, i, label).c_str());
  }
}

void compare_state(KernelRunner& k, HostRlEnv& ref, int32_t i, int step,
                   const char* scenario, const char* label) {
  Arena1v1 got{};
  rsc::env::load_arena1v1(k.state, i, got);
  const bool arena_ok = same_arena(got, ref.arena());
  check(arena_ok, context(scenario, step, i, label).c_str());
  if (!arena_ok && g_failures < 15) {
    const Arena1v1Raw g = arena_words(got);
    const Arena1v1Raw h = arena_words(ref.arena());
    int shown = 0;
    for (int w = 0; w < rsc::env::kArena1v1Words && shown < 8; ++w) {
      if (g.words[w] != h.words[w]) {
        std::printf("  arena word %d host=%08x got=%08x\n", w, h.words[w],
                    g.words[w]);
        ++shown;
      }
    }
  }
  const rsc::env::RlStateSoaView view = ref.rl_view();
  bool words_same = true;
  for (int32_t w = 0; w < rsc::env::soa::kRlStateWords; ++w) {
    const uint32_t host_word = view.get_word(w);
    const uint32_t got_word =
        k.rl_words[static_cast<size_t>(w) * k.n + i];
    if (host_word != got_word) {
      words_same = false;
      if (g_failures < 40) {
        std::printf("  %s: rl word %d host=%u got=%u\n", scenario, w,
                    host_word, got_word);
      }
      break;
    }
  }
  check(words_same, context(scenario, step, i, label).c_str());
}

void compare_reset(KernelRunner& k, std::vector<std::unique_ptr<HostRlEnv>>& refs,
                   uint32_t seed, int step, const char* scenario) {
  for (int32_t i = 0; i < k.n; ++i) {
    check_ok(refs[i]->reset(host_reset_seed_for_env(seed, i)),
             "HostRlEnv::reset");
    compare_state(k, *refs[i], i, step, scenario, "reset state");
    compare_obs(k, i, refs[i]->obs(), k.obs, step, scenario, "reset obs");
  }
}

void compare_stats(KernelRunner& k,
                   const std::vector<std::unique_ptr<HostRlEnv>>& refs,
                   int step, const char* scenario) {
  uint64_t steps = 0, terminated = 0, truncated = 0, resets = 0, ticks = 0;
  for (const auto& ref : refs) {
    const rsc::rl::HostRlStats& s = ref->stats();
    steps += s.steps;
    terminated += s.terminated;
    truncated += s.truncated;
    resets += s.resets;
    ticks += s.ticks;
  }
  check(k.stats[rsc::rl::kRlStatSteps] == steps,
        context(scenario, step, 0, "stat steps").c_str());
  check(k.stats[rsc::rl::kRlStatTerminated] == terminated,
        context(scenario, step, 0, "stat terminated").c_str());
  check(k.stats[rsc::rl::kRlStatTruncated] == truncated,
        context(scenario, step, 0, "stat truncated").c_str());
  check(k.stats[rsc::rl::kRlStatResets] == resets,
        context(scenario, step, 0, "stat resets").c_str());
  check(k.stats[rsc::rl::kRlStatTicks] == ticks,
        context(scenario, step, 0, "stat ticks").c_str());
}

std::vector<float> make_actions(int32_t n, int step) {
  std::vector<float> out(static_cast<size_t>(n) * 16, 0.f);
  for (int32_t i = 0; i < n; ++i) {
    for (int32_t p = 0; p < 2; ++p) {
      float* a = out.data() + (static_cast<size_t>(i) * 2 + p) * 8;
      const int key = step + i * 3 + p * 5;
      a[0] = (key % 3 == 0) ? 0.75f : -0.35f;
      a[1] = (key % 4 == 0) ? 0.5f : -0.25f;
      a[2] = (key % 5 == 0) ? 0.4f : 0.0f;
      a[3] = (key % 7 == 0) ? -0.3f : 0.1f;
      a[4] = (key % 6 == 0) ? 0.2f : 0.0f;
      a[5] = (key % 3 == 1) ? 1.0f : 0.0f;
      a[6] = (key % 2 == 0) ? 1.0f : 0.0f;
      a[7] = (key % 11 == 0) ? 1.0f : 0.0f;
    }
  }
  return out;
}

void apply_states(KernelRunner& k,
                  std::vector<std::unique_ptr<HostRlEnv>>& refs,
                  const std::vector<Arena1v1>& states, int step,
                  const char* scenario) {
  for (int32_t i = 0; i < k.n; ++i) {
    check_ok(refs[i]->set_state(states[i]), "HostRlEnv::set_state");
    rsc::env::store_arena1v1(k.state, i, states[i]);
  }
  check(k.init_history() == cudaSuccess, "init history launch");
  for (int32_t i = 0; i < k.n; ++i) {
    compare_state(k, *refs[i], i, step, scenario, "set_state");
    compare_obs(k, i, refs[i]->obs(), k.obs, step, scenario,
                "set_state obs");
  }
}

void run_kickoff_scenario(const char* name, const StepperSpec& spec,
                          const Fixture& fx, uint32_t base_seed, int32_t n,
                          const std::vector<int32_t>& ticks_per_step) {
  KernelRunner k(spec, n);
  k.shared = &fx.shared;
  auto refs = make_refs(spec, fx, n);
  check(k.reset(base_seed) == cudaSuccess, "kernel reset");
  compare_reset(k, refs, base_seed, -1, name);
  for (size_t s = 0; s < ticks_per_step.size(); ++s) {
    const int32_t ticks = ticks_per_step[s];
    std::vector<float> actions = make_actions(n, static_cast<int>(s));
    k.controls = actions;
    std::vector<Arena1v1> expected_terminal;
    for (int32_t i = 0; i < n; ++i) {
      Arena1v1 expected = refs[i]->arena();
      rsc::env::clear_1v1_events(expected);
      StepAccum acc;
      rsc::rl::clear_step_accum(acc);
      const float* a = actions.data() + static_cast<size_t>(i) * 16;
      const rsc::car::Controls controls[2] = {
          rsc::env::decode_controls(a), rsc::env::decode_controls(a + 8)};
      (void)rsc::rl::step_cold_progress(expected, controls, fx.shared, ticks,
                                        acc);
      expected_terminal.push_back(expected);
    }
    check(k.step(ticks) == cudaSuccess, "kernel step");
    for (int32_t i = 0; i < n; ++i) {
      auto result = refs[i]->step(
          std::span<const float>(actions.data() + static_cast<size_t>(i) * 16,
                                 16),
          ticks);
      check(result.has_value(), "HostRlEnv::step");
      if (!result) continue;
      const rsc::rl::HostRlStepResult& r = *result;
      const int step_idx = static_cast<int>(s);
      bool reward_same = true;
      for (int p = 0; p < 2; ++p) {
        if (std::memcmp(&k.rewards[static_cast<size_t>(i) * 2 + p],
                        &r.reward[p], sizeof(float)) != 0) {
          reward_same = false;
        }
      }
      check(reward_same, context(name, step_idx, i, "rewards").c_str());
      if (!reward_same) {
        std::printf("  rewards host=%g,%g got=%g,%g\n", r.reward[0],
                    r.reward[1], k.rewards[static_cast<size_t>(i) * 2],
                    k.rewards[static_cast<size_t>(i) * 2 + 1]);
      }
      check((k.terminated[i] != 0) == r.terminated,
            context(name, step_idx, i, "terminated").c_str());
      check((k.truncated[i] != 0) == r.truncated,
            context(name, step_idx, i, "truncated").c_str());
      check((k.done[i] != 0) == r.done,
            context(name, step_idx, i, "done").c_str());
      check((k.reset_mask[i] != 0) == r.done,
            context(name, step_idx, i, "reset_mask").c_str());
      compare_state(k, *refs[i], i, step_idx, name, "step state");
      compare_obs(k, i, r.obs, k.obs, step_idx, name, "obs");
      if (r.done) {
        const bool terminal_ok =
            same_arena(k.terminal_state[i], expected_terminal[i]);
        check(terminal_ok,
              context(name, step_idx, i, "terminal arena snapshot").c_str());
        if (!terminal_ok) {
          print_arena_diff(k.terminal_state[i], expected_terminal[i]);
        }
        check(r.terminal_obs.has_value(), "host terminal obs present");
        if (r.terminal_obs) {
          compare_obs(k, i, *r.terminal_obs, k.terminal_obs, step_idx, name,
                      "terminal obs");
        }
      }
    }
    compare_stats(k, refs, static_cast<int>(s), name);
  }
}

StepperSpec make_spec(bool nexto_obs, int32_t max_episode,
                      int32_t max_since_touch) {
  StepperSpec spec;
  spec.action = rsc::rl::make_continuous_action_spec();
  spec.obs = nexto_obs ? rsc::rl::make_nexto_obs_spec()
                       : rsc::rl::make_raw_flat_obs_spec();
  spec.reward = rsc::rl::make_nexto_reward_spec();
  spec.reset = rsc::rl::make_default_reset_spec();
  spec.ticks_per_step = 8;
  spec.max_episode_steps = max_episode;
  spec.max_steps_since_touch = max_since_touch;
  spec.terminate_on_goal = true;
  spec.auto_reset = true;
  return spec;
}

void run_early_goal(const Fixture& fx) {
  const char* name = "early_goal";
  const StepperSpec spec = make_spec(true, 900, 225);
  const int32_t n = 4;
  const uint32_t seed = 0x77aa1133u;
  KernelRunner k(spec, n);
  k.shared = &fx.shared;
  auto refs = make_refs(spec, fx, n);
  check(k.reset(seed) == cudaSuccess, "kernel reset");
  compare_reset(k, refs, seed, -1, name);
  std::vector<Arena1v1> states;
  for (int32_t i = 0; i < n; ++i) {
    Arena1v1 a = refs[i]->arena();
    rsc::env::clear_1v1_events(a);
    const bool force_cold = (i % 2) == 1;
    if (force_cold) a.cars[0].is_demoed = true;
    a.cars[0].pos = rsc::Vec3{-3200.f * rsc::kUuToBt,
                              -3000.f * rsc::kUuToBt, 17.f * rsc::kUuToBt};
    a.cars[1].pos = rsc::Vec3{3200.f * rsc::kUuToBt,
                              -3000.f * rsc::kUuToBt, 17.f * rsc::kUuToBt};
    a.cars[0].vel = rsc::Vec3{};
    a.cars[1].vel = rsc::Vec3{};
    const float y = 4600.f + static_cast<float>(i) * 35.f;
    const float vy = 9000.f + static_cast<float>(i) * 250.f;
    a.ball = rsc::ball::from_uu({0.f, y, 300.f}, {0.f, vy, 0.f}, {});
    states.push_back(a);
  }
  apply_states(k, refs, states, 0, name);
  const int32_t ticks = 24;
  std::vector<float> actions = make_actions(n, 3);
  k.controls = actions;
  std::vector<Arena1v1> expected_terminal;
  for (int32_t i = 0; i < n; ++i) {
    Arena1v1 expected = refs[i]->arena();
    rsc::env::clear_1v1_events(expected);
    StepAccum acc;
    rsc::rl::clear_step_accum(acc);
    const float* a = actions.data() + static_cast<size_t>(i) * 16;
    const rsc::car::Controls controls[2] = {
        rsc::env::decode_controls(a), rsc::env::decode_controls(a + 8)};
    (void)rsc::rl::step_cold_progress(expected, controls, fx.shared, ticks,
                                      acc);
    expected_terminal.push_back(expected);
  }
  check(k.step(ticks) == cudaSuccess, "kernel step");
  int terminated_count = 0;
  for (int32_t i = 0; i < n; ++i) {
    auto result = refs[i]->step(
        std::span<const float>(actions.data() + static_cast<size_t>(i) * 16, 16),
        ticks);
    check(result.has_value(), "HostRlEnv::step early goal");
    if (!result) continue;
    const rsc::rl::HostRlStepResult& r = *result;
    check((k.terminated[i] != 0) == r.terminated,
          context(name, 0, i, "terminated").c_str());
    check(r.terminated, context(name, 0, i, "host records goal").c_str());
    if (r.terminated) ++terminated_count;
    check((k.truncated[i] != 0) == r.truncated,
          context(name, 0, i, "truncated").c_str());
    check((k.done[i] != 0) == r.done,
          context(name, 0, i, "done").c_str());
    for (int p = 0; p < 2; ++p) {
      check(std::memcmp(&k.rewards[static_cast<size_t>(i) * 2 + p],
                        &r.reward[p], sizeof(float)) == 0,
            context(name, 0, i, "reward").c_str());
    }
    compare_state(k, *refs[i], i, 0, name, "terminal transition state");
    compare_obs(k, i, r.obs, k.obs, 0, name, "post-reset obs");
    if (r.done) {
      const bool terminal_ok =
          same_arena(k.terminal_state[i], expected_terminal[i]);
      check(terminal_ok,
            context(name, 0, i, "terminal arena snapshot").c_str());
      if (!terminal_ok) {
        print_arena_diff(k.terminal_state[i], expected_terminal[i]);
      }
      if (r.terminal_obs) {
        compare_obs(k, i, *r.terminal_obs, k.terminal_obs, 0, name,
                    "terminal obs");
      }
    }
  }
  compare_stats(k, refs, 0, name);
  check(terminated_count == n, "all early goal envs terminated");
  actions = make_actions(n, 4);
  k.controls = actions;
  check(k.step(8) == cudaSuccess, "kernel after-reset step");
  for (int32_t i = 0; i < n; ++i) {
    auto result = refs[i]->step(
        std::span<const float>(actions.data() + static_cast<size_t>(i) * 16, 16),
        8);
    check(result.has_value(), "HostRlEnv::step after goal");
    if (!result) continue;
    compare_state(k, *refs[i], i, 1, name, "after goal state");
    compare_obs(k, i, result->obs, k.obs, 1, name, "after goal obs");
    for (int p = 0; p < 2; ++p) {
      check(std::memcmp(&k.rewards[static_cast<size_t>(i) * 2 + p],
                        &result->reward[p], sizeof(float)) == 0,
            context(name, 1, i, "after goal reward").c_str());
    }
  }
  compare_stats(k, refs, 1, name);
}

void run_cold_touch(const Fixture& fx) {
  const char* name = "cold_touch";
  const StepperSpec spec = make_spec(true, 900, 225);
  const int32_t n = 3;
  const uint32_t seed = 0xa1b2c3d4u;
  KernelRunner k(spec, n);
  k.shared = &fx.shared;
  auto refs = make_refs(spec, fx, n);
  check(k.reset(seed) == cudaSuccess, "kernel reset");
  compare_reset(k, refs, seed, -1, name);
  std::vector<Arena1v1> states;
  for (int32_t i = 0; i < n; ++i) {
    Arena1v1 a{};
    rsc::env::reset_1v1_kickoff(a, 5u + static_cast<uint32_t>(i));
    rsc::env::clear_1v1_events(a);
    a.cars[0].pos = rsc::Vec3{-40.f, 0.f, 17.f * rsc::kUuToBt};
    a.cars[1].pos = rsc::Vec3{40.f, 0.f, 17.f * rsc::kUuToBt};
    a.ball.pos =
        a.cars[0].pos +
        rsc::car::apply(a.cars[0].basis, fx.cfg.hitbox_offset * rsc::kUuToBt);
    a.ball.vel = rsc::Vec3{};
    a.ball.ang_vel = rsc::Vec3{};
    a.cars[0].pos.x -= static_cast<float>(i) * 0.05f;
    a.cars[0].pos.z = 17.f * rsc::kUuToBt + static_cast<float>(i) * 0.05f;
    a.ball.pos = a.cars[0].pos + rsc::car::apply(
                                      a.cars[0].basis,
                                      fx.cfg.hitbox_offset * rsc::kUuToBt);
    a.cars[0].vel = rsc::Vec3{500.f * rsc::kUuToBt, 0.f, 0.f};
    a.cars[1].vel = rsc::Vec3{};
    states.push_back(a);
  }
  apply_states(k, refs, states, 0, name);
  const std::vector<int32_t> ticks = {8, 16, 1, 8};
  for (size_t s = 0; s < ticks.size(); ++s) {
    std::vector<float> actions = make_actions(n, 10 + static_cast<int>(s));
    k.controls = actions;
    check(k.step(ticks[s]) == cudaSuccess, "kernel step");
    for (int32_t i = 0; i < n; ++i) {
      auto result = refs[i]->step(
          std::span<const float>(actions.data() + static_cast<size_t>(i) * 16,
                                 16),
          ticks[s]);
      check(result.has_value(), "HostRlEnv::step cold touch");
      if (!result) continue;
      const int step_idx = static_cast<int>(s);
      compare_state(k, *refs[i], i, step_idx, name, "state");
      compare_obs(k, i, result->obs, k.obs, step_idx, name, "obs");
      for (int p = 0; p < 2; ++p) {
        check(std::memcmp(&k.rewards[static_cast<size_t>(i) * 2 + p],
                          &result->reward[p], sizeof(float)) == 0,
              context(name, step_idx, i, "reward").c_str());
      }
      check((k.done[i] != 0) == result->done,
            context(name, step_idx, i, "done").c_str());
      if (s == 0) {
        check(k.accum[i].touch_count[0] > 0,
              context(name, 0, i, "touch recorded").c_str());
      }
    }
    compare_stats(k, refs, static_cast<int>(s), name);
  }
}

void run_large_ticks(const Fixture& fx) {
  const char* name = "ticks_gt_255";
  const StepperSpec spec = make_spec(false, 900, 225);
  const int32_t n = 3;
  KernelRunner k(spec, n);
  k.shared = &fx.shared;
  auto refs = make_refs(spec, fx, n);
  check(k.reset(0x5eed1234u) == cudaSuccess, "kernel reset");
  compare_reset(k, refs, 0x5eed1234u, -1, name);
  check(rsc::rl::launch_rl_step(k.state, k.controls.data(), fx.shared,
                                k.accum.data(), k.scratch, n, kSimMaxTicks + 1,
                                nullptr, 0, nullptr) == cudaErrorInvalidValue,
        "step beyond the counter buffer is rejected");
  const std::vector<int32_t> tick_values = {256, 257, 300};
  for (size_t t = 0; t < tick_values.size(); ++t) {
    const int32_t ticks = tick_values[t];
    std::vector<float> actions = make_actions(n, 20 + static_cast<int>(t));
    k.controls = actions;
    check(k.reset(0x12340000u + static_cast<uint32_t>(t)) == cudaSuccess,
          "kernel reset large tick");
    compare_reset(k, refs, 0x12340000u + static_cast<uint32_t>(t), -1, name);
    cudaError_t err = rsc::rl::launch_rl_step(
        k.state, k.controls.data(), fx.shared, k.accum.data(), k.scratch, n,
        ticks, nullptr, 0, nullptr);
    check(err == cudaSuccess, "kernel large tick launch");
    for (int32_t i = 0; i < n; ++i) {
      const float* a = actions.data() + static_cast<size_t>(i) * 16;
      const rsc::car::Controls controls[2] = {rsc::env::decode_controls(a),
                                              rsc::env::decode_controls(a + 8)};
      Arena1v1 expected = refs[i]->arena();
      rsc::env::clear_1v1_events(expected);
      StepAccum acc;
      rsc::rl::clear_step_accum(acc);
      (void)rsc::rl::step_cold_progress(expected, controls, fx.shared, ticks,
                                        acc);
      Arena1v1 got{};
      rsc::env::load_arena1v1(k.state, i, got);
      check(same_arena(got, expected),
            context(name, ticks, i, "arena matches cold reference").c_str());
      check(same_accum(k.accum[i], acc),
            context(name, ticks, i, "accum matches cold reference").c_str());
    }
  }
}

void run_hold_controls(const Fixture& fx) {
  const StepperSpec spec = make_spec(false, 900, 225);
  const int32_t n = 3;
  KernelRunner k(spec, n);
  k.shared = &fx.shared;
  check(k.reset(0x77u) == cudaSuccess, "kernel reset");
  k.controls = make_actions(n, 5);
  std::vector<float> held(k.controls.size(), 9.f);
  check(rsc::rl::launch_rl_hold_controls(k.rl_state, k.controls.data(),
                                         held.data(), n,
                                         nullptr) == cudaSuccess,
        "hold launch");
  check(held == k.controls, "first action after a reset lands at once");
  check(k.step(8) == cudaSuccess, "kernel step");
  held.assign(held.size(), 9.f);
  check(rsc::rl::launch_rl_hold_controls(k.rl_state, k.controls.data(),
                                         held.data(), n,
                                         nullptr) == cudaSuccess,
        "hold launch");
  check(held == std::vector<float>(held.size(), 9.f),
        "later actions keep the held controls");
  check(rsc::rl::launch_rl_step(k.state, k.controls.data(), fx.shared,
                                k.accum.data(), k.scratch, n, 8, held.data(),
                                8, nullptr) == cudaErrorInvalidValue,
        "a delay as long as the step is rejected");
}

void run_decode_actions() {
  const int32_t n = 6;
  const int32_t rows = 4;
  std::vector<float> table(static_cast<size_t>(rows) * 8);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < 8; ++c) table[r * 8 + c] = 100.f * r + c + 0.25f;
  }
  const std::vector<int32_t> indices = {0, 1, 3, 2, -1, 3, 4, 0, 2, -7, 0, 1};
  std::vector<float> out(static_cast<size_t>(n) * 16, 99.f);
  check(rsc::rl::launch_rl_decode_actions(
            indices.data(), table.data(), out.data(), rows, n, nullptr) ==
            cudaSuccess,
        "decode valid launch");
  for (int i = 0; i < n; ++i) {
    for (int p = 0; p < 2; ++p) {
      const int idx = indices[i * 2 + p];
      for (int c = 0; c < 8; ++c) {
        const float want =
            (idx >= 0 && idx < rows) ? table[idx * 8 + c] : 0.f;
        check(out[i * 16 + p * 8 + c] == want, "decode valid output");
      }
    }
  }
  std::fill(out.begin(), out.end(), 77.f);
  check(rsc::rl::launch_rl_decode_actions(
            indices.data(), nullptr, out.data(), rows, n, nullptr) ==
            cudaSuccess,
        "decode null table launch");
  bool zeros = true;
  for (float v : out) zeros = zeros && v == 0.f;
  check(zeros, "decode null table produces zeros");
  check(rsc::rl::launch_rl_decode_actions(
            indices.data(), table.data(), out.data(), 0, n, nullptr) ==
            cudaSuccess,
        "decode zero rows launch");
  zeros = true;
  for (float v : out) zeros = zeros && v == 0.f;
  check(zeros, "decode zero rows produces zeros");
}

void run_decode_actions_i64() {
  const int32_t n = 7;
  const int32_t rows = 4;
  std::vector<float> table(static_cast<size_t>(rows) * 8);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < 8; ++c) table[r * 8 + c] = 100.f * r + c + 0.25f;
  }
  const int64_t past_int32 = static_cast<int64_t>(1) << 32;
  const int64_t past_int32_twice = static_cast<int64_t>(1) << 33;
  const int64_t below_int32 = -(static_cast<int64_t>(1) << 40);
  const std::vector<int64_t> indices = {
      0,
      1,
      3,
      2,
      4,
      0,
      -1,
      3,
      past_int32 + 2,
      past_int32_twice + 1,
      2147483647LL,
      past_int32,
      below_int32,
      -2147483649LL,
  };
  std::vector<float> out(static_cast<size_t>(n) * 16, 99.f);
  check(rsc::rl::launch_rl_decode_actions_i64(
            indices.data(), table.data(), out.data(), rows, n, nullptr) ==
            cudaSuccess,
        "decode i64 launch");
  for (int i = 0; i < n; ++i) {
    for (int p = 0; p < 2; ++p) {
      const int64_t idx = indices[static_cast<size_t>(i) * 2 + p];
      const bool valid = idx >= 0 && idx < rows;
      for (int c = 0; c < 8; ++c) {
        const float want =
            valid ? table[static_cast<size_t>(idx) * 8 + c] : 0.f;
        check(out[static_cast<size_t>(i) * 16 + p * 8 + c] == want,
              "decode i64 output");
      }
    }
  }
  std::fill(out.begin(), out.end(), 77.f);
  check(rsc::rl::launch_rl_decode_actions_i64(
            indices.data(), nullptr, out.data(), rows, n, nullptr) ==
            cudaSuccess,
        "decode i64 null table launch");
  bool zeros = true;
  for (float v : out) zeros = zeros && v == 0.f;
  check(zeros, "decode i64 null table produces zeros");
  std::fill(out.begin(), out.end(), 77.f);
  check(rsc::rl::launch_rl_decode_actions_i64(
            indices.data(), table.data(), out.data(), 0, n, nullptr) ==
            cudaSuccess,
        "decode i64 zero rows launch");
  zeros = true;
  for (float v : out) zeros = zeros && v == 0.f;
  check(zeros, "decode i64 zero rows produces zeros");
}

}  // namespace

int main(int argc, char** argv) {
  const char* mesh_dir =
      argc > 1 ? argv[1] : "E:/rl-bot/collision_meshes/soccar";
  auto meshes = rsc::load_arena_meshes(mesh_dir);
  if (!meshes) {
    std::printf("mesh load failed: %s\n", mesh_dir);
    return 2;
  }
  Fixture fx(*meshes);
  run_decode_actions();
  run_decode_actions_i64();
  {
    const StepperSpec spec = make_spec(false, 3, 2);
    run_kickoff_scenario("raw_flat_nexto_reward", spec, fx, 0x12345678u, 4,
                         {8, 1, 255, 7, 8, 16});
  }
  {
    const StepperSpec spec = make_spec(true, 4, 3);
    run_kickoff_scenario("nexto_obs_history", spec, fx, 0x0badf00du, 3,
                         {8, 8, 8, 8, 8, 8, 2});
  }
  run_early_goal(fx);
  run_cold_touch(fx);
  run_large_ticks(fx);
  run_hold_controls(fx);
  rsc::car::Config real_game;
  rsc::car::enable_real_game(real_game);
  const Fixture real_fx(*meshes, real_game);
  run_kickoff_scenario("real_game_kickoff", make_spec(false, 900, 225), real_fx,
                       0x5ca1ab1eu, 4, {8, 1, 64, 7, 8, 128});
  run_early_goal(real_fx);
  run_large_ticks(real_fx);
  std::printf("rl kernel host simulation: %d checks, %d failures\n", g_checks,
              g_failures);
  return g_failures == 0 ? 0 : 1;
}
