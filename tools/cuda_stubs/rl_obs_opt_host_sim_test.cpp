#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "rl_obs_kernel_opt.h"
#include "rsc/arena_geom.h"
#include "rsc/boost_pads.h"
#include "rsc/broadphase.h"
#include "rsc/cmf.h"
#include "rsc/grid_bp.h"
#include "rsc/rl_host_env.h"
#include "rsc/rl_obs_lower.h"
#include "rsc/rl_reward_lower.h"

namespace {

using rsc::Vec3;
using rsc::env::Arena1v1;
using rsc::env::Arena1v1Soa;
using rsc::env::RlStateSoa;
using rsc::rl::HostRlEnv;
using rsc::rl::HostRlObsMap;
using rsc::rl::RlObsOutputDesc;
using rsc::rl::StepAccum;
using rsc::rl::StepperSpec;

constexpr float kSentinel = -9876.5f;

int g_checks = 0;
int g_failures = 0;
int g_profile_runs = 0;
int g_terminal_rows = 0;
int g_goal_terminals = 0;

void check(bool ok, const std::string& what) {
  ++g_checks;
  if (ok) return;
  ++g_failures;
  if (g_failures <= 100) std::printf("FAIL: %s\n", what.c_str());
}

std::string context(const char* scenario, const char* label, int32_t arena,
                    const char* what) {
  char buf[512];
  std::snprintf(buf, sizeof(buf), "%s %s arena %d: %s", scenario, label,
                arena, what);
  return std::string(buf);
}

std::string output_context(const char* scenario, const char* label,
                           int32_t arena, const std::string& output,
                           const char* what) {
  char buf[512];
  std::snprintf(buf, sizeof(buf), "%s %s arena %d output %s: %s", scenario,
                label, arena, output.c_str(), what);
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

void check_ok(std::expected<void, rsc::rl::SpecError> value,
              const char* what) {
  if (!value) {
    std::printf("operation failure %s: %s\n", what,
                rsc::rl::format_spec_error(value.error()).c_str());
    std::exit(2);
  }
}

struct Fixture {
  rsc::ArenaGeom geom;
  rsc::Broadphase bp;
  rsc::ArenaGrid grid;
  rsc::pads::PadLayout layout;
  rsc::env::Shared shared;
  rsc::car::Config cfg;

  explicit Fixture(const std::vector<rsc::TriMesh>& meshes)
      : geom(rsc::build_arena_geom(meshes)),
        bp(rsc::build_broadphase(meshes)),
        grid(rsc::build_arena_grid(geom)),
        layout(rsc::pads::make_pad_layout()),
        cfg(rsc::car::Config{}) {
    shared.arena = geom.view();
    shared.arena.grid = grid.view();
    shared.bp = bp.view();
    shared.layout = &layout;
    shared.cfg = cfg;
  }
};

StepperSpec make_spec(const char* profile) {
  StepperSpec spec;
  spec.action = rsc::rl::make_continuous_action_spec();
  if (std::strcmp(profile, "raw_flat") == 0) {
    spec.obs = rsc::rl::make_raw_flat_obs_spec();
  } else if (std::strcmp(profile, "nexto") == 0) {
    spec.obs = rsc::rl::make_nexto_obs_spec();
  } else {
    spec.obs = rsc::rl::make_nexto_packed_obs_spec();
  }
  spec.reward = rsc::rl::make_nexto_reward_spec();
  spec.reset = rsc::rl::make_default_reset_spec();
  spec.ticks_per_step = 8;
  spec.max_episode_steps = 4;
  spec.max_steps_since_touch = 225;
  spec.terminate_on_goal = true;
  spec.auto_reset = true;
  return spec;
}

std::vector<float> make_actions(int32_t n, int step) {
  std::vector<float> out(static_cast<size_t>(n) * 16, 0.f);
  for (int32_t i = 0; i < n; ++i) {
    for (int32_t p = 0; p < 2; ++p) {
      float* a = out.data() + (static_cast<size_t>(i) * 2 + p) * 8;
      const int key = step * 7 + i * 5 + p * 3;
      for (int c = 0; c < 5; ++c) {
        a[c] = static_cast<float>((key + c * 2) % 9 - 4) * 0.2f + 0.03f;
      }
      a[5] = ((key % 3) == 0) ? 1.0f : 0.0f;
      a[6] = ((key % 4) == 1) ? 1.0f : 0.0f;
      a[7] = ((key % 5) == 2) ? 1.0f : 0.0f;
    }
  }
  return out;
}

std::vector<uint32_t> snapshot_rl(HostRlEnv& env) {
  std::vector<uint32_t> out(
      static_cast<size_t>(rsc::env::soa::kRlStateWords), 0u);
  const rsc::env::RlStateSoaView view = env.rl_view();
  for (int32_t w = 0; w < rsc::env::soa::kRlStateWords; ++w) {
    out[static_cast<size_t>(w)] = view.get_word(w);
  }
  return out;
}

Arena1v1 advance_arena(const Arena1v1& from, const float* actions,
                       const Fixture& fx, int32_t ticks) {
  Arena1v1 expected = from;
  rsc::env::clear_1v1_events(expected);
  StepAccum acc;
  rsc::rl::clear_step_accum(acc);
  const rsc::car::Controls controls[2] = {
      rsc::env::decode_controls(actions),
      rsc::env::decode_controls(actions + 8)};
  (void)rsc::rl::step_cold_progress(expected, controls, fx.shared, ticks,
                                    acc);
  return expected;
}

void customize_raw(Arena1v1& a, int32_t i) {
  const float uu = rsc::kUuToBt;
  const float fi = static_cast<float>(i % 23);
  a.cars[0].pos = Vec3{(-1500.f + 41.f * fi) * uu,
                       (-2000.f + 67.f * fi) * uu,
                       (17.f + ((i % 3) == 0 ? 90.f : 0.f)) * uu};
  a.cars[1].pos = Vec3{(1400.f - 53.f * fi) * uu,
                       (1900.f - 47.f * fi) * uu, 17.f * uu};
  a.cars[0].vel = Vec3{(350.f + 29.f * fi) * uu,
                       (-210.f + 17.f * fi) * uu,
                       ((i % 4) == 0 ? 260.f : 0.f) * uu};
  a.cars[1].vel = Vec3{(-280.f - 19.f * fi) * uu,
                       (240.f - 13.f * fi) * uu, 0.f};
  a.cars[0].ang_vel = Vec3{0.3f * static_cast<float>(i % 5),
                           -0.45f * static_cast<float>(i % 3),
                           0.2f * static_cast<float>(i % 7)};
  a.cars[1].ang_vel = Vec3{-0.25f * static_cast<float>(i % 4),
                           0.35f * static_cast<float>(i % 5),
                           -0.15f * static_cast<float>(i % 3)};
  a.cars[0].boost = 100.f * static_cast<float>(i % 11) / 10.f;
  a.cars[1].boost = 100.f * static_cast<float>((i * 3) % 11) / 10.f;
  a.cars[0].is_on_ground = (i % 3) != 0;
  a.cars[0].has_jumped = (i % 4) == 0;
  a.cars[0].set_double_jumped((i % 8) == 0);
  a.cars[0].has_flipped = (i % 5) == 0;
  a.cars[0].is_flipping = (i % 6) == 0;
  a.cars[0].is_jumping = (i % 7) == 0;
  a.cars[0].is_supersonic = (i % 9) == 0;
  a.cars[0].set_boosting((i % 4) == 1);
  a.cars[1].is_on_ground = (i % 4) != 0;
  a.cars[1].has_flipped = (i % 3) == 0;
  a.cars[1].is_flipping = (i % 5) == 2;
  a.cars[1].is_jumping = (i % 6) == 1;
  a.cars[1].is_supersonic = (i % 8) == 2;
  if (i % 7 == 3) {
    a.cars[1].is_demoed = true;
    a.cars[1].demo_respawn_timer = 2.5f;
  }
  for (int32_t j = 0; j < rsc::pads::kNumPads; ++j) {
    a.pads.cooldown[j] =
        (j % 5 == 0) ? 0.f : 0.5f + 0.1f * static_cast<float>((i + j) % 9);
  }
  a.ball.pos = Vec3{(300.f - 31.f * fi) * uu, (250.f + 43.f * fi) * uu,
                    (120.f + 13.f * static_cast<float>(i % 6)) * uu};
  a.ball.vel = Vec3{(-420.f + 23.f * fi) * uu,
                    (380.f - 19.f * fi) * uu,
                    static_cast<float>((i % 3) - 1) * 180.f * uu};
  a.ball.ang_vel = Vec3{0.6f * static_cast<float>(i % 5),
                        -0.4f * static_cast<float>(i % 4),
                        0.8f * static_cast<float>(i % 6)};
}

void customize_moving(Arena1v1& a, int32_t i) {
  const float uu = rsc::kUuToBt;
  const float fi = static_cast<float>(i % 17);
  a.cars[0].pos = Vec3{(-600.f + 45.f * fi) * uu,
                       (-900.f + 37.f * fi) * uu, 17.f * uu};
  a.cars[1].pos = Vec3{(700.f - 39.f * fi) * uu,
                       (800.f - 29.f * fi) * uu, 17.f * uu};
  a.cars[0].vel = Vec3{(420.f + 17.f * fi) * uu,
                       (130.f - 11.f * fi) * uu, 0.f};
  a.cars[1].vel = Vec3{(-330.f + 13.f * fi) * uu,
                       (-160.f - 9.f * fi) * uu, 0.f};
  a.cars[0].ang_vel = Vec3{0.2f * static_cast<float>(i % 4),
                           -0.3f * static_cast<float>(i % 3), 0.f};
  a.cars[1].ang_vel = Vec3{-0.15f * static_cast<float>(i % 5),
                           0.25f * static_cast<float>(i % 4), 0.f};
  a.cars[0].boost = 100.f * static_cast<float>(i % 10) / 10.f;
  a.cars[1].boost = 100.f * static_cast<float>((i * 7) % 10) / 10.f;
  a.cars[0].is_on_ground = true;
  a.cars[1].is_on_ground = true;
  a.ball.pos = Vec3{(220.f - 21.f * fi) * uu, (180.f + 27.f * fi) * uu,
                    180.f * uu};
  a.ball.vel = Vec3{(-260.f + 19.f * fi) * uu,
                    (210.f - 17.f * fi) * uu, 90.f * uu};
  a.ball.ang_vel = Vec3{0.3f * static_cast<float>(i % 4), 0.2f,
                        0.35f * static_cast<float>(i % 5)};
  for (int32_t j = 0; j < rsc::pads::kNumPads; ++j) {
    if ((i + j) % 6 == 0) a.pads.cooldown[j] = 4.f + static_cast<float>(j % 5);
    else if ((i + j) % 9 == 0) a.pads.cooldown[j] = 0.f;
  }
}

struct ObsOptHarness {
  int32_t n = 0;
  rsc::rl::LoweredObs lowered;
  rsc::obs::ObsSectionList sections{};
  std::vector<RlObsOutputDesc> descs;
  std::vector<int64_t> offsets;
  std::vector<int64_t> padded_offsets;
  int64_t total_floats = 0;
  int64_t padded_floats = 0;
  std::vector<uint32_t> arena_words;
  std::vector<uint32_t> rl_words;
  Arena1v1Soa state{};
  RlStateSoa rl_state{};

  ObsOptHarness(const StepperSpec& s, int32_t count)
      : n(count),
        lowered(take(rsc::rl::lower_obs_spec(s.obs), "lower_obs_spec")) {
    sections = lowered.view();
    for (const rsc::rl::LoweredObsOutput& in : lowered.outputs) {
      RlObsOutputDesc d;
      d.output_id = in.output_id;
      d.layout = static_cast<int32_t>(in.layout);
      d.rank = in.rank;
      for (int a = 0; a < rsc::rl::kMaxOutputRank; ++a) d.sizes[a] = in.sizes[a];
      d.scope_players = in.scope_players;
      d.per_player_elements = in.per_player_elements;
      d.env_elements = in.env_elements;
      descs.push_back(d);
    }
    offsets.assign(descs.size(), 0);
    rsc::rl::make_obs_output_views(lowered, nullptr, n, nullptr,
                                   offsets.data());
    total_floats = lowered.total_arena_floats(n);
    padded_offsets.assign(descs.size(), 0);
    int64_t cursor = 0;
    for (size_t o = 0; o < descs.size(); ++o) {
      padded_offsets[o] = cursor;
      cursor += static_cast<int64_t>(n) * descs[o].env_elements + 7 +
                static_cast<int64_t>(o) * 3;
    }
    padded_floats = cursor + 13;
    arena_words.assign(static_cast<size_t>(rsc::env::kArena1v1Words) * n, 0u);
    rl_words.assign(static_cast<size_t>(rsc::env::soa::kRlStateWords) * n, 0u);
    state = Arena1v1Soa{arena_words.data(), n};
    rl_state = RlStateSoa{rl_words.data(), n};
  }

  void store(int32_t arena, const Arena1v1& a,
             const std::vector<uint32_t>& words) {
    rsc::env::store_arena1v1(state, arena, a);
    for (int32_t w = 0; w < rsc::env::soa::kRlStateWords; ++w) {
      rl_words[static_cast<size_t>(w) * n + arena] =
          words[static_cast<size_t>(w)];
    }
  }

  cudaError_t run(std::vector<float>& storage, const int64_t* offsets_ptr,
                  const int32_t* total_steps = nullptr) {
    return rsc::rl::launch_rl_obs_opt(
        state, rl_state, sections, descs.data(),
        static_cast<int32_t>(descs.size()), offsets_ptr, total_steps,
        storage.data(), n, nullptr);
  }
};

void print_float_diff(const float* got, const std::vector<float>& want,
                      int64_t elements) {
  int shown = 0;
  for (int64_t e = 0; e < elements && shown < 8; ++e) {
    uint32_t gb = 0, wb = 0;
    std::memcpy(&gb, got + e, sizeof(gb));
    std::memcpy(&wb, want.data() + e, sizeof(wb));
    if (gb != wb) {
      std::printf("  elem %lld want=%g (%08x) got=%g (%08x)\n",
                  static_cast<long long>(e), want[static_cast<size_t>(e)], wb,
                  got[e], gb);
      ++shown;
    }
  }
}

void compare_rows(const ObsOptHarness& h, const std::vector<int64_t>& row_offsets,
                  const std::vector<float>& storage,
                  const std::vector<HostRlObsMap>& refs, const char* scenario,
                  const char* label) {
  for (size_t o = 0; o < h.descs.size(); ++o) {
    const std::string& name = h.lowered.output_names[o];
    const int64_t elements = h.descs[o].env_elements;
    for (int32_t i = 0; i < h.n; ++i) {
      const auto it = refs[static_cast<size_t>(i)].find(name);
      check(it != refs[static_cast<size_t>(i)].end(),
            output_context(scenario, label, i, name, "missing host output"));
      if (it == refs[static_cast<size_t>(i)].end()) continue;
      check(static_cast<int64_t>(it->second.data.size()) == elements,
            output_context(scenario, label, i, name, "host size"));
      if (static_cast<int64_t>(it->second.data.size()) != elements) continue;
      const int64_t base = row_offsets[o] +
                           static_cast<int64_t>(i) * elements;
      const float* got = storage.data() + base;
      const bool same =
          std::memcmp(got, it->second.data.data(),
                      static_cast<size_t>(elements) * sizeof(float)) == 0;
      check(same, output_context(scenario, label, i, name, "values"));
      if (!same && g_failures <= 30) {
        std::printf("  %s %s arena %d output %s:\n", scenario, label, i,
                    name.c_str());
        print_float_diff(got, it->second.data, elements);
      }
    }
  }
}

void check_padded_gaps(const ObsOptHarness& h,
                       const std::vector<float>& storage, const char* scenario,
                       const char* label) {
  int64_t cursor = 0;
  bool gaps_ok = true;
  for (size_t o = 0; o < h.descs.size(); ++o) {
    const int64_t begin = h.padded_offsets[o];
    const int64_t end =
        begin + static_cast<int64_t>(h.n) * h.descs[o].env_elements;
    for (int64_t p = cursor; p < begin; ++p) {
      uint32_t bits = 0, sentinel_bits = 0;
      std::memcpy(&bits, storage.data() + p, sizeof(bits));
      std::memcpy(&sentinel_bits, &kSentinel, sizeof(sentinel_bits));
      if (bits != sentinel_bits) gaps_ok = false;
    }
    cursor = end;
  }
  for (int64_t p = cursor; p < static_cast<int64_t>(storage.size()); ++p) {
    uint32_t bits = 0, sentinel_bits = 0;
    std::memcpy(&bits, storage.data() + p, sizeof(bits));
    std::memcpy(&sentinel_bits, &kSentinel, sizeof(sentinel_bits));
    if (bits != sentinel_bits) gaps_ok = false;
  }
  check(gaps_ok, context(scenario, label, -1, "padding unchanged"));
}

bool all_sentinel(const float* data, int64_t count) {
  for (int64_t p = 0; p < count; ++p) {
    uint32_t bits = 0, sentinel_bits = 0;
    std::memcpy(&bits, data + p, sizeof(bits));
    std::memcpy(&sentinel_bits, &kSentinel, sizeof(sentinel_bits));
    if (bits != sentinel_bits) return false;
  }
  return true;
}

void run_normal_obs_checks(ObsOptHarness& h,
                           const std::vector<HostRlObsMap>& refs,
                           const std::vector<uint32_t>& ticks,
                           const char* scenario) {
  std::vector<float> storage(static_cast<size_t>(h.total_floats), kSentinel);
  check(h.run(storage, h.offsets.data()) == cudaSuccess,
        context(scenario, "explicit offsets", -1, "launch"));
  compare_rows(h, h.offsets, storage, refs, scenario, "explicit offsets");

  std::vector<float> implicit(static_cast<size_t>(h.total_floats), kSentinel);
  check(h.run(implicit, nullptr) == cudaSuccess,
        context(scenario, "implicit offsets", -1, "launch"));
  compare_rows(h, h.offsets, implicit, refs, scenario, "implicit offsets");
  check(implicit == storage,
        context(scenario, "implicit offsets", -1, "same as explicit"));

  std::vector<float> padded(static_cast<size_t>(h.padded_floats), kSentinel);
  check(h.run(padded, h.padded_offsets.data()) == cudaSuccess,
        context(scenario, "padded offsets", -1, "launch"));
  compare_rows(h, h.padded_offsets, padded, refs, scenario, "padded offsets");
  check_padded_gaps(h, padded, scenario, "padded offsets");

  std::vector<int32_t> total_steps(h.n, 0);
  for (int32_t i = 0; i < h.n; ++i) {
    total_steps[static_cast<size_t>(i)] =
        static_cast<int32_t>(ticks[static_cast<size_t>(i)]);
  }
  std::vector<float> with_total(static_cast<size_t>(h.padded_floats),
                                kSentinel);
  check(h.run(with_total, h.padded_offsets.data(), total_steps.data()) ==
            cudaSuccess,
        context(scenario, "total_steps", -1, "launch"));
  compare_rows(h, h.padded_offsets, with_total, refs, scenario,
               "total_steps");
  check_padded_gaps(h, with_total, scenario, "total_steps");
}

void build_normal_samples(ObsOptHarness& h, HostRlEnv& env, const Fixture& fx,
                          const char* scenario,
                          std::vector<HostRlObsMap>& refs,
                          std::vector<uint32_t>& ticks) {
  const int32_t n = h.n;
  for (int32_t i = 0; i < n; ++i) {
    const uint32_t seed =
        0x1234abcdu ^ (static_cast<uint32_t>(i + 1) * 0x9e3779b9u);
    check_ok(env.reset(seed), "HostRlEnv::reset");
    const int kind = i % 4;
    if (kind == 0) {
      refs[static_cast<size_t>(i)] = env.obs();
    } else if (kind == 1) {
      Arena1v1 a = env.arena();
      rsc::env::clear_1v1_events(a);
      customize_raw(a, i);
      check_ok(env.set_state(a), "HostRlEnv::set_state raw");
      refs[static_cast<size_t>(i)] = env.obs();
    } else {
      Arena1v1 a = env.arena();
      rsc::env::clear_1v1_events(a);
      customize_moving(a, i);
      check_ok(env.set_state(a), "HostRlEnv::set_state moving");
      const int steps = kind == 2 ? 1 : 2;
      for (int s = 0; s < steps; ++s) {
        const std::vector<float> actions = make_actions(n, s);
        const float* act = actions.data() + static_cast<size_t>(i) * 16;
        const int32_t tick_count = 1 + ((i * 5 + s * 3) % 8);
        auto result =
            env.step(std::span<const float>(act, 16), tick_count);
        check(result.has_value(),
              context(scenario, "sample step", i, "host step ok"));
        if (result) {
          check(!result->done,
                context(scenario, "sample step", i, "not done"));
        }
      }
      refs[static_cast<size_t>(i)] = env.obs();
    }
    const Arena1v1 sample = env.arena();
    ticks[static_cast<size_t>(i)] = sample.tick;
    h.store(i, sample, snapshot_rl(env));
  }
}

void build_terminal_samples(HostRlEnv& env, const Fixture& fx,
                            const char* scenario, int32_t n,
                            std::vector<Arena1v1>& term_states,
                            std::vector<std::vector<uint32_t>>& term_rl,
                            std::vector<HostRlObsMap>& term_refs,
                            std::vector<uint8_t>& terminated) {
  const std::vector<float> goal_actions = make_actions(4, 3);
  for (int32_t i = 0; i < n; ++i) {
    check_ok(env.reset(0x5a17c0deu ^ (static_cast<uint32_t>(i + 1) * 0x85ebca6bu)),
             "terminal reset");
    const bool goal_row = (i % 2) == 0;
    if (goal_row) {
      const int32_t k = i % 4;
      Arena1v1 a = env.arena();
      rsc::env::clear_1v1_events(a);
      a.cars[0].pos = Vec3{-3200.f * rsc::kUuToBt, -3000.f * rsc::kUuToBt,
                           17.f * rsc::kUuToBt};
      a.cars[1].pos = Vec3{3200.f * rsc::kUuToBt, -3000.f * rsc::kUuToBt,
                           17.f * rsc::kUuToBt};
      a.cars[0].vel = Vec3{};
      a.cars[1].vel = Vec3{};
      const float y = 4600.f + static_cast<float>(k) * 35.f;
      const float vy = 9000.f + static_cast<float>(k) * 250.f;
      a.ball = rsc::ball::from_uu({0.f, y, 300.f}, {0.f, vy, 0.f}, {});
      check_ok(env.set_state(a), "set_state goal");
    } else {
      Arena1v1 a = env.arena();
      rsc::env::clear_1v1_events(a);
      customize_moving(a, i);
      check_ok(env.set_state(a), "set_state trunc");
    }
    for (int attempt = 0; attempt < 4; ++attempt) {
      std::vector<float> actions =
          goal_row && attempt == 0 ? goal_actions : make_actions(n, attempt + 4);
      const float* act =
          goal_row && attempt == 0
              ? actions.data() + static_cast<size_t>(i % 4) * 16
              : actions.data() + static_cast<size_t>(i) * 16;
      const int32_t ticks =
          (goal_row && attempt == 0) ? 24
                                     : 1 + ((i + attempt * 3) % 8);
      const std::vector<uint32_t> pre_rl = snapshot_rl(env);
      const Arena1v1 pre_arena = env.arena();
      const Arena1v1 expected =
          advance_arena(pre_arena, act, fx, ticks);
      auto result = env.step(std::span<const float>(act, 16), ticks);
      check(result.has_value(),
            context(scenario, "terminal step", i, "host step ok"));
      if (!result) break;
      check(!result->done || result->terminal_obs.has_value(),
            context(scenario, "terminal step", i, "terminal_obs present"));
      if (!result->done) continue;
      term_states[static_cast<size_t>(i)] = expected;
      term_rl[static_cast<size_t>(i)] = pre_rl;
      if (result->terminal_obs) {
        term_refs[static_cast<size_t>(i)] = *result->terminal_obs;
      }
      terminated[static_cast<size_t>(i)] =
          result->terminated ? 1u : 0u;
      ++g_terminal_rows;
      if (result->terminated) ++g_goal_terminals;
      break;
    }
    check(!term_rl[static_cast<size_t>(i)].empty(),
          context(scenario, "terminal", i, "reached done"));
  }
}

RlStateSoa make_terminal_soa(const std::vector<std::vector<uint32_t>>& term_rl,
                             std::vector<uint32_t>& words, int32_t n) {
  words.assign(static_cast<size_t>(rsc::env::soa::kRlStateWords) * n, 0u);
  for (int32_t i = 0; i < n; ++i) {
    check(static_cast<int32_t>(term_rl[static_cast<size_t>(i)].size()) ==
              rsc::env::soa::kRlStateWords,
          context("terminal", "soa", i, "rl snapshot size"));
    if (static_cast<int32_t>(term_rl[static_cast<size_t>(i)].size()) !=
        rsc::env::soa::kRlStateWords)
      continue;
    for (int32_t w = 0; w < rsc::env::soa::kRlStateWords; ++w) {
      words[static_cast<size_t>(w) * n + i] =
          term_rl[static_cast<size_t>(i)][static_cast<size_t>(w)];
    }
  }
  return RlStateSoa{words.data(), n};
}

cudaError_t launch_terminal_opt(
    const ObsOptHarness& h, const std::vector<Arena1v1>& term_states,
    const uint8_t* mask, RlStateSoa term_soa, std::vector<float>& storage,
    const int64_t* offsets_ptr) {
  return rsc::rl::launch_rl_obs_terminal_opt(
      term_states.data(), mask, term_soa, h.sections, h.descs.data(),
      static_cast<int32_t>(h.descs.size()), offsets_ptr, nullptr,
      storage.data(), h.n, nullptr);
}

void compare_terminal_masked(const ObsOptHarness& h,
                             const std::vector<float>& storage,
                             const std::vector<HostRlObsMap>& term_refs,
                             const std::vector<uint8_t>& mask,
                             const char* scenario) {
  for (size_t o = 0; o < h.descs.size(); ++o) {
    const std::string& name = h.lowered.output_names[o];
    const int64_t elements = h.descs[o].env_elements;
    for (int32_t i = 0; i < h.n; ++i) {
      const int64_t base = h.padded_offsets[o] +
                           static_cast<int64_t>(i) * elements;
      const float* got = storage.data() + base;
      if (mask[static_cast<size_t>(i)] == 0) {
        check(all_sentinel(got, elements),
              output_context(scenario, "masked", i, name, "row untouched"));
        continue;
      }
      const auto it = term_refs[static_cast<size_t>(i)].find(name);
      check(it != term_refs[static_cast<size_t>(i)].end(),
            output_context(scenario, "masked", i, name, "host terminal"));
      if (it == term_refs[static_cast<size_t>(i)].end()) continue;
      check(static_cast<int64_t>(it->second.data.size()) == elements,
            output_context(scenario, "masked", i, name, "size"));
      if (static_cast<int64_t>(it->second.data.size()) != elements) continue;
      const bool same =
          std::memcmp(got, it->second.data.data(),
                      static_cast<size_t>(elements) * sizeof(float)) == 0;
      check(same, output_context(scenario, "masked", i, name, "terminal values"));
      if (!same && g_failures <= 30) {
        std::printf("  %s masked arena %d output %s:\n", scenario, i,
                    name.c_str());
        print_float_diff(got, it->second.data, elements);
      }
    }
  }
  check_padded_gaps(h, storage, scenario, "masked gaps");
}

void run_terminal_checks(ObsOptHarness& h,
                         const std::vector<Arena1v1>& term_states,
                         const std::vector<std::vector<uint32_t>>& term_rl,
                         const std::vector<HostRlObsMap>& term_refs,
                         const std::vector<uint8_t>& terminated,
                         const char* scenario) {
  std::vector<uint32_t> words;
  const RlStateSoa term_soa = make_terminal_soa(term_rl, words, h.n);
  std::vector<uint8_t> full(h.n, 1u);
  std::vector<float> all_rows(static_cast<size_t>(h.padded_floats), kSentinel);
  check(launch_terminal_opt(h, term_states, nullptr, term_soa, all_rows,
                            h.padded_offsets.data()) == cudaSuccess,
        context(scenario, "terminal mask=null", -1, "launch"));
  compare_terminal_masked(h, all_rows, term_refs, full, scenario);

  std::vector<float> explicit_mask(static_cast<size_t>(h.padded_floats),
                                   kSentinel);
  check(launch_terminal_opt(h, term_states, full.data(), term_soa,
                            explicit_mask, h.padded_offsets.data()) ==
            cudaSuccess,
        context(scenario, "terminal mask=1", -1, "launch"));
  check(explicit_mask == all_rows,
        context(scenario, "terminal mask=1", -1, "same as null mask"));

  std::vector<uint8_t> mixed(h.n, 0u);
  for (int32_t i = 0; i < h.n; ++i) {
    if (i % 5 == 0) mixed[static_cast<size_t>(i)] = 0u;
    else if (i % 7 == 0) mixed[static_cast<size_t>(i)] = 2u;
    else mixed[static_cast<size_t>(i)] = 1u;
  }
  std::vector<float> mixed_storage(static_cast<size_t>(h.padded_floats),
                                   kSentinel);
  check(launch_terminal_opt(h, term_states, mixed.data(), term_soa,
                            mixed_storage, h.padded_offsets.data()) ==
            cudaSuccess,
        context(scenario, "terminal mixed mask", -1, "launch"));
  compare_terminal_masked(h, mixed_storage, term_refs, mixed, scenario);

  std::vector<uint8_t> zeros(h.n, 0u);
  std::vector<float> untouched(static_cast<size_t>(h.padded_floats), kSentinel);
  check(launch_terminal_opt(h, term_states, zeros.data(), term_soa, untouched,
                            h.padded_offsets.data()) == cudaSuccess,
        context(scenario, "terminal mask=0", -1, "launch"));
  check(all_sentinel(untouched.data(),
                     static_cast<int64_t>(untouched.size())),
        context(scenario, "terminal mask=0", -1, "all rows untouched"));

  std::vector<uint8_t> only_last(h.n, 0u);
  only_last[static_cast<size_t>(h.n - 1)] = 1u;
  std::vector<float> last_storage(static_cast<size_t>(h.padded_floats),
                                  kSentinel);
  check(launch_terminal_opt(h, term_states, only_last.data(), term_soa,
                            last_storage, h.padded_offsets.data()) ==
            cudaSuccess,
        context(scenario, "terminal only last", -1, "launch"));
  compare_terminal_masked(h, last_storage, term_refs, only_last, scenario);

  std::vector<uint8_t> only_first(h.n, 0u);
  only_first[0] = 3u;
  std::vector<float> first_storage(static_cast<size_t>(h.padded_floats),
                                   kSentinel);
  check(launch_terminal_opt(h, term_states, only_first.data(), term_soa,
                            first_storage, h.padded_offsets.data()) ==
            cudaSuccess,
        context(scenario, "terminal only first", -1, "launch"));
  compare_terminal_masked(h, first_storage, term_refs, only_first, scenario);
  (void)terminated;
}

void check_empty_launches(ObsOptHarness& h,
                          const std::vector<Arena1v1>& term_states,
                          RlStateSoa term_soa) {
  std::vector<float> storage(static_cast<size_t>(h.padded_floats), kSentinel);
  check(rsc::rl::launch_rl_obs_opt(h.state, h.rl_state, h.sections,
                                   h.descs.data(),
                                   static_cast<int32_t>(h.descs.size()),
                                   h.padded_offsets.data(), nullptr, nullptr,
                                   0, nullptr) == cudaSuccess,
        "zero count normal launch");
  check(rsc::rl::launch_rl_obs_opt(h.state, h.rl_state, h.sections,
                                   h.descs.data(), 0, h.padded_offsets.data(),
                                   nullptr, storage.data(), h.n, nullptr) ==
            cudaSuccess,
        "zero outputs normal launch");
  check(rsc::rl::launch_rl_obs_opt(h.state, h.rl_state, h.sections, nullptr,
                                   0, nullptr, nullptr, nullptr, h.n,
                                   nullptr) == cudaSuccess,
        "null normal launch");
  check(rsc::rl::launch_rl_obs_terminal_opt(
            nullptr, nullptr, term_soa, h.sections, h.descs.data(),
            static_cast<int32_t>(h.descs.size()), h.padded_offsets.data(),
            nullptr, storage.data(), h.n, nullptr) == cudaSuccess,
        "null terminal states launch");
  check(rsc::rl::launch_rl_obs_terminal_opt(
            term_states.data(), nullptr, term_soa, h.sections, h.descs.data(),
            static_cast<int32_t>(h.descs.size()), h.padded_offsets.data(),
            nullptr, nullptr, h.n, nullptr) == cudaSuccess,
        "null terminal obs launch");
  check(rsc::rl::launch_rl_obs_terminal_opt(
            term_states.data(), nullptr, term_soa, h.sections, h.descs.data(),
            static_cast<int32_t>(h.descs.size()), h.padded_offsets.data(),
            nullptr, storage.data(), 0, nullptr) == cudaSuccess,
        "zero count terminal launch");
  check(all_sentinel(storage.data(), static_cast<int64_t>(storage.size())),
        "empty launches leave storage untouched");
}

void run_profile(const char* name, const char* profile, const Fixture& fx,
                 int32_t n) {
  const StepperSpec spec = make_spec(profile);
  auto env = take(HostRlEnv::create(spec, fx.geom, fx.bp, fx.layout, fx.cfg,
                                    {}, true),
                  "HostRlEnv::create");
  ObsOptHarness h(spec, n);
  std::vector<HostRlObsMap> refs(static_cast<size_t>(n));
  std::vector<uint32_t> ticks(static_cast<size_t>(n), 0u);
  build_normal_samples(h, *env, fx, name, refs, ticks);
  run_normal_obs_checks(h, refs, ticks, name);
  std::vector<Arena1v1> term_states(static_cast<size_t>(n));
  std::vector<std::vector<uint32_t>> term_rl(static_cast<size_t>(n));
  std::vector<HostRlObsMap> term_refs(static_cast<size_t>(n));
  std::vector<uint8_t> terminated(static_cast<size_t>(n), 0u);
  build_terminal_samples(*env, fx, name, n, term_states, term_rl, term_refs,
                         terminated);
  run_terminal_checks(h, term_states, term_rl, term_refs, terminated, name);
  std::vector<uint32_t> words;
  const RlStateSoa term_soa = make_terminal_soa(term_rl, words, n);
  check_empty_launches(h, term_states, term_soa);
  ++g_profile_runs;
  std::printf(
      "%s: %d arenas, %zu outputs, lowered scalar=%zu entity=%zu pad=%zu "
      "action=%zu, total_floats=%lld\n",
      name, n, h.descs.size(), h.lowered.scalar_blocks.size(),
      h.lowered.entity_tokens.size(), h.lowered.pad_tokens.size(),
      h.lowered.action_histories.size(),
      static_cast<long long>(h.total_floats));
}

bool same_float_bits(float a, float b) {
  uint32_t x = 0;
  uint32_t y = 0;
  std::memcpy(&x, &a, sizeof(x));
  std::memcpy(&y, &b, sizeof(y));
  return x == y;
}

void copy_harness_state(ObsOptHarness& dst, const ObsOptHarness& src) {
  dst.arena_words = src.arena_words;
  dst.rl_words = src.rl_words;
  dst.state = Arena1v1Soa{dst.arena_words.data(), dst.n};
  dst.rl_state = RlStateSoa{dst.rl_words.data(), dst.n};
}

void run_packed_parity(const Fixture& fx, int32_t n) {
  const StepperSpec nexto_spec = make_spec("nexto");
  const StepperSpec packed_spec = make_spec("nexto_packed");
  auto env = take(HostRlEnv::create(nexto_spec, fx.geom, fx.bp, fx.layout,
                                    fx.cfg, {}, true),
                  "HostRlEnv::create packed parity");
  ObsOptHarness nexto(nexto_spec, n);
  ObsOptHarness packed(packed_spec, n);
  check(nexto.descs.size() == 2 && packed.descs.size() == 2,
        "packed parity output counts");
  check(packed.lowered.output_names.size() == 2 &&
            packed.lowered.output_names[0] == "q" &&
            packed.lowered.output_names[1] == "kvp",
        "packed parity output names");
  if (nexto.descs.size() != 2 || packed.descs.size() != 2) return;
  check(nexto.descs[0].env_elements == 64 &&
            nexto.descs[1].env_elements == 2 * 37 * 24 &&
            packed.descs[0].env_elements == 64 &&
            packed.descs[1].env_elements == 2 * 242,
        "packed parity output sizes");
  std::vector<HostRlObsMap> refs(static_cast<size_t>(n));
  std::vector<uint32_t> ticks(static_cast<size_t>(n), 0u);
  build_normal_samples(nexto, *env, fx, "packed parity", refs, ticks);
  copy_harness_state(packed, nexto);
  std::vector<float> nexto_storage(
      static_cast<size_t>(nexto.total_floats), kSentinel);
  std::vector<float> packed_storage(
      static_cast<size_t>(packed.total_floats), kSentinel);
  check(nexto.run(nexto_storage, nexto.offsets.data()) == cudaSuccess,
        "packed parity nexto launch");
  check(packed.run(packed_storage, packed.offsets.data()) == cudaSuccess,
        "packed parity packed launch");
  constexpr int32_t kPadFields[5] = {5, 6, 7, 20, 21};
  int64_t q_mismatches = 0;
  int64_t kvp_mismatches = 0;
  for (int32_t i = 0; i < n; ++i) {
    for (int32_t p = 0; p < 2; ++p) {
      const float* nq = nexto_storage.data() + nexto.offsets[0] +
                        static_cast<int64_t>(i) * nexto.descs[0].env_elements +
                        static_cast<int64_t>(p) * 32;
      const float* pq = packed_storage.data() + packed.offsets[0] +
                        static_cast<int64_t>(i) * packed.descs[0].env_elements +
                        static_cast<int64_t>(p) * 32;
      for (int32_t j = 0; j < 32; ++j) {
        if (!same_float_bits(nq[j], pq[j])) ++q_mismatches;
      }
      const float* nkv =
          nexto_storage.data() + nexto.offsets[1] +
          static_cast<int64_t>(i) * nexto.descs[1].env_elements +
          static_cast<int64_t>(p) * 37 * 24;
      const float* pkv =
          packed_storage.data() + packed.offsets[1] +
          static_cast<int64_t>(i) * packed.descs[1].env_elements +
          static_cast<int64_t>(p) * 242;
      for (int32_t j = 0; j < 3 * 24; ++j) {
        if (!same_float_bits(nkv[j], pkv[j])) ++kvp_mismatches;
      }
      for (int32_t k = 0; k < 34; ++k) {
        for (int32_t f = 0; f < 5; ++f) {
          if (!same_float_bits(nkv[(3 + k) * 24 + kPadFields[f]],
                               pkv[72 + k * 5 + f])) {
            ++kvp_mismatches;
          }
        }
      }
    }
  }
  check(q_mismatches == 0, "packed parity q bit-exact");
  check(kvp_mismatches == 0, "packed parity kvp bit-exact");
  std::printf(
      "nexto_packed parity: %d arenas, q_mismatches=%lld, "
      "kvp_mismatches=%lld\n",
      n, static_cast<long long>(q_mismatches),
      static_cast<long long>(kvp_mismatches));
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
  run_profile("raw_flat", "raw_flat", fx, 70);
  run_profile("nexto", "nexto", fx, 67);
  run_profile("nexto_packed", "nexto_packed", fx, 67);
  run_packed_parity(fx, 23);
  std::printf(
      "rl obs opt host simulation: %d checks, %d failures, %d profiles, "
      "%d terminal rows, %d goal terminals\n",
      g_checks, g_failures, g_profile_runs, g_terminal_rows,
      g_goal_terminals);
  return g_failures == 0 ? 0 : 1;
}
