#include "rsc/interior_box.h"
#include "rsc/rl_host_env.h"

#include <cstddef>
#include <utility>
#include <vector>

namespace rsc::rl {
namespace {

SpecError make_spec_error(SpecErrorCode code, const char* path,
                          const char* detail) {
  return SpecError{code, path, detail};
}

uint32_t normalized_seed(uint32_t seed) { return seed != 0u ? seed : 1u; }

uint32_t host_next_seed(uint32_t stored) {
  uint32_t state = stored != 0u ? stored : 1u;
  const uint32_t next = env::xorshift32(state);
  return next != 0u ? next : 1u;
}

}  // namespace

std::expected<std::unique_ptr<HostRlEnv>, SpecError> HostRlEnv::create(
    const StepperSpec& spec, const ArenaGeom& geom, const Broadphase& bp,
    const pads::PadLayout& layout, const car::Config& cfg,
    std::span<const float> action_table, bool collect_final_obs) {
  auto valid = validate_stepper_spec(spec);
  if (!valid) return std::unexpected(valid.error());
  auto lowered = lower_obs_spec(spec.obs);
  if (!lowered) return std::unexpected(lowered.error());
  if (lowered->outputs.empty()) {
    return std::unexpected(make_spec_error(SpecErrorCode::kNullOutput,
                                           "obs.outputs",
                                           "observation spec has no outputs"));
  }
  if (lowered->outputs.size() > static_cast<size_t>(obs::kObsMaxOutputs)) {
    return std::unexpected(make_spec_error(SpecErrorCode::kTooManyOutputs,
                                           "obs.outputs",
                                           "too many observation outputs"));
  }
  if (lowered->output_names.size() != lowered->outputs.size()) {
    return std::unexpected(
        make_spec_error(SpecErrorCode::kTooManyOutputs, "obs.outputs",
                        "observation output names mismatch"));
  }
  auto reward_cfg = lower_stepper_reward(spec);
  if (!reward_cfg) return std::unexpected(reward_cfg.error());
  auto reset_cfg = lower_reset_spec(spec.reset);
  if (!reset_cfg) return std::unexpected(reset_cfg.error());
  std::unique_ptr<HostRlEnv> env(new HostRlEnv(spec, geom, bp, layout, cfg,
                                               std::move(*lowered), *reward_cfg,
                                               *reset_cfg));
  env->collect_final_obs_ = collect_final_obs;
  if (!action_table.empty()) {
    auto table = env->set_action_table(action_table);
    if (!table) return std::unexpected(table.error());
  }
  return env;
}

HostRlEnv::HostRlEnv(const StepperSpec& spec, const ArenaGeom& geom,
                     const Broadphase& bp, const pads::PadLayout& layout,
                     const car::Config& cfg, LoweredObs lowered,
                     const reward::RewardConfig& reward_cfg,
                     const LoweredReset& reset_cfg)
    : spec_(spec),
      geom_(geom),
      bp_(bp),
      layout_(layout),
      cfg_(cfg),
      rl_words_(static_cast<size_t>(env::soa::kRlStateWords), 0u),
      rl_state_{rl_words_.data(), 1},
      lowered_(std::move(lowered)),
      reward_cfg_(reward_cfg),
      reset_cfg_(reset_cfg.config),
      reset_params_(reset_cfg.params) {
  shared_.arena = geom_.view();
  shared_.bp = bp_.view();
  shared_.layout = &layout_;
  shared_.cfg = cfg_;
  env::fill_interior_boxes(shared_, geom_.tris.data(),
                           static_cast<int32_t>(geom_.tris.size()));
  clear_step_accum(accum_);
  clear_and_init_history();
  update_obs();
}

std::expected<void, SpecError> HostRlEnv::set_action_table(
    std::span<const float> table) {
  auto valid = validate_action_spec(spec_.action);
  if (!valid) return std::unexpected(valid.error());
  if (spec_.action.kind == ActionKind::kContinuous8) {
    if (!table.empty()) {
      return std::unexpected(make_spec_error(
          SpecErrorCode::kInvalidActionKind, "action.table",
          "continuous action spec does not accept a lookup table"));
    }
    action_table_.clear();
    return {};
  }
  const size_t rows = static_cast<size_t>(spec_.action.rows);
  const size_t expected = rows * static_cast<size_t>(kActionWidth);
  if (table.size() != expected) {
    const SpecErrorCode code = table.size() < expected
                                   ? SpecErrorCode::kActionTableTooSmall
                                   : SpecErrorCode::kActionRowsOutOfRange;
    return std::unexpected(make_spec_error(
        code, "action.table", "action table shape must be rows x 8"));
  }
  action_table_.assign(table.begin(), table.end());
  return {};
}

void HostRlEnv::clear_and_init_history() {
  env::RlStateSoaView view = env::rl_state_view(rl_state_, 0);
  view.clear();
  initialize_history_from_state(rl_state_, 0, arena_);
}

HostRlObsMap HostRlEnv::build_obs() const {
  obs::ObsSnapshot snapshot{};
  const env::RlStateSoaView state_view = env::rl_state_view(rl_state_, 0);
  fill_obs_snapshot(arena_, &rl_state_, 0, state_view.episode_steps(),
                    static_cast<int32_t>(arena_.tick), snapshot);
  HostRlObsMap out;
  const size_t count = lowered_.outputs.size();
  std::vector<obs::ObsOutputView> views(count);
  for (size_t i = 0; i < count; ++i) {
    const LoweredObsOutput& desc = lowered_.outputs[i];
    HostRlObs& tensor = out[lowered_.output_names[i]];
    tensor.shape.assign(desc.sizes, desc.sizes + desc.rank);
    tensor.data.assign(static_cast<size_t>(desc.env_elements), 0.f);
    const int32_t width = static_cast<int32_t>(desc.per_player_elements);
    views[i].data = tensor.data.data();
    views[i].width = width;
    views[i].player_stride = desc.scope_players == 2 ? width : 0;
  }
  obs::evaluate_obs_spec(lowered_.view(), snapshot, views.data(),
                         static_cast<int32_t>(count));
  return out;
}

void HostRlEnv::update_obs() { obs_ = build_obs(); }

std::expected<void, SpecError> HostRlEnv::reset(uint32_t seed,
                                                bool force_kickoff) {
  const uint32_t mixed = normalized_seed(seed ^ 0x9e3779b9u);
  (void)reset::reset_arena(arena_, reset_cfg_, reset_params_, mixed,
                           force_kickoff);
  clear_step_accum(accum_);
  env::RlStateSoaView view = env::rl_state_view(rl_state_, 0);
  view.clear();
  initialize_history_from_state(rl_state_, 0, arena_);
  view.set_rng_state(mixed);
  view.set_episode_count(0u);
  update_obs();
  return {};
}

std::expected<void, SpecError> HostRlEnv::set_state(
    const env::Arena1v1& state) {
  arena_ = state;
  clear_step_accum(accum_);
  clear_and_init_history();
  update_obs();
  return {};
}

std::expected<void, SpecError> HostRlEnv::set_state(
    std::span<const float> ball, std::span<const float> cars,
    std::span<const int32_t> flags, std::span<const float> pads) {
  if (ball.size() != static_cast<size_t>(env::kExport1v1BallWidth)) {
    return std::unexpected(make_spec_error(SpecErrorCode::kNullOutput,
                                           "set_state.ball",
                                           "ball must contain 9 floats"));
  }
  const size_t car_floats = static_cast<size_t>(2 * env::kExport1v1CarWidth);
  if (cars.size() != car_floats) {
    return std::unexpected(make_spec_error(SpecErrorCode::kNullOutput,
                                           "set_state.cars",
                                           "cars must contain 2 x 20 floats"));
  }
  if (!flags.empty() && flags.size() != 2u) {
    return std::unexpected(make_spec_error(SpecErrorCode::kNullOutput,
                                           "set_state.flags",
                                           "flags must contain 2 entries"));
  }
  if (!pads.empty() && pads.size() != static_cast<size_t>(pads::kNumPads)) {
    return std::unexpected(make_spec_error(SpecErrorCode::kNullOutput,
                                           "set_state.pads",
                                           "pads must contain 34 cooldowns"));
  }
  env::Arena1v1 a = arena_;
  const float* b = ball.data();
  a.ball =
      ball::from_uu({b[0], b[1], b[2]}, {b[3], b[4], b[5]}, {b[6], b[7], b[8]});
  for (int32_t k = 0; k < 2; ++k) {
    const float* ci =
        cars.data() + static_cast<size_t>(k) * env::kExport1v1CarWidth;
    car::State s{};
    s.pos = Vec3{ci[0], ci[1], ci[2]} * kUuToBt;
    s.vel = Vec3{ci[3], ci[4], ci[5]} * kUuToBt;
    s.ang_vel = Vec3{ci[6], ci[7], ci[8]};
    s.basis = {{ci[9], ci[10], ci[11]},
               {ci[12], ci[13], ci[14]},
               {ci[15], ci[16], ci[17]}};
    s.boost = ci[18];
    s.demo_respawn_timer = ci[19];
    if (!flags.empty()) {
      const int32_t f = flags[static_cast<size_t>(k)];
      s.is_on_ground = (f & env::kFlagOnGround) != 0;
      s.has_jumped = (f & env::kFlagHasJumped) != 0;
      s.has_double_jumped = (f & env::kFlagHasDoubleJumped) != 0;
      s.has_flipped = (f & env::kFlagHasFlipped) != 0;
      s.is_flipping = (f & env::kFlagIsFlipping) != 0;
      s.is_jumping = (f & env::kFlagIsJumping) != 0;
      s.is_supersonic = (f & env::kFlagIsSupersonic) != 0;
      s.is_demoed = (f & env::kFlagIsDemoed) != 0;
      s.world_contact = (f & env::kFlagWorldContact) != 0;
    } else {
      const float max_speed = 2200.f * kUuToBt;
      s.is_supersonic = length2(s.vel) >= max_speed * max_speed;
    }
    a.cars[k] = s;
  }
  if (!pads.empty()) {
    for (int32_t j = 0; j < pads::kNumPads; ++j) {
      a.pads.cooldown[j] = pads[static_cast<size_t>(j)];
      a.pads.prev_locked[j] = 0;
    }
  }
  env::clear_1v1_events(a);
  arena_ = a;
  clear_step_accum(accum_);
  clear_and_init_history();
  update_obs();
  return {};
}

std::expected<HostRlStepResult, SpecError> HostRlEnv::step(
    std::span<const float> actions, int32_t ticks) {
  if (spec_.action.kind != ActionKind::kContinuous8) {
    return std::unexpected(
        make_spec_error(SpecErrorCode::kInvalidActionKind, "step.actions",
                        "continuous actions require a continuous action spec"));
  }
  if (actions.size() != static_cast<size_t>(2 * env::kControlWidth)) {
    return std::unexpected(make_spec_error(SpecErrorCode::kActionTableTooSmall,
                                           "step.actions",
                                           "continuous actions must be 2 x 8"));
  }
  float next_action[2][kActionWidth] = {};
  for (int32_t p = 0; p < 2; ++p) {
    for (int32_t c = 0; c < kActionWidth; ++c) {
      next_action[p][c] = actions[static_cast<size_t>(p * kActionWidth + c)];
    }
  }
  car::Controls controls[2] = {env::decode_controls(next_action[0]),
                               env::decode_controls(next_action[1])};
  return step_decoded(next_action, controls, ticks);
}

std::expected<HostRlStepResult, SpecError> HostRlEnv::step_discrete(
    std::span<const int32_t> action_indices, int32_t ticks) {
  if (spec_.action.kind != ActionKind::kDiscreteLookup) {
    return std::unexpected(make_spec_error(
        SpecErrorCode::kInvalidActionKind, "step.actions",
        "discrete actions require a discrete lookup action spec"));
  }
  if (action_indices.size() != 2u) {
    return std::unexpected(make_spec_error(SpecErrorCode::kActionTableTooSmall,
                                           "step.actions",
                                           "discrete actions must be 2 rows"));
  }
  float next_action[2][kActionWidth] = {};
  car::Controls controls[2];
  for (int32_t p = 0; p < 2; ++p) {
    auto row = decode_discrete_action_index(
        spec_.action, action_indices[static_cast<size_t>(p)]);
    if (!row) return std::unexpected(row.error());
    auto decoded =
        decode_action(spec_.action, *row, std::span<const float>(action_table_),
                      next_action[p]);
    if (!decoded) return std::unexpected(decoded.error());
    controls[p] = env::decode_controls(next_action[p]);
  }
  return step_decoded(next_action, controls, ticks);
}

std::expected<HostRlStepResult, SpecError> HostRlEnv::step_decoded(
    const float next_action[2][kActionWidth], const car::Controls controls[2],
    int32_t ticks_arg) {
  if (ticks_arg != -1 && (ticks_arg < 1 || ticks_arg > kMaxTicksPerStep)) {
    return std::unexpected(make_spec_error(SpecErrorCode::kInvalidTicksPerStep,
                                           "step.ticks",
                                           "ticks must be in [1, 255]"));
  }
  const int32_t ticks = ticks_arg == -1 ? spec_.ticks_per_step : ticks_arg;
  env::clear_1v1_events(arena_);
  clear_step_accum(accum_);
  (void)step_cold_progress(arena_, controls, shared_, ticks, accum_);
  const reward::RewardSnapshot snapshot =
      build_reward_snapshot(arena_, accum_, &rl_state_, 0);
  float reward_out[2] = {0.f, 0.f};
  reward::evaluate_reward(reward_cfg_, snapshot, reward_out);
  reward::RlHistory next_history{};
  const reward::RlRewardStepStatus status = reward::update_reward_history(
      reward_cfg_, snapshot, next_action, next_history);
  const bool terminated = status.terminated != 0u;
  const bool truncated = status.truncated != 0u;
  const bool done = terminated || truncated;
  HostRlStepResult result;
  result.reward = {reward_out[0], reward_out[1]};
  result.terminated = terminated;
  result.truncated = truncated;
  result.done = done;
  result.truncated_by_touch = status.truncated_by_touch != 0u;
  result.truncated_by_steps = status.truncated_by_steps != 0u;
  if (done) {
    if (collect_final_obs_) {
      result.terminal_obs = build_obs();
    }
    const env::RlStateSoaView view = env::rl_state_view(rl_state_, 0);
    const uint32_t next_seed = host_next_seed(view.rng_state());
    const uint32_t episodes = view.episode_count() + 1u;
    (void)reset::reset_arena(arena_, reset_cfg_, reset_params_, next_seed,
                             false);
    initialize_history_from_state(rl_state_, 0, arena_);
    env::RlStateSoaView next_view = env::rl_state_view(rl_state_, 0);
    next_view.set_rng_state(next_seed);
    next_view.set_episode_count(episodes);
  } else {
    store_reward_history(rl_state_, 0, next_history);
  }
  update_obs();
  result.obs = obs_;
  stats_.steps += 1u;
  if (terminated) stats_.terminated += 1u;
  if (truncated) stats_.truncated += 1u;
  if (done) stats_.resets += 1u;
  if (accum_.ticks_run > 0) {
    stats_.ticks += static_cast<uint64_t>(accum_.ticks_run);
  }
  return result;
}

HostRlStats HostRlEnv::pop_stats() {
  const HostRlStats out = stats_;
  stats_ = HostRlStats{};
  return out;
}

}  // namespace rsc::rl
