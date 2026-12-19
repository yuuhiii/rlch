#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "rsc/arena_geom.h"
#include "rsc/boost_pads.h"
#include "rsc/broadphase.h"
#include "rsc/env_step.h"
#include "rsc/rl_obs_lower.h"
#include "rsc/rl_reward_lower.h"
#include "rsc/rl_spec.h"

namespace rsc::rl {

struct HostRlObs {
  std::vector<int32_t> shape;
  std::vector<float> data;
};

using HostRlObsMap = std::map<std::string, HostRlObs>;

struct HostRlStepResult {
  HostRlObsMap obs;
  std::array<float, 2> reward{};
  bool terminated = false;
  bool truncated = false;
  bool done = false;
  bool truncated_by_touch = false;
  bool truncated_by_steps = false;
  std::optional<HostRlObsMap> terminal_obs;
};

struct HostRlStats {
  uint64_t steps = 0;
  uint64_t terminated = 0;
  uint64_t truncated = 0;
  uint64_t resets = 0;
  uint64_t ticks = 0;
};

class HostRlEnv {
 public:
  static std::expected<std::unique_ptr<HostRlEnv>, SpecError> create(
      const StepperSpec& spec, const ArenaGeom& geom, const Broadphase& bp,
      const pads::PadLayout& layout, const car::Config& cfg = car::Config{},
      std::span<const float> action_table = {}, bool collect_final_obs = true);

  HostRlEnv(const HostRlEnv&) = delete;
  HostRlEnv& operator=(const HostRlEnv&) = delete;

  std::expected<void, SpecError> set_action_table(std::span<const float> table);

  std::expected<void, SpecError> reset(uint32_t seed = 0,
                                       bool force_kickoff = false);

  std::expected<void, SpecError> set_state(const env::Arena1v1& state);

  std::expected<void, SpecError> set_state(std::span<const float> ball,
                                           std::span<const float> cars,
                                           std::span<const int32_t> flags = {},
                                           std::span<const float> pads = {});

  std::expected<HostRlStepResult, SpecError> step(
      std::span<const float> actions, int32_t ticks = -1);
  std::expected<HostRlStepResult, SpecError> step(
      const float (&actions)[2][kActionWidth], int32_t ticks = -1) {
    return step(std::span<const float>(&actions[0][0], 2u * kActionWidth),
                ticks);
  }

  std::expected<HostRlStepResult, SpecError> step_discrete(
      std::span<const int32_t> action_indices, int32_t ticks = -1);
  std::expected<HostRlStepResult, SpecError> step_discrete(
      const int32_t (&action_indices)[2], int32_t ticks = -1) {
    return step_discrete(std::span<const int32_t>(action_indices, 2u), ticks);
  }

  const HostRlObsMap& obs() const { return obs_; }
  const env::Arena1v1& arena() const { return arena_; }
  const env::Shared& shared() const { return shared_; }
  env::RlStateSoa rl_state() const { return rl_state_; }
  env::RlStateSoaView rl_view() const {
    return env::rl_state_view(rl_state_, 0);
  }
  HostRlStats pop_stats();
  const HostRlStats& stats() const { return stats_; }

 private:
  HostRlEnv(const StepperSpec& spec, const ArenaGeom& geom,
            const Broadphase& bp, const pads::PadLayout& layout,
            const car::Config& cfg, LoweredObs lowered,
            const reward::RewardConfig& reward_cfg,
            const LoweredReset& reset_cfg);

  HostRlObsMap build_obs() const;
  void update_obs();
  void clear_and_init_history();
  std::expected<HostRlStepResult, SpecError> step_decoded(
      const float next_action[2][kActionWidth], const car::Controls controls[2],
      int32_t ticks_arg);

  StepperSpec spec_;
  ArenaGeom geom_;
  Broadphase bp_;
  pads::PadLayout layout_;
  car::Config cfg_;
  env::Shared shared_;
  env::Arena1v1 arena_;
  std::vector<uint32_t> rl_words_;
  env::RlStateSoa rl_state_;
  std::vector<float> action_table_;
  StepAccum accum_;
  LoweredObs lowered_;
  reward::RewardConfig reward_cfg_;
  reset::ResetConfig reset_cfg_;
  reset::DeviceResetParams reset_params_;
  HostRlObsMap obs_;
  HostRlStats stats_;
  bool collect_final_obs_ = true;
};

}  // namespace rsc::rl
