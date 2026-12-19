#pragma once

#include <cstdint>
#include <expected>
#include <string>
#include <vector>

#include "rsc/env_step.h"
#include "rsc/rl_obs.h"
#include "rsc/rl_soa.h"
#include "rsc/rl_spec.h"

namespace rsc::rl {

struct LoweredObsOutput {
  int32_t output_id = 0;
  rsc::rl::OutputLayout layout = rsc::rl::OutputLayout::kScalarFlat;
  int32_t rank = 0;
  int32_t sizes[4] = {0, 0, 0, 0};
  int32_t scope_players = 1;
  int64_t per_player_elements = 0;
  int64_t env_elements = 0;
};

struct LoweredObs {
  std::vector<rsc::obs::ScalarBlockSection> scalar_blocks;
  std::vector<rsc::obs::EntityTokenSection> entity_tokens;
  std::vector<rsc::obs::PadTokenSection> pad_tokens;
  std::vector<rsc::obs::ActionHistorySection> action_histories;
  std::vector<LoweredObsOutput> outputs;
  std::vector<std::string> output_names;
  int32_t general_history_words = 0;
  int64_t env_numel = 0;

  rsc::obs::ObsSectionList view() const;
  const std::vector<LoweredObsOutput>& output_descriptors() const;
  int64_t total_arena_floats(int64_t arena_count) const;
};

std::expected<LoweredObs, SpecError> lower_obs_spec(const ObsSpec& spec);
void make_obs_output_views(const LoweredObs& obs, float* base,
                           int64_t arena_count,
                           rsc::obs::ObsOutputView* out_views,
                           int64_t* output_env_offsets);
void fill_obs_snapshot(const env::Arena1v1& a, const env::RlStateSoa* state,
                       int32_t arena, int32_t episode_steps,
                       int32_t total_steps, rsc::obs::ObsSnapshot& out);
void fill_obs_snapshot_soa(const env::Arena1v1Soa& soa,
                           const env::RlStateSoa* state, int32_t arena,
                           int32_t episode_steps, int32_t total_steps,
                           rsc::obs::ObsSnapshot& out);
ObsSpec make_raw_flat_obs_spec();
ObsSpec make_nexto_obs_spec();
ObsSpec make_nexto_packed_obs_spec();

}
