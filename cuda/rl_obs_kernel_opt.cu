#include "rl_obs_kernel_opt.h"

#include "rsc/rl_obs_soa.h"

namespace rsc::rl {
namespace {

constexpr int32_t kBlockThreads = 64;
constexpr int32_t kWarpSize = 32;
constexpr int32_t kWarpsPerBlock = 2;
constexpr int32_t kArenasPerBlock = kBlockThreads;
constexpr int32_t kTileChunk = 32;
constexpr int32_t kTileCols = 33;
constexpr int32_t kScalarChunks = 4;

struct OptOutputSlice {
  int64_t offset = 0;
  int64_t env_elements = 0;
  int32_t width = 0;
  int32_t player_stride = 0;
};

__device__ inline bool opt_resolve_output(
    const RlObsOutputDesc* outputs, int32_t output_count,
    const int64_t* output_env_offsets, int32_t output_id, int32_t count,
    float* obs_base, OptOutputSlice& out) {
  if (outputs == nullptr || obs_base == nullptr) return false;
  int32_t n = output_count;
  if (n < 0) n = 0;
  if (n > obs::kObsMaxOutputs) n = obs::kObsMaxOutputs;
  if (output_id < 0 || output_id >= output_count || output_id >= n) {
    return false;
  }
  int64_t running = 0;
  for (int32_t o = 0; o <= output_id; ++o) {
    const RlObsOutputDesc desc = outputs[o];
    const int64_t offset =
        output_env_offsets != nullptr ? output_env_offsets[o] : running;
    if (o == output_id) {
      out.offset = offset;
      out.env_elements = desc.env_elements;
      out.width = static_cast<int32_t>(desc.per_player_elements);
      out.player_stride = desc.scope_players == 2 ? out.width : 0;
      return true;
    }
    running += static_cast<int64_t>(count) * desc.env_elements;
  }
  return false;
}

__device__ inline float* opt_output_row(float* obs_base,
                                        const OptOutputSlice& slice,
                                        int32_t arena, int32_t player) {
  return obs_base + slice.offset +
         static_cast<int64_t>(arena) * slice.env_elements +
         static_cast<int64_t>(player) * slice.player_stride;
}

__device__ inline unsigned int opt_warp_active_rows(
    bool active, const uint8_t* obs_mask, int32_t count, int32_t warp_base) {
#if defined(RSC_CUDA_STUB_HOST) && !defined(__CUDA_ARCH__)
  (void)active;
  unsigned int rows = 0u;
  for (int32_t r = 0; r < kWarpSize; ++r) {
    const int32_t target = warp_base + r;
    if (target < count && obs_mask[target] != 0) rows |= 1u << r;
  }
  return rows;
#else
  (void)obs_mask;
  (void)count;
  (void)warp_base;
  return __ballot_sync(0xffffffffu, active);
#endif
}

__device__ inline void opt_store_rows_plain(
    float* obs_base, const OptOutputSlice& slice, int32_t count,
    int32_t warp_base, int32_t player, int32_t write_index, int32_t col,
    const float (*tile)[kTileCols]) {
  for (int32_t r = 0; r < kWarpSize; ++r) {
    const int32_t target = warp_base + r;
    if (target >= count) break;
    opt_output_row(obs_base, slice, target, player)[write_index] =
        tile[r][col];
  }
}

__device__ inline void opt_store_rows_masked(
    float* obs_base, const OptOutputSlice& slice, int32_t warp_base,
    int32_t player, int32_t write_index, int32_t col,
    const float (*tile)[kTileCols], unsigned int active_rows) {
  unsigned int rows = active_rows;
  while (rows != 0u) {
    const int32_t r = __ffsll(static_cast<long long>(rows)) - 1;
    rows &= rows - 1u;
    opt_output_row(obs_base, slice, warp_base + r, player)[write_index] =
        tile[r][col];
  }
}

__device__ inline void opt_store_rows(
    float* obs_base, const OptOutputSlice& slice, int32_t count,
    int32_t warp_base, int32_t player, int32_t write_index, int32_t col,
    const float (*tile)[kTileCols], const uint8_t* obs_mask,
    unsigned int active_rows) {
  if (obs_mask == nullptr) {
    opt_store_rows_plain(obs_base, slice, count, warp_base, player,
                         write_index, col, tile);
  } else {
    opt_store_rows_masked(obs_base, slice, warp_base, player, write_index, col,
                          tile, active_rows);
  }
}

__device__ inline int32_t opt_episode_steps(env::RlStateSoa state,
                                            int32_t arena) {
  if (state.words == nullptr || arena < 0 || arena >= state.capacity) {
    return 0;
  }
  return env::rl_state_view(state, arena).episode_steps();
}

struct SoaSource {
  env::Arena1v1Soa state{};
  using State = obs::ObsSoaState;

  __device__ inline State load(env::RlStateSoa rl_state,
                               const int32_t* total_steps, int32_t arena,
                               bool active) const {
    State out{};
    if (!active) return out;
    const int32_t episode = opt_episode_steps(rl_state, arena);
    const int32_t total =
        total_steps != nullptr
            ? total_steps[arena]
            : static_cast<int32_t>(env::arena1v1_view(state, arena).tick());
    return obs::make_obs_soa_state(state, &rl_state, arena, episode, total);
  }
};

struct RawSource {
  const env::Arena1v1* states = nullptr;
  using State = obs::ObsRawState;

  __device__ inline State load(env::RlStateSoa rl_state,
                               const int32_t* total_steps, int32_t arena,
                               bool active) const {
    State out{};
    if (!active) return out;
    const env::Arena1v1& a = states[arena];
    const int32_t episode = opt_episode_steps(rl_state, arena);
    const int32_t total =
        total_steps != nullptr ? total_steps[arena]
                               : static_cast<int32_t>(a.tick);
    return obs::make_obs_raw_state(a, &rl_state, arena, episode, total);
  }
};

__device__ inline int32_t opt_warp_base() {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  return static_cast<int32_t>(blockIdx.x) * kArenasPerBlock +
         warp * kWarpSize;
}

__device__ inline int32_t opt_warp() {
  return static_cast<int32_t>(threadIdx.x) >> 5;
}

__device__ inline int32_t opt_lane() {
  return static_cast<int32_t>(threadIdx.x) & 31;
}

__device__ inline bool opt_player_range(const obs::ObsScope scope,
                                        int32_t player_slot,
                                        int32_t player_stride,
                                        int32_t& first, int32_t& last) {
  const bool shared = scope == obs::ObsScope::kShared;
  if (shared && player_slot != 0) return false;
  if (!shared && player_slot == 1 && player_stride == 0) return false;
  first = player_slot;
  last = (!shared && player_slot == 0 && player_stride == 0) ? 1
                                                              : player_slot;
  return true;
}

template <typename Source>
__global__ void __launch_bounds__(kBlockThreads) rl_obs_scalar_opt_kernel(
    Source source, env::RlStateSoa rl_state, const int32_t* total_steps,
    const uint8_t* obs_mask, obs::ObsSectionList sections,
    const RlObsOutputDesc* outputs, int32_t output_count,
    const int64_t* output_env_offsets, float* obs_base, int32_t count) {
  __shared__ float tile[kWarpsPerBlock][kWarpSize][kTileCols];
  const int32_t warp = opt_warp();
  const int32_t lane = opt_lane();
  const int32_t warp_base = opt_warp_base();
  if (warp_base >= count || sections.scalar_blocks == nullptr) return;
  int32_t work = static_cast<int32_t>(blockIdx.y);
  const int32_t chunk = work & 3;
  work >>= 2;
  const int32_t player_slot = work & 1;
  work >>= 1;
  const int32_t section_count =
      obs::obs_clamp_int(sections.scalar_block_count, 0,
                         obs::kObsMaxSections);
  if (work >= section_count) return;
  const obs::ScalarBlockSection& section = sections.scalar_blocks[work];
  const int32_t field_count = obs::obs_clamp_int(
      section.field_count, 0, obs::kObsMaxScalarFields);
  const int32_t field_begin = chunk * kTileChunk;
  if (field_begin >= field_count) return;
  OptOutputSlice slice{};
  if (!opt_resolve_output(outputs, output_count, output_env_offsets,
                          section.output_id, count, obs_base, slice)) {
    return;
  }
  int32_t p_first = 0;
  int32_t p_last = 0;
  if (!opt_player_range(section.scope, player_slot, slice.player_stride,
                        p_first, p_last)) {
    return;
  }
  const int32_t arena = warp_base + lane;
  const bool active = arena < count &&
                      (obs_mask == nullptr || obs_mask[arena] != 0);
#if !defined(RSC_CUDA_STUB_HOST) || defined(__CUDA_ARCH__)
  if (obs_mask != nullptr && !__any_sync(0xffffffffu, active)) return;
#endif
  unsigned int active_rows = 0u;
  if (obs_mask != nullptr) {
    active_rows = opt_warp_active_rows(active, obs_mask, count, warp_base);
  }
  const typename Source::State state =
      source.load(rl_state, total_steps, arena, active);
  const int32_t feat_count =
      obs::obs_clamp_int(field_count - field_begin, 0, kTileChunk);
  for (int32_t p = p_first; p <= p_last; ++p) {
    for (int32_t f = 0; f < feat_count; ++f) {
      const int32_t field_index = field_begin + f;
      const int32_t out_index = section.start + field_index;
      float value = 0.f;
      if (active && obs::row_index_ok(out_index, slice.width)) {
        value = obs::partial_eval_field(state, section.fields[field_index], p);
      }
      tile[warp][lane][f] = value;
    }
    __syncwarp();
    const int32_t write_index = section.start + field_begin + lane;
    const bool write_ok =
        lane < feat_count && obs::row_index_ok(write_index, slice.width);
    if (write_ok) {
      opt_store_rows(obs_base, slice, count, warp_base, p, write_index, lane,
                     tile[warp], obs_mask, active_rows);
    }
    __syncwarp();
  }
}

template <typename Source>
__global__ void __launch_bounds__(kBlockThreads) rl_obs_entity_opt_kernel(
    Source source, env::RlStateSoa rl_state, const int32_t* total_steps,
    const uint8_t* obs_mask, obs::ObsSectionList sections,
    const RlObsOutputDesc* outputs, int32_t output_count,
    const int64_t* output_env_offsets, float* obs_base, int32_t count) {
  __shared__ float tile[kWarpsPerBlock][kWarpSize][kTileCols];
  const int32_t warp = opt_warp();
  const int32_t lane = opt_lane();
  const int32_t warp_base = opt_warp_base();
  if (warp_base >= count || sections.entity_tokens == nullptr) return;
  const int32_t work = static_cast<int32_t>(blockIdx.y);
  const int32_t player_slot = work & 1;
  const int32_t section_index = work >> 1;
  const int32_t section_count =
      obs::obs_clamp_int(sections.entity_token_count, 0,
                         obs::kObsMaxSections);
  if (section_index >= section_count) return;
  const obs::EntityTokenSection& section =
      sections.entity_tokens[section_index];
  const int32_t tokens =
      obs::obs_clamp_int(section.token_count, 0, obs::kObsMaxEntityTokens);
  const int32_t stride =
      obs::obs_clamp_int(section.stride, 0, obs::kObsMaxTokenFeatures);
  if (tokens <= 0 || stride <= 0) return;
  OptOutputSlice slice{};
  if (!opt_resolve_output(outputs, output_count, output_env_offsets,
                          section.output_id, count, obs_base, slice)) {
    return;
  }
  int32_t p_first = 0;
  int32_t p_last = 0;
  if (!opt_player_range(section.scope, player_slot, slice.player_stride,
                        p_first, p_last)) {
    return;
  }
  const int32_t arena = warp_base + lane;
  const bool active = arena < count &&
                      (obs_mask == nullptr || obs_mask[arena] != 0);
#if !defined(RSC_CUDA_STUB_HOST) || defined(__CUDA_ARCH__)
  if (obs_mask != nullptr && !__any_sync(0xffffffffu, active)) return;
#endif
  unsigned int active_rows = 0u;
  if (obs_mask != nullptr) {
    active_rows = opt_warp_active_rows(active, obs_mask, count, warp_base);
  }
  const typename Source::State state =
      source.load(rl_state, total_steps, arena, active);
  for (int32_t p = p_first; p <= p_last; ++p) {
    for (int32_t t = 0; t < tokens; ++t) {
      const obs::ObsTokenSlot slot = section.token_slots[t];
      const bool present =
          (section.presence_mask & (uint64_t{1} << t)) != 0u &&
          obs::token_slot_valid(slot);
      const obs::ObsSource token_source = obs::token_source_for_slot(slot);
      const int32_t token_base = section.start + t * stride;
      for (int32_t chunk_begin = 0; chunk_begin < stride;
           chunk_begin += kTileChunk) {
        const int32_t n = obs::obs_clamp_int(stride - chunk_begin, 0,
                                             kTileChunk);
        for (int32_t f = 0; f < n; ++f) {
          const int32_t feature = chunk_begin + f;
          const int32_t out_index = token_base + feature;
          float value = 0.f;
          if (active && present &&
              obs::row_index_ok(out_index, slice.width)) {
            const obs::ObsField& field = section.fields[feature];
            const obs::ObsSource src =
                field.source == obs::ObsSource::kToken ? token_source
                                                       : field.source;
            const obs::ObsEvalContext ctx = obs::field_context(field, p);
            value = obs::partial_eval_field_ctx(state, field, src, ctx);
          }
          tile[warp][lane][f] = value;
        }
        __syncwarp();
        const int32_t write_index = token_base + chunk_begin + lane;
        const bool write_ok =
            lane < n && obs::row_index_ok(write_index, slice.width);
        if (write_ok) {
          opt_store_rows(obs_base, slice, count, warp_base, p, write_index,
                         lane, tile[warp], obs_mask, active_rows);
        }
        __syncwarp();
      }
    }
  }
}

template <typename Source>
__global__ void __launch_bounds__(kBlockThreads) rl_obs_pad_opt_kernel(
    Source source, env::RlStateSoa rl_state, const int32_t* total_steps,
    const uint8_t* obs_mask, obs::ObsSectionList sections,
    const RlObsOutputDesc* outputs, int32_t output_count,
    const int64_t* output_env_offsets, float* obs_base, int32_t count) {
  __shared__ float tile[kWarpsPerBlock][kWarpSize][kTileCols];
  const int32_t warp = opt_warp();
  const int32_t lane = opt_lane();
  const int32_t warp_base = opt_warp_base();
  if (warp_base >= count || sections.pad_tokens == nullptr) return;
  int32_t work = static_cast<int32_t>(blockIdx.y);
  const int32_t token = work % obs::kObsPads;
  work /= obs::kObsPads;
  const int32_t player_slot = work & 1;
  const int32_t section_index = work >> 1;
  const int32_t section_count =
      obs::obs_clamp_int(sections.pad_token_count, 0, obs::kObsMaxSections);
  if (section_index >= section_count) return;
  const obs::PadTokenSection& section = sections.pad_tokens[section_index];
  const int32_t stride =
      obs::obs_clamp_int(section.stride, 0, obs::kObsMaxTokenFeatures);
  if (stride <= 0) return;
  OptOutputSlice slice{};
  if (!opt_resolve_output(outputs, output_count, output_env_offsets,
                          section.output_id, count, obs_base, slice)) {
    return;
  }
  int32_t p_first = 0;
  int32_t p_last = 0;
  if (!opt_player_range(section.scope, player_slot, slice.player_stride,
                        p_first, p_last)) {
    return;
  }
  const int32_t arena = warp_base + lane;
  const bool active = arena < count &&
                      (obs_mask == nullptr || obs_mask[arena] != 0);
#if !defined(RSC_CUDA_STUB_HOST) || defined(__CUDA_ARCH__)
  if (obs_mask != nullptr && !__any_sync(0xffffffffu, active)) return;
#endif
  unsigned int active_rows = 0u;
  if (obs_mask != nullptr) {
    active_rows = opt_warp_active_rows(active, obs_mask, count, warp_base);
  }
  const typename Source::State state =
      source.load(rl_state, total_steps, arena, active);
  const int32_t pad_index = static_cast<int32_t>(section.pad_order[token]);
  const bool valid = pad_index >= 0 && pad_index < obs::kObsPads;
  const int32_t token_base = section.start + token * stride;
  for (int32_t p = p_first; p <= p_last; ++p) {
    for (int32_t chunk_begin = 0; chunk_begin < stride;
         chunk_begin += kTileChunk) {
      const int32_t n =
          obs::obs_clamp_int(stride - chunk_begin, 0, kTileChunk);
      for (int32_t f = 0; f < n; ++f) {
        const int32_t feature = chunk_begin + f;
        const int32_t out_index = token_base + feature;
        float value = 0.f;
        if (active && valid && obs::row_index_ok(out_index, slice.width)) {
          const obs::ObsField& field = section.fields[feature];
          const obs::ObsSource src =
              field.source == obs::ObsSource::kToken ? obs::ObsSource::kPad
                                                     : field.source;
          obs::ObsEvalContext ctx = obs::field_context(field, p);
          ctx.pad_index = pad_index;
          value = obs::partial_eval_field_ctx(state, field, src, ctx);
        }
        tile[warp][lane][f] = value;
      }
      __syncwarp();
      const int32_t write_index = token_base + chunk_begin + lane;
      const bool write_ok =
          lane < n && obs::row_index_ok(write_index, slice.width);
      if (write_ok) {
        opt_store_rows(obs_base, slice, count, warp_base, p, write_index,
                       lane, tile[warp], obs_mask, active_rows);
      }
      __syncwarp();
    }
  }
}

template <typename Source>
__global__ void __launch_bounds__(kBlockThreads) rl_obs_action_opt_kernel(
    Source source, env::RlStateSoa rl_state, const int32_t* total_steps,
    const uint8_t* obs_mask, obs::ObsSectionList sections,
    const RlObsOutputDesc* outputs, int32_t output_count,
    const int64_t* output_env_offsets, float* obs_base, int32_t count) {
  __shared__ float tile[kWarpsPerBlock][kWarpSize][kTileCols];
  const int32_t warp = opt_warp();
  const int32_t lane = opt_lane();
  const int32_t warp_base = opt_warp_base();
  if (warp_base >= count || sections.action_histories == nullptr) return;
  const int32_t work = static_cast<int32_t>(blockIdx.y);
  const int32_t player_slot = work & 1;
  const int32_t section_index = work >> 1;
  const int32_t section_count =
      obs::obs_clamp_int(sections.action_history_count, 0,
                         obs::kObsMaxSections);
  if (section_index >= section_count) return;
  const obs::ActionHistorySection& section =
      sections.action_histories[section_index];
  const int32_t lags = obs::obs_clamp_int(section.lag_count, 0,
                                          obs::kObsMaxActionLags);
  const int32_t features = lags * obs::kObsActionComponents;
  if (features <= 0) return;
  OptOutputSlice slice{};
  if (!opt_resolve_output(outputs, output_count, output_env_offsets,
                          section.output_id, count, obs_base, slice)) {
    return;
  }
  int32_t p_first = 0;
  int32_t p_last = 0;
  if (!opt_player_range(section.scope, player_slot, slice.player_stride,
                        p_first, p_last)) {
    return;
  }
  const int32_t arena = warp_base + lane;
  const bool active = arena < count &&
                      (obs_mask == nullptr || obs_mask[arena] != 0);
#if !defined(RSC_CUDA_STUB_HOST) || defined(__CUDA_ARCH__)
  if (obs_mask != nullptr && !__any_sync(0xffffffffu, active)) return;
#endif
  unsigned int active_rows = 0u;
  if (obs_mask != nullptr) {
    active_rows = opt_warp_active_rows(active, obs_mask, count, warp_base);
  }
  const typename Source::State state =
      source.load(rl_state, total_steps, arena, active);
  for (int32_t p = p_first; p <= p_last; ++p) {
    for (int32_t f = 0; f < features; ++f) {
      const int32_t slot = f / obs::kObsActionComponents;
      const int32_t component = f % obs::kObsActionComponents;
      const int32_t lag = static_cast<int32_t>(section.lag_order[slot]);
      const int32_t out_index = section.start + f;
      float value = 0.f;
      if (active && obs::row_index_ok(out_index, slice.width)) {
        value = obs::partial_history_value(state, p, lag, component,
                                           section.reset_on_done);
      }
      tile[warp][lane][f] = value;
    }
    __syncwarp();
    const int32_t write_index = section.start + lane;
    const bool write_ok =
        lane < features && obs::row_index_ok(write_index, slice.width);
    if (write_ok) {
      opt_store_rows(obs_base, slice, count, warp_base, p, write_index, lane,
                     tile[warp], obs_mask, active_rows);
    }
    __syncwarp();
  }
}

template <typename Source>
cudaError_t launch_obs_opt_impl(Source source, env::RlStateSoa rl_state,
                                const uint8_t* obs_mask,
                                obs::ObsSectionList sections,
                                const RlObsOutputDesc* outputs,
                                int32_t output_count,
                                const int64_t* output_env_offsets,
                                const int32_t* total_steps, float* obs_base,
                                int32_t count, cudaStream_t stream) {
  const uint32_t grid_x = static_cast<uint32_t>(
      (count + kArenasPerBlock - 1) / kArenasPerBlock);
  cudaError_t err = cudaSuccess;
  if (sections.scalar_blocks != nullptr) {
    const int32_t section_count = obs::obs_clamp_int(
        sections.scalar_block_count, 0, obs::kObsMaxSections);
    if (section_count > 0) {
      const dim3 grid(grid_x, static_cast<uint32_t>(
                                  section_count * 2 * kScalarChunks));
      rl_obs_scalar_opt_kernel<Source>
          <<<grid, kBlockThreads, 0, stream>>>(
              source, rl_state, total_steps, obs_mask, sections, outputs,
              output_count, output_env_offsets, obs_base, count);
      err = cudaGetLastError();
      if (err != cudaSuccess) return err;
    }
  }
  if (sections.entity_tokens != nullptr) {
    const int32_t section_count = obs::obs_clamp_int(
        sections.entity_token_count, 0, obs::kObsMaxSections);
    if (section_count > 0) {
      const dim3 grid(grid_x,
                      static_cast<uint32_t>(section_count * 2));
      rl_obs_entity_opt_kernel<Source>
          <<<grid, kBlockThreads, 0, stream>>>(
              source, rl_state, total_steps, obs_mask, sections, outputs,
              output_count, output_env_offsets, obs_base, count);
      err = cudaGetLastError();
      if (err != cudaSuccess) return err;
    }
  }
  if (sections.pad_tokens != nullptr) {
    const int32_t section_count = obs::obs_clamp_int(
        sections.pad_token_count, 0, obs::kObsMaxSections);
    if (section_count > 0) {
      const dim3 grid(
          grid_x,
          static_cast<uint32_t>(section_count * 2 * obs::kObsPads));
      rl_obs_pad_opt_kernel<Source>
          <<<grid, kBlockThreads, 0, stream>>>(
              source, rl_state, total_steps, obs_mask, sections, outputs,
              output_count, output_env_offsets, obs_base, count);
      err = cudaGetLastError();
      if (err != cudaSuccess) return err;
    }
  }
  if (sections.action_histories != nullptr) {
    const int32_t section_count = obs::obs_clamp_int(
        sections.action_history_count, 0, obs::kObsMaxSections);
    if (section_count > 0) {
      const dim3 grid(grid_x,
                      static_cast<uint32_t>(section_count * 2));
      rl_obs_action_opt_kernel<Source>
          <<<grid, kBlockThreads, 0, stream>>>(
              source, rl_state, total_steps, obs_mask, sections, outputs,
              output_count, output_env_offsets, obs_base, count);
      err = cudaGetLastError();
      if (err != cudaSuccess) return err;
    }
  }
  return err;
}

}

cudaError_t launch_rl_obs_opt(env::Arena1v1Soa state,
                              env::RlStateSoa rl_state,
                              obs::ObsSectionList sections,
                              const RlObsOutputDesc* outputs,
                              int32_t output_count,
                              const int64_t* output_env_offsets,
                              const int32_t* total_steps, float* obs_base,
                              int32_t count, cudaStream_t stream) {
  if (count <= 0 || output_count <= 0 || obs_base == nullptr) {
    return cudaSuccess;
  }
  SoaSource source{state};
  return launch_obs_opt_impl(source, rl_state, nullptr, sections, outputs,
                             output_count, output_env_offsets, total_steps,
                             obs_base, count, stream);
}

cudaError_t launch_rl_obs_terminal_opt(
    const env::Arena1v1* terminal_states, const uint8_t* mask,
    env::RlStateSoa rl_state, obs::ObsSectionList sections,
    const RlObsOutputDesc* outputs, int32_t output_count,
    const int64_t* output_env_offsets, const int32_t* total_steps,
    float* obs_base, int32_t count, cudaStream_t stream) {
  if (count <= 0 || output_count <= 0 || obs_base == nullptr ||
      terminal_states == nullptr) {
    return cudaSuccess;
  }
  RawSource source{terminal_states};
  return launch_obs_opt_impl(source, rl_state, mask, sections, outputs,
                             output_count, output_env_offsets, total_steps,
                             obs_base, count, stream);
}

}
