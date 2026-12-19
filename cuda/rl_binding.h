#pragma once

namespace pybind11 {
class module_;
}

namespace rsc::rl {

// Registers rocketsim_cuda_ext.TrainStepper on module m.
//
// Python constructor:
//   TrainStepper(soccar_dir, count, device_index=0, seed=0,
//                obs_profile="raw_flat", reward_profile="nexto",
//                reset_profile="default", action_profile="continuous",
//                action_table=None, ticks=8, max_episode_steps=900,
//                max_steps_since_touch=225, collect_final_obs=False,
//                obs_spec=None, reward_spec=None, reset_spec=None,
//                action_spec=None)
//
// Profiles:
//   obs_profile:    "raw_flat" -> make_raw_flat_obs_spec()
//                   "nexto"    -> make_nexto_obs_spec()
//                   "nexto_packed" -> make_nexto_packed_obs_spec()
//   reward_profile: "nexto"    -> make_nexto_reward_spec()
//                   "zero"     -> empty RewardSpec (still terminates/truncates)
//   reset_profile:  "default"  -> make_default_reset_spec()
//                   "none"     -> empty ResetSpec (kickoff fallback)
//   action_profile: "continuous" -> ActionSpec Continuous8 (action_table none)
//                   "discrete"   -> ActionSpec DiscreteLookup with rows from
//                                   action_table, a CUDA float32 contiguous
//                                   [rows, 8] tensor with rows in [1, 512]
//   ticks must be in [1, 255]; max_episode_steps >= 1; max_steps_since_touch >=
//   0.
//
// Custom schemas (construction-time parsing only; the step path is unchanged):
//   obs_spec, reward_spec, reset_spec and action_spec accept a Python dict or
//   an object with to_dict() mirroring rsc::rl::ObsSpec, RewardSpec, ResetSpec
//   and ActionSpec. A non-None spec replaces its corresponding *_profile,
//   which is then ignored; None preserves the profile behavior above.
//   python/rl_schema.py has dataclass builders with to_dict()/from_dict() and
//   profile dicts. Dicts are strict: unknown/missing keys, wrong types and
//   unknown enum names raise. Required keys:
//     ActionSpec  {"kind", "rows"}
//     ObsSpec     {"outputs", "sections", "general_history_words"}
//     OutputSpec  {"name", "layout", "shape"}; shape {"rank", "sizes"} where
//                 sizes has rank entries when rank is in [0,4] (host requires
//                 rank in [1,4] and at most 4 entries)
//     ObsField    {"source", "property", "slot", "scale", "bias", "flags"}
//     sections    need "kind":
//                 "scalar" {"kind","output_id","start_offset","scope",
//                 "team_mirror","frame","anchor","fields"}
//                 "entity_token" {"kind","output_id","token_count",
//                 "features_per_token","scope","team_mirror","frame",
//                 "anchor","tokens"} with rows {"entity","slot","fields"}
//                 "pad_token" {"kind","output_id","pad_order","feature_count",
//                 "layout","scope"} with 34-int pad_order
//                 "action_history" {"kind","output_id","start_offset","lags",
//                 "action_width","scope","reset_on_done"}
//                 (aliases scalar_block/entity/pad/history and *_section)
//     RewardTerm  {"kind","target","weight","params"(8 floats),
//                 "conditions":[{"kind","threshold"}],"modifier_mask"};
//                 RewardSpec {"terms": [RewardTerm, ...]}
//     ResetScenario {"name","kind","weight","params"(16 floats)};
//                 ResetSpec {"scenarios": [ResetScenario, ...]}
//   Enums accept canonical snake_case names, exact C++ enumerators with or
//   without the k prefix, or int values; flags/modifier_mask accept an int
//   bitmask or a list of canonical/C++ flag names. Custom specs run through
//   the same validate_*/lowering/upload paths as profiles. For action_spec,
//   action_table is still supplied via its argument: Continuous8 requires
//   None; DiscreteLookup requires a CUDA contiguous float32 [rows,8] table
//   with rows equal to action_spec["rows"] in [1,512]; action_profile is
//   ignored.
//
// Methods:
//   reset(mask=None, seed=None)
//     mask: optional CUDA tensor with count elements (converted to uint8,
//     zero keeps an env unchanged). seed: optional Python int; default is
//     ++seed_ starting from the constructor seed. Launches the reset kernel
//     followed by the RL observation kernel on the current stream, so obs is
//     refreshed immediately from post-reset state (masked-out rows recompute
//     their unchanged current state). With collect_final_obs=True, also
//     zeroes terminal_obs for all rows and reset_mask to 0 on that stream;
//     both are repopulated only by the next step's done rows.
//   set_state(ball, cars, car_flags=None, pads=None, mask=None)
//   (flags=None is accepted as an alias for car_flags)
//     ball cuda float32 [count, 9]; cars cuda float32 [count, 2, 20];
//     car_flags optional cuda int32 [count, 2]; pads optional cuda float32
//     [count, 34]; mask optional CUDA tensor with count elements. Physics is
//     updated with env::launch_set_state_1v1 and RL history is reinitialized
//     with launch_rl_init_history for every env (the launcher has no mask
//     variant, so masked-out envs also get history reinitialized). The RL
//     observation kernel then runs on the current stream so obs immediately
//     reflects the new state. With collect_final_obs=True, terminal_obs and
//     reset_mask are zeroed for all rows (also for masked-out rows).
//   step(actions, ticks=None)
//     continuous: actions cuda contiguous float32 [count, 2, 8].
//     discrete:   actions cuda contiguous int32 or int64 [count, 2] table row
//                 indices. Both dtypes are staged into separate persistent
//                 buffers and decode through their matching launcher.
//     ticks defaults to the constructor ticks; values must be in [1, 255].
//     The action upload runs on the current stream before the graph launch.
//     When collect_final_obs is enabled, the finalize kernel snapshots each
//     done row's RL state into the terminal buffer before resetting it, so no
//     per-step full-state D2D copy is needed. Discrete action decoding is part
//     of the captured graph. Returns a dict with keys
//     "obs" (dict name -> tensor), "rewards", "terminated", "truncated",
//     "done". All returned tensors are persistent member views.
//   pop_stats()
//     Copies and zeroes the device stats buffer; returns a dict with keys
//     "steps", "terminated", "truncated", "resets", "ticks".
//   reward_weights()
//     Returns {"term_count": int, "weights": [float, ...]} from the host
//     copy of the mutable lowered RewardConfig.
//   set_reward_weights(weights)
//     weights: iterable of exactly term_count finite float32 numbers;
//     negative and zero weights are allowed. All values and the updated
//     reward::validate_reward_config result are checked before changing the
//     host copy. The updated POD is copied to reward_cfg_dev_ with
//     cudaMemcpyAsync on the current stream, so subsequent launches
//     (including captured graphs) read the new weights through the unchanged
//     device pointer. The host copy is restored if the copy call errors.
//     Do not call inside an active stream capture.
//   reset_weights()
//     Returns {"kickoff_weight": float, "weights": [8 floats]} from the host
//     copy of the mutable DeviceResetParams.
//   set_reset_weights(kickoff_weight=None, weights=None)
//     Updates mutable reset sampling weights without recapturing CUDA graphs.
//     kickoff_weight sets params.kickoff_weight, which is the effective weight
//     for every Kickoff-kind scenario slot (slot 0 in the default profile).
//     weights is an iterable of 0..kMaxResetScenarios (8) finite nonnegative
//     floats, each at most 1e6; it updates params.weights[0..len-1] in place
//     and leaves trailing entries untouched. A Kickoff-kind slot ignores its
//     params.weights entry and uses kickoff_weight instead. All validation
//     happens before any modification. The updated POD is copied to the
//     persistent reset_params_dev_ tensor with cudaMemcpyAsync on the current
//     stream, so subsequent launches (including captured graphs) read the new
//     weights through the unchanged device pointer. Returns the same dict as
//     reset_weights(). Do not call inside an active stream capture.
//
// Read-only properties:
//   obs            dict output name -> float32 CUDA tensor [count, ...]
//   terminal_obs   same layout as obs, written only for done envs when
//                  collect_final_obs=True; empty dict otherwise. Non-done rows
//                  are zero initially and after explicit reset/set_state;
//                  after a step they keep stale values from an earlier done
//                  step.
//   rewards        float32 CUDA tensor [count, 2]
//   terminated     uint8 CUDA tensor [count]
//   truncated      uint8 CUDA tensor [count]
//   done           uint8 CUDA tensor [count]
//   reset_mask     uint8 CUDA tensor [count] done mask of the last step
//                  (only allocated when collect_final_obs=True); all zero
//                  after construction, explicit reset, and set_state
//   numel          total float elements in obs_storage_ (all outputs/envs)
//   obs_numel      float elements per env across all outputs
//   count          number of envs
//   obs_names      list of output names in output_id order
//   obs_shapes     dict output name -> full shape including count
//   obs_shape_list list of full shapes in output_id order
//   ticks          default ticks per step
//   collect_final_obs  bool
//
// Graphs are captured lazily per distinct (ticks, actions dtype) key on a
// private stream, so discrete int32 and int64 inputs each get their own graph
// and launcher; continuous uses float32 controls as before. Capture failure
// falls back to direct single-stream launches.
// collect_final_obs writes the exact pre-reset terminal Arena1v1 into
// terminal_state_ and passes a pre-finalize rl_state snapshot to
// launch_rl_obs_terminal. Because the kernel finalize resets rl_state for done
// envs, terminal_obs history fields reflect the pre-finalize state
// (episode_steps and prev_action lag the terminal step); raw_flat observations
// are unaffected. Main obs is post-finalize (post-reset for done envs).
// Profiles and custom specs do not consume total_steps (nullptr).
void register_rl(pybind11::module_& m);

}  // namespace rsc::rl
