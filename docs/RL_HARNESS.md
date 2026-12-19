# Policy-Agnostic RL Harness

Status: branch `feat/policy-agnostic-rl-harness` at `5d5451e` plus the
uncommitted working-tree changes described below (refreshed through the
CPU-gate/schema-binding updates). This document owns only `docs/RL_HARNESS.md`
and `docs/RL_CONFORMANCE.md`; it changes no existing source or test file.
Numerical conformance notes live in [`RL_CONFORMANCE.md`](RL_CONFORMANCE.md).

The harness adds an opt-in, policy-agnostic 1v1 RL layer on top of the
existing `Stepper` / `Stepper1v1` physics API. The raw physics binding in
`cuda/binding.cpp` only gained `register_rl(m)`; `cuda/env_kernel.cu` and
`include/rsc/env_step.h` are not modified by this branch. Raw controls remain
float32 `[N, 2, 8]`, and raw state export is unchanged.

## 1. Architecture

### 1.1 Declarative host schema and lowering

The host-facing schema is in `include/rsc/rl_spec.h` (`namespace rsc::rl`):

| Type | Role |
| --- | --- |
| `ActionSpec` | `Continuous8` or `DiscreteLookup` with `rows` in `[1, 512]` |
| `OutputSpec`, `OutputDimension`, `ObsSpec` | Named observation outputs, a list of sections, `general_history_words` |
| `ScalarBlockSection`, `EntityTokenSection`, `PadTokenSection`, `ActionHistorySection` | The four observation section families (`ObsSection` is their `std::variant`) |
| `ObsField`, `RewardTerm`, `RewardCondition`, `RewardSpec` | Declarative observation fields and reward terms |
| `ResetScenario`, `ResetSpec` | Named reset scenarios with weights and parameter slots |
| `StepperSpec` | Complete host configuration (`action`, `obs`, `reward`, `reset`, `ticks_per_step`, time limits, flags) |
| `RlRuntimeParams` | Trivially-copyable arrays of reward/reset weights and parameters for future runtime updates |

Host validation lives in `src/rl_spec.cpp` and returns
`std::expected<void, SpecError>` with a `SpecErrorCode`, dotted `path`, and
detail string. It checks names, shapes, overlaps, source/property categories,
scope/frame compatibility, pad permutations, enum ranges, finite values, and
record limits. The same validator is used by the host C++ reference and the
CUDA binding.

Lowering converts the dynamic host structs into fixed-capacity POD descriptors:

* `src/rl_obs_lower.cpp` -> `LoweredObs` containing vectors of
  `rsc::obs::ScalarBlockSection`, `EntityTokenSection`, `PadTokenSection`,
  `ActionHistorySection`, plus output metadata/names. It also supplies the
  built-in `make_raw_flat_obs_spec()` and `make_nexto_obs_spec()`.
  Consecutive boost-pad rows in an entity-token section that share a template
  are emitted as one `PadTokenSection`; other equal-template rows stay
  `EntityTokenSection`s. This is why the Nexto `kv` spec lowers to three entity
  descriptors (blue car, orange car, ball) plus one 34-pad descriptor.
* `src/rl_reward_lower.cpp` -> `rsc::reward::RewardConfig` via
  `lower_reward_spec` / `lower_stepper_reward`; reset lowering returns
  `LoweredReset { ResetConfig config; DeviceResetParams params; }`.
* `include/rsc/rl_host_env.h` / `src/rl_host_env.cpp` provide `HostRlEnv`, the
  single-arena CPU reference environment. It uses the same validators,
  lowering, host/device `RSC_HD` evaluators, `HostRlEnv::step`,
  `step_discrete`, `reset`, `set_state`, `pop_stats`, and optional
  `terminal_obs`.

`TrainStepper` (C++ binding in `cuda/rl_binding.{h,cpp}`) accepts the built-in
profile strings and, since the working-tree schema-binding update, optional
`obs_spec`, `reward_spec`, `reset_spec`, and `action_spec` Python dicts (or
objects with `to_dict()`). Custom specs are parsed and validated at
construction only, then go through the same lowering/upload path; the hot
step path is identical. `python/rl_schema.py` provides stdlib-only dataclass
builders (`ActionSpec`, `ObsSpec`, `OutputSpec`, `ObsField`, section and
reward/reset types, `to_dict()`/`from_dict()`) and fresh profile dictionaries
via `make_obs_profile`, `make_reward_profile`, and `make_reset_profile`.

### 1.2 Fixed device descriptors

Device-visible types live in headers compiled for host and device (`RSC_HD`):

| Header | Namespace | Contents |
| --- | --- | --- |
| `include/rsc/rl_obs.h` | `rsc::obs` | Fixed `ObsField` (source, property, frame, scale, bias, flags, pad index, lag, component, anchor), `ScalarBlockSection` (`fields[128]`), `EntityTokenSection` (`token_slots[64]`, `fields[128]`, `presence_mask`), `PadTokenSection` (`pad_order[34]`, `fields[128]`), `ActionHistorySection` (`lag_order[4]`), `ObsSnapshot`, `ObsSectionList`, `ObsOutputView`, and the full-snapshot `evaluate_obs_spec` / four `run_*_sections` evaluators |
| `include/rsc/rl_reward.h` | `rsc::reward` | `RewardConfig` (`terms[24]`, `term_count`, `timeout_steps`, `max_episode_steps`), `RewardTerm` (`kind`, `flags`, `weight`, `p[8]`), `RewardSnapshot`, `RlHistory`, `evaluate_reward`, `update_reward_history` |
| `include/rsc/rl_reset.h` | `rsc::reset` | `ResetConfig` (structural kinds/slots), `DeviceResetParams` (mutable weights and range/probability params), `ResetScenarioParams`, `reset_arena`, validation/sanitizing helpers |
| `include/rsc/rl_step.h` | `rsc::rl` | `StepAccum` and hot/cold tick/progress entry points |
| `include/rsc/rl_soa.h` | `rsc::env` | Word-major SoA state views (see 1.6) |
| `include/rsc/rl_device.h` | `rsc::rl` | Device-side snapshot/history fill helpers, physical pad position table, `store/load_reward_history_soa`, history initialization |
| `include/rsc/rl_obs_soa.h` | `rsc::obs` | Partial-read observation evaluator (`ObsPartialState` / `ObsSoaState` / `ObsRawState` with `episode_steps`, `total_steps`, `steps_since_touch`, and `partial_eval_*`) used by the active optimized observation kernels |
| `include/rsc/rl_qm_profile.h`, `src/rl_qm_profile.cpp` | `rsc::rl` | Host C++ QuestionMark subset `ObsSpec` builder (`make_questionmark_obs_spec`, `questionmark_pad_order`); see 1.4.1 |

Fixed limits in `rl_spec.h`: `kMaxObsOutputs = 8`, `kMaxSections = 16`,
`kMaxTokens = 64`, `kMaxFeaturesPerToken = 128`, `kMaxScalarFeatures = 128`,
`kMaxRewardTerms = 24`, `kMaxRewardParams = 8`, `kMaxRewardConditions = 4`,
`kMaxResetScenarios = 8`, `kMaxResetParams = 16`, `kMaxHistorySlots = 16`,
`kMaxActionTableRows = 1024`, `kMaxPrevActionLags = 4`, `kActionWidth = 8`,
`kMaxPlayers = 2`, `kMaxPaddedCarSlots = 8`, `kNumBoostPads = 34`,
`kMaxTicksPerStep = 255`. Device code uses float/32-bit words, fixed arrays,
no dynamic allocation, and no recursion.

In `TrainStepper`, lowered descriptors are uploaded once to device tensors
(`obs_sections_` points into them), outputs are persistent views into a single
preallocated context-major float buffer (output-major, then arena, then
player), and `step` returns persistent views only, never newly allocated
tensors. The C++/CUDA API has no double-buffer flag; callers that retain
observations across steps must clone/copy them.

### 1.3 ActionSpec: continuous and discrete

* `Continuous8`: actions are contiguous CUDA float32 `[N, 2, 8]`. Channel order
  is `[throttle, steer, pitch, yaw, roll, jump, boost, handbrake]`. The five
  analog channels pass through directly; `jump`, `boost`, and `handbrake` are
  pressed iff raw value `> 0.5f` (`env::decode_controls`).
* `DiscreteLookup`: `ActionSpec.rows` in `[1, 512]`; `action_table` is a
  contiguous CUDA float32 `[rows, 8]` tensor cloned at construction. Actions
  are contiguous CUDA `[N, 2]` row indices in **either int32 or int64**. The
  binding keeps separate persistent staging buffers (`indices_` int32 and
  `indices_i64_` int64) and `rl_decode_actions_impl<IndexT>` /
  `launch_rl_decode_actions` / `launch_rl_decode_actions_i64` decode into
  preallocated float32 `controls_` inside the captured sequence. Graph cache
  entries are keyed by `(ticks, actions dtype)`, so int32 and int64 discrete
  inputs each get their own graph and launcher. Out-of-range rows (or a null
  table pointer) decode to all-zero controls on GPU; the host reference
  `HostRlEnv::step_discrete` instead returns `kActionIndexOutOfRange`, and
  schema helpers `encode_discrete_action_index` / `decode_discrete_action_index`
  reject out-of-range indices without clamping. Multi-head/nested discrete
  actions are not represented; indices are one row per seat.

### 1.4 Observation schema: four section families

| Family | Host schema | Device descriptor | Notes |
| --- | --- | --- | --- |
| Scalar block | `ScalarBlockSection` | `obs::ScalarBlockSection` | Flat contiguous chunk `[start_offset, start_offset + fields)` in a scalar-flat output. Shared scope output rank 1; per-player scope output `[2, D]`. Fields get the section `frame` and `anchor`. |
| Entity tokens | `EntityTokenSection` | `obs::EntityTokenSection` | Up to 64 tokens with stride `features_per_token <= 128`. Shared rank `[T, F]`, per-player `[2, T, F]`. Rows are `kSelfCar`, `kOpponentCar`, `kCarSlot` (slot 0..7; only slots 0..1 valid in 1v1), `kBall`, `kBoostPad`, or `kZeroPad`; absent rows are zero and excluded by `presence_mask`. |
| Pad tokens | `PadTokenSection` | `obs::PadTokenSection` | Always 34 tokens with a required permutation `pad_order[34]` of physical pads `0..33`. Layouts: `kCooldownActiveSize` (3 features: cooldown, active, size) or `kPositionCooldownActiveSize` (6 features: pad x,y,z, cooldown, active, size). Shared `[34, F]`, per-player `[2, 34, F]`. |
| Action history | `ActionHistorySection` | `obs::ActionHistorySection` | Per-player only; `lags` 1..4, width fixed at 8. Can write into a dedicated `kActionHistory` output `[2, lags, 8]` or a flat region of a `[2, D]` scalar output. `reset_on_done=true` masks lag slots `>= episode_steps` to zero; `reset_on_done=false` is accepted and carried through lowering so the evaluator reads the stored lags unmasked (see 2.2 for the live-history lag-accumulation caveat). |

Declarative field vocabulary (`rl_spec.h`):

* Sources: `kSelfCar`, `kOpponentCar`, `kCarSlot`, `kBall`, `kBoostPad`,
  `kEventContext`, `kPreviousAction`, `kStaticConstant`.
* Car properties: position/velocity/angular velocity, basis forward/right/up,
  boost, on-ground/demoed/has-jump/has-flip/is-flipping/is-jumping/is-supersonic/
  has-jumped/has-flipped/has-double-jumped/world-contact flags, air/jump/flip/
  boosting/supersonic timers, handbrake, respawn timer.
* Ball properties: position, velocity, angular velocity. Pad properties:
  cooldown, active, size, position. Context: `kEpisodeStep`,
  `kStepsSinceTouch`, `kIsBlue`, `kIsOrange`; previous-action components
  `kPrevAction0..7`; constants `kZero`, `kOne`.
* Frames (`ObsFrame`): `kWorld`, `kTeamMirror` (Orange mirrors X/Y and swaps
  self/opponent perspective), `kCarLocal3D` (translate points by self
  position, apply transposed self basis), `kYawLocal2D` (mirror Orange,
  translate points by self origin, rotate XY by
  `theta = atan2(self_forward.x, self_forward.y)`), `kAnchorRelative`
  (subtract anchor for points, mirror Orange). Anchors: ball, blue goal at
  `y = -5124.25`, orange goal at `y = +5124.25`, self car, opponent car.
  Only point/vector values are transformed; scalar properties pass through.
  `team_mirror = true` requires per-player scope and the `kTeamMirror` frame.
* Field flags: `kObsFieldMirror` negates the value for player 1 (only signed
  XY spatial properties pass host validation); `kObsFieldMask` maps the value
  to `value != 0 ? 1 : 0` (boolean properties only). Output is
  `value * scale + bias`; lowering carries both flags into the fixed
  descriptors as `obs::kFieldMirror` / `obs::kFieldMask`, and the full-snapshot
  and partial evaluators apply mask, then Orange mirror, then affine scale/
  bias in the same order. Alias `kHasFlip` in the host schema lowers to the
  device's `kHasFlipOrJump` predicate (`on_ground || (!has_double_jumped &&
  !has_flipped && air_time_since_jump < 1.25)`). The host schema maps
  `kHasJump` to the device "can still jump" property `!has_jumped`; the raw
  `kHasJumped` property is separately available.

Current observation lowering now represents `kStepsSinceTouch` (from
`kEventContext`), all five host anchors (`kBall`, `kBlueGoal`,
`kOrangeGoal`, `kSelfCar`, `kOpponentCar`), `kObsFieldMirror` /
`kObsFieldMask`, and `reset_on_done=false`. `fill_obs_snapshot_soa_device` and
`fill_obs_snapshot_device` populate `ObsSnapshot::steps_since_touch` from
`RlStateSoaView::steps_since_touch()` (zero if the RL state pointer/arena is
invalid). The partial-read path likewise copies `steps_since_touch` into
`ObsPartialState` in `make_obs_soa_state` / `make_obs_raw_state` and returns it
for `kStepsSinceTouch`, so the same fields work through both the generic and
optimized observation paths. The device descriptor also has an internal
`kWorldPoint` anchor, but the host `AnchorKind` vocabulary does not expose a
world-point anchor.

#### 1.4.1 QuestionMark subset profile (host C++ API)

`include/rsc/rl_qm_profile.h` / `src/rl_qm_profile.cpp` add a shared,
single-arena QuestionMark-style host `ObsSpec` builder:
`make_questionmark_obs_spec()` (default `kQmTickSkip = 8`) and
`make_questionmark_obs_spec(tick_skip)`, plus `questionmark_pad_order()`.
It exposes compact exact-column subsets with batch axis omitted:
`players` `EntityToken [8, 26]`, `state` `EntityToken [8, 17]`, `ball`
`ScalarFlat [10]`, `pads` `EntityToken [34, 2]`, and `game`
`ScalarFlat [7]`; padding car rows 2..7 are zero. The pads use the
QuestionMark pad order (`QM_PAD_LOCS` nearest physical layout) and emit
`active` plus a big-pad flag as an affine map of pad size
(`1.1363636 * size - 0.13636363`, mapping `1.0 -> 1` and `0.12 -> 0`). The
`game` row contains phase `3`, episode time `episode_steps * tick_skip / 120`,
constant `300`, and four zero columns. The builder intentionally omits
columns that the current schema cannot express exactly; the header comments
list every missing column and why (for example Euler angles/orientation,
conditional respawn timer, composite air-state, torque, hitbox config,
`lastControls`/held previous action in shared tokens, clamped residual;
state's `time_spent_boosting > 0 && boost > 0`, torque and controls; ball
Euler angles; pad cooldown-as-respawn-seconds transform). Host tests
`tests/test_rl_qm_profile.cpp` validate structure/metadata, a handcrafted
snapshot, and randomized snapshots (`test_rl_qm_profile` passes, failures=0).
At the time of writing this profile is a C++ host API/test target only: the
Python binding still exposes `obs_profile` choices `raw_flat` and `nexto`, and
`python/rl_schema.py` has profile builders only for those two.

### 1.5 Rewards, history, and the done split

`RewardSpec` is a list of up to 24 terms. Each `RewardTerm` has `kind`,
`target` (`kBlue`, `kOrange`, `kBoth`, `kZeroSum`), `weight`, eight `params`,
optional `conditions` (up to four), and a `modifier_mask`. Host lowering maps
target to device flag bits (`kRewardTargetBlue`, `kRewardTargetOrange`,
`kRewardZeroSum`) and kind/modifiers/params to the device `RewardTerm` fields.
`evaluate_reward` evaluates every valid term for both seats and adds the
selected targets. `kZeroSum` negates Blue's raw value for Orange (used by the
goal term); `kBoth` shaping terms add each seat's own raw value, so seat
rewards are not generally negatives of each other.

The host `RewardModifier` schema now publicly includes the extended bits
`kRewardModActionAbsolute = 1 << 16`, `kRewardModTeamOrient = 1 << 17`,
`kRewardModInvertCondition = 1 << 18`, and
`kRewardModTouchSnapshot = 1 << 19`; `kAllRewardModifiers = 0xF00FF`.
`python/rl_schema.py` lists `action_absolute`, `team_orient`,
`invert_condition`, and `touch_snapshot`, and `cuda/rl_binding.cpp` accepts
those names (or raw integer bitmasks) for custom reward specs. The
`kRewardLowerMod*` names in `rl_reward_lower.h` are aliases equal to the public
host bits. Term-specific support in lowering/evaluation:

| Extended bit | Where lowering accepts it | Effect |
| --- | --- | --- |
| `action_absolute` (`1<<16`) | `kActionCost` only | Device `kRewardActionAbsolute`: after the deadzone, contribution is `abs(previous_action[component])` instead of its signed value. Compatible with negative or positive term weights. |
| `team_orient` (`1<<17`) | `kStateDifference` and `kBoostPickup`; `kStateDifference` also accepts the original `kRewardModDirection` bit as an alias | Sets device `kRewardTeamOrient`. For `kStateDifference`, non-boost selectors mirror the X/Y delta sign for Orange (Z unchanged; boost selector ignores axis orientation); `kBoostPickup` sets the same flag (the currently lowerable pickup conditions are height/speed magnitude/flag conditions). Rejected on kinds that have no oriented value. |
| `invert_condition` (`1<<18`) | `kBoostPickup` (requires an active non-`kAlways` condition), `kBoostBurnPenalty`, `kZonePosition` (with required `own_half|goal_side`), `kSlowBallWhiff`, `kEventCount` only together with `event_edge`, and `kDistanceCondition` | Sets device `kRewardInvertCondition`: flips above/below or condition polarity (pickup height/speed and the listed predicates; strict/equal comparator semantics follow the device evaluators). Rejected for touch, action cost, state delta, non-edge event count, goal/velocity/constant, and `kBoostPickup` without a condition. |
| `touch_snapshot` (`1<<19`) | `kTouchEvent` only (valid with base, aerial, or backboard touch modifier combinations) | Sets device `kRewardTouchSnapshot`: the touch reward uses the current snapshot ball position/velocity/height instead of the accumulated first/max-height `StepAccum` touch state. Without this bit, touch terms use the decision-step touch event snapshot when `touch_state_mask` has the seat bit. |

`kPlayerToBall` (host 12, device 13) takes no modifiers; `params[0]` is the
mode (`0` = signed car velocity along the car-to-ball direction, `1` = car
speed magnitude) and `params[1]` is a positive scale divisor. Both seats use
their own car, so the term needs no team orientation.

`kBoostBurnPenalty` accepts only `modifier_mask` bits `kRewardModBoostBurn`
(optional) and `invert_condition`; `params[0]` is the distance threshold
(`>= 0`) and `params[1]` is the axis code: `0` = default Y, `1` = X, `2` = Y,
`3` = Z; `params[2..7]` must be zero. Lowering maps the code to device axis
indices `{0->1, 1->0, 2->1, 3->2}`, and the device compares
`abs(car.pos[axis] - ball.pos[axis]) > threshold`. The Nexto profile leaves
`params[1] = 0`, so its burn term remains Y-axis.

Condition lowering now supports a single active (non-`kAlways`) condition on
`kBoostPickup`; `kAlways` entries are skipped, more than one active condition is
rejected, and every non-`kBoostPickup` term still rejects any non-`kAlways`
condition. Supported pickup condition kinds are `kBallAboveHeight` and
`kBallBelowHeight` (ball Z threshold), `kBallSpeedAbove` and
`kBallSpeedBelow` (3D ball speed magnitude `sqrt(vx^2 + vy^2 + vz^2)`
against the threshold; boundary equality fails for "below"), `kCarIsFlipping`
(seat's car `is_flipping`), `kTouchedBall` (seat's touch event count nonzero),
and `kNoTouch` (touch count zero). `kCarAirborne` and `kCarOnGround` remain
unsupported even on pickup and return `kInvalidRewardCondition`.

`RlHistory` tracks previous boost, previous flip flag, previous car position/
velocity (per seat), previous ball position/velocity, previous actions,
`steps_since_touch`, and `episode_steps`. `update_reward_history(config,
snapshot, next_action, next_history)` computes `RlRewardStepStatus`:

* `steps_since_touch = (any touch in either seat's event count) ? 0 : prev + 1`;
  `episode_steps = prev + 1`.
* A goal (`events.goal != 0`) sets `terminated = 1` and skips truncation
  checks, so `terminated` and `truncated` are mutually exclusive.
* Otherwise `truncated = 1` if `timeout_steps != 0 && steps_since_touch >=
  timeout_steps` (`truncated_by_touch`) and/or `max_episode_steps != 0 &&
  episode_steps >= max_episode_steps` (`truncated_by_steps`).
* On a done step history is reinitialized from the reset snapshot if supplied,
  otherwise zeroed; on a live step current state and `next_action` are
  written into the next history.

The CUDA finalize kernel stores `terminated`, `truncated`, and
`done = terminated | truncated` as uint8 `[N]` tensors; `reset_mask` is the
done mask when `collect_final_obs=True`. `truncated_by_touch` and
`truncated_by_steps` are exposed as booleans only on `HostRlStepResult`, not
as separate Python tensors.

`RewardSpec{}` (`reward_profile="zero"`) contributes no shaping but still
terminates/truncates and auto-resets. Reward logic is independent of
observation profiles and physics.

### 1.6 SoA state and partial loads

`include/rsc/rl_soa.h` defines word-major state:

* `Arena1v1Soa { uint32_t* words; int32_t capacity; }`, with words addressed as
  `words[w * capacity + arena]`. `Arena1v1SoaView` exposes typed getters/setters
  for ball, cars (position/velocity/angular velocity/basis/timers/flags/wheels),
  pads, tick, RNG, goal, and per-car event counters, touching only the words
  requested. `sizeof(Arena1v1) = 796` bytes (`kArena1v1Words = 199`).
* `RlStateSoa` / `RlStateSoaView`: 104 `uint32` words per arena (416 bytes):
  `prev_boost[2]` at word 0, `prev_flip[2]` booleans, `steps_since_touch`,
  `episode_steps`, `rng_state`, `episode_count`, `prev_action[2][4][8]`
  at word 8, and `general_history[2][16]` at word 72.
* `StepAccum` (100 bytes) is the per-arena hot/cold event accumulator:
  touch max ball height, touch ball pos/velocity at max height, pickup amount,
  touch/bump/demo counts per seat, goal and `goal_tick`, `ticks_run`.

Partial loads are used by reward finalize (`fill_reward_snapshot_soa_device`)
through the typed SoA views. Physics steps still load the full arena into a
thread-local `Arena1v1Raw` via `load_arena1v1` (199 words), run the existing
hot/cold physics helpers, and store it back; that is required by the physics
kernels. The active observation path (`rl_obs_kernel_opt.cu` with
`rl_obs_soa.h`) reads only the state words needed by each field through
`SoaArenaReader`/`ObsSoaState` (or `RawArenaReader`/`ObsRawState` over the raw
terminal arena) instead of materializing a full `ObsSnapshot`. The older
full-snapshot helpers (`fill_obs_snapshot_soa_device`,
`fill_obs_snapshot_device`, `evaluate_obs_spec`) remain for the generic
`rl_obs_kernel` reference path and host-simulation checks.

### 1.7 Reset spec and mutable device parameters

`ResetConfig` is structural: it fixes the number of scenario slots and each
slot's `ResetScenarioKind`. The device reset module now implements **six**
kinds: `Kickoff`, `AerialLift`, `BackboardAttack`, `SlowBall`, `AwkwardCorner`,
and `RoofBall` (`reset_roof_ball` / `reset_roof_ball_cars`; the reference
non-corner roof/midfield branch with its reference ranges). `RoofBall` has a
host `ResetKind::kRoofBall` (`"roof_ball"`), lowers successfully, accepts only
zero scenario params, and is available to custom `ResetSpec`s; the built-in
`default` profile still contains the five weighted scenarios and gives
roof-ball weight zero (the full device default template includes a zero-weight
RoofBall slot). `DeviceResetParams` is the mutable companion:
`kickoff_weight`, per-slot `weights[8]`, and full `ResetScenarioParams`
(mode/sign probabilities, ball/car position, velocity, boost and defender
ranges). `sanitize_device_reset_params(config, in, out)` clamps/normalizes
weights, ranges, and probabilities but locks each slot's kind to the config's
kind. `validate_device_reset_params` rejects a kind mismatch or invalid
values; `select_reset_slot` samples with `reset_uniform01` over effective
weights; zero total weight falls back to kickoff; `reset_arena` samples or
force-kickoffs. Default sampling weights are kickoff `0.25`, aerial `0.25`,
backboard `0.20`, slow ball `0.15`, corner `0.15`, matching
`make_default_reset_spec()`.

Host `ResetScenario::params` mapping (full table and bounds in
`include/rsc/rl_reward_lower.h`, `kResetParam*` constants): leading legacy
indices retain `Aerial params[0]=mode_probability`, `params[1]=wall_x` upper
bound; `Backboard params[0]=ball_pos_y` upper bound;
`SlowBall params[0]=ball_vel_y` upper bound;
`Corner params[0]=mode_probability`, `params[1]=sign_probability`. Optional
trailing indices are **single-range point overrides**: zero leaves that kind's
reference `ResetRange` unchanged; a nonzero finite value must be within the
documented generator bounds and pins only that range to `{v, v}`. Aerial
overrides are `params[2..15]` (alternate/primary ball pos/vel, car offset X/Y,
car boost), Backboard `params[1..12]` (ball pos/vel, car offset/speed/boost,
defender range/boost), SlowBall `params[1..10]` (ball pos/vel, car
offset/boost, defender range/boost), and Corner `params[2..15]` (alternate/
primary ball pos/vel, car offset X, car boost). Any unlisted or out-of-bounds
nonzero parameter is rejected with `kInvalidResetKind`; optional probabilities
other than the legacy ones above are not exposed, and Aerial `car_speed` plus
Corner `car_offset_y`/`car_speed` remain unmapped.

The reset kernel receives both device pointers (`const ResetConfig*`,
`const DeviceResetParams*`) and reads the parameters on every reset.
`TrainStepper` now keeps host shadows and exposes two live update pairs; both
copy the updated POD asynchronously on the current stream to the persistent
device buffer, so existing captured graphs read the new values through the
same pointer without recapture:

* `reward_weights()` returns `{"term_count": int, "weights": [float, ...]}`
  from the host copy of the lowered/mutable `RewardConfig` (`reward_cfg_host_`,
  with `reward_cfg_dev_` as the device buffer). `set_reward_weights(weights)`
  accepts an iterable of **exactly `term_count`** finite float32 numbers
  (`PyFloat_AsDouble`-style conversion, cast to float; NaN/inf rejected by
  `parse_reward_weight`), allows negative and zero weights, validates every
  value and `reward::validate_reward_config(next)` before modifying the host
  copy, then checks the `cudaMemcpyAsync` result and restores the previous
  host copy if the copy call itself errors. It returns the same dict as
  `reward_weights()`. Only the per-term `RewardConfig::terms[i].weight` fields
  are updated; term kinds, flags/modifiers, parameters/thresholds, term count,
  timeout and episode limits stay fixed at construction. Do not call inside an
  active stream capture.
* `reset_weights()` returns `{"kickoff_weight": float, "weights": [8 floats]}`
  from the host shadow of mutable `DeviceResetParams`. `set_reset_weights(
  kickoff_weight=None, weights=None)` accepts an optional finite nonnegative
  `kickoff_weight` (at most `1e6`) and an optional iterable of 0..8 finite
  nonnegative weights (each at most `1e6`); it validates everything before
  changing anything, updates `params.kickoff_weight` and
  `params.weights[0..len-1]` (leaving trailing entries untouched), copies the
  updated POD to `reset_params_dev_` with `cudaMemcpyAsync` on the current
  stream, and returns the same dict as `reset_weights()`. A Kickoff-kind slot
  ignores its `params.weights` entry and uses `kickoff_weight`; non-kickoff
  slots use `weights[slot]`. Do not call inside an active stream capture.

`RLTrainEnv` forwards `reward_weights()` / `set_reward_weights(weights)` and
`reset_weights()` / `set_reset_weights(kickoff_weight=None, weights=None)`.
`RlRuntimeParams` and `make_default_runtime_params` / `validate_runtime_params`
remain a separate host-side aggregate for future batch updates. Remaining
mutable gaps: reward term **params/thresholds** (including distances,
thresholds and burn axis), reset scenario **ranges/probabilities** and
structural kinds, and `obs`/`action` specs are construction-time only; there
is no public live update for those, and `HostRlEnv` does not expose the live
weight setters.

### 1.8 RL step pipeline (actual current implementation)

1. **Input copy and optional decode** (`TrainStepper::step`,
   `cuda/rl_binding.cpp`): copy user actions into the preallocated `controls_`
   (continuous float32), `indices_` (discrete int32), or `indices_i64_`
   (discrete int64) buffer with `cudaMemcpyAsync` on the current stream. For
   discrete, `launch_rl_decode_actions` or `launch_rl_decode_actions_i64`
   runs `rl_decode_actions_impl<IndexT>` inside the captured sequence.
2. **Hot pass** (`launch_rl_step` -> `rl_step_hot_kernel`,
   `cuda/rl_kernel.cu`): one thread per arena loads its full arena, decodes the
   two seats' controls, and calls `step_hot_progress_rl`. That clears the
   per-arena 1v1 events and `StepAccum`, then runs up to `ticks` via
   `step_hot_tick` (`env::step_1v1_tick_hot`), stopping immediately when a goal
   is seen. It stores the arena and `StepAccum`, sets `flags[i] = 0` when
   finished or `1` when cold continuation is needed, and records remaining
   ticks. The hot path only accumulates pickup amount and goal metadata; it
   does not record touches (the cold pass does).
3. **Scan and compact** (`launch_rl_step`): CUB
   `DeviceScan::InclusiveSum` over `flags` produces offsets, then
   `rl_scatter_active_kernel` compacts unfinished arena indices into `active`.
   Workspace comes from `rl_scan_workspace_bytes` (`cub::DeviceScan` query) and
   is preallocated by the binding.
4. **Cold pass** (`launch_rl_step` -> `rl_step_cold_kernel`): threads index the
   compacted active list, reload the arena, and run `step_cold_progress` for
   the saved remaining ticks (or full `ticks` if none was saved). Each tick
   uses `step_cold_tick`: full 1v1 tick plus pad handling, records
   touch/bump/demo/pickup events and goal tick into the carried `StepAccum`,
   and stops immediately after the tick that scores a goal. It stores arena
   and accumulator back to the original arena index. The raw physics path
   still runs all requested ticks; only the RL path early-exits on a goal.
5. **Finalize** (`launch_rl_finalize` -> `rl_finalize_kernel`): one thread per
   arena fills `RewardSnapshot` from SoA state + `StepAccum`, evaluates
   `RewardConfig` into `rewards[i, 0..1]`, obtains the terminal controls for
   history, and calls `update_reward_history`. It writes `terminated`,
   `truncated`, `done`, and `reset_mask`. If done, `rl_reset_after_done` loads
   the arena, saves the exact pre-reset `Arena1v1` to `terminal_state` when
   requested, advances the stored RNG seed, resets the arena with
   `reset::reset_arena`, stores it, reinitializes RL history from the new
   state, and updates RNG/`episode_count`. Otherwise it stores the next
   history. Stats (`steps`, `terminated`, `truncated`, `resets`, `ticks`) are
   accumulated with atomics when a stats pointer is supplied.
6. **Main observations** (`launch_rl_obs_opt` -> `rl_obs_kernel_opt.cu`,
   called from `TrainStepper::launch_sequence`): the active path uses four
   templated per-family kernels (`rl_obs_scalar_opt_kernel`,
   `rl_obs_entity_opt_kernel`, `rl_obs_pad_opt_kernel`,
   `rl_obs_action_opt_kernel`) over `SoaSource`/`ObsSoaState` partial readers.
   Each kernel is launched only if the corresponding `ObsSectionList` family
   is non-null and has sections; blocks are organized as 64 threads (two
   32-lane warps) with grid axes for arena tiles, section/player slices,
   scalar chunks, or pad tokens as appropriate. Outputs are written directly
   into the persistent typed output storage. Therefore `obs` returned for a
   done row is the post-reset observation. Built-in profiles and custom specs
   pass `total_steps = nullptr`, so total steps falls back to `arena.tick()`.
7. **Terminal observations** (`launch_rl_obs_terminal_opt` ->
   `rl_obs_kernel_opt.cu` with `RawSource`/`ObsRawState`, only when
   `collect_final_obs=True`): reads the saved raw `terminal_state` plus the
   pre-finalize `rl_state_terminal_` snapshot for done rows (`reset_mask`),
   evaluates the same four per-family kernels with the mask skipping non-done
   rows, and writes `terminal_obs_storage_`. Non-done rows are zero initially
   and after explicit `reset`/`set_state`; after a step they keep stale values
   from an earlier done step. History fields in terminal observations reflect
   the pre-finalize RL state, so `episode_steps` and `prev_action` lag the
   terminal step; `raw_flat` has no history fields and is unaffected. See
   limitations.
8. **Immediate refresh on `reset` / `set_state`** (`refresh_state_observations`
   in `cuda/rl_binding.cpp`): `TrainStepper::reset` launches the reset kernel
   followed by `launch_rl_obs_opt` on the current stream, so `obs` is
   immediately recomputed from post-reset state (masked-out rows recompute
   their unchanged current state). `set_state` launches `launch_set_state_1v1`
   then `launch_rl_init_history` for all rows, then `launch_rl_obs_opt` so
   `obs` immediately reflects the new state. With `collect_final_obs=True`,
   both also `cudaMemsetAsync` the entire `terminal_obs_storage_` and
   `reset_mask_` to zero on that stream (including masked-out rows); they are
   repopulated only by the next step's done rows. The constructor calls
   `reset`, so `obs` is populated at construction and `terminal_obs` /
   `reset_mask` start zero.

`setup.py` compiles `cuda/rl_obs_kernel_opt.cu` and `cuda/rl_binding.cpp`
launches `launch_rl_obs_opt` / `launch_rl_obs_terminal_opt`, so the partial-read
kernels are the active binding path. The generic full-snapshot kernels
`rl_obs_kernel` / `rl_obs_terminal_kernel` (and `launch_rl_obs` /
`launch_rl_obs_terminal`) remain in `cuda/rl_kernel.cu` as the reference path
used by `tools/check_rl_cuda_compile.py --host-sim` and are not what
`TrainStepper` calls. `tests/test_rl_obs_soa.cpp` validates the partial
evaluator against the full-snapshot evaluator (raw_flat, nexto, custom frames,
custom tokens, direct fields, all frames/anchors/flags including
`steps_since_touch`, and scalar tiling); `test_rl_host_env` exercises the host
reference; `test_rl_qm_profile` exercises the new subset profile. None of this
is a substitute for a GPU run of the optimized kernels.

### 1.9 CUDA graph behavior

`TrainStepper::step` looks up a graph keyed by `(ticks, actions dtype)`
(default constructor `ticks`; continuous float32, discrete int32, and
discrete int64 each have distinct graph entries and launchers). Missing
graphs are captured lazily on a private
non-blocking stream with `cudaStreamCaptureModeThreadLocal`; capture failure
destroys the partial graph and sets `graph_disabled_`, after which steps run
`launch_sequence` directly on the current stream. Action copies (and the
`rl_state_terminal_` snapshot when `collect_final_obs=True`) happen on the
current stream before `cudaGraphLaunch`. Discrete decode, hot/scan/scatter/
cold, finalize, main obs, and terminal obs are all in the captured sequence.
Live reward/reset weights are copied into the existing persistent device PODs
on the current stream, so captured graphs pick them up through their unchanged
pointers; the weight setters must not be called inside an active capture.
Graphs are released in the destructor.

## 2. Supported vocabulary, gaps, and caveats

### 2.1 Profiles

| Component | Profile strings | Result |
| --- | --- | --- |
| `obs_profile` | `raw_flat`, `nexto` | `raw_flat` -> one `[N, 2, 81]` float32 output; `nexto` -> `q [N, 2, 32]` + `kv [N, 2, 37, 24]` |
| `reward_profile` | `nexto`, `zero` | 8 Nexto terms (see conformance doc); `zero` -> no terms, mechanics still active |
| `reset_profile` | `default`, `none` | five weighted reset scenarios; `none` -> empty spec, reset falls back to kickoff |
| `action_profile` | `continuous`, `discrete` | `Continuous8` (no table) or `DiscreteLookup` with `action_table` rows `[1, 512]` |

`obs_spec`, `reward_spec`, `reset_spec`, `action_spec` (Python dict or
`to_dict()` object) override the corresponding profile at construction when
non-`None`. `RewardProfile`/profile strings remain the shorthand for the
built-ins. Custom specs use strict keys and enum names listed in
`cuda/rl_binding.h` and `python/rl_schema.py`; unknown/missing keys or unknown
enum values raise at construction.

### 2.2 Current limitations and verified caveats

These are present behavior in the working tree, not future promises:

1. **Terminal observation history lags the terminal step.** `terminal_obs`
   uses the `rl_state_terminal_` snapshot copied before
   finalize, so `episode_steps` and `prev_action` reflect the pre-finalize
   state (for Nexto, `q[24:32]` in `terminal_obs` is the previous step's
   controls, not the terminal action). `raw_flat` is unaffected. The verify
   script checks this behavior explicitly
   (`nexto_terminal_history_is_previous_step_controls`). `HostRlEnv` builds
   `terminal_obs` before updating history as well.
2. **`set_state(..., mask=...)` masks physics only.** `TrainStepper::set_state`
   passes the mask to `env::launch_set_state_1v1`, but then calls
   `launch_rl_init_history` for all envs because that launcher has no mask
   variant. Untouched rows keep their physics state but their RL history is
   reinitialized (Nexto `q[24:32]` becomes zero for every row). The verify
   script exercises this (`set_state_mask_reinitializes_history_for_all_rows`).
   `HostRlEnv::set_state` has no mask overload at all.
3. **Nexto reference pad table differs at token 27 by 2 uu.** The reference
   `BOOST_LOCS[27]` in `nexto_vec_env.cpp` is `(-940, 3310, 70)`, while the
   physical pad layout (and `device_pad_pos_uu`) is `(-940, 3308, 70)` at
   physical pad 29. The lowered Nexto profile emits positions from the
   physical pad layout, so its token 27 Y is `3308`, not `3310`; nearest-pad
   mapping still selects the same physical pad. Details in
   `RL_CONFORMANCE.md`.
4. **Reward conditions outside `kBoostPickup`, and two pickup kinds, remain
   unsupported.** Conditions are lowering-supported only on `kBoostPickup`
   and only one non-`kAlways` condition: `kBallAboveHeight`,
   `kBallBelowHeight`, `kBallSpeedAbove`, `kBallSpeedBelow`,
   `kCarIsFlipping`, `kTouchedBall`, `kNoTouch`. `kCarAirborne` and
   `kCarOnGround` are rejected even on pickup; more than one active condition
   on pickup is rejected; any non-`kAlways` condition on another reward kind
   is rejected with `kInvalidRewardCondition`. Modifier masks are accepted
   only in the combinations each lowerer represents (see 1.5): plain touch,
   aerial `Aerial|Direction`, backboard `Backboard` or `Aerial|Backboard`, each
   optionally with `touch_snapshot`; boost pickup with optional
   `team_orient`/`invert_condition` (invert requires a condition); boost burn
   with optional `boost_burn`/`invert_condition`; zone with required
   `own_half|goal_side` and optional `invert_condition`; whiff with optional
   `flip_whiff`/`invert_condition`; event count with optional `event_edge` and
   `invert_condition` only when `event_edge` is set; state difference with
   optional `direction`/`team_orient`; distance with optional
   `invert_condition`; action cost with optional `action_absolute`; goal,
   ball-velocity and constant require zero. Unsupported masks return
   `kInvalidRewardMask`.
5. **Discrete decode parity caveat (int32 and int64 are both supported).**
   Actions accept contiguous CUDA int32 or int64 `[N, 2]`; multi-head/nested
   discrete tuples are not represented. GPU decode clamps nothing and silently
   emits zero controls for an invalid row or null table, whereas
   `HostRlEnv::step_discrete` returns an error for the same input.
6. **`terminate_on_goal=false` is rejected; `auto_reset` is effectively always
   true.** `lower_stepper_reward` returns `kInvalidRewardKind` for
   `terminate_on_goal=false` (device reward always terminates on goal). The
   `StepperSpec::auto_reset` field is declared but not consumed by lowering or
   the binding; `TrainStepper` sets `auto_reset=true` and always resets done
   envs in the same step, and `HostRlEnv` also always auto-resets. There is no
   non-auto-reset RL mode yet.
7. **Multiple action-history lags are not accumulated end to end.** The device
   descriptor and `rl_state` support up to four prev-action lags, and tests
   exercise manually populated lags. However `RlHistory` stores only one
   previous action per seat, and `store_reward_history_soa` /
   `store_reward_history` write lag 0 and explicitly clear lags 1..3 to zero
   every time. In live training only lag 0 is populated. `reset_on_done=true`
   zeros lag slots `>= episode_steps`; `reset_on_done=false` is accepted and
   lowers, but done-row history is still reinitialized from the reset state.
8. **Live updates cover weights only.** `TrainStepper`/`RLTrainEnv` expose
   `reward_weights()` / `set_reward_weights(weights)` and `reset_weights()` /
   `set_reset_weights(kickoff_weight=None, weights=None)` for asynchronous,
   recapture-free updates of term weights and reset sampling weights. Still
   construction-time only: reward term params/thresholds (distances, speed/
   height thresholds, comparator, burn axis), reset ranges/probabilities and
   scenario kinds, observation/action specs, and timeout/episode limits.
   `HostRlEnv` has no live weight setters, and `RlRuntimeParams` is not a
   batch update API. Weight setters must not be called during stream capture.
9. **QuestionMark subset profile is a C++ host API only.** `make_questionmark_
    obs_spec` / `questionmark_pad_order` and `test_rl_qm_profile` exist, but
    the Python `obs_profile` strings and `python/rl_schema.py` profile
    builders still cover only `raw_flat` and `nexto`.
10. **No GPU validation, performance, sanitizer, or `ptxas -v` result is
    claimed in this document.** No GPU commands were run while writing it.
    The optimized observation kernels are wired in `setup.py` and
    `cuda/rl_binding.cpp`, but host evaluator parity and the host-sim check
    are not a GPU execution proof. The bench/verify/sanitizer commands below
    are the intended Colab procedure; Windows CPU tests and the clang++
    host-simulation result are reported in section 3.

## 3. Build and test

### 3.1 Windows CPU (MSVC + Ninja)

Run from a Visual Studio developer environment (so `cl.exe` can find the
standard library), at the worktree root. The existing build directory was
configured with these values (Debug cache):

```powershell
cmake -S . -B build -G Ninja `
  -DCMAKE_BUILD_TYPE=Debug `
  -DRSC_MESH_DIR=E:/rl-bot/collision_meshes/soccar `
  -DRSC_ORACLE_SRC=E:/rl-bot/src/RocketSim `
  -DRSC_ORACLE_LIB=E:/rl-bot/build/oracle/RocketSim.lib `
  -DRSC_BALL_ORACLE=E:/rl-bot/build/data/ball_oracle.bin `
  -DRSC_CAR_ORACLE=E:/rl-bot/build/data/car_oracle.bin `
  -DRSC_CAR_GROUND_ORACLE=E:/rl-bot/build/data/car_ground_oracle.bin `
  -DRSC_HIT_ORACLE=E:/rl-bot/build/data/hit_oracle.bin `
  -DRSC_CARCAR_ORACLE=E:/rl-bot/build/data/carcar_oracle.bin `
  -DRSC_WORLD_ORACLE=E:/rl-bot/build/data/world_oracle_s7.bin
cmake --build build
ctest --test-dir build --output-on-failure
ctest --test-dir build -R '^rl_' --output-on-failure   # RL-only
python tests/test_rl_trainer.py
```

At the time of writing CMake registers **20 CTest entries**: 12 RL targets
(`rl_spec`, `rl_soa`, `rl_reward`, `rl_obs`, `rl_reset`, `rl_step`,
`rl_obs_lower`, `rl_reward_lower`, `rl_device`, `rl_host_env`, `rl_obs_soa`,
`rl_qm_profile`) and 8 physics/oracle targets (`bvh`, `ball_oracle`, `car_air`,
`car_ground`, `car_ball_hit`, `car_world`, `sat_clip`, `carcar`). The CTest
gate excludes `carcar`, so it runs 19 tests; a fresh private out-of-tree Ninja
build gave **19/19 passed**. The shared worktree `build/` directory may hold
older binaries; prefer rebuilding or using the gate helper.

`tools/run_rl_cpu_gate.ps1` enters the Visual Studio developer shell, configures
a fresh out-of-tree Ninja build (refuses the shared worktree build dir), builds
the auto-discovered registered test targets (excluding `test_carcar`), runs
CTest excluding `carcar`, compiles the RL Python files, runs the CPU Python
tests, and optionally runs the offline CUDA check. Example invocation (Windows
PowerShell 5.1 is sufficient):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File tools/run_rl_cpu_gate.ps1 `
  -BuildDir "$env:TEMP\rl_cpu_gate" -SkipCudaCheck
```

Fresh results from that private build on Windows CPU (all RL test binaries
exit 0):

| Test binary | Observed summary |
| --- | --- |
| `test_rl_spec` | `all 33 rl_spec tests passed` |
| `test_rl_soa` | `797 checks, 0 failures` |
| `test_rl_reward` | `348 checks, 0 failures, parity max abs error 9.537e-07` |
| `test_rl_obs` | `nexto_qkv_max_abs_diff=2.38418579e-07`, `rawflat_max_abs_diff=0`, `failures=0` |
| `test_rl_reset` | `rl_reset passed` |
| `test_rl_step` | `rl_step passed` |
| `test_rl_obs_lower` | `nexto_qkv_max_abs_diff=4.76837158e-07`, `failures=0` |
| `test_rl_reward_lower` | `11050 checks, 0 failures` |
| `test_rl_device` | `1354 checks, 0 failures` |
| `test_rl_host_env` | `3193 checks, 0 failures` |
| `test_rl_obs_soa` | `failures=0 max_abs_diff=0` |
| `test_rl_qm_profile` | `failures=0` |
| `tests/test_rl_trainer.py` | `Ran 34 tests ... OK` |
| `tests/test_rl_schema.py` | `Ran 11 tests ... OK (skipped=1)` (extension-only parse test skipped on CPU because `rocketsim_cuda_ext` is not importable) |

The single-arena host-reference tests cover shapes/origin/history, goal/timeout
and episode truncation, randomized episodes, action decode/validation,
determinism, stats/reset, `set_state` variants, terminal-disabled behavior,
seeds, frames/mirroring and new reward semantics. `test_rl_device` covers
host/device evaluator randomized obs/reward parity, extended modifiers and
pickup conditions, history roundtrips, and the pad table. `test_rl_obs_soa`
compares the partial evaluator with the full-snapshot evaluator (including
bits, frames, anchors, field flags, history reset modes, `steps_since_touch`,
and scalar tiling). `test_rl_qm_profile` covers the QuestionMark subset
profile.

Optional offline CUDA translation-unit type check and host simulation
(clang++ on host; not an nvcc/ptxas replacement):

```powershell
python tools/check_rl_cuda_compile.py --host-sim
python tools/check_rl_cuda_compile.py --obs-opt-host-sim
```

It lowers `kernel<<<...>>>` launches to typed host calls, checks the selected
`.cu` sources in host and `__CUDACC__` / `__CUDA_ARCH__=890` modes, and with
`--host-sim` builds/runs host simulations for lowered sources present in
`--source` (`tools/cuda_stubs/rl_kernel_host_sim_test.cpp` for
`cuda/rl_kernel.cu`, and an `rl_obs_opt` driver for
`cuda/rl_obs_kernel_opt.cu`). Default sources are `cuda/rl_kernel.cu` and
`cuda/env_kernel.cu`; `--obs-opt-host-sim` is a shortcut for
`--source cuda/rl_obs_kernel_opt.cu --host-sim`. Use repeatable `--source`,
`--cxx`, `--mesh-dir`, and `--no-device-branch` as needed. Observed for
`python tools/check_rl_cuda_compile.py --host-sim`:
`rl kernel host simulation: 1508 checks, 0 failures` and
`5/5 compile passes succeeded` (exit 0; clang++ also printed four
deprecated-enum-compare warnings from `rl_reward_lower.h` static_asserts).
Observed for `python tools/check_rl_cuda_compile.py --obs-opt-host-sim`:
`rl obs opt host simulation: 5353 checks, 0 failures, 2 profiles, 137 terminal
rows, 69 goal terminals` and `3/3 compile passes succeeded` (exit 0; same four
warnings), covering raw_flat/nexto lowered partial kernels against the host
reference. These host-simulation results are not GPU validation.

### 3.2 Colab GPU

Run in a GPU Colab runtime from the worktree root (soccar meshes available):

```bash
pip install -e . --no-build-isolation
```

`setup.py` builds the single CUDA extension `rocketsim_cuda_ext` from
`cuda/binding.cpp`, `cuda/rl_binding.cpp`, `cuda/env_kernel.cu`,
`cuda/rl_kernel.cu`, `cuda/rl_obs_kernel_opt.cu`, and the host lowering/
physics `.cpp` sources (`src/cmf.cpp`, `src/bvh.cpp`, `src/arena_geom.cpp`,
`src/bullet_order.cpp`, `src/broadphase.cpp`, `src/rl_spec.cpp`,
`src/rl_obs_lower.cpp`, `src/rl_reward_lower.cpp`) with C++23
(`-O3 -std=c++23`) and nvcc C++20
(`-O3 -std=c++20 --expt-relaxed-constexpr --ptxas-options=-v -lineinfo`).
`TORCH_CUDA_ARCH_LIST` is derived from the visible GPU when unset.
`pip install -e . --no-build-isolation --force-reinstall` or deleting the
build temp directory forces recompilation if editable build caches hide a
`ptxas -v` report. `tools/bench_rl_colab.py --build` and
`tools/verify_rl_colab.py --build` invoke that same pip command.

**One-shot orchestrator** (`tools/colab_rl_runner.py`, stdlib-only): checks
Python/PyTorch/CUDA/device memory first and fails before running stages if no
CUDA GPU is available; requires Python >= 3.10. In a Colab GPU runtime:

```bash
python tools/colab_rl_runner.py --find-soccar
python tools/colab_rl_runner.py \
    --soccar-dir /content/collision_meshes/soccar \
    --bench-counts 1024,4096,16384 --bench-iters 200 \
    --out-dir /content/rl_colab_out
```

Stages run in order and stop at the first failure (remaining stages reported
NOT RUN; non-zero exit): (1) **build** `python -m pip install -e .
--no-build-isolation`, capturing ptxas lines to
`<out-dir>/logs/build_ptxas.log`; (2) **verify** `verify_rl_colab.py` with
`--count <verify-count> --device-index D --skip-build`; (3) **sanitizer**
`compute-sanitizer --tool <tool> python tools/verify_rl_colab.py ... --count
<sanitizer-count> --skip-build`, default tool `memcheck` (choices
`memcheck`, `racecheck`, `initcheck`, `synccheck`, `none`; skipped with a
warning when the tool is absent from PATH); (4) **smoke** `train_nexto_rl.py
--smoke --device-index D`; (5) **bench** `bench_rl_colab.py` with
`--compare-physics --out-json <out-dir>/bench.json`. Options include
`--repo-dir`, `--find-soccar`, `--build` (default) / `--no-build`,
`--skip-verify`, `--skip-smoke`, `--skip-bench`,
`--sanitizer none` to skip sanitizer, `--verify-count` and `--sanitizer-count`
(both default 8 and must be `>= 8` for the verifier's mixed done/non-done
checks), `--device-index`, `--bench-counts` (runner default
`1024,4096,16384`), `--bench-iters` (default 200), `--out-dir` (default
`<repo-dir>/out`). Outputs: `<out-dir>/logs/` (`build.log`,
`build_ptxas.log`, `verify.log`, `sanitizer_<tool>.log`, `smoke.log`,
`bench.log`), `<out-dir>/bench.json`, and machine-readable
`<out-dir>/summary.json` including captured ptxas lines.

**Verifier** (`tools/verify_rl_colab.py`): requires CUDA GPU and
`--soccar-dir`. Default `--count 323` (minimum 8 for mixed done/non-done
checks); `--device-index` (default 0); `--build` forces
`pip install -e . --no-build-isolation` before import; `--skip-build` prevents
auto-install; `--build` and `--skip-build` are mutually exclusive. If the
extension is not importable it auto-installs unless `--skip-build`. Each
section prints PASS/FAIL and any failure makes the process exit non-zero.
Sections cover profile layouts/metadata, immediate observation refresh and
`terminal_obs`/`reset_mask` clearing after `reset`/`set_state`, `set_state` raw
and Nexto reference values, custom schema kwargs, reset determinism/masks,
set_state masks/history behavior, discrete lookup decode parity (including
int64 vs int32 and invalid rows), graph determinism across ticks, goal
termination/rewards/final obs, Nexto terminal history and auto-reset,
truncation/termination precedence, zero reward + ticks 255, stats
pop/increments, API validation, and live reset-weight updates (if the loaded
extension exposes the API; the checks include invalid inputs leaving state
unchanged).

```bash
python tools/verify_rl_colab.py --soccar-dir /content/collision_meshes/soccar
python tools/verify_rl_colab.py --soccar-dir /content/collision_meshes/soccar \
    --count 323 --build
```

**Benchmark** (`tools/bench_rl_colab.py`): defaults `--counts
1024,4096,16384,32768`, `--iters 200`, `--warmup 20`, `--ticks 8`,
`--profile raw_flat`, `--reward-profile nexto`, `--reset-profile default`,
`--action-profiles continuous`, `--action-table-rows 27`, `--device 0`,
`--seed 42`, `--max-episode-steps 900`, `--max-steps-since-touch 225`. Optional
`--action-profiles continuous,discrete` (or `both`), `--collect-final-obs`,
`--compare-physics` (Stepper1v1 baseline), `--build`, `--out-json <path>`.
Reports per-step wall and CUDA-event latency, throughput, cold-start first/
second-call vs steady state, scaling/comparisons, and hard gates
(`finite_outputs`, `memory_stable`, `persistent_outputs`, `stats_ok`,
`reset_mask_ok`; the last is n/a unless `--collect-final-obs`). Exit code 2
when hard gates fail. Throughput convention for TrainStepper:
`env_steps/s = agent_steps/s = N*iters/elapsed`, `player_steps/s = 2x`; traffic
MB/s is an approximate model (796-byte arena, 416-byte RL state, 100-byte
StepAccum, action copy), not a hardware counter measurement, and ignores cold
passes/reset snapshots/stats atomics/scratch.

```bash
python tools/bench_rl_colab.py --soccar-dir /content/collision_meshes/soccar
python tools/bench_rl_colab.py --soccar-dir /content/collision_meshes/soccar \
    --counts 1024,4096,16384,32768 --iters 200 --warmup 20 --ticks 8 \
    --profile raw_flat --compare-physics --out-json bench_rl.json
python tools/bench_rl_colab.py --soccar-dir /content/collision_meshes/soccar \
    --profile nexto --action-profiles continuous,discrete
```

**Example PPO trainer** (`tools/train_nexto_rl.py`): minimal runnable
integration example, not a tuned Nexto recipe. Needs CUDA and the built
extension. `--smoke` caps updates at 2, envs at 8, rollout steps at 8, epochs
at 2, hidden width at 64, episode limit at 4 and steps-since-touch limit at 3.
Defaults to `--collect-final-obs` true (`--no-collect-final-obs` disables).

```bash
python tools/train_nexto_rl.py --soccar collision_meshes/soccar --smoke
```

### 3.3 compute-sanitizer on a small script

`compute-sanitizer` targets are large and slow, so use a small script rather
than the default 323-env verifier. `tools/colab_rl_runner.py` automates a
smaller wrapper run against the verifier
(`compute-sanitizer --tool <memcheck|racecheck|initcheck|synccheck> python
tools/verify_rl_colab.py --soccar-dir DIR --count 8 --device-index D
--skip-build`, selected with `--sanitizer <tool>` and
`--sanitizer-count N`). Example standalone `/tmp/rl_small_verify.py`:

```python
import torch
import rocketsim_cuda_ext as ext

soccar = "/content/collision_meshes/soccar"
table = torch.zeros((27, 8), dtype=torch.float32, device="cuda")
a = ext.TrainStepper(
    soccar, count=16, obs_profile="raw_flat", reward_profile="nexto",
    reset_profile="default", action_profile="continuous", ticks=8,
    max_episode_steps=3, max_steps_since_touch=2, collect_final_obs=True,
)
actions = torch.zeros((16, 2, 8), dtype=torch.float32, device="cuda")
actions[:, :, 0] = 1.0
for _ in range(4):
    out = a.step(actions)
    assert torch.isfinite(out["obs"]["raw_flat"]).all()
    assert torch.isfinite(out["rewards"]).all()
print(a.pop_stats())

b = ext.TrainStepper(
    soccar, count=8, obs_profile="nexto", action_profile="discrete",
    action_table=table, ticks=2, max_episode_steps=4, max_steps_since_touch=3,
    collect_final_obs=True,
)
idx = torch.zeros((8, 2), dtype=torch.int32, device="cuda")
for _ in range(3):
    out = b.step(idx)
    assert torch.isfinite(out["obs"]["kv"]).all()
print(b.pop_stats())
torch.cuda.synchronize()
```

Run each tool separately (they are not combined in one invocation):

```bash
compute-sanitizer --tool memcheck  python /tmp/rl_small_verify.py
compute-sanitizer --tool racecheck python /tmp/rl_small_verify.py
compute-sanitizer --tool initcheck python /tmp/rl_small_verify.py
```

For a further sanity pass, try a single env count such as 1-4 and `ticks=1`;
the example intentionally crosses reset/truncation boundaries and exercises
both continuous and discrete action paths. Int64 discrete actions can be
exercised by using `dtype=torch.int64` for `idx`. Any reported error must be
resolved or explicitly triaged; no sanitizer pass is asserted here (no GPU
run was performed).

### 3.4 ptxas `-v` log checks and register/spill gate

`setup.py` always passes `--ptxas-options=-v`; on a fresh build capture the
whole log, for example (or let `tools/colab_rl_runner.py` capture ptxas lines
to `<out-dir>/logs/build_ptxas.log` and print the `Used ...`/`spill` lines):

```bash
pip install -e . --no-build-isolation 2>&1 | tee build_rl.log
grep -E "ptxas info|ptxas warning|Compiling entry function" build_rl.log
```

For each compiled RL kernel entry (`rl_decode_actions_kernel` /
`rl_decode_actions_i64_kernel`, `rl_step_hot_kernel`, `rl_step_cold_kernel`,
`rl_finalize_kernel`, `rl_obs_kernel`, `rl_obs_terminal_kernel`, and the
active optimized observation kernels `rl_obs_scalar_opt_kernel`,
`rl_obs_entity_opt_kernel`, `rl_obs_pad_opt_kernel`,
`rl_obs_action_opt_kernel` and their terminal instantiations), inspect the
`ptxas info` line for its register count, stack frame, spill stores, and
spill loads. The gate convention is: no unexpected register-count growth
beyond the approved baseline for the step/finalize kernels and **0 bytes spill
stores / 0 bytes spill loads**; build a table of actual counts per kernel from
the Colab log. `ptxas -v` output is absent when ninja reuses a cached object,
so force a rebuild when changing kernels. `tools/check_rl_cuda_compile.py` is
only a host clang type check/host simulation and does not report registers or
spills. No register or spill numbers are asserted here; collect them from the
first fresh Colab build.

## 4. Python usage

### 4.1 `TrainStepper` profiles (CUDA)

```python
import torch
import rocketsim_cuda_ext as ext

soccar = "/content/collision_meshes/soccar"
env = ext.TrainStepper(
    soccar,
    count=64,
    obs_profile="raw_flat",      # or "nexto"
    reward_profile="nexto",      # or "zero"
    reset_profile="default",     # or "none"
    action_profile="continuous", # or "discrete" with action_table
    ticks=8,
    max_episode_steps=900,
    max_steps_since_touch=225,
    collect_final_obs=True,      # optional terminal_obs storage
)

controls = torch.zeros((64, 2, 8), dtype=torch.float32, device="cuda")
controls[:, :, 0] = 1.0          # throttle; jump/boost/handbrake > 0.5
out = env.step(controls)        # optional ticks=1..255
print(out["obs"].keys())        # raw_flat or q, kv
print(env.obs_shapes)            # e.g. {"raw_flat": torch.Size([64, 2, 81])}
print(env.pop_stats())           # syncs host: steps/terminated/truncated/resets/ticks

# Live weight updates (async H2D on the current stream; no graph recapture):
print(env.reward_weights())      # {"term_count": 8, "weights": [...]}
env.set_reward_weights([w * 0.5 for w in env.reward_weights()["weights"]])
print(env.reset_weights())       # {"kickoff_weight": 0.25, "weights": [8 floats]}
env.set_reset_weights(kickoff_weight=0.10,
                      weights=[0.10, 0.30, 0.25, 0.20, 0.15])
# Do not call either setter inside an active CUDA stream capture.
```

Discrete lookup:

```python
table = torch.zeros((27, 8), dtype=torch.float32, device="cuda")
table[0, 0] = 1.0
env = ext.TrainStepper(
    soccar, count=64, obs_profile="nexto", action_profile="discrete",
    action_table=table, ticks=8, collect_final_obs=True,
)
actions_i32 = torch.zeros((64, 2), dtype=torch.int32, device="cuda")
out = env.step(actions_i32)     # each dtype has its own graph entry
actions_i64 = torch.zeros((64, 2), dtype=torch.int64, device="cuda")
out = env.step(actions_i64)
```

`set_state(ball, cars, car_flags=None, pads=None, mask=None)` takes float32
CUDA `ball [N, 9]`, `cars [N, 2, 20]`, optional int32 `car_flags [N, 2]`,
optional float32 `pads [N, 34]`, and optional mask; `flags=` is accepted as an
alias for `car_flags`. `reset(mask=None, seed=None)` resets all envs
(`mask=None`), or for a mask tensor resets rows whose entry is non-zero and
leaves zero rows unchanged; without `seed`, the internal seed increments from
the constructor seed. `reset` and `set_state` immediately launch the optimized
observation kernels on the current stream so `obs` is fresh without a
following `step`; with `collect_final_obs=True` they also zero all
`terminal_obs` rows and `reset_mask` (see 4.4). All outputs are persistent
views, overwritten by the next call.

### 4.2 Building a custom policy with `python.rl_schema`

```python
import torch
import rocketsim_cuda_ext as ext
from python.rl_schema import (
    ObsField, ObsSpec, OutputDimension, OutputSpec,
    RewardCondition, RewardSpec, RewardTerm, ScalarBlockSection,
)

obs = ObsSpec(
    outputs=[OutputSpec(name="custom", layout="scalar_flat",
                        shape=OutputDimension(rank=2, sizes=[2, 8]))],
    sections=[ScalarBlockSection(
        output_id=0, start_offset=0, scope="per_player",
        frame="world", fields=[
            ObsField(source="ball", property="ball_pos_x"),
            ObsField(source="ball", property="ball_pos_y"),
            ObsField(source="ball", property="ball_pos_z"),
            ObsField(source="self_car", property="pos_x", scale=1/2300.0),
            ObsField(source="self_car", property="pos_y", scale=1/2300.0),
            ObsField(source="self_car", property="pos_z", scale=1/2300.0),
            ObsField(source="self_car", property="boost", scale=0.01),
            ObsField(source="self_car", property="on_ground"),
        ])],
)
reward = RewardSpec(terms=[
    RewardTerm(kind="goal_event", target="zero_sum", weight=10.0),
    RewardTerm(kind="touch_event", target="both", weight=0.5),
    RewardTerm(kind="action_cost", target="both", weight=-0.01,
               params=[0.0, 0.05, 0, 0, 0, 0, 0, 0],
               modifier_mask=["action_absolute"]),
    RewardTerm(kind="boost_pickup", target="both", weight=0.15,
               params=[100.0, 0, 0, 0, 0, 0, 0, 0],
               conditions=[RewardCondition(kind="ball_speed_below",
                                           threshold=1500.0)]),
    RewardTerm(kind="state_difference", target="both", weight=0.005,
               params=[0.0, 1.0, 1.0, 0.0, 0, 0, 0, 0],
               modifier_mask=["team_orient"]),
])
env = ext.TrainStepper(
    "/content/collision_meshes/soccar", count=32,
    obs_spec=obs,             # dataclass with to_dict() accepted
    reward_spec=reward.to_dict(),
    reset_profile="default",  # still used because reset_spec is omitted
    ticks=8, collect_final_obs=False,
)
print(env.obs_shapes)         # {"custom": torch.Size([32, 2, 8])}
```

Note: `ObsSpec`/`RewardSpec` builders come from `python.rl_schema`; the
`TrainStepper` profiles remain the zero-boilerplate path. The extended
modifier names shown above (`action_absolute`, `team_orient`,
`invert_condition`, `touch_snapshot`) and the original names are accepted by
`rl_schema.py`, by `cuda/rl_binding.cpp`'s custom-schema parser, and by the
public host `RewardModifier` enum (`kRewardModActionAbsolute = 1 << 16`,
`kRewardModTeamOrient = 1 << 17`, `kRewardModInvertCondition = 1 << 18`,
`kRewardModTouchSnapshot = 1 << 19`, `kAllRewardModifiers = 0xF00FF`).
`python/rl_trainer.RLTrainEnv` now forwards `obs_spec`, `reward_spec`,
`reset_spec`, and `action_spec` at construction (positionally or by keyword),
along with the profile arguments, and exposes `reward_weights()`,
`set_reward_weights(weights)`, `reset_weights()`, and
`set_reset_weights(kickoff_weight=None, weights=None)`.

### 4.3 `RLTrainEnv` wrapper and GAE helpers

```python
import torch
from python.rl_trainer import (
    RLTrainEnv, compute_gae, flatten_obs, team_reward, loss_mask, bootstrap_mask,
)

env = RLTrainEnv(
    "/content/collision_meshes/soccar", count=64,
    obs_profile="nexto",       # or "raw_flat"
    reward_profile="nexto",
    reset_profile="default",
    action_profile="continuous",
    ticks=8, max_episode_steps=900, max_steps_since_touch=225,
    collect_final_obs=True,    # needed for exact V(terminal_obs) bootstrap
)
# Optional: obs_spec=..., reward_spec=..., reset_spec=..., action_spec=...
# are forwarded unchanged to TrainStepper at construction.
result = env.step(torch.zeros((64, 2, 8), dtype=torch.float32, device="cuda"))
flat = flatten_obs(result.obs, mode="nexto")   # [N, 2, 920] (q 32 + kv 37*24)
# result.obs: raw_flat -> {"raw_flat": [N,2,81]}; nexto -> {"q": [N,2,32], "kv": [N,2,37,24]}
rewards_blue = team_reward(result.rewards, player=0)   # [N]; seat 0 blue, seat 1 orange
# flatten_obs allocates a new cat buffer for nexto; raw_flat is a reshape view.
# All StepResult tensors are persistent extension views; copy to retain.

# Minimal rollout + GAE:
T, N = 8, 64
rew = torch.zeros((T, N, 2), device="cuda")
val = torch.zeros((T, N, 2), device="cuda")
next_val = torch.zeros((T, N, 2), device="cuda")
term = torch.zeros((T, N), dtype=torch.uint8, device="cuda")
trunc = torch.zeros((T, N), dtype=torch.uint8, device="cuda")
adv, ret = compute_gae(rew, val, term, trunc, next_val, gamma=0.99, lam=0.95)

# Live weight forwarding on the wrapper:
rw = env.reward_weights()        # {"term_count": ..., "weights": [...]}
env.set_reward_weights(rw["weights"])
res_w = env.reset_weights()      # {"kickoff_weight": ..., "weights": [8 floats]}
env.set_reset_weights(kickoff_weight=res_w["kickoff_weight"])
```

`compute_gae` recurrence (per trailing element; shapes `[T, ...]`):

```
not_term = 1 - terminated
live     = 1 - max(terminated, truncated)
delta_t  = r_t + gamma * next_values_t * not_term_t - values_t
adv_t    = delta_t + gamma * lam * live_t * adv_{t+1},   adv_T = 0
returns  = adv + values
```

Terminated (goal) transitions never bootstrap (`not_term = 0`) and cut GAE
propagation. Truncated (time-limit) transitions still bootstrap from
`next_values_t` (`not_term = 1`) because a timeout is not an absorbing terminal
state, but `live = 0` cuts the trace across the auto-reset boundary. For exact
truncated bootstraps with `collect_final_obs=True`, replace
`next_values[t]` on truncated rows with `V(terminal_obs[t])`; otherwise use
`V(post_reset_obs)` as the common approximation. Terminated rows never use
it. Flags are cast/broadcast on device inside `compute_gae`; uint8 flags
`[T, N]` broadcast over a trailing seat dimension `[T, N, 2]`. If both flags
were set, the code treats the row as terminated; the extension never emits
both. `loss_mask(terminated, truncated)` returns `1 - max(terminated,
truncated)` (live-transition mask), `bootstrap_mask(terminated)` returns
`1 - terminated`, and `team_reward` selects a seat without summing seats
(zero-sum goal + shared `Both` shaping terms are not negatives of each other).

### 4.4 `collect_final_obs` contract

Default is `False` on `TrainStepper` and `RLTrainEnv`; the example trainer
`tools/train_nexto_rl.py` defaults it to `True`. When enabled, the binding
allocates `terminal_state_` and `rl_state_terminal_`, captures the pre-reset
physics state for done rows in finalize, and runs the optimized terminal obs
kernels under a `reset_mask` for done rows. `terminal_obs` has the same
keys/shapes as `obs`. Construction, `reset`, and `set_state` zero all
`terminal_obs` rows and `reset_mask`; after a `step`, non-done rows are stale
(zeros before the first done step, otherwise values from an earlier done
step). Main `obs` is always post-finalize (post-reset for done rows) and is
refreshed immediately on explicit `reset`/`set_state`. Disable
`collect_final_obs` when terminal bootstraps are not needed to avoid the extra
kernels, snapshot copy, and storage.

## 5. File map and ownership

Path roles (new uncommitted files are `??` in `git status`; existing files
modified by this branch are listed with their role):

| Area | Files | Role |
| --- | --- | --- |
| Host schema and validation | `include/rsc/rl_spec.h`, `src/rl_spec.cpp` | Schema structs, validators, helpers/examples, action decode |
| Observation schema/lowering | `src/rl_obs_lower.cpp` (modified), `include/rsc/rl_obs_lower.h`, `tests/test_rl_obs_lower.cpp` (modified), `tests/test_rl_obs.cpp` (modified), `include/rsc/rl_qm_profile.h`, `src/rl_qm_profile.cpp`, `tests/test_rl_qm_profile.cpp` | Declarative -> fixed descriptors, RawFlat/Nexto/QuestionMark subset specs, host snapshot fill, parity tests |
| Reward/reset lowering | `include/rsc/rl_reward_lower.h`, `src/rl_reward_lower.cpp`, `tests/test_rl_reward_lower.cpp` (modified), `include/rsc/rl_host_env.h`, `src/rl_host_env.cpp` | Reward config + reset params lowering (including extended public modifier bits, pickup conditions, burn axis), host reference env, snapshot/history helpers |
| Device/shared cores | `include/rsc/rl_obs.h` (modified), `include/rsc/rl_reward.h` (modified), `include/rsc/rl_reset.h`, `include/rsc/rl_soa.h`, `include/rsc/rl_step.h`, `include/rsc/rl_device.h`, `include/rsc/rl_obs_soa.h`, `tests/test_rl_device.cpp`, `tests/test_rl_obs_soa.cpp` | Fixed descriptors, full and partial evaluators, SoA views, reset, hot/cold step helpers, snapshot/history helpers |
| CUDA RL runtime | `cuda/rl_kernel.h`, `cuda/rl_kernel.cu`, `cuda/rl_binding.h`, `cuda/rl_binding.cpp`, `cuda/rl_obs_kernel_opt.h`, `cuda/rl_obs_kernel_opt.cu`, `setup.py` (modified), `CMakeLists.txt` (modified) | Step/finalize/decode/optimized-obs kernels, TrainStepper binding/spec parser, live weight updates, immediate obs refresh, CUDA graphs, build wiring |
| Existing physics/binding | `cuda/binding.cpp` (modified by `register_rl(m)` only), `cuda/env_kernel.*`, `include/rsc/env_step.h`, other `src/`/`include/rsc/` physics files | Raw Stepper/Stepper1v1 semantics untouched |
| Python trainer/schema | `python/__init__.py`, `python/rl_trainer.py`, `python/rl_schema.py` | Thin RLTrainEnv wrapper forwarding profiles/custom specs/live weights, GAE helpers, stdlib schema dataclasses/profile dicts with extended modifier names |
| Training/verification tools | `tools/train_nexto_rl.py`, `tools/verify_rl_colab.py`, `tools/bench_rl_colab.py`, `tools/colab_rl_runner.py`, `tools/run_rl_cpu_gate.ps1`, `tools/check_rl_cuda_compile.py`, `tools/cuda_stubs/*` | Example PPO, GPU verifier, benchmark, one-shot Colab runner, private CPU gate helper, offline clang type check/host simulation and stubs |
| Tests | `tests/test_rl_spec.cpp`, `test_rl_soa.cpp`, `test_rl_reward.cpp`, `test_rl_obs.cpp`, `test_rl_reset.cpp`, `test_rl_step.cpp`, `test_rl_obs_lower.cpp`, `test_rl_reward_lower.cpp`, `test_rl_device.cpp`, `test_rl_host_env.cpp`, `test_rl_obs_soa.cpp`, `test_rl_qm_profile.cpp`, `test_rl_trainer.py`, `test_rl_schema.py` | Host/device/reference/schema parity, Python helper/wrapper tests, and stdlib schema builder/profile dictionary tests |
| Documentation (owned by this task only) | `docs/RL_HARNESS.md`, `docs/RL_CONFORMANCE.md` | These new docs; no existing files edited |

No `git add`/`git commit` was performed by the documentation task. Other
working-tree files are owned by their corresponding implementation agents;
only the two new docs are authored here.

### 5.1 Commit history on `feat/policy-agnostic-rl-harness`

```
5d5451e feat(rl): lower declarative specs and build host reward/obs snapshots
e719052 feat(rl): add policy-agnostic RL schema, SoA, reward, obs, reset cores
f997fea perf(cuda): reuse car AABBs in hot eligibility and tune launch_bounds
55fb2b2 perf(cuda): cap unrolling and set launch_bounds to cut kernel registers
8351313 perf(cuda): strip QBVH and multi-solver bloat; fix car-car demo parity
d6e3ed2 perf(cuda): add graph capture, fail-tick resume, and car-car parity fixes
62a5b74 perf(cuda): add SoA 1v1 hot/cold compaction and O(1) sorted grid broadphase
faec4ec docs: update continuation notes with rlch and L4 results
48eebbd fix(cuda): remove __noinline__ ABI stack bug and reuse ball ContactList
c6271bc chore: add soccar collision meshes
c57803b docs: add rlch readme and update third-party notices
18af492 feat: add car-world, car-car, 1v1 CUDA stepper, and stack tightening
47f37d3 docs: update continuation notes with git state and test list
4acfa60 test: add sat_clip unit test for ported SAT and polygon clip helpers
6db4d7f chore: pin line endings to LF
9ccc3a8 chore: import rocketsim_cuda working tree
```

The two RL commits are the branch tip; the CUDA stepper, CUDA graph, grid
broadphase, and physics commits below them are the base. New harness files
(device headers, CUDA RL binding/kernels including the wired optimized obs
kernels, host reference env and QuestionMark profile, Python modules, Colab
tools/tests, and these docs) are present in the working tree but not yet
committed at the time of writing.
