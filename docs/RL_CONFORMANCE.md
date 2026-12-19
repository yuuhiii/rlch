# RL Reference Conformance Notes

Companion to [`RL_HARNESS.md`](RL_HARNESS.md). The reference is the existing
CPU/threaded Nexto vector environment at
`E:/rl-bot/nexto_vec_env.cpp` (read-only; outside this worktree). Line numbers
below refer to that file as inspected while writing. The harness does not
modify or depend on it at build time; parity is enforced by the host tests
referenced in each section.

## 1. Observation layouts

### 1.1 RawFlat: `[N, 2, 81]`, dtype float32

Produced by `make_raw_flat_obs_spec()`; the single output name is `raw_flat`,
shape `[N, 2, 81]` (per-player scope, shared world frame). For seat `p` in
`{0 Blue, 1 Orange}` the 81 features are:

| Offset | Count | Feature |
| --- | --- | --- |
| 0..8 | 9 | Ball world state: position (x, y, z), velocity (x, y, z), angular velocity (x, y, z). Position/velocity are in uu (1 BT = 50 uu); angular velocity is unmodified. |
| 9..27 | 19 | Self car: position xyz (uu), velocity xyz (uu/s), basis forward xyz (`basis.c0`), basis up xyz (`basis.c2`), angular velocity xyz, boost, demoed, on_ground, `has_flip_or_jump`. |
| 28..46 | 19 | Opponent car: same 19 features in the same order. |
| 47..80 | 34 | Boost-pad cooldowns in physical pad order `0..33` (identity order). |

Flags are `1.0`/`0.0`. `has_flip_or_jump` is `on_ground || can_flip` where
`can_flip = !has_double_jumped && !has_flipped && air_time_since_jump < 1.25`.
World-frame positions/velocities are not mirrored for the Orange seat; only
the self/opponent car selection swaps.

RawFlat is the harness's flat MLP compatibility profile; the reference file
does not emit a RawFlat tensor directly. `tests/test_rl_obs_lower.cpp`
(`test_raw_flat_profile`) and `tests/test_rl_obs.cpp` compare the lowered
descriptor path bit-for-bit (`same_float_bits`) against the host reference
snapshot: observed `rawflat_max_abs_diff=0` in `test_rl_obs`.

### 1.2 Nexto `q`: `[N, 2, 32]`

Reference: `build_obs_for_player` (`nexto_vec_env.cpp:328-404`) and
`step` output packing. For each seat `p`:

| Columns | Count | Meaning |
| --- | --- | --- |
| 0..23 | 24 | That seat's own car row copied from the team-mirrored, normalized `kv` token (blue car token 0 for Blue, orange car token 1 for Orange). |
| 24..31 | 8 | Previous action vector for that seat, raw floats, no normalization/mirroring. |

The harness lowers `q` as a `ScalarBlockSection` (`scalar_flat`, per-player,
`frame=team_mirror`, `team_mirror=true`, output `[2, 32]`) for the 24 car
features plus an `ActionHistorySection` (`start_offset=24`, `lags=1`,
`action_width=8`, `per_player`, `reset_on_done=true`) for the 8 action columns.
Engine `q` is world-oriented car state normalized/mirrored per seat, not a
yaw-local car row: the self-origin/yaw localization is applied to `kv`, while
`q` keeps normalized team-mirrored self state plus raw previous actions.

### 1.3 Nexto `kv`: `[N, 2, 37, 24]`

Reference: `build_obs_for_player` (`nexto_vec_env.cpp:328-404`), with the pad
order `BOOST_LOCS` at lines 45-58. The `kv` output is `[N, 2, 37, 24]`
(per-player, `frame=yaw_local2d`, `team_mirror=false` at the section level
because Orange mirroring is performed inside the yaw-local transform).

#### Token rows (37, width 24)

| Token | Entity | Content before mirror/normalize/localize |
| --- | --- | --- |
| 0 | Blue car (`kCarSlot`, slot 0) | row[0] = is_self (1 only for seat 0), row[1] = Blue team indicator, row[2] = Orange team indicator; pos/vel at 5..10; basis forward at 11..13; basis up at 14..16; ang vel at 17..19; boost/100 at 20; demoed at 21; on_ground at 22; `has_flip_or_jump` at 23. |
| 1 | Orange car (`kCarSlot`, slot 1) | Same 24-column template; row[0] = is_self (1 only for seat 1), row[1] = Blue indicator, row[2] = Orange indicator. |
| 2 | Ball | row[3] = 1 (entity type indicator); ball pos at 5..7; ball vel at 8..10; ball ang vel at 17..19. Other columns zero. |
| 3..36 | 34 boost pads in Nexto reference order | Row = `3 + k` for reference pad index `k` in `BOOST_LOCS[0..33]`. row[4] = 1; x/y/z at 5..7; row[20] = size (`1.0` if z > 72 uu i.e. big pads, else `0.12`); row[21] = active (`1.0`/`0.0`). Other columns zero. |

Car template column indices: `0..4` metadata padded, `5..7` pos, `8..10` vel,
`11..13` forward, `14..16` up, `17..19` ang vel, `20` boost/100, `21` demoed,
`22` on_ground, `23` has_flip_or_jump. Ball: `3=1`, `5..7` pos, `8..10` vel,
`17..19` ang vel. Pad: `4=1`, `5..7` pos, `20` size, `21` active.

#### Normalization, team mirroring, and yaw localization

Reference arrays (`nexto_vec_env.cpp:76-88`):

```
INVERT[24] = {1,1,1,1,1, -1,-1,1, -1,-1,1, -1,-1,1, -1,-1,1, -1,-1,1, 1,1,1,1}
NORM[24]   = {1,1,1,1,1, 2300,2300,2300, 2300,2300,2300,
              1,1,1, 1,1,1, 5.5,5.5,5.5, 1,1,1,1}
```

For seat 0 (Blue): no mirror; every row is elementwise divided by `NORM`.
For seat 1 (Orange): every row element is first multiplied by `INVERT`
(negating x/y of pos, vel, basis forward, basis up, ang vel; leaving z and
scalar flags), then `row[1]` and `row[2]` (Blue/Orange indicators) are
swapped, then every row is divided by `NORM`. The resulting team-mirrored
self car row (24 floats) is copied to `q[0:24]`, and `q[24:32]` gets that
seat's previous actions.

Then for both seats, using the already mirrored/normalized `q`:

```
theta = atan2(q[11], q[12])          # atan2(forward.x, forward.y)
ct = cos(theta); st = sin(theta)
qpx, qpy, qpz = q[5], q[6], q[7]
for each of the 37 rows:
    row[5] -= qpx; row[6] -= qpy; row[7] -= qpz
    for each base in {5, 8, 11, 14, 17}:
        x, y = row[base], row[base+1]
        row[base]   = ct*x - st*y
        row[base+1] = st*x + ct*y
```

The harness implements this declaratively through `nexto_kv_section()`:
the 37-token `EntityTokenSection` is `per_player`, `frame=ObsFrame::kYawLocal2D`,
`team_mirror=false`; each car/ball field gets normalized with scales
`1/2300` (pos/vel) and `1/5.5` (ang vel), boost `/100`, and Orange mirroring
via the yaw-local transform (`mirror_xy` for Orange, then translate points by
mirrored self pos and rotate XY by `atan2(forward_mirrored.x,
forward_mirrored.y)`; vectors such as velocities, basis, and ang vel are
mirrored and rotated without translation). Scalar flags are not transformed,
and self/opponent slot resolution plus the indicator fields implement the
seat swap. During lowering the trailing 34 boost-pad rows are emitted as a
`PadTokenSection` with `stride=24`, `start=72`, while the three leading car/
ball tokens become three single-token `EntityTokenSection` descriptors.

`tests/test_rl_obs.cpp` (`test_nexto_qkv`, `test_rawflat_exact`) pins this
against an independent reference snapshot; observed
`nexto_qkv_max_abs_diff=2.38418579e-07`.
`tests/test_rl_obs_lower.cpp` (`test_nexto_profile`) pins the lowered
descriptor path including pad order; observed
`nexto_qkv_max_abs_diff=4.76837158e-07` with tolerance `1e-5`.
`tests/test_rl_device.cpp` provides randomized host/device evaluator parity
over the same descriptors.

## 2. Boost pads: order, physical layout, and the token-27 mismatch

The engine's physical pad table is declared in `include/rsc/boost_pads.h`
(`kNumBig = 6`, then 28 small pads) and duplicated in device form in
`include/rsc/rl_device.h` (`device_pad_pos_big_uu`, `device_pad_pos_small_a_uu`,
`device_pad_pos_small_b_uu`, `device_pad_pos_uu`). All pad fields emitted by
observations use physical indices `0..33` and their physical positions.

The reference file has two different orderings:

* `BOOST_LOCS[34]` (`nexto_vec_env.cpp:45-58`) is the order used to fill the
  34 `kv` pad tokens in `build_obs_for_player` (`kv` token `3+k` uses
  `BOOST_LOCS[k]` for its literal position and `pads[e.pad_map[k]]` for
  active state).
* `QM_PAD_LOCS[34]` (`nexto_vec_env.cpp:61-74`) is the QuestionMark manifest
  order (28 small pads followed by 6 big pads), used only for the separate
  `get_qm_tables` output/`qm_pad_map`.

The harness lowers a `PadTokenSection` with an explicit `pad_order[34]` that
must be a permutation of `0..33`. The built-in Nexto profile computes
`nexto_pad_order()` by nearest XY distance between the reference
`BOOST_LOCS` table and `pads::make_pad_layout().pos_uu` and stores the
resulting physical index for each token. Tests also build the QuestionMark
permutation from `QM_PAD_LOCS` and verify both are non-identity permutations.
The lowered Nexto descriptor emits one `PadTokenSection` for the 34 pads; its
order matches the nearest-pad mapping of `BOOST_LOCS` (verified per token by
`test_nexto_profile`).

Known position discrepancy: reference `BOOST_LOCS[27]` is
`{-940.0f, 3310.0f, 70.0f}`, while the physical pad at that location in
`boost_pads.h` and `rl_device.h` is `{-940.0f, 3308.0f, 70.0f}` (physical pad
29). Therefore Nexto `kv` token 27 (pad index `k=27`, row `3+27=30`) has
`row[6] = -940/2300`, `row[7] = 3308/2300` in the harness, i.e. 2 uu less in
Y than the reference's literal `3310/2300` constant. Nearest-pad mapping is
unaffected because `3308` is still closest to `3310` compared with any other
physical pad. The lowerer's `kNextoPadLocs` table retains `3310` for the
mapping calculation, while observed coordinates come from the physical
layout; `tests/test_rl_obs_lower.cpp` builds its reference pad rows from the
physical `ObsPad` positions selected by the map, so its parity tolerance does
not mask this 2-uu reference-constant difference. The same mismatch is visible
in `tests/test_rl_obs.cpp` (`kNextoBoostLocs` has `3310`, `kQmPadLocs` and the
physical layout have `3308`). `QM_PAD_LOCS` has `3308` for both sides, so the
QuestionMark order has no such position difference.

Other pads: big pads are physical indices 0..5 (z=73 uu, size 1.0); small pads
use z=70 uu and size 0.12. Active is `cooldown == 0`. The reference emits the
literal `BOOST_LOCS` coordinates even for inactive pads; the harness likewise
emits static physical positions for every pad and only `active` depends on
cooldown.

## 3. Nexto reward conformance (8 terms)

Reference reward code: `nexto_vec_env.cpp:613-667`; defaults in
`RewardConfig` at lines 90-102. The engine profile is
`make_nexto_reward_spec()` in `src/rl_reward_lower.cpp` (8 terms). Rewards are
float32 `[N, 2]`; seat 0 is Blue, seat 1 Orange. In the formulas below
`oriented(value, player)` means `+value` for Blue and `-value` for Orange for
the Y axis (the team-oriented axis sign is +1 for Z and -1 for X/Y relative
to team sign). `Touched[p]` is the harness event count for seat `p` in the
decision step; `prev_boost`, `prev_flip` are the previous-seat history values.

| # | Engine term (host `RewardKind`, target, weight) | Lowered device form / parameters | Per-seat value |
| --- | --- | --- | --- |
| 1 | `kGoalEvent`, `kZeroSum`, weight `10.0` | `kRewardGoalEvent`, target bits Blue+Orange+ZeroSum, `10.0` | Blue `= +10 * goal`, Orange `= -10 * goal`, where engine `goal = +1` when ball Y exceeds `kGoalThresholdYUu = 5124.25 + 91.25 = 5215.5` uu (Orange net) and `-1` below `-5215.5` (Blue net). Equivalent to reference: Orange net -> Blue +10, Orange -10; Blue net -> Blue -10, Orange +10. Note reference checks `> 5213.f` / `< -5213.f`, so the sign convention matches but the boundary constants differ slightly. |
| 2 | `kBallVelocityToGoal`, `kBoth`, weight `0.08` | `kRewardBallVelocityToGoal`, Blue+Orange, `kRewardTeamOrient`, axis Y, sign `+1`, scale `2300`, weight `0.08` | Blue `= 0.08 * (ball.vel.y / 2300)`, Orange `= -0.08 * (ball.vel.y / 2300)`. Reference `v_to_orange = ball.vel.y / 2300; r0 += 0.08*v; r1 -= 0.08*v`. |
| 3 | `kTouchEvent`, `kBoth`, weight `2.0`, `modifier_mask=Aerial|Direction`, `params={250,1400,1.2,0.4,0.5,2300,0.15,0}` | `kRewardTouchEvent`, Blue+Orange, `kRewardTeamOrient|kRewardTouchAerial`, lowered weight `1.0`, base `params[6]=0.15`, height threshold `250`, scale `1400`, cap `1.2`, direction scale `2300`, modifier weight `2.0` | If `Touched[p]==0`: `0`. Else base `r=0.15`. Let `z` be the touch snapshot max ball height (`touch_max_ball_z[p]`, in uu), `py`/`vy` the touch snapshot ball Y/velocity Y at that max-height touch. If `z > 250`: `h=min((z-250)/1400, 1.2)`, `dir=max(0, oriented(vy,p)/2300)`, `r += 2.0*(0.4+h)*(0.5+dir)`. This is the reference `touch_ball_weight .15 + aerial_touch_weight 2 * (0.4+h_norm)*(0.5+dir_bonus)` with `atk_sign=+1` Blue, `-1` Orange. |
| 4 | `kTouchEvent`, `kBoth`, weight `1.5`, `modifier_mask=Aerial|Backboard`, `params={250,1400,1.2,0.5,-3200,200,0,0}` | `kRewardTouchEvent`, Blue+Orange, `kRewardTeamOrient|kRewardTouchBackboard`, lowered weight `1.0`, base `params[6]=0.0`, height threshold `250`, scale `1400`, cap `1.2`, backboard position threshold `-3200`, backboard velocity threshold `200`, modifier weight `1.5` | If `Touched[p]==0`: `0`. Else base `0`; if `z > 250`: `h=min((z-250)/1400,1.2)`; if `oriented(py,p) < -3200` and `oriented(vy,p) > 200`: `r += 1.5*(0.5+h)`. The `Aerial|Backboard` host mask is lowered by `lower_touch_backboard` to the backboard flag (it enables the height check; only one device Touched/touch-backboard term is emitted). |
| 5 | `kBoostPickup`, `kBoth`, weight `0.15`, `params[0]=100`, no conditions | `kRewardBoostPickup`, Blue+Orange, pickup scale `100`, weight `0.15` | For each seat independently: `delta = car.boost - prev_boost[p]`; if `delta > 0`: `+0.15 * (delta / 100)`, else `0`. Reference: `if boost > prev: r += 0.15 * ((boost - prev)/100)`. |
| 6 | `kBoostBurnPenalty`, `kBoth`, weight `-0.015`, `modifier_mask=BoostBurn`, `params[0]=2200` | `kRewardBoostBurnPenalty`, Blue+Orange, burn distance threshold `2200`, burn axis Y (`1.0`), weight `-0.015` | Indicator `1` if `car.boost < prev_boost[p]` and `abs(car.pos.y - ball.pos.y) > 2200`; contribution `-0.015` when true, else `0`. (The device raw value is `1.0` and the negative host weight supplies the `-0.015`.) |
| 7 | `kZonePosition`, `kBoth`, weight `0.004`, `modifier_mask=OwnHalf|GoalSide`, `params[0]=800` | `kRewardZonePosition`, Blue+Orange, `kRewardTeamOrient`, weight `0.004`, ball axis Y comparator `< -800`, relative axis Y comparator `< 0` | Blue: indicator `ball.pos.y < -800 && car0.pos.y < ball.pos.y`; Orange: indicator `ball.pos.y > 800 && car1.pos.y > ball.pos.y` (via orientation of ball and relative car-minus-ball positions). Contribution `+0.004` when true, else `0`. |
| 8 | `kSlowBallWhiff`, `kBoth`, weight `-0.35`, `modifier_mask=FlipWhiff`, `params={450,220,350,900,0,0,0,0}` | `kRewardSlowBallWhiff`, Blue+Orange, `kRewardSlowWhiffFullSpeed`, weight `-0.35`, speed threshold `450`, height `220`, other-distance `350`, actor-distance `900` | Indicator `1` if all hold: 3D ball speed `sqrt(vx^2+vy^2+vz^2) < 450`; `ball.pos.z < 220`; `car.is_flipping && !prev_flip[p] && Touched[p]==0`; opponent distance to ball `< 350`; actor distance to ball `< 900`. Contribution `-0.35` when true, else `0`. Reference checks the same conditions with squared distances (`d1 < 350^2`, `d0 < 900^2` for Blue and swapped distances for Orange). |

Notes on the Nexto reward configuration:

* Reference structure is: goal weight 10, ball velocity to goal 0.08, touch
  base weight 0.15 (applied on any touch), aerial touch weight 2.0 with
  height min 250 and scale 1400/cap 1.2, backboard clear weight 1.5 with
  position `< -3200 * atk_sign` and velocity `> 200 * atk_sign`, boost pickup
  weight 0.15, boost burn penalty `-0.015` with Y-distance `> 2200`, zone
  reward `0.004` for own-half goal-side positioning, slow-ball whiff penalty
  `-0.35` with speed `<450`, height `<220`, actor/other distances 900/350.
  The engine's 8 terms reproduce this sum: term 3 supplies the universal
  `0.15` base plus aerial modifier; term 4 supplies the backboard modifier
  (its own base is zero); term 6's negative weight supplies the burn penalty;
  term 8's negative weight supplies the whiff penalty.
* The engine evaluates touch rewards from accumulated sub-tick event state
  (`StepAccum::touch_max_ball_z`, `touch_ball_pos`, `touch_ball_vel`) when a
  touched player bit is set and `kRewardTouchSnapshot` is clear, whereas the
  reference `eval_touch` reads `ball.pos.z` / `ball.vel.y` at its reward
  evaluation point. For single-tick evaluation at identical ball state and
  formulas match; for multi-tick RL steps the engine intentionally uses the
  first/max-height touch snapshot in that decision step so aerial/backboard
  terms reflect the touch moment. This is a semantic difference in when
  multi-tick events are sampled, not a formula mismatch. The public
  `touch_snapshot` modifier bit (`kRewardModTouchSnapshot = 1 << 19`) lets a
  custom touch term opt into current-snapshot evaluation instead; the Nexto
  profile's touch terms do not set it, so Nexto uses the accumulated event
  semantics above.
* Reference `eval_touch` increments `t_tt`/`t_th`/`t_at` counters and uses
  `blue_touched`/`orange_touched` from `CarState.ballHitInfo.tickCountWhenHit`
  changes; the harness accumulates `touch_count`, `bump_count`, `demo_count`,
  `pickup_amount`, and max-height touch pose in `StepAccum` per decision step
  (`record_touch` updates the pose only on the first touch or a new max
  height). Reference old `done` combines goal, `steps_since_touch >= 225`,
  and `ep_steps >= max_steps`; the harness splits goal termination from
  timeout truncation while keeping defaults `max_steps_since_touch=225`,
  `max_episode_steps=900`, `ticks=8`.
* Tests: `tests/test_rl_reward.cpp` (`test_nexto_reference_parity`) checks the
  device evaluator against a reference Nexto implementation; observed
  `348 checks, 0 failures, parity max abs error 9.537e-07`.
  `tests/test_rl_reward_lower.cpp`
  (`test_nexto_reward_lowering_and_parity`) checks the lowered profile and
  all generic term vocabulary; observed `11050 checks, 0 failures`.
  `tests/test_rl_host_env.cpp` exercises randomized host-reference episodes.

## 4. Reset defaults and reference scenario weights

Reference `RewardConfig` defaults (`nexto_vec_env.cpp:90-102`):
`prob_aerial = 0.25`, `prob_backboard = 0.20`, `prob_slow_ball = 0.15`; the
reference `reset_env` branches on `r` in order:

```
r < prob_aerial                                             -> aerial scenario
r < prob_aerial + prob_backboard                            -> backboard scenario
r < prob_aerial + prob_backboard + prob_slow_ball           -> slow-ball scenario
r < prob_aerial + prob_backboard + prob_slow_ball + 0.15    -> corner/awkward scenario
else                                                        -> kickoff
```

Thus the implicit default mixture is kickoff `0.25`, aerial `0.25`, backboard
`0.20`, slow ball `0.15`, corner `0.15` (sums to 1.0). The harness's
`make_default_reset_spec()` (`src/rl_reward_lower.cpp:816-838`) and
`make_device_reset_params()` weights are exactly:

| Reset kind (host `ResetKind` / device `ResetScenarioKind`) | Default weight | Exposed host params in default profile |
| --- | --- | --- |
| `kickoff` / `Kickoff` | `0.25` | none (device kickoff reset) |
| `aerial` / `AerialLift` | `0.25` | `params[0]=0.4` mode/wall probability, `params[1]=3750` wall X |
| `backboard` / `BackboardAttack` | `0.20` | `params[0]=3600` ball Y max |
| `slow_ball` / `SlowBall` | `0.15` | `params[0]=320` ball velocity Y max |
| `corner` / `AwkwardCorner` | `0.15` | `params[0]=0.65` mode probability, `params[1]=0.5` sign probability in `make_default_reset_spec()` (the separate `make_curriculum_reset_example()` uses `params[1]=0.35`) |

`reset_profile="none"` produces an empty `ResetSpec`; `reset_arena` with no
active weight falls back to `env::reset_1v1_kickoff`. Device scenario kind is
locked by `ResetConfig`; `DeviceResetParams` only supplies mutable weights and
sampling parameter ranges. `TrainStepper`/`RLTrainEnv` expose
`reset_weights()` and `set_reset_weights(kickoff_weight=None, weights=None)`
for live updates of the *sampling weights only* without graph recapture
(kickoff weight applies to Kickoff-kind slots, `weights[i]` to non-kickoff
slot `i`); the ranges, probabilities, and scenario kinds remain
construction-time values, and `HostRlEnv` has no live setter.

The device reset module now implements six kinds: the five default-profile
kinds above plus `RoofBall` (`ResetScenarioKind::RoofBall`,
`reset_roof_ball` / `reset_roof_ball_cars`), corresponding to the reference
non-corner roof/midfield branch (the reference comment at
`nexto_vec_env.cpp:285-286` describes the corner branch as "Corner & awkward
roof-ball recovery scenario"; the harness separates roof-ball recovery into its
own scenario kind). The default profile does not include it in
the weighted default mixture (weight 0 in the full device template), but a
custom `ResetSpec` can include `ResetKind::kRoofBall` (`"roof_ball"`); lowering
accepts it with all-zero params and uses `reset_roof_ball_defaults()`
(reference non-corner roof ranges; default weight 0 until assigned by the
scenario's `weight`).

Host reset params beyond the legacy leading indices are now supported as
optional point overrides: zero leaves the kind's reference range unchanged; a
nonzero finite value within the documented generator bounds replaces that
single device `ResetRange` with `{v, v}`. The complete index/bounds table and
`kResetParam*` constants are in `include/rsc/rl_reward_lower.h`; Aerial uses
`params[2..15]`, Backboard `params[1..12]`, SlowBall `params[1..10]`, Corner
`params[2..15]`, while Kickoff and RoofBall accept only zero params. Out-of-
bounds or unlisted nonzero values fail lowering; optional probabilities other
than the legacy leading ones are not exposed, and Aerial `car_speed` plus
Corner `car_offset_y`/`car_speed` remain unmapped.

The reference `reset_env` also resets per-episode trackers (previous boost,
flip flags, previous actions, touch tick counters, steps counter) and
`ep_steps = 0`. The harness resets `RlHistory`, `steps_since_touch`,
`episode_steps`, and per-arena events on done/auto-reset (and on explicit
reset/`set_state`), with `initialize_history_from_state` seeding previous
boost/pose from the reset state. `tests/test_rl_reset.cpp` validates all five
scenarios, determinism, zero-weight fallback, mutable weight frequencies,
history context reset, dirty-arena clearing, parameter validation/sanitizing;
observed `rl_reset passed`.

## 5. QuestionMark subset profile conformance

Reference `NextoVecEnv::get_qm_tables()` (`nexto_vec_env.cpp:406-...`) returns
full QuestionMark manifest tables: `players` `[N, 8, 56]`, `state`
`[N, 8, 29]`, `ball` `[N, 13]`, `pads` `[N, 34, 3]`, and `game` `[N, 7]`,
with pads in `QM_PAD_LOCS` order (`QM_PAD_LOCS[23]` is `(-940, 3308, 70)`,
matching the physical layout, unlike Nexto `BOOST_LOCS[27]`'s `3310`).
The harness's new C++ host builder `make_questionmark_obs_spec(tick_skip = 8)`
in `include/rsc/rl_qm_profile.h` / `src/rl_qm_profile.cpp` emits **compact
exact-column subsets** for one arena (batch axis omitted, padded player/state
rows zero) rather than the full 56/29/13/3-column tables:

| Output | Harness layout | Reference columns kept | Columns intentionally omitted (reason) |
| --- | --- | --- | --- |
| `players` | `EntityToken [8, 26]` | `{0..10, 14..23, 25, 27..30}` | `11..13` Euler pitch/yaw/roll (no orientation-angle property), `24` alive-respawn timer with -1 bias (no conditional bias), `26` composite air_state 0..4, `31..32` flip torque Y/X, `33..38` hitbox size/offset (car config absent), `39..46` lastControls, `47..54` held previous action lag 0 (previous-action fields require per-player scope and cannot feed a shared token), `55` clamped `max(0, 1.25 - air_time_since_jump)` residual |
| `state` | `EntityToken [8, 17]` | `{0..5, 7..14, 26..28}` | `6` `time_spent_boosting > 0 && boost > 0` logical AND, `15..17` flip torque xyz, `18..25` lastControls values/booleans |
| `ball` | `ScalarFlat [10]` | `{0..9}` | `10..12` ball Euler angles (ball snapshot has no orientation) |
| `pads` | `EntityToken [34, 2]` | columns `{1, 2}` = active, big-pad flag in QuestionMark pad order | column `0` seconds-until-respawn `0 while active` (no active-dependent cooldown transform/conditional) |
| `game` | `ScalarFlat [7]` | `{0..6}` | none (filled from constants/game context; column 1 is `episode_steps * tick_skip / 120`, phase 3, remaining time 300, final four zeros constants) |

The big-pad flag is an exact float-affine map of `kPadSize`
(`1.1363636 * size - 0.13636363`: `1.0 -> 1`, `0.12 -> 0`). `tick_skip`
defaults to `8` and can be passed to the overload. All five outputs lower
through the normal `ObsSpec`/`LoweredObs` path (including the canonical
34-pad token-row grouping into a `PadTokenSection` with stride 2).
`tests/test_rl_qm_profile.cpp` checks structure, metadata, a handcrafted
snapshot, and randomized snapshots; observed `failures=0` in the fresh CPU
gate. This is a C++ host API/test target only at present, not a
`TrainStepper` `obs_profile` choice or `python/rl_schema.py` profile builder.

## 6. Known differences and follow-ups (summary)

| Topic | Verified current behavior | Status |
| --- | --- | --- |
| `kv` pad token 27 Y coordinate | Engine emits physical `3308`; reference `BOOST_LOCS[27]` constant is `3310` (2 uu difference); mapping selects the same physical pad. | Known reference constant mismatch; not hidden by the mapping tests. |
| Goal threshold constant | Engine `kGoalThresholdYUu = 5124.25 + 91.25 = 5215.5` uu; reference checks `ball.pos.y > 5213` / `< -5213`. Sign mapping matches. | Known boundary constant difference. |
| Touch reward sampling in multi-tick steps | Engine uses `StepAccum` first/max-height touch pose per decision step by default; reference evaluates current ball pose at its reward hook. Public `touch_snapshot` (`1<<19`) opts a custom touch term into current-snapshot evaluation; Nexto does not set it. | Intentional engine event-accumulation semantics; verify formula parity at identical snapshot state. |
| Terminal observation history | `terminal_obs` history (`episode_steps`, `prev_action`) reflects pre-finalize RL state and lags the terminal step; `raw_flat` unaffected. | Current limitation documented in `rl_binding.h` and tested by `verify_rl_colab.py`. |
| Reset `roof_ball` | Host `ResetKind::kRoofBall` lowers to `ResetScenarioKind::RoofBall` with all-zero params and reference non-corner roof ranges; default profile weight is 0, custom `ResetSpec` can weight it. | Implemented; not in the default weighted mixture. |
| Reward conditions outside `kBoostPickup` | Conditions lower only on `kBoostPickup`, at most one active non-`Always`: `BallAboveHeight`, `BallBelowHeight`, `BallSpeedAbove`, `BallSpeedBelow`, `CarIsFlipping`, `TouchedBall`, `NoTouch` (with optional `invert_condition` polarity flip). `CarAirborne` and `CarOnGround` are rejected even on pickup; more than one active condition on pickup and any non-`Always` condition on another term fail lowering. | Partial support; remaining kinds/terms not implemented. |
| Multi-lag action history | Descriptors and evaluator support lags up to 4; live history store writes only lag 0 and zeroes lags 1..3. | Not accumulated end to end. |
| `set_state(mask=...)` | Physics respects mask; RL history is reinitialized for every env because the init-history launcher has no mask variant. | Current limitation; verified by script checks. |
| Discrete action indices | int32 or int64 `[N, 2]` both accepted (separate staging buffers and per-`(ticks, dtype)` graphs). GPU decode clamps nothing and emits zero controls for an invalid row or null table; host `step_discrete` returns an error. | Supported dtypes; invalid-row parity caveat remains. |
| Parameter live updates | `TrainStepper`/`RLTrainEnv` expose `reward_weights()` / `set_reward_weights(weights)` and `reset_weights()` / `set_reset_weights(kickoff_weight=None, weights=None)`: validated async H2D copies into the persistent PODs without recapture. Reward term params/thresholds/axes, reset ranges/probabilities/kinds, and obs/action specs are construction-time only; `HostRlEnv` has no live setters. | Weights live-updatable; other params not yet. |
| Main obs performance path | Active binding (`TrainStepper::launch_sequence`, reset/set_state refresh, terminal obs) calls `launch_rl_obs_opt` / `launch_rl_obs_terminal_opt` in `cuda/rl_obs_kernel_opt.cu`, which is compiled by `setup.py`; four per-family kernels read partial SoA/raw state. Generic full-snapshot `rl_obs_kernel` remains in `cuda/rl_kernel.cu` as the reference/host-sim path. | Optimized kernels wired; host evaluator parity (`test_rl_obs_soa`, 1508-check generic host-sim) passes; **no GPU validation yet**. |

All host test results quoted here were observed on Windows CPU from a fresh
private out-of-tree Ninja build (`tools/run_rl_cpu_gate.ps1`, 19/19 CTest
entries excluding `carcar`) and from `tools/check_rl_cuda_compile.py
--host-sim` (`rl kernel host simulation: 1508 checks, 0 failures`, `5/5
compile passes succeeded`) and `--obs-opt-host-sim` (`rl obs opt host
simulation: 5353 checks, 0 failures, 2 profiles, 137 terminal rows, 69 goal
terminals`, `3/3 compile passes succeeded`). The private gate run was repeated
after the RoofBall/live-weight updates. No GPU build, benchmark, verifier,
sanitizer, or `ptxas -v` result is asserted in this document.
