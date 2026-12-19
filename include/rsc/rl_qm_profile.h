#pragma once

#include <array>
#include <cstdint>

#include "rsc/rl_spec.h"

namespace rsc::rl {

inline constexpr int32_t kQmTickSkip = 8;
inline constexpr int32_t kQmPlayersFullWidth = 56;
inline constexpr int32_t kQmStateFullWidth = 29;
inline constexpr int32_t kQmBallFullWidth = 13;
inline constexpr int32_t kQmPadsFullWidth = 3;
inline constexpr int32_t kQmGameFullWidth = 7;

inline constexpr int32_t kQmPlayersSubsetWidth = 26;
inline constexpr int32_t kQmStateSubsetWidth = 17;
inline constexpr int32_t kQmBallSubsetWidth = 10;
inline constexpr int32_t kQmPadsSubsetWidth = 2;
inline constexpr int32_t kQmGameSubsetWidth = 7;

inline constexpr std::array<int32_t, kQmPlayersSubsetWidth>
    kQmPlayersColumns = {0,  1,  2,  3,  4,  5,  6,  7,  8,
                         9,  10, 14, 15, 16, 17, 18, 19, 20,
                         21, 22, 23, 25, 27, 28, 29, 30};

inline constexpr std::array<int32_t, kQmStateSubsetWidth> kQmStateColumns = {
    0,  1,  2,  3,  4,  5,  7,  8,  9,  10, 11, 12, 13, 14, 26, 27, 28};

inline constexpr std::array<int32_t, kQmBallSubsetWidth> kQmBallColumns = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

inline constexpr std::array<int32_t, kQmPadsSubsetWidth> kQmPadsColumns = {
    1, 2};

inline constexpr std::array<int32_t, kQmGameSubsetWidth> kQmGameColumns = {
    0, 1, 2, 3, 4, 5, 6};

/*
 * Shared QuestionMark profile, with one arena per env and the batch axis
 * omitted. Outputs are compact exact subsets: subset feature j maps to
 * QuestionMark column kQm*Columns[j]. Padding player/state rows are zero.
 *
 * players: EntityToken [8, 26], columns 0..10, 14..23, 25, 27..30.
 * Missing columns:
 *   11..13  Euler pitch, yaw, roll; no orientation-angle property.
 *   24      demo_respawn_timer with -1 when alive; no conditional bias.
 *   26      air_state 0..4; no composite air-state property.
 *   31..32  flip_rel_torque.y, flip_rel_torque.x; torque is not exposed.
 *   33..38  hitbox size/offset; car config is absent from the snapshot.
 *   39..46  lastControls; no control property is exposed.
 *   47..54  held previous action (lag 0); previous-action fields require
 *           per-player scope and cannot feed a shared token output.
 *   55      max(0, 1.25 - air_time_since_jump); affine fields cannot clamp.
 *
 * state: EntityToken [8, 17], columns 0..5, 7..14, 26..28.
 * Missing columns:
 *   6       (time_spent_boosting > 0 && boost > 0); no logical AND field.
 *   15..17  flip_rel_torque xyz; torque is not exposed.
 *   18..25  lastControls values and booleans; controls and lastControls
 *           handbrake are absent (kHandbrake is handbrake_val, column 13).
 *
 * ball: ScalarFlat [10], columns 0..9. Columns 10..12 (ball Euler angles)
 * are missing because the ball snapshot has no orientation.
 *
 * pads: EntityToken [34, 2], columns 1 (active) and 2 (big flag), in the
 * QuestionMark pad order. The big flag is an exact float-affine map of
 * kPadSize (1 -> 1, 0.12 -> 0). Lowering canonicalizes the 34 boost-pad
 * token rows into one PadTokenSection of stride 2. Column 0 (seconds until
 * respawn, 0 while active) is missing: only raw cooldown, active and size
 * are exposed, with no active-dependent cooldown transform or conditional.
 *
 * game: ScalarFlat [7], all columns. Phase 3, remaining time 300 and the
 * final four zeros are constants. Column 1 is episode_steps * tick_skip /
 * 120, so make_questionmark_obs_spec() assumes tick_skip 8; the overload
 * selects another tick_skip because the snapshot stores only episode_steps.
 */
ObsSpec make_questionmark_obs_spec();
ObsSpec make_questionmark_obs_spec(int32_t tick_skip);
std::array<int32_t, kNumBoostPads> questionmark_pad_order() noexcept;

}
