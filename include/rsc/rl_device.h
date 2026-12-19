#pragma once

#include <cstdint>

#include "rsc/boost_pads.h"
#include "rsc/hd.h"
#include "rsc/rl_obs.h"
#include "rsc/rl_reward.h"
#include "rsc/rl_soa.h"
#include "rsc/rl_step.h"

namespace rsc::env::rl {

using StepAccum = ::rsc::rl::StepAccum;

}

namespace rsc::rl {

RSC_HD inline constexpr Vec3 device_pad_pos_big_uu(int32_t index) {
  switch (index) {
    case 0:
      return {-3584.f, 0.f, 73.f};
    case 1:
      return {3584.f, 0.f, 73.f};
    case 2:
      return {-3072.f, 4096.f, 73.f};
    case 3:
      return {3072.f, 4096.f, 73.f};
    case 4:
      return {-3072.f, -4096.f, 73.f};
    case 5:
      return {3072.f, -4096.f, 73.f};
    default:
      return {0.f, 0.f, 0.f};
  }
}

RSC_HD inline constexpr Vec3 device_pad_pos_small_a_uu(int32_t index) {
  switch (index) {
    case 6:
      return {0.f, -4240.f, 70.f};
    case 7:
      return {-1792.f, -4184.f, 70.f};
    case 8:
      return {1792.f, -4184.f, 70.f};
    case 9:
      return {-940.f, -3308.f, 70.f};
    case 10:
      return {940.f, -3308.f, 70.f};
    case 11:
      return {0.f, -2816.f, 70.f};
    case 12:
      return {-3584.f, -2484.f, 70.f};
    case 13:
      return {3584.f, -2484.f, 70.f};
    case 14:
      return {-1788.f, -2300.f, 70.f};
    case 15:
      return {1788.f, -2300.f, 70.f};
    case 16:
      return {-2048.f, -1036.f, 70.f};
    case 17:
      return {0.f, -1024.f, 70.f};
    case 18:
      return {2048.f, -1036.f, 70.f};
    default:
      return {0.f, 0.f, 0.f};
  }
}

RSC_HD inline constexpr Vec3 device_pad_pos_small_b_uu(int32_t index) {
  switch (index) {
    case 19:
      return {-1024.f, 0.f, 70.f};
    case 20:
      return {1024.f, 0.f, 70.f};
    case 21:
      return {-2048.f, 1036.f, 70.f};
    case 22:
      return {0.f, 1024.f, 70.f};
    case 23:
      return {2048.f, 1036.f, 70.f};
    case 24:
      return {-1788.f, 2300.f, 70.f};
    case 25:
      return {1788.f, 2300.f, 70.f};
    case 26:
      return {-3584.f, 2484.f, 70.f};
    case 27:
      return {3584.f, 2484.f, 70.f};
    case 28:
      return {0.f, 2816.f, 70.f};
    case 29:
      return {-940.f, 3308.f, 70.f};
    case 30:
      return {940.f, 3308.f, 70.f};
    case 31:
      return {-1792.f, 4184.f, 70.f};
    case 32:
      return {1792.f, 4184.f, 70.f};
    case 33:
      return {0.f, 4240.f, 70.f};
    default:
      return {0.f, 0.f, 0.f};
  }
}

RSC_HD inline constexpr Vec3 device_pad_pos_uu(int32_t index) {
  if (index < pads::kNumBig) return device_pad_pos_big_uu(index);
  if (index < 19) return device_pad_pos_small_a_uu(index);
  return device_pad_pos_small_b_uu(index);
}

RSC_HD inline uint32_t obs_car_flags_soa_device(
    const env::Arena1v1SoaView& view, int32_t car) {
  uint32_t flags = 0u;
  if (view.car_is_on_ground(car)) flags |= obs::kCarFlagOnGround;
  if (view.car_is_demoed(car)) flags |= obs::kCarFlagDemoed;
  if (view.car_has_jumped(car)) flags |= obs::kCarFlagHasJumped;
  if (view.car_has_double_jumped(car)) {
    flags |= obs::kCarFlagHasDoubleJumped;
  }
  if (view.car_has_flipped(car)) flags |= obs::kCarFlagHasFlipped;
  if (view.car_is_flipping(car)) flags |= obs::kCarFlagIsFlipping;
  if (view.car_is_jumping(car)) flags |= obs::kCarFlagIsJumping;
  if (view.car_is_supersonic(car)) flags |= obs::kCarFlagIsSupersonic;
  if (view.car_is_boosting(car)) flags |= obs::kCarFlagIsBoosting;
  if (view.car_world_contact(car)) flags |= obs::kCarFlagWorldContact;
  return flags;
}

RSC_HD inline void fill_obs_car_soa_device(obs::ObsCar& out,
                                           const env::Arena1v1SoaView& view,
                                           int32_t car) {
  out.pos = view.car_pos(car) * kBtToUu;
  out.vel = view.car_vel(car) * kBtToUu;
  out.ang_vel = view.car_ang_vel(car);
  out.basis = view.car_basis(car);
  out.boost = view.car_boost(car);
  out.flags = obs_car_flags_soa_device(view, car);
  out.flip_rel_torque = view.car_flip_rel_torque(car);
  out.jump_time = view.car_jump_time(car);
  out.flip_time = view.car_flip_time(car);
  out.air_time = view.car_air_time(car);
  out.air_time_since_jump = view.car_air_time_since_jump(car);
  out.boosting_time = view.car_boosting_time(car);
  out.time_since_boosted = view.car_time_since_boosted(car);
  out.supersonic_time = view.car_supersonic_time(car);
  out.handbrake_val = view.car_handbrake_val(car);
  out.demo_respawn_timer = view.car_demo_respawn_timer(car);
}

RSC_HD inline void fill_obs_pad_device(obs::ObsPad& pad, int32_t index,
                                       float cooldown) {
  pad.pos = device_pad_pos_uu(index);
  pad.size = pads::is_big(index) ? 1.0f : 0.12f;
  pad.cooldown = cooldown;
  uint32_t flags = 0u;
  if (cooldown == 0.f) flags |= obs::kPadFlagActive;
  if (pads::is_big(index)) flags |= obs::kPadFlagBig;
  pad.flags = flags;
}

RSC_HD inline void fill_obs_prev_actions_device(obs::ObsSnapshot& out,
                                                const env::RlStateSoa* state,
                                                int32_t arena) {
  if (state == nullptr || state->words == nullptr || arena < 0 ||
      arena >= state->capacity) {
    return;
  }
  const env::RlStateSoaView view = env::rl_state_view(*state, arena);
  for (int32_t p = 0; p < obs::kObsCars; ++p) {
    for (int32_t lag = 0; lag < obs::kObsMaxActionLags; ++lag) {
      for (int32_t c = 0; c < obs::kObsActionComponents; ++c) {
        out.prev_actions[p][lag][c] = view.prev_action(p, lag, c);
      }
    }
  }
}

RSC_HD inline void fill_obs_snapshot_soa_device(
    const env::Arena1v1Soa& soa, const env::RlStateSoa* state, int32_t arena,
    int32_t episode_steps, int32_t total_steps, obs::ObsSnapshot& out) {
  out = obs::ObsSnapshot{};
  const env::Arena1v1SoaView view = env::arena1v1_view(soa, arena);
  out.ball.pos = view.ball_pos() * kBtToUu;
  out.ball.vel = view.ball_vel() * kBtToUu;
  out.ball.ang_vel = view.ball_ang_vel();
  for (int32_t k = 0; k < obs::kObsCars; ++k) {
    fill_obs_car_soa_device(out.cars[k], view, k);
  }
  for (int32_t i = 0; i < obs::kObsPads; ++i) {
    fill_obs_pad_device(out.pads[i], i, view.pad_cooldown(i));
  }
  fill_obs_prev_actions_device(out, state, arena);
  out.episode_steps = episode_steps;
  out.total_steps = total_steps;
  if (state != nullptr && state->words != nullptr && arena >= 0 &&
      arena < state->capacity) {
    out.steps_since_touch =
        env::rl_state_view(*state, arena).steps_since_touch();
  }
}

RSC_HD inline uint32_t obs_car_flags_raw_device(const car::State& state) {
  uint32_t flags = 0u;
  if (state.is_on_ground) flags |= obs::kCarFlagOnGround;
  if (state.is_demoed) flags |= obs::kCarFlagDemoed;
  if (state.has_jumped) flags |= obs::kCarFlagHasJumped;
  if (state.has_double_jumped()) flags |= obs::kCarFlagHasDoubleJumped;
  if (state.has_flipped) flags |= obs::kCarFlagHasFlipped;
  if (state.is_flipping) flags |= obs::kCarFlagIsFlipping;
  if (state.is_jumping) flags |= obs::kCarFlagIsJumping;
  if (state.is_supersonic) flags |= obs::kCarFlagIsSupersonic;
  if (state.is_boosting()) flags |= obs::kCarFlagIsBoosting;
  if (state.world_contact) flags |= obs::kCarFlagWorldContact;
  return flags;
}

RSC_HD inline void fill_obs_car_raw_device(obs::ObsCar& out,
                                           const car::State& state) {
  out.pos = state.pos * kBtToUu;
  out.vel = state.vel * kBtToUu;
  out.ang_vel = state.ang_vel;
  out.basis = state.basis;
  out.boost = state.boost;
  out.flags = obs_car_flags_raw_device(state);
  out.flip_rel_torque = state.flip_rel_torque;
  out.jump_time = state.jump_time;
  out.flip_time = state.flip_time;
  out.air_time = state.air_time;
  out.air_time_since_jump = state.air_time_since_jump;
  out.boosting_time = state.boosting_time;
  out.time_since_boosted = state.time_since_boosted;
  out.supersonic_time = state.supersonic_time;
  out.handbrake_val = state.handbrake_val;
  out.demo_respawn_timer = state.demo_respawn_timer;
}

RSC_HD inline void fill_obs_snapshot_device(
    const env::Arena1v1& a, const env::RlStateSoa* state, int32_t arena,
    int32_t episode_steps, int32_t total_steps, obs::ObsSnapshot& out) {
  out = obs::ObsSnapshot{};
  out.ball.pos = a.ball.pos * kBtToUu;
  out.ball.vel = a.ball.vel * kBtToUu;
  out.ball.ang_vel = a.ball.ang_vel;
  for (int32_t k = 0; k < obs::kObsCars; ++k) {
    fill_obs_car_raw_device(out.cars[k], a.cars[k]);
  }
  for (int32_t i = 0; i < obs::kObsPads; ++i) {
    fill_obs_pad_device(out.pads[i], i, a.pads.cooldown[i]);
  }
  fill_obs_prev_actions_device(out, state, arena);
  out.episode_steps = episode_steps;
  out.total_steps = total_steps;
  if (state != nullptr && state->words != nullptr && arena >= 0 &&
      arena < state->capacity) {
    out.steps_since_touch =
        env::rl_state_view(*state, arena).steps_since_touch();
  }
}

RSC_HD inline bool state_soa_valid_device(const env::RlStateSoa* state,
                                          int32_t arena) {
  return state != nullptr && state->words != nullptr && arena >= 0 &&
         arena < state->capacity;
}

RSC_HD inline reward::RlHistory zero_reward_history_device(
    int32_t episode_steps, int32_t steps_since_touch) {
  reward::RlHistory history{};
  reward::rl_zero_history(history);
  history.episode_steps =
      static_cast<uint32_t>(episode_steps > 0 ? episode_steps : 0);
  history.steps_since_touch =
      static_cast<uint32_t>(steps_since_touch > 0 ? steps_since_touch : 0);
  return history;
}

RSC_HD inline reward::RlHistory load_reward_history_state_soa_device(
    const env::RlStateSoa* state, int32_t arena, int32_t episode_steps,
    int32_t steps_since_touch) {
  reward::RlHistory history =
      zero_reward_history_device(episode_steps, steps_since_touch);
  if (!state_soa_valid_device(state, arena)) return history;
  const env::RlStateSoaView view = env::rl_state_view(*state, arena);
  for (int32_t player = 0; player < 2; ++player) {
    history.prev_boost[player] = view.prev_boost(player);
    history.prev_flip[player] = view.prev_flip(player) ? 1u : 0u;
    for (int32_t c = 0; c < 8; ++c) {
      history.prev_actions[player][c] = view.prev_action(player, 0, c);
    }
    for (int32_t axis = 0; axis < 3; ++axis) {
      history.prev_car_pos[player][axis] = view.general_history(player, axis);
      history.prev_car_vel[player][axis] =
          view.general_history(player, 3 + axis);
    }
  }
  for (int32_t axis = 0; axis < 3; ++axis) {
    history.prev_ball_pos[axis] = view.general_history(0, 6 + axis);
    history.prev_ball_vel[axis] = view.general_history(0, 9 + axis);
  }
  return history;
}

RSC_HD inline reward::RlHistory load_reward_history_soa(
    const env::RlStateSoa& state, int32_t arena, int32_t episode_steps,
    int32_t steps_since_touch) {
  return load_reward_history_state_soa_device(&state, arena, episode_steps,
                                              steps_since_touch);
}

RSC_HD inline void store_reward_history_soa(env::RlStateSoa& state,
                                            int32_t arena,
                                            const reward::RlHistory& history) {
  if (!state_soa_valid_device(&state, arena)) return;
  env::RlStateSoaView view = env::rl_state_view(state, arena);
  for (int32_t player = 0; player < 2; ++player) {
    view.set_prev_boost(player, history.prev_boost[player]);
    view.set_prev_flip(player, history.prev_flip[player] != 0u);
    for (int32_t lag = 0; lag < 4; ++lag) {
      for (int32_t c = 0; c < 8; ++c) {
        const float value = lag == 0 ? history.prev_actions[player][c] : 0.0f;
        view.set_prev_action(player, lag, c, value);
      }
    }
    for (int32_t axis = 0; axis < 3; ++axis) {
      view.set_general_history(player, axis,
                               history.prev_car_pos[player][axis]);
      view.set_general_history(player, 3 + axis,
                               history.prev_car_vel[player][axis]);
      view.set_general_history(player, 6 + axis, history.prev_ball_pos[axis]);
      view.set_general_history(player, 9 + axis, history.prev_ball_vel[axis]);
    }
    for (int32_t k = 12; k < 16; ++k) {
      view.set_general_history(player, k, 0.0f);
    }
  }
  view.set_steps_since_touch(static_cast<int32_t>(history.steps_since_touch));
  view.set_episode_steps(static_cast<int32_t>(history.episode_steps));
}

RSC_HD inline void initialize_history_from_snapshot_soa(
    env::RlStateSoa& state, int32_t arena,
    const reward::RewardSnapshot& snapshot) {
  reward::RlHistory history{};
  reward::initialize_reward_history(history, snapshot);
  store_reward_history_soa(state, arena, history);
}

RSC_HD inline void fill_reward_ball_soa_device(const env::Arena1v1SoaView& view,
                                               reward::RlBallObs& ball) {
  const Vec3 pos = view.ball_pos() * kBtToUu;
  const Vec3 vel = view.ball_vel() * kBtToUu;
  ball.pos[0] = pos.x;
  ball.pos[1] = pos.y;
  ball.pos[2] = pos.z;
  ball.vel[0] = vel.x;
  ball.vel[1] = vel.y;
  ball.vel[2] = vel.z;
}

RSC_HD inline void fill_reward_cars_soa_device(const env::Arena1v1SoaView& view,
                                               reward::RlCarObs cars[2]) {
  for (int32_t k = 0; k < 2; ++k) {
    const Vec3 pos = view.car_pos(k) * kBtToUu;
    const Vec3 vel = view.car_vel(k) * kBtToUu;
    cars[k].pos[0] = pos.x;
    cars[k].pos[1] = pos.y;
    cars[k].pos[2] = pos.z;
    cars[k].vel[0] = vel.x;
    cars[k].vel[1] = vel.y;
    cars[k].vel[2] = vel.z;
    cars[k].boost = view.car_boost(k);
    cars[k].is_flipping = view.car_is_flipping(k) ? 1u : 0u;
  }
}

RSC_HD inline void initialize_history_from_state_soa(
    env::RlStateSoa& state, int32_t arena, const env::Arena1v1Soa& arena_state,
    int32_t arena_idx) {
  reward::RewardSnapshot snapshot{};
  if (arena_state.words != nullptr && arena_idx >= 0 &&
      arena_idx < arena_state.capacity) {
    const env::Arena1v1SoaView view =
        env::arena1v1_view(arena_state, arena_idx);
    fill_reward_ball_soa_device(view, snapshot.ball);
    fill_reward_cars_soa_device(view, snapshot.cars);
  }
  initialize_history_from_snapshot_soa(state, arena, snapshot);
}

RSC_HD inline void fill_reward_snapshot_soa_device(
    const env::Arena1v1Soa& soa, const StepAccum* acc,
    const env::RlStateSoa* state, int32_t arena, int32_t episode_steps,
    int32_t steps_since_touch, reward::RewardSnapshot& out) {
  out = reward::RewardSnapshot{};
  const env::Arena1v1SoaView view = env::arena1v1_view(soa, arena);
  fill_reward_ball_soa_device(view, out.ball);
  fill_reward_cars_soa_device(view, out.cars);
  const StepAccum zero_acc{};
  const StepAccum& a = acc != nullptr ? *acc : zero_acc;
  out.events.goal = static_cast<float>(a.goal != 0 ? a.goal : view.goal());
  uint32_t touch_mask = 0u;
  for (int32_t k = 0; k < 2; ++k) {
    const uint32_t touch =
        a.touch_count[k] > 0 ? static_cast<uint32_t>(a.touch_count[k]) : 0u;
    const uint32_t bump =
        a.bump_count[k] > 0 ? static_cast<uint32_t>(a.bump_count[k]) : 0u;
    const uint32_t demo =
        a.demo_count[k] > 0 ? static_cast<uint32_t>(a.demo_count[k]) : 0u;
    const int32_t pickup_i = view.pickup(k);
    const uint32_t pickup = pickup_i > 0 ? static_cast<uint32_t>(pickup_i) : 0u;
    out.events.touch[k] = touch;
    out.events.bump[k] = bump;
    out.events.demo[k] = demo;
    out.events.pickup[k] = pickup;
    out.events.touch_max_ball_z[k] = a.touch_max_ball_z[k];
    out.events.touch_ball_pos[k][0] = a.touch_ball_pos[k].x;
    out.events.touch_ball_pos[k][1] = a.touch_ball_pos[k].y;
    out.events.touch_ball_pos[k][2] = a.touch_ball_pos[k].z;
    out.events.touch_ball_vel[k][0] = a.touch_ball_vel[k].x;
    out.events.touch_ball_vel[k][1] = a.touch_ball_vel[k].y;
    out.events.touch_ball_vel[k][2] = a.touch_ball_vel[k].z;
    if (touch > 0u) touch_mask |= 1u << k;
    out.events.bump_count += bump;
    out.events.demo_count += demo;
    out.events.pickup_amount +=
        a.pickup_amount[k] > 0.0f ? a.pickup_amount[k] : 0.0f;
  }
  out.events.touch_state_mask = touch_mask;
  out.events.goal_tick =
      a.goal_tick >= 0 ? static_cast<uint32_t>(a.goal_tick) : 0u;
  out.history = load_reward_history_state_soa_device(
      state, arena, episode_steps, steps_since_touch);
}

}  // namespace rsc::rl
