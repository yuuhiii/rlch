#include "rsc/rl_qm_profile.h"

#include <utility>
#include <vector>

#include "rsc/boost_pads.h"

namespace rsc::rl {
namespace {

using S = ObsSource;
using P = ObsProperty;

constexpr float kQmPadBigScale = 1.1363636f;
constexpr float kQmPadBigBias = -0.13636363f;

constexpr float kQmPadLocations[kNumBoostPads][3] = {
    {0.0f, -4240.0f, 70.0f},     {-1792.0f, -4184.0f, 70.0f},
    {1792.0f, -4184.0f, 70.0f},  {-940.0f, -3308.0f, 70.0f},
    {940.0f, -3308.0f, 70.0f},   {0.0f, -2816.0f, 70.0f},
    {-3584.0f, -2484.0f, 70.0f}, {3584.0f, -2484.0f, 70.0f},
    {-1788.0f, -2300.0f, 70.0f}, {1788.0f, -2300.0f, 70.0f},
    {-2048.0f, -1036.0f, 70.0f}, {0.0f, -1024.0f, 70.0f},
    {2048.0f, -1036.0f, 70.0f},  {-1024.0f, 0.0f, 70.0f},
    {1024.0f, 0.0f, 70.0f},      {-2048.0f, 1036.0f, 70.0f},
    {0.0f, 1024.0f, 70.0f},      {2048.0f, 1036.0f, 70.0f},
    {-1788.0f, 2300.0f, 70.0f},  {1788.0f, 2300.0f, 70.0f},
    {-3584.0f, 2484.0f, 70.0f},  {3584.0f, 2484.0f, 70.0f},
    {0.0f, 2816.0f, 70.0f},      {-940.0f, 3308.0f, 70.0f},
    {940.0f, 3308.0f, 70.0f},    {-1792.0f, 4184.0f, 70.0f},
    {1792.0f, 4184.0f, 70.0f},   {0.0f, 4240.0f, 70.0f},
    {-3584.0f, 0.0f, 73.0f},     {3584.0f, 0.0f, 73.0f},
    {-3072.0f, 4096.0f, 73.0f},  {3072.0f, 4096.0f, 73.0f},
    {-3072.0f, -4096.0f, 73.0f}, {3072.0f, -4096.0f, 73.0f}};

ObsField zero_field() noexcept {
  return make_obs_field(S::kStaticConstant, P::kZero);
}

ObsField one_field(float scale = 1.0f, float bias = 0.0f) noexcept {
  return make_obs_field(S::kStaticConstant, P::kOne, 0, scale, bias);
}

ObsField car_field(int32_t slot, P property) noexcept {
  return make_obs_field(S::kCarSlot, property, slot);
}

std::vector<ObsField> player_fields(int32_t slot, bool orange) {
  std::vector<ObsField> fields;
  fields.reserve(kQmPlayersSubsetWidth);
  fields.push_back(one_field());
  fields.push_back(orange ? one_field() : zero_field());
  const P spatial[] = {P::kPosX,          P::kPosY,       P::kPosZ,
                       P::kVelX,          P::kVelY,       P::kVelZ,
                       P::kAngVelX,       P::kAngVelY,    P::kAngVelZ,
                       P::kBasisForwardX, P::kBasisForwardY,
                       P::kBasisForwardZ, P::kBasisRightX,
                       P::kBasisRightY,   P::kBasisRightZ,
                       P::kBasisUpX,      P::kBasisUpY,   P::kBasisUpZ};
  for (P property : spatial) fields.push_back(car_field(slot, property));
  fields.push_back(car_field(slot, P::kBoost));
  fields.push_back(car_field(slot, P::kIsSupersonic));
  fields.push_back(car_field(slot, P::kHasJumped));
  fields.push_back(car_field(slot, P::kHasDoubleJumped));
  fields.push_back(car_field(slot, P::kHasFlipped));
  fields.push_back(car_field(slot, P::kFlipTime));
  return fields;
}

std::vector<ObsField> state_fields(int32_t slot) {
  std::vector<ObsField> fields;
  fields.reserve(kQmStateSubsetWidth);
  fields.push_back(one_field());
  const P flags[] = {P::kHasJumped, P::kHasDoubleJumped, P::kHasFlipped,
                     P::kIsJumping, P::kIsFlipping,     P::kOnGround};
  for (P property : flags) fields.push_back(car_field(slot, property));
  const P timers[] = {P::kJumpTime,    P::kAirTime,  P::kAirTimeSinceJump,
                      P::kFlipTime,    P::kTimeSpentBoosting,
                      P::kHandbrake,   P::kBoost};
  for (P property : timers) fields.push_back(car_field(slot, property));
  fields.push_back(car_field(slot, P::kDemoed));
  fields.push_back(car_field(slot, P::kRespawnTimer));
  fields.push_back(car_field(slot, P::kOnGround));
  return fields;
}

EntityTokenSection players_section() {
  EntityTokenSection section;
  section.output_id = 0;
  section.token_count = kMaxPaddedCarSlots;
  section.features_per_token = kQmPlayersSubsetWidth;
  section.scope = PlayerScope::kShared;
  section.frame = ObsFrame::kWorld;
  section.tokens.reserve(kMaxPaddedCarSlots);
  section.tokens.push_back(
      EntityTokenRow{TokenEntity::kCarSlot, 0, player_fields(0, false)});
  section.tokens.push_back(
      EntityTokenRow{TokenEntity::kCarSlot, 1, player_fields(1, true)});
  const std::vector<ObsField> zeros(kQmPlayersSubsetWidth, zero_field());
  for (int32_t slot = 2; slot < kMaxPaddedCarSlots; ++slot) {
    section.tokens.push_back(
        EntityTokenRow{TokenEntity::kCarSlot, slot, zeros});
  }
  return section;
}

EntityTokenSection state_section() {
  EntityTokenSection section;
  section.output_id = 1;
  section.token_count = kMaxPaddedCarSlots;
  section.features_per_token = kQmStateSubsetWidth;
  section.scope = PlayerScope::kShared;
  section.frame = ObsFrame::kWorld;
  section.tokens.reserve(kMaxPaddedCarSlots);
  section.tokens.push_back(
      EntityTokenRow{TokenEntity::kCarSlot, 0, state_fields(0)});
  section.tokens.push_back(
      EntityTokenRow{TokenEntity::kCarSlot, 1, state_fields(1)});
  const std::vector<ObsField> zeros(kQmStateSubsetWidth, zero_field());
  for (int32_t slot = 2; slot < kMaxPaddedCarSlots; ++slot) {
    section.tokens.push_back(
        EntityTokenRow{TokenEntity::kCarSlot, slot, zeros});
  }
  return section;
}

ScalarBlockSection ball_section() {
  ScalarBlockSection section;
  section.output_id = 2;
  section.scope = PlayerScope::kShared;
  section.frame = ObsFrame::kWorld;
  section.fields.reserve(kQmBallSubsetWidth);
  section.fields.push_back(one_field());
  const P props[] = {P::kBallPosX,    P::kBallPosY,    P::kBallPosZ,
                     P::kBallVelX,    P::kBallVelY,    P::kBallVelZ,
                     P::kBallAngVelX, P::kBallAngVelY, P::kBallAngVelZ};
  for (P property : props) {
    section.fields.push_back(make_obs_field(S::kBall, property));
  }
  return section;
}

EntityTokenSection pads_section() {
  const std::array<int32_t, kNumBoostPads> order = questionmark_pad_order();
  EntityTokenSection section;
  section.output_id = 3;
  section.token_count = kNumBoostPads;
  section.features_per_token = kQmPadsSubsetWidth;
  section.scope = PlayerScope::kShared;
  section.frame = ObsFrame::kWorld;
  section.tokens.reserve(kNumBoostPads);
  for (int32_t k = 0; k < kNumBoostPads; ++k) {
    const int32_t physical = order[static_cast<size_t>(k)];
    const ObsField active =
        make_obs_field(S::kBoostPad, P::kPadActive, physical);
    const ObsField big = make_obs_field(
        S::kBoostPad, P::kPadSize, physical, kQmPadBigScale, kQmPadBigBias);
    section.tokens.push_back(EntityTokenRow{
        TokenEntity::kBoostPad, physical, std::vector<ObsField>{active, big}});
  }
  return section;
}

ScalarBlockSection game_section(float episode_scale) {
  ScalarBlockSection section;
  section.output_id = 4;
  section.scope = PlayerScope::kShared;
  section.frame = ObsFrame::kWorld;
  section.fields.reserve(kQmGameSubsetWidth);
  section.fields.push_back(one_field(3.0f));
  section.fields.push_back(
      make_obs_field(S::kEventContext, P::kEpisodeStep, 0, episode_scale));
  section.fields.push_back(one_field(300.0f));
  for (int32_t k = 3; k < kQmGameSubsetWidth; ++k) {
    section.fields.push_back(zero_field());
  }
  return section;
}

}

std::array<int32_t, kNumBoostPads> questionmark_pad_order() noexcept {
  const pads::PadLayout layout = pads::make_pad_layout();
  std::array<int32_t, kNumBoostPads> order{};
  for (int32_t k = 0; k < kNumBoostPads; ++k) {
    float best_d = 1e30f;
    int32_t best_j = 0;
    for (int32_t j = 0; j < kNumBoostPads; ++j) {
      const float dx = layout.pos_uu[static_cast<size_t>(j)].x -
                       kQmPadLocations[k][0];
      const float dy = layout.pos_uu[static_cast<size_t>(j)].y -
                       kQmPadLocations[k][1];
      const float d = dx * dx + dy * dy;
      if (d < best_d) {
        best_d = d;
        best_j = j;
      }
    }
    order[static_cast<size_t>(k)] = best_j;
  }
  return order;
}

ObsSpec make_questionmark_obs_spec() {
  return make_questionmark_obs_spec(kQmTickSkip);
}

ObsSpec make_questionmark_obs_spec(int32_t tick_skip) {
  ObsSpec spec;
  spec.outputs.push_back(make_output_spec(
      "players", OutputLayout::kEntityToken,
      make_output_dimension({kMaxPaddedCarSlots, kQmPlayersSubsetWidth})));
  spec.outputs.push_back(make_output_spec(
      "state", OutputLayout::kEntityToken,
      make_output_dimension({kMaxPaddedCarSlots, kQmStateSubsetWidth})));
  spec.outputs.push_back(make_output_spec(
      "ball", OutputLayout::kScalarFlat,
      make_output_dimension({kQmBallSubsetWidth})));
  spec.outputs.push_back(make_output_spec(
      "pads", OutputLayout::kEntityToken,
      make_output_dimension({kNumBoostPads, kQmPadsSubsetWidth})));
  spec.outputs.push_back(make_output_spec(
      "game", OutputLayout::kScalarFlat,
      make_output_dimension({kQmGameSubsetWidth})));
  spec.sections.emplace_back(players_section());
  spec.sections.emplace_back(state_section());
  spec.sections.emplace_back(ball_section());
  spec.sections.emplace_back(pads_section());
  spec.sections.emplace_back(
      game_section(static_cast<float>(tick_skip) / 120.0f));
  return spec;
}

}
