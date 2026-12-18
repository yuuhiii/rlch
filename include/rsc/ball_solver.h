#pragma once

#include "rsc/ball_contacts.h"
#include "rsc/hd.h"
#include "rsc/vec3.h"

namespace rsc::ball {

constexpr float kMass = 180.f / 6.f;
constexpr float kDt = 1.f / 120.f;
constexpr float kErp2 = 0.8f;
constexpr float kRestitutionThreshold = 0.2f;
constexpr float kBallFriction = 0.35f;
constexpr float kBallRestitution = 0.6f;
constexpr float kArenaFriction = 0.6f;
constexpr float kArenaRestitution = 0.3f;
constexpr float kFriction =
    kBallFriction < kArenaFriction ? kBallFriction : kArenaFriction;
constexpr float kRestitution =
    kBallRestitution > kArenaRestitution ? kBallRestitution : kArenaRestitution;
constexpr float kSplitTurnErp = 0.1f;
constexpr int32_t kIterations = 10;
constexpr float kUpperLimit = 1e10f;

RSC_HD inline Vec3 plane_space_p(Vec3 n) {
  constexpr float kSqrt12 = 0.7071067811865475244008443621048490f;
  if (std::fabs(n.z) > kSqrt12) {
    const float a = n.y * n.y + n.z * n.z;
    const float k = 1.f / std::sqrt(a);
    return {0.f, -n.z * k, n.y * k};
  }
  const float a = n.x * n.x + n.y * n.y;
  const float k = 1.f / std::sqrt(a);
  return {-n.y * k, n.x * k, 0.f};
}

}  // namespace rsc::ball
