#pragma once

#include "rsc/vec3.h"

namespace rsc::ball {

struct BallState {
  Vec3 pos;
  Vec3 vel;
  Vec3 ang_vel;
};

} // namespace rsc::ball
