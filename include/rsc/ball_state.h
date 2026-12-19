#pragma once

#include "rsc/hd.h"
#include "rsc/units.h"
#include "rsc/vec3.h"

namespace rsc::ball {

struct BallState {
  Vec3 pos;
  Vec3 vel;
  Vec3 ang_vel;
};

RSC_HD inline BallState from_uu(Vec3 pos, Vec3 vel, Vec3 ang_vel) {
  return {pos * kUuToBt, vel * kUuToBt, ang_vel};
}

RSC_HD inline void to_uu(const BallState &s, Vec3 &pos, Vec3 &vel,
                         Vec3 &ang_vel) {
  pos = s.pos * kBtToUu;
  vel = s.vel * kBtToUu;
  ang_vel = s.ang_vel;
}

} // namespace rsc::ball
