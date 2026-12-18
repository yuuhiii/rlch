#pragma once

#include "rsc/car_state.h"

namespace rsc::car {

RSC_HD inline float abs_dot_row(Vec3 half, const Mat3& m, int row) {
  return half.x * abs_f(at(m, row, 0)) + half.y * abs_f(at(m, row, 1)) +
         half.z * abs_f(at(m, row, 2));
}

RSC_HD inline void aabb(const State& s, const Config& cfg, Vec3& lo,
                        Vec3& hi) {
  const BoxDims d = box_dims(cfg);
  const Vec3 half = d.core + Vec3{d.margin, d.margin, d.margin};
  const Vec3 offset = cfg.hitbox_offset * kUuToBt;
  const Vec3 local_min = offset - half;
  const Vec3 local_max = offset + half;
  const Vec3 local_half = (local_max - local_min) * 0.5f;
  const Vec3 local_center = (local_max + local_min) * 0.5f;
  const Vec3 center = apply(s.basis, local_center) + s.pos;
  const Vec3 extent = {abs_dot_row(local_half, s.basis, 0),
                       abs_dot_row(local_half, s.basis, 1),
                       abs_dot_row(local_half, s.basis, 2)};
  lo = center - extent;
  hi = center + extent;
}

}  // namespace rsc::car
