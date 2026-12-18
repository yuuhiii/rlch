#pragma once

#include <cfloat>
#include <cmath>
#include <cstdint>

#include "rsc/hd.h"
#include "rsc/vec3.h"

namespace rsc {

constexpr float kSatMinAxisLength2 = 1e-12f;
constexpr int32_t kSatAxisCount = 13;

struct SatResult {
  bool overlap = true;
  bool separated = false;
  int32_t axis_index = 0;
  float min_depth = FLT_MAX;
  Vec3 axis;
};

RSC_HD inline void sat_test_axis(Vec3 axis, const Vec3 *q, Vec3 half,
                                 Vec3 to_box, int32_t index, bool normalize,
                                 float max_gap, SatResult &res) {
  if (!res.overlap)
    return;
  const float len2 = length2(axis);
  if (len2 < kSatMinAxisLength2)
    return;
  if (normalize)
    axis = axis * (1.f / std::sqrt(len2));
  if (dot(axis, to_box) < 0.f)
    axis = -axis;
  const float r = half.x * std::fabs(axis.x) + half.y * std::fabs(axis.y) +
                  half.z * std::fabs(axis.z);
  const float d0 = dot(q[0], axis);
  const float d1 = dot(q[1], axis);
  const float d2 = dot(q[2], axis);
  const float t_min = std::fmin(std::fmin(d0, d1), d2);
  const float t_max = std::fmax(std::fmax(d0, d1), d2);
  const float gap = std::fmax(t_min - r, -r - t_max);
  if (gap > max_gap) {
    res.overlap = false;
    return;
  }
  if (gap > 0.f) {
    res.separated = true;
    return;
  }
  const float depth = std::fmin(r - t_min, t_max + r);
  if (depth < res.min_depth) {
    res.min_depth = depth;
    res.axis = axis;
    res.axis_index = index;
  }
}

RSC_HD inline SatResult sat_box_triangle(Vec3 half, const Vec3 q[3],
                                         float max_gap = 0.f) {
  SatResult res;
  const Vec3 e[3] = {q[1] - q[0], q[2] - q[1], q[0] - q[2]};
  const Vec3 center = (q[0] + q[1] + q[2]) / 3.f;
  const Vec3 to_box = -center;
  sat_test_axis(cross(e[0], e[1]), q, half, to_box, 0, true, max_gap, res);
  if (!res.overlap)
    return res;
  const Vec3 unit[3] = {{1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {0.f, 0.f, 1.f}};
  for (int32_t i = 0; i < 3; ++i) {
    sat_test_axis(unit[i], q, half, to_box, 1 + i, false, max_gap, res);
    if (!res.overlap)
      return res;
  }
  for (int32_t i = 0; i < 3; ++i) {
    for (int32_t j = 0; j < 3; ++j) {
      sat_test_axis(cross(e[j], unit[i]), q, half, to_box, 4 + 3 * i + j, true,
                    max_gap, res);
      if (!res.overlap)
        return res;
    }
  }
  return res;
}

} // namespace rsc
