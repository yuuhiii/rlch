#pragma once

#include <algorithm>
#include <cstdint>

#include "rsc/car_mesh.h"
#include "rsc/env_types.h"
#include "rsc/units.h"

namespace rsc::env {

constexpr float kInteriorEps = 2e-4f;
constexpr float kInteriorSlack = 1e-3f;

namespace interior_detail {

struct Region {
  float lo[3];
  float hi[3];
};

inline float volume(const Region &r) {
  return (r.hi[0] - r.lo[0]) * (r.hi[1] - r.lo[1]) * (r.hi[2] - r.lo[2]);
}

inline bool overlaps(const Region &r, const float tlo[3], const float thi[3],
                     float margin) {
  for (int32_t a = 0; a < 3; ++a) {
    if (tlo[a] > r.hi[a] + margin || thi[a] < r.lo[a] - margin)
      return false;
  }
  return true;
}

inline bool shrink_to_avoid(Region &r, const float tlo[3], const float thi[3],
                            const float center[3], float margin) {
  Region best = r;
  float best_volume = -1.f;
  for (int32_t a = 0; a < 3; ++a) {
    if (tlo[a] - margin > center[a]) {
      Region cut = r;
      cut.hi[a] = tlo[a] - margin;
      if (volume(cut) > best_volume) {
        best_volume = volume(cut);
        best = cut;
      }
    }
    if (thi[a] + margin < center[a]) {
      Region cut = r;
      cut.lo[a] = thi[a] + margin;
      if (volume(cut) > best_volume) {
        best_volume = volume(cut);
        best = cut;
      }
    }
  }
  if (best_volume < 0.f)
    return false;
  r = best;
  return true;
}

} // namespace interior_detail

inline InteriorBox compute_interior_box(const Tri *tris, int32_t count,
                                        bool skip_flat) {
  using interior_detail::Region;
  const float margin = 2.f * kInteriorEps + kInteriorSlack;
  const float center[3] = {0.f, 0.f, 600.f * kUuToBt};
  Region r = {{-80.f, -100.f, 0.f}, {80.f, 100.f, 40.f}};
  for (int32_t i = 0; i < count; ++i) {
    const Tri &t = tris[i];
    if (skip_flat && world::is_flat_plane_tri(t))
      continue;
    const Vec3 lo = vmin(vmin(t.a, t.b), t.c);
    const Vec3 hi = vmax(vmax(t.a, t.b), t.c);
    const float tlo[3] = {lo.x, lo.y, lo.z};
    const float thi[3] = {hi.x, hi.y, hi.z};
    if (!interior_detail::overlaps(r, tlo, thi, margin))
      continue;
    if (!interior_detail::shrink_to_avoid(r, tlo, thi, center, margin))
      return InteriorBox{};
  }
  InteriorBox box;
  box.lo = {r.lo[0], r.lo[1], r.lo[2]};
  box.hi = {r.hi[0], r.hi[1], r.hi[2]};
  return box;
}

inline void fill_interior_boxes(Shared &shared, const Tri *tris,
                                int32_t count) {
  shared.car_free = compute_interior_box(tris, count, true);
  shared.ball_free = compute_interior_box(tris, count, false);
}

} // namespace rsc::env
