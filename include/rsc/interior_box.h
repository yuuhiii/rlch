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

inline bool overlaps_except(const Region &r, const float tlo[3],
                            const float thi[3], float margin, int32_t skip) {
  for (int32_t a = 0; a < 3; ++a) {
    if (a == skip)
      continue;
    if (tlo[a] > r.hi[a] + margin || thi[a] < r.lo[a] - margin)
      return false;
  }
  return true;
}

inline void tri_bounds(const Tri &t, float tlo[3], float thi[3]) {
  const Vec3 lo = vmin(vmin(t.a, t.b), t.c);
  const Vec3 hi = vmax(vmax(t.a, t.b), t.c);
  tlo[0] = lo.x;
  tlo[1] = lo.y;
  tlo[2] = lo.z;
  thi[0] = hi.x;
  thi[1] = hi.y;
  thi[2] = hi.z;
}

inline void expand_face(Region &r, const Region &limit, const Tri *tris,
                        int32_t count, bool skip_flat, float margin,
                        int32_t axis, bool upper) {
  float bound = upper ? limit.hi[axis] : limit.lo[axis];
  for (int32_t i = 0; i < count; ++i) {
    if (skip_flat && world::is_flat_plane_tri(tris[i]))
      continue;
    float tlo[3];
    float thi[3];
    tri_bounds(tris[i], tlo, thi);
    if (!overlaps_except(r, tlo, thi, margin, axis))
      continue;
    if (upper && tlo[axis] - margin >= r.hi[axis])
      bound = std::min(bound, tlo[axis] - margin);
    if (!upper && thi[axis] + margin <= r.lo[axis])
      bound = std::max(bound, thi[axis] + margin);
  }
  (upper ? r.hi[axis] : r.lo[axis]) = bound;
}

} // namespace interior_detail

inline InteriorBox compute_interior_box(const Tri *tris, int32_t count,
                                        bool skip_flat, float z_lo,
                                        float center_z) {
  using interior_detail::Region;
  const float margin = 2.f * kInteriorEps + kInteriorSlack;
  const float center[3] = {0.f, 0.f, center_z};
  const Region limit = {{-80.f, -100.f, z_lo}, {80.f, 100.f, 40.f}};
  Region r = limit;
  for (int32_t i = 0; i < count; ++i) {
    if (skip_flat && world::is_flat_plane_tri(tris[i]))
      continue;
    float tlo[3];
    float thi[3];
    interior_detail::tri_bounds(tris[i], tlo, thi);
    if (!interior_detail::overlaps(r, tlo, thi, margin))
      continue;
    if (!interior_detail::shrink_to_avoid(r, tlo, thi, center, margin))
      return InteriorBox{};
  }
  for (int32_t pass = 0; pass < 2; ++pass) {
    for (int32_t axis = 0; axis < 3; ++axis) {
      interior_detail::expand_face(r, limit, tris, count, skip_flat, margin,
                                   axis, true);
      interior_detail::expand_face(r, limit, tris, count, skip_flat, margin,
                                   axis, false);
    }
  }
  InteriorBox box;
  box.lo = {r.lo[0], r.lo[1], r.lo[2]};
  box.hi = {r.hi[0], r.hi[1], r.hi[2]};
  return box;
}

inline void fill_interior_boxes(Shared &shared, const Tri *tris,
                                int32_t count) {
  const float center_z = 600.f * kUuToBt;
  shared.car_free = compute_interior_box(tris, count, true, 0.f, center_z);
  shared.ball_free = compute_interior_box(tris, count, false, 0.f, center_z);
  shared.ball_floor = compute_interior_box(tris, count, false, -10.f, -5.f);
}

} // namespace rsc::env
