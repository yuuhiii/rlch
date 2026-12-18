#pragma once

#include <cstdint>

#include "rsc/ball_contacts.h"
#include "rsc/broadphase_view.h"
#include "rsc/car_hitbox.h"
#include "rsc/hd.h"
#include "rsc/vec3.h"

namespace rsc::world {

constexpr float kCarWorldFriction = 0.3f;
constexpr float kCarWorldRestitution = 0.3f;
constexpr int32_t kMaxCarContacts = 8;

struct CarContact {
  Vec3 normal;
  Vec3 point;
  float depth = 0.f;
};

struct CarContacts {
  CarContact pts[kMaxCarContacts];
  int32_t count = 0;
  int32_t overflow = 0;
};

RSC_HD inline float car_breaking_threshold(const car::Config& cfg) {
  const car::BoxDims d = car::box_dims(cfg);
  const Vec3 half = d.core + Vec3{d.margin, d.margin, d.margin};
  const Vec3 offset = cfg.hitbox_offset * kUuToBt;
  const Vec3 local_min = offset - half;
  const Vec3 local_max = offset + half;
  const Vec3 local_half = (local_max - local_min) * 0.5f;
  const Vec3 local_center = (local_max + local_min) * 0.5f;
  const Vec3 lo = local_center - local_half;
  const Vec3 hi = local_center + local_half;
  const float radius = length(hi - lo) * 0.5f;
  const float disc = radius + length((lo + hi) * 0.5f);
  return disc * ball::kContactBreakingDefault;
}

RSC_HD inline bool plane_contact(const car::State& s, const car::Config& cfg,
                                 int32_t plane, float threshold,
                                 CarContact& out) {
  const car::BoxDims d = car::box_dims(cfg);
  const Vec3 half = d.core + Vec3{d.margin, d.margin, d.margin};
  const Vec3 center = s.pos + car::apply(s.basis, cfg.hitbox_offset * kUuToBt);
  const Vec3 n = plane_normal(plane);
  const Vec3 p = plane_point(plane);
  const Vec3 dir = car::apply_transposed(s.basis, -n);
  const Vec3 vertex = {dir.x >= 0.f ? half.x : -half.x,
                       dir.y >= 0.f ? half.y : -half.y,
                       dir.z >= 0.f ? half.z : -half.z};
  const Vec3 in_plane = car::apply(s.basis, vertex) + (center - p);
  const float distance = dot(n, in_plane);
  if (!(distance < threshold)) return false;
  const Vec3 on_plane = (in_plane - n * distance) + p;
  out.normal = n;
  out.point = on_plane + n * distance;
  out.depth = distance;
  return true;
}

RSC_HD inline void gather_car_planes(const car::State& s,
                                     const car::Config& cfg,
                                     const BroadphaseView& bp,
                                     CarContacts& list) {
  list.count = 0;
  list.overflow = 0;
  Vec3 lo;
  Vec3 hi;
  car::aabb(s, cfg, lo, hi);
  const Vec3 pad = {ball::kContactBreakingDefault,
                    ball::kContactBreakingDefault,
                    ball::kContactBreakingDefault};
  uint8_t pairs[kMaxPairs];
  const int32_t num_pairs = find_pairs(bp, lo - pad, hi + pad, pairs);
  const float threshold = car_breaking_threshold(cfg);
  for (int32_t slot = 0; slot < num_pairs; ++slot) {
    const int32_t index = pairs[solver_slot(bp, num_pairs, slot)];
    if (index < bp.num_meshes) continue;
    CarContact contact;
    if (!plane_contact(s, cfg, index - bp.num_meshes, threshold, contact)) {
      continue;
    }
    if (list.count == kMaxCarContacts) {
      ++list.overflow;
      continue;
    }
    list.pts[list.count++] = contact;
  }
}

}  // namespace rsc::world
