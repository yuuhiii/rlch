#pragma once

#include <cstdint>

#include "rsc/arena_view.h"
#include "rsc/hd.h"
#include "rsc/units.h"
#include "rsc/vec3.h"

namespace rsc::ball {

constexpr float kRadius = 91.25f * kUuToBt;
constexpr float kSphereAabbPad = 0.08f;
constexpr float kContactBreakingDefault = 0.02f;
constexpr int32_t kManifoldSize = 4;
constexpr int32_t kMaxContacts = 16;
constexpr float kSimdEpsilon = 1.192092896e-07f;
constexpr float kEdgeDistanceThreshold = 0.1f;

RSC_HD inline float breaking_threshold() {
  const float bounding_radius =
      static_cast<float>(static_cast<double>(kRadius) + 0.08);
  return bounding_radius * kContactBreakingDefault;
}

struct ContactPoint {
  Vec3 local_a;
  Vec3 world_a;
  Vec3 world_b;
  Vec3 normal;
  float dist = 0.f;
};

struct Manifold {
  ContactPoint pts[kManifoldSize];
  int32_t count = 0;
};

struct ListPoint {
  Vec3 world_a;
  Vec3 normal;
  float dist = 0.f;
};

struct ContactList {
  ListPoint pts[kMaxContacts];
  int32_t count = 0;
  int32_t overflow = 0;
};

RSC_HD inline Vec3 sphere_support(Vec3 dir) {
  Vec3 n = dir;
  if (length2(n) < kSimdEpsilon * kSimdEpsilon) n = {-1.f, -1.f, -1.f};
  n = normalized(n);
  return n * kRadius;
}

RSC_HD inline float triangle_area_metric(const Manifold& m,
                                         const ContactPoint& pt, int32_t skip) {
  const Vec3* c[4] = {&m.pts[0].local_a, &m.pts[1].local_a, &m.pts[2].local_a,
                      &m.pts[3].local_a};
  const Vec3 p = pt.local_a;
  if (skip == 0) return length2(cross(p - *c[1], *c[3] - *c[2]));
  if (skip == 1) return length2(cross(p - *c[0], *c[3] - *c[2]));
  if (skip == 2) return length2(cross(p - *c[0], *c[3] - *c[1]));
  return length2(cross(p - *c[0], *c[2] - *c[1]));
}

RSC_HD inline int32_t sort_cached_points(const Manifold& m,
                                         const ContactPoint& pt) {
  int32_t deepest = -1;
  float max_pen = pt.dist;
  for (int32_t i = 0; i < 4; ++i) {
    if (m.pts[i].dist < max_pen) {
      deepest = i;
      max_pen = m.pts[i].dist;
    }
  }
  float res[4] = {0.f, 0.f, 0.f, 0.f};
  for (int32_t i = 0; i < 4; ++i) {
    if (deepest != i) res[i] = triangle_area_metric(m, pt, i);
  }
  int32_t best = -1;
  float best_val = -1e30f;
  for (int32_t i = 0; i < 4; ++i) {
    const float v = res[i] < 0.f ? -res[i] : res[i];
    if (v > best_val) {
      best = i;
      best_val = v;
    }
  }
  return best;
}

RSC_HD inline int32_t add_point(Manifold& m, const ContactPoint& pt) {
  int32_t index = m.count;
  if (index == kManifoldSize) {
    index = sort_cached_points(m, pt);
    if (index < 0) index = 0;
  } else {
    ++m.count;
  }
  m.pts[index] = pt;
  return index;
}

RSC_HD inline ContactPoint make_point(Vec3 ball_pos, Vec3 normal, Vec3 point_b,
                                      float depth) {
  ContactPoint cp;
  cp.world_a = point_b + normal * depth;
  cp.world_b = point_b;
  cp.local_a = cp.world_a - ball_pos;
  cp.normal = normal;
  cp.dist = depth;
  return cp;
}

}  // namespace rsc::ball
