#pragma once

#include "rsc/arena_view.h"
#include "rsc/broadphase_view.h"
#include "rsc/qbvh.h"
#include "rsc/vec3.h"

namespace rsc::car {

struct RayHit {
  float fraction = 1.f;
  Vec3 point;
  Vec3 normal;
};

RSC_HD inline bool ray_triangle(const Tri& t, Vec3 from, Vec3 to, float limit,
                                float& fraction, Vec3& normal) {
  const Vec3 n = cross(t.b - t.a, t.c - t.a);
  const float d = dot(t.a, n);
  const float da = dot(n, from) - d;
  const float db = dot(n, to) - d;
  if (da * db >= 0.f) return false;
  const float frac = da / (da - db);
  if (!(frac < limit)) return false;
  const float tolerance = length2(n) * -0.0001f;
  const Vec3 p = from + (to - from) * frac;
  const Vec3 v0 = t.a - p, v1 = t.b - p, v2 = t.c - p;
  if (dot(cross(v0, v1), n) < tolerance) return false;
  if (dot(cross(v1, v2), n) < tolerance) return false;
  if (dot(cross(v2, v0), n) < tolerance) return false;
  fraction = frac;
  normal = normalized(da > 0.f ? n : -n);
  return true;
}

RSC_HD inline bool ray_plane(int32_t plane, Vec3 from, Vec3 to, float limit,
                             float& fraction, Vec3& normal) {
  const Vec3 n = plane_normal(plane);
  const Vec3 p = plane_point(plane);
  const float da = dot(n, from - p);
  const float db = dot(n, to - p);
  if (da * db >= 0.f) return false;
  const float frac = da / (da - db);
  if (!(frac < limit)) return false;
  fraction = frac;
  normal = da > 0.f ? n : -n;
  return true;
}

RSC_HD inline bool flat_floor_contains(const FlatFloor& f, Vec3 lo, Vec3 hi) {
  return f.valid && lo.x >= f.lo.x && lo.y >= f.lo.y && lo.z >= f.lo.z &&
         hi.x <= f.hi.x && hi.y <= f.hi.y && hi.z <= f.hi.z;
}

RSC_HD inline bool ray_arena(const ArenaView& arena, Vec3 from, Vec3 to,
                             RayHit& hit) {
  const Vec3 lo = vmin(from, to);
  const Vec3 hi = vmax(from, to);
  if (flat_floor_contains(arena.flat, lo, hi)) {
    float f;
    Vec3 n;
    if (!ray_plane(0, from, to, 1.f, f, n)) return false;
    hit.fraction = f;
    hit.normal = n;
    hit.point = from + (to - from) * f;
    return true;
  }
  bool found = false;
  hit.fraction = 1.f;
  for (int32_t m = 0; m < arena.num_meshes; ++m) {
    const MeshQuant& q = arena.meshes[m];
    if (hi.x < q.lo.x || lo.x > q.hi.x || hi.y < q.lo.y || lo.y > q.hi.y ||
        hi.z < q.lo.z || lo.z > q.hi.z) {
      continue;
    }
    walk_mesh_leaves(
        arena.meshes[m], arena.subtrees, arena.leaves, lo, hi,
        [&](int32_t tri) {
          float f;
          Vec3 n;
          if (ray_triangle(arena.tris[tri], from, to, hit.fraction, f, n)) {
            hit.fraction = f;
            hit.normal = n;
            found = true;
          }
        });
  }
  for (int32_t p = 0; p < kNumPlanes; ++p) {
    float f;
    Vec3 n;
    if (ray_plane(p, from, to, hit.fraction, f, n)) {
      hit.fraction = f;
      hit.normal = n;
      found = true;
    }
  }
  if (found) hit.point = from + (to - from) * hit.fraction;
  return found;
}

}  // namespace rsc::car
