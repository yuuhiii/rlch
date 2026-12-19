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
  bool is_static = true;
  bool hit_other = false;
  int8_t hit_car = -1;
};

RSC_HD inline bool ray_triangle(const Tri &t, Vec3 from, Vec3 to, float limit,
                                float &fraction, Vec3 &normal) {
  const Vec3 n = cross(t.b - t.a, t.c - t.a);
  const float d = dot(t.a, n);
  const float da = dot(n, from) - d;
  const float db = dot(n, to) - d;
  if (da * db >= 0.f)
    return false;
  const float frac = da / (da - db);
  if (!(frac < limit))
    return false;
  const float tolerance = length2(n) * -0.0001f;
  const Vec3 p = from + (to - from) * frac;
  const Vec3 v0 = t.a - p, v1 = t.b - p, v2 = t.c - p;
  if (dot(cross(v0, v1), n) < tolerance)
    return false;
  if (dot(cross(v1, v2), n) < tolerance)
    return false;
  if (dot(cross(v2, v0), n) < tolerance)
    return false;
  fraction = frac;
  normal = normalized(da > 0.f ? n : -n);
  return true;
}

RSC_HD inline bool ray_plane(int32_t plane, Vec3 from, Vec3 to, float limit,
                             float &fraction, Vec3 &normal) {
  const Vec3 n = plane_normal(plane);
  const Vec3 p = plane_point(plane);
  const float da = dot(n, from - p);
  const float db = dot(n, to - p);
  if (da * db >= 0.f)
    return false;
  const float frac = da / (da - db);
  if (!(frac < limit))
    return false;
  fraction = frac;
  normal = da > 0.f ? n : -n;
  return true;
}

RSC_HD inline bool flat_floor_contains(const FlatFloor &f, Vec3 lo, Vec3 hi) {
  return f.valid && lo.x >= f.lo.x && lo.y >= f.lo.y && lo.z >= f.lo.z &&
         hi.x <= f.hi.x && hi.y <= f.hi.y && hi.z <= f.hi.z;
}

RSC_HD inline int32_t flat_plane_for_ray(const ArenaView &arena, Vec3 lo,
                                         Vec3 hi) {
  if (flat_floor_contains(arena.flat, lo, hi))
    return arena.flat.plane;
#if defined(__CUDACC__)
#pragma unroll
#endif
  for (int32_t i = 0; i < kNumFlatBoxes; ++i) {
    if (flat_floor_contains(arena.flat_boxes[i], lo, hi))
      return arena.flat_boxes[i].plane;
  }
  return -1;
}

RSC_HD inline bool ray_sphere(Vec3 from, Vec3 to, Vec3 center, float radius,
                              float limit, float &fraction, Vec3 &normal) {
  const Vec3 d = to - from;
  const Vec3 m = from - center;
  const float a = dot(d, d);
  if (!(a > 1e-12f))
    return false;
  const float b = dot(m, d);
  const float c = dot(m, m) - radius * radius;
  if (c <= 0.f) {
    fraction = 0.f;
    const float ml2 = dot(m, m);
    normal = ml2 > 1e-12f ? m / std::sqrt(ml2) : Vec3{0.f, 0.f, 1.f};
    return true;
  }
  if (b > 0.f)
    return false;
  const float disc = b * b - a * c;
  if (disc < 0.f)
    return false;
  const float f = (-b - std::sqrt(disc)) / a;
  if (!(f >= 0.f && f < limit))
    return false;
  const Vec3 hit = m + d * f;
  const float hl2 = length2(hit);
  fraction = f;
  normal = hl2 > 1e-12f ? hit / std::sqrt(hl2) : Vec3{0.f, 0.f, 1.f};
  return true;
}

RSC_HD inline bool ray_obb(Vec3 from, Vec3 to, Vec3 center, const Mat3 &basis,
                           Vec3 half, float limit, float &fraction,
                           Vec3 &normal) {
  const Vec3 a = apply_transposed(basis, from - center);
  const Vec3 b = apply_transposed(basis, to - center);
  const Vec3 d = b - a;
  float t0 = 0.f;
  float t1 = limit;
  int32_t hit_axis = -1;
  float hit_sign = 0.f;
  for (int32_t i = 0; i < 3; ++i) {
    const float av = component(a, i);
    const float dv = component(d, i);
    const float hv = component(half, i);
    if (abs_f(dv) < 1e-8f) {
      if (av < -hv || av > hv)
        return false;
      continue;
    }
    const float inv = 1.f / dv;
    float s0 = (-hv - av) * inv;
    float s1 = (hv - av) * inv;
    float sign = -1.f;
    if (s0 > s1) {
      const float tmp = s0;
      s0 = s1;
      s1 = tmp;
      sign = 1.f;
    }
    if (s0 > t0) {
      t0 = s0;
      hit_axis = i;
      hit_sign = sign;
    }
    if (s1 < t1)
      t1 = s1;
    if (t0 > t1)
      return false;
  }
  if (hit_axis < 0 || !(t0 >= 0.f && t0 < limit))
    return false;
  const Vec3 local_n = {hit_axis == 0 ? hit_sign : 0.f,
                        hit_axis == 1 ? hit_sign : 0.f,
                        hit_axis == 2 ? hit_sign : 0.f};
  fraction = t0;
  normal = apply(basis, local_n);
  return true;
}

RSC_HD inline bool ray_arena_multi(const ArenaView &arena, Vec3 from, Vec3 to,
                                   RayHit &hit, const Vec3 *ball_pos = nullptr,
                                   const State *cars = nullptr,
                                   int32_t self_idx = -1, int32_t num_cars = 0,
                                   const Config *other_cfg = nullptr) {
  const Vec3 lo = vmin(from, to);
  const Vec3 hi = vmax(from, to);
  const int32_t fast_plane = flat_plane_for_ray(arena, lo, hi);
  if (fast_plane >= 0 && ball_pos == nullptr && cars == nullptr) {
    float f;
    Vec3 n;
    if (!ray_plane(fast_plane, from, to, 1.f, f, n))
      return false;
    hit.fraction = f;
    hit.normal = n;
    hit.point = from + (to - from) * f;
    return true;
  }
  bool found = false;
  hit.fraction = 1.f;
  if (fast_plane >= 0) {
    float f;
    Vec3 n;
    if (ray_plane(fast_plane, from, to, hit.fraction, f, n)) {
      hit.fraction = f;
      hit.normal = n;
      found = true;
    }
  } else {
    auto tri_cb = [&](int32_t tri) {
      float f;
      Vec3 n;
      if (ray_triangle(arena.tris[tri], from, to, hit.fraction, f, n)) {
        hit.fraction = f;
        hit.normal = n;
        hit.is_static = true;
        hit.hit_other = false;
        found = true;
      }
    };
    if (!for_grid_aabb_unordered(arena.grid, lo, hi, tri_cb)) {
#if !defined(__CUDACC__)
      for (int32_t m = 0; m < arena.num_meshes; ++m) {
        const MeshQuant &q = arena.meshes[m];
        if (hi.x < q.lo.x || lo.x > q.hi.x || hi.y < q.lo.y || lo.y > q.hi.y ||
            hi.z < q.lo.z || lo.z > q.hi.z) {
          continue;
        }
        walk_mesh_leaves(arena.meshes[m], arena.subtrees, arena.leaves, lo, hi,
                         tri_cb);
      }
#endif
    }
    for (int32_t p = 0; p < kNumPlanes; ++p) {
      float f;
      Vec3 n;
      if (ray_plane(p, from, to, hit.fraction, f, n)) {
        hit.fraction = f;
        hit.normal = n;
        hit.is_static = true;
        hit.hit_other = false;
        found = true;
      }
    }
  }
  if (ball_pos != nullptr) {
    float f;
    Vec3 n;
    if (ray_sphere(from, to, *ball_pos, 91.25f * kUuToBt, hit.fraction, f, n)) {
      hit.fraction = f;
      hit.normal = n;
      hit.is_static = false;
      hit.hit_other = false;
      found = true;
    }
  }
  if (cars != nullptr && other_cfg != nullptr && num_cars > 0) {
    const BoxDims d = box_dims(*other_cfg);
    const Vec3 half = d.core + Vec3{d.margin, d.margin, d.margin};
    for (int32_t j = 0; j < num_cars; ++j) {
      if (j == self_idx || cars[j].is_demoed)
        continue;
      const Vec3 center =
          cars[j].pos +
          apply(cars[j].basis, other_cfg->hitbox_offset * kUuToBt);
      float f;
      Vec3 n;
      if (ray_obb(from, to, center, cars[j].basis, half, hit.fraction, f, n)) {
        hit.fraction = f;
        hit.normal = n;
        hit.is_static = false;
        hit.hit_other = true;
        hit.hit_car = static_cast<int8_t>(j);
        found = true;
      }
    }
  }
  if (found)
    hit.point = from + (to - from) * hit.fraction;
  return found;
}

RSC_HD inline bool ray_arena(const ArenaView &arena, Vec3 from, Vec3 to,
                             RayHit &hit, const Vec3 *ball_pos = nullptr,
                             const State *other = nullptr,
                             const Config *other_cfg = nullptr) {
  return ray_arena_multi(arena, from, to, hit, ball_pos, other, -1,
                         other != nullptr ? 1 : 0, other_cfg);
}

} // namespace rsc::car
