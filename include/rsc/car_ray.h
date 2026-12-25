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
  bool hit_ball = false;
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

struct StaticRay {
  Vec3 from;
  Vec3 to;
  RayHit hit;
  bool found = false;
  bool scan = false;
};

RSC_HD inline void cross_plane(float da, float db, Vec3 n, StaticRay &ray) {
  if (da * db >= 0.f)
    return;
  const float frac = da / (da - db);
  if (!(frac < ray.hit.fraction))
    return;
  ray.hit.fraction = frac;
  ray.hit.normal = da > 0.f ? n : -n;
  ray.found = true;
}

RSC_HD inline bool hit_plane(int32_t plane, StaticRay &ray) {
  float f;
  Vec3 n;
  if (!ray_plane(plane, ray.from, ray.to, ray.hit.fraction, f, n))
    return false;
  ray.hit.fraction = f;
  ray.hit.normal = n;
  ray.found = true;
  return true;
}

RSC_HD inline void hit_triangle(const Tri &tri, StaticRay &ray) {
  float f;
  Vec3 n;
  if (ray_triangle(tri, ray.from, ray.to, ray.hit.fraction, f, n)) {
    ray.hit.fraction = f;
    ray.hit.normal = n;
    ray.found = true;
  }
}

RSC_HD inline void begin_static_ray(const ArenaView &arena, Vec3 from, Vec3 to,
                                    StaticRay &ray) {
  ray.from = from;
  ray.to = to;
  ray.found = false;
  ray.hit.fraction = 1.f;
  if (has_zones(arena.zones)) {
    ray.scan = true;
    return;
  }
  const int32_t plane =
      flat_plane_for_ray(arena, vmin(from, to), vmax(from, to));
  ray.scan = plane < 0;
  if (plane >= 0)
    hit_plane(plane, ray);
}

RSC_HD inline void finish_static_ray(StaticRay &ray) {
  const float ceiling = 2048.f * kUuToBt;
  const float wall = 4096.f * kUuToBt;
  const Vec3 a = ray.from;
  const Vec3 b = ray.to;
  cross_plane(a.z, b.z, {0.f, 0.f, 1.f}, ray);
  cross_plane(ceiling - a.z, ceiling - b.z, {0.f, 0.f, -1.f}, ray);
  cross_plane(a.x + wall, b.x + wall, {1.f, 0.f, 0.f}, ray);
  cross_plane(wall - a.x, wall - b.x, {-1.f, 0.f, 0.f}, ray);
}

#if !defined(__CUDACC__)
inline void walk_meshes(const ArenaView &arena, StaticRay &ray) {
  const Vec3 lo = vmin(ray.from, ray.to);
  const Vec3 hi = vmax(ray.from, ray.to);
  for (int32_t m = 0; m < arena.num_meshes; ++m) {
    const MeshQuant &q = arena.meshes[m];
    if (hi.x < q.lo.x || lo.x > q.hi.x || hi.y < q.lo.y || lo.y > q.hi.y ||
        hi.z < q.lo.z || lo.z > q.hi.z) {
      continue;
    }
    walk_mesh_leaves(q, arena.subtrees, arena.leaves, lo, hi,
                     [&](int32_t tri) { hit_triangle(arena.tris[tri], ray); });
  }
}
#endif

RSC_HD inline ZoneSpan ray_span(const ArenaView &arena, const StaticRay &ray) {
  return zone_span(arena.zones.ray, (ray.from + ray.to) * 0.5f);
}

RSC_HD inline void scan_zone_rays(const ArenaView &arena, StaticRay *rays,
                                  int32_t count) {
  ZoneSpan span;
  StaticRay ray;
  int32_t r = -1;
  while (true) {
    while (span.at >= span.end) {
      if (r >= 0 && ray.found)
        rays[r] = ray;
      if (++r >= count)
        return;
      ray = rays[r];
      span = ray.scan ? ray_span(arena, ray) : ZoneSpan{};
    }
    hit_triangle(arena.tris[arena.zones.ray.tris[span.at++]], ray);
  }
}

RSC_HD inline void scan_static_ray(const ArenaView &arena, StaticRay &ray) {
  if (has_zones(arena.zones)) {
    scan_zone_rays(arena, &ray, 1);
    return;
  }
  const bool gridded = for_grid_aabb_unordered(
      arena.grid, vmin(ray.from, ray.to), vmax(ray.from, ray.to),
      [&](int32_t tri) { hit_triangle(arena.tris[tri], ray); });
#if !defined(__CUDACC__)
  if (!gridded)
    walk_meshes(arena, ray);
#else
  (void)gridded;
#endif
}

struct RayCursor {
  int32_t ray = -1;
  int32_t c0[3] = {0, 0, 0};
  int32_t c1[3] = {-1, -1, -1};
  int32_t x = 0;
  int32_t y = 0;
  int32_t z = 0;
  uint32_t at = 0;
  uint32_t end = 0;
};

RSC_HD inline bool next_cell(RayCursor &cur) {
  if (++cur.x <= cur.c1[0])
    return true;
  cur.x = cur.c0[0];
  if (++cur.y <= cur.c1[1])
    return true;
  cur.y = cur.c0[1];
  return ++cur.z <= cur.c1[2];
}

RSC_HD inline bool next_ray(const GridView &grid, const StaticRay *rays,
                            int32_t count, RayCursor &cur) {
  do {
    if (++cur.ray >= count)
      return false;
  } while (!rays[cur.ray].scan);
  const StaticRay &ray = rays[cur.ray];
  grid_cell_bounds(grid, vmin(ray.from, ray.to), vmax(ray.from, ray.to), cur.c0,
                   cur.c1);
  cur.x = cur.c0[0];
  cur.y = cur.c0[1];
  cur.z = cur.c0[2];
  return true;
}

RSC_HD inline void scan_static_rays(const ArenaView &arena, StaticRay *rays,
                                    int32_t count) {
  if (has_zones(arena.zones)) {
    scan_zone_rays(arena, rays, count);
    return;
  }
#if !defined(__CUDACC__)
  if (arena.grid.cell_offsets == nullptr) {
    for (int32_t r = 0; r < count; ++r) {
      if (rays[r].scan)
        walk_meshes(arena, rays[r]);
    }
    return;
  }
#endif
  RayCursor cur;
  StaticRay ray;
  while (true) {
    while (cur.at >= cur.end) {
      if (cur.ray < 0 || !next_cell(cur)) {
        if (cur.ray >= 0)
          rays[cur.ray] = ray;
        if (!next_ray(arena.grid, rays, count, cur))
          return;
        ray = rays[cur.ray];
      }
      const int32_t cell = grid_flat(arena.grid, cur.x, cur.y, cur.z);
      cur.at = arena.grid.cell_offsets[cell];
      cur.end = arena.grid.cell_offsets[cell + 1];
    }
    hit_triangle(arena.tris[arena.grid.cell_tris[cur.at++]], ray);
  }
}

RSC_HD inline bool ray_dynamic(Vec3 from, Vec3 to, RayHit &hit,
                               const Vec3 *ball_pos, const State *cars,
                               int32_t self_idx, int32_t num_cars,
                               const Config *other_cfg) {
  bool found = false;
  float f;
  Vec3 n;
  if (ball_pos != nullptr &&
      ray_sphere(from, to, *ball_pos, 91.25f * kUuToBt, hit.fraction, f, n)) {
    hit.fraction = f;
    hit.normal = n;
    hit.is_static = false;
    hit.hit_ball = true;
    found = true;
  }
  if (cars == nullptr || other_cfg == nullptr || num_cars <= 0)
    return found;
  const BoxDims d = box_dims(*other_cfg);
  const Vec3 half = d.core + Vec3{d.margin, d.margin, d.margin};
  for (int32_t j = 0; j < num_cars; ++j) {
    if (j == self_idx || cars[j].is_demoed)
      continue;
    const Vec3 center =
        cars[j].pos + apply(cars[j].basis, other_cfg->hitbox_offset * kUuToBt);
    if (ray_obb(from, to, center, cars[j].basis, half, hit.fraction, f, n)) {
      hit.fraction = f;
      hit.normal = n;
      hit.is_static = false;
      hit.hit_ball = false;
      hit.hit_other = true;
      hit.hit_car = static_cast<int8_t>(j);
      found = true;
    }
  }
  return found;
}

RSC_HD inline bool ray_arena_multi(const ArenaView &arena, Vec3 from, Vec3 to,
                                   RayHit &hit, const Vec3 *ball_pos = nullptr,
                                   const State *cars = nullptr,
                                   int32_t self_idx = -1, int32_t num_cars = 0,
                                   const Config *other_cfg = nullptr,
                                   const StaticRay *scanned = nullptr) {
  StaticRay ray;
  if (scanned != nullptr) {
    ray = *scanned;
  } else {
    begin_static_ray(arena, from, to, ray);
    if (ray.scan)
      scan_static_ray(arena, ray);
  }
  if (ray.scan)
    finish_static_ray(ray);
  hit = ray.hit;
  const bool dynamic =
      ray_dynamic(from, to, hit, ball_pos, cars, self_idx, num_cars, other_cfg);
  if (!ray.found && !dynamic)
    return false;
  hit.point = from + (to - from) * hit.fraction;
  return true;
}

RSC_HD inline bool ray_arena(const ArenaView &arena, Vec3 from, Vec3 to,
                             RayHit &hit, const Vec3 *ball_pos = nullptr,
                             const State *other = nullptr,
                             const Config *other_cfg = nullptr) {
  return ray_arena_multi(arena, from, to, hit, ball_pos, other, -1,
                         other != nullptr ? 1 : 0, other_cfg);
}

} // namespace rsc::car
