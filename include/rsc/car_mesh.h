#pragma once

#include <cfloat>
#include <cmath>
#include <cstdint>

#include "rsc/arena_view.h"
#include "rsc/ball_contacts.h"
#include "rsc/ball_edges.h"
#include "rsc/box_tri_sat.h"
#include "rsc/broadphase_view.h"
#include "rsc/car_hitbox.h"
#include "rsc/car_world.h"
#include "rsc/poly_clip.h"
#include "rsc/qbvh.h"

namespace rsc::world {

struct CarTriManifold {
  CarContact pts[4];
  Vec3 local_a[4];
  int32_t count = 0;
};

RSC_HD inline float vec_get(Vec3 v, int32_t axis) {
  return axis == 0 ? v.x : (axis == 1 ? v.y : v.z);
}

RSC_HD inline void vec_set(Vec3 &v, int32_t axis, float val) {
  if (axis == 0)
    v.x = val;
  else if (axis == 1)
    v.y = val;
  else
    v.z = val;
}

RSC_HD inline Vec3 unit_axis(int32_t axis) {
  if (axis == 0)
    return {1.f, 0.f, 0.f};
  if (axis == 1)
    return {0.f, 1.f, 0.f};
  return {0.f, 0.f, 1.f};
}

RSC_HD inline int32_t max_abs_axis(Vec3 v) {
  const float ax = std::fabs(v.x);
  const float ay = std::fabs(v.y);
  const float az = std::fabs(v.z);
  if (ax >= ay && ax >= az)
    return 0;
  return ay >= az ? 1 : 2;
}

RSC_HD inline bool is_flat_plane_tri(const Tri &t) {
  const float kx = 4096.f * kUuToBt;
  const float kz = 2044.f * kUuToBt;
  if (t.a.z == 0.f && t.b.z == 0.f && t.c.z == 0.f)
    return true;
  if (t.a.z == kz && t.b.z == kz && t.c.z == kz)
    return true;
  if (t.a.x == kx && t.b.x == kx && t.c.x == kx)
    return true;
  if (t.a.x == -kx && t.b.x == -kx && t.c.x == -kx)
    return true;
  return false;
}

RSC_HD inline float quad_area_skip(const Vec3 p[4], Vec3 cand, int32_t skip) {
  if (skip == 0)
    return length2(cross(cand - p[1], p[3] - p[2]));
  if (skip == 1)
    return length2(cross(cand - p[0], p[3] - p[2]));
  if (skip == 2)
    return length2(cross(cand - p[0], p[3] - p[1]));
  return length2(cross(cand - p[0], p[2] - p[1]));
}

RSC_HD inline int32_t sort_car_manifold(const CarTriManifold &m,
                                        Vec3 cand_local, float cand_depth) {
  int32_t deepest = -1;
  float min_depth = cand_depth;
  for (int32_t i = 0; i < 4; ++i) {
    if (m.pts[i].depth < min_depth) {
      min_depth = m.pts[i].depth;
      deepest = i;
    }
  }
  int32_t best = 0;
  float best_area = -1.f;
  for (int32_t i = 0; i < 4; ++i) {
    const float area =
        i == deepest ? 0.f : quad_area_skip(m.local_a, cand_local, i);
    if (area > best_area) {
      best_area = area;
      best = i;
    }
  }
  return best;
}

RSC_HD inline void add_manifold_point(CarTriManifold &m, const car::State &s,
                                      Vec3 box_center, const Tri &tri,
                                      const EdgeInfo &edge, Vec3 world_b,
                                      Vec3 normal_local, float dist,
                                      float threshold) {
  ball::ContactPoint cp;
  cp.world_b = world_b;
  cp.normal = car::apply(s.basis, normal_local);
  cp.dist = dist;
  cp.world_a = cp.world_b + cp.normal * cp.dist;
  ball::adjust_internal_edge(cp, tri, edge);
  const Vec3 local_a = car::apply_transposed(s.basis, cp.world_a - box_center);
  const CarContact contact = {cp.normal, cp.world_a, cp.dist};
  const int32_t slot =
      m.count < 4 ? m.count++ : sort_car_manifold(m, local_a, contact.depth);
  m.pts[slot] = contact;
  m.local_a[slot] = local_a;
}

RSC_HD inline Vec3 box_support_corner(Vec3 half, Vec3 dir) {
  return {dir.x < 0.f ? -half.x : half.x, dir.y < 0.f ? -half.y : half.y,
          dir.z < 0.f ? -half.z : half.z};
}

RSC_HD inline bool point_in_tri_eps(Vec3 p, const Vec3 q[3], Vec3 n) {
  bool pos = false;
  bool neg = false;
  for (int32_t i = 0; i < 3; ++i) {
    const float s = dot(cross(q[(i + 1) % 3] - q[i], p - q[i]), n);
    if (s > 1e-6f)
      pos = true;
    else if (s < -1e-6f)
      neg = true;
    if (pos && neg)
      return false;
  }
  return true;
}

RSC_HD inline bool clip_segment_to_box(Vec3 a, Vec3 b, Vec3 half, Vec3 &o0,
                                       Vec3 &o1) {
  float t0 = 0.f;
  float t1 = 1.f;
  const Vec3 d = b - a;
  for (int32_t axis = 0; axis < 3; ++axis) {
    const float da = vec_get(d, axis);
    const float aa = vec_get(a, axis);
    const float ha = vec_get(half, axis);
    for (int32_t k = 0; k < 2; ++k) {
      const float p = k == 0 ? da : -da;
      const float qv = k == 0 ? aa + ha : ha - aa;
      if (std::fabs(p) < 1.1920929e-7f) {
        if (qv < 0.f)
          return false;
      } else {
        const float r = qv / p;
        if (p < 0.f) {
          if (r > t1)
            return false;
          if (r > t0)
            t0 = r;
        } else {
          if (r < t0)
            return false;
          if (r < t1)
            t1 = r;
        }
      }
    }
  }
  if (t0 > t1)
    return false;
  o0 = a + d * t0;
  o1 = a + d * t1;
  return true;
}

RSC_HD inline Vec3 clip_tri_box_centroid(Vec3 half, const Vec3 q[3], Vec3 n) {
  ClipPolygon poly_a;
  ClipPolygon poly_b;
  poly_a.v[0] = q[0];
  poly_a.v[1] = q[1];
  poly_a.v[2] = q[2];
  poly_a.count = 3;
  ClipPolygon *in_poly = &poly_a;
  ClipPolygon *out_poly = &poly_b;
  for (int32_t axis = 0; axis < 3 && in_poly->count > 0; ++axis) {
    const float bound = vec_get(half, axis);
    const Vec3 pos_n = unit_axis(axis);
    clip_polygon_plane(*in_poly, pos_n, bound, *out_poly);
    ClipPolygon *tmp = in_poly;
    in_poly = out_poly;
    out_poly = tmp;
    if (in_poly->count == 0)
      break;
    clip_polygon_plane(*in_poly, -pos_n, bound, *out_poly);
    tmp = in_poly;
    in_poly = out_poly;
    out_poly = tmp;
  }
  if (in_poly->count > 0) {
    Vec3 sum;
    for (int32_t i = 0; i < in_poly->count; ++i)
      sum = sum + in_poly->v[i];
    return sum * (1.f / static_cast<float>(in_poly->count));
  }
  Vec3 best = q[0];
  float best_d = dot(q[0], n);
  for (int32_t i = 1; i < 3; ++i) {
    const float d = dot(q[i], n);
    if (d > best_d) {
      best_d = d;
      best = q[i];
    }
  }
  return best;
}

RSC_HD inline void closest_segments(Vec3 p1, Vec3 q1, Vec3 p2, Vec3 q2,
                                    Vec3 &c1, Vec3 &c2);

RSC_HD inline Vec3 pen_witness_point(Vec3 half, const Vec3 q[3],
                                     const SatResult &sat) {
  const Vec3 n = sat.axis;
  if (sat.axis_index == 0) {
    const float plane_dist = dot(n, q[0]);
    const Vec3 corner = box_support_corner(half, -n);
    const Vec3 p = corner - n * (dot(n, corner) - plane_dist);
    if (point_in_tri_eps(p, q, n))
      return p;
    return clip_tri_box_centroid(half, q, n);
  }
  if (sat.axis_index >= 1 && sat.axis_index <= 3) {
    float deepest = -FLT_MAX;
    for (int32_t i = 0; i < 3; ++i)
      deepest = fmaxf(deepest, dot(n, q[i]));
    Vec3 tied[3];
    int32_t n_tied = 0;
    for (int32_t i = 0; i < 3; ++i) {
      if (std::fabs(dot(n, q[i]) - deepest) <= 1e-4f)
        tied[n_tied++] = q[i];
    }
    if (n_tied == 1)
      return tied[0];
    if (n_tied == 2) {
      Vec3 a;
      Vec3 b;
      if (clip_segment_to_box(tied[0], tied[1], half, a, b)) {
        return (a + b) * 0.5f;
      }
    }
    return clip_tri_box_centroid(half, q, n);
  }
  const int32_t car_axis = (sat.axis_index - 4) / 3;
  const int32_t tri_edge = (sat.axis_index - 4) % 3;
  Vec3 start = box_support_corner(half, -n);
  Vec3 end = start;
  vec_set(start, car_axis, vec_get(half, car_axis));
  vec_set(end, car_axis, -vec_get(half, car_axis));
  Vec3 c1;
  Vec3 tri_pt;
  closest_segments(start, end, q[tri_edge], q[(tri_edge + 1) % 3], c1, tri_pt);
  return tri_pt;
}

RSC_HD inline void add_pen_contact(CarTriManifold &m, const car::State &s,
                                   Vec3 box_center, Vec3 core, float margin,
                                   const Vec3 q[3], const Tri &tri,
                                   const EdgeInfo &edge, const SatResult &sat,
                                   float threshold) {
  const Vec3 pt_tri = pen_witness_point(core, q, sat);
  const Vec3 world_b = box_center + car::apply(s.basis, pt_tri);
  add_manifold_point(m, s, box_center, tri, edge, world_b, sat.axis,
                     -sat.min_depth - margin, threshold);
}

RSC_HD inline Vec3 clamp_to_box(Vec3 p, Vec3 half) {
  return {fmaxf(-half.x, fminf(p.x, half.x)),
          fmaxf(-half.y, fminf(p.y, half.y)),
          fmaxf(-half.z, fminf(p.z, half.z))};
}

RSC_HD inline Vec3 closest_on_segment(Vec3 p, Vec3 a, Vec3 b) {
  const Vec3 ab = b - a;
  const float len2 = length2(ab);
  if (len2 < 1e-24f)
    return a;
  const float t = fmaxf(0.f, fminf(dot(p - a, ab) / len2, 1.f));
  return a + ab * t;
}

RSC_HD inline Vec3 closest_on_tri(Vec3 p, const Vec3 q[3]) {
  const Vec3 ab = q[1] - q[0];
  const Vec3 ac = q[2] - q[0];
  const Vec3 ap = p - q[0];
  const float d1 = dot(ab, ap);
  const float d2 = dot(ac, ap);
  if (d1 <= 0.f && d2 <= 0.f)
    return q[0];
  const Vec3 bp = p - q[1];
  const float d3 = dot(ab, bp);
  const float d4 = dot(ac, bp);
  if (d3 >= 0.f && d4 <= d3)
    return q[1];
  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.f && d1 >= 0.f && d3 <= 0.f) {
    return q[0] + ab * (d1 / (d1 - d3));
  }
  const Vec3 cp = p - q[2];
  const float d5 = dot(ab, cp);
  const float d6 = dot(ac, cp);
  if (d6 >= 0.f && d5 <= d6)
    return q[2];
  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.f && d2 >= 0.f && d6 <= 0.f) {
    return q[0] + ac * (d2 / (d2 - d6));
  }
  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.f && d4 - d3 >= 0.f && d5 - d6 >= 0.f) {
    return q[1] + (q[2] - q[1]) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
  }
  const float denom = va + vb + vc;
  if (std::fabs(denom) < 1e-24f) {
    Vec3 best = closest_on_segment(p, q[0], q[1]);
    float best_d2 = length2(p - best);
    const Vec3 c1 = closest_on_segment(p, q[1], q[2]);
    if (length2(p - c1) < best_d2) {
      best = c1;
      best_d2 = length2(p - c1);
    }
    const Vec3 c2 = closest_on_segment(p, q[2], q[0]);
    return length2(p - c2) < best_d2 ? c2 : best;
  }
  return q[0] + ab * (vb / denom) + ac * (vc / denom);
}

RSC_HD inline void closest_segments(Vec3 p1, Vec3 q1, Vec3 p2, Vec3 q2,
                                    Vec3 &c1, Vec3 &c2) {
  const Vec3 d1 = q1 - p1;
  const Vec3 d2 = q2 - p2;
  const Vec3 r = p1 - p2;
  const float a = dot(d1, d1);
  const float e = dot(d2, d2);
  const float f = dot(d2, r);
  float s = 0.f;
  float t = 0.f;
  if (a <= 1e-30f && e <= 1e-30f) {
    c1 = p1;
    c2 = p2;
    return;
  }
  if (a <= 1e-30f) {
    t = fmaxf(0.f, fminf(f / e, 1.f));
  } else {
    const float c = dot(d1, r);
    if (e <= 1e-30f) {
      s = fmaxf(0.f, fminf(-c / a, 1.f));
    } else {
      const float b = dot(d1, d2);
      const float denom = a * e - b * b;
      s = denom > 1e-30f ? fmaxf(0.f, fminf((b * f - c * e) / denom, 1.f))
                         : 0.f;
      t = (b * s + f) / e;
      if (t < 0.f) {
        t = 0.f;
        s = fmaxf(0.f, fminf(-c / a, 1.f));
      } else if (t > 1.f) {
        t = 1.f;
        s = fmaxf(0.f, fminf((b - c) / a, 1.f));
      }
    }
  }
  c1 = p1 + d1 * s;
  c2 = p2 + d2 * t;
}

RSC_HD inline void add_separated_contact(CarTriManifold &m, const car::State &s,
                                         Vec3 box_center, Vec3 core,
                                         float margin, const Vec3 q[3],
                                         const Tri &tri, const EdgeInfo &edge,
                                         float threshold) {
  Vec3 best_box;
  Vec3 best_tri;
  float best_d2 = FLT_MAX;
  auto consider = [&](Vec3 pb, Vec3 pt) {
    const float d2 = length2(pb - pt);
    if (d2 < best_d2) {
      best_d2 = d2;
      best_box = pb;
      best_tri = pt;
    }
  };
  for (int32_t i = 0; i < 3; ++i)
    consider(clamp_to_box(q[i], core), q[i]);
  for (int32_t corner = 0; corner < 8; ++corner) {
    const Vec3 pb = {(corner & 1) ? core.x : -core.x,
                     (corner & 2) ? core.y : -core.y,
                     (corner & 4) ? core.z : -core.z};
    consider(pb, closest_on_tri(pb, q));
  }
  for (int32_t axis = 0; axis < 3; ++axis) {
    const int32_t u = (axis + 1) % 3;
    const int32_t v = (axis + 2) % 3;
    const Vec3 au = unit_axis(u) * vec_get(core, u);
    const Vec3 av = unit_axis(v) * vec_get(core, v);
    const Vec3 aw = unit_axis(axis) * vec_get(core, axis);
    for (int32_t mask = 0; mask < 4; ++mask) {
      const Vec3 base =
          au * ((mask & 1) ? 1.f : -1.f) + av * ((mask & 2) ? 1.f : -1.f);
      const Vec3 b0 = base - aw;
      const Vec3 b1 = base + aw;
      for (int32_t ti = 0; ti < 3; ++ti) {
        Vec3 pb;
        Vec3 pt;
        closest_segments(b0, b1, q[ti], q[(ti + 1) % 3], pb, pt);
        consider(pb, pt);
      }
    }
  }
  const float max_dist = margin + threshold;
  if (best_d2 >= max_dist * max_dist)
    return;
  const float d_core = std::sqrt(best_d2);
  if (d_core <= 1e-8f)
    return;
  const float dist = d_core - margin;
  if (dist >= threshold)
    return;
  const Vec3 normal_local = (best_box - best_tri) * (1.f / d_core);
  const Vec3 world_b = box_center + car::apply(s.basis, best_tri);
  add_manifold_point(m, s, box_center, tri, edge, world_b, normal_local, dist,
                     threshold);
}

RSC_HD inline float aabb_box_dist2(Vec3 core, Vec3 lmin, Vec3 lmax) {
  float d2 = 0.f;
  if (lmax.x < -core.x) {
    const float dx = -core.x - lmax.x;
    d2 += dx * dx;
  } else if (lmin.x > core.x) {
    const float dx = lmin.x - core.x;
    d2 += dx * dx;
  }
  if (lmax.y < -core.y) {
    const float dy = -core.y - lmax.y;
    d2 += dy * dy;
  } else if (lmin.y > core.y) {
    const float dy = lmin.y - core.y;
    d2 += dy * dy;
  }
  if (lmax.z < -core.z) {
    const float dz = -core.z - lmax.z;
    d2 += dz * dz;
  } else if (lmin.z > core.z) {
    const float dz = lmin.z - core.z;
    d2 += dz * dz;
  }
  return d2;
}

RSC_HD inline void
collide_car_mesh_into(const car::State &s, const ArenaView &arena,
                      int32_t mesh_index, Vec3 box_center, Vec3 core,
                      float margin, Vec3 lo, Vec3 hi, float threshold,
                      CarContacts &list, CarTriManifold &manifold) {
  manifold.count = 0;
  const float max_gap = margin + threshold;
  const float max_gap2 = max_gap * max_gap + 1e-6f;
  const Vec3 eps = {1e-4f, 1e-4f, 1e-4f};
  const Vec3 qlo = lo - eps;
  const Vec3 qhi = hi + eps;
  auto cb = [&](int32_t tri_idx) {
    const Tri &tri = arena.tris[tri_idx];
    if (is_flat_plane_tri(tri))
      return;
    const Vec3 tlo = vmin(vmin(tri.a, tri.b), tri.c);
    const Vec3 thi = vmax(vmax(tri.a, tri.b), tri.c);
    if (!boxes_overlap(tlo, thi, qlo, qhi))
      return;
    const Vec3 q[3] = {car::apply_transposed(s.basis, tri.a - box_center),
                       car::apply_transposed(s.basis, tri.b - box_center),
                       car::apply_transposed(s.basis, tri.c - box_center)};
    const Vec3 lmin = vmin(vmin(q[0], q[1]), q[2]);
    const Vec3 lmax = vmax(vmax(q[0], q[1]), q[2]);
    if (aabb_box_dist2(core, lmin, lmax) > max_gap2)
      return;
    const SatResult sat = sat_box_triangle(core, q, max_gap);
    if (!sat.overlap)
      return;
    const EdgeInfo &edge = arena.edges[tri_idx];
    if (sat.separated) {
      add_separated_contact(manifold, s, box_center, core, margin, q, tri, edge,
                            threshold);
    } else {
      add_pen_contact(manifold, s, box_center, core, margin, q, tri, edge, sat,
                      threshold);
    }
  };
  if (!for_grid_mesh_tris(arena.grid, mesh_index, lo, hi, cb)) {
#if !defined(__CUDACC__)
    walk_mesh_leaves(arena.meshes[mesh_index], arena.subtrees, arena.leaves, lo,
                     hi, cb);
#endif
  }
  for (int32_t i = 0; i < manifold.count; ++i) {
    if (list.count < kMaxCarContacts) {
      list.pts[list.count++] = manifold.pts[i];
    } else {
      ++list.overflow;
    }
  }
}

RSC_HD inline void collide_car_mesh(const car::State &s, const ArenaView &arena,
                                    int32_t mesh_index, Vec3 box_center,
                                    Vec3 core, float margin, Vec3 lo, Vec3 hi,
                                    float threshold, CarContacts &list) {
  CarTriManifold manifold;
  collide_car_mesh_into(s, arena, mesh_index, box_center, core, margin, lo, hi,
                        threshold, list, manifold);
}

RSC_HD inline void
gather_car_world_into(const car::State &s, const car::Config &cfg,
                      const ArenaView &arena, const BroadphaseView &bp,
                      CarContacts &list, Vec3 *out_lo, Vec3 *out_hi,
                      CarTriManifold &scratch_m) {
  list.count = 0;
  list.overflow = 0;
  const float threshold = car_breaking_threshold(cfg);
  const car::BoxDims d = car::box_dims(cfg);
  const Vec3 box_center =
      s.pos + car::apply(s.basis, cfg.hitbox_offset * kUuToBt);
  Vec3 lo;
  Vec3 hi;
  car::aabb(s, cfg, lo, hi);
  if (out_lo != nullptr)
    *out_lo = lo;
  if (out_hi != nullptr)
    *out_hi = hi;
  const Vec3 pad = {threshold, threshold, threshold};
  lo = lo - pad;
  hi = hi + pad;
  uint8_t pairs[kMaxStatics];
  const int32_t num_pairs = find_pairs(bp, lo, hi, pairs);
  for (int32_t slot = 0; slot < num_pairs; ++slot) {
    const int32_t index = pairs[slot];
    if (index >= bp.num_meshes) {
      CarContact c;
      if (plane_contact(s, cfg, index - bp.num_meshes, threshold, c)) {
        if (list.count < kMaxCarContacts) {
          list.pts[list.count++] = c;
        } else {
          ++list.overflow;
        }
      }
    } else {
      collide_car_mesh_into(s, arena, index, box_center, d.core, d.margin, lo,
                            hi, threshold, list, scratch_m);
    }
  }
}

RSC_HD inline void gather_car_world(const car::State &s, const car::Config &cfg,
                                    const ArenaView &arena,
                                    const BroadphaseView &bp, CarContacts &list,
                                    Vec3 *out_lo = nullptr,
                                    Vec3 *out_hi = nullptr) {
  CarTriManifold manifold;
  gather_car_world_into(s, cfg, arena, bp, list, out_lo, out_hi, manifold);
}

} // namespace rsc::world
