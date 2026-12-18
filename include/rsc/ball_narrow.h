#pragma once

#include "rsc/arena_view.h"
#include "rsc/ball_contacts.h"
#include "rsc/hd.h"
#include "rsc/vec3.h"

namespace rsc::ball {

RSC_HD inline Vec3 closest_point_triangle(Vec3 p, Vec3 a, Vec3 b, Vec3 c) {
  const Vec3 ab = b - a;
  const Vec3 ac = c - a;
  const Vec3 ap = p - a;
  const float d1 = dot(ab, ap);
  const float d2 = dot(ac, ap);
  if (d1 <= 0.f && d2 <= 0.f) return a;
  const Vec3 bp = p - b;
  const float d3 = dot(ab, bp);
  const float d4 = dot(ac, bp);
  if (d3 >= 0.f && d4 <= d3) return b;
  const Vec3 cp = p - c;
  const float d5 = dot(ab, cp);
  const float d6 = dot(ac, cp);
  if (d6 >= 0.f && d5 <= d6) return c;
  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.f && d1 >= 0.f && d3 <= 0.f) return a + (d1 / (d1 - d3)) * ab;
  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.f && d2 >= 0.f && d6 <= 0.f) return a + (d2 / (d2 - d6)) * ac;
  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.f && (d4 - d3) >= 0.f && (d5 - d6) >= 0.f) {
    const float v = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    return b + v * (c - b);
  }
  const float denom = 1.f / (va + vb + vc);
  return a + (vb * denom) * ab + (vc * denom) * ac;
}

RSC_HD inline bool point_in_triangle(const Tri& t, Vec3 p) {
  const Vec3 u = t.b - t.a;
  const Vec3 v = t.c - t.a;
  const Vec3 n = cross(u, v);
  const float n_len_sq = dot(n, n);
  const Vec3 w = p - t.a;
  const float gamma = dot(cross(u, w), n) / n_len_sq;
  const float beta = dot(cross(w, v), n) / n_len_sq;
  const float alpha = 1.f - gamma - beta;
  return 0.f <= alpha && alpha <= 1.f && 0.f <= beta && beta <= 1.f &&
         0.f <= gamma && gamma <= 1.f;
}

struct TriHit {
  Vec3 point;
  Vec3 normal;
  float depth = 0.f;
};

RSC_HD inline bool sphere_triangle(const Tri& t, Vec3 center, float threshold,
                                   TriHit& hit) {
  const float radius_thr = kRadius + threshold;
  Vec3 normal = cross(t.b - t.a, t.c - t.a);
  const float l2 = length2(normal);
  if (l2 < kSimdEpsilon * kSimdEpsilon) return false;
  normal = normal / std::sqrt(l2);
  float plane_dist = dot(center - t.a, normal);
  if (plane_dist < 0.f) {
    plane_dist *= -1.f;
    normal = normal * -1.f;
  }
  if (!(plane_dist < radius_thr)) return false;

  Vec3 contact;
  if (point_in_triangle(t, center)) {
    contact = center - normal * plane_dist;
  } else {
    contact = closest_point_triangle(center, t.a, t.b, t.c);
    if (!(length2(contact - center) < radius_thr * radius_thr)) return false;
  }
  const Vec3 to_center = center - contact;
  const float dist_sq = length2(to_center);
  if (!(dist_sq < radius_thr * radius_thr)) return false;
  if (dist_sq > kSimdEpsilon) {
    const float dist = std::sqrt(dist_sq);
    hit = {contact, normalized(to_center), -(kRadius - dist)};
  } else {
    hit = {contact, normal, -kRadius};
  }
  return true;
}

RSC_HD inline bool triangle_in_box(const Tri& t, Vec3 lo, Vec3 hi) {
  const Vec3 tlo = vmin(vmin(t.a, t.b), t.c);
  const Vec3 thi = vmax(vmax(t.a, t.b), t.c);
  return boxes_overlap(tlo, thi, lo, hi);
}

RSC_HD inline bool plane_early_out(const Tri& t, Vec3 center, float threshold) {
  Vec3 n = normalized(cross(t.b - t.a, t.c - t.a));
  for (int32_t side = 0; side < 2; ++side) {
    const Vec3 world_pt = sphere_support(n) + center;
    const float dist = dot(n, t.a) - dot(n, world_pt);
    if (dist > threshold) return true;
    n = n * -1.f;
  }
  return false;
}

RSC_HD inline bool sphere_plane(Vec3 center, Vec3 plane_pos, Vec3 n,
                                float threshold, ContactPoint& out) {
  const Vec3 vtx = sphere_support(-n);
  const Vec3 vtx_in_plane = (center - plane_pos) + vtx;
  const float dist = dot(n, vtx_in_plane);
  if (!(dist < threshold)) return false;
  const Vec3 projected = vtx_in_plane - dist * n;
  out = make_point(center, n, plane_pos + projected, dist);
  return true;
}

}  // namespace rsc::ball
