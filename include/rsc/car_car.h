#pragma once

#include <cfloat>
#include <cmath>
#include <cstdint>

#include "rsc/car_drive.h"
#include "rsc/car_mesh.h"
#include "rsc/car_state.h"
#include "rsc/hd.h"
#include "rsc/poly_clip.h"
#include "rsc/vec3.h"

namespace rsc::carcar {

constexpr float kCarCarFriction = 0.09f;
constexpr float kCarCarRestitution = 0.1f;
constexpr float kBumpCooldownTime = 0.25f;
constexpr float kBumpMinForwardDistUu = 64.5f;
constexpr float kDemoRespawnTime = 3.f;
constexpr float kSupersonicStartSpeedUu = 2200.f;

struct Box {
  Vec3 center;
  car::Mat3 basis;
  Vec3 half;
};

struct Sat {
  bool overlap = true;
  float min_depth = FLT_MAX;
  Vec3 min_axis;
  int32_t axis_index = 0;
};

struct Contact {
  Vec3 point_a;
  Vec3 point_b;
  Vec3 normal;
  float dist = 0.f;
};

struct Manifold {
  Contact pts[4];
  int32_t count = 0;
  float max_pen = 0.f;
};

RSC_HD inline Vec3 box_axis(const car::Mat3 &m, int32_t i) {
  return i == 0 ? m.c0 : (i == 1 ? m.c1 : m.c2);
}

RSC_HD inline float half_at(Vec3 h, int32_t i) {
  return i == 0 ? h.x : (i == 1 ? h.y : h.z);
}

RSC_HD inline Box make_box(const car::State &s, const car::Config &cfg) {
  const car::BoxDims d = car::box_dims(cfg);
  return {s.pos + car::apply(s.basis, cfg.hitbox_offset * kUuToBt), s.basis,
          d.core + Vec3{d.margin, d.margin, d.margin}};
}

RSC_HD inline bool test_cross_axes(const Box &a, const Box &b, Vec3 pp,
                                   const float r[3][3], float q[3][3],
                                   Sat &res) {
  constexpr float kFudge2 = 1e-5f;
  for (int32_t i = 0; i < 3; ++i) {
    for (int32_t j = 0; j < 3; ++j)
      q[i][j] += kFudge2;
  }
  const float p_arr[3] = {pp.x, pp.y, pp.z};
  for (int32_t i = 0; i < 3; ++i) {
    const int32_t i1 = (i + 1) % 3;
    const int32_t i2 = (i + 2) % 3;
    for (int32_t j = 0; j < 3; ++j) {
      const int32_t j1 = (j + 1) % 3;
      const int32_t j2 = (j + 2) % 3;
      const float expr1 = p_arr[i2] * r[i1][j] - p_arr[i1] * r[i2][j];
      const float expr2 =
          half_at(a.half, i1) * q[i2][j] + half_at(a.half, i2) * q[i1][j] +
          half_at(b.half, j1) * q[i][j2] + half_at(b.half, j2) * q[i][j1];
      const float s2 = std::fabs(expr1) - expr2;
      if (s2 > FLT_EPSILON)
        return false;
      float n_loc[3] = {0.f, 0.f, 0.f};
      n_loc[i1] = -r[i2][j];
      n_loc[i2] = r[i1][j];
      const float len = std::sqrt(n_loc[0] * n_loc[0] + n_loc[1] * n_loc[1] +
                                  n_loc[2] * n_loc[2]);
      if (len > FLT_EPSILON) {
        const float depth = -s2 / len;
        if (depth * 1.05f < res.min_depth) {
          res.min_depth = depth;
          const Vec3 axis = car::apply(
              a.basis, Vec3{n_loc[0] / len, n_loc[1] / len, n_loc[2] / len});
          res.min_axis = expr1 > 0.f ? -axis : axis;
          res.axis_index = 6 + 3 * i + j;
        }
      }
    }
  }
  return true;
}

RSC_HD inline Sat sat_box_box(const Box &a, const Box &b) {
  Sat res;
  const Vec3 delta = b.center - a.center;
  const Vec3 pp = car::apply_transposed(a.basis, delta);
  float r[3][3];
  float align[3][3];
  for (int32_t i = 0; i < 3; ++i) {
    const Vec3 ai = box_axis(a.basis, i);
    for (int32_t j = 0; j < 3; ++j) {
      r[i][j] = dot(ai, box_axis(b.basis, j));
      align[i][j] = std::fabs(r[i][j]);
    }
  }
  for (int32_t i = 0; i < 3; ++i) {
    const Vec3 ai = box_axis(a.basis, i);
    const float dist = dot(delta, ai);
    const float rad = half_at(a.half, i) + b.half.x * align[i][0] +
                      b.half.y * align[i][1] + b.half.z * align[i][2];
    const float depth = rad - std::fabs(dist);
    if (depth < 0.f) {
      res.overlap = false;
      return res;
    }
    if (depth < res.min_depth) {
      res.min_depth = depth;
      res.min_axis = dist > 0.f ? -ai : ai;
      res.axis_index = i;
    }
  }
  for (int32_t i = 0; i < 3; ++i) {
    const Vec3 bi = box_axis(b.basis, i);
    const float dist = dot(delta, bi);
    const float rad = a.half.x * align[0][i] + a.half.y * align[1][i] +
                      a.half.z * align[2][i] + half_at(b.half, i);
    const float depth = rad - std::fabs(dist);
    if (depth < 0.f) {
      res.overlap = false;
      return res;
    }
    if (depth < res.min_depth) {
      res.min_depth = depth;
      res.min_axis = dist > 0.f ? -bi : bi;
      res.axis_index = 3 + i;
    }
  }
  if (!test_cross_axes(a, b, pp, r, align, res)) {
    res.overlap = false;
  }
  return res;
}

RSC_HD inline void build_incident_quad(const Box &box, Vec3 ref_normal,
                                       ClipPolygon &poly) {
  int32_t best_axis = 0;
  float best_align = -1.f;
  Vec3 inc_normal;
  for (int32_t axis = 0; axis < 3; ++axis) {
    const Vec3 n = box_axis(box.basis, axis);
    const float d = dot(n, ref_normal);
    const float al = std::fabs(d);
    if (al > best_align) {
      best_align = al;
      best_axis = axis;
      inc_normal = d > 0.f ? -n : n;
    }
  }
  const int32_t u = (best_axis + 1) % 3;
  const int32_t v = (best_axis + 2) % 3;
  const Vec3 eu = box_axis(box.basis, u) * half_at(box.half, u);
  const Vec3 ev = box_axis(box.basis, v) * half_at(box.half, v);
  const Vec3 c = box.center + inc_normal * half_at(box.half, best_axis);
  poly.v[0] = c - eu - ev;
  poly.v[1] = c + eu - ev;
  poly.v[2] = c + eu + ev;
  poly.v[3] = c - eu + ev;
  poly.count = 4;
}

RSC_HD inline void clip_edge_edge(const Sat &sat, const Box &a, const Box &b,
                                  Manifold &out) {
  const int32_t ai = (sat.axis_index - 6) / 3;
  const int32_t bi = (sat.axis_index - 6) % 3;
  Vec3 pa = a.center;
  Vec3 pb = b.center;
  for (int32_t k = 0; k < 3; ++k) {
    if (k != ai) {
      const Vec3 ak = box_axis(a.basis, k);
      pa += ak * (dot(-sat.min_axis, ak) >= 0.f ? half_at(a.half, k)
                                                : -half_at(a.half, k));
    }
    if (k != bi) {
      const Vec3 bk = box_axis(b.basis, k);
      pb += bk * (dot(sat.min_axis, bk) >= 0.f ? half_at(b.half, k)
                                               : -half_at(b.half, k));
    }
  }
  const Vec3 da = box_axis(a.basis, ai) * half_at(a.half, ai);
  const Vec3 db = box_axis(b.basis, bi) * half_at(b.half, bi);
  Vec3 ca;
  Vec3 cb;
  world::closest_segments(pa - da, pa + da, pb - db, pb + db, ca, cb);
  out.pts[0] = {ca, cb, sat.min_axis, -sat.min_depth};
  out.count = 1;
  out.max_pen = sat.min_depth;
}

RSC_HD inline void cull_quad_points(const float px[8], const float py[8],
                                    int32_t n, int32_t i0, int32_t out[4]) {
  float a = 0.f;
  float cx = 0.f;
  float cy = 0.f;
  for (int32_t i = 0; i < n; ++i) {
    const int32_t j = (i + 1) < n ? (i + 1) : 0;
    const float q = px[i] * py[j] - px[j] * py[i];
    a += q;
    cx += q * (px[i] + px[j]);
    cy += q * (py[i] + py[j]);
  }
  if (std::fabs(a) > 1e-6f) {
    const float inv = 1.f / (3.f * a);
    cx *= inv;
    cy *= inv;
  } else {
    cx = px[0];
    cy = py[0];
  }
  float ang[8];
  bool avail[8];
  for (int32_t i = 0; i < n; ++i) {
    ang[i] = std::atan2(py[i] - cy, px[i] - cx);
    avail[i] = true;
  }
  avail[i0] = false;
  out[0] = i0;
  for (int32_t j = 1; j < 4; ++j) {
    float target = static_cast<float>(j) * (0.5f * kPi) + ang[i0];
    if (target > kPi)
      target -= 2.f * kPi;
    float best_diff = 1e9f;
    int32_t best = i0;
    for (int32_t i = 0; i < n; ++i) {
      if (!avail[i])
        continue;
      float diff = std::fabs(ang[i] - target);
      if (diff > kPi)
        diff = 2.f * kPi - diff;
      if (diff < best_diff) {
        best_diff = diff;
        best = i;
      }
    }
    avail[best] = false;
    out[j] = best;
  }
}

RSC_HD inline void clip_face_face(const Sat &sat, const Box &ba, const Box &bb,
                                  Manifold &out) {
  const bool ref_is_a = sat.axis_index < 3;
  const Box &ref = ref_is_a ? ba : bb;
  const Box &inc = ref_is_a ? bb : ba;
  const int32_t ref_axis = ref_is_a ? sat.axis_index : sat.axis_index - 3;
  Vec3 ref_normal = box_axis(ref.basis, ref_axis);
  if (dot(ref_normal, inc.center - ref.center) < 0.f)
    ref_normal = -ref_normal;

  ClipPolygon poly_a;
  ClipPolygon poly_b;
  build_incident_quad(inc, ref_normal, poly_a);
  ClipPolygon *in_poly = &poly_a;
  ClipPolygon *out_poly = &poly_b;
  for (int32_t axis = 0; axis < 3 && in_poly->count > 0; ++axis) {
    if (axis == ref_axis)
      continue;
    const Vec3 side = box_axis(ref.basis, axis);
    const float ext = half_at(ref.half, axis);
    clip_polygon_plane(*in_poly, side, dot(ref.center, side) + ext, *out_poly);
    ClipPolygon *tmp = in_poly;
    in_poly = out_poly;
    out_poly = tmp;
    if (in_poly->count == 0)
      break;
    clip_polygon_plane(*in_poly, -side, dot(ref.center, -side) + ext,
                       *out_poly);
    tmp = in_poly;
    in_poly = out_poly;
    out_poly = tmp;
  }

  const Vec3 ref_center = ref.center + ref_normal * half_at(ref.half, ref_axis);
  const Vec3 ax_u = box_axis(ref.basis, (ref_axis + 1) % 3);
  const Vec3 ax_v = box_axis(ref.basis, (ref_axis + 2) % 3);
  float depths[kMaxClipVertices];
  uint8_t verts[kMaxClipVertices];
  float px[kMaxClipVertices];
  float py[kMaxClipVertices];
  int32_t n = 0;
  int32_t deepest_idx = 0;
  float deepest_val = -1.f;
  for (int32_t i = 0; i < in_poly->count && n < 8; ++i) {
    const float depth = dot(ref_center - in_poly->v[i], ref_normal);
    if (depth < 0.f)
      continue;
    depths[n] = depth;
    verts[n] = static_cast<uint8_t>(i);
    const Vec3 rel = in_poly->v[i] - ref_center;
    px[n] = dot(rel, ax_u);
    py[n] = dot(rel, ax_v);
    if (depth > deepest_val) {
      deepest_val = depth;
      deepest_idx = n;
    }
    if (depth > out.max_pen)
      out.max_pen = depth;
    ++n;
  }
  if (n == 0) {
    out.pts[0] = {ref_center, ref_center, sat.min_axis, -sat.min_depth};
    out.count = 1;
    out.max_pen = sat.min_depth;
    return;
  }
  auto make_pt = [&](int32_t k) -> Contact {
    const Vec3 pt = in_poly->v[verts[k]];
    const float d = depths[k];
    const Vec3 on_ref = pt + ref_normal * d;
    return {ref_is_a ? on_ref : pt, ref_is_a ? pt : on_ref, sat.min_axis, -d};
  };
  if (n <= 4) {
    for (int32_t i = 0; i < n; ++i)
      out.pts[i] = make_pt(i);
    out.count = n;
    return;
  }
  int32_t kept[4];
  cull_quad_points(px, py, n, deepest_idx, kept);
  for (int32_t i = 0; i < 4; ++i)
    out.pts[i] = make_pt(kept[i]);
  out.count = 4;
}

RSC_HD inline void collide_cars(const car::State &a, const car::State &b,
                                const car::Config &cfg, float threshold,
                                Manifold &out) {
  (void)threshold;
  out.count = 0;
  out.max_pen = 0.f;
  if (a.is_demoed || b.is_demoed)
    return;
  const Box ba = make_box(a, cfg);
  const Box bb = make_box(b, cfg);
  const Sat sat = sat_box_box(ba, bb);
  if (!sat.overlap)
    return;
  if (sat.axis_index >= 6) {
    clip_edge_edge(sat, ba, bb, out);
    return;
  }
  clip_face_face(sat, ba, bb, out);
}

RSC_HD inline float bump_ground_curve(float speed_uu) {
  const car::CurvePoint pts[] = {
      {0.f, 5.f / 6.f}, {1400.f, 1100.f}, {2200.f, 1530.f}};
  return car::eval_curve(pts, speed_uu);
}

RSC_HD inline float bump_air_curve(float speed_uu) {
  const car::CurvePoint pts[] = {
      {0.f, 5.f / 6.f}, {1400.f, 1390.f}, {2200.f, 1945.f}};
  return car::eval_curve(pts, speed_uu);
}

RSC_HD inline float bump_up_curve(float speed_uu) {
  const car::CurvePoint pts[] = {
      {0.f, 2.f / 6.f}, {1400.f, 278.f}, {2200.f, 417.f}};
  return car::eval_curve(pts, speed_uu);
}

RSC_HD inline bool hit_with_bumper_pt(const car::State &bumper,
                                      bool bumper_is_a, const Contact &pt) {
  const Vec3 world_pt = bumper_is_a ? pt.point_a : pt.point_b;
  const Vec3 local_pt =
      car::apply_transposed(bumper.basis, world_pt - bumper.pos) * kBtToUu;
  return local_pt.x > kBumpMinForwardDistUu;
}

RSC_HD inline void try_car_hit(car::State &bumper, uint32_t bumper_id,
                               car::State &victim, uint32_t victim_id,
                               bool bumper_is_a, const Contact &pt,
                               Vec3 &victim_vel_cache, bool &out_bump,
                               bool &out_demo, bool allow_demo = true) {
  if (bumper.is_demoed || victim.is_demoed)
    return;
  if (bumper.car_contact_id == static_cast<int8_t>(victim_id) &&
      bumper.car_contact_cooldown > 0.f) {
    return;
  }
  const Vec3 delta = (victim.pos - bumper.pos) * kBtToUu;
  const Vec3 b_vel = bumper.vel * kBtToUu;
  const Vec3 v_vel = victim.vel * kBtToUu;
  if (!(dot(b_vel, delta) > 0.f))
    return;
  const float b_speed = length(b_vel);
  const float d_len = length(delta);
  if (b_speed < 1e-6f || d_len < 1e-6f)
    return;
  const Vec3 vel_dir = b_vel * (1.f / b_speed);
  const Vec3 hit_dir = delta * (1.f / d_len);
  const float closing = dot(b_vel, hit_dir);
  if (!(closing > dot(v_vel, vel_dir)))
    return;
  if (!hit_with_bumper_pt(bumper, bumper_is_a, pt))
    return;

  bumper.car_contact_id = static_cast<int8_t>(victim_id);
  bumper.car_contact_cooldown = kBumpCooldownTime;
  if (allow_demo && bumper.is_supersonic) {
    victim.is_demoed = true;
    victim.demo_respawn_timer = kDemoRespawnTime;
    out_demo = true;
    return;
  }
  const float fwd_scale = victim.is_on_ground ? bump_ground_curve(closing)
                                              : bump_air_curve(closing);
  const Vec3 up_dir =
      victim.is_on_ground ? car::up(victim) : Vec3{0.f, 0.f, 1.f};
  const Vec3 imp_uu = vel_dir * fwd_scale + up_dir * bump_up_curve(closing);
  victim_vel_cache += imp_uu * kUuToBt;
  out_bump = true;
}

RSC_HD inline void respawn_car(car::State &s, bool is_blue, uint32_t seed) {
  const float xs[4] = {2688.f, 2304.f, -2304.f, -2688.f};
  const uint32_t slot = seed & 3u;
  const float sign = is_blue ? 1.f : -1.f;
  const Vec3 pos_uu = {xs[slot] * sign, -4608.f * sign, 36.f};
  const car::Mat3 blue_rot = {
      {0.f, 1.f, 0.f}, {-1.f, 0.f, 0.f}, {0.f, 0.f, 1.f}};
  const car::Mat3 orange_rot = {
      {0.f, -1.f, 0.f}, {1.f, 0.f, 0.f}, {0.f, 0.f, 1.f}};
  car::State fresh;
  fresh.pos = pos_uu * kUuToBt;
  fresh.basis = is_blue ? blue_rot : orange_rot;
  fresh.boost = 100.f / 3.f;
  fresh.last_extra_tick = s.last_extra_tick;
  s = fresh;
}

} // namespace rsc::carcar
