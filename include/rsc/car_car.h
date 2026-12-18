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

RSC_HD inline Vec3 box_axis(const car::Mat3& m, int32_t i) {
  return i == 0 ? m.c0 : (i == 1 ? m.c1 : m.c2);
}

RSC_HD inline float half_at(Vec3 h, int32_t i) {
  return i == 0 ? h.x : (i == 1 ? h.y : h.z);
}

RSC_HD inline Box make_box(const car::State& s, const car::Config& cfg) {
  const car::BoxDims d = car::box_dims(cfg);
  return {s.pos + car::apply(s.basis, cfg.hitbox_offset * kUuToBt), s.basis,
          d.core + Vec3{d.margin, d.margin, d.margin}};
}

RSC_HD inline void test_cross_axis(Vec3 axis, const Box& a, const Box& b,
                                   int32_t index, Sat& res) {
  const float len2 = length2(axis);
  if (len2 < 1e-12f) return;
  axis = axis * (1.f / std::sqrt(len2));
  const Vec3 la = car::apply_transposed(a.basis, axis);
  const Vec3 lb = car::apply_transposed(b.basis, axis);
  const float ra = a.half.x * std::fabs(la.x) + a.half.y * std::fabs(la.y) +
                   a.half.z * std::fabs(la.z);
  const float rb = b.half.x * std::fabs(lb.x) + b.half.y * std::fabs(lb.y) +
                   b.half.z * std::fabs(lb.z);
  const float ca = dot(a.center, axis);
  const float cb = dot(b.center, axis);
  const float d_ab = (ca + ra) - (cb - rb);
  const float d_ba = (cb + rb) - (ca - ra);
  if (d_ab < 0.f || d_ba < 0.f) {
    res.overlap = false;
    return;
  }
  const float depth = fminf(d_ab, d_ba);
  if (depth * 1.05f >= res.min_depth) return;
  res.min_depth = depth;
  res.min_axis = d_ab < d_ba ? -axis : axis;
  res.axis_index = index;
}

RSC_HD inline Sat sat_box_box(const Box& a, const Box& b) {
  Sat res;
  const Vec3 delta = b.center - a.center;
  float align[3][3];
  for (int32_t i = 0; i < 3; ++i) {
    const Vec3 ai = box_axis(a.basis, i);
    for (int32_t j = 0; j < 3; ++j) {
      align[i][j] = std::fabs(dot(ai, box_axis(b.basis, j)));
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
  for (int32_t i = 0; i < 3; ++i) {
    for (int32_t j = 0; j < 3; ++j) {
      test_cross_axis(cross(box_axis(a.basis, i), box_axis(b.basis, j)), a, b,
                      6 + 3 * i + j, res);
      if (!res.overlap) return res;
    }
  }
  return res;
}

RSC_HD inline void build_incident_quad(const Box& box, Vec3 ref_normal,
                                       ClipPolygon& poly) {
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

RSC_HD inline void clip_edge_edge(const Sat& sat, const Box& a, const Box& b,
                                  Manifold& out) {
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

RSC_HD RSC_NOINLINE inline void collide_cars(const car::State& a,
                                             const car::State& b,
                                             const car::Config& cfg,
                                             float threshold, Manifold& out) {
  out.count = 0;
  out.max_pen = 0.f;
  if (a.is_demoed || b.is_demoed) return;
  const Box ba = make_box(a, cfg);
  const Box bb = make_box(b, cfg);
  const Sat sat = sat_box_box(ba, bb);
  if (!sat.overlap) return;
  if (sat.axis_index >= 6) {
    clip_edge_edge(sat, ba, bb, out);
    return;
  }
  const bool ref_is_a = sat.axis_index < 3;
  const Box& ref = ref_is_a ? ba : bb;
  const Box& inc = ref_is_a ? bb : ba;
  const int32_t ref_axis = ref_is_a ? sat.axis_index : sat.axis_index - 3;
  Vec3 ref_normal = box_axis(ref.basis, ref_axis);
  if (dot(ref_normal, inc.center - ref.center) < 0.f) ref_normal = -ref_normal;

  ClipPolygon poly_a;
  ClipPolygon poly_b;
  build_incident_quad(inc, ref_normal, poly_a);
  ClipPolygon* in_poly = &poly_a;
  ClipPolygon* out_poly = &poly_b;
  for (int32_t axis = 0; axis < 3 && in_poly->count > 0; ++axis) {
    if (axis == ref_axis) continue;
    const Vec3 side = box_axis(ref.basis, axis);
    const float ext = half_at(ref.half, axis);
    clip_polygon_plane(*in_poly, side, dot(ref.center, side) + ext, *out_poly);
    ClipPolygon* tmp = in_poly;
    in_poly = out_poly;
    out_poly = tmp;
    if (in_poly->count == 0) break;
    clip_polygon_plane(*in_poly, -side, dot(ref.center, -side) + ext,
                       *out_poly);
    tmp = in_poly;
    in_poly = out_poly;
    out_poly = tmp;
  }

  const Vec3 ref_center = ref.center + ref_normal * half_at(ref.half, ref_axis);
  int32_t deepest_idx = -1;
  float deepest_val = -1.f;
  for (int32_t i = 0; i < in_poly->count; ++i) {
    const float depth = dot(ref_center - in_poly->v[i], ref_normal);
    if (depth > deepest_val) {
      deepest_val = depth;
      deepest_idx = i;
    }
  }
  for (int32_t i = 0; i < in_poly->count; ++i) {
    const float depth = dot(ref_center - in_poly->v[i], ref_normal);
    if (!(depth > 0.f)) continue;
    const Vec3 on_ref = in_poly->v[i] + ref_normal * depth;
    const Vec3 pa = ref_is_a ? on_ref : in_poly->v[i];
    const Vec3 pb = ref_is_a ? in_poly->v[i] : on_ref;
    if (out.count < 4) {
      out.pts[out.count++] = {pa, pb, sat.min_axis, -depth};
    } else if (i == deepest_idx) {
      out.pts[0] = {pa, pb, sat.min_axis, -depth};
    }
    if (depth > out.max_pen) out.max_pen = depth;
  }
  if (out.count == 0) {
    out.pts[0] = {ref_center, ref_center, sat.min_axis, -sat.min_depth};
    out.count = 1;
    out.max_pen = sat.min_depth;
  }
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

RSC_HD inline bool hit_with_bumper_pt(const car::State& bumper,
                                      bool bumper_is_a, const Contact& pt) {
  const Vec3 world_pt = bumper_is_a ? pt.point_a : pt.point_b;
  const Vec3 local_pt =
      car::apply_transposed(bumper.basis, world_pt - bumper.pos) * kBtToUu;
  return local_pt.x > kBumpMinForwardDistUu;
}

RSC_HD inline void try_car_hit(car::State& bumper, uint32_t bumper_id,
                               car::State& victim, uint32_t victim_id,
                               bool bumper_is_a, const Contact& pt,
                               Vec3& victim_vel_cache, bool& out_bump,
                               bool& out_demo) {
  if (bumper.is_demoed || victim.is_demoed) return;
  if (bumper.car_contact_id == victim_id && bumper.car_contact_cooldown > 0.f) {
    return;
  }
  const Vec3 delta = (victim.pos - bumper.pos) * kBtToUu;
  const Vec3 b_vel = bumper.vel * kBtToUu;
  const Vec3 v_vel = victim.vel * kBtToUu;
  if (!(dot(b_vel, delta) > 0.f)) return;
  const float b_speed = length(b_vel);
  const float d_len = length(delta);
  if (b_speed < 1e-6f || d_len < 1e-6f) return;
  const Vec3 vel_dir = b_vel * (1.f / b_speed);
  const Vec3 hit_dir = delta * (1.f / d_len);
  const float closing = dot(b_vel, hit_dir);
  if (!(closing > dot(v_vel, vel_dir))) return;
  if (!hit_with_bumper_pt(bumper, bumper_is_a, pt)) return;

  bumper.car_contact_id = victim_id;
  bumper.car_contact_cooldown = kBumpCooldownTime;
  if (bumper.is_supersonic) {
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

RSC_HD inline void respawn_car(car::State& s, bool is_blue, uint32_t seed) {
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

}  // namespace rsc::carcar
