#pragma once

#include "rsc/arena_view.h"
#include "rsc/ball_contacts.h"
#include "rsc/hd.h"
#include "rsc/vec3.h"

namespace rsc::ball {

RSC_HD inline Vec3 nearest_on_segment(Vec3 p, Vec3 l0, Vec3 l1) {
  const Vec3 delta = l1 - l0;
  if (length2(delta) < kSimdEpsilon * kSimdEpsilon) return l0;
  float t = dot(p - l0, delta) / dot(delta, delta);
  t = t < 0.f ? 0.f : (t > 1.f ? 1.f : t);
  return l0 + delta * t;
}

RSC_HD inline float signed_angle(Vec3 ref0, Vec3 ref1, Vec3 swing) {
  return std::atan2(dot(swing, ref0), dot(swing, ref1));
}

RSC_HD inline bool clamp_normal(Vec3 edge, Vec3 tri_n, Vec3 local_n,
                                float corrected, Vec3& clamped) {
  const Vec3 edge_cross = normalized(cross(edge, tri_n));
  const float cur = signed_angle(edge_cross, tri_n, local_n);
  if ((corrected < 0.f && cur < corrected) ||
      (corrected >= 0.f && cur > corrected)) {
    clamped =
        quat_matrix_rotate(quat_axis_angle(edge, corrected - cur), local_n);
    return true;
  }
  return false;
}

struct EdgeSlot {
  Vec3 l0;
  Vec3 l1;
  float angle;
  int32_t convex_flag;
  int32_t swap_flag;
};

RSC_HD inline void edge_slots(const Tri& t, const EdgeInfo& info,
                              EdgeSlot out[3]) {
  out[0] = {t.a, t.b, info.v0v1, kEdgeV0V1Convex, kEdgeV0V1SwapB};
  out[1] = {t.b, t.c, info.v1v2, kEdgeV1V2Convex, kEdgeV1V2SwapB};
  out[2] = {t.c, t.a, info.v2v0, kEdgeV2V0Convex, kEdgeV2V0SwapB};
}

RSC_HD inline void set_normal(ContactPoint& cp, Vec3 n) {
  cp.normal = n;
  cp.world_b = cp.world_a - cp.normal * cp.dist;
}

RSC_HD inline bool adjust_on_edge(ContactPoint& cp, const EdgeSlot& e,
                                  Vec3 tri_n, Vec3 local_n, Vec3 clamp_n,
                                  int32_t flags) {
  const Vec3 edge = e.l0 - e.l1;
  if (e.angle == 0.f) return true;
  const float swap = (flags & e.convex_flag) ? 1.f : -1.f;
  const Vec3 n_a = swap * tri_n;
  Vec3 computed_b = quat_rotate(quat_axis_angle(edge, e.angle), tri_n);
  if (flags & e.swap_flag) computed_b = computed_b * -1.f;
  const Vec3 n_b = swap * computed_b;
  if (dot(local_n, n_a) < 0.f && dot(local_n, n_b) < 0.f) return true;

  Vec3 clamped;
  if (clamp_normal(edge, swap * tri_n, clamp_n, e.angle, clamped) &&
      dot(clamped, tri_n) > 0.f) {
    set_normal(cp, clamped);
  }
  return false;
}

RSC_HD inline void adjust_internal_edge(ContactPoint& cp, const Tri& t,
                                        const EdgeInfo& info) {
  if (!info.present) return;
  const Vec3 tri_n = normalized(cross(t.b - t.a, t.c - t.a));
  const Vec3 contact = cp.world_b;
  const Vec3 local_n = normalized(cp.normal);
  EdgeSlot slots[3];
  edge_slots(t, info, slots);

  int32_t best = -1;
  float best_dist = 1e18f;
  for (int32_t i = 0; i < 3; ++i) {
    if (!(std::fabs(slots[i].angle) < kTwoPi)) continue;
    const float len =
        length(contact - nearest_on_segment(contact, slots[i].l0, slots[i].l1));
    if (len < best_dist) {
      best = i;
      best_dist = len;
    }
  }
  if (best < 0 || !(best_dist < kEdgeDistanceThreshold)) return;

  const Vec3 clamp_n = best == 0 ? local_n : cp.normal;
  const bool concave =
      adjust_on_edge(cp, slots[best], tri_n, local_n, clamp_n, info.flags);
  if (!concave) return;
  if (dot(tri_n, local_n) < 0.f) return;
  set_normal(cp, tri_n);
}

}  // namespace rsc::ball
