#pragma once

#include <cstdint>

#include "rsc/hd.h"
#include "rsc/vec3.h"

namespace rsc {

struct QBox {
  uint16_t lo[3];
  uint16_t hi[3];
};

struct SubtreeRange {
  QBox box;
  int32_t first;
  int32_t last;
};

struct MeshQuant {
  Vec3 lo;
  Vec3 hi;
  Vec3 scale;
  int32_t first_subtree;
  int32_t last_subtree;
};

RSC_HD inline void quantize_point(Vec3 p, Vec3 lo, Vec3 scale, bool is_max,
                                  uint16_t* out) {
  const Vec3 v = mul(p - lo, scale);
  const float c[3] = {v.x, v.y, v.z};
  for (int32_t i = 0; i < 3; ++i) {
    out[i] = is_max
                 ? static_cast<uint16_t>(static_cast<uint16_t>(c[i] + 1.f) | 1)
                 : static_cast<uint16_t>(static_cast<uint16_t>(c[i]) & 0xfffe);
  }
}

RSC_HD inline QBox quantize_clamped(const MeshQuant& q, Vec3 lo, Vec3 hi) {
  QBox b;
  quantize_point(vmin(vmax(lo, q.lo), q.hi), q.lo, q.scale, false, b.lo);
  quantize_point(vmin(vmax(hi, q.lo), q.hi), q.lo, q.scale, true, b.hi);
  return b;
}

RSC_HD inline bool qbox_overlap(const QBox& a, const QBox& b) {
  return !(a.lo[0] > b.hi[0] || a.hi[0] < b.lo[0] || a.lo[2] > b.hi[2] ||
           a.hi[2] < b.lo[2] || a.lo[1] > b.hi[1] || a.hi[1] < b.lo[1]);
}

template <typename Fn>
RSC_HD inline void walk_mesh_leaves(const MeshQuant& q,
                                    const SubtreeRange* subtrees,
                                    const QBox* leaves, Vec3 lo, Vec3 hi,
                                    Fn&& fn) {
  const QBox query = quantize_clamped(q, lo, hi);
  for (int32_t s = q.first_subtree; s < q.last_subtree; ++s) {
    const SubtreeRange& range = subtrees[s];
    if (!qbox_overlap(query, range.box)) continue;
    for (int32_t i = range.first; i < range.last; ++i) {
      if (qbox_overlap(query, leaves[i])) fn(i);
    }
  }
}

}  // namespace rsc
