#pragma once

#include <cstdint>

#include "rsc/hd.h"
#include "rsc/units.h"
#include "rsc/vec3.h"

namespace rsc {

constexpr int32_t kNumPlanes = 4;

RSC_HD inline Vec3 plane_point(int32_t i) {
  const Vec3 p[kNumPlanes] = {{0.f, 0.f, 0.f},
                              Vec3{0.f, 0.f, 2048.f} * kUuToBt,
                              Vec3{-4096.f, 0.f, 1024.f} * kUuToBt,
                              Vec3{4096.f, 0.f, 1024.f} * kUuToBt};
  return p[i];
}

RSC_HD inline Vec3 plane_normal(int32_t i) {
  const Vec3 n[kNumPlanes] = {
      {0.f, 0.f, 1.f}, {0.f, 0.f, -1.f}, {1.f, 0.f, 0.f}, {-1.f, 0.f, 0.f}};
  return n[i];
}
constexpr int32_t kMaxStatics = 32;
constexpr int32_t kMaxPairs = kMaxStatics;

struct BroadphaseView {
  Vec3 min_pos;
  float cell_size = 0.f;
  int32_t cells_x = 0;
  int32_t cells_y = 0;
  int32_t cells_z = 0;
  const uint32_t* cell_mask = nullptr;
  const Vec3* static_lo = nullptr;
  const Vec3* static_hi = nullptr;
  int32_t num_statics = 0;
  int32_t num_meshes = 0;
  const uint8_t* quicksort_perm = nullptr;
};

RSC_HD inline int32_t clamp_index(int32_t v, int32_t hi) {
  return v < 0 ? 0 : (v > hi ? hi : v);
}

RSC_HD inline int32_t cell_of(const BroadphaseView& bp, Vec3 pos) {
  const Vec3 f = (pos - bp.min_pos) * (1.f / bp.cell_size);
  const int32_t i = clamp_index(static_cast<int32_t>(f.x), bp.cells_x - 1);
  const int32_t j = clamp_index(static_cast<int32_t>(f.y), bp.cells_y - 1);
  const int32_t k = clamp_index(static_cast<int32_t>(f.z), bp.cells_z - 1);
  return i * bp.cells_y * bp.cells_z + j * bp.cells_z + k;
}

RSC_HD inline bool aabb_overlap(Vec3 alo, Vec3 ahi, Vec3 blo, Vec3 bhi) {
  return !(alo.x > bhi.x || ahi.x < blo.x || alo.z > bhi.z || ahi.z < blo.z ||
           alo.y > bhi.y || ahi.y < blo.y);
}

RSC_HD inline int32_t find_pairs(const BroadphaseView& bp, Vec3 lo, Vec3 hi,
                                 uint8_t* pairs) {
  const uint32_t mask = bp.cell_mask[cell_of(bp, lo)];
  int32_t n = 0;
  for (int32_t s = 0; s < bp.num_statics; ++s) {
    if (!(mask & (1u << s))) continue;
    if (aabb_overlap(lo, hi, bp.static_lo[s], bp.static_hi[s])) {
      pairs[n++] = static_cast<uint8_t>(s);
    }
  }
  return n;
}

RSC_HD inline int32_t solver_slot(const BroadphaseView& bp, int32_t count,
                                  int32_t pos) {
  return bp.quicksort_perm[count * kMaxPairs + pos];
}

}  // namespace rsc
