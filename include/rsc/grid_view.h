#pragma once

#include <cstdint>

#include "rsc/hd.h"
#include "rsc/vec3.h"

namespace rsc {

constexpr int32_t kGridX = 48;
constexpr int32_t kGridY = 48;
constexpr int32_t kGridZ = 10;
constexpr int32_t kMaxMergeCells = 8;

struct GridView {
  Vec3 min_pos;
  Vec3 inv_cell;
  int32_t nx = kGridX;
  int32_t ny = kGridY;
  int32_t nz = kGridZ;
  int32_t num_meshes = 0;
  const uint32_t *cell_offsets = nullptr;
  const uint16_t *cell_tris = nullptr;
  const int32_t *mesh_tri_offsets = nullptr;
};

RSC_HD inline int32_t grid_clamp(float v, float lo, float inv, int32_t hi) {
  const int32_t idx = static_cast<int32_t>((v - lo) * inv);
  return idx < 0 ? 0 : (idx > hi ? hi : idx);
}

RSC_HD inline int32_t grid_flat(const GridView &g, int32_t x, int32_t y,
                                int32_t z) {
  return (z * g.ny + y) * g.nx + x;
}

RSC_HD inline int32_t grid_cell_bounds(const GridView &g, Vec3 lo, Vec3 hi,
                                       int32_t c0[3], int32_t c1[3]) {
  c0[0] = grid_clamp(lo.x, g.min_pos.x, g.inv_cell.x, g.nx - 1);
  c0[1] = grid_clamp(lo.y, g.min_pos.y, g.inv_cell.y, g.ny - 1);
  c0[2] = grid_clamp(lo.z, g.min_pos.z, g.inv_cell.z, g.nz - 1);
  c1[0] = grid_clamp(hi.x, g.min_pos.x, g.inv_cell.x, g.nx - 1);
  c1[1] = grid_clamp(hi.y, g.min_pos.y, g.inv_cell.y, g.ny - 1);
  c1[2] = grid_clamp(hi.z, g.min_pos.z, g.inv_cell.z, g.nz - 1);
  return (c1[0] - c0[0] + 1) * (c1[1] - c0[1] + 1) * (c1[2] - c0[2] + 1);
}

template <typename Pred>
RSC_HD inline bool for_grid_aabb_any(const GridView &g, Vec3 lo, Vec3 hi,
                                     Pred &&pred, bool &hit) {
  hit = false;
  if (g.cell_offsets == nullptr)
    return false;
  int32_t c0[3];
  int32_t c1[3];
  grid_cell_bounds(g, lo, hi, c0, c1);
  for (int32_t z = c0[2]; z <= c1[2]; ++z) {
    for (int32_t y = c0[1]; y <= c1[1]; ++y) {
      for (int32_t x = c0[0]; x <= c1[0]; ++x) {
        const int32_t c = grid_flat(g, x, y, z);
        const uint32_t s = g.cell_offsets[c];
        const uint32_t e = g.cell_offsets[c + 1];
        for (uint32_t p = s; p < e; ++p) {
          if (pred(static_cast<int32_t>(g.cell_tris[p]))) {
            hit = true;
            return true;
          }
        }
      }
    }
  }
  return true;
}

template <typename Fn>
RSC_HD inline bool for_grid_aabb_unordered(const GridView &g, Vec3 lo, Vec3 hi,
                                           Fn &&fn) {
  if (g.cell_offsets == nullptr)
    return false;
  int32_t c0[3];
  int32_t c1[3];
  grid_cell_bounds(g, lo, hi, c0, c1);
  for (int32_t z = c0[2]; z <= c1[2]; ++z) {
    for (int32_t y = c0[1]; y <= c1[1]; ++y) {
      for (int32_t x = c0[0]; x <= c1[0]; ++x) {
        const int32_t c = grid_flat(g, x, y, z);
        const uint32_t s = g.cell_offsets[c];
        const uint32_t e = g.cell_offsets[c + 1];
        for (uint32_t p = s; p < e; ++p)
          fn(static_cast<int32_t>(g.cell_tris[p]));
      }
    }
  }
  return true;
}

RSC_HD inline uint32_t lower_bound_u16(const uint16_t *arr, uint32_t s,
                                       uint32_t e, int32_t target) {
  while (s < e) {
    const uint32_t mid = s + ((e - s) >> 1);
    if (static_cast<int32_t>(arr[mid]) < target) {
      s = mid + 1;
    } else {
      e = mid;
    }
  }
  return s;
}

template <typename Fn>
RSC_HD inline bool for_grid_range_tris(const GridView &g, int32_t first,
                                       int32_t last, Vec3 lo, Vec3 hi,
                                       Fn &&fn) {
  if (g.cell_offsets == nullptr)
    return false;
  int32_t c0[3];
  int32_t c1[3];
  const int32_t ncells = grid_cell_bounds(g, lo, hi, c0, c1);
  if (ncells > kMaxMergeCells)
    return false;
  const bool slice = (first > 0 || last < 0x7fffffff);

  uint32_t cur[kMaxMergeCells];
  uint32_t end[kMaxMergeCells];
  int32_t k = 0;
  for (int32_t z = c0[2]; z <= c1[2]; ++z) {
    for (int32_t y = c0[1]; y <= c1[1]; ++y) {
      for (int32_t x = c0[0]; x <= c1[0]; ++x) {
        const int32_t c = grid_flat(g, x, y, z);
        uint32_t s = g.cell_offsets[c];
        uint32_t e = g.cell_offsets[c + 1];
        if (slice && s < e) {
          s = lower_bound_u16(g.cell_tris, s, e, first);
          e = lower_bound_u16(g.cell_tris, s, e, last);
        }
        if (s < e) {
          cur[k] = s;
          end[k] = e;
          ++k;
        }
      }
    }
  }
  if (k == 0)
    return true;
  if (k == 1) {
    for (uint32_t p = cur[0]; p < end[0]; ++p) {
      fn(static_cast<int32_t>(g.cell_tris[p]));
    }
    return true;
  }

  int32_t prev = -1;
  while (true) {
    int32_t best = 0x7fffffff;
    for (int32_t i = 0; i < k; ++i) {
      if (cur[i] < end[i]) {
        const int32_t t = static_cast<int32_t>(g.cell_tris[cur[i]]);
        if (t < best)
          best = t;
      }
    }
    if (best == 0x7fffffff)
      break;
    if (best != prev) {
      fn(best);
      prev = best;
    }
    for (int32_t i = 0; i < k; ++i) {
      if (cur[i] < end[i] &&
          static_cast<int32_t>(g.cell_tris[cur[i]]) == best) {
        ++cur[i];
      }
    }
  }
  return true;
}

template <typename Fn>
RSC_HD inline bool for_grid_aabb_tris(const GridView &g, Vec3 lo, Vec3 hi,
                                      Fn &&fn) {
  return for_grid_range_tris(g, 0, 0x7fffffff, lo, hi, fn);
}

template <typename Fn>
RSC_HD inline bool for_grid_mesh_tris(const GridView &g, int32_t mesh_idx,
                                      Vec3 lo, Vec3 hi, Fn &&fn) {
  if (g.mesh_tri_offsets == nullptr)
    return false;
  const int32_t first = g.mesh_tri_offsets[mesh_idx];
  const int32_t last = g.mesh_tri_offsets[mesh_idx + 1];
  return for_grid_range_tris(g, first, last, lo, hi, fn);
}

} // namespace rsc
