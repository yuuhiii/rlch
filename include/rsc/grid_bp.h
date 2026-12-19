#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "rsc/arena_geom.h"
#include "rsc/grid_view.h"
#include "rsc/units.h"

namespace rsc {

struct ArenaGrid {
  std::vector<uint32_t> cell_offsets;
  std::vector<uint16_t> cell_tris;
  std::vector<int32_t> mesh_tri_offsets;
  Vec3 min_pos;
  Vec3 inv_cell;
  int32_t nx = kGridX;
  int32_t ny = kGridY;
  int32_t nz = kGridZ;
  int32_t num_meshes = 0;

  GridView view() const {
    GridView v;
    v.min_pos = min_pos;
    v.inv_cell = inv_cell;
    v.nx = nx;
    v.ny = ny;
    v.nz = nz;
    v.num_meshes = num_meshes;
    v.cell_offsets = cell_offsets.data();
    v.cell_tris = cell_tris.data();
    v.mesh_tri_offsets = mesh_tri_offsets.data();
    return v;
  }
};

inline bool grid_tri_box_overlap(Vec3 a, Vec3 b, Vec3 c, Vec3 blo, Vec3 bhi) {
  const Vec3 center = (blo + bhi) * 0.5f;
  const Vec3 h = (bhi - blo) * 0.5f;
  const Vec3 v0 = a - center;
  const Vec3 v1 = b - center;
  const Vec3 v2 = c - center;
  if (std::min({v0.x, v1.x, v2.x}) > h.x ||
      std::max({v0.x, v1.x, v2.x}) < -h.x) {
    return false;
  }
  if (std::min({v0.y, v1.y, v2.y}) > h.y ||
      std::max({v0.y, v1.y, v2.y}) < -h.y) {
    return false;
  }
  if (std::min({v0.z, v1.z, v2.z}) > h.z ||
      std::max({v0.z, v1.z, v2.z}) < -h.z) {
    return false;
  }
  const Vec3 e0 = v1 - v0;
  const Vec3 e1 = v2 - v1;
  const Vec3 e2 = v0 - v2;
  auto sep = [&](Vec3 ax) {
    const float p0 = dot(ax, v0);
    const float p1 = dot(ax, v1);
    const float p2 = dot(ax, v2);
    const float r = h.x * std::fabs(ax.x) + h.y * std::fabs(ax.y) +
                    h.z * std::fabs(ax.z);
    return std::min({p0, p1, p2}) > r || std::max({p0, p1, p2}) < -r;
  };
  if (sep(cross(e0, e1)))
    return false;
  const Vec3 edges[3] = {e0, e1, e2};
  for (int32_t i = 0; i < 3; ++i) {
    const Vec3 &e = edges[i];
    if (sep({0.f, -e.z, e.y}) || sep({e.z, 0.f, -e.x}) ||
        sep({-e.y, e.x, 0.f})) {
      return false;
    }
  }
  return true;
}

inline ArenaGrid build_arena_grid(const ArenaGeom& geom) {
  constexpr float kPadBt = 1e-3f;
  Vec3 lo_bound = Vec3{-4200.f, -6050.f, -50.f} * kUuToBt;
  Vec3 hi_bound = Vec3{4200.f, 6050.f, 2100.f} * kUuToBt;
  const Vec3 pad = {kPadBt, kPadBt, kPadBt};
  for (const Tri &t : geom.tris) {
    lo_bound = vmin(lo_bound, vmin(vmin(t.a, t.b), t.c) - pad);
    hi_bound = vmax(hi_bound, vmax(vmax(t.a, t.b), t.c) + pad);
  }

  ArenaGrid out;
  out.min_pos = lo_bound;
  const Vec3 span = hi_bound - lo_bound;
  out.inv_cell = {static_cast<float>(out.nx) / span.x,
                  static_cast<float>(out.ny) / span.y,
                  static_cast<float>(out.nz) / span.z};
  const Vec3 cell = {span.x / static_cast<float>(out.nx),
                     span.y / static_cast<float>(out.ny),
                     span.z / static_cast<float>(out.nz)};
  out.num_meshes = static_cast<int32_t>(geom.meshes.size());
  out.mesh_tri_offsets.resize(static_cast<size_t>(out.num_meshes + 1), 0);
  for (int32_t m = 0; m < out.num_meshes; ++m) {
    const int32_t s_first = geom.meshes[m].first_subtree;
    const int32_t s_last = geom.meshes[m].last_subtree;
    out.mesh_tri_offsets[m] =
        s_first < s_last ? geom.subtrees[s_first].first : 0;
    out.mesh_tri_offsets[m + 1] = s_first < s_last
                                      ? geom.subtrees[s_last - 1].last
                                      : out.mesh_tri_offsets[m];
  }

  const int32_t ncells = out.nx * out.ny * out.nz;
  std::vector<std::vector<uint16_t>> buckets(static_cast<size_t>(ncells));
  const GridView v = out.view();

  for (size_t i = 0; i < geom.tris.size(); ++i) {
    const Tri& t = geom.tris[i];
    const Vec3 tlo = vmin(vmin(t.a, t.b), t.c) - pad;
    const Vec3 thi = vmax(vmax(t.a, t.b), t.c) + pad;
    int32_t c0[3];
    int32_t c1[3];
    grid_cell_bounds(v, tlo, thi, c0, c1);
    for (int32_t z = c0[2]; z <= c1[2]; ++z) {
      for (int32_t y = c0[1]; y <= c1[1]; ++y) {
        for (int32_t x = c0[0]; x <= c1[0]; ++x) {
          const Vec3 blo =
              lo_bound + Vec3{static_cast<float>(x) * cell.x,
                              static_cast<float>(y) * cell.y,
                              static_cast<float>(z) * cell.z} -
              pad;
          const Vec3 bhi = blo + cell + pad * 2.f;
          if (!grid_tri_box_overlap(t.a, t.b, t.c, blo, bhi))
            continue;
          buckets[static_cast<size_t>(grid_flat(v, x, y, z))].push_back(
              static_cast<uint16_t>(i));
        }
      }
    }
  }

  out.cell_offsets.resize(static_cast<size_t>(ncells + 1), 0u);
  size_t total = 0;
  for (int32_t c = 0; c < ncells; ++c) {
    total += buckets[static_cast<size_t>(c)].size();
    out.cell_offsets[static_cast<size_t>(c + 1)] = static_cast<uint32_t>(total);
  }
  out.cell_tris.reserve(total);
  for (int32_t c = 0; c < ncells; ++c) {
    const auto& b = buckets[static_cast<size_t>(c)];
    out.cell_tris.insert(out.cell_tris.end(), b.begin(), b.end());
  }
  return out;
}

}  // namespace rsc
