#pragma once

#include <cstdint>

#include "rsc/arena_view.h"
#include "rsc/broadphase_view.h"
#include "rsc/car_mesh.h"
#include "rsc/grid_view.h"

namespace rsc::world {

constexpr int32_t kTriBatch = 32;

struct TriBatch {
  uint16_t ids[kTriBatch];
  int32_t count = 0;
  bool full = false;
};

RSC_HD inline void insert_tri(TriBatch &batch, int32_t tri) {
  int32_t at = batch.count;
  while (at > 0 && batch.ids[at - 1] > tri)
    --at;
  if (at > 0 && batch.ids[at - 1] == tri)
    return;
  if (batch.count == kTriBatch) {
    batch.full = true;
    if (at == kTriBatch)
      return;
    --batch.count;
  }
  for (int32_t i = batch.count; i > at; --i)
    batch.ids[i] = batch.ids[i - 1];
  batch.ids[at] = static_cast<uint16_t>(tri);
  ++batch.count;
}

struct CarBox {
  Vec3 center;
  Vec3 lo;
  Vec3 hi;
};

struct CarGather : CarBox {
  uint32_t statics = 0;
  ZoneSpan span;
  int32_t first_tri = 0;
  int32_t scan_mesh = 0;
  int32_t open_mesh = -1;
  bool searching = false;
  TriBatch batch;
  CarTriManifold manifold;
};

struct TriTouch {
  int32_t car = 0;
  int32_t slot = 0;
  int32_t tri = 0;
  Vec3 q[3];
  SatResult sat;
};

RSC_HD inline void push_contact(CarContacts &list, const CarContact &contact) {
  if (list.count < kMaxCarContacts) {
    list.pts[list.count++] = contact;
  } else {
    ++list.overflow;
  }
}

RSC_HD inline void flush_manifold(CarGather &g, CarContacts &list) {
  for (int32_t i = 0; i < g.manifold.count; ++i) {
    push_contact(list, g.manifold.pts[i]);
  }
  g.manifold.count = 0;
}

RSC_HD inline CarBox padded_box(const car::State &s, const car::Config &cfg,
                                float threshold, Vec3 &lo, Vec3 &hi) {
  CarBox box;
  box.center = s.pos + car::apply(s.basis, cfg.hitbox_offset * kUuToBt);
  car::aabb(s, cfg, lo, hi);
  const Vec3 pad = {threshold, threshold, threshold};
  box.lo = lo - pad;
  box.hi = hi + pad;
  return box;
}

RSC_HD inline void begin_gather(const car::State &s, const car::Config &cfg,
                                const ArenaView &arena,
                                const BroadphaseView &bp, float threshold,
                                CarGather &g, Vec3 &lo, Vec3 &hi) {
  static_cast<CarBox &>(g) = padded_box(s, cfg, threshold, lo, hi);
  if (has_zones(arena.zones)) {
    g.span = zone_span(arena.zones.car, g.center);
    g.searching = g.span.at < g.span.end;
    g.statics = near_planes(g.lo, g.hi) << bp.num_meshes;
    return;
  }
  uint8_t pairs[kMaxStatics];
  const int32_t num_pairs = find_pairs(bp, g.lo, g.hi, pairs);
  for (int32_t slot = 0; slot < num_pairs; ++slot) {
    g.statics |= 1u << pairs[slot];
    if (pairs[slot] < bp.num_meshes)
      g.searching = true;
  }
  int32_t c0[3];
  int32_t c1[3];
  if (grid_cell_bounds(arena.grid, g.lo, g.hi, c0, c1) > kMaxMergeCells) {
    g.searching = false;
  }
}

RSC_HD inline void to_box_frame(const car::State &s, Vec3 center,
                                const Tri &tri, Vec3 q[3]) {
  q[0] = car::apply_transposed(s.basis, tri.a - center);
  q[1] = car::apply_transposed(s.basis, tri.b - center);
  q[2] = car::apply_transposed(s.basis, tri.c - center);
}

RSC_HD inline bool near_car(const car::State &s, const Tri &tri, Vec3 core,
                            float max_gap, const CarBox &g) {
  const Vec3 eps = {1e-4f, 1e-4f, 1e-4f};
  const Vec3 tlo = vmin(vmin(tri.a, tri.b), tri.c);
  const Vec3 thi = vmax(vmax(tri.a, tri.b), tri.c);
  if (!boxes_overlap(tlo, thi, g.lo - eps, g.hi + eps))
    return false;
  Vec3 q[3];
  to_box_frame(s, g.center, tri, q);
  const Vec3 lmin = vmin(vmin(q[0], q[1]), q[2]);
  const Vec3 lmax = vmax(vmax(q[0], q[1]), q[2]);
  return !(aabb_box_dist2(core, lmin, lmax) > max_gap * max_gap + 1e-6f);
}

RSC_HD inline void collect_zone_tris(const car::State &s,
                                     const ArenaView &arena, Vec3 core,
                                     float max_gap, CarGather &g) {
  while (g.span.at < g.span.end && g.batch.count < kTriBatch) {
    const uint16_t tri_idx = arena.zones.car.tris[g.span.at++];
    if (near_car(s, arena.tris[tri_idx], core, max_gap, g))
      g.batch.ids[g.batch.count++] = tri_idx;
  }
  g.batch.full = g.span.at < g.span.end;
}

RSC_HD inline void collect_tris(const car::State &s, const ArenaView &arena,
                                Vec3 core, float max_gap, CarGather &g) {
  g.batch.count = 0;
  g.batch.full = false;
  if (has_zones(arena.zones)) {
    collect_zone_tris(s, arena, core, max_gap, g);
    return;
  }
  for_grid_aabb_unordered(arena.grid, g.lo, g.hi, [&](int32_t tri_idx) {
    if (tri_idx < g.first_tri)
      return;
    const Tri &tri = arena.tris[tri_idx];
    if (is_flat_plane_tri(tri) || !near_car(s, tri, core, max_gap, g))
      return;
    insert_tri(g.batch, tri_idx);
  });
}

RSC_HD inline bool test_tri(const car::State &s, const ArenaView &arena,
                            Vec3 core, float max_gap, CarGather &g,
                            int32_t tri_idx, TriTouch &touch) {
  if (!has_zones(arena.zones)) {
    while (tri_idx >= arena.grid.mesh_tri_offsets[g.scan_mesh + 1]) {
      ++g.scan_mesh;
    }
    if ((g.statics & (1u << g.scan_mesh)) == 0u)
      return false;
  }
  touch.tri = tri_idx;
  to_box_frame(s, g.center, arena.tris[tri_idx], touch.q);
  touch.sat = sat_box_triangle(core, touch.q, max_gap);
  return touch.sat.overlap;
}

RSC_HD inline bool next_touch(const car::State *cars, int32_t num_cars,
                              const ArenaView &arena, Vec3 core, float max_gap,
                              CarGather *gathers, TriTouch &touch) {
  while (touch.car < num_cars) {
    CarGather &g = gathers[touch.car];
    if (!g.searching || touch.slot >= g.batch.count) {
      ++touch.car;
      touch.slot = 0;
      continue;
    }
    const int32_t tri_idx = g.batch.ids[touch.slot++];
    if (test_tri(cars[touch.car], arena, core, max_gap, g, tri_idx, touch)) {
      return true;
    }
  }
  return false;
}

RSC_HD inline void add_touch(const car::State &s, const ArenaView &arena,
                             const car::BoxDims &d, float threshold,
                             const TriTouch &touch, CarGather &g,
                             CarContacts &list) {
  while (touch.tri >= arena.grid.mesh_tri_offsets[g.scan_mesh + 1]) {
    ++g.scan_mesh;
  }
  if (g.open_mesh != g.scan_mesh) {
    flush_manifold(g, list);
    g.open_mesh = g.scan_mesh;
  }
  const Tri &tri = arena.tris[touch.tri];
  const EdgeInfo &edge = arena.edges[touch.tri];
  if (touch.sat.separated) {
    add_separated_contact(g.manifold, s, g.center, d.core, d.margin, touch.q,
                          tri, edge, threshold);
  } else {
    add_pen_contact(g.manifold, s, g.center, d.core, d.margin, touch.q, tri,
                    edge, touch.sat, threshold);
  }
}

RSC_HD inline bool finish_batches(CarGather *gathers, int32_t num_cars) {
  bool more = false;
  for (int32_t k = 0; k < num_cars; ++k) {
    CarGather &g = gathers[k];
    if (!g.searching)
      continue;
    g.searching = g.batch.full;
    if (!g.searching)
      continue;
    g.first_tri = g.batch.ids[kTriBatch - 1] + 1;
    more = true;
  }
  return more;
}

#if !defined(__CUDACC__)
inline bool grid_covers_car(const car::State &s, const car::Config &cfg,
                            const ArenaView &arena, float threshold) {
  if (has_zones(arena.zones))
    return true;
  if (arena.grid.cell_offsets == nullptr)
    return false;
  Vec3 lo;
  Vec3 hi;
  car::aabb(s, cfg, lo, hi);
  const Vec3 pad = {threshold, threshold, threshold};
  int32_t c0[3];
  int32_t c1[3];
  return grid_cell_bounds(arena.grid, lo - pad, hi + pad, c0, c1) <=
         kMaxMergeCells;
}
#endif

template <int32_t MaxC>
RSC_HD inline void gather_cars_world(const car::State *cars, int32_t num_cars,
                                     const car::Config &cfg,
                                     const ArenaView &arena,
                                     const BroadphaseView &bp,
                                     CarContacts *lists, Vec3 *lo, Vec3 *hi) {
  const float threshold = car_breaking_threshold(cfg);
  const car::BoxDims d = car::box_dims(cfg);
  const float max_gap = d.margin + threshold;
#if !defined(__CUDACC__)
  bool covered = true;
  for (int32_t k = 0; k < num_cars; ++k) {
    if (cars[k].is_demoed)
      continue;
    covered = covered && grid_covers_car(cars[k], cfg, arena, threshold);
  }
  if (!covered) {
    for (int32_t k = 0; k < num_cars; ++k) {
      if (cars[k].is_demoed)
        continue;
      gather_car_world(cars[k], cfg, arena, bp, lists[k], &lo[k], &hi[k]);
    }
    return;
  }
#endif
  CarGather gathers[MaxC];
  RSC_NO_UNROLL
  for (int32_t k = 0; k < num_cars; ++k) {
    if (cars[k].is_demoed)
      continue;
    begin_gather(cars[k], cfg, arena, bp, threshold, gathers[k], lo[k], hi[k]);
  }
  do {
    RSC_NO_UNROLL
    for (int32_t k = 0; k < num_cars; ++k) {
      if (gathers[k].searching) {
        collect_tris(cars[k], arena, d.core, max_gap, gathers[k]);
      }
    }
    TriTouch touch;
    while (next_touch(cars, num_cars, arena, d.core, max_gap, gathers, touch)) {
      const int32_t k = touch.car;
      add_touch(cars[k], arena, d, threshold, touch, gathers[k], lists[k]);
    }
  } while (finish_batches(gathers, num_cars));
  RSC_NO_UNROLL
  for (int32_t k = 0; k < num_cars; ++k) {
    if (cars[k].is_demoed)
      continue;
    flush_manifold(gathers[k], lists[k]);
    RSC_NO_UNROLL
    for (int32_t p = 0; p < kNumPlanes; ++p) {
      if ((gathers[k].statics & (1u << (bp.num_meshes + p))) == 0u)
        continue;
      CarContact contact;
      if (plane_contact(cars[k], cfg, p, threshold, contact)) {
        push_contact(lists[k], contact);
      }
    }
  }
}

} // namespace rsc::world
