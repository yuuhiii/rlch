#pragma once

#ifdef RSC_TRACE_CONTACTS
#include <cstdio>
#endif

#include "rsc/arena_view.h"
#include "rsc/ball_contacts.h"
#include "rsc/ball_edges.h"
#include "rsc/ball_narrow.h"
#include "rsc/broadphase_view.h"
#include "rsc/hd.h"
#include "rsc/vec3.h"

namespace rsc::ball {

RSC_HD inline void refresh_manifold(Manifold& m, float threshold) {
  for (int32_t i = m.count - 1; i >= 0; --i) {
    ContactPoint& p = m.pts[i];
    p.dist = dot(p.world_a - p.world_b, p.normal);
  }
  for (int32_t i = m.count - 1; i >= 0; --i) {
    const ContactPoint& p = m.pts[i];
    bool remove = p.dist > threshold;
    if (!remove) {
      const Vec3 projected = p.world_a - p.normal * p.dist;
      const Vec3 diff = p.world_b - projected;
      remove = dot(diff, diff) > threshold * threshold;
    }
    if (remove) {
      if (i != m.count - 1) m.pts[i] = m.pts[m.count - 1];
      --m.count;
    }
  }
}

RSC_HD inline void append_manifold(ContactList& list, const Manifold& m) {
  for (int32_t i = 0; i < m.count; ++i) {
    if (list.count == kMaxContacts) {
      ++list.overflow;
      continue;
    }
    const ContactPoint& p = m.pts[i];
    list.pts[list.count++] = {p.world_a, p.normal, p.dist};
  }
}

RSC_HD inline void collide_triangle(const ArenaView& arena, int32_t tri,
                                    Vec3 pos, Vec3 qlo, Vec3 qhi,
                                    float threshold, Manifold& m) {
  const Tri& t = arena.tris[tri];
  if (!triangle_in_box(t, qlo, qhi)) return;
  if (plane_early_out(t, pos, threshold)) return;
  TriHit hit;
  if (!sphere_triangle(t, pos, threshold, hit)) return;
  if (hit.depth > threshold) return;
  const int32_t slot =
      add_point(m, make_point(pos, hit.normal, hit.point, hit.depth));
  adjust_internal_edge(m.pts[slot], t, arena.edges[tri]);
#ifdef RSC_TRACE_CONTACTS
  std::printf(
      "    tri=%d slot=%d raw_n(%.6f %.6f %.6f) n(%.6f %.6f %.6f) "
      "d=%.6f\n",
      arena.tri_local[tri], slot, hit.normal.x, hit.normal.y, hit.normal.z,
      m.pts[slot].normal.x, m.pts[slot].normal.y, m.pts[slot].normal.z,
      hit.depth);
#endif
}

struct GatherBoxes {
  Vec3 qlo;
  Vec3 qhi;
  Vec3 bplo;
  Vec3 bphi;
};

RSC_HD inline GatherBoxes gather_boxes(Vec3 pos) {
  const float margin = kRadius + kSphereAabbPad;
  const Vec3 ext = {margin, margin, margin};
  const Vec3 pad = {kContactBreakingDefault, kContactBreakingDefault,
                    kContactBreakingDefault};
  GatherBoxes g;
  g.qlo = pos - ext;
  g.qhi = pos + ext;
  g.bplo = g.qlo - pad;
  g.bphi = g.qhi + pad;
  return g;
}

RSC_HD inline void mesh_manifold(const ArenaView& arena, int32_t mesh, Vec3 pos,
                                 const GatherBoxes& g, float threshold,
                                 Manifold& m) {
  auto cb = [&](int32_t tri) {
    collide_triangle(arena, tri, pos, g.qlo, g.qhi, threshold, m);
  };
  if (!for_grid_mesh_tris(arena.grid, mesh, g.qlo, g.qhi, cb)) {
#if !defined(__CUDACC__)
    walk_mesh_leaves(arena.meshes[mesh], arena.subtrees, arena.leaves, g.qlo,
                     g.qhi, cb);
#endif
  }
  if (m.count > 0) refresh_manifold(m, threshold);
}

RSC_HD inline void plane_manifold(int32_t plane, Vec3 pos, float threshold,
                                  Manifold& m) {
  ContactPoint cp;
  if (sphere_plane(pos, plane_point(plane), plane_normal(plane), threshold,
                   cp)) {
    add_point(m, cp);
    refresh_manifold(m, threshold);
  }
}

constexpr int32_t kNearTris = 32;

struct NearSet {
  uint16_t tris[kNearTris];
  int32_t count = 0;
  uint32_t statics = 0;
  ZoneSpan span;
};

RSC_HD inline void find_near(const ArenaView& arena, Vec3 pos,
                             const GatherBoxes& g, float threshold,
                             NearSet& near) {
  near.span = zone_span(arena.zones.ball, pos);
  int32_t mesh = 0;
  for (uint32_t at = near.span.at; at < near.span.end; ++at) {
    const int32_t tri = arena.zones.ball.tris[at];
    const Tri& t = arena.tris[tri];
    if (!triangle_in_box(t, g.qlo, g.qhi)) continue;
    if (plane_early_out(t, pos, threshold)) continue;
    while (tri >= arena.grid.mesh_tri_offsets[mesh + 1]) ++mesh;
    near.statics |= 1u << mesh;
    if (near.count < kNearTris) {
      near.tris[near.count] = static_cast<uint16_t>(tri);
    }
    ++near.count;
  }
  near.statics |= near_planes(g.bplo, g.bphi) << arena.num_meshes;
}

RSC_HD inline void near_manifold(const ArenaView& arena, int32_t mesh, Vec3 pos,
                                 const GatherBoxes& g, float threshold,
                                 const NearSet& near, Manifold& m) {
  const int32_t first = arena.grid.mesh_tri_offsets[mesh];
  const int32_t last = arena.grid.mesh_tri_offsets[mesh + 1];
  const bool listed = near.count <= kNearTris;
  const uint32_t end = listed ? static_cast<uint32_t>(near.count)
                              : near.span.end - near.span.at;
  const uint16_t* ids =
      listed ? near.tris : arena.zones.ball.tris + near.span.at;
  for (uint32_t i = 0; i < end; ++i) {
    const int32_t tri = ids[i];
    if (tri < first || tri >= last) continue;
    collide_triangle(arena, tri, pos, g.qlo, g.qhi, threshold, m);
  }
  if (m.count > 0) refresh_manifold(m, threshold);
}

RSC_HD inline void gather_zone_contacts(const ArenaView& arena,
                                        const BroadphaseView& bp, Vec3 pos,
                                        ContactList& list) {
  const float threshold = breaking_threshold();
  const GatherBoxes g = gather_boxes(pos);
  NearSet near;
  find_near(arena, pos, g, threshold, near);
  if (near.statics == 0u) return;
  uint8_t pairs[kMaxPairs];
  int32_t num_pairs = 1;
  const bool ordered = (near.statics & (near.statics - 1u)) != 0u;
  if (ordered) {
    num_pairs = find_pairs(bp, g.bplo, g.bphi, pairs);
  }
  for (int32_t slot = 0; slot < num_pairs; ++slot) {
    const int32_t s = ordered ? pairs[solver_slot(bp, num_pairs, slot)]
                              : lowest_bit(near.statics);
    if ((near.statics & (1u << s)) == 0u) continue;
    Manifold m;
    if (s < bp.num_meshes) {
      near_manifold(arena, s, pos, g, threshold, near, m);
    } else {
      plane_manifold(s - bp.num_meshes, pos, threshold, m);
    }
    append_manifold(list, m);
  }
}

RSC_HD inline void gather_contacts(const ArenaView& arena,
                                   const BroadphaseView& bp, Vec3 pos,
                                   ContactList& list) {
  const float threshold = breaking_threshold();
  list.count = 0;
  list.overflow = 0;
  if (has_zones(arena.zones)) {
    gather_zone_contacts(arena, bp, pos, list);
    return;
  }
  const GatherBoxes g = gather_boxes(pos);

  uint8_t pairs[kMaxPairs];
  const int32_t num_pairs = find_pairs(bp, g.bplo, g.bphi, pairs);
  if (num_pairs == 0) return;

  for (int32_t slot = 0; slot < num_pairs; ++slot) {
    const int32_t s = pairs[solver_slot(bp, num_pairs, slot)];
    Manifold m;
    if (s < bp.num_meshes) {
      mesh_manifold(arena, s, pos, g, threshold, m);
    } else {
      plane_manifold(s - bp.num_meshes, pos, threshold, m);
    }
    append_manifold(list, m);
  }
}

}  // namespace rsc::ball
