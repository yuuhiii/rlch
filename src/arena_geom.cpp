#include "rsc/arena_geom.h"

#include <array>
#include <cmath>

#include "rsc/broadphase_view.h"
#include "rsc/bullet_order.h"

namespace rsc {
namespace {

constexpr float kEqualVertexThreshold = 0.0001f * 0.0001f;
constexpr float kPlanarEpsilon = 0.0001f;

using TriVerts = std::array<Vec3, 3>;

Vec3 tri_normal(Vec3 a, Vec3 b, Vec3 c) {
  return normalized(cross(b - a, c - a));
}

float edge_angle(Vec3 edge_a, Vec3 normal_a, Vec3 normal_b) {
  return std::atan2(dot(normal_b, edge_a), dot(normal_b, normal_a));
}

struct SharedEdge {
  int32_t verts_a[2];
  int32_t verts_b[2];
};

bool find_shared_edge(const TriVerts &a, const TriVerts &b, SharedEdge &out) {
  int32_t num_shared = 0;
  int32_t shared_a[3] = {-1, -1, -1};
  int32_t shared_b[3] = {-1, -1, -1};
  for (int32_t i = 0; i < 3; ++i) {
    for (int32_t j = 0; j < 3; ++j) {
      if (length2(a[i] - b[j]) < kEqualVertexThreshold) {
        shared_a[num_shared] = i;
        shared_b[num_shared] = j;
        ++num_shared;
        if (num_shared >= 3)
          return false;
      }
    }
  }
  if (num_shared != 2)
    return false;
  if (shared_a[0] == 0 && shared_a[1] == 2) {
    shared_a[0] = 2;
    shared_a[1] = 0;
    const int32_t tmp = shared_b[1];
    shared_b[1] = shared_b[0];
    shared_b[0] = tmp;
  }
  out = {{shared_a[0], shared_a[1]}, {shared_b[0], shared_b[1]}};
  return true;
}

struct EdgeAngle {
  float corrected = 0.f;
  bool convex = false;
};

EdgeAngle compute_edge_angle(const TriVerts &a, const TriVerts &b,
                             const SharedEdge &e, Vec3 normal_a,
                             Vec3 normal_b) {
  const int32_t other_a = 3 - (e.verts_a[0] + e.verts_a[1]);
  const int32_t other_b = 3 - (e.verts_b[0] + e.verts_b[1]);
  const Vec3 edge = normalized(a[e.verts_a[1]] - a[e.verts_a[0]]);

  Vec3 cross_a = normalized(cross(edge, normal_a));
  if (dot(cross_a, a[other_a] - a[e.verts_a[0]]) < 0)
    cross_a = -cross_a;
  Vec3 cross_b = normalized(cross(edge, normal_b));
  if (dot(cross_b, b[other_b] - b[e.verts_b[0]]) < 0)
    cross_b = -cross_b;

  Vec3 calc_edge = cross(cross_a, cross_b);
  if (length2(calc_edge) < kPlanarEpsilon)
    return {};
  calc_edge = normalized(calc_edge);
  const Vec3 calc_normal_a = normalized(cross(calc_edge, cross_a));
  const float angle2 = edge_angle(calc_normal_a, cross_a, cross_b);
  const float ang4 = kPi - angle2;
  const bool convex = dot(normal_a, cross_b) < 0.f;
  return {convex ? ang4 : -ang4, convex};
}

void store_edge(const TriVerts &a, int32_t sum_verts, const EdgeAngle &ang,
                Vec3 normal_a, Vec3 normal_b, EdgeInfo &info) {
  Vec3 edge;
  int32_t convex_flag = 0;
  int32_t swap_flag = 0;
  float *slot = nullptr;
  if (sum_verts == 1) {
    edge = a[0] - a[1];
    convex_flag = kEdgeV0V1Convex;
    swap_flag = kEdgeV0V1SwapB;
    slot = &info.v0v1;
  } else if (sum_verts == 2) {
    edge = a[2] - a[0];
    convex_flag = kEdgeV2V0Convex;
    swap_flag = kEdgeV2V0SwapB;
    slot = &info.v2v0;
  } else {
    edge = a[1] - a[2];
    convex_flag = kEdgeV1V2Convex;
    swap_flag = kEdgeV1V2SwapB;
    slot = &info.v1v2;
  }
  const Quat orn = quat_axis_angle(edge, -ang.corrected);
  const Vec3 computed_b = quat_rotate(orn, normal_a);
  if (dot(computed_b, normal_b) < 0)
    info.flags |= swap_flag;
  *slot = -ang.corrected;
  if (ang.convex)
    info.flags |= convex_flag;
}

void connect(const TriVerts &a, const TriVerts &b, EdgeInfo &info) {
  if (length2(cross(b[1] - b[0], b[2] - b[0])) < kEqualVertexThreshold) {
    return;
  }
  if (length2(cross(a[1] - a[0], a[2] - a[0])) < kEqualVertexThreshold) {
    return;
  }
  SharedEdge e;
  if (!find_shared_edge(a, b, e))
    return;
  info.present = 1;

  const int32_t other_b = 3 - (e.verts_b[0] + e.verts_b[1]);
  const Vec3 normal_a = tri_normal(a[0], a[1], a[2]);
  const Vec3 normal_b =
      tri_normal(b[e.verts_b[1]], b[e.verts_b[0]], b[other_b]);
  const EdgeAngle ang = compute_edge_angle(a, b, e, normal_a, normal_b);
  store_edge(a, e.verts_a[0] + e.verts_a[1], ang, normal_a, normal_b, info);
}

TriVerts tri_verts(const TriMesh &mesh, size_t i) {
  return {mesh.verts[mesh.tris[i][0]], mesh.verts[mesh.tris[i][1]],
          mesh.verts[mesh.tris[i][2]]};
}

bool tri_boxes_overlap(const TriVerts &a, const TriVerts &b) {
  const Vec3 alo = vmin(vmin(a[0], a[1]), a[2]);
  const Vec3 ahi = vmax(vmax(a[0], a[1]), a[2]);
  const Vec3 blo = vmin(vmin(b[0], b[1]), b[2]);
  const Vec3 bhi = vmax(vmax(b[0], b[1]), b[2]);
  return boxes_overlap(alo, ahi, blo, bhi);
}

} // namespace

std::vector<EdgeInfo> build_edge_info(const TriMesh &mesh) {
  std::vector<EdgeInfo> infos(mesh.tris.size());
  for (size_t ia = 0; ia < mesh.tris.size(); ++ia) {
    const TriVerts a = tri_verts(mesh, ia);
    for (size_t ib = 0; ib < mesh.tris.size(); ++ib) {
      if (ia == ib)
        continue;
      const TriVerts b = tri_verts(mesh, ib);
      if (!tri_boxes_overlap(a, b))
        continue;
      connect(a, b, infos[ia]);
    }
  }
  return infos;
}

namespace {

bool box_clear_for_plane(const std::vector<Tri> &tris, int32_t plane, Vec3 lo,
                         Vec3 hi) {
  constexpr float kFlatTolerance = 1e-4f;
  constexpr float kOtherMargin = 0.05f;
  const Vec3 pn = plane_normal(plane);
  const Vec3 pp = plane_point(plane);
  for (int32_t op = 0; op < kNumPlanes; ++op) {
    if (op == plane)
      continue;
    const Vec3 on = plane_normal(op);
    const Vec3 op_pt = plane_point(op);
    const Vec3 near_pt = {on.x > 0.f ? lo.x : hi.x, on.y > 0.f ? lo.y : hi.y,
                          on.z > 0.f ? lo.z : hi.z};
    if (dot(on, near_pt - op_pt) <= kOtherMargin)
      return false;
  }
  for (const Tri &t : tris) {
    const Vec3 tlo = vmin(vmin(t.a, t.b), t.c);
    const Vec3 thi = vmax(vmax(t.a, t.b), t.c);
    if (!(tlo.x < hi.x && thi.x > lo.x && tlo.y < hi.y && thi.y > lo.y &&
          tlo.z < hi.z && thi.z > lo.z)) {
      continue;
    }
    const bool coplanar = std::fabs(dot(pn, t.a - pp)) <= kFlatTolerance &&
                          std::fabs(dot(pn, t.b - pp)) <= kFlatTolerance &&
                          std::fabs(dot(pn, t.c - pp)) <= kFlatTolerance;
    if (!coplanar)
      return false;
  }
  return true;
}

FlatFloor shrink_flat_box(const std::vector<Tri> &tris, int32_t plane, Vec3 lo,
                          Vec3 hi, int32_t shrink_axis_a,
                          int32_t shrink_axis_b) {
  for (int32_t step = 0; step < 40; ++step) {
    if (lo.x >= hi.x || lo.y >= hi.y || lo.z >= hi.z)
      return {};
    if (box_clear_for_plane(tris, plane, lo, hi)) {
      FlatFloor f;
      f.lo = lo;
      f.hi = hi;
      f.plane = plane;
      f.valid = true;
      return f;
    }
    auto shrink = [](Vec3 &a, Vec3 &b, int32_t ax) {
      if (ax == 0) {
        a.x += 1.f;
        b.x -= 1.f;
      } else if (ax == 1) {
        a.y += 1.f;
        b.y -= 1.f;
      } else if (ax == 2) {
        a.z += 1.f;
        b.z -= 1.f;
      }
    };
    shrink(lo, hi, shrink_axis_a);
    shrink(lo, hi, shrink_axis_b);
  }
  return {};
}

} // namespace

FlatFloor find_flat_floor(const std::vector<Tri> &tris) {
  return shrink_flat_box(tris, 0, {-62.f, -78.f, -1.f}, {62.f, 78.f, 36.f}, 0,
                         1);
}

ArenaGeom build_arena_geom(const std::vector<TriMesh> &meshes) {
  ArenaGeom geom;
  for (const TriMesh &mesh : meshes) {
    const std::vector<EdgeInfo> infos = build_edge_info(mesh);
    const BulletBvhLayout layout = build_bullet_bvh(mesh);
    const auto leaf_base = static_cast<int32_t>(geom.tris.size());
    MeshQuant quant = layout.quant;
    quant.first_subtree = static_cast<int32_t>(geom.subtrees.size());
    for (SubtreeRange range : layout.subtrees) {
      range.first += leaf_base;
      range.last += leaf_base;
      geom.subtrees.push_back(range);
    }
    quant.last_subtree = static_cast<int32_t>(geom.subtrees.size());
    geom.meshes.push_back(quant);
    for (size_t i = 0; i < layout.order.size(); ++i) {
      const int32_t t = layout.order[i];
      const auto &idx = mesh.tris[t];
      geom.tris.push_back(
          {mesh.verts[idx[0]], mesh.verts[idx[1]], mesh.verts[idx[2]]});
      geom.edges.push_back(infos[t]);
      geom.tri_local.push_back(t);
      geom.leaves.push_back(layout.leaves[i]);
    }
  }
  geom.flat = find_flat_floor(geom.tris);
  // Box 0: wide X floor + airspace, Box 1: long Y floor + airspace
  geom.flat_boxes[0] = shrink_flat_box(geom.tris, 0, {-76.f, -56.f, -1.f},
                                       {76.f, 56.f, 36.f}, 0, 1);
  geom.flat_boxes[1] = shrink_flat_box(geom.tris, 0, {-50.f, -96.f, -1.f},
                                       {50.f, 96.f, 36.f}, 0, 1);
  // Box 2: ceiling, Box 3/4: left/right flat side walls, Box 5: wide ceiling
  geom.flat_boxes[2] = shrink_flat_box(geom.tris, 1, {-62.f, -78.f, 34.f},
                                       {62.f, 78.f, 42.f}, 0, 1);
  geom.flat_boxes[3] = shrink_flat_box(geom.tris, 2, {-83.f, -56.f, 6.f},
                                       {-76.f, 56.f, 34.f}, 1, 2);
  geom.flat_boxes[4] = shrink_flat_box(geom.tris, 3, {76.f, -56.f, 6.f},
                                       {83.f, 56.f, 34.f}, 1, 2);
  geom.flat_boxes[5] = shrink_flat_box(geom.tris, 1, {-74.f, -56.f, 34.f},
                                       {74.f, 56.f, 42.f}, 0, 1);
  return geom;
}

} // namespace rsc
