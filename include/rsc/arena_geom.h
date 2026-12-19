#pragma once

#include <cstdint>
#include <vector>

#include "rsc/arena_view.h"
#include "rsc/bvh.h"
#include "rsc/cmf.h"
#include "rsc/hd.h"
#include "rsc/qbvh.h"
#include "rsc/vec3.h"

namespace rsc {

struct ArenaGeom {
  std::vector<Tri> tris;
  std::vector<EdgeInfo> edges;
  std::vector<int32_t> tri_local;
  std::vector<QBox> leaves;
  std::vector<SubtreeRange> subtrees;
  std::vector<MeshQuant> meshes;
  FlatFloor flat;
  FlatFloor flat_boxes[kNumFlatBoxes];

  ArenaView view() const {
    ArenaView v;
    v.tris = tris.data();
    v.edges = edges.data();
    v.tri_local = tri_local.data();
    v.leaves = leaves.data();
    v.subtrees = subtrees.data();
    v.meshes = meshes.data();
    v.num_meshes = static_cast<int32_t>(meshes.size());
    v.flat = flat;
    for (int32_t i = 0; i < kNumFlatBoxes; ++i)
      v.flat_boxes[i] = flat_boxes[i];
    return v;
  }
};

std::vector<EdgeInfo> build_edge_info(const TriMesh &mesh);

FlatFloor find_flat_floor(const std::vector<Tri> &tris);

ArenaGeom build_arena_geom(const std::vector<TriMesh> &meshes);

} // namespace rsc
