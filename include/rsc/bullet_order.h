#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "rsc/cmf.h"
#include "rsc/qbvh.h"
#include "rsc/vec3.h"

namespace rsc {

struct BulletBvhLayout {
  MeshQuant quant{};
  std::vector<QBox> leaves;
  std::vector<SubtreeRange> subtrees;
  std::vector<int32_t> order;

  bool any_leaf_overlaps(Vec3 lo, Vec3 hi) const;
};

BulletBvhLayout build_bullet_bvh(const TriMesh& mesh);

std::vector<int32_t> bullet_leaf_order(const TriMesh& mesh);

}  // namespace rsc
