#pragma once

#include <cstdint>
#include <vector>

#include "rsc/arena_view.h"
#include "rsc/cmf.h"
#include "rsc/hd.h"
#include "rsc/vec3.h"

namespace rsc {

constexpr int kBvhStackDepth = 32;
constexpr int kBvhLeafTris = 4;

struct BvhNode {
  Vec3 lo;
  int32_t left_or_first = 0;
  Vec3 hi;
  int32_t count = 0;
};

struct BvhView {
  const BvhNode* nodes = nullptr;
  const Tri* tris = nullptr;
  int32_t num_nodes = 0;
};

struct Bvh {
  std::vector<BvhNode> nodes;
  std::vector<Tri> tris;
  std::vector<int32_t> order;

  BvhView view() const {
    return {nodes.data(), tris.data(), static_cast<int32_t>(nodes.size())};
  }
};

Bvh build_bvh(const TriMesh& mesh);

RSC_HD inline bool sphere_hits_box(Vec3 center, float radius, Vec3 lo,
                                   Vec3 hi) {
  const float cx = center.x < lo.x ? lo.x : (center.x > hi.x ? hi.x : center.x);
  const float cy = center.y < lo.y ? lo.y : (center.y > hi.y ? hi.y : center.y);
  const float cz = center.z < lo.z ? lo.z : (center.z > hi.z ? hi.z : center.z);
  const Vec3 d = {cx - center.x, cy - center.y, cz - center.z};
  return dot(d, d) <= radius * radius;
}

template <typename Visitor>
RSC_HD inline void query_sphere(const BvhView& bvh, Vec3 center, float radius,
                                Visitor&& visit) {
  if (bvh.num_nodes == 0) return;
  int32_t stack[kBvhStackDepth];
  int top = 0;
  stack[top++] = 0;
  while (top > 0) {
    const int32_t index = stack[--top];
    const BvhNode& node = bvh.nodes[index];
    if (!sphere_hits_box(center, radius, node.lo, node.hi)) continue;
    if (node.count > 0) {
      for (int32_t i = 0; i < node.count; ++i) {
        visit(node.left_or_first + i, bvh.tris[node.left_or_first + i]);
      }
    } else {
      stack[top++] = node.left_or_first;
      stack[top++] = index + 1;
    }
  }
}

template <typename Visitor>
RSC_HD inline void query_box(const BvhView& bvh, Vec3 lo, Vec3 hi,
                             Visitor&& visit) {
  if (bvh.num_nodes == 0) return;
  int32_t stack[kBvhStackDepth];
  int top = 0;
  stack[top++] = 0;
  while (top > 0) {
    const int32_t index = stack[--top];
    const BvhNode& node = bvh.nodes[index];
    if (!boxes_overlap(lo, hi, node.lo, node.hi)) continue;
    if (node.count > 0) {
      for (int32_t i = 0; i < node.count; ++i) {
        visit(node.left_or_first + i);
      }
    } else {
      stack[top++] = node.left_or_first;
      stack[top++] = index + 1;
    }
  }
}

}  // namespace rsc
