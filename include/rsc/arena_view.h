#pragma once

#include <cstdint>

#include "rsc/grid_view.h"
#include "rsc/hd.h"
#include "rsc/qbvh.h"
#include "rsc/vec3.h"
#include "rsc/zone_view.h"

namespace rsc {

struct Tri {
  Vec3 a;
  Vec3 b;
  Vec3 c;
};

constexpr float kTwoPi = 6.283185307179586232f;
constexpr float kPi = 3.1415926535897932384626433832795029f;

enum EdgeFlag : int32_t {
  kEdgeV0V1Convex = 1,
  kEdgeV1V2Convex = 2,
  kEdgeV2V0Convex = 4,
  kEdgeV0V1SwapB = 8,
  kEdgeV1V2SwapB = 16,
  kEdgeV2V0SwapB = 32,
};

struct EdgeInfo {
  float v0v1 = kTwoPi;
  float v1v2 = kTwoPi;
  float v2v0 = kTwoPi;
  int32_t flags = 0;
  int32_t present = 0;
};

constexpr int32_t kNumFlatBoxes = 6;

struct FlatFloor {
  Vec3 lo;
  Vec3 hi;
  int32_t plane = 0;
  bool valid = false;
};

struct ArenaView {
  const Tri *tris = nullptr;
  const EdgeInfo *edges = nullptr;
  const int32_t *tri_local = nullptr;
  const QBox *leaves = nullptr;
  const SubtreeRange *subtrees = nullptr;
  const MeshQuant *meshes = nullptr;
  int32_t num_meshes = 0;
  FlatFloor flat;
  FlatFloor flat_boxes[kNumFlatBoxes];
  GridView grid;
  ZoneSet zones;
};

RSC_HD inline bool boxes_overlap(Vec3 alo, Vec3 ahi, Vec3 blo, Vec3 bhi) {
  return !(alo.x > bhi.x || ahi.x < blo.x || alo.y > bhi.y || ahi.y < blo.y ||
           alo.z > bhi.z || ahi.z < blo.z);
}

} // namespace rsc
