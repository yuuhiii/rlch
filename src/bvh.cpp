#include "rsc/bvh.h"

#include <algorithm>
#include <numeric>

namespace rsc {
namespace {

struct Builder {
  std::vector<Tri> tris;
  std::vector<Vec3> centroids;
  std::vector<int32_t> order;
  std::vector<BvhNode> nodes;

  void bounds(int32_t first, int32_t count, Vec3& lo, Vec3& hi) const {
    lo = {1e30f, 1e30f, 1e30f};
    hi = {-1e30f, -1e30f, -1e30f};
    for (int32_t i = first; i < first + count; ++i) {
      const Tri& t = tris[order[i]];
      lo = vmin(vmin(lo, t.a), vmin(t.b, t.c));
      hi = vmax(vmax(hi, t.a), vmax(t.b, t.c));
    }
  }

  int32_t axis_of_widest(int32_t first, int32_t count) const {
    Vec3 lo = {1e30f, 1e30f, 1e30f};
    Vec3 hi = {-1e30f, -1e30f, -1e30f};
    for (int32_t i = first; i < first + count; ++i) {
      lo = vmin(lo, centroids[order[i]]);
      hi = vmax(hi, centroids[order[i]]);
    }
    const Vec3 e = hi - lo;
    if (e.x >= e.y && e.x >= e.z) return 0;
    return e.y >= e.z ? 1 : 2;
  }

  static float component(Vec3 v, int32_t axis) {
    return axis == 0 ? v.x : (axis == 1 ? v.y : v.z);
  }

  int32_t build(int32_t first, int32_t count) {
    const auto index = static_cast<int32_t>(nodes.size());
    nodes.emplace_back();
    Vec3 lo;
    Vec3 hi;
    bounds(first, count, lo, hi);
    nodes[index].lo = lo;
    nodes[index].hi = hi;

    if (count <= kBvhLeafTris) {
      nodes[index].left_or_first = first;
      nodes[index].count = count;
      return index;
    }

    const int32_t axis = axis_of_widest(first, count);
    const int32_t mid = first + count / 2;
    std::nth_element(order.begin() + first, order.begin() + mid,
                     order.begin() + first + count, [&](int32_t l, int32_t r) {
                       return component(centroids[l], axis) <
                              component(centroids[r], axis);
                     });
    build(first, mid - first);
    const int32_t right = build(mid, first + count - mid);
    nodes[index].left_or_first = right;
    return index;
  }
};

}  // namespace

Bvh build_bvh(const TriMesh& mesh) {
  Builder b;
  const auto count = static_cast<int32_t>(mesh.tris.size());
  b.tris.reserve(count);
  b.centroids.reserve(count);
  for (const auto& idx : mesh.tris) {
    const Tri t = {mesh.verts[idx[0]], mesh.verts[idx[1]], mesh.verts[idx[2]]};
    b.tris.push_back(t);
    b.centroids.push_back((t.a + t.b + t.c) * (1.f / 3.f));
  }
  b.order.resize(count);
  std::iota(b.order.begin(), b.order.end(), 0);
  if (count > 0) b.build(0, count);

  Bvh bvh;
  bvh.nodes = std::move(b.nodes);
  bvh.tris.reserve(count);
  for (int32_t i : b.order) bvh.tris.push_back(b.tris[i]);
  bvh.order = std::move(b.order);
  return bvh;
}

}  // namespace rsc
