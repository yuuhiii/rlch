#include "rsc/bullet_order.h"

#include <algorithm>
#include <array>
#include <utility>

namespace rsc {
namespace {

constexpr float kQuantMargin = 1.f;
constexpr float kQuantRange = 65533.f;
constexpr float kMinAabbDim = 0.002f;
constexpr float kMinAabbHalfDim = 0.001f;
constexpr int32_t kNodeBytes = 16;
constexpr int32_t kMaxSubtreeBytes = 2048;

using Q3 = std::array<uint16_t, 3>;

struct Quantizer {
  Vec3 lo;
  Vec3 hi;
  Vec3 scale;

  static Vec3 div(Vec3 a, Vec3 b) { return {a.x / b.x, a.y / b.y, a.z / b.z}; }

  Q3 quantize(Vec3 p, bool is_max) const {
    Q3 out;
    quantize_point(p, lo, scale, is_max, out.data());
    return out;
  }

  Vec3 unquantize(const Q3& q) const {
    Vec3 v = {static_cast<float>(q[0]) / scale.x,
              static_cast<float>(q[1]) / scale.y,
              static_cast<float>(q[2]) / scale.z};
    return v + lo;
  }

  void init(Vec3 mesh_lo, Vec3 mesh_hi) {
    const Vec3 clamp = {kQuantMargin, kQuantMargin, kQuantMargin};
    const Vec3 range = {kQuantRange, kQuantRange, kQuantRange};
    lo = mesh_lo - clamp;
    hi = mesh_hi + clamp;
    scale = div(range, hi - lo);
    lo = vmin(lo, unquantize(quantize(lo, false)) - clamp);
    scale = div(range, hi - lo);
    hi = vmax(hi, unquantize(quantize(hi, true)) + clamp);
    scale = div(range, hi - lo);
  }
};

struct Leaf {
  Q3 qlo;
  Q3 qhi;
  int32_t tri;
};

struct Range {
  int32_t start;
  int32_t end;
};

struct Builder {
  const Quantizer& q;
  std::vector<Leaf>& leaves;
  std::vector<Range> subtrees;

  Vec3 center(int32_t i) const {
    return 0.5f * (q.unquantize(leaves[i].qhi) + q.unquantize(leaves[i].qlo));
  }

  int32_t split_axis(int32_t start, int32_t end) const {
    Vec3 means;
    Vec3 variance;
    const int32_t n = end - start;
    for (int32_t i = start; i < end; ++i) means += center(i);
    means = means * (1.f / static_cast<float>(n));
    for (int32_t i = start; i < end; ++i) {
      const Vec3 d = center(i) - means;
      variance += mul(d, d);
    }
    variance = variance * (1.f / (static_cast<float>(n) - 1));
    const float* f = &variance.x;
    return f[0] < f[1] ? (f[1] < f[2] ? 2 : 1) : (f[0] < f[2] ? 2 : 0);
  }

  int32_t split_index(int32_t start, int32_t end, int32_t axis) {
    const int32_t n = end - start;
    Vec3 means;
    for (int32_t i = start; i < end; ++i) means += center(i);
    means = means * (1.f / static_cast<float>(n));
    const float split_value = component(means, axis);
    int32_t split = start;
    for (int32_t i = start; i < end; ++i) {
      if (component(center(i), axis) > split_value) {
        std::swap(leaves[i], leaves[split]);
        ++split;
      }
    }
    const int32_t balanced = n / 3;
    if (split <= start + balanced || split >= end - 1 - balanced) {
      split = start + (n >> 1);
    }
    return split;
  }

  static int32_t node_count(int32_t start, int32_t end) {
    return 2 * (end - start) - 1;
  }

  void build(int32_t start, int32_t end) {
    if (end - start == 1) return;
    const int32_t split = split_index(start, end, split_axis(start, end));
    build(start, split);
    build(split, end);
    if (node_count(start, end) * kNodeBytes <= kMaxSubtreeBytes) return;
    if (node_count(start, split) * kNodeBytes <= kMaxSubtreeBytes) {
      subtrees.push_back({start, split});
    }
    if (node_count(split, end) * kNodeBytes <= kMaxSubtreeBytes) {
      subtrees.push_back({split, end});
    }
  }
};

void pad_thin(Vec3& lo, Vec3& hi) {
  float* l = &lo.x;
  float* h = &hi.x;
  for (int i = 0; i < 3; ++i) {
    if (h[i] - l[i] < kMinAabbDim) {
      h[i] = h[i] + kMinAabbHalfDim;
      l[i] = l[i] - kMinAabbHalfDim;
    }
  }
}

}  // namespace

BulletBvhLayout build_bullet_bvh(const TriMesh& mesh) {
  Vec3 mlo = {1e30f, 1e30f, 1e30f};
  Vec3 mhi = {-1e30f, -1e30f, -1e30f};
  for (const auto& t : mesh.tris) {
    for (int32_t v : t) {
      mlo = vmin(mlo, mesh.verts[v]);
      mhi = vmax(mhi, mesh.verts[v]);
    }
  }
  Quantizer q;
  q.init(mlo, mhi);

  std::vector<Leaf> leaves;
  leaves.reserve(mesh.tris.size());
  for (size_t i = 0; i < mesh.tris.size(); ++i) {
    const auto& t = mesh.tris[i];
    Vec3 lo = vmin(vmin(mesh.verts[t[0]], mesh.verts[t[1]]), mesh.verts[t[2]]);
    Vec3 hi = vmax(vmax(mesh.verts[t[0]], mesh.verts[t[1]]), mesh.verts[t[2]]);
    pad_thin(lo, hi);
    leaves.push_back(
        {q.quantize(lo, false), q.quantize(hi, true), static_cast<int32_t>(i)});
  }
  Builder b{q, leaves, {}};
  const auto count = static_cast<int32_t>(leaves.size());
  if (count > 0) b.build(0, count);
  if (b.subtrees.empty()) b.subtrees.push_back({0, count});

  BulletBvhLayout out;
  out.quant.lo = q.lo;
  out.quant.hi = q.hi;
  out.quant.scale = q.scale;
  out.quant.first_subtree = 0;
  out.quant.last_subtree = static_cast<int32_t>(b.subtrees.size());
  out.order.reserve(leaves.size());
  for (const Range& r : b.subtrees) {
    SubtreeRange range;
    range.first = static_cast<int32_t>(out.order.size());
    for (int axis = 0; axis < 3; ++axis) {
      range.box.lo[axis] = 0xffff;
      range.box.hi[axis] = 0;
    }
    for (int32_t i = r.start; i < r.end; ++i) {
      QBox box;
      for (int axis = 0; axis < 3; ++axis) {
        box.lo[axis] = leaves[i].qlo[axis];
        box.hi[axis] = leaves[i].qhi[axis];
        range.box.lo[axis] = std::min(range.box.lo[axis], box.lo[axis]);
        range.box.hi[axis] = std::max(range.box.hi[axis], box.hi[axis]);
      }
      out.order.push_back(leaves[i].tri);
      out.leaves.push_back(box);
    }
    range.last = static_cast<int32_t>(out.order.size());
    out.subtrees.push_back(range);
  }
  return out;
}

std::vector<int32_t> bullet_leaf_order(const TriMesh& mesh) {
  return build_bullet_bvh(mesh).order;
}

bool BulletBvhLayout::any_leaf_overlaps(Vec3 lo, Vec3 hi) const {
  const QBox query = quantize_clamped(quant, lo, hi);
  for (const QBox& leaf : leaves) {
    if (qbox_overlap(query, leaf)) return true;
  }
  return false;
}

}  // namespace rsc
