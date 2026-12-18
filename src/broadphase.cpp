#include "rsc/broadphase.h"

#include <cmath>
#include <numeric>
#include <utility>

#include "rsc/bullet_order.h"

namespace rsc {
namespace {

constexpr float kMaxAabbLen = 370.f;
constexpr float kCellSizeMultiplier = 1.f;
constexpr float kContactThreshold = 0.02f;
constexpr float kLargeFloat = 1e18f;
constexpr float kPlaneSlab = 0.2f;
constexpr float kArenaExtentX = 4096.f;
constexpr float kArenaHeight = 2048.f;

const Vec3 kMinPosUu = {-5600.f, -6000.f, 0.f};
const Vec3 kMaxPosUu = {5600.f, 6000.f, 2200.f};

void pad(Vec3& lo, Vec3& hi) {
  const Vec3 t = {kContactThreshold, kContactThreshold, kContactThreshold};
  lo = lo - t;
  hi = hi + t;
}

void mesh_aabb(const TriMesh& mesh, Vec3& lo, Vec3& hi) {
  Vec3 mlo = {1e30f, 1e30f, 1e30f};
  Vec3 mhi = {-1e30f, -1e30f, -1e30f};
  for (const auto& t : mesh.tris) {
    for (int32_t v : t) {
      mlo = vmin(mlo, mesh.verts[v]);
      mhi = vmax(mhi, mesh.verts[v]);
    }
  }
  const Vec3 half = 0.5f * (mhi - mlo) + Vec3{0.f, 0.f, 0.f};
  const Vec3 center = 0.5f * (mhi + mlo);
  lo = center - half;
  hi = center + half;
  pad(lo, hi);
}

void plane_aabb(Vec3 origin, int32_t axis, bool backwards, Vec3& lo, Vec3& hi) {
  lo = {-kLargeFloat, -kLargeFloat, -kLargeFloat};
  hi = {kLargeFloat, kLargeFloat, kLargeFloat};
  float* l = &lo.x;
  float* h = &hi.x;
  const float o = component(origin, axis);
  l[axis] = o + (0.f - kPlaneSlab);
  h[axis] = o + (0.f + kPlaneSlab);
  if (backwards) {
    h[axis] = kLargeFloat;
  } else {
    l[axis] = -kLargeFloat;
  }
  pad(lo, hi);
}

struct Grid {
  BroadphaseView& p;
  std::vector<uint32_t>& mask;

  void indices(Vec3 pos, int32_t& i, int32_t& j, int32_t& k) const {
    const Vec3 f = (pos - p.min_pos) * (1.f / p.cell_size);
    i = clamp_index(static_cast<int32_t>(f.x), p.cells_x - 1);
    j = clamp_index(static_cast<int32_t>(f.y), p.cells_y - 1);
    k = clamp_index(static_cast<int32_t>(f.z), p.cells_z - 1);
  }

  void add_with_neighbors(int32_t i, int32_t j, int32_t k, int32_t s) {
    for (int32_t di = -1; di <= 1; ++di) {
      for (int32_t dj = -1; dj <= 1; ++dj) {
        for (int32_t dk = -1; dk <= 1; ++dk) {
          const int32_t ci = i + di, cj = j + dj, ck = k + dk;
          if (ci < 0 || cj < 0 || ck < 0) continue;
          if (ci >= p.cells_x || cj >= p.cells_y || ck >= p.cells_z) continue;
          mask[ci * p.cells_y * p.cells_z + cj * p.cells_z + ck] |= 1u << s;
        }
      }
    }
  }

  template <typename HitFn>
  void register_static(Vec3 lo, Vec3 hi, Vec3 max_pos, int32_t s, HitFn&& hit) {
    const Vec3 clamped_hi = vmin(hi, max_pos);
    int32_t i0, j0, k0, i1, j1, k1;
    indices(lo, i0, j0, k0);
    indices(clamped_hi, i1, j1, k1);
    for (int32_t i = i0; i <= i1; ++i) {
      for (int32_t j = j0; j <= j1; ++j) {
        for (int32_t k = k0; k <= k1; ++k) {
          const Vec3 cell_lo =
              p.min_pos + Vec3{static_cast<float>(i), static_cast<float>(j),
                               static_cast<float>(k)} *
                              p.cell_size;
          const Vec3 cell_hi =
              cell_lo + Vec3{p.cell_size, p.cell_size, p.cell_size};
          if (hit(cell_lo, cell_hi)) add_with_neighbors(i, j, k, s);
        }
      }
    }
  }
};

void quicksort_equal(std::vector<uint8_t>& a, int32_t lo, int32_t hi) {
  int32_t i = lo;
  int32_t j = hi;
  do {
    if (i <= j) {
      std::swap(a[i], a[j]);
      ++i;
      --j;
    }
  } while (i <= j);
  if (lo < j) quicksort_equal(a, lo, j);
  if (i < hi) quicksort_equal(a, i, hi);
}

std::vector<uint8_t> build_perm_table() {
  std::vector<uint8_t> table(static_cast<size_t>(kMaxPairs + 1) * kMaxPairs);
  for (int32_t n = 0; n <= kMaxPairs; ++n) {
    std::vector<uint8_t> a(n);
    std::iota(a.begin(), a.end(), uint8_t{0});
    if (n > 1) quicksort_equal(a, 0, n - 1);
    for (int32_t i = 0; i < n; ++i) table[n * kMaxPairs + i] = a[i];
  }
  return table;
}

}  // namespace

Broadphase build_broadphase(const std::vector<TriMesh>& meshes) {
  Broadphase bp;
  BroadphaseView& p = bp.params;
  p.min_pos = kMinPosUu * kUuToBt;
  const Vec3 max_pos = kMaxPosUu * kUuToBt;
  p.cell_size = kMaxAabbLen * kUuToBt * kCellSizeMultiplier;
  const Vec3 range = max_pos - p.min_pos;
  p.cells_x =
      std::max(1, static_cast<int32_t>(std::ceil(range.x / p.cell_size)));
  p.cells_y =
      std::max(1, static_cast<int32_t>(std::ceil(range.y / p.cell_size)));
  p.cells_z =
      std::max(1, static_cast<int32_t>(std::ceil(range.z / p.cell_size)));
  bp.cell_mask.assign(static_cast<size_t>(p.cells_x) * p.cells_y * p.cells_z,
                      0u);
  Grid grid{p, bp.cell_mask};

  for (size_t m = 0; m < meshes.size(); ++m) {
    Vec3 lo, hi;
    mesh_aabb(meshes[m], lo, hi);
    bp.static_lo.push_back(lo);
    bp.static_hi.push_back(hi);
    const BulletBvhLayout layout = build_bullet_bvh(meshes[m]);
    grid.register_static(
        lo, hi, max_pos, static_cast<int32_t>(m),
        [&](Vec3 clo, Vec3 chi) { return layout.any_leaf_overlaps(clo, chi); });
  }

  struct PlaneDef {
    Vec3 pos_uu;
    int32_t axis;
    bool backwards;
  };
  const PlaneDef planes[kNumPlanes] = {
      {{0.f, 0.f, 0.f}, 2, false},
      {{0.f, 0.f, kArenaHeight}, 2, true},
      {{-kArenaExtentX, 0.f, kArenaHeight / 2}, 0, false},
      {{kArenaExtentX, 0.f, kArenaHeight / 2}, 0, true}};
  for (const PlaneDef& pd : planes) {
    Vec3 lo, hi;
    plane_aabb(pd.pos_uu * kUuToBt, pd.axis, pd.backwards, lo, hi);
    const auto s = static_cast<int32_t>(bp.static_lo.size());
    bp.static_lo.push_back(lo);
    bp.static_hi.push_back(hi);
    grid.register_static(lo, hi, max_pos, s, [](Vec3, Vec3) { return true; });
  }
  p.num_meshes = static_cast<int32_t>(meshes.size());
  p.num_statics = static_cast<int32_t>(bp.static_lo.size());
  bp.quicksort_perm = build_perm_table();
  return bp;
}

}  // namespace rsc
