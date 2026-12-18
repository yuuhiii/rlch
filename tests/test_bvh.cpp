#include <cstdio>
#include <random>
#include <set>

#include "rsc/bvh.h"
#include "rsc/cmf.h"

namespace {

constexpr float kBtExtentX = 90.f;
constexpr float kBtExtentY = 110.f;
constexpr float kBtExtentZ = 45.f;
constexpr int kProbeCount = 2000;
constexpr float kProbeRadius = 1.825f;

bool brute_force_hits(const rsc::Tri& t, rsc::Vec3 c, float r) {
  rsc::Vec3 lo = rsc::vmin(rsc::vmin(t.a, t.b), t.c);
  rsc::Vec3 hi = rsc::vmax(rsc::vmax(t.a, t.b), t.c);
  return rsc::sphere_hits_box(c, r, lo, hi);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: test_bvh <soccar mesh dir>\n");
    return 2;
  }
  auto meshes = rsc::load_arena_meshes(argv[1]);
  if (!meshes) {
    std::fprintf(stderr, "load failed: %d\n", static_cast<int>(meshes.error()));
    return 1;
  }
  const rsc::TriMesh merged = rsc::merge_meshes(*meshes);
  const rsc::TriMesh* mesh = &merged;
  const rsc::Bvh bvh = rsc::build_bvh(*mesh);
  std::printf("tris=%zu verts=%zu nodes=%zu\n", mesh->tris.size(),
              mesh->verts.size(), bvh.nodes.size());

  std::mt19937 rng(1234);
  std::uniform_real_distribution<float> dx(-kBtExtentX, kBtExtentX);
  std::uniform_real_distribution<float> dy(-kBtExtentY, kBtExtentY);
  std::uniform_real_distribution<float> dz(0.f, kBtExtentZ);

  int mismatches = 0;
  for (int i = 0; i < kProbeCount; ++i) {
    const rsc::Vec3 c = {dx(rng), dy(rng), dz(rng)};
    std::set<int> got;
    rsc::query_sphere(bvh.view(), c, kProbeRadius,
                      [&](int index, const rsc::Tri&) { got.insert(index); });
    std::set<int> want;
    for (size_t t = 0; t < bvh.tris.size(); ++t) {
      if (brute_force_hits(bvh.tris[t], c, kProbeRadius)) {
        want.insert(static_cast<int>(t));
      }
    }
    for (int w : want) {
      if (!got.count(w)) ++mismatches;
    }
  }
  std::printf("missed_triangles=%d\n", mismatches);
  return mismatches == 0 ? 0 : 1;
}
