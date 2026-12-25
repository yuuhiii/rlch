#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>

#include "rsc/arena_geom.h"
#include "rsc/broadphase.h"
#include "rsc/car_gather.h"
#include "rsc/car_mesh.h"
#include "rsc/cmf.h"
#include "rsc/grid_bp.h"

namespace {

bool same_contacts(const rsc::world::CarContacts &a,
                   const rsc::world::CarContacts &b) {
  if (a.count != b.count || a.overflow != b.overflow)
    return false;
  return std::memcmp(a.pts, b.pts, sizeof(a.pts[0]) * a.count) == 0;
}

rsc::car::Mat3 random_basis(std::mt19937 &rng) {
  std::normal_distribution<float> gauss;
  const rsc::Vec3 f =
      rsc::normalized(rsc::Vec3{gauss(rng), gauss(rng), gauss(rng)});
  const rsc::Vec3 u =
      rsc::normalized(rsc::Vec3{gauss(rng), gauss(rng), gauss(rng)});
  const rsc::Vec3 r = rsc::normalized(rsc::cross(u, f));
  return {f, r, rsc::cross(f, r)};
}

struct JointGatherStats {
  int mismatches = 0;
  int touching = 0;
  int refilled = 0;
  int max_tris = 0;
};

rsc::car::State random_car_near_surface(const rsc::ArenaView &arena,
                                        int32_t num_tris, std::mt19937 &rng) {
  std::uniform_int_distribution<int32_t> pick(0, num_tris - 1);
  std::uniform_real_distribution<float> off(-1.6f, 1.6f);
  const rsc::Tri &t = arena.tris[pick(rng)];
  rsc::car::State s;
  s.pos =
      (t.a + t.b + t.c) * (1.f / 3.f) + rsc::Vec3{off(rng), off(rng), off(rng)};
  s.basis = random_basis(rng);
  return s;
}

JointGatherStats check_joint_gather(const rsc::ArenaView &arena,
                                    int32_t num_tris,
                                    const rsc::BroadphaseView &bp) {
  JointGatherStats stats;
  std::mt19937 rng(7);
  const rsc::car::Config cfg;
  const float threshold = rsc::world::car_breaking_threshold(cfg);
  const rsc::car::BoxDims dims = rsc::car::box_dims(cfg);
  for (int i = 0; i < 40000; ++i) {
    rsc::car::State cars[2] = {random_car_near_surface(arena, num_tris, rng),
                               random_car_near_surface(arena, num_tris, rng)};
    cars[0].is_demoed = i % 16 == 0;
    rsc::world::CarContacts joint[2];
    rsc::Vec3 lo[2];
    rsc::Vec3 hi[2];
    rsc::world::gather_cars_world<2>(cars, 2, cfg, arena, bp, joint, lo, hi);
    for (int k = 0; k < 2; ++k) {
      rsc::world::CarContacts want;
      if (!cars[k].is_demoed)
        rsc::world::gather_car_world(cars[k], cfg, arena, bp, want);
      if (!same_contacts(want, joint[k]))
        ++stats.mismatches;
      if (want.count > 0)
        ++stats.touching;
      rsc::world::CarGather g;
      rsc::world::begin_gather(cars[k], cfg, arena, bp, threshold, g, lo[k],
                               hi[k]);
      if (g.searching) {
        rsc::world::collect_tris(cars[k], arena, dims.core,
                                 dims.margin + threshold, g);
      }
      if (g.batch.full)
        ++stats.refilled;
      stats.max_tris = std::max(stats.max_tris, g.batch.count);
    }
  }
  return stats;
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: test_car_gather <soccar dir>\n");
    return 2;
  }
  auto meshes = rsc::load_arena_meshes(argv[1]);
  if (!meshes)
    return 1;
  const rsc::ArenaGeom geom = rsc::build_arena_geom(*meshes);
  const rsc::Broadphase bp = rsc::build_broadphase(*meshes);
  const rsc::ArenaGrid grid = rsc::build_arena_grid(geom);
  rsc::ArenaView arena = geom.view();
  arena.grid = grid.view();
  const JointGatherStats stats = check_joint_gather(
      arena, static_cast<int32_t>(geom.tris.size()), bp.view());
  std::printf("mismatches=%d touching=%d refilled=%d max_tris=%d\n",
              stats.mismatches, stats.touching, stats.refilled, stats.max_tris);
  const bool ok =
      stats.mismatches == 0 && stats.touching > 0 && stats.refilled > 0;
  return ok ? 0 : 1;
}
