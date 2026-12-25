#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>

#include "rsc/arena_geom.h"
#include "rsc/ball_gather.h"
#include "rsc/broadphase.h"
#include "rsc/car_gather.h"
#include "rsc/car_mesh.h"
#include "rsc/car_wheels.h"
#include "rsc/cmf.h"
#include "rsc/grid_bp.h"
#include "rsc/zone_build.h"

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

JointGatherStats check_joint_gather(const rsc::ArenaView &reference,
                                    const rsc::ArenaView &arena,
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
        rsc::world::gather_car_world(cars[k], cfg, reference, bp, want);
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

struct WheelRayStats {
  int mismatches = 0;
  int hits = 0;
  int scanned = 0;
};

WheelRayStats check_wheel_rays(const rsc::ArenaView &reference,
                               const rsc::ArenaView &arena, int32_t num_tris) {
  WheelRayStats stats;
  std::mt19937 rng(11);
  const rsc::car::Config cfg;
  for (int i = 0; i < 40000; ++i) {
    rsc::car::State cars[2] = {random_car_near_surface(arena, num_tris, rng),
                               random_car_near_surface(arena, num_tris, rng)};
    cars[0].is_demoed = i % 16 == 0;
    rsc::car::StaticRay rays[8];
    rsc::car::cast_wheel_rays<2>(cars, 2, cfg, arena, rays);
    for (int r = cars[0].is_demoed ? 4 : 0; r < 8; ++r) {
      const rsc::car::State &s = cars[r / 4];
      rsc::car::Wheel wheels[2];
      rsc::car::WheelFrame frames[2];
      for (int joint = 0; joint < 2; ++joint) {
        rsc::car::wheel_frame(s, cfg.wheels.w[r % 4], r % 4, frames[joint]);
        rsc::car::raycast_wheel(s, cfg, r % 4, reference, wheels[joint],
                                frames[joint], nullptr, nullptr, -1, 0, nullptr,
                                joint ? rays + r : nullptr);
      }
      const rsc::car::WheelFrame &a = frames[0];
      const rsc::car::WheelFrame &b = frames[1];
      const bool same =
          a.contact == b.contact &&
          std::memcmp(&a.contact_point, &b.contact_point, 12) == 0 &&
          std::memcmp(&a.contact_normal, &b.contact_normal, 12) == 0 &&
          a.suspension_length == b.suspension_length &&
          wheels[0].extra_pushback == wheels[1].extra_pushback;
      stats.mismatches += same ? 0 : 1;
      stats.hits += a.contact ? 1 : 0;
      stats.scanned += rays[r].scan ? 1 : 0;
    }
  }
  return stats;
}

struct BallGatherStats {
  int mismatches = 0;
  int touching = 0;
  int crowded = 0;
  int wide = 0;
};

bool exceeds_grid_merge(const rsc::GridView &grid, rsc::Vec3 pos) {
  const rsc::ball::GatherBoxes box = rsc::ball::gather_boxes(pos);
  int32_t c0[3];
  int32_t c1[3];
  return rsc::grid_cell_bounds(grid, box.qlo, box.qhi, c0, c1) >
         rsc::kMaxMergeCells;
}

bool same_contacts(const rsc::ball::ContactList &a,
                   const rsc::ball::ContactList &b) {
  if (a.count != b.count || a.overflow != b.overflow)
    return false;
  for (int32_t i = 0; i < a.count; ++i) {
    const bool same =
        a.pts[i].dist == b.pts[i].dist &&
        std::memcmp(&a.pts[i].normal, &b.pts[i].normal, 12) == 0 &&
        std::memcmp(&a.pts[i].world_a, &b.pts[i].world_a, 12) == 0;
    if (!same)
      return false;
  }
  return true;
}

BallGatherStats check_ball_gather(const rsc::ArenaView &reference,
                                  const rsc::ArenaView &arena, int32_t num_tris,
                                  const rsc::BroadphaseView &bp) {
  BallGatherStats stats;
  std::mt19937 rng(13);
  for (int i = 0; i < 80000; ++i) {
    const rsc::Vec3 pos = random_car_near_surface(arena, num_tris, rng).pos;
    rsc::ball::ContactList want;
    rsc::ball::ContactList got;
    rsc::ball::gather_contacts(reference, bp, pos, want);
    rsc::ball::gather_contacts(arena, bp, pos, got);
    stats.mismatches += same_contacts(want, got) ? 0 : 1;
    stats.touching += want.count > 0 ? 1 : 0;
    stats.crowded += want.count > 1 ? 1 : 0;
    if (want.count > 0 && exceeds_grid_merge(reference.grid, pos))
      ++stats.wide;
  }
  return stats;
}

bool check_gathers(const char *label, const rsc::ArenaView &reference,
                   const rsc::ArenaView &arena, int32_t num_tris,
                   const rsc::BroadphaseView &bp) {
  const JointGatherStats cars =
      check_joint_gather(reference, arena, num_tris, bp);
  const WheelRayStats rays = check_wheel_rays(reference, arena, num_tris);
  const BallGatherStats ball =
      check_ball_gather(reference, arena, num_tris, bp);
  std::printf("%s cars: mismatches=%d touching=%d refilled=%d max_tris=%d\n",
              label, cars.mismatches, cars.touching, cars.refilled,
              cars.max_tris);
  std::printf("%s rays: mismatches=%d hits=%d scanned=%d\n", label,
              rays.mismatches, rays.hits, rays.scanned);
  std::printf("%s ball: mismatches=%d touching=%d crowded=%d wide=%d\n", label,
              ball.mismatches, ball.touching, ball.crowded, ball.wide);
  return cars.mismatches == 0 && cars.touching > 0 && cars.refilled > 0 &&
         rays.mismatches == 0 && rays.hits > 0 && rays.scanned > 0 &&
         ball.mismatches == 0 && ball.touching > 0 && ball.crowded > 0 &&
         ball.wide > 0;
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
  const auto zones = rsc::build_arena_zones(geom, rsc::car::Config{});
  if (!zones) {
    std::fprintf(stderr, "zone tables overflow their packing\n");
    return 1;
  }
  rsc::ArenaView zoned = arena;
  zoned.zones = zones->view();
  const auto num_tris = static_cast<int32_t>(geom.tris.size());
  const bool grid_ok = check_gathers("grid", arena, arena, num_tris, bp.view());
  const bool zone_ok =
      check_gathers("zones", arena, zoned, num_tris, bp.view());
  return grid_ok && zone_ok ? 0 : 1;
}
