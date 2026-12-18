#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

#include "rsc/arena_geom.h"
#include "rsc/ball_gather.h"
#include "rsc/broadphase.h"
#include "rsc/car_mesh.h"
#include "rsc/car_ray.h"
#include "rsc/cmf.h"
#include "rsc/grid_bp.h"

namespace {

std::vector<int32_t> qbox_tris_for_aabb(const rsc::ArenaView& arena,
                                        const rsc::BroadphaseView& bp,
                                        rsc::Vec3 lo, rsc::Vec3 hi) {
  std::vector<int32_t> out;
  uint8_t pairs[rsc::kMaxPairs];
  const int32_t n = rsc::find_pairs(bp, lo, hi, pairs);
  for (int32_t slot = 0; slot < n; ++slot) {
    const int32_t s = pairs[slot];
    if (s >= bp.num_meshes) continue;
    rsc::walk_mesh_leaves(
        arena.meshes[s], arena.subtrees, arena.leaves, lo, hi,
        [&](int32_t tri) {
          const rsc::Tri& t = arena.tris[tri];
          const rsc::Vec3 tlo = rsc::vmin(rsc::vmin(t.a, t.b), t.c);
          const rsc::Vec3 thi = rsc::vmax(rsc::vmax(t.a, t.b), t.c);
          if (rsc::boxes_overlap(tlo, thi, lo, hi)) out.push_back(tri);
        });
  }
  return out;
}

std::vector<int32_t> grid_tris_for_aabb(const rsc::ArenaView& arena,
                                        const rsc::GridView& grid, rsc::Vec3 lo,
                                        rsc::Vec3 hi) {
  std::vector<int32_t> out;
  rsc::for_grid_aabb_tris(grid, lo, hi, [&](int32_t tri) {
    const rsc::Tri& t = arena.tris[tri];
    const rsc::Vec3 tlo = rsc::vmin(rsc::vmin(t.a, t.b), t.c);
    const rsc::Vec3 thi = rsc::vmax(rsc::vmax(t.a, t.b), t.c);
    if (rsc::boxes_overlap(tlo, thi, lo, hi)) out.push_back(tri);
  });
  return out;
}

bool ray_grid_match(const rsc::ArenaView& arena, const rsc::GridView& grid,
                    rsc::Vec3 from, rsc::Vec3 to, float& out_f) {
  const rsc::Vec3 lo = rsc::vmin(from, to);
  const rsc::Vec3 hi = rsc::vmax(from, to);
  if (rsc::car::flat_floor_contains(arena.flat, lo, hi)) {
    rsc::Vec3 n;
    return rsc::car::ray_plane(0, from, to, 1.f, out_f, n);
  }
  float best = 1.f;
  bool found = false;
  rsc::for_grid_aabb_tris(grid, lo, hi, [&](int32_t tri) {
    float f = 1.f;
    rsc::Vec3 n;
    if (rsc::car::ray_triangle(arena.tris[tri], from, to, best, f, n)) {
      best = f;
      found = true;
    }
  });
  for (int32_t p = 0; p < rsc::kNumPlanes; ++p) {
    float f = 1.f;
    rsc::Vec3 n;
    if (rsc::car::ray_plane(p, from, to, best, f, n)) {
      best = f;
      found = true;
    }
  }
  out_f = best;
  return found;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: test_grid_bp <soccar dir>\n");
    return 2;
  }
  auto meshes = rsc::load_arena_meshes(argv[1]);
  if (!meshes) return 1;
  const rsc::ArenaGeom geom = rsc::build_arena_geom(*meshes);
  const rsc::Broadphase bp = rsc::build_broadphase(*meshes);
  const rsc::ArenaGrid grid = rsc::build_arena_grid(geom);
  const rsc::ArenaView av = geom.view();
  const rsc::BroadphaseView bv = bp.view();
  const rsc::GridView gv = grid.view();
  rsc::ArenaView av_grid = av;
  av_grid.grid = gv;

  std::printf("grid cells=%zu entries=%zu max_cell=",
              grid.cell_offsets.size() - 1, grid.cell_tris.size());
  uint32_t max_cell = 0;
  for (size_t i = 0; i + 1 < grid.cell_offsets.size(); ++i) {
    max_cell =
        std::max(max_cell, grid.cell_offsets[i + 1] - grid.cell_offsets[i]);
  }
  std::printf("%u\n", max_cell);

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> ux(-4100.f, 4100.f);
  std::uniform_real_distribution<float> uy(-5200.f, 5200.f);
  std::uniform_real_distribution<float> uz(-20.f, 2060.f);
  std::uniform_real_distribution<float> ur(-1.f, 1.f);

  int mismatches = 0;
  int mesh_mismatches = 0;
  int max_ncells = 0;
  for (int i = 0; i < 5000; ++i) {
    const rsc::Vec3 c = rsc::Vec3{ux(rng), uy(rng), uz(rng)} * rsc::kUuToBt;
    const rsc::Vec3 ext = {1.9f, 1.9f, 1.9f};
    int32_t c0[3], c1[3];
    max_ncells = std::max(max_ncells,
                          rsc::grid_cell_bounds(gv, c - ext, c + ext, c0, c1));
    const auto want = qbox_tris_for_aabb(av, bv, c - ext, c + ext);
    const auto got = grid_tris_for_aabb(av, gv, c - ext, c + ext);
    if (want != got) {
      if (mismatches < 5) {
        std::printf("aabb mismatch i=%d want=%zu got=%zu\n", i, want.size(),
                    got.size());
      }
      ++mismatches;
    }
    uint8_t pairs[rsc::kMaxPairs];
    const int32_t np = rsc::find_pairs(bv, c - ext, c + ext, pairs);
    for (int32_t slot = 0; slot < np; ++slot) {
      const int32_t m = pairs[slot];
      if (m >= bv.num_meshes) continue;
      std::vector<int32_t> mw, mg;
      rsc::walk_mesh_leaves(
          av.meshes[m], av.subtrees, av.leaves, c - ext, c + ext,
          [&](int32_t tri) {
            const rsc::Tri& t = av.tris[tri];
            const rsc::Vec3 tlo = rsc::vmin(rsc::vmin(t.a, t.b), t.c);
            const rsc::Vec3 thi = rsc::vmax(rsc::vmax(t.a, t.b), t.c);
            if (rsc::boxes_overlap(tlo, thi, c - ext, c + ext))
              mw.push_back(tri);
          });
      rsc::for_grid_mesh_tris(gv, m, c - ext, c + ext, [&](int32_t tri) {
        const rsc::Tri& t = av.tris[tri];
        const rsc::Vec3 tlo = rsc::vmin(rsc::vmin(t.a, t.b), t.c);
        const rsc::Vec3 thi = rsc::vmax(rsc::vmax(t.a, t.b), t.c);
        if (rsc::boxes_overlap(tlo, thi, c - ext, c + ext)) mg.push_back(tri);
      });
      if (mw != mg) ++mesh_mismatches;
    }
  }

  int ray_mm = 0;
  for (int i = 0; i < 10000; ++i) {
    const rsc::Vec3 from = rsc::Vec3{ux(rng), uy(rng), uz(rng)} * rsc::kUuToBt;
    const rsc::Vec3 dir = rsc::normalized(rsc::Vec3{ur(rng), ur(rng), ur(rng)});
    const rsc::Vec3 to = from + dir * (50.f * rsc::kUuToBt);
    rsc::car::RayHit ref;
    const bool r_ok = rsc::car::ray_arena(av, from, to, ref);
    float gf = 1.f;
    const bool g_ok = ray_grid_match(av, gv, from, to, gf);
    if (r_ok != g_ok || (r_ok && std::fabs(ref.fraction - gf) > 1e-6f)) {
      if (ray_mm < 5) {
        std::printf("ray mismatch i=%d ref=%d(%.6f) grid=%d(%.6f)\n", i,
                    r_ok ? 1 : 0, ref.fraction, g_ok ? 1 : 0, gf);
      }
      ++ray_mm;
    }
  }

  int gather_mm = 0;
  const rsc::car::Config cfg;
  std::uniform_real_distribution<float> uang(-3.14159f, 3.14159f);
  for (int i = 0; i < 5000; ++i) {
    const rsc::Vec3 pos = rsc::Vec3{ux(rng), uy(rng), uz(rng)} * rsc::kUuToBt;
    rsc::ball::ContactList bl_q, bl_g;
    rsc::ball::gather_contacts(av, bv, pos, bl_q);
    rsc::ball::gather_contacts(av_grid, bv, pos, bl_g);
    if (bl_q.count != bl_g.count || bl_q.overflow != bl_g.overflow) {
      ++gather_mm;
    } else {
      for (int c = 0; c < bl_q.count; ++c) {
        if (rsc::length2(bl_q.pts[c].normal - bl_g.pts[c].normal) > 0.f ||
            rsc::length2(bl_q.pts[c].world_a - bl_g.pts[c].world_a) > 0.f ||
            bl_q.pts[c].dist != bl_g.pts[c].dist) {
          ++gather_mm;
          break;
        }
      }
    }
    rsc::car::State cs;
    cs.pos = pos;
    const float yaw = uang(rng);
    const float ch = std::cos(yaw);
    const float sh = std::sin(yaw);
    cs.basis = {{ch, sh, 0.f}, {-sh, ch, 0.f}, {0.f, 0.f, 1.f}};
    rsc::world::CarContacts wc_q, wc_g;
    rsc::world::gather_car_world(cs, cfg, av, bv, wc_q);
    rsc::world::gather_car_world(cs, cfg, av_grid, bv, wc_g);
    if (wc_q.count != wc_g.count || wc_q.overflow != wc_g.overflow) {
      ++gather_mm;
    } else {
      for (int c = 0; c < wc_q.count; ++c) {
        if (rsc::length2(wc_q.pts[c].normal - wc_g.pts[c].normal) > 0.f ||
            rsc::length2(wc_q.pts[c].point - wc_g.pts[c].point) > 0.f ||
            wc_q.pts[c].depth != wc_g.pts[c].depth) {
          ++gather_mm;
          break;
        }
      }
    }
  }

  std::printf(
      "max_ncells=%d aabb_mismatches=%d/5000 mesh_mm=%d "
      "ray_mismatches=%d/10000 gather_mm=%d/10000\n",
      max_ncells, mismatches, mesh_mismatches, ray_mm, gather_mm);
  return (mismatches == 0 && mesh_mismatches == 0 && ray_mm == 0 &&
          gather_mm == 0)
             ? 0
             : 1;
}
