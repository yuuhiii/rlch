#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

#include "rsc/arena_geom.h"
#include "rsc/ball_contacts.h"
#include "rsc/ball_narrow.h"
#include "rsc/car_mesh.h"
#include "rsc/car_wheels.h"
#include "rsc/zone_view.h"

namespace rsc {

constexpr float kZoneCell = 0.5f;
constexpr float kZoneSlack = 0.01f;
constexpr float kZoneRaySlack = 0.05f;

struct ZoneLists {
  ZoneTable shape;
  std::vector<uint32_t> cells;
  std::vector<uint16_t> tris;

  ZoneTable view() const {
    ZoneTable v = shape;
    v.cells = cells.data();
    v.tris = tris.data();
    return v;
  }
};

struct ArenaZones {
  ZoneLists ray;
  ZoneLists ball;
  ZoneLists car;

  ZoneSet view() const { return {ray.view(), ball.view(), car.view()}; }
};

namespace zone_detail {

struct Entry {
  uint32_t cell;
  uint16_t tri;
};

inline bool voxel_near_tri(const Tri &t, Vec3 center, float size, float reach,
                           int32_t splits) {
  constexpr float kHalfDiagonal = 0.8661f;
  const Vec3 gap =
      ball::closest_point_triangle(center, t.a, t.b, t.c) - center;
  const float dist2 = length2(gap);
  if (dist2 <= reach * reach)
    return true;
  const float limit = reach + size * kHalfDiagonal;
  if (dist2 > limit * limit)
    return false;
  if (splits == 0)
    return true;
  const float q = size * 0.25f;
  for (int32_t i = 0; i < 8; ++i) {
    const Vec3 step = {i & 1 ? q : -q, i & 2 ? q : -q, i & 4 ? q : -q};
    if (voxel_near_tri(t, center + step, size * 0.5f, reach, splits - 1))
      return true;
  }
  return false;
}

inline ZoneTable zone_shape(const std::vector<Tri> &tris, float reach,
                            float cell) {
  Vec3 lo = {1e30f, 1e30f, 1e30f};
  Vec3 hi = {-1e30f, -1e30f, -1e30f};
  for (const Tri &t : tris) {
    lo = vmin(lo, vmin(vmin(t.a, t.b), t.c));
    hi = vmax(hi, vmax(vmax(t.a, t.b), t.c));
  }
  const float border = reach + cell;
  ZoneTable shape;
  shape.lo = lo - Vec3{border, border, border};
  shape.inv_cell = 1.f / cell;
  const Vec3 span = (hi - lo + Vec3{border, border, border} * 2.f) / cell;
  shape.nx = static_cast<int32_t>(span.x) + 1;
  shape.ny = static_cast<int32_t>(span.y) + 1;
  shape.nz = static_cast<int32_t>(span.z) + 1;
  return shape;
}

inline void add_tri(const ZoneTable &shape, const Tri &t, uint16_t index,
                    float reach, float cell, std::vector<Entry> &out) {
  const Vec3 pad = {reach, reach, reach};
  const Vec3 lo =
      (vmin(vmin(t.a, t.b), t.c) - pad - shape.lo) * shape.inv_cell;
  const Vec3 hi =
      (vmax(vmax(t.a, t.b), t.c) + pad - shape.lo) * shape.inv_cell;
  for (int32_t z = static_cast<int32_t>(lo.z); z <= static_cast<int32_t>(hi.z);
       ++z) {
    for (int32_t y = static_cast<int32_t>(lo.y);
         y <= static_cast<int32_t>(hi.y); ++y) {
      for (int32_t x = static_cast<int32_t>(lo.x);
           x <= static_cast<int32_t>(hi.x); ++x) {
        const Vec3 center =
            shape.lo + Vec3{static_cast<float>(x) + 0.5f,
                            static_cast<float>(y) + 0.5f,
                            static_cast<float>(z) + 0.5f} *
                           cell;
        if (voxel_near_tri(t, center, cell, reach, 1)) {
          out.push_back({static_cast<uint32_t>(
                             (z * shape.ny + y) * shape.nx + x),
                         index});
        }
      }
    }
  }
}

inline uint64_t list_hash(const uint16_t *ids, uint32_t count) {
  uint64_t h = 1469598103934665603ull;
  for (uint32_t i = 0; i < count; ++i)
    h = (h ^ ids[i]) * 1099511628211ull;
  return h;
}

inline bool pack_lists(const std::vector<uint32_t> &first,
                       const std::vector<uint16_t> &ids, ZoneLists &out) {
  std::unordered_multimap<uint64_t, uint32_t> seen;
  for (size_t c = 0; c + 1 < first.size(); ++c) {
    const uint32_t count = first[c + 1] - first[c];
    if (count == 0)
      continue;
    if (count > kZoneMaxTris || out.tris.size() > kZoneMaxOffset)
      return false;
    const uint16_t *list = ids.data() + first[c];
    const uint64_t key = list_hash(list, count);
    const auto [begin, end] = seen.equal_range(key);
    const auto match = std::find_if(begin, end, [&](const auto &kv) {
      const uint32_t cell = kv.second;
      return (cell & kZoneMaxTris) == count &&
             std::equal(list, list + count,
                        out.tris.begin() + (cell >> kZoneCountBits));
    });
    if (match != end) {
      out.cells[c] = match->second;
      continue;
    }
    const uint32_t cell =
        static_cast<uint32_t>(out.tris.size()) << kZoneCountBits | count;
    out.tris.insert(out.tris.end(), list, list + count);
    out.cells[c] = cell;
    seen.emplace(key, cell);
  }
  return true;
}

} // namespace zone_detail

inline std::optional<ZoneLists> build_zone_lists(const std::vector<Tri> &tris,
                                                 float reach, float cell,
                                                 bool skip_flat) {
  ZoneLists out;
  out.shape = zone_detail::zone_shape(tris, reach, cell);
  std::vector<zone_detail::Entry> entries;
  for (size_t i = 0; i < tris.size(); ++i) {
    if (skip_flat && world::is_flat_plane_tri(tris[i]))
      continue;
    zone_detail::add_tri(out.shape, tris[i], static_cast<uint16_t>(i), reach,
                         cell, entries);
  }
  const size_t num_cells = static_cast<size_t>(out.shape.nx) *
                           static_cast<size_t>(out.shape.ny) *
                           static_cast<size_t>(out.shape.nz);
  std::vector<uint32_t> first(num_cells + 1, 0u);
  for (const auto &e : entries)
    ++first[e.cell + 1];
  for (size_t c = 0; c < num_cells; ++c)
    first[c + 1] += first[c];
  std::vector<uint32_t> next(first.begin(), first.end() - 1);
  std::vector<uint16_t> ids(entries.size());
  for (const auto &e : entries)
    ids[next[e.cell]++] = e.tri;
  out.cells.assign(num_cells, 0u);
  if (!zone_detail::pack_lists(first, ids, out))
    return std::nullopt;
  return out;
}

inline std::optional<ArenaZones> build_arena_zones(const ArenaGeom &geom,
                                                   const car::Config &cfg,
                                                   float cell = kZoneCell) {
  float ray_length = 0.f;
  for (const car::WheelSpec &spec : cfg.wheels.w)
    ray_length = std::max(ray_length, car::wheel_ray_length(spec));
  const car::BoxDims dims = car::box_dims(cfg);
  const float car_reach =
      length(dims.core) + dims.margin + world::car_breaking_threshold(cfg);
  const float ball_reach = ball::kRadius + ball::breaking_threshold();
  auto ray = build_zone_lists(geom.tris, ray_length * 0.5f + kZoneRaySlack,
                              cell, false);
  auto ball = build_zone_lists(geom.tris, ball_reach + kZoneSlack, cell, false);
  auto car = build_zone_lists(geom.tris, car_reach + kZoneSlack, cell, true);
  if (!ray || !ball || !car)
    return std::nullopt;
  return ArenaZones{std::move(*ray), std::move(*ball), std::move(*car)};
}

} // namespace rsc
