#pragma once

#include <cstdint>

#include "rsc/hd.h"
#include "rsc/vec3.h"

namespace rsc {

struct ZoneTable {
  Vec3 lo;
  float inv_cell = 0.f;
  int32_t nx = 0;
  int32_t ny = 0;
  int32_t nz = 0;
  const uint32_t *cells = nullptr;
  const uint16_t *tris = nullptr;
};

struct ZoneSet {
  ZoneTable ray;
  ZoneTable ball;
  ZoneTable car;
};

struct ZoneSpan {
  uint32_t at = 0;
  uint32_t end = 0;
};

constexpr uint32_t kZoneCountBits = 8;
constexpr uint32_t kZoneMaxTris = (1u << kZoneCountBits) - 1u;
constexpr uint32_t kZoneMaxOffset = (1u << (32u - kZoneCountBits)) - 1u;

RSC_HD inline bool has_zones(const ZoneSet &zones) {
#if defined(__CUDA_ARCH__)
  (void)zones;
  return true;
#else
  return zones.ball.cells != nullptr;
#endif
}

RSC_HD inline ZoneSpan zone_span(const ZoneTable &zone, Vec3 p) {
  const Vec3 f = (p - zone.lo) * zone.inv_cell;
  const bool inside = f.x >= 0.f && f.y >= 0.f && f.z >= 0.f &&
                      f.x < static_cast<float>(zone.nx) &&
                      f.y < static_cast<float>(zone.ny) &&
                      f.z < static_cast<float>(zone.nz);
  if (!inside)
    return {};
  const int32_t x = static_cast<int32_t>(f.x);
  const int32_t y = static_cast<int32_t>(f.y);
  const int32_t z = static_cast<int32_t>(f.z);
  const uint32_t cell = zone.cells[(z * zone.ny + y) * zone.nx + x];
  const uint32_t at = cell >> kZoneCountBits;
  return {at, at + (cell & kZoneMaxTris)};
}

} // namespace rsc
