#pragma once

#include <cstdint>

#include "rsc/hd.h"
#include "rsc/vec3.h"

namespace rsc {

constexpr int32_t kMaxClipVertices = 16;

struct ClipPolygon {
  Vec3 v[kMaxClipVertices];
  int32_t count = 0;
};

RSC_HD inline void clip_polygon_plane(const ClipPolygon& in, Vec3 plane_normal,
                                      float plane_dist, ClipPolygon& out) {
  out.count = 0;
  for (int32_t i = 0; i < in.count; ++i) {
    const Vec3 current = in.v[i];
    const Vec3 next = in.v[(i + 1) % in.count];
    const float current_dist = dot(plane_normal, current) - plane_dist;
    const float next_dist = dot(plane_normal, next) - plane_dist;
    const bool current_inside = current_dist <= 0.f;
    const bool next_inside = next_dist <= 0.f;
    if (current_inside && out.count < kMaxClipVertices) {
      out.v[out.count++] = current;
    }
    if (current_inside != next_inside && out.count < kMaxClipVertices) {
      const float t = current_dist / (current_dist - next_dist);
      out.v[out.count++] = current + (next - current) * t;
    }
  }
}

}  // namespace rsc
