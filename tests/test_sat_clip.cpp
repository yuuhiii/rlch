#include <cmath>
#include <cstdio>

#include "rsc/box_tri_sat.h"
#include "rsc/poly_clip.h"

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
  if (ok) return;
  std::printf("FAIL: %s\n", what);
  ++failures;
}

bool near(float a, float b) { return std::fabs(a - b) < 1e-5f; }

void test_clip_keeps_inside_half() {
  rsc::ClipPolygon square;
  square.v[0] = {0.f, 0.f, 0.f};
  square.v[1] = {2.f, 0.f, 0.f};
  square.v[2] = {2.f, 2.f, 0.f};
  square.v[3] = {0.f, 2.f, 0.f};
  square.count = 4;
  rsc::ClipPolygon out;
  rsc::clip_polygon_plane(square, {1.f, 0.f, 0.f}, 1.f, out);
  expect(out.count == 4, "clip count");
  expect(near(out.v[1].x, 1.f) && near(out.v[2].x, 1.f), "clip edge at x=1");
}

void test_clip_empty_when_outside() {
  rsc::ClipPolygon tri;
  tri.v[0] = {3.f, 0.f, 0.f};
  tri.v[1] = {4.f, 0.f, 0.f};
  tri.v[2] = {3.f, 1.f, 0.f};
  tri.count = 3;
  rsc::ClipPolygon out;
  rsc::clip_polygon_plane(tri, {1.f, 0.f, 0.f}, 1.f, out);
  expect(out.count == 0, "fully outside clips to nothing");
}

void test_sat_overlap_and_miss() {
  const rsc::Vec3 half = {1.f, 1.f, 1.f};
  const rsc::Vec3 hit[3] = {
      {-2.f, -2.f, 0.9f}, {2.f, -2.f, 0.9f}, {0.f, 3.f, 0.9f}};
  const rsc::Vec3 miss[3] = {
      {-2.f, -2.f, 1.5f}, {2.f, -2.f, 1.5f}, {0.f, 3.f, 1.5f}};
  const rsc::SatResult a = rsc::sat_box_triangle(half, hit);
  expect(a.overlap, "overlapping triangle");
  expect(near(a.min_depth, 0.1f), "penetration depth 0.1");
  expect(near(a.axis.z, -1.f), "axis points to the box");
  expect(!rsc::sat_box_triangle(half, miss).overlap, "separated triangle");
}

}  // namespace

int main() {
  test_clip_keeps_inside_half();
  test_clip_empty_when_outside();
  test_sat_overlap_and_miss();
  if (failures == 0) std::printf("sat_clip passed\n");
  return failures == 0 ? 0 : 1;
}
