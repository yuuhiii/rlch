#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>

#include "rsc/car_drive.h"

namespace {

using rsc::car::CurvePoint;

template <int N> float ref_curve(const CurvePoint (&pts)[N], float input) {
  if (input <= pts[0].x)
    return pts[0].y;
  for (int i = 1; i < N; ++i) {
    if (pts[i].x > input) {
      const float range = pts[i].x - pts[i - 1].x;
      const float diff = pts[i].y - pts[i - 1].y;
      return pts[i - 1].y + diff * ((input - pts[i - 1].x) / range);
    }
  }
  return pts[N - 1].y;
}

template <int N>
int32_t check_curve(const CurvePoint (&pts)[N], float lo, float hi) {
  std::mt19937 rng(77u);
  std::uniform_real_distribution<float> u(lo, hi);
  int32_t bad = 0;
  auto probe = [&](float v) {
    const float got = rsc::car::eval_curve(pts, v);
    const float want = ref_curve(pts, v);
    if (std::bit_cast<uint32_t>(got) != std::bit_cast<uint32_t>(want))
      ++bad;
  };
  for (int i = 0; i < 400000; ++i)
    probe(u(rng));
  for (const CurvePoint &p : pts) {
    probe(p.x);
    probe(std::nextafter(p.x, -1e30f));
    probe(std::nextafter(p.x, 1e30f));
  }
  probe(std::numeric_limits<float>::quiet_NaN());
  probe(std::numeric_limits<float>::infinity());
  probe(-std::numeric_limits<float>::infinity());
  probe(-0.f);
  return bad;
}

} // namespace

int main() {
  const CurvePoint steer[] = {{0.f, 0.53356f},    {500.f, 0.31930f},
                              {1000.f, 0.18203f}, {1500.f, 0.10570f},
                              {1750.f, 0.08507f}, {3000.f, 0.03454f}};
  const CurvePoint slide[] = {{0.f, 0.39235f}, {2500.f, 0.12610f}};
  const CurvePoint torque[] = {{0.f, 1.f}, {1400.f, 0.1f}, {1410.f, 0.f}};
  const CurvePoint lat[] = {{0.f, 1.f}, {1.f, 0.2f}};
  const CurvePoint hb[] = {{0.f, 0.5f}, {1.f, 0.9f}};
  const CurvePoint sticky[] = {{0.f, 0.1f}, {0.7075f, 0.5f}, {1.f, 1.f}};
  const int32_t bad =
      check_curve(steer, -100.f, 4000.f) + check_curve(slide, -100.f, 3000.f) +
      check_curve(torque, -10.f, 1500.f) + check_curve(lat, -0.5f, 1.5f) +
      check_curve(hb, -0.5f, 1.5f) + check_curve(sticky, -1.5f, 1.5f);
  std::printf("drive curves: %d mismatches\n", bad);
  return bad == 0 ? 0 : 1;
}
