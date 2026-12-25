#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "rsc/arena_geom.h"
#include "rsc/car_drive.h"
#include "rsc/cmf.h"

namespace {

using namespace rsc;

constexpr int kColumns = 23;
constexpr int kStateAt = 2;
constexpr int kBoostAt = 14;
constexpr int kControlsAt = 15;
constexpr float kDegrees = 57.29578f;

using Row = std::array<float, kColumns>;

struct Drift {
  float pos_uu = 0.f;
  float angle_deg = 0.f;
};

int g_failures = 0;

void check(bool ok, const char *what) {
  if (ok)
    return;
  ++g_failures;
  std::printf("FAIL %s\n", what);
}

Vec3 vec_at(const Row &r, int at) { return {r[at], r[at + 1], r[at + 2]}; }

car::Mat3 basis_of(const Row &r) {
  const float pitch = r[kStateAt + 6];
  const float yaw = r[kStateAt + 7];
  const float roll = r[kStateAt + 8];
  const float cp = std::cos(pitch), sp = std::sin(pitch);
  const float cy = std::cos(yaw), sy = std::sin(yaw);
  const float cr = std::cos(roll), sr = std::sin(roll);
  car::Mat3 m;
  m.c0 = {cp * cy, cp * sy, sp};
  m.c1 = {cy * sp * sr - cr * sy, sy * sp * sr + cr * cy, -cp * sr};
  m.c2 = {-cr * cy * sp - sr * sy, -cr * sy * sp + sr * cy, cp * cr};
  return m;
}

car::Controls controls_of(const Row &r) {
  const float *a = &r[kControlsAt];
  car::Controls c;
  c.throttle = a[0];
  c.steer = a[1];
  c.pitch = a[2];
  c.yaw = a[3];
  c.roll = a[4];
  c.jump = a[5] > 0.5f;
  c.boost = a[6] > 0.5f;
  c.handbrake = a[7] > 0.5f;
  return c;
}

std::vector<std::vector<Row>> load_kickoffs(const char *path) {
  std::vector<std::vector<Row>> out;
  std::ifstream in(path);
  std::string line;
  std::getline(in, line);
  while (std::getline(in, line)) {
    std::stringstream cells(line);
    std::string cell;
    Row r{};
    for (int i = 0; i < kColumns && std::getline(cells, cell, ','); ++i)
      r[i] = std::stof(cell);
    if (static_cast<size_t>(r[0]) == out.size())
      out.emplace_back();
    out.back().push_back(r);
  }
  return out;
}

Drift drift_of(const car::State &s, const Row &r) {
  const car::Mat3 real = basis_of(r);
  const float trace = dot(s.basis.c0, real.c0) + dot(s.basis.c1, real.c1) +
                      dot(s.basis.c2, real.c2);
  const float cosine = std::fmin(1.f, std::fmax(-1.f, (trace - 1.f) * 0.5f));
  return {length(s.pos * kBtToUu - vec_at(r, kStateAt)),
          std::acos(cosine) * kDegrees};
}

std::vector<Drift> replay(const std::vector<Row> &rows, const car::Config &cfg,
                          const ArenaView &arena) {
  car::State s;
  s.is_on_ground = true;
  s.pos = vec_at(rows[0], kStateAt) * kUuToBt;
  s.vel = vec_at(rows[0], kStateAt + 3) * kUuToBt;
  s.ang_vel = vec_at(rows[0], kStateAt + 9);
  s.basis = basis_of(rows[0]);
  std::vector<Drift> out = {{}};
  for (size_t t = 0; t + 1 < rows.size(); ++t) {
    s.boost = rows[t][kBoostAt];
    car::step(s, controls_of(rows[t]), cfg, arena);
    out.push_back(drift_of(s, rows[t + 1]));
  }
  return out;
}

void check_switch() {
  car::Config cfg;
  check(!cfg.real_game, "real game rules are off by default");
  const float before = car::wheel_ray_length(cfg.wheels.w[0]);
  car::enable_real_game(cfg);
  check(cfg.real_game, "the switch turns the rules on");
  const float reach = car::wheel_ray_length(cfg.wheels.w[0]) - before;
  check(std::fabs(reach * kBtToUu - 2.5f) < 1e-3f, "wheels reach 2.5 uu more");
}

void check_kickoff(int index, const std::vector<Row> &rows,
                   const ArenaView &arena) {
  car::Config real;
  car::enable_real_game(real);
  const auto close = replay(rows, real, arena);
  const auto plain = replay(rows, car::Config{}, arena);
  for (const size_t t : {45u, 80u, 140u, 200u})
    std::printf("kickoff %d tick %3zu: real rules %5.2f uu %5.2f deg, "
                "rocketsim %6.2f uu %5.2f deg\n",
                index, t, close[t].pos_uu, close[t].angle_deg, plain[t].pos_uu,
                plain[t].angle_deg);
  check(close[80].pos_uu < 0.5f && close[80].angle_deg < 0.3f,
        "the first flip follows the live game");
  check(close[140].pos_uu < 2.f && close[140].angle_deg < 0.5f,
        "the flip cancel follows the live game");
  check(close[200].pos_uu < 5.f && close[200].angle_deg < 1.5f,
        "the landing follows the live game");
  check(plain[200].pos_uu > 4.f * close[200].pos_uu,
        "the recording tells both rule sets apart");
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 3) {
    std::printf("usage: test_real_game <soccar dir> <kickoffs csv>\n");
    return 2;
  }
  const auto meshes = load_arena_meshes(argv[1]);
  const auto kickoffs = load_kickoffs(argv[2]);
  if (!meshes || kickoffs.empty()) {
    std::printf("missing meshes or recording\n");
    return 2;
  }
  const ArenaGeom geom = build_arena_geom(*meshes);
  check_switch();
  for (size_t i = 0; i < kickoffs.size(); ++i)
    check_kickoff(static_cast<int>(i), kickoffs[i], geom.view());
  std::printf("%zu kickoffs, %d failures\n", kickoffs.size(), g_failures);
  return g_failures == 0 ? 0 : 1;
}
