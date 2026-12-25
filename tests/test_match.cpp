#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "match_oracle_format.h"
#include "rsc/arena_geom.h"
#include "rsc/broadphase.h"
#include "rsc/cmf.h"
#include "rsc/env_step.h"
#include "rsc/grid_bp.h"
#include "rsc/interior_box.h"

namespace {

namespace mo = rsc::match_oracle;

constexpr float kCarToleranceUu = 15.f;
constexpr float kBallToleranceUu = 15.f;
constexpr float kRadToDeg = 57.29577951f;
constexpr const char *kScenarioNames[mo::kScenarioCount] = {
    "kickoff", "cluster", "scatter"};

struct Tally {
  int passed = 0;
  int total = 0;
};

struct EventTally {
  int oracle = 0;
  int engine = 0;
  int mismatch = 0;

  void add(bool want, bool got) {
    oracle += want ? 1 : 0;
    engine += got ? 1 : 0;
    mismatch += want != got ? 1 : 0;
  }
};

struct Summary {
  Tally scenario[mo::kScenarioCount];
  EventTally touch;
  EventTally bump;
  EventTally demo;
  int demo_state_mismatch = 0;
  float worst_car_uu = 0.f;
  float worst_ball_uu = 0.f;
  float worst_deg = 0.f;
};

rsc::Vec3 v3(const float *f) { return {f[0], f[1], f[2]}; }

rsc::car::Mat3 basis_of(const float *r) {
  return {v3(r), v3(r + 3), v3(r + 6)};
}

float rotation_error_deg(const rsc::car::Mat3 &got, const float *want) {
  const rsc::car::Mat3 w = basis_of(want);
  const float trace =
      rsc::dot(got.c0, w.c0) + rsc::dot(got.c1, w.c1) + rsc::dot(got.c2, w.c2);
  const float c = std::clamp((trace - 1.f) * 0.5f, -1.f, 1.f);
  return std::acos(c) * kRadToDeg;
}

void init_car(rsc::car::State &c, const mo::CarSample &s) {
  c = rsc::car::State{};
  c.pos = v3(s.pos) * rsc::kUuToBt;
  c.vel = v3(s.vel) * rsc::kUuToBt;
  c.ang_vel = v3(s.ang);
  c.basis = basis_of(s.rot);
  c.boost = s.boost;
  c.is_on_ground = (s.flags & mo::kSampleOnGround) != 0;
  c.is_supersonic = rsc::length(v3(s.vel)) >= 2200.f;
  c.supersonic_time = c.is_supersonic ? 0.2f : 0.f;
}

rsc::car::Controls to_controls(const mo::ControlSample &c) {
  return {c.throttle,
          c.steer,
          c.pitch,
          c.yaw,
          c.roll,
          (c.buttons & mo::kButtonJump) != 0,
          (c.buttons & mo::kButtonBoost) != 0,
          (c.buttons & mo::kButtonHandbrake) != 0};
}

bool read_all(std::FILE *in, void *dst, size_t bytes) {
  return std::fread(dst, 1, bytes, in) == bytes;
}

struct Frame {
  mo::BallSample ball;
  mo::CarSample cars[mo::kMaxCars];
};

bool read_frame(std::FILE *in, int num_cars, Frame &f) {
  if (!read_all(in, &f.ball, sizeof(f.ball)))
    return false;
  return read_all(in, f.cars, sizeof(mo::CarSample) * num_cars);
}

template <int32_t C>
void print_dump_line(int t, int k, const rsc::env::ArenaMatch<C> &a,
                     const Frame &want, float err) {
  const rsc::car::State &c = a.cars[k];
  std::printf(
      "t=%3d c=%d err=%7.2f pos=(%7.1f,%7.1f,%6.1f) wpos=(%7.1f,%7.1f,%6.1f) "
      "v=(%6.0f,%6.0f,%5.0f) wv=(%6.0f,%6.0f,%5.0f) ev=%d%d%d/%u\n",
      t, k, err, c.pos.x * rsc::kBtToUu, c.pos.y * rsc::kBtToUu,
      c.pos.z * rsc::kBtToUu, want.cars[k].pos[0], want.cars[k].pos[1],
      want.cars[k].pos[2], c.vel.x * rsc::kBtToUu, c.vel.y * rsc::kBtToUu,
      c.vel.z * rsc::kBtToUu, want.cars[k].vel[0], want.cars[k].vel[1],
      want.cars[k].vel[2], a.touch[k] > 0, a.bump[k] > 0, a.demo[k] > 0,
      want.cars[k].flags >> 8);
}

template <int32_t C>
void compare_events(const rsc::env::ArenaMatch<C> &a, const Frame &want,
                    Summary &sum) {
  for (int32_t k = 0; k < C; ++k) {
    const uint32_t f = want.cars[k].flags;
    sum.touch.add((f & mo::kEventTouch) != 0, a.touch[k] > 0);
    sum.bump.add((f & mo::kEventBumper) != 0, a.bump[k] > 0);
    sum.demo.add((f & mo::kEventDemoBumper) != 0, a.demo[k] > 0);
  }
}

template <int32_t C>
bool run_trajectory(std::FILE *in, int ticks, int index, int dump_idx,
                    const rsc::env::Shared &sh, Summary &sum) {
  int32_t scenario = 0;
  Frame first;
  if (!read_all(in, &scenario, sizeof(scenario)) || !read_frame(in, C, first)) {
    return false;
  }
  rsc::env::ArenaMatch<C> a;
  a.ball = rsc::ball::from_uu(v3(first.ball.pos), v3(first.ball.vel),
                              v3(first.ball.ang));
  for (int32_t k = 0; k < C; ++k)
    init_car(a.cars[k], first.cars[k]);

  bool dead[C] = {};
  float worst_car = 0.f;
  float worst_ball = 0.f;
  float worst_deg = 0.f;
  int first_bad = -1;
  for (int t = 0; t < ticks; ++t) {
    mo::ControlSample raw[C];
    Frame want;
    if (!read_all(in, raw, sizeof(raw[0]) * C) || !read_frame(in, C, want)) {
      return false;
    }
    rsc::car::Controls ctrls[C];
    for (int32_t k = 0; k < C; ++k)
      ctrls[k] = to_controls(raw[k]);
    rsc::env::clear_match_events<C>(a, C);
    rsc::env::step_match_tick<C>(a, ctrls, sh, C / 2, C);
    compare_events<C>(a, want, sum);

    const float ball_err =
        rsc::length(a.ball.pos * rsc::kBtToUu - v3(want.ball.pos));
    worst_ball = std::max(worst_ball, ball_err);
    float tick_worst = ball_err > kBallToleranceUu ? ball_err : 0.f;
    for (int32_t k = 0; k < C; ++k) {
      const bool want_demo = (want.cars[k].flags & mo::kSampleDemoed) != 0;
      if (want_demo != a.cars[k].is_demoed)
        ++sum.demo_state_mismatch;
      if (want_demo || a.cars[k].is_demoed)
        dead[k] = true;
      if (dead[k])
        continue;
      const float err =
          rsc::length(a.cars[k].pos * rsc::kBtToUu - v3(want.cars[k].pos));
      worst_car = std::max(worst_car, err);
      worst_deg = std::max(
          worst_deg, rotation_error_deg(a.cars[k].basis, want.cars[k].rot));
      if (err > kCarToleranceUu)
        tick_worst = std::max(tick_worst, err);
      if (index == dump_idx && (t < 4 || err > 1.f)) {
        print_dump_line<C>(t, k, a, want, err);
      }
    }
    if (first_bad < 0 && tick_worst > 0.f)
      first_bad = t;
  }
  const bool pass =
      worst_car < kCarToleranceUu && worst_ball < kBallToleranceUu;
  if (scenario >= 0 && scenario < mo::kScenarioCount) {
    ++sum.scenario[scenario].total;
    if (pass)
      ++sum.scenario[scenario].passed;
  }
  sum.worst_car_uu = std::max(sum.worst_car_uu, worst_car);
  sum.worst_ball_uu = std::max(sum.worst_ball_uu, worst_ball);
  sum.worst_deg = std::max(sum.worst_deg, worst_deg);
  if (dump_idx == -2 && !pass) {
    std::printf(
        "FAIL traj=%d scenario=%s first_bad_tick=%d car=%.2f ball=%.2f\n",
        index, kScenarioNames[scenario], first_bad, worst_car, worst_ball);
  }
  return true;
}

template <int32_t C>
int run(std::FILE *in, const mo::Header &h, int dump_idx,
        const rsc::env::Shared &sh) {
  Summary sum;
  for (int i = 0; i < h.count; ++i) {
    if (!run_trajectory<C>(in, h.ticks, i, dump_idx, sh, sum)) {
      std::fprintf(stderr, "truncated oracle file at trajectory %d\n", i);
      return 1;
    }
  }
  int passed = 0;
  for (const Tally &t : sum.scenario)
    passed += t.passed;
  std::printf("cars=%d (%dv%d) level=%d ticks=%d\n", C, C / 2, C / 2, h.level,
              h.ticks);
  for (int s = 0; s < mo::kScenarioCount; ++s) {
    std::printf("  %-8s passed %d/%d\n", kScenarioNames[s],
                sum.scenario[s].passed, sum.scenario[s].total);
  }
  std::printf(
      "passed %d/%d worst_car=%.3f uu worst_ball=%.3f uu worst_rot=%.3f deg\n",
      passed, h.count, sum.worst_car_uu, sum.worst_ball_uu, sum.worst_deg);
  std::printf("events oracle/engine/mismatch: touch %d/%d/%d bump %d/%d/%d "
              "demo %d/%d/%d demo_state_mismatch=%d\n",
              sum.touch.oracle, sum.touch.engine, sum.touch.mismatch,
              sum.bump.oracle, sum.bump.engine, sum.bump.mismatch,
              sum.demo.oracle, sum.demo.engine, sum.demo.mismatch,
              sum.demo_state_mismatch);
  return passed == h.count ? 0 : 1;
}

bool header_ok(const mo::Header &h) {
  return h.magic[0] == mo::kMagic[0] && h.magic[1] == mo::kMagic[1] &&
         h.magic[2] == mo::kMagic[2] && h.magic[3] == mo::kMagic[3] &&
         h.version == mo::kVersion && h.count > 0 && h.ticks > 0 &&
         h.cars_per_team >= 1 && h.cars_per_team <= 3;
}

template <int32_t C>
int verify_hot_cold_case(const char *name, rsc::env::ArenaMatch<C> base,
                         const rsc::car::Controls ctrls[C],
                         const rsc::env::Shared &sh, int num_blue, int num_cars,
                         int max_ticks) {
  rsc::env::clear_match_events<C>(base, num_cars);
  rsc::env::ArenaMatch<C> hot = base;
  rsc::env::ArenaMatch<C> cold = base;
  int checked = 0;
  for (int t = 0; t < max_ticks; ++t) {
    if (!rsc::env::step_match_tick_hot<C>(hot, ctrls, sh, num_cars))
      break;
    rsc::env::step_match_tick<C>(cold, ctrls, sh, num_blue, num_cars);
    if (std::memcmp(&hot, &cold, sizeof(hot)) != 0) {
      std::fprintf(stderr, "hot/cold bit mismatch in %s at tick %d\n", name, t);
      return -1;
    }
    ++checked;
  }
  if (checked == 0) {
    std::fprintf(stderr, "hot/cold case %s had 0 hot ticks\n", name);
    return -1;
  }
  return checked;
}

struct FloorBallCase {
  const char *name;
  rsc::Vec3 pos_uu;
  rsc::Vec3 vel_uu;
  rsc::Vec3 ang_vel;
};

int run_floor_hot_cold(const rsc::env::Shared &sh,
                       const rsc::car::Controls ctrls[2]) {
  const float rest_z = rsc::ball::kRadius * rsc::kBtToUu;
  const FloorBallCase cases[] = {
      {"1v1_floor_roll", {1500.f, 1000.f, rest_z}, {800.f, -300.f, 0.f}, {}},
      {"1v1_floor_bounce",
       {-1200.f, 800.f, 300.f},
       {200.f, 100.f, -900.f},
       {1.f, -2.f, 0.5f}},
      {"1v1_floor_skid",
       {600.f, -1500.f, rest_z + 2.f},
       {-1400.f, 900.f, -50.f},
       {4.f, 3.f, -1.f}},
  };
  int total = 0;
  for (const FloorBallCase &fc : cases) {
    rsc::env::ArenaMatch<2> a;
    rsc::env::reset_match_kickoff<2>(a, 23u, 1, 2);
    a.ball = rsc::ball::from_uu(fc.pos_uu, fc.vel_uu, fc.ang_vel);
    const int n = verify_hot_cold_case<2>(fc.name, a, ctrls, sh, 1, 2, 90);
    if (n < 0)
      return -1;
    total += n;
  }
  return total;
}

int run_hot_cold_identity(const rsc::env::Shared &sh) {
  int total = 0;
  rsc::env::ArenaMatch<2> a1v1;
  rsc::env::reset_match_kickoff<2>(a1v1, 7u, 1, 2);
  rsc::car::Controls c1[2] = {{1.f, 0.2f, 0.f, 0.f, 0.f, false, true, false},
                              {1.f, -0.3f, 0.f, 0.f, 0.f, false, true, true}};
  int n = verify_hot_cold_case<2>("1v1_kickoff", a1v1, c1, sh, 1, 2, 40);
  if (n < 0)
    return 1;
  total += n;

  rsc::env::ArenaMatch<2> a1v1_air;
  rsc::env::reset_match_kickoff<2>(a1v1_air, 19u, 1, 2);
  a1v1_air.ball.pos = {0.f, 0.f, 400.f * rsc::kUuToBt};
  a1v1_air.ball.vel = {250.f * rsc::kUuToBt, -150.f * rsc::kUuToBt,
                       450.f * rsc::kUuToBt};
  a1v1_air.cars[0].pos.z = 300.f * rsc::kUuToBt;
  a1v1_air.cars[0].is_on_ground = false;
  rsc::car::Controls c2[2] = {{1.f, 0.f, 0.4f, -0.6f, 0.3f, true, true, false},
                              {0.8f, 0.1f, 0.f, 0.f, 0.f, false, false, false}};
  n = verify_hot_cold_case<2>("1v1_air_ball", a1v1_air, c2, sh, 1, 2, 40);
  if (n < 0)
    return 1;
  total += n;

  rsc::env::ArenaMatch<4> a2v2;
  rsc::env::reset_match_kickoff<4>(a2v2, 99u, 2, 4);
  rsc::car::Controls c4[4] = {{1.f, 0.f, 0.f, 0.f, 0.f, false, true, false},
                              {1.f, 0.4f, 0.f, 0.f, 0.f, false, true, false},
                              {1.f, -0.4f, 0.f, 0.f, 0.f, false, true, false},
                              {0.5f, 0.f, 0.f, 0.f, 0.f, true, false, false}};
  n = verify_hot_cold_case<4>("2v2_kickoff", a2v2, c4, sh, 2, 4, 25);
  if (n < 0)
    return 1;
  total += n;
  n = run_floor_hot_cold(sh, c1);
  if (n < 0)
    return 1;
  total += n;
  std::printf("hot_cold_identity PASSED (%d hot ticks bit-identical)\n", total);
  return 0;
}

template <int32_t C> struct StructWordLoader {
  const rsc::env::ArenaMatch<C> &arena;

  uint32_t word(size_t byte_off) const {
    uint32_t w = 0;
    std::memcpy(&w, reinterpret_cast<const char *>(&arena) + byte_off,
                sizeof(w));
    return w;
  }
};

struct SampleRng {
  uint32_t state;

  float uniform(float lo, float hi) {
    state = state * 1664525u + 1013904223u;
    const float t = static_cast<float>(state >> 8) * (1.f / 16777216.f);
    return lo + (hi - lo) * t;
  }
};

template <int32_t C>
void randomize_arena(rsc::env::ArenaMatch<C> &a, SampleRng &r, int num_cars) {
  a = rsc::env::ArenaMatch<C>{};
  const rsc::Vec3 ball_uu = {r.uniform(-4300.f, 4300.f),
                             r.uniform(-5400.f, 5400.f),
                             r.uniform(0.f, 2100.f)};
  const bool asleep = r.uniform(0.f, 1.f) < 0.5f;
  const rsc::Vec3 vel_uu =
      asleep ? rsc::Vec3{}
             : rsc::Vec3{r.uniform(-2000.f, 2000.f), r.uniform(-2000.f, 2000.f),
                         r.uniform(-2000.f, 2000.f)};
  a.ball = rsc::ball::from_uu(ball_uu, vel_uu, {});
  for (int k = 0; k < num_cars; ++k) {
    const bool near_ball = r.uniform(0.f, 1.f) < 0.4f;
    rsc::Vec3 pos_uu = {r.uniform(-4300.f, 4300.f), r.uniform(-5400.f, 5400.f),
                        r.uniform(0.f, 2100.f)};
    if (near_ball) {
      pos_uu = ball_uu + rsc::Vec3{r.uniform(-400.f, 400.f),
                                   r.uniform(-400.f, 400.f),
                                   r.uniform(-300.f, 300.f)};
    }
    if (r.uniform(0.f, 1.f) < 0.5f)
      pos_uu.z = 17.f;
    const float yaw = r.uniform(-3.14159f, 3.14159f);
    const float c = std::cos(yaw);
    const float s = std::sin(yaw);
    a.cars[k].pos = pos_uu * rsc::kUuToBt;
    a.cars[k].basis = {{c, s, 0.f}, {-s, c, 0.f}, {0.f, 0.f, 1.f}};
    a.cars[k].is_demoed = r.uniform(0.f, 1.f) < 0.05f;
  }
}

template <int32_t C>
int verify_probe_case(const rsc::env::Shared &sh, int num_cars, int samples,
                      uint32_t seed) {
  SampleRng rng{seed};
  int eligible = 0;
  int ineligible = 0;
  for (int i = 0; i < samples; ++i) {
    rsc::env::ArenaMatch<C> a;
    randomize_arena<C>(a, rng, num_cars);
    const bool full = rsc::env::hot_tick_eligible_match<C>(a, sh, num_cars);
    const StructWordLoader<C> ld{a};
    const bool probe = rsc::env::hot_probe_eligible_match<C>(ld, sh, num_cars);
    if (full != probe) {
      std::fprintf(stderr, "probe mismatch C=%d sample %d full=%d probe=%d\n",
                   C, i, full, probe);
      return -1;
    }
    (full ? eligible : ineligible)++;
  }
  if (eligible == 0 || ineligible == 0) {
    std::fprintf(stderr, "probe case C=%d one-sided (%d/%d)\n", C, eligible,
                 ineligible);
    return -1;
  }
  std::printf("  C=%d cars=%d eligible=%d ineligible=%d\n", C, num_cars,
              eligible, ineligible);
  return samples;
}

int run_probe_identity(const rsc::env::Shared &sh) {
  std::printf("probe_identity\n");
  int total = 0;
  const int n2 = verify_probe_case<2>(sh, 2, 4000, 11u);
  const int n4 = verify_probe_case<4>(sh, 4, 4000, 23u);
  const int n6 = verify_probe_case<6>(sh, 6, 4000, 37u);
  const int n3 = verify_probe_case<4>(sh, 3, 2000, 41u);
  if (n2 < 0 || n4 < 0 || n6 < 0 || n3 < 0)
    return 1;
  total = n2 + n4 + n6 + n3;
  std::printf("probe_identity PASSED (%d samples match)\n", total);
  return 0;
}

rsc::car::Mat3 random_rotation(SampleRng &r) {
  const float yaw = r.uniform(-3.14159f, 3.14159f);
  const float pitch = r.uniform(-1.5f, 1.5f);
  const float roll = r.uniform(-3.14159f, 3.14159f);
  const float cy = std::cos(yaw), sy = std::sin(yaw);
  const float cp = std::cos(pitch), sp = std::sin(pitch);
  const float cr = std::cos(roll), sr = std::sin(roll);
  const rsc::Vec3 fwd = {cy * cp, sy * cp, sp};
  const rsc::Vec3 right = {cy * sp * sr - sy * cr, sy * sp * sr + cy * cr,
                           -cp * sr};
  const rsc::Vec3 up = {cy * sp * cr + sy * sr, sy * sp * cr - cy * sr,
                        cp * cr};
  return {fwd, right, up};
}

struct InteriorTally {
  int fast_hits = 0;
  int free_count = 0;
  int blocked_count = 0;
};

bool interior_case(const char *name, const rsc::env::Shared &plain,
                   const rsc::env::Shared &fast, int samples, uint32_t seed,
                   InteriorTally &tally) {
  SampleRng rng{seed};
  const rsc::car::BoxDims dims = rsc::car::box_dims(plain.cfg);
  const float car_thresh = dims.margin + 0.04f;
  for (int i = 0; i < samples; ++i) {
    const rsc::Vec3 pos =
        rsc::Vec3{rng.uniform(-4300.f, 4300.f), rng.uniform(-5400.f, 5400.f),
                  rng.uniform(0.f, 2100.f)} *
        rsc::kUuToBt;
    rsc::car::State s;
    s.pos = pos;
    s.basis = random_rotation(rng);
    rsc::Vec3 lo;
    rsc::Vec3 hi;
    rsc::car::aabb(s, plain.cfg, lo, hi);
    const bool want =
        rsc::env::car_aabb_world_contact_free(lo, hi, car_thresh, plain);
    const bool got =
        rsc::env::car_aabb_world_contact_free(lo, hi, car_thresh, fast);
    if (want != got) {
      std::fprintf(stderr, "interior car mismatch (%s) sample %d\n", name, i);
      return false;
    }
    const rsc::Vec3 pad = {car_thresh, car_thresh, car_thresh};
    tally.fast_hits +=
        rsc::env::interior_contains(fast.car_free, lo - pad, hi + pad) ? 1 : 0;
    (want ? tally.free_count : tally.blocked_count)++;
    const rsc::ball::BallState b = rsc::ball::from_uu(
        {rng.uniform(-4300.f, 4300.f), rng.uniform(-5400.f, 5400.f),
         rng.uniform(0.f, 2100.f)},
        {}, {});
    const bool want_ball = rsc::env::ball_world_contact_free(b, plain);
    const bool got_ball = rsc::env::ball_world_contact_free(b, fast);
    if (want_ball != got_ball) {
      std::fprintf(stderr, "interior ball mismatch (%s) sample %d\n", name, i);
      return false;
    }
    const rsc::ball::GatherBoxes g = rsc::ball::gather_boxes(b.pos);
    tally.fast_hits +=
        rsc::env::interior_contains(fast.ball_free, g.qlo, g.qhi) ? 1 : 0;
    (want_ball ? tally.free_count : tally.blocked_count)++;
  }
  return true;
}

int floor_contact_case(const char *name, const rsc::env::Shared &sh,
                       int samples, uint32_t seed) {
  SampleRng rng{seed};
  int touching = 0;
  const float radius_uu = rsc::ball::kRadius * rsc::kBtToUu;
  for (int i = 0; i < samples; ++i) {
    const rsc::Vec3 pos =
        rsc::Vec3{rng.uniform(-4300.f, 4300.f), rng.uniform(-5400.f, 5400.f),
                  rng.uniform(radius_uu - 4.f, 400.f)} *
        rsc::kUuToBt;
    rsc::ball::BallState b;
    b.pos = pos;
    if (!rsc::env::ball_floor_only(b, sh))
      continue;
    rsc::ball::ContactList list;
    rsc::ball::gather_contacts(sh.arena, sh.bp, pos, list);
    rsc::ball::ListPoint pt;
    const bool hit = rsc::env::ball_floor_contact(pos, sh.bp, pt);
    const bool same = list.count == (hit ? 1 : 0) &&
                      (!hit || std::memcmp(&list.pts[0], &pt, sizeof(pt)) == 0);
    if (!same) {
      std::fprintf(stderr, "floor contact mismatch (%s) sample %d\n", name, i);
      return -1;
    }
    touching += hit ? 1 : 0;
  }
  return touching;
}

int run_interior_identity(const rsc::env::Shared &base,
                          const rsc::ArenaGeom &geom) {
  const rsc::ArenaGrid grid = rsc::build_arena_grid(geom);
  rsc::env::Shared with_grid = base;
  with_grid.arena.grid = grid.view();
  rsc::env::Shared fast_grid = with_grid;
  rsc::env::Shared fast_mesh = base;
  const int32_t n = static_cast<int32_t>(geom.tris.size());
  rsc::env::fill_interior_boxes(fast_grid, geom.tris.data(), n);
  rsc::env::fill_interior_boxes(fast_mesh, geom.tris.data(), n);
  const rsc::env::InteriorBox &cb = fast_grid.car_free;
  const rsc::env::InteriorBox &bb = fast_grid.ball_free;
  std::printf("car box uu: x[%.0f,%.0f] y[%.0f,%.0f] z[%.0f,%.0f]\n",
              cb.lo.x * rsc::kBtToUu, cb.hi.x * rsc::kBtToUu,
              cb.lo.y * rsc::kBtToUu, cb.hi.y * rsc::kBtToUu,
              cb.lo.z * rsc::kBtToUu, cb.hi.z * rsc::kBtToUu);
  std::printf("ball box uu: x[%.0f,%.0f] y[%.0f,%.0f] z[%.0f,%.0f]\n",
              bb.lo.x * rsc::kBtToUu, bb.hi.x * rsc::kBtToUu,
              bb.lo.y * rsc::kBtToUu, bb.hi.y * rsc::kBtToUu,
              bb.lo.z * rsc::kBtToUu, bb.hi.z * rsc::kBtToUu);
  InteriorTally grid_tally;
  InteriorTally mesh_tally;
  if (!interior_case("grid", with_grid, fast_grid, 40000, 5u, grid_tally))
    return 1;
  if (!interior_case("mesh", base, fast_mesh, 20000, 9u, mesh_tally))
    return 1;
  const int floor_grid = floor_contact_case("grid", fast_grid, 40000, 13u);
  const int floor_mesh = floor_contact_case("mesh", fast_mesh, 20000, 17u);
  if (floor_grid < 0 || floor_mesh < 0)
    return 1;
  const rsc::env::InteriorBox &fb = fast_grid.ball_floor;
  std::printf("floor box uu: x[%.0f,%.0f] y[%.0f,%.0f] z[%.0f,%.0f] "
              "touching=%d/%d\n",
              fb.lo.x * rsc::kBtToUu, fb.hi.x * rsc::kBtToUu,
              fb.lo.y * rsc::kBtToUu, fb.hi.y * rsc::kBtToUu,
              fb.lo.z * rsc::kBtToUu, fb.hi.z * rsc::kBtToUu, floor_grid,
              floor_mesh);
  if (floor_grid == 0 || grid_tally.fast_hits == 0 ||
      grid_tally.blocked_count == 0 || grid_tally.free_count == 0) {
    std::fprintf(stderr, "interior test did not exercise both paths\n");
    return 1;
  }
  std::printf("interior_identity PASSED (grid fast=%d free=%d blocked=%d, mesh "
              "fast=%d)\n",
              grid_tally.fast_hits, grid_tally.free_count,
              grid_tally.blocked_count, mesh_tally.fast_hits);
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: test_match <soccar dir> <oracle bin> [dump_idx|-2]\n");
    return 2;
  }
  const int dump_idx = argc >= 4 ? std::atoi(argv[3]) : -1;
  auto meshes = rsc::load_arena_meshes(argv[1]);
  if (!meshes)
    return 1;
  const rsc::ArenaGeom geom = rsc::build_arena_geom(*meshes);
  const rsc::Broadphase bp = rsc::build_broadphase(*meshes);
  const rsc::pads::PadLayout layout = rsc::pads::make_pad_layout();
  rsc::env::Shared sh;
  sh.arena = geom.view();
  sh.bp = bp.view();
  sh.layout = &layout;
  if (argc > 3 && std::strcmp(argv[3], "--real-game") == 0)
    rsc::car::enable_real_game(sh.cfg);
  if (std::strcmp(argv[2], "--hot-cold") == 0) {
    rsc::env::fill_interior_boxes(sh, geom.tris.data(),
                                  static_cast<int32_t>(geom.tris.size()));
    return run_hot_cold_identity(sh);
  }
  if (std::strcmp(argv[2], "--probe") == 0) {
    return run_probe_identity(sh);
  }
  if (std::strcmp(argv[2], "--interior") == 0) {
    return run_interior_identity(sh, geom);
  }

  std::FILE *in = std::fopen(argv[2], "rb");
  if (in == nullptr) {
    std::fprintf(stderr, "cannot open %s\n", argv[2]);
    return 1;
  }
  mo::Header h;
  if (!read_all(in, &h, sizeof(h)) || !header_ok(h)) {
    std::fprintf(stderr, "bad oracle header in %s\n", argv[2]);
    std::fclose(in);
    return 1;
  }
  int rc = 1;
  switch (h.cars_per_team) {
  case 1:
    rc = run<2>(in, h, dump_idx, sh);
    break;
  case 2:
    rc = run<4>(in, h, dump_idx, sh);
    break;
  default:
    rc = run<6>(in, h, dump_idx, sh);
    break;
  }
  std::fclose(in);
  return rc;
}
