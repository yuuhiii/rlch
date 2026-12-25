#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <fstream>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "rsc/arena_geom.h"
#include "rsc/broadphase.h"
#include "rsc/cmf.h"
#include "rsc/env_step.h"
#include "rsc/grid_bp.h"
#include "rsc/interior_box.h"
#include "rsc/zone_build.h"

namespace {

using namespace rsc;

constexpr int32_t kSpawns = 5;
constexpr float kSearchSeconds = 3.6f;
constexpr float kMissCost = 1000.f;
constexpr float kSpeedTiebreak = 0.5f;
constexpr float kAirborneCost = 5.f;
constexpr float kMaxSpeedUu = 2300.f;

using Table = std::vector<std::array<float, 8>>;

struct Segment {
  uint16_t action = 0;
  uint16_t length = 1;
};
using Plan = std::vector<Segment>;

struct Outcome {
  float cost = kMissCost;
  int32_t touch_tick = -1;
  float speed_uu = 0.f;
  float boost_left = 0.f;
  int32_t flip_tick = -1;
  int32_t land_tick = -1;
};

struct Scored {
  Plan plan;
  Outcome outcome;
};

struct Options {
  int32_t ticks = 4;
  int32_t delay = 0;
  int32_t population = 4096;
  int32_t generations = 60;
  int32_t rows = 0;
  bool allow_jump = true;
  bool real_game = false;
};

struct World {
  ArenaGeom geom;
  Broadphase bp;
  ArenaGrid grid;
  pads::PadLayout layout;
  ArenaZones zones;
  env::Shared shared;
};

car::Controls controls_of(const std::array<float, 8>& r) {
  return {.throttle = r[0], .steer = r[1], .pitch = r[2], .yaw = r[3],
          .roll = r[4], .jump = r[5] > 0.5f, .boost = r[6] > 0.5f,
          .handbrake = r[7] > 0.5f};
}

env::ArenaMatch<1> solo_kickoff(int32_t spawn) {
  env::Arena1v1 pair_arena;
  uint32_t seed = 1u;
  while (true) {
    uint32_t state = seed;
    if (env::xorshift32(state) % 5u == static_cast<uint32_t>(spawn)) break;
    ++seed;
  }
  env::reset_1v1_kickoff(pair_arena, seed);
  env::ArenaMatch<1> solo;
  env::reset_match_kickoff<1>(solo, 1u, 1, 1);
  solo.cars[0] = pair_arena.cars[0];
  return solo;
}

class Rollout {
 public:
  Rollout(const World& world, const Table& table, const Options& options,
          int32_t spawn)
      : shared_(world.shared),
        table_(table),
        ticks_(options.ticks),
        delay_(options.delay),
        arena_(solo_kickoff(spawn)) {}

  Outcome run(const Plan& plan) const {
    env::ArenaMatch<1> a = arena_;
    Outcome out;
    int32_t tick = 0;
    car::Controls held = controls_of(table_[plan.front().action]);
    for (const Segment& s : plan) {
      const car::Controls next = controls_of(table_[s.action]);
      for (int32_t i = 0; i < s.length * ticks_; ++i, ++tick) {
        if (i == delay_) held = next;
        env::step_match_tick<1>(a, &held, shared_, 1, 1);
        note_flip(a.cars[0], tick, out);
        if (a.touch[0] != 0) return finish(a, tick + 1, out);
      }
    }
    out.cost = kMissCost + length(a.ball.pos - a.cars[0].pos) * kBtToUu;
    return out;
  }

 private:
  static void note_flip(const car::State& car, int32_t tick, Outcome& out) {
    if (out.flip_tick < 0 && car.is_flipping) out.flip_tick = tick;
    if (out.flip_tick >= 0 && out.land_tick < 0 && car.is_on_ground) {
      out.land_tick = tick;
    }
  }

  static Outcome finish(const env::ArenaMatch<1>& a, int32_t tick,
                        Outcome out) {
    out.touch_tick = tick;
    out.speed_uu = length(a.cars[0].vel) * kBtToUu;
    out.boost_left = a.cars[0].boost;
    out.cost = static_cast<float>(tick) -
               kSpeedTiebreak * out.speed_uu / kMaxSpeedUu;
    if (out.flip_tick >= 0 && out.land_tick < 0) out.cost += kAirborneCost;
    return out;
  }

  const env::Shared& shared_;
  const Table& table_;
  int32_t ticks_;
  int32_t delay_;
  env::ArenaMatch<1> arena_;
};

class Search {
 public:
  Search(const World& world, const Table& table, const Options& options,
         int32_t spawn)
      : table_(table),
        options_(options),
        rollout_(world, table, options, spawn),
        steps_(static_cast<int32_t>(kSearchSeconds * 120.f) / options.ticks),
        rng_(1234u + static_cast<uint32_t>(spawn)) {
    for (int32_t r = 0; r < options.rows; ++r) {
      const auto& row = table[static_cast<size_t>(r)];
      if (!options.allow_jump && row[5] > 0.5f) continue;
      allowed_.push_back(static_cast<uint16_t>(r));
      if (row[6] > 0.5f) boosting_.push_back(static_cast<uint16_t>(r));
      if (row[5] > 0.5f && row[2] < -0.5f) {
        dodges_.push_back(static_cast<uint16_t>(r));
      }
    }
  }

  Scored best() {
    std::vector<Scored> pop(static_cast<size_t>(options_.population));
    for (Scored& s : pop) s.plan = first_plan();
    evaluate(pop, 0);
    const size_t elites = pop.size() / 8;
    for (int32_t g = 0; g < options_.generations; ++g) {
      std::partial_sort(pop.begin(), pop.begin() + elites, pop.end(), cheaper);
      for (size_t i = elites; i < pop.size(); ++i) {
        const size_t a = std::min(pick(elites), pick(elites));
        pop[i].plan = pop[a].plan;
        const size_t edits = 1 + pick(3);
        for (size_t e = 0; e < edits; ++e) mutate(pop[i].plan);
        fit_length(pop[i].plan);
      }
      evaluate(pop, elites);
    }
    return *std::min_element(pop.begin(), pop.end(), cheaper);
  }

  int32_t steps() const { return steps_; }

 private:
  static bool cheaper(const Scored& a, const Scored& b) {
    return a.outcome.cost < b.outcome.cost;
  }

  size_t pick(size_t n) {
    return std::uniform_int_distribution<size_t>(0, n - 1)(rng_);
  }

  uint16_t any_action() {
    return pick(2) == 0 ? boosting_[pick(boosting_.size())]
                        : allowed_[pick(allowed_.size())];
  }

  Segment segment(uint16_t action, size_t max_len) {
    return {action, static_cast<uint16_t>(1 + pick(max_len))};
  }

  uint16_t find_boost(float steer, float pitch, float roll, float jump) const {
    float nearest = 1e9f;
    uint16_t found = boosting_.front();
    for (const uint16_t r : boosting_) {
      const auto& t = table_[r];
      const float miss = std::fabs(t[1] - steer) + std::fabs(t[2] - pitch) +
                         std::fabs(t[4] - roll) + 4.f * std::fabs(t[5] - jump);
      if (miss < nearest) {
        nearest = miss;
        found = r;
      }
    }
    return found;
  }

  Plan first_plan() {
    const size_t fast = static_cast<size_t>(8 / options_.ticks);
    const float side = pick(2) == 0 ? -1.f : 1.f;
    Plan p;
    p.push_back(segment(find_boost(0.f, 0.f, 0.f, 0.f), 6 * fast));
    if (options_.allow_jump && pick(4) != 0) {
      p.push_back(segment(find_boost(side, 0.f, 0.f, 0.f), 2 * fast));
      p.push_back(segment(find_boost(0.f, 0.f, 0.f, 1.f), 2 * fast));
      p.push_back(segment(find_boost(0.f, 0.f, 0.f, 0.f), fast));
      p.push_back(segment(dodges_[pick(dodges_.size())], fast));
      p.push_back(segment(find_boost(0.f, 1.f, -side, 0.f), 8 * fast));
    } else {
      for (size_t i = 0; i < 3; ++i) p.push_back(segment(any_action(), 4));
    }
    p.push_back({find_boost(0.f, 0.f, 0.f, 0.f), 1});
    fit_length(p);
    return p;
  }

  void mutate(Plan& p) {
    const size_t i = pick(p.size());
    switch (pick(6)) {
      case 0:
        p[i].action = any_action();
        break;
      case 1:
        p[i].length = static_cast<uint16_t>(p[i].length + 1 + pick(2));
        break;
      case 2:
        if (p[i].length > 1) --p[i].length;
        break;
      case 3: {
        const size_t j = std::min(i + 1, p.size() - 1);
        if (p[i].length > 1 && j != i) {
          --p[i].length;
          ++p[j].length;
        }
        break;
      }
      case 4:
        p.insert(p.begin() + static_cast<ptrdiff_t>(i),
                 segment(any_action(), 4));
        break;
      default:
        if (p.size() > 2) p.erase(p.begin() + static_cast<ptrdiff_t>(i));
        break;
    }
  }

  void fit_length(Plan& p) const {
    int32_t left = steps_;
    for (size_t i = 0; i < p.size(); ++i) {
      if (p[i].length >= left || i + 1 == p.size()) {
        p[i].length = static_cast<uint16_t>(left);
        p.resize(i + 1);
        return;
      }
      left -= p[i].length;
    }
  }

  void evaluate(std::vector<Scored>& pop, size_t from) const {
    const size_t workers =
        std::max<size_t>(1, std::thread::hardware_concurrency() - 2);
    std::vector<std::jthread> threads;
    for (size_t w = 0; w < workers; ++w) {
      threads.emplace_back([&, w] {
        for (size_t i = from + w; i < pop.size(); i += workers) {
          pop[i].outcome = rollout_.run(pop[i].plan);
        }
      });
    }
  }

  const Table& table_;
  Options options_;
  Rollout rollout_;
  int32_t steps_;
  std::mt19937 rng_;
  std::vector<uint16_t> allowed_;
  std::vector<uint16_t> boosting_;
  std::vector<uint16_t> dodges_;
};

std::optional<Table> read_table(const char* path) {
  std::ifstream in(path);
  if (!in) return std::nullopt;
  Table table;
  std::array<float, 8> row{};
  while (in >> row[0]) {
    for (size_t i = 1; i < row.size(); ++i) {
      if (!(in >> row[i])) return std::nullopt;
    }
    table.push_back(row);
  }
  if (table.empty() || !in.eof()) return std::nullopt;
  return table;
}

bool load_world(const char* mesh_dir, World& w) {
  const auto meshes = load_arena_meshes(mesh_dir);
  if (!meshes) return false;
  w.geom = build_arena_geom(*meshes);
  w.bp = build_broadphase(*meshes);
  w.grid = build_arena_grid(w.geom);
  w.layout = pads::make_pad_layout();
  auto zones = build_arena_zones(w.geom, w.shared.cfg, 2.f);
  if (!zones) return false;
  w.zones = std::move(*zones);
  w.shared.arena = w.geom.view();
  w.shared.arena.grid = w.grid.view();
  w.shared.arena.zones = w.zones.view();
  w.shared.bp = w.bp.view();
  w.shared.layout = &w.layout;
  env::fill_interior_boxes(w.shared, w.geom.tris.data(),
                           static_cast<int32_t>(w.geom.tris.size()));
  return true;
}

void write_spawn(std::FILE* f, int32_t spawn, const Scored& s, bool last) {
  std::fprintf(f, "  {\"spawn\": %d, \"touch_tick\": %d, \"speed\": %.1f, ",
               spawn, s.outcome.touch_tick, s.outcome.speed_uu);
  std::fprintf(f, "\"boost_left\": %.1f, \"flip_tick\": %d, ",
               s.outcome.boost_left, s.outcome.flip_tick);
  std::fprintf(f, "\"land_tick\": %d, \"actions\": [", s.outcome.land_tick);
  bool first = true;
  for (const Segment& seg : s.plan) {
    for (int32_t i = 0; i < seg.length; ++i) {
      std::fprintf(f, first ? "%d" : ", %d", seg.action);
      first = false;
    }
  }
  std::fprintf(f, "]}%s\n", last ? "" : ",");
}

bool read_int(const char* text, int32_t& out) {
  const std::string s = text;
  const auto [end, err] = std::from_chars(s.data(), s.data() + s.size(), out);
  return err == std::errc{} && end == s.data() + s.size();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 8) {
    std::printf(
        "usage: find_openers <mesh_dir> <table.txt> <out.json> <ticks> "
        "<population> <generations> <delay> [rows] [--no-jump] "
        "[--real-game]\n");
    return 2;
  }
  Options options;
  const auto table = read_table(argv[2]);
  if (!table || !read_int(argv[4], options.ticks) ||
      !read_int(argv[5], options.population) ||
      !read_int(argv[6], options.generations) ||
      !read_int(argv[7], options.delay)) {
    std::printf("bad table or numbers\n");
    return 2;
  }
  options.rows = static_cast<int32_t>(table->size());
  for (int i = 8; i < argc; ++i) {
    if (std::string(argv[i]) == "--no-jump") {
      options.allow_jump = false;
    } else if (std::string(argv[i]) == "--real-game") {
      options.real_game = true;
    } else if (!read_int(argv[i], options.rows)) {
      std::printf("unknown argument %s\n", argv[i]);
      return 2;
    }
  }
  if (options.ticks < 1 || options.ticks > 8 || options.delay < 0 ||
      options.delay >= options.ticks || options.population < 16 ||
      options.rows < 1 ||
      options.rows > static_cast<int32_t>(table->size())) {
    std::printf("arguments out of range\n");
    return 2;
  }
  World world;
  if (options.real_game) car::enable_real_game(world.shared.cfg);
  if (!load_world(argv[1], world)) {
    std::printf("cannot load arena meshes from %s\n", argv[1]);
    return 2;
  }
  std::FILE* f = std::fopen(argv[3], "w");
  if (f == nullptr) {
    std::printf("cannot write %s\n", argv[3]);
    return 2;
  }
  std::fprintf(f,
               "{\"ticks\": %d, \"delay\": %d, \"physics\": \"%s\", "
               "\"openers\": [\n",
               options.ticks, options.delay,
               options.real_game ? "real_game" : "rocketsim");
  for (int32_t spawn = 0; spawn < kSpawns; ++spawn) {
    Search search(world, *table, options, spawn);
    const Scored s = search.best();
    std::printf("spawn %d touch %d ticks %.3f s speed %.0f flip %d land %d\n",
                spawn, s.outcome.touch_tick,
                static_cast<double>(s.outcome.touch_tick) / 120.0,
                static_cast<double>(s.outcome.speed_uu), s.outcome.flip_tick,
                s.outcome.land_tick);
    std::fflush(stdout);
    write_spawn(f, spawn, s, spawn + 1 == kSpawns);
  }
  std::fprintf(f, "]}\n");
  return std::fclose(f) == 0 ? 0 : 1;
}
