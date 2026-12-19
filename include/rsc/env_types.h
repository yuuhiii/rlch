#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "rsc/arena_view.h"
#include "rsc/ball_state.h"
#include "rsc/boost_pads.h"
#include "rsc/broadphase_view.h"
#include "rsc/car_state.h"
#include "rsc/hd.h"

namespace rsc::env {

constexpr float kDt = 1.f / 120.f;
constexpr uint32_t kCarId = 1;
constexpr int32_t kControlWidth = 8;
constexpr int32_t kExportWidth = 13;
constexpr float kGoalThresholdYUu = 5124.25f + 91.25f;
constexpr float kBallKickoffZUu = 92.75f;
constexpr int32_t kExport1v1BallWidth = 9;
constexpr int32_t kExport1v1CarWidth = 20;
constexpr int32_t kExport1v1EventWidth = 7;
constexpr int32_t kExportObsCarWidth = 19;
constexpr int32_t kMaxMatchCars = 6;

constexpr int32_t match_event_width(int32_t num_cars) {
  return 1 + 3 * num_cars;
}

constexpr int32_t match_obs_width(int32_t num_cars) {
  return kExport1v1BallWidth + kExportObsCarWidth * num_cars + pads::kNumPads;
}

RSC_HD constexpr int32_t match_bucket_id(int32_t num_cars) {
  return num_cars <= 2 ? 0 : (num_cars <= 4 ? 1 : 2);
}

RSC_HD constexpr uint32_t pack_mode(int32_t num_blue, int32_t num_orange) {
  const int32_t num_cars = num_blue + num_orange;
  return static_cast<uint32_t>(num_blue) |
         (static_cast<uint32_t>(num_orange) << 8) |
         (static_cast<uint32_t>(num_cars) << 16) |
         (static_cast<uint32_t>(match_bucket_id(num_cars)) << 24);
}

RSC_HD constexpr int32_t mode_num_blue(uint32_t mode) {
  return static_cast<int32_t>(mode & 0xFFu);
}

RSC_HD constexpr int32_t mode_num_cars(uint32_t mode) {
  return static_cast<int32_t>((mode >> 16) & 0xFFu);
}

RSC_HD constexpr int32_t mode_bucket(uint32_t mode) {
  return static_cast<int32_t>((mode >> 24) & 0xFFu);
}

enum CarFlagBits : int32_t {
  kFlagOnGround = 1 << 0,
  kFlagHasJumped = 1 << 1,
  kFlagHasDoubleJumped = 1 << 2,
  kFlagHasFlipped = 1 << 3,
  kFlagIsFlipping = 1 << 4,
  kFlagIsJumping = 1 << 5,
  kFlagIsSupersonic = 1 << 6,
  kFlagIsDemoed = 1 << 7,
  kFlagWorldContact = 1 << 8,
};

template <int32_t C> struct ArenaMatch {
  ball::BallState ball;
  car::State cars[C];
  pads::PadState pads;
  uint32_t tick = 2;
  uint32_t rng_state = 1;
  int32_t goal = 0;
  int32_t touch[C] = {};
  int32_t bump[C] = {};
  int32_t demo[C] = {};
  int32_t pickup[C] = {};
  uint32_t mode = pack_mode(C / 2, C - C / 2);
};

using Arena1v1 = ArenaMatch<2>;

template <class T>
constexpr int32_t kStructWords =
    static_cast<int32_t>(sizeof(T) / sizeof(uint32_t));

constexpr int32_t kArena1v1Words = kStructWords<Arena1v1>;
static_assert(sizeof(Arena1v1) == static_cast<size_t>(kArena1v1Words) * 4);
static_assert(alignof(Arena1v1) >= alignof(uint32_t));

struct SoaBuffer {
  uint32_t *words = nullptr;
  int32_t capacity = 0;
};

using Arena1v1Soa = SoaBuffer;
using ArenaSoa = SoaBuffer;

template <int32_t C> struct alignas(ArenaMatch<C>) ArenaMatchRaw {
  uint32_t words[kStructWords<ArenaMatch<C>>];
};

using Arena1v1Raw = ArenaMatchRaw<2>;

template <int32_t C>
RSC_HD inline ArenaMatch<C> &raw_match(ArenaMatchRaw<C> &raw) {
  return *reinterpret_cast<ArenaMatch<C> *>(raw.words);
}

RSC_HD inline Arena1v1 &raw_arena(Arena1v1Raw &raw) {
  return raw_match<2>(raw);
}

template <class T>
RSC_HD inline void load_soa(const SoaBuffer &soa, int32_t i, T &out) {
  char *dst = reinterpret_cast<char *>(&out);
#if defined(__CUDACC__)
#pragma unroll 1
#endif
  for (int32_t w = 0; w < kStructWords<T>; ++w) {
    const uint32_t val = soa.words[w * soa.capacity + i];
    std::memcpy(dst + w * 4, &val, sizeof(uint32_t));
  }
}

template <class T>
RSC_HD inline void store_soa(const SoaBuffer &soa, int32_t i, const T &a) {
  const char *src = reinterpret_cast<const char *>(&a);
#if defined(__CUDACC__)
#pragma unroll 1
#endif
  for (int32_t w = 0; w < kStructWords<T>; ++w) {
    uint32_t val = 0;
    std::memcpy(&val, src + w * 4, sizeof(uint32_t));
    soa.words[w * soa.capacity + i] = val;
  }
}

RSC_HD inline void load_arena1v1(const Arena1v1Soa &soa, int32_t i,
                                 Arena1v1 &out) {
  load_soa(soa, i, out);
}

RSC_HD inline void store_arena1v1(const Arena1v1Soa &soa, int32_t i,
                                  const Arena1v1 &a) {
  store_soa(soa, i, a);
}

struct Arena {
  ball::BallState ball;
  car::State car;
  pads::PadState pads;
  uint32_t tick = 2;
};

constexpr int32_t kArenaWords = kStructWords<Arena>;
static_assert(sizeof(Arena) == static_cast<size_t>(kArenaWords) * 4);
static_assert(alignof(Arena) >= alignof(uint32_t));

struct alignas(Arena) ArenaRaw {
  uint32_t words[kArenaWords];
};

RSC_HD inline Arena &raw_arena(ArenaRaw &raw) {
  return *reinterpret_cast<Arena *>(raw.words);
}

RSC_HD inline void load_arena(const ArenaSoa &soa, int32_t i, Arena &out) {
  load_soa(soa, i, out);
}

RSC_HD inline void store_arena(const ArenaSoa &soa, int32_t i, const Arena &a) {
  store_soa(soa, i, a);
}

struct InteriorBox {
  Vec3 lo = {1.f, 1.f, 1.f};
  Vec3 hi = {-1.f, -1.f, -1.f};
};

RSC_HD inline bool interior_contains(const InteriorBox &b, Vec3 lo, Vec3 hi) {
  return lo.x >= b.lo.x && lo.y >= b.lo.y && lo.z >= b.lo.z && hi.x <= b.hi.x &&
         hi.y <= b.hi.y && hi.z <= b.hi.z;
}

struct Shared {
  ArenaView arena;
  BroadphaseView bp;
  const pads::PadLayout *layout = nullptr;
  car::Config cfg;
  InteriorBox car_free;
  InteriorBox ball_free;
  InteriorBox ball_floor;
};

} // namespace rsc::env
