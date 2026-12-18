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

struct Arena1v1 {
  ball::BallState ball;
  car::State cars[2];
  pads::PadState pads;
  uint32_t tick = 2;
  uint32_t rng_state = 1;
  int32_t goal = 0;
  int32_t touch[2] = {0, 0};
  int32_t bump[2] = {0, 0};
  int32_t demo[2] = {0, 0};
  int32_t pickup[2] = {0, 0};
};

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

struct alignas(Arena1v1) Arena1v1Raw {
  uint32_t words[kArena1v1Words];
};

RSC_HD inline Arena1v1 &raw_arena(Arena1v1Raw &raw) {
  return *reinterpret_cast<Arena1v1 *>(raw.words);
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

struct Shared {
  ArenaView arena;
  BroadphaseView bp;
  const pads::PadLayout *layout = nullptr;
  car::Config cfg;
};

} // namespace rsc::env
