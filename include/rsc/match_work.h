#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "rsc/env_step.h"
#include "rsc/env_types.h"
#include "rsc/hd.h"
#include "rsc/hot_soa.h"
#include "rsc/rl_step.h"

namespace rsc::rl {

constexpr int32_t kNearCap = 32;
constexpr int32_t kPlaneCap = kNumPlanes;
constexpr int32_t kSolveBuckets = 8;
constexpr int32_t kRaysPerArena = 8;
constexpr int32_t kMinLanes = 8192;

enum TickFlag : uint32_t {
  kTickAlive = 1u << 0,
  kTickAsleep = 1u << 1,
  kTickBallFree = 1u << 2,
  kTickBallSolved = 1u << 3,
  kTickCarSolved = 1u << 4,
  kTickCarFree = 1u << 6,
  kTickDemoed = 1u << 8,
  kTickHit = 1u << 10,
  kTickBump = 1u << 12,
  kTickDemo = 1u << 14,
};

struct RayResult {
  float fraction = 1.f;
  Vec3 normal;
};

constexpr int32_t kContactWords = env::kStructWords<world::CarContact>;
constexpr int32_t kBallPointWords = env::kStructWords<ball::ListPoint>;
constexpr int32_t kPairPointWords = env::kStructWords<carcar::Contact>;
constexpr int32_t kForceWords = env::kStructWords<car::Forces>;
constexpr int32_t kRayWords = env::kStructWords<RayResult>;
constexpr int32_t kWheelWords = env::kStructWords<car::Wheel>;

constexpr int32_t kWorkFlags = 0;
constexpr int32_t kWorkBallCount = kWorkFlags + 1;
constexpr int32_t kWorkPairCount = kWorkBallCount + 1;
constexpr int32_t kWorkPreBoost = kWorkPairCount + 1;
constexpr int32_t kWorkTriCount = kWorkPreBoost + 2;
constexpr int32_t kWorkPlaneCount = kWorkTriCount + 2;
constexpr int32_t kWorkNearCount = kWorkPlaneCount + 2;
constexpr int32_t kWorkForces = kWorkNearCount + 2;
constexpr int32_t kWorkRays = kWorkForces + 2 * kForceWords;
constexpr int32_t kWorkTriPts = kWorkRays + kRaysPerArena * kRayWords;
constexpr int32_t kWorkPlanePts =
    kWorkTriPts + 2 * world::kMaxCarContacts * kContactWords;
constexpr int32_t kWorkBallPts = kWorkPlanePts + 2 * kPlaneCap * kContactWords;
constexpr int32_t kWorkPairPts =
    kWorkBallPts + ball::kMaxContacts * kBallPointWords;
constexpr int32_t kWorkNear = kWorkPairPts + 4 * kPairPointWords;
constexpr int32_t kWorkWords = kWorkNear + 2 * kNearCap;

enum WorkQueue : int32_t {
  kQueueRays = 0,
  kQueueSpans = 1,
  kQueueNear = 2,
  kQueuePairs = 3,
  kQueueBall = 4,
  kQueueSolveCar = 5,
  kQueueSolveBall = kQueueSolveCar + kSolveBuckets,
  kQueueSolveMatch = kQueueSolveBall + kSolveBuckets,
  kNumQueues = kQueueSolveMatch + kSolveBuckets,
};

struct RayItem {
  Vec3 from;
  Vec3 to;
  ZoneSpan span;
  uint32_t id = 0;
};

struct SpanItem {
  uint32_t id = 0;
  ZoneSpan span;
};

RSC_HD constexpr int32_t queue_words(int32_t queue) {
  if (queue == kQueueRays)
    return kRaysPerArena * env::kStructWords<RayItem>;
  if (queue == kQueueSpans)
    return 2 * env::kStructWords<SpanItem>;
  if (queue == kQueueNear)
    return 2;
  return queue >= kQueueSolveCar && queue < kQueueSolveBall ? 2 : 1;
}

RSC_HD constexpr int32_t queue_offset(int32_t queue) {
  int32_t at = 0;
  for (int32_t q = 0; q < queue; ++q)
    at += queue_words(q);
  return at;
}

constexpr int32_t kQueueWords = queue_offset(kNumQueues);

struct StepArgs {
  env::Arena1v1Soa state;
  env::SoaBuffer work;
  uint32_t *queues = nullptr;
  uint32_t *counters = nullptr;
  const float *controls = nullptr;
  StepAccum *accum = nullptr;
  int32_t count = 0;
  int32_t ticks = 0;
  env::Shared shared;
};

RSC_HD inline uint32_t claim_slot(uint32_t *counter) {
#if defined(__CUDA_ARCH__)
  const unsigned int mask = __activemask();
  unsigned int below = 0u;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(below));
  const int rank = __popc(mask & below);
  unsigned int base = 0u;
  if (rank == 0)
    base = atomicAdd(counter, static_cast<unsigned int>(__popc(mask)));
  base = __shfl_sync(mask, base, __ffs(mask) - 1);
  return base + static_cast<unsigned int>(rank);
#else
  return (*counter)++;
#endif
}

template <int32_t First, int32_t Last>
RSC_HD inline void load_range(const env::SoaBuffer &s, uint32_t i, int32_t word,
                              void *out) {
  const size_t stride = static_cast<size_t>(s.capacity);
  const uint32_t *src =
      s.words + static_cast<size_t>(word + First) * stride + i;
  RSC_UNROLL
  for (int32_t w = First; w < Last; ++w) {
    const uint32_t val = *src;
    std::memcpy(static_cast<char *>(out) + w * 4, &val, sizeof(uint32_t));
    src += stride;
  }
}

template <int32_t First, int32_t Last>
RSC_HD inline void store_range(const env::SoaBuffer &s, uint32_t i,
                               int32_t word, const void *in) {
  const size_t stride = static_cast<size_t>(s.capacity);
  uint32_t *dst = s.words + static_cast<size_t>(word + First) * stride + i;
  RSC_UNROLL
  for (int32_t w = First; w < Last; ++w) {
    uint32_t val = 0u;
    std::memcpy(&val, static_cast<const char *>(in) + w * 4, sizeof(uint32_t));
    *dst = val;
    dst += stride;
  }
}

template <class T>
RSC_HD inline T load_as(const env::SoaBuffer &s, uint32_t i, int32_t word) {
  T out;
  load_range<0, env::kStructWords<T>>(s, i, word, &out);
  return out;
}

template <class T>
RSC_HD inline void store_as(const env::SoaBuffer &s, uint32_t i, int32_t word,
                            const T &in) {
  store_range<0, env::kStructWords<T>>(s, i, word, &in);
}

RSC_HD inline uint32_t *queue_counter(const StepArgs &p, int32_t tick,
                                      int32_t queue) {
  return p.counters + tick * kNumQueues + queue;
}

RSC_HD inline env::SoaBuffer queue_items(const StepArgs &p, int32_t queue,
                                         int32_t per_arena) {
  const size_t offset = static_cast<size_t>(queue_offset(queue));
  return {p.queues + offset * static_cast<size_t>(p.work.capacity),
          p.work.capacity * per_arena};
}

RSC_HD inline env::SoaBuffer ray_items(const StepArgs &p) {
  return queue_items(p, kQueueRays, kRaysPerArena);
}

RSC_HD inline env::SoaBuffer span_items(const StepArgs &p) {
  return queue_items(p, kQueueSpans, 2);
}

RSC_HD inline int32_t lane_count(uint32_t items, int32_t threads) {
  const int32_t count = static_cast<int32_t>(items);
  const int32_t floor = count < kMinLanes ? count : kMinLanes;
  const int32_t lanes = count / 4 > floor ? count / 4 : floor;
  return lanes < threads ? lanes : threads;
}

RSC_HD inline void push_id(const StepArgs &p, int32_t tick, int32_t queue,
                           int32_t per_arena, uint32_t id) {
  const uint32_t slot = claim_slot(queue_counter(p, tick, queue));
  queue_items(p, queue, per_arena).words[slot] = id;
}

RSC_HD inline void push_bucket(const StepArgs &p, int32_t tick, int32_t first,
                               int32_t per_arena, int32_t bucket, uint32_t id) {
  const uint32_t slot = claim_slot(queue_counter(p, tick, first + bucket));
  const env::SoaBuffer items = queue_items(p, first, per_arena);
  items.words[static_cast<size_t>(bucket) * items.capacity + slot] = id;
}

RSC_HD inline bool pop_bucket(const StepArgs &p, int32_t tick, int32_t first,
                              int32_t per_arena, uint32_t slot, uint32_t &id) {
  const uint32_t *counts = queue_counter(p, tick, first);
  const env::SoaBuffer items = queue_items(p, first, per_arena);
  RSC_NO_UNROLL
  for (int32_t b = kSolveBuckets - 1; b >= 0; --b) {
    const uint32_t count = counts[b];
    if (slot < count) {
      id = items.words[static_cast<size_t>(b) * items.capacity + slot];
      return true;
    }
    slot -= count;
  }
  return false;
}

RSC_HD inline uint32_t car_id(const StepArgs &p, int32_t i, int32_t k) {
  return static_cast<uint32_t>(k * p.work.capacity + i);
}

struct CarSlot {
  int32_t i = 0;
  int32_t k = 0;
};

RSC_HD inline CarSlot car_slot(const StepArgs &p, uint32_t id) {
  const uint32_t capacity = static_cast<uint32_t>(p.work.capacity);
  const bool second = id >= capacity;
  return {static_cast<int32_t>(second ? id - capacity : id), second ? 1 : 0};
}

constexpr int32_t kBallVel = offsetof(ball::BallState, vel) / 4;
constexpr int32_t kCarVel = offsetof(car::State, vel) / 4;
constexpr int32_t kCarBasis = offsetof(car::State, basis) / 4;
constexpr int32_t kCarTimers = offsetof(car::State, jump_time) / 4;
constexpr int32_t kCarBoost = offsetof(car::State, boost) / 4;
constexpr int32_t kCarSupersonic = offsetof(car::State, supersonic_time) / 4;
constexpr int32_t kCarWheels = offsetof(car::State, wheels) / 4;
constexpr int32_t kCarFlags = offsetof(car::State, is_on_ground) / 4;
constexpr int32_t kCarTail = offsetof(car::State, flip_rel_torque) / 4;
constexpr int32_t kCarDemoed = offsetof(car::State, is_demoed) / 4;
constexpr int32_t kCarEnd = env::kStructWords<car::State>;

RSC_HD constexpr int32_t car_word(int32_t k) {
  return static_cast<int32_t>(offsetof(env::Arena1v1, cars) / 4) + k * kCarEnd;
}

RSC_HD inline void load_pose(const StepArgs &p, int32_t i, int32_t k,
                             car::State &c) {
  load_range<0, kCarVel>(p.state, i, car_word(k), &c);
  load_range<kCarBasis, kCarTimers>(p.state, i, car_word(k), &c);
}

RSC_HD inline void load_moving(const StepArgs &p, int32_t i, int32_t k,
                               car::State &c) {
  load_range<0, kCarTimers>(p.state, i, car_word(k), &c);
  load_range<kCarDemoed, kCarEnd>(p.state, i, car_word(k), &c);
}

RSC_HD inline void load_driven(const StepArgs &p, int32_t i, int32_t k,
                               car::State &c) {
  load_range<0, kCarWheels>(p.state, i, car_word(k), &c);
  load_range<kCarFlags, kCarEnd>(p.state, i, car_word(k), &c);
}

RSC_HD inline void store_driven(const StepArgs &p, int32_t i, int32_t k,
                                const car::State &c) {
  store_range<kCarVel, kCarBasis>(p.state, i, car_word(k), &c);
  store_range<kCarTimers, kCarWheels>(p.state, i, car_word(k), &c);
  store_range<kCarFlags, kCarEnd>(p.state, i, car_word(k), &c);
}

RSC_HD inline void load_free(const StepArgs &p, int32_t i, int32_t k,
                             car::State &c) {
  load_moving(p, i, k, c);
  load_range<kCarBoost, kCarBoost + 1>(p.state, i, car_word(k), &c);
  load_range<kCarSupersonic, kCarSupersonic + 1>(p.state, i, car_word(k), &c);
  load_range<kCarFlags, kCarTail>(p.state, i, car_word(k), &c);
}

RSC_HD inline void store_free(const StepArgs &p, int32_t i, int32_t k,
                              const car::State &c) {
  store_range<0, kCarTimers>(p.state, i, car_word(k), &c);
  store_range<kCarSupersonic, kCarSupersonic + 1>(p.state, i, car_word(k), &c);
  store_range<kCarFlags, kCarTail>(p.state, i, car_word(k), &c);
}

RSC_HD inline void load_solved(const StepArgs &p, int32_t i, int32_t k,
                               car::State &c) {
  load_free(p, i, k, c);
  load_range<kCarTail, kCarDemoed>(p.state, i, car_word(k), &c);
}

RSC_HD inline void store_solved(const StepArgs &p, int32_t i, int32_t k,
                                const car::State &c) {
  store_free(p, i, k, c);
  store_range<kCarTail, kCarEnd>(p.state, i, car_word(k), &c);
}

} // namespace rsc::rl
