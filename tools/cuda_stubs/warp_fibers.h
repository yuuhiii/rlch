#pragma once

#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
__declspec(dllimport) void* __stdcall ConvertThreadToFiber(void*);
__declspec(dllimport) int __stdcall ConvertFiberToThread();
__declspec(dllimport) void* __stdcall CreateFiberEx(size_t, size_t,
                                                    unsigned long,
                                                    void(__stdcall*)(void*),
                                                    void*);
__declspec(dllimport) void __stdcall SwitchToFiber(void*);
__declspec(dllimport) void __stdcall DeleteFiber(void*);
}

namespace rsc_cuda_stub {

[[noreturn]] inline void fiber_fail(const char* what) {
  std::fprintf(stderr, "warp emulation: %s\n", what);
  std::abort();
}

struct WarpBarrier {
  unsigned int mask = 0;
  unsigned int arrived = 0;
  unsigned int generation = 0;
  int op = 0;
  uint64_t in[32] = {};
  uint64_t out[32] = {};
};

struct FiberBlock {
  std::vector<WarpBarrier> warps[8];
  std::vector<void*> fibers;
  std::vector<uint8_t> finished;
  void* scheduler = nullptr;
  void (*body)(void*) = nullptr;
  void* body_arg = nullptr;
  unsigned int current = 0;
  uint64_t progress = 0;
};

inline FiberBlock* fiber_block = nullptr;

inline void fiber_yield() { SwitchToFiber(fiber_block->scheduler); }

inline size_t find_warp_barrier(std::vector<WarpBarrier>& barriers,
                                unsigned int mask) {
  for (size_t i = 0; i < barriers.size(); ++i) {
    if (barriers[i].mask == mask) return i;
  }
  WarpBarrier added;
  added.mask = mask;
  barriers.push_back(added);
  return barriers.size() - 1;
}

inline const uint64_t* warp_exchange(unsigned int mask, int op,
                                     uint64_t value) {
  FiberBlock& block = *fiber_block;
  const unsigned int lane = block.current & 31u;
  std::vector<WarpBarrier>& barriers = block.warps[block.current >> 5];
  if ((mask >> lane & 1u) == 0u) fiber_fail("lane outside its own mask");
  const size_t slot = find_warp_barrier(barriers, mask);
  if (barriers[slot].arrived == 0u) barriers[slot].op = op;
  if (barriers[slot].op != op)
    fiber_fail("lanes reached different collectives");
  barriers[slot].in[lane] = value;
  ++block.progress;
  const unsigned int generation = barriers[slot].generation;
  if (++barriers[slot].arrived ==
      static_cast<unsigned int>(std::popcount(mask))) {
    std::memcpy(barriers[slot].out, barriers[slot].in,
                sizeof(barriers[slot].in));
    barriers[slot].arrived = 0;
    ++barriers[slot].generation;
  }
  while (barriers[slot].generation == generation) fiber_yield();
  return barriers[slot].out;
}

inline void __stdcall fiber_main(void*) {
  for (;;) {
    fiber_block->body(fiber_block->body_arg);
    fiber_block->finished[fiber_block->current] = 1;
    ++fiber_block->progress;
    fiber_yield();
  }
}

template <class SetThread>
inline void run_fiber_block(FiberBlock& block, SetThread&& set_thread) {
  const size_t total = block.fibers.size();
  for (auto& barriers : block.warps) barriers.clear();
  block.finished.assign(total, 0);
  size_t live = total;
  while (live > 0) {
    const uint64_t before = block.progress;
    for (size_t tid = 0; tid < total; ++tid) {
      if (block.finished[tid] != 0) continue;
      block.current = static_cast<unsigned int>(tid);
      set_thread(block.current);
      SwitchToFiber(block.fibers[tid]);
      if (block.finished[tid] != 0) --live;
    }
    if (block.progress == before) fiber_fail("lanes deadlocked");
  }
  for (const auto& barriers : block.warps) {
    for (const WarpBarrier& barrier : barriers) {
      if (barrier.arrived != 0u) fiber_fail("collective left incomplete");
    }
  }
}

}  // namespace rsc_cuda_stub
