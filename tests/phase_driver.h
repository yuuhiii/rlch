#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "rsc/match_contact_phases.h"
#include "rsc/match_phases.h"
#include "rsc/match_solve_phases.h"

namespace rsc::rl {

class PhaseDriver {
 public:
  explicit PhaseDriver(int32_t count)
      : count_(count),
        work_(static_cast<size_t>(count) * kWorkWords),
        queues_(static_cast<size_t>(count) * kQueueWords) {}

  void step(env::Arena1v1Soa state, const float* controls,
            const env::Shared& shared, StepAccum* accum, int32_t ticks,
            const float* held = nullptr, int32_t delay = 0) {
    counters_.assign(static_cast<size_t>(ticks + 1) * kNumQueues, 0u);
    const StepArgs p = {state,          {work_.data(), count_},
                        queues_.data(), counters_.data(),
                        controls,       accum,
                        count_,         ticks,
                        shared,         held,
                        delay};
    for (int32_t tick = 0; tick <= ticks; ++tick) {
      for (int32_t i = 0; i < count_; ++i) advance_arena(p, tick, i);
      if (tick < ticks) run_tick(p, tick);
    }
  }

  uint32_t queued(int32_t tick, int32_t queue) const {
    return counters_[static_cast<size_t>(tick * kNumQueues + queue)];
  }

 private:
  void run_tick(const StepArgs& p, int32_t tick) {
    const int32_t both = 2 * count_;
    for (int32_t t = 0; t < both; ++t) scan_rays(p, tick, t, both);
    for (int32_t i = 0; i < count_; ++i) drive_arena(p, tick, i);
    for (int32_t i = 0; i < count_; ++i) touch_arena(p, tick, i);
    for (int32_t t = 0; t < both; ++t) filter_tris(p, tick, t, both);
    for (int32_t t = 0; t < both; ++t) collide_tris(p, tick, t);
    for (int32_t i = 0; i < count_; ++i) collide_pair(p, tick, i);
    for (int32_t i = 0; i < count_; ++i) collide_ball(p, tick, i);
    for (int32_t i = 0; i < count_; ++i) route_arena(p, tick, i);
    for (int32_t t = 0; t < both; ++t) solve_car(p, tick, t);
    for (int32_t i = 0; i < count_; ++i) solve_ball(p, tick, i);
    for (int32_t i = 0; i < count_; ++i) solve_match(p, tick, i);
  }

  int32_t count_;
  std::vector<uint32_t> work_;
  std::vector<uint32_t> queues_;
  std::vector<uint32_t> counters_;
};

}  // namespace rsc::rl
