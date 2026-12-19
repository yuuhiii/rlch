#include <cstdio>
#include <cstring>
#include <random>

#include "rsc/boost_pads.h"

namespace {

using namespace rsc;
constexpr int32_t kCars = 6;

struct RefPads {
  float cooldown[pads::kNumPads] = {};
  uint8_t prev_locked[pads::kNumPads] = {};
};

uint64_t ref_pre_tick(RefPads &st, float dt) {
  uint64_t active = 0;
  for (int32_t i = 0; i < pads::kNumPads; ++i) {
    if (st.cooldown[i] > 0.f) {
      const float next = st.cooldown[i] - dt;
      st.cooldown[i] = next > 0.f ? next : 0.f;
    }
    if (st.cooldown[i] == 0.f)
      active |= uint64_t{1} << i;
  }
  return active;
}

void ref_post_tick(RefPads &st, const uint64_t *mask, uint64_t active,
                   const uint32_t *ids, float *boost, int32_t num_cars) {
  for (int32_t i = 0; i < pads::kNumPads; ++i) {
    const uint64_t bit = uint64_t{1} << i;
    uint32_t locked_id = 0;
    for (int32_t c = 0; c < num_cars; ++c) {
      if ((mask[c] & bit) == 0)
        continue;
      locked_id = ids[c];
      if ((active & bit) == 0)
        continue;
      const float sum =
          boost[c] + (pads::is_big(i) ? pads::kAmountBig : pads::kAmountSmall);
      boost[c] = sum < pads::kBoostMax ? sum : pads::kBoostMax;
      active &= ~bit;
      st.cooldown[i] =
          pads::is_big(i) ? pads::kCooldownBig : pads::kCooldownSmall;
    }
    st.prev_locked[i] = static_cast<uint8_t>(locked_id);
  }
}

uint64_t random_claims(std::mt19937 &rng, float density) {
  std::uniform_real_distribution<float> u(0.f, 1.f);
  uint64_t m = 0;
  for (int32_t i = 0; i < pads::kNumPads; ++i)
    if (u(rng) < density)
      m |= uint64_t{1} << i;
  return m;
}

bool masks_consistent(const pads::PadState &st) {
  uint64_t active = 0;
  uint64_t locked = 0;
  for (int32_t i = 0; i < pads::kNumPads; ++i) {
    if (st.cooldown[i] == 0.f)
      active |= uint64_t{1} << i;
    if (st.prev_locked[i] != 0)
      locked |= uint64_t{1} << i;
  }
  return active == pads::get_mask(st.active_bits) &&
         locked == pads::get_mask(st.locked_bits);
}

void seed_state(std::mt19937 &rng, pads::PadState &st, RefPads &ref) {
  std::uniform_real_distribution<float> u(0.f, 1.f);
  float cd[pads::kNumPads];
  for (float &v : cd) {
    const float r = u(rng);
    v = r < 0.5f ? 0.f : (r < 0.95f ? 10.f * u(rng) : -u(rng));
  }
  pads::set_cooldowns(st, cd);
  std::memcpy(ref.cooldown, cd, sizeof(cd));
  std::memset(ref.prev_locked, 0, sizeof(ref.prev_locked));
}

bool step_and_compare(std::mt19937 &rng, pads::PadState &st, RefPads &ref,
                      float *boost, float *ref_boost, int32_t num_cars) {
  constexpr float kDt = 1.f / 120.f;
  pads::PadLocksT<kCars> locks;
  pads::pre_tick(st, locks, kDt);
  const uint64_t ref_active = ref_pre_tick(ref, kDt);
  if (locks.active != ref_active)
    return false;
  pads::CarRef refs[kCars];
  uint32_t ids[kCars];
  for (int32_t c = 0; c < num_cars; ++c) {
    locks.mask[c] = random_claims(rng, c == 0 ? 0.08f : 0.03f);
    ids[c] = static_cast<uint32_t>(c + 1);
    refs[c].id = ids[c];
  }
  car::State cars[kCars];
  for (int32_t c = 0; c < num_cars; ++c) {
    cars[c].boost = boost[c];
    refs[c].state = &cars[c];
  }
  ref_post_tick(ref, locks.mask, ref_active, ids, ref_boost, num_cars);
  pads::post_tick(st, locks, refs, num_cars);
  for (int32_t c = 0; c < num_cars; ++c) {
    boost[c] = cars[c].boost;
    if (boost[c] != ref_boost[c])
      return false;
  }
  return std::memcmp(st.cooldown, ref.cooldown, sizeof(ref.cooldown)) == 0 &&
         std::memcmp(st.prev_locked, ref.prev_locked,
                     sizeof(ref.prev_locked)) == 0 &&
         masks_consistent(st);
}

bool run_episode(std::mt19937 &rng, int32_t num_cars, int32_t ticks) {
  pads::PadState st;
  RefPads ref;
  if (!masks_consistent(st))
    return false;
  seed_state(rng, st, ref);
  float boost[kCars] = {};
  float ref_boost[kCars] = {};
  for (int32_t t = 0; t < ticks; ++t) {
    if (t % 97 == 0) {
      for (int32_t c = 0; c < num_cars; ++c)
        boost[c] = ref_boost[c] = 0.f;
    }
    if (!step_and_compare(rng, st, ref, boost, ref_boost, num_cars))
      return false;
  }
  return true;
}

} // namespace

int main() {
  std::mt19937 rng(1234u);
  int32_t failed = 0;
  for (int32_t e = 0; e < 300; ++e) {
    const int32_t num_cars = 1 + e % kCars;
    if (!run_episode(rng, num_cars, 1500)) {
      std::printf("episode %d (%d cars) mismatched\n", e, num_cars);
      ++failed;
    }
  }
  std::printf("pads bitmask: %d/300 episodes matched\n", 300 - failed);
  return failed == 0 ? 0 : 1;
}
