#pragma once

#include <cstddef>
#include <cstdint>

#include "rsc/hot_soa.h"

namespace rsc::env {

// Every car::State member, classified for the hot path. kHotSpan fields must
// sit inside one span with the same condition. kHotDerived fields (rebuilt
// by sync_car_wheel_dups on load) must sit inside one store-only span.
// kHotKeep fields (unchanged by a hot tick) must sit in none. A new member
// that is not listed breaks the layout check below.
enum HotFieldKind : uint32_t { kHotSpan, kHotKeep, kHotDerived };

struct HotField {
  uint32_t off;
  uint32_t size;
  uint32_t align;
  HotFieldKind kind;
  HotCond cond;
};

#define RSC_HOT_FIELD(name, kind, cond)                                        \
  HotField {                                                                   \
    offsetof(car::State, name), sizeof(car::State::name),                      \
        alignof(decltype(car::State::name)), kind, cond                        \
  }

constexpr HotField kHotCarFields[] = {
    RSC_HOT_FIELD(pos, kHotSpan, kHotAlways),
    RSC_HOT_FIELD(vel, kHotSpan, kHotAlways),
    RSC_HOT_FIELD(ang_vel, kHotSpan, kHotAlways),
    RSC_HOT_FIELD(basis, kHotSpan, kHotAlways),
    RSC_HOT_FIELD(is_on_ground, kHotSpan, kHotAlways),
    RSC_HOT_FIELD(has_jumped, kHotSpan, kHotAlways),
    RSC_HOT_FIELD(has_double_jumped, kHotSpan, kHotAlways),
    RSC_HOT_FIELD(has_flipped, kHotSpan, kHotAlways),
    RSC_HOT_FIELD(is_flipping, kHotSpan, kHotAlways),
    RSC_HOT_FIELD(is_jumping, kHotSpan, kHotAlways),
    RSC_HOT_FIELD(is_boosting, kHotSpan, kHotAlways),
    RSC_HOT_FIELD(is_supersonic, kHotSpan, kHotAlways),
    RSC_HOT_FIELD(is_auto_flipping, kHotSpan, kHotAlways),
    RSC_HOT_FIELD(world_contact, kHotSpan, kHotAlways),
    RSC_HOT_FIELD(world_normal, kHotSpan, kHotWorldContact),
    RSC_HOT_FIELD(auto_flip_timer, kHotSpan, kHotAutoFlip),
    RSC_HOT_FIELD(auto_flip_torque_scale, kHotSpan, kHotAutoFlip),
    RSC_HOT_FIELD(last_jump, kHotSpan, kHotAlways),
    RSC_HOT_FIELD(flip_rel_torque, kHotSpan, kHotFlipping),
    RSC_HOT_FIELD(jump_time, kHotSpan, kHotAlways),
    RSC_HOT_FIELD(flip_time, kHotSpan, kHotAlways),
    RSC_HOT_FIELD(air_time, kHotSpan, kHotAlways),
    RSC_HOT_FIELD(air_time_since_jump, kHotSpan, kHotAlways),
    RSC_HOT_FIELD(boost, kHotSpan, kHotAlways),
    RSC_HOT_FIELD(time_since_boosted, kHotSpan, kHotAlways),
    RSC_HOT_FIELD(boosting_time, kHotSpan, kHotAlways),
    RSC_HOT_FIELD(supersonic_time, kHotSpan, kHotAlways),
    RSC_HOT_FIELD(handbrake_val, kHotSpan, kHotAlways),
    RSC_HOT_FIELD(last_extra_tick, kHotKeep, kHotAlways),
    RSC_HOT_FIELD(is_demoed, kHotKeep, kHotAlways),
    RSC_HOT_FIELD(demo_respawn_timer, kHotKeep, kHotAlways),
    RSC_HOT_FIELD(car_contact_id, kHotKeep, kHotAlways),
    RSC_HOT_FIELD(car_contact_cooldown, kHotSpan, kHotAlways),
    RSC_HOT_FIELD(wheels, kHotSpan, kHotAlways),
};

#undef RSC_HOT_FIELD

#define RSC_HOT_WHEEL_FIELD(name)                                              \
  HotField {                                                                   \
    offsetof(car::Wheel, name), sizeof(car::Wheel::name),                      \
        alignof(decltype(car::Wheel::name)), kHotSpan, kHotAlways              \
  }

constexpr HotField kHotWheelFields[] = {
    RSC_HOT_WHEEL_FIELD(steer_angle),   RSC_HOT_WHEEL_FIELD(engine_force),
    RSC_HOT_WHEEL_FIELD(brake),         RSC_HOT_WHEEL_FIELD(lat_friction),
    RSC_HOT_WHEEL_FIELD(long_friction), RSC_HOT_WHEEL_FIELD(extra_pushback),
};

#undef RSC_HOT_WHEEL_FIELD

constexpr int32_t kHotWheelDerivedFields = 3;

constexpr uint32_t hot_align_up(uint32_t v, uint32_t a) {
  return (v + a - 1) / a * a;
}

template <size_t N>
constexpr bool hot_fields_tile(const HotField (&f)[N], size_t total,
                               size_t struct_align) {
  uint32_t end = 0;
  for (size_t i = 0; i < N; ++i) {
    if (f[i].off != hot_align_up(end, f[i].align))
      return false;
    end = f[i].off + f[i].size;
  }
  return hot_align_up(end, static_cast<uint32_t>(struct_align)) == total;
}

constexpr int32_t hot_spans_overlapping(uint32_t off, uint32_t size) {
  const HotSpanTable t = hot_spans();
  int32_t n = 0;
  for (const HotSpan &sp : t.s)
    n += off < sp.off + sp.bytes && sp.off < off + size ? 1 : 0;
  return n;
}

constexpr bool hot_span_holds(uint32_t off, uint32_t size, HotCond cond,
                              bool store_only) {
  const HotSpanTable t = hot_spans();
  for (const HotSpan &sp : t.s) {
    if (off >= sp.off && off + size <= sp.off + sp.bytes)
      return sp.cond == cond && (!store_only || !sp.load);
  }
  return false;
}

constexpr bool hot_field_ok(uint32_t off, uint32_t size, HotFieldKind kind,
                            HotCond cond) {
  if (kind == kHotKeep)
    return hot_spans_overlapping(off, size) == 0;
  return hot_spans_overlapping(off, size) == 1 &&
         hot_span_holds(off, size, cond, kind == kHotDerived);
}

constexpr HotFieldKind hot_wheel_kind(int32_t wheel, int32_t field) {
  return wheel > 0 && field < kHotWheelDerivedFields ? kHotDerived : kHotSpan;
}

constexpr bool hot_spans_valid() {
  const HotSpanTable t = hot_spans();
  for (const HotSpan &sp : t.s) {
    if ((sp.off & 3u) != 0u || (sp.bytes & 3u) != 0u || sp.bytes == 0u ||
        sp.off + sp.bytes > sizeof(car::State))
      return false;
    if (hot_spans_overlapping(sp.off, sp.bytes) != 1)
      return false;
  }
  for (const HotField &f : kHotCarFields) {
    if (f.off != offsetof(car::State, wheels) &&
        !hot_field_ok(f.off, f.size, f.kind, f.cond))
      return false;
  }
  for (int32_t w = 0; w < 4; ++w) {
    for (int32_t i = 0; i < 6; ++i) {
      const HotField &f = kHotWheelFields[i];
      if (!hot_field_ok(car_wheel_off(w, f.off), f.size, hot_wheel_kind(w, i),
                        f.cond))
        return false;
    }
  }
  return true;
}

static_assert(hot_fields_tile(kHotCarFields, sizeof(car::State),
                              alignof(car::State)),
              "car::State changed: classify the new member in kHotCarFields");
static_assert(hot_fields_tile(kHotWheelFields, sizeof(car::Wheel),
                              alignof(car::Wheel)),
              "car::Wheel changed: classify the new member in kHotWheelFields");
static_assert(hot_spans_valid(),
              "hot spans must cover each stored field exactly once and no "
              "kept field");

} // namespace rsc::env
