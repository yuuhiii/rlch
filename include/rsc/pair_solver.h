#pragma once

#include <cmath>
#include <cstdint>

#include "rsc/ball_solver.h"
#include "rsc/hd.h"
#include "rsc/vec3.h"

namespace rsc::solve {

constexpr int32_t kMaxRows = 32;
constexpr int32_t kMaxFrictions = 18;
constexpr int32_t kMaxBodies = 3;
constexpr float kErp2 = ball::kErp2;
constexpr float kRestitutionThreshold = ball::kRestitutionThreshold;
constexpr int32_t kIterations = ball::kIterations;
constexpr float kUpperLimit = ball::kUpperLimit;
constexpr float kTurnErp = ball::kSplitTurnErp;
constexpr uint8_t kRowSpecial = 1u;
constexpr uint8_t kRowHasFriction = 2u;

struct Tensor {
  Vec3 r0;
  Vec3 r1;
  Vec3 r2;
};

RSC_HD inline Vec3 apply(const Tensor &t, Vec3 v) {
  return {dot(t.r0, v), dot(t.r1, v), dot(t.r2, v)};
}

RSC_HD inline Tensor diagonal(float v) {
  return {{v, 0.f, 0.f}, {0.f, v, 0.f}, {0.f, 0.f, v}};
}

struct RawVec3 {
  float x;
  float y;
  float z;

  RSC_HD operator Vec3() const { return {x, y, z}; }

  RSC_HD RawVec3 &operator=(Vec3 v) {
    x = v.x;
    y = v.y;
    z = v.z;
    return *this;
  }
};

struct Body {
  Vec3 lin;
  Vec3 ang;
  Vec3 ext_lin;
  Vec3 ext_ang;
  Vec3 dlin;
  Vec3 dang;
  Vec3 push;
  Vec3 turn;
  float inv_mass = 0.f;
  Tensor inv_inertia = diagonal(0.f);
};

struct Row {
  int8_t a;
  int8_t b;
  int8_t pair_slot;
  uint8_t flags;
  RawVec3 n1;
  RawVec3 t1;
  RawVec3 c1;
  float jac;
  float rhs;
  float rhs_pen;
  float applied;
  float applied_push;
};

struct FrictionRow {
  int8_t a;
  int8_t b;
  int16_t contact;
  RawVec3 n1;
  RawVec3 t1;
  RawVec3 c1;
  float jac;
  float rhs;
  float applied;
  float friction;
};

struct RowWork {
  Row row;
  Vec3 t2;
  Vec3 c2;
  float friction;
};

struct FrictionWork {
  FrictionRow row;
  Vec3 t2;
  Vec3 c2;
};

template <bool TwoBody, int32_t Cap> struct PairStore {};

template <int32_t Cap> struct PairStore<true, Cap> {
  RawVec3 contact_t2[Cap];
  RawVec3 contact_c2[Cap];
  RawVec3 friction_t2[Cap];
  RawVec3 friction_c2[Cap];
};

constexpr int32_t pair_capacity(int32_t max_bodies) {
  if (max_bodies <= 1)
    return 0;
  if (max_bodies == 2)
    return 1;
  return (max_bodies - 1) * 3;
}

template <int32_t MaxB = kMaxBodies, int32_t MaxR = kMaxRows,
          int32_t MaxF = kMaxFrictions>
struct SystemT
    : PairStore<(MaxB > 1),
                (pair_capacity(MaxB) > 0 ? pair_capacity(MaxB) : 1)> {
  static constexpr bool kTwoBody = (MaxB > 1);
  static constexpr int32_t kMaxBodiesCap = MaxB;
  static constexpr int32_t kMaxRowsCap = MaxR;
  static constexpr int32_t kMaxFrictionsCap = MaxF;
  static constexpr int32_t kMaxPairRowsCap =
      pair_capacity(MaxB) > 0 ? pair_capacity(MaxB) : 0;
  Body bodies[MaxB];
  Row contacts[MaxR];
  FrictionRow frictions[MaxF];
  int32_t num_contacts = 0;
  int32_t num_frictions = 0;
  int32_t num_pairs = 0;
  int32_t dropped = 0;
  bool has_pen = false;
};

using System = SystemT<kMaxBodies, kMaxRows, kMaxFrictions>;

template <class Sys> RSC_HD inline void reset_first_body(Sys &s) {
  s.bodies[0] = Body{};
  s.num_contacts = 0;
  s.num_frictions = 0;
  s.num_pairs = 0;
  s.dropped = 0;
  s.has_pen = false;
}

RSC_HD inline Vec3 point_velocity(const Body &b, Vec3 rel) {
  return b.lin + b.ext_lin + cross(b.ang + b.ext_ang, rel);
}

template <bool TwoBody, class RowType, class Sys>
RSC_HD inline void set_sides(RowType &r, Vec3 &t2, Vec3 &c2, const Sys &s,
                             Vec3 dir, Vec3 rel1, Vec3 rel2) {
  r.t1 = Vec3{};
  r.c1 = Vec3{};
  r.n1 = dir;
  t2 = Vec3{};
  c2 = Vec3{};
  float denom0 = 0.f;
  float denom1 = 0.f;
  if (r.a >= 0) {
    const Body &body = s.bodies[r.a];
    r.t1 = cross(rel1, dir);
    r.c1 = apply(body.inv_inertia, r.t1);
    denom0 = body.inv_mass + dot(dir, cross(r.c1, rel1));
  }
  if constexpr (TwoBody) {
    if (r.b >= 0) {
      const Body &body = s.bodies[r.b];
      const Vec3 torque = cross(rel2, dir);
      c2 = apply(body.inv_inertia, -torque);
      t2 = -torque;
      denom1 = body.inv_mass + dot(dir, cross(-c2, rel2));
    }
  }
  r.jac = 1.f / (denom0 + denom1 + 0.f);
}

template <class Sys>
RSC_HD inline RowWork make_contact(const Sys &s, int32_t a, int32_t b, Vec3 n,
                                   Vec3 rel1, Vec3 rel2, float dist,
                                   float combined_friction, float restitution,
                                   bool special) {
  const float inv_dt = 1.f / ball::kDt;
  RowWork work;
  Row &r = work.row;
  r.a = static_cast<int8_t>(a);
  r.b = static_cast<int8_t>(b);
  r.pair_slot = -1;
  r.flags = special ? kRowSpecial : 0u;
  work.friction = combined_friction;
  set_sides<Sys::kTwoBody>(r, work.t2, work.c2, s, n, rel1, rel2);

  float vel1_rb = 0.f;
  float vel2_rb_neg = 0.f;
  float vel1_ext = 0.f;
  float vel2_ext = 0.f;
  if (a >= 0) {
    const Body &body = s.bodies[a];
    vel1_rb = dot(n, body.lin) + dot(r.t1, body.ang);
    vel1_ext = dot(n, body.ext_lin) + dot(r.t1, body.ext_ang);
  }
  if constexpr (Sys::kTwoBody) {
    if (b >= 0) {
      const Body &body = s.bodies[b];
      vel2_rb_neg = dot(-n, body.lin) + dot(work.t2, body.ang);
      vel2_ext = dot(-n, body.ext_lin) + dot(work.t2, body.ext_ang);
    }
  }
  const float rel_vel_rb = vel1_rb + vel2_rb_neg;
  float rest = std::fabs(rel_vel_rb) < kRestitutionThreshold
                   ? 0.f
                   : restitution * -rel_vel_rb;
  if (rest <= 0.f)
    rest = 0.f;

  const float velocity_error =
      rest - (vel1_rb + vel1_ext + vel2_rb_neg + vel2_ext);
  const float positional_error = dist > 0.f ? 0.f : -dist * kErp2 * inv_dt;
  r.rhs = velocity_error * r.jac;
  r.rhs_pen = positional_error * r.jac;
  r.applied = 0.f;
  r.applied_push = 0.f;
  return work;
}

template <class Sys>
RSC_HD inline Vec3 friction_direction(const Sys &s, int8_t a, int8_t b, Vec3 n,
                                      Vec3 rel1, Vec3 rel2) {
  Vec3 vel1;
  Vec3 vel2;
  if (a >= 0)
    vel1 = point_velocity(s.bodies[a], rel1);
  if constexpr (Sys::kTwoBody) {
    if (b >= 0)
      vel2 = point_velocity(s.bodies[b], rel2);
  }
  const Vec3 vel = vel1 - vel2;
  const float rel_vel = dot(n, vel);
  const Vec3 lat = vel - n * rel_vel;
  const float lat2 = length2(lat);
  if (lat2 > ball::kSimdEpsilon)
    return lat * (1.f / std::sqrt(lat2));
  return ball::plane_space_p(n);
}

template <class Sys>
RSC_HD inline FrictionWork make_friction(const Sys &s, const Row &contact,
                                         int32_t contact_index, float friction,
                                         Vec3 dir, Vec3 rel1, Vec3 rel2) {
  FrictionWork work;
  FrictionRow &f = work.row;
  f.a = contact.a;
  f.b = contact.b;
  f.contact = static_cast<int16_t>(contact_index);
  f.friction = friction;
  set_sides<Sys::kTwoBody>(f, work.t2, work.c2, s, dir, rel1, rel2);
  float vel1_dot_n = 0.f;
  float vel2_dot_n = 0.f;
  if (f.a >= 0) {
    const Body &body = s.bodies[f.a];
    vel1_dot_n = dot(f.n1, body.lin + body.ext_lin) + dot(f.t1, body.ang);
  }
  if constexpr (Sys::kTwoBody) {
    if (f.b >= 0) {
      const Body &body = s.bodies[f.b];
      vel2_dot_n = dot(-f.n1, body.lin + body.ext_lin) + dot(work.t2, body.ang);
    }
  }
  f.rhs = (0.f - (vel1_dot_n + vel2_dot_n)) * f.jac;
  f.applied = 0.f;
  return work;
}

template <class Sys>
RSC_HD inline int32_t add_contact(Sys &s, const RowWork &work, Vec3 n,
                                  Vec3 rel1, Vec3 rel2, bool with_friction) {
  if (s.num_contacts >= Sys::kMaxRowsCap ||
      (with_friction && s.num_frictions >= Sys::kMaxFrictionsCap)) {
    ++s.dropped;
    return -1;
  }
  int8_t pair_slot = -1;
  if constexpr (Sys::kTwoBody) {
    if (work.row.b >= 0) {
      if (s.num_pairs >= Sys::kMaxPairRowsCap) {
        ++s.dropped;
        return -1;
      }
      pair_slot = static_cast<int8_t>(s.num_pairs++);
      s.contact_t2[pair_slot] = work.t2;
      s.contact_c2[pair_slot] = work.c2;
    }
  }
  const int32_t index = s.num_contacts++;
  s.contacts[index] = work.row;
  s.contacts[index].pair_slot = pair_slot;
  if (work.row.rhs_pen != 0.f)
    s.has_pen = true;
  if (!with_friction)
    return index;
  const Vec3 dir = friction_direction(s, work.row.a, work.row.b, n, rel1, rel2);
  const FrictionWork fw = make_friction(s, s.contacts[index], index,
                                        work.friction, dir, rel1, rel2);
  s.frictions[s.num_frictions++] = fw.row;
  if constexpr (Sys::kTwoBody) {
    if (pair_slot >= 0) {
      s.friction_t2[pair_slot] = fw.t2;
      s.friction_c2[pair_slot] = fw.c2;
    }
  }
  s.contacts[index].flags |= kRowHasFriction;
  return index;
}

template <class Sys> RSC_HD inline bool resolve_push(Sys &s, Row &r) {
  if (r.rhs_pen == 0.f)
    return false;
  float delta = r.rhs_pen;
  float dv1 = 0.f;
  float dv2 = 0.f;
  if (r.a >= 0)
    dv1 = dot(r.n1, s.bodies[r.a].push) + dot(r.t1, s.bodies[r.a].turn);
  Vec3 t2;
  Vec3 c2;
  if constexpr (Sys::kTwoBody) {
    if (r.b >= 0) {
      t2 = s.contact_t2[r.pair_slot];
      c2 = s.contact_c2[r.pair_slot];
      dv2 = dot(-r.n1, s.bodies[r.b].push) + dot(t2, s.bodies[r.b].turn);
    }
  }
  delta -= dv1 * r.jac;
  delta -= dv2 * r.jac;
  const float sum = r.applied_push + delta;
  if (sum < 0.f) {
    delta = -r.applied_push;
    r.applied_push = 0.f;
  } else {
    r.applied_push = sum;
  }
  if (r.a >= 0) {
    s.bodies[r.a].push += (r.n1 * s.bodies[r.a].inv_mass) * delta;
    s.bodies[r.a].turn += r.c1 * delta;
  }
  if constexpr (Sys::kTwoBody) {
    if (r.b >= 0) {
      s.bodies[r.b].push += ((-r.n1) * s.bodies[r.b].inv_mass) * delta;
      s.bodies[r.b].turn += c2 * delta;
    }
  }
  return delta != 0.f;
}

template <class Sys, class RowType>
RSC_HD inline void resolve_row(Sys &s, RowType &r, Vec3 t2, Vec3 c2,
                               float lower, float upper, bool clamp_upper) {
  float delta = r.rhs;
  float dv1 = 0.f;
  float dv2 = 0.f;
  if (r.a >= 0)
    dv1 = dot(r.n1, s.bodies[r.a].dlin) + dot(r.t1, s.bodies[r.a].dang);
  if constexpr (Sys::kTwoBody) {
    if (r.b >= 0)
      dv2 = dot(-r.n1, s.bodies[r.b].dlin) + dot(t2, s.bodies[r.b].dang);
  }
  delta -= dv1 * r.jac;
  delta -= dv2 * r.jac;
  const float sum = r.applied + delta;
  if (sum < lower) {
    delta = lower - r.applied;
    r.applied = lower;
  } else if (clamp_upper && sum > upper) {
    delta = upper - r.applied;
    r.applied = upper;
  } else {
    r.applied = sum;
  }
  if (r.a >= 0) {
    s.bodies[r.a].dlin += (r.n1 * s.bodies[r.a].inv_mass) * delta;
    s.bodies[r.a].dang += r.c1 * delta;
  }
  if constexpr (Sys::kTwoBody) {
    if (r.b >= 0) {
      s.bodies[r.b].dlin += ((-r.n1) * s.bodies[r.b].inv_mass) * delta;
      s.bodies[r.b].dang += c2 * delta;
    }
  }
}

template <class Sys>
RSC_HD inline void solve_one_body_push(Sys &s, float inv_mass) {
  Vec3 push = s.bodies[0].push;
  Vec3 turn = s.bodies[0].turn;
  for (int32_t it = 0; it < kIterations; ++it) {
    bool changed = false;
    for (int32_t i = 0; i < s.num_contacts; ++i) {
      Row &r = s.contacts[i];
      if (r.rhs_pen == 0.f)
        continue;
      const float dv1 = dot(r.n1, push) + dot(r.t1, turn);
      float delta = r.rhs_pen - dv1 * r.jac;
      const float sum = r.applied_push + delta;
      if (sum < 0.f) {
        delta = -r.applied_push;
        r.applied_push = 0.f;
      } else {
        r.applied_push = sum;
      }
      push += (r.n1 * inv_mass) * delta;
      turn += r.c1 * delta;
      if (delta != 0.f)
        changed = true;
    }
    if (!changed)
      break;
  }
  s.bodies[0].push = push;
  s.bodies[0].turn = turn;
}

template <class Sys> RSC_HD inline void solve_one_body(Sys &s) {
  const float inv_mass = s.bodies[0].inv_mass;
  if (s.has_pen)
    solve_one_body_push(s, inv_mass);
  Vec3 dlin = s.bodies[0].dlin;
  Vec3 dang = s.bodies[0].dang;
  for (int32_t it = 0; it < kIterations; ++it) {
    for (int32_t i = 0; i < s.num_contacts; ++i) {
      Row &r = s.contacts[i];
      if ((r.flags & kRowSpecial) != 0u)
        continue;
      const float dv1 = dot(r.n1, dlin) + dot(r.t1, dang);
      float delta = r.rhs - dv1 * r.jac;
      const float sum = r.applied + delta;
      if (sum < 0.f) {
        delta = -r.applied;
        r.applied = 0.f;
      } else {
        r.applied = sum;
      }
      dlin += (r.n1 * inv_mass) * delta;
      dang += r.c1 * delta;
    }
    for (int32_t i = 0; i < s.num_frictions; ++i) {
      FrictionRow &f = s.frictions[i];
      const float total = s.contacts[f.contact].applied;
      if (total <= 0.f)
        continue;
      const float limit = f.friction * total;
      const float dv1 = dot(f.n1, dlin) + dot(f.t1, dang);
      float delta = f.rhs - dv1 * f.jac;
      const float sum = f.applied + delta;
      if (sum < -limit) {
        delta = -limit - f.applied;
        f.applied = -limit;
      } else if (sum > limit) {
        delta = limit - f.applied;
        f.applied = limit;
      } else {
        f.applied = sum;
      }
      dlin += (f.n1 * inv_mass) * delta;
      dang += f.c1 * delta;
    }
  }
  s.bodies[0].dlin = dlin;
  s.bodies[0].dang = dang;
}

struct Lanes3 {
  Vec3 x0;
  Vec3 x1;
  Vec3 x2;

  RSC_HD Vec3 get(int32_t i) const { return i == 0 ? x0 : (i == 1 ? x1 : x2); }

  RSC_HD void add(int32_t i, Vec3 d) {
    if (i == 0) {
      x0 += d;
    } else if (i == 1) {
      x1 += d;
    } else {
      x2 += d;
    }
  }
};

struct Mass3 {
  float m0;
  float m1;
  float m2;

  RSC_HD float get(int32_t i) const { return i == 0 ? m0 : (i == 1 ? m1 : m2); }
};

template <class Sys, class RowType>
RSC_HD inline float lanes_delta(const Sys &s, const RowType &r, Vec3 t2,
                                float rhs, const Lanes3 &lin,
                                const Lanes3 &ang) {
  float delta = rhs;
  float dv1 = 0.f;
  float dv2 = 0.f;
  if (r.a >= 0)
    dv1 = dot(r.n1, lin.get(r.a)) + dot(r.t1, ang.get(r.a));
  if (r.b >= 0)
    dv2 = dot(-r.n1, lin.get(r.b)) + dot(t2, ang.get(r.b));
  delta -= dv1 * r.jac;
  delta -= dv2 * r.jac;
  return delta;
}

template <class RowType>
RSC_HD inline void lanes_apply(const RowType &r, Vec3 c2, float delta,
                               const Mass3 &im, Lanes3 &lin, Lanes3 &ang) {
  if (r.a >= 0) {
    lin.add(r.a, (r.n1 * im.get(r.a)) * delta);
    ang.add(r.a, r.c1 * delta);
  }
  if (r.b >= 0) {
    lin.add(r.b, ((-r.n1) * im.get(r.b)) * delta);
    ang.add(r.b, c2 * delta);
  }
}

template <class Sys>
RSC_HD inline void solve_lanes_push(Sys &s, const Mass3 &im) {
  constexpr bool kThree = Sys::kMaxBodiesCap > 2;
  constexpr int32_t kLast = kThree ? 2 : 1;
  Lanes3 push = {s.bodies[0].push, s.bodies[1].push,
                 kThree ? s.bodies[kLast].push : Vec3{}};
  Lanes3 turn = {s.bodies[0].turn, s.bodies[1].turn,
                 kThree ? s.bodies[kLast].turn : Vec3{}};
  for (int32_t it = 0; it < kIterations; ++it) {
    bool changed = false;
    for (int32_t i = 0; i < s.num_contacts; ++i) {
      Row &r = s.contacts[i];
      if (r.rhs_pen == 0.f)
        continue;
      Vec3 t2;
      Vec3 c2;
      if (r.b >= 0) {
        t2 = s.contact_t2[r.pair_slot];
        c2 = s.contact_c2[r.pair_slot];
      }
      float delta = lanes_delta(s, r, t2, r.rhs_pen, push, turn);
      const float sum = r.applied_push + delta;
      if (sum < 0.f) {
        delta = -r.applied_push;
        r.applied_push = 0.f;
      } else {
        r.applied_push = sum;
      }
      lanes_apply(r, c2, delta, im, push, turn);
      if (delta != 0.f)
        changed = true;
    }
    if (!changed)
      break;
  }
  s.bodies[0].push = push.x0;
  s.bodies[1].push = push.x1;
  s.bodies[0].turn = turn.x0;
  s.bodies[1].turn = turn.x1;
  if constexpr (kThree) {
    s.bodies[kLast].push = push.x2;
    s.bodies[kLast].turn = turn.x2;
  }
}

template <class RowType>
RSC_HD inline float clamp_applied(RowType &r, float delta, float lower,
                                  float upper, bool clamp_upper) {
  const float sum = r.applied + delta;
  if (sum < lower) {
    delta = lower - r.applied;
    r.applied = lower;
  } else if (clamp_upper && sum > upper) {
    delta = upper - r.applied;
    r.applied = upper;
  } else {
    r.applied = sum;
  }
  return delta;
}

template <class Sys>
RSC_HD inline void solve_lanes_iteration(Sys &s, const Mass3 &im, Lanes3 &lin,
                                         Lanes3 &ang) {
  for (int32_t i = 0; i < s.num_contacts; ++i) {
    Row &r = s.contacts[i];
    if ((r.flags & kRowSpecial) != 0u)
      continue;
    Vec3 t2;
    Vec3 c2;
    if (r.b >= 0) {
      t2 = s.contact_t2[r.pair_slot];
      c2 = s.contact_c2[r.pair_slot];
    }
    float delta = lanes_delta(s, r, t2, r.rhs, lin, ang);
    delta = clamp_applied(r, delta, 0.f, kUpperLimit, false);
    lanes_apply(r, c2, delta, im, lin, ang);
  }
  for (int32_t i = 0; i < s.num_frictions; ++i) {
    FrictionRow &f = s.frictions[i];
    const float total = s.contacts[f.contact].applied;
    if (!(total > 0.f))
      continue;
    const float limit = f.friction * total;
    Vec3 t2;
    Vec3 c2;
    if (f.b >= 0) {
      const int8_t slot = s.contacts[f.contact].pair_slot;
      t2 = s.friction_t2[slot];
      c2 = s.friction_c2[slot];
    }
    float delta = lanes_delta(s, f, t2, f.rhs, lin, ang);
    delta = clamp_applied(f, delta, -limit, limit, true);
    lanes_apply(f, c2, delta, im, lin, ang);
  }
}

template <class Sys> RSC_HD inline void solve_lanes(Sys &s) {
  constexpr bool kThree = Sys::kMaxBodiesCap > 2;
  constexpr int32_t kLast = kThree ? 2 : 1;
  const Mass3 im = {s.bodies[0].inv_mass, s.bodies[1].inv_mass,
                    kThree ? s.bodies[kLast].inv_mass : 0.f};
  if (s.has_pen)
    solve_lanes_push(s, im);
  Lanes3 lin = {s.bodies[0].dlin, s.bodies[1].dlin,
                kThree ? s.bodies[kLast].dlin : Vec3{}};
  Lanes3 ang = {s.bodies[0].dang, s.bodies[1].dang,
                kThree ? s.bodies[kLast].dang : Vec3{}};
  for (int32_t it = 0; it < kIterations; ++it)
    solve_lanes_iteration(s, im, lin, ang);
  s.bodies[0].dlin = lin.x0;
  s.bodies[1].dlin = lin.x1;
  s.bodies[0].dang = ang.x0;
  s.bodies[1].dang = ang.x1;
  if constexpr (kThree) {
    s.bodies[kLast].dlin = lin.x2;
    s.bodies[kLast].dang = ang.x2;
  }
}

RSC_HD inline int32_t max_i32(int32_t x, int32_t y) { return x > y ? x : y; }

template <class Sys> RSC_HD inline int32_t max_row_body(const Sys &s) {
  int32_t top = 0;
  for (int32_t i = 0; i < s.num_contacts; ++i)
    top = max_i32(top, max_i32(s.contacts[i].a, s.contacts[i].b));
  for (int32_t i = 0; i < s.num_frictions; ++i)
    top = max_i32(top, max_i32(s.frictions[i].a, s.frictions[i].b));
  return top;
}

template <class Sys> RSC_HD inline void solve(Sys &s) {
  if constexpr (Sys::kMaxBodiesCap == 1) {
    solve_one_body(s);
    return;
  } else if constexpr (Sys::kMaxBodiesCap <= 3) {
    solve_lanes(s);
    return;
  } else {
    if (max_row_body(s) < 3) {
      solve_lanes(s);
      return;
    }
  }
  if (s.has_pen) {
    for (int32_t it = 0; it < kIterations; ++it) {
      bool changed = false;
      for (int32_t i = 0; i < s.num_contacts; ++i) {
        if (resolve_push(s, s.contacts[i]))
          changed = true;
      }
      if (!changed)
        break;
    }
  }
  for (int32_t it = 0; it < kIterations; ++it) {
    for (int32_t i = 0; i < s.num_contacts; ++i) {
      Row &r = s.contacts[i];
      if ((r.flags & kRowSpecial) != 0u)
        continue;
      Vec3 t2;
      Vec3 c2;
      if constexpr (Sys::kTwoBody) {
        if (r.b >= 0) {
          t2 = s.contact_t2[r.pair_slot];
          c2 = s.contact_c2[r.pair_slot];
        }
      }
      resolve_row(s, r, t2, c2, 0.f, kUpperLimit, false);
    }
    for (int32_t i = 0; i < s.num_frictions; ++i) {
      FrictionRow &f = s.frictions[i];
      const float total = s.contacts[f.contact].applied;
      if (total > 0.f) {
        const float limit = f.friction * total;
        Vec3 t2;
        Vec3 c2;
        if constexpr (Sys::kTwoBody) {
          if (f.b >= 0) {
            const int8_t slot = s.contacts[f.contact].pair_slot;
            t2 = s.friction_t2[slot];
            c2 = s.friction_c2[slot];
          }
        }
        resolve_row(s, f, t2, c2, -limit, limit, true);
      }
    }
  }
}

} // namespace rsc::solve
