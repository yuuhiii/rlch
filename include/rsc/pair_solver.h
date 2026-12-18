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

struct Tensor {
  Vec3 r0;
  Vec3 r1;
  Vec3 r2;
};

RSC_HD inline Vec3 apply(const Tensor& t, Vec3 v) {
  return {dot(t.r0, v), dot(t.r1, v), dot(t.r2, v)};
}

RSC_HD inline Tensor diagonal(float v) {
  return {{v, 0.f, 0.f}, {0.f, v, 0.f}, {0.f, 0.f, v}};
}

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

template <bool TwoBody>
struct RowT {
  int8_t a;
  int8_t b;
  bool special;
  bool has_friction;
  Vec3 n1;
  Vec3 t1;
  Vec3 t2;
  Vec3 c1;
  Vec3 c2;
  float jac;
  float rhs;
  float rhs_pen;
  float applied;
  float applied_push;
  float friction;
};

template <>
struct RowT<false> {
  int8_t a;
  int8_t b;
  bool special;
  bool has_friction;
  Vec3 n1;
  Vec3 t1;
  Vec3 c1;
  float jac;
  float rhs;
  float rhs_pen;
  float applied;
  float applied_push;
  float friction;
};

template <bool TwoBody>
struct FrictionRowT {
  int8_t a;
  int8_t b;
  int16_t contact;
  Vec3 n1;
  Vec3 t1;
  Vec3 t2;
  Vec3 c1;
  Vec3 c2;
  float jac;
  float rhs;
  float applied;
  float friction;
};

template <>
struct FrictionRowT<false> {
  int8_t a;
  int8_t b;
  int16_t contact;
  Vec3 n1;
  Vec3 t1;
  Vec3 c1;
  float jac;
  float rhs;
  float applied;
  float friction;
};

using Row = RowT<true>;

template <int32_t MaxB = kMaxBodies, int32_t MaxR = kMaxRows,
          int32_t MaxF = kMaxFrictions>
struct SystemT {
  static constexpr bool kTwoBody = (MaxB > 1);
  static constexpr int32_t kMaxBodiesCap = MaxB;
  static constexpr int32_t kMaxRowsCap = MaxR;
  static constexpr int32_t kMaxFrictionsCap = MaxF;
  Body bodies[MaxB];
  RowT<kTwoBody> contacts[MaxR];
  FrictionRowT<kTwoBody> frictions[MaxF];
  int32_t num_contacts = 0;
  int32_t num_frictions = 0;
  int32_t dropped = 0;
};

using System = SystemT<kMaxBodies, kMaxRows, kMaxFrictions>;

RSC_HD inline Vec3 point_velocity(const Body& b, Vec3 rel) {
  return b.lin + b.ext_lin + cross(b.ang + b.ext_ang, rel);
}

template <bool TwoBody, class RowType, class Sys>
RSC_HD inline void set_sides(RowType& r, const Sys& s, Vec3 dir, Vec3 rel1,
                             Vec3 rel2) {
  r.t1 = Vec3{};
  r.c1 = Vec3{};
  r.n1 = dir;
  float denom0 = 0.f;
  float denom1 = 0.f;
  if (r.a >= 0) {
    const Body& body = s.bodies[r.a];
    r.t1 = cross(rel1, dir);
    r.c1 = apply(body.inv_inertia, r.t1);
    denom0 = body.inv_mass + dot(dir, cross(r.c1, rel1));
  }
  if constexpr (TwoBody) {
    r.t2 = Vec3{};
    r.c2 = Vec3{};
    if (r.b >= 0) {
      const Body& body = s.bodies[r.b];
      const Vec3 torque = cross(rel2, dir);
      r.c2 = apply(body.inv_inertia, -torque);
      r.t2 = -torque;
      denom1 = body.inv_mass + dot(dir, cross(-r.c2, rel2));
    }
  }
  r.jac = 1.f / (denom0 + denom1 + 0.f);
}

template <class Sys>
RSC_HD inline RowT<Sys::kTwoBody> make_contact(
    const Sys& s, int32_t a, int32_t b, Vec3 n, Vec3 rel1, Vec3 rel2,
    float dist, float combined_friction, float restitution, bool special) {
  const float inv_dt = 1.f / ball::kDt;
  RowT<Sys::kTwoBody> r{};
  r.a = static_cast<int8_t>(a);
  r.b = static_cast<int8_t>(b);
  r.special = special;
  r.friction = combined_friction;
  set_sides<Sys::kTwoBody>(r, s, n, rel1, rel2);

  Vec3 vel1;
  Vec3 vel2;
  if (a >= 0) vel1 = s.bodies[a].lin + cross(s.bodies[a].ang, rel1);
  if constexpr (Sys::kTwoBody) {
    if (b >= 0) vel2 = s.bodies[b].lin + cross(s.bodies[b].ang, rel2);
  }
  const float rel_vel_rb = dot(n, vel1 - vel2);
  float rest = std::fabs(rel_vel_rb) < kRestitutionThreshold
                   ? 0.f
                   : restitution * -rel_vel_rb;
  if (rest <= 0.f) rest = 0.f;

  float vel1_dot_n = 0.f;
  float vel2_dot_n = 0.f;
  if (a >= 0) {
    const Body& body = s.bodies[a];
    vel1_dot_n =
        dot(r.n1, body.lin + body.ext_lin) + dot(r.t1, body.ang + body.ext_ang);
  }
  if constexpr (Sys::kTwoBody) {
    if (b >= 0) {
      const Body& body = s.bodies[b];
      vel2_dot_n = dot(-r.n1, body.lin + body.ext_lin) +
                   dot(r.t2, body.ang + body.ext_ang);
    }
  }
  const float velocity_error = rest - (vel1_dot_n + vel2_dot_n);
  const float positional_error = dist > 0.f ? 0.f : -dist * kErp2 * inv_dt;
  r.rhs = velocity_error * r.jac;
  r.rhs_pen = positional_error * r.jac;
  return r;
}

template <class Sys>
RSC_HD inline Vec3 friction_direction(const Sys& s, int8_t a, int8_t b, Vec3 n,
                                      Vec3 rel1, Vec3 rel2) {
  Vec3 vel1;
  Vec3 vel2;
  if (a >= 0) vel1 = point_velocity(s.bodies[a], rel1);
  if constexpr (Sys::kTwoBody) {
    if (b >= 0) vel2 = point_velocity(s.bodies[b], rel2);
  }
  const Vec3 vel = vel1 - vel2;
  const float rel_vel = dot(n, vel);
  const Vec3 lat = vel - n * rel_vel;
  const float lat2 = length2(lat);
  if (lat2 > ball::kSimdEpsilon) return lat * (1.f / std::sqrt(lat2));
  return ball::plane_space_p(n);
}

template <class Sys>
RSC_HD inline FrictionRowT<Sys::kTwoBody> make_friction(
    const Sys& s, const RowT<Sys::kTwoBody>& contact, int32_t contact_index,
    Vec3 dir, Vec3 rel1, Vec3 rel2) {
  FrictionRowT<Sys::kTwoBody> f{};
  f.a = contact.a;
  f.b = contact.b;
  f.contact = static_cast<int16_t>(contact_index);
  f.friction = contact.friction;
  set_sides<Sys::kTwoBody>(f, s, dir, rel1, rel2);
  float vel1_dot_n = 0.f;
  float vel2_dot_n = 0.f;
  if (f.a >= 0) {
    const Body& body = s.bodies[f.a];
    vel1_dot_n = dot(f.n1, body.lin + body.ext_lin) + dot(f.t1, body.ang);
  }
  if constexpr (Sys::kTwoBody) {
    if (f.b >= 0) {
      const Body& body = s.bodies[f.b];
      vel2_dot_n = dot(-f.n1, body.lin + body.ext_lin) + dot(f.t2, body.ang);
    }
  }
  f.rhs = (0.f - (vel1_dot_n + vel2_dot_n)) * f.jac;
  return f;
}

template <class Sys>
RSC_HD inline int32_t add_contact(Sys& s, const RowT<Sys::kTwoBody>& row,
                                  Vec3 n, Vec3 rel1, Vec3 rel2,
                                  bool with_friction) {
  if (s.num_contacts >= Sys::kMaxRowsCap ||
      (with_friction && s.num_frictions >= Sys::kMaxFrictionsCap)) {
    ++s.dropped;
    return -1;
  }
  const int32_t index = s.num_contacts++;
  s.contacts[index] = row;
  if (!with_friction) return index;
  const Vec3 dir = friction_direction(s, row.a, row.b, n, rel1, rel2);
  s.frictions[s.num_frictions++] =
      make_friction(s, row, index, dir, rel1, rel2);
  s.contacts[index].has_friction = true;
  return index;
}

template <class Sys>
RSC_HD inline float resolve_push(Sys& s, RowT<Sys::kTwoBody>& r) {
  if (r.rhs_pen == 0.f) return 0.f;
  float delta = r.rhs_pen;
  float dv1 = 0.f;
  float dv2 = 0.f;
  if (r.a >= 0)
    dv1 = dot(r.n1, s.bodies[r.a].push) + dot(r.t1, s.bodies[r.a].turn);
  if constexpr (Sys::kTwoBody) {
    if (r.b >= 0)
      dv2 = dot(-r.n1, s.bodies[r.b].push) + dot(r.t2, s.bodies[r.b].turn);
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
      s.bodies[r.b].turn += r.c2 * delta;
    }
  }
  return delta * (1.f / r.jac);
}

template <class Sys, class RowType>
RSC_HD inline void resolve_row(Sys& s, RowType& r, float lower, float upper,
                               bool clamp_upper) {
  float delta = r.rhs;
  float dv1 = 0.f;
  float dv2 = 0.f;
  if (r.a >= 0)
    dv1 = dot(r.n1, s.bodies[r.a].dlin) + dot(r.t1, s.bodies[r.a].dang);
  if constexpr (Sys::kTwoBody) {
    if (r.b >= 0)
      dv2 = dot(-r.n1, s.bodies[r.b].dlin) + dot(r.t2, s.bodies[r.b].dang);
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
      s.bodies[r.b].dang += r.c2 * delta;
    }
  }
}

template <class Sys>
RSC_HD inline void solve(Sys& s) {
  for (int32_t it = 0; it < kIterations; ++it) {
    float residual = 0.f;
    for (int32_t i = 0; i < s.num_contacts; ++i) {
      const float r = resolve_push(s, s.contacts[i]);
      residual = residual > r * r ? residual : r * r;
    }
    if (residual <= 0.f || it >= kIterations - 1) break;
  }
  for (int32_t it = 0; it < kIterations; ++it) {
    for (int32_t i = 0; i < s.num_contacts; ++i) {
      if (!s.contacts[i].special) {
        resolve_row(s, s.contacts[i], 0.f, kUpperLimit, false);
      }
    }
    for (int32_t i = 0; i < s.num_frictions; ++i) {
      FrictionRowT<Sys::kTwoBody>& f = s.frictions[i];
      const float total = s.contacts[f.contact].applied;
      if (total > 0.f) {
        const float limit = f.friction * total;
        resolve_row(s, f, -limit, limit, true);
      }
    }
  }
}

}  // namespace rsc::solve
