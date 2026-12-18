#pragma once

#include <cmath>

#include "rsc/hd.h"

namespace rsc {

struct Vec3 {
  float x = 0.f;
  float y = 0.f;
  float z = 0.f;
};

RSC_HD inline Vec3 operator+(Vec3 a, Vec3 b) {
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}

RSC_HD inline Vec3 operator-(Vec3 a, Vec3 b) {
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}

RSC_HD inline Vec3 operator-(Vec3 a) { return {-a.x, -a.y, -a.z}; }

RSC_HD inline Vec3 operator*(Vec3 a, float s) {
  return {a.x * s, a.y * s, a.z * s};
}

RSC_HD inline Vec3 operator*(float s, Vec3 a) {
  return {a.x * s, a.y * s, a.z * s};
}

RSC_HD inline Vec3 mul(Vec3 a, Vec3 b) {
  return {a.x * b.x, a.y * b.y, a.z * b.z};
}

RSC_HD inline Vec3 operator/(Vec3 a, float s) { return a * (1.f / s); }

RSC_HD inline Vec3& operator+=(Vec3& a, Vec3 b) {
  a = a + b;
  return a;
}

RSC_HD inline float dot(Vec3 a, Vec3 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

RSC_HD inline Vec3 cross(Vec3 a, Vec3 b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

RSC_HD inline float length2(Vec3 a) { return dot(a, a); }

RSC_HD inline float length(Vec3 a) { return std::sqrt(dot(a, a)); }

RSC_HD inline Vec3 normalized(Vec3 a) { return a * (1.f / length(a)); }

RSC_HD inline bool is_zero(Vec3 a) {
  return a.x == 0.f && a.y == 0.f && a.z == 0.f;
}

RSC_HD inline Vec3 vmin(Vec3 a, Vec3 b) {
  return {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.z < b.z ? a.z : b.z};
}

RSC_HD inline Vec3 vmax(Vec3 a, Vec3 b) {
  return {a.x > b.x ? a.x : b.x, a.y > b.y ? a.y : b.y, a.z > b.z ? a.z : b.z};
}

RSC_HD inline float component(Vec3 v, int axis) {
  return axis == 0 ? v.x : (axis == 1 ? v.y : v.z);
}

struct Quat {
  float x = 0.f;
  float y = 0.f;
  float z = 0.f;
  float w = 1.f;
};

RSC_HD inline Quat quat_axis_angle(Vec3 axis, float angle) {
  const float d = length(axis);
  const float s = std::sin(angle * 0.5f) / d;
  return {axis.x * s, axis.y * s, axis.z * s, std::cos(angle * 0.5f)};
}

RSC_HD inline Quat quat_mul(Quat a, Quat b) {
  return {a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
          a.w * b.y + a.y * b.w + a.z * b.x - a.x * b.z,
          a.w * b.z + a.z * b.w + a.x * b.y - a.y * b.x,
          a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}

RSC_HD inline Vec3 quat_rotate(Quat q, Vec3 v) {
  const Quat qv = {
      q.w * v.x + q.y * v.z - q.z * v.y, q.w * v.y + q.z * v.x - q.x * v.z,
      q.w * v.z + q.x * v.y - q.y * v.x, -q.x * v.x - q.y * v.y - q.z * v.z};
  const Quat r = quat_mul(qv, {-q.x, -q.y, -q.z, q.w});
  return {r.x, r.y, r.z};
}

RSC_HD inline Vec3 quat_matrix_rotate(Quat q, Vec3 v) {
  const float d = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
  const float s = 2.f / d;
  const float xs = q.x * s, ys = q.y * s, zs = q.z * s;
  const float wx = q.w * xs, wy = q.w * ys, wz = q.w * zs;
  const float xx = q.x * xs, xy = q.x * ys, xz = q.x * zs;
  const float yy = q.y * ys, yz = q.y * zs, zz = q.z * zs;
  const Vec3 r0 = {1.f - (yy + zz), xy - wz, xz + wy};
  const Vec3 r1 = {xy + wz, 1.f - (xx + zz), yz - wx};
  const Vec3 r2 = {xz - wy, yz + wx, 1.f - (xx + yy)};
  return {dot(r0, v), dot(r1, v), dot(r2, v)};
}

}  // namespace rsc
