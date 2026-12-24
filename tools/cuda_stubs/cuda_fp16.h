#pragma once

#include <cstdio>
#include <cstdlib>

struct __half {
  unsigned short bits = 0;
};

inline __half __float2half(float) {
  std::fprintf(stderr, "half conversion is not emulated on the host\n");
  std::abort();
}

inline unsigned short __half_as_ushort(__half value) { return value.bits; }
