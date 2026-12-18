#pragma once

#if defined(__CUDACC__)
#define RSC_HD __host__ __device__
#define RSC_NOINLINE __noinline__
#elif defined(_MSC_VER)
#define RSC_HD
#define RSC_NOINLINE __declspec(noinline)
#else
#define RSC_HD
#define RSC_NOINLINE __attribute__((noinline))
#endif
