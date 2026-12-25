#pragma once

#if defined(__CUDACC__)
#define RSC_HD __host__ __device__
#define RSC_NO_UNROLL _Pragma("unroll 1")
#else
#define RSC_HD
#define RSC_NO_UNROLL
#endif
