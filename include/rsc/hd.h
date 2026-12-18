#pragma once

#if defined(__CUDACC__)
#define RSC_HD __host__ __device__
#else
#define RSC_HD
#endif
