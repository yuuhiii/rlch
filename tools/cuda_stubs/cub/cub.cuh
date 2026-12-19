#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <type_traits>

namespace cub {

struct DeviceScan {
  template <class InputIteratorT, class OutputIteratorT, class NumItemsT>
  RSC_CUDA_STUB_FN static cudaError_t InclusiveSum(
      void* d_temp_storage, size_t& temp_storage_bytes,
      InputIteratorT d_in, OutputIteratorT d_out, NumItemsT num_items,
      cudaStream_t stream = nullptr) {
    static_assert(std::is_integral_v<NumItemsT>,
                  "CUB num_items must be integral");
    static_assert(std::is_pointer_v<InputIteratorT>,
                  "CUB InclusiveSum input must be an iterator (stub: pointer)");
    static_assert(std::is_pointer_v<OutputIteratorT>,
                  "CUB InclusiveSum output must be an iterator (stub: pointer)");
    static_assert(sizeof(decltype(*d_in)) > 0 && sizeof(decltype(*d_out)) > 0,
                  "CUB InclusiveSum iterators must be dereferenceable");
    (void)stream;
    const size_t items =
        num_items > 0 ? static_cast<size_t>(num_items) : size_t{0};
    const size_t required =
        items == 0 ? size_t{0} : ((items * sizeof(*d_out) + 255u) & ~size_t{255u}) + 256u;
    if (d_temp_storage == nullptr) {
      temp_storage_bytes = required;
      return cudaSuccess;
    }
    if (temp_storage_bytes < required) {
      temp_storage_bytes = required;
      return cudaErrorInvalidValue;
    }
#if defined(RSC_CUDA_STUB_EXECUTE)
    using value_type = std::remove_cv_t<std::remove_reference_t<decltype(d_out[0])>>;
    value_type sum{};
    for (size_t i = 0; i < items; ++i) {
      sum = static_cast<value_type>(sum + static_cast<value_type>(d_in[i]));
      d_out[i] = sum;
    }
#endif
    return cudaSuccess;
  }
};

}  // namespace cub
