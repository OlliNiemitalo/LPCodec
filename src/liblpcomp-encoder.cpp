// LPComp encoder C wrapper.

#include "liblpcomp-encoder.h"
#include "lpcomp-core.hpp"

static lpcomp::LPCompEncoder encoder;

extern "C" size_t lpcomp_max_encoded_bytes(size_t num_rows, size_t num_cols) {
  return lpcomp::maxEncodedBytes(num_rows, num_cols);
}

extern "C" size_t lpcomp_encode(const int16_t *src, size_t num_rows, size_t num_cols,
                                uint8_t *dst, size_t *num_bits_written) {
  return encoder.encode(src, num_rows, num_cols, dst, num_bits_written);
}
