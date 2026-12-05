// LPComp decoder C wrapper.

#include "liblpcomp-decoder.h"
#include "lpcomp-core.hpp"

static lpcomp::LPCompDecoder decoder;

extern "C" int lpcomp_decoded_shape(const uint8_t *src, size_t src_nbytes,
                                    size_t *num_rows, size_t *num_cols) {
  size_t rows = 0, cols = 0;
  if (!lpcomp::decodedShape(src, src_nbytes, rows, cols)) {
    return 0;
  }
  if (num_rows != nullptr) {
    *num_rows = rows;
  }
  if (num_cols != nullptr) {
    *num_cols = cols;
  }
  return 1;
}

extern "C" int lpcomp_decode(const uint8_t *src, size_t src_nbytes, int16_t *dst,
                             size_t dst_nelems, size_t *num_rows, size_t *num_cols) {
  size_t rows = 0, cols = 0;
  bool ok = decoder.decode(src, src_nbytes, dst, dst_nelems, rows, cols);
  if (num_rows != nullptr) {
    *num_rows = rows;
  }
  if (num_cols != nullptr) {
    *num_cols = cols;
  }
  return ok ? 1 : 0;
}
