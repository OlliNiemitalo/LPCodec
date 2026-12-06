// LPCodec decoder C wrapper.

#include "liblpcodec-decoder.h"
#include "lpcodec-core.hpp"

static lpcodec::LPCodecDecoder decoder;

extern "C" int lpcodec_decoded_shape(const uint8_t *src, size_t src_nbytes,
                                    size_t *num_rows, size_t *num_cols) {
  size_t rows = 0, cols = 0;
  if (!lpcodec::decodedShape(src, src_nbytes, rows, cols)) {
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

extern "C" int lpcodec_decode(const uint8_t *src, size_t src_nbytes, int16_t *dst,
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
