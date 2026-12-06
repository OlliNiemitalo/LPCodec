// LPCodec encoder C wrapper.

#include "liblpcodec-encoder.h"
#include "lpcodec-core.hpp"

static lpcodec::LPCodecEncoder encoder;

extern "C" size_t lpcodec_max_encoded_bytes(size_t num_rows, size_t num_cols) {
  return lpcodec::maxEncodedBytes(num_rows, num_cols);
}

extern "C" size_t lpcodec_encode(const int16_t *src, size_t num_rows, size_t num_cols,
                                uint8_t *dst, size_t *num_bits_written) {
  return encoder.encode(src, num_rows, num_cols, dst, num_bits_written);
}
