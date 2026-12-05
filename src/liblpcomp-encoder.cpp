// LPComp encoder C wrapper.

#include "liblpcomp-encoder.h"
#include "lpcomp-core.hpp"

static lpcomp::LPCompEncoder encoder;

extern "C" size_t lpcomp_max_encoded_bytes(size_t num_sample_tuples, size_t num_channels) {
  return lpcomp::maxEncodedBytes(num_sample_tuples, num_channels);
}

extern "C" size_t lpcomp_encode(const int16_t *input, size_t num_sample_tuples, size_t num_channels,
                                uint8_t *output, size_t *num_bits_written) {
  return encoder.encode(input, num_sample_tuples, num_channels, output, num_bits_written);
}
