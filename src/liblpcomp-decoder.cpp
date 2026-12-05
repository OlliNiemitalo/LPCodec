// LPComp decoder C wrapper.

#include "liblpcomp-decoder.h"
#include "lpcomp-core.hpp"

static lpcomp::LPCompDecoder decoder;

extern "C" int lpcomp_decoded_header(const uint8_t *input, size_t input_num_bytes,
                                     size_t *num_sample_tuples, size_t *num_channels) {
  size_t tuples = 0, channels = 0;
  if (!lpcomp::decodedHeader(input, input_num_bytes, tuples, channels)) {
    return 0;
  }
  if (num_sample_tuples != nullptr) {
    *num_sample_tuples = tuples;
  }
  if (num_channels != nullptr) {
    *num_channels = channels;
  }
  return 1;
}

extern "C" int lpcomp_decode(const uint8_t *input, size_t input_num_bytes, int16_t *output,
                             size_t max_num_samples, size_t *num_sample_tuples_read,
                             size_t *num_channels_read) {
  size_t tuples = 0, channels = 0;
  bool ok = decoder.decode(input, input_num_bytes, output, max_num_samples, tuples, channels);
  if (num_sample_tuples_read != nullptr) {
    *num_sample_tuples_read = tuples;
  }
  if (num_channels_read != nullptr) {
    *num_channels_read = channels;
  }
  return ok ? 1 : 0;
}
