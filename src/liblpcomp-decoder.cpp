// LPComp decoder C wrapper.

#include "liblpcomp-decoder.h"
#include "lpcomp-core.hpp"

static lpcomp::LPCompDecoder decoder;

extern "C" int lpcomp_decoded_num_sample_tuples(const uint8_t *input, size_t input_num_bytes, size_t *num_sample_tuples) {
  size_t count = 0;
  if (!lpcomp::decodedNumSampleTuples(input, input_num_bytes, count)) {
    return 0;
  }
  if (num_sample_tuples != nullptr) {
    *num_sample_tuples = count;
  }
  return 1;
}

extern "C" int lpcomp_decode(const uint8_t *input, size_t input_num_bytes, int16_t *output, size_t max_num_sample_tuples, size_t *num_sample_tuples_read) {
  size_t count = 0;
  bool ok = decoder.decode(input, input_num_bytes, output, max_num_sample_tuples, count);
  if (num_sample_tuples_read != nullptr) {
    *num_sample_tuples_read = count;
  }
  return ok ? 1 : 0;
}
