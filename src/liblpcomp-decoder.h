// Header file for LPComp decoder C wrapper.

#pragma once

#ifdef __cplusplus
#include <cstddef>
#include <cstdint>
extern "C" {
#else
#include <stddef.h>
#include <stdint.h>
#endif

// Read the number of stereo sample pairs encoded in a compressed block.
// Returns 1 on success, 0 if input_num_bytes is too small.
extern int lpcomp_decoded_num_sample_tuples(const uint8_t *input, size_t input_num_bytes, size_t *num_sample_tuples);

// Decode a compressed block into interleaved 16-bit stereo samples.
// Arguments:
//   input = pointer to compressed block bytes
//   input_num_bytes = length of input in bytes
//   output = pointer to output buffer with room for at least max_num_sample_tuples stereo pairs
//   max_num_sample_tuples = capacity of output buffer in stereo sample pairs
//   num_sample_tuples_read = receives the number of stereo sample pairs decoded (may be NULL)
// Returns:
//   1 on success, 0 on error (truncated input or output buffer too small).
extern int lpcomp_decode(const uint8_t *input, size_t input_num_bytes, int16_t *output, size_t max_num_sample_tuples, size_t *num_sample_tuples_read);

#ifdef __cplusplus
}
#endif
