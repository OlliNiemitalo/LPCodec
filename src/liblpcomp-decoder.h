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

// Read the sample tuple count and channel count encoded in a compressed block header.
// Returns 1 on success, 0 if input_num_bytes is too small.
extern int lpcomp_decoded_header(const uint8_t *input, size_t input_num_bytes,
                                 size_t *num_sample_tuples, size_t *num_channels);

// Decode a compressed block into interleaved 16-bit multi-channel samples.
// Arguments:
//   input = pointer to compressed block bytes
//   input_num_bytes = length of input in bytes
//   output = pointer to output buffer with room for at least max_num_samples int16_t values
//   max_num_samples = capacity of output buffer in int16_t elements
//   num_sample_tuples_read = receives the number of sample tuples decoded (may be NULL)
//   num_channels_read = receives the number of channels decoded (may be NULL)
// Returns:
//   1 on success, 0 on error (truncated input or output buffer too small).
extern int lpcomp_decode(const uint8_t *input, size_t input_num_bytes, int16_t *output,
                         size_t max_num_samples, size_t *num_sample_tuples_read,
                         size_t *num_channels_read);

#ifdef __cplusplus
}
#endif
