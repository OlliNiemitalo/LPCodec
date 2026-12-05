// Header file for LPComp encoder C wrapper.

#pragma once

#ifdef __cplusplus
#include <cstddef>
#include <cstdint>
extern "C" {
#else
#include <stddef.h>
#include <stdint.h>
#endif

// Maximum number of bytes that lpcomp_encode can write for a block of num_sample_tuples stereo pairs.
extern size_t lpcomp_max_encoded_bytes(size_t num_sample_tuples);

// Losslessly encode a block of interleaved 16-bit stereo samples.
// Arguments:
//   input = pointer to interleaved stereo 16-bit audio (2 * num_sample_tuples int16_t values)
//   num_sample_tuples = number of stereo sample pairs to encode
//   output = pointer to output buffer of at least lpcomp_max_encoded_bytes(num_sample_tuples) bytes
//   num_bits_written = optional pointer receiving exact number of bits written (may be NULL)
// Returns:
//   number of bytes written to output.
extern size_t lpcomp_encode(const int16_t *input, size_t num_sample_tuples, uint8_t *output, size_t *num_bits_written);

#ifdef __cplusplus
}
#endif
