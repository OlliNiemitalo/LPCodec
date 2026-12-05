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

// Maximum number of bytes that lpcomp_encode can write for a block of num_sample_tuples x num_channels samples.
extern size_t lpcomp_max_encoded_bytes(size_t num_sample_tuples, size_t num_channels);

// Losslessly encode a block of interleaved 16-bit multi-channel samples.
// Arguments:
//   input = pointer to interleaved 16-bit data (num_sample_tuples * num_channels int16_t values)
//   num_sample_tuples = number of multi-channel sample tuples to encode
//   num_channels = number of channels per sample tuple
//   output = pointer to output buffer of at least lpcomp_max_encoded_bytes(num_sample_tuples, num_channels) bytes
//   num_bits_written = optional pointer receiving exact number of bits written (may be NULL)
// Returns:
//   number of bytes written to output.
extern size_t lpcomp_encode(const int16_t *input, size_t num_sample_tuples, size_t num_channels,
                            uint8_t *output, size_t *num_bits_written);

#ifdef __cplusplus
}
#endif
