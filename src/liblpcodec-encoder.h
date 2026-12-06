// Header file for LPCodec encoder C wrapper.

#pragma once

#ifdef __cplusplus
#include <cstddef>
#include <cstdint>
extern "C" {
#else
#include <stddef.h>
#include <stdint.h>
#endif

// Maximum encoded size in bytes for an int16 chunk of shape (num_rows, num_cols).
extern size_t lpcodec_max_encoded_bytes(size_t num_rows, size_t num_cols);

// Losslessly encode a C-contiguous int16 chunk of shape (num_rows, num_cols).
// Arguments:
//   src = pointer to C-contiguous int16 array (num_rows * num_cols elements)
//   num_rows = chunk length along axis 0
//   num_cols = chunk width / channel count along axis 1
//   dst = pointer to output buffer of at least lpcodec_max_encoded_bytes(num_rows, num_cols) bytes
//   num_bits_written = optional pointer receiving exact number of bits written (may be NULL)
// Returns:
//   number of bytes written to dst.
extern size_t lpcodec_encode(const int16_t *src, size_t num_rows, size_t num_cols,
                            uint8_t *dst, size_t *num_bits_written);

#ifdef __cplusplus
}
#endif
