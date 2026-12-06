// Header file for LPCodec decoder C wrapper.

#pragma once

#ifdef __cplusplus
#include <cstddef>
#include <cstdint>
extern "C" {
#else
#include <stddef.h>
#include <stdint.h>
#endif

// Read the chunk shape (num_rows, num_cols) from an encoded buffer header.
// Returns 1 on success, 0 if src_nbytes is too small.
extern int lpcodec_decoded_shape(const uint8_t *src, size_t src_nbytes,
                                size_t *num_rows, size_t *num_cols);

// Decode an encoded chunk into a C-contiguous int16 buffer.
// Arguments:
//   src = pointer to encoded chunk bytes
//   src_nbytes = length of src in bytes
//   dst = pointer to output int16 buffer with room for at least dst_nelems elements
//   dst_nelems = capacity of dst in int16 elements
//   num_rows = receives the decoded row count along axis 0 (may be NULL)
//   num_cols = receives the decoded column/channel count along axis 1 (may be NULL)
// Returns:
//   1 on success, 0 on error (truncated input or output buffer too small).
extern int lpcodec_decode(const uint8_t *src, size_t src_nbytes, int16_t *dst,
                         size_t dst_nelems, size_t *num_rows, size_t *num_cols);

#ifdef __cplusplus
}
#endif
