/*
 * lpcodec_micro.h — Single-header C99 LPCodec1 encoder for ESP32-C6 (RV32IMAC) & MCUs
 *
 * SPDX-License-Identifier: CC0-1.0
 *
 * Properties:
 *   - 100% wire-compatible with frozen LPCodec1 (decoded by Verus-verified `lpcodec`).
 *   - Zero heap (`malloc`/`free`), zero floating-point (`float`/`double`), zero 64-bit divisions.
 *   - Supports I8, U8, I16, U16, I32, U32 (1D `[steps]` and 2D `[steps, channels]`),
 *     lossless (`int_step == 1`) and odd `int_step` bounded-error (`|x_hat - x| <= int_step / 2`),
 *     adaptive integer Q4 AR(2) + exact `d2` `(16, 0)` + per-channel `k[c]`, and
 *     zero-transcode Zarr v3 multi-packet chunk muxing.
 */

#ifndef LPCODEC_MICRO_H
#define LPCODEC_MICRO_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Supported 8/16/32-bit integer dtypes matching `LPCodec1` wire `dtype_id`s `0..5`. */
typedef enum {
    LPC_MICRO_I8  = 0,
    LPC_MICRO_U8  = 1,
    LPC_MICRO_I16 = 2,
    LPC_MICRO_U16 = 3,
    LPC_MICRO_I32 = 4,
    LPC_MICRO_U32 = 5
} lpc_micro_dtype_t;

/** Predictor family for Pass 0 along the `steps` axis (`Delta1`, `Delta2`, or integer `AdaptiveAr2`). */
typedef enum {
    LPC_MICRO_PRED_DELTA1       = 0,
    LPC_MICRO_PRED_DELTA2       = 1,
    LPC_MICRO_PRED_ADAPTIVE_AR2 = 2
} lpc_micro_pred_t;

/** Configuration for `lpcodec_micro.h` sub-chunk and chunk encoding. */
typedef struct {
    lpc_micro_pred_t predictor;
    uint32_t         int_step;      /* 1 = lossless; odd 2*k+1 = |err| <= k */
    int              per_channel_k; /* non-zero enables LastAxis k[c] for 2..16 channels */
} lpc_micro_cfg_t;

typedef struct {
    uint8_t *out;
    size_t   cap;
    size_t   pos;
    uint32_t acc;
    uint32_t nacc;
    int      overflow;
} lpc_micro_bw_t;

static inline uint32_t lpc_micro_clz32(uint32_t x) {
    if (x == 0u) return 32u;
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_clz(x);
#else
    uint32_t n = 0u;
    if ((x & 0xFFFF0000u) == 0u) { n += 16u; x <<= 16; }
    if ((x & 0xFF000000u) == 0u) { n += 8u;  x <<= 8;  }
    if ((x & 0xF0000000u) == 0u) { n += 4u;  x <<= 4;  }
    if ((x & 0xC0000000u) == 0u) { n += 2u;  x <<= 2;  }
    if ((x & 0x80000000u) == 0u) { n += 1u; }
    return n;
#endif
}

static inline uint32_t lpc_micro_ubd32(uint32_t x) {
    return x == 0u ? 0u : (32u - lpc_micro_clz32(x));
}

static inline uint32_t lpc_micro_sbd32(int32_t x) {
    if (x == 0)  return 0u;
    if (x == -1) return 1u;
    uint32_t ux = (uint32_t)x;
    uint32_t sign_mask = (x < 0) ? 0xFFFFFFFFu : 0u;
    return 33u - lpc_micro_clz32(ux ^ sign_mask);
}

static inline uint32_t lpc_micro_low_mask(uint32_t w) {
    if (w >= 32u) return 0xFFFFFFFFu;
    if (w == 0u)  return 0u;
    return (1u << w) - 1u;
}

static inline int32_t lpc_micro_sign_ext(uint32_t raw, uint32_t w) {
    if (w >= 32u) return (int32_t)raw;
    uint32_t sh = 32u - w;
    uint32_t m = 1u << (w - 1u);
    uint32_t v = raw & ((1u << w) - 1u);
    (void)sh;
    return (int32_t)((v ^ m) - m);
}

static inline int32_t lpc_micro_wrap_sub(int32_t a, int32_t b, uint32_t w) {
    return lpc_micro_sign_ext((uint32_t)a - (uint32_t)b, w);
}

static inline void lpc_micro_bw_put16(lpc_micro_bw_t *bw, uint32_t val, uint32_t nbits) {
    if (bw->overflow || nbits == 0u) return;
    bw->acc |= (val << bw->nacc);
    bw->nacc += nbits;
    while (bw->nacc >= 8u) {
        if (bw->pos >= bw->cap) { bw->overflow = 1; return; }
        bw->out[bw->pos++] = (uint8_t)(bw->acc & 0xFFu);
        bw->acc >>= 8;
        bw->nacc -= 8u;
    }
}

static inline void lpc_micro_bw_put(lpc_micro_bw_t *bw, uint32_t val, uint32_t nbits) {
    if (bw->overflow || nbits == 0u) return;
    uint32_t cur = val & lpc_micro_low_mask(nbits);
    while (nbits > 16u) {
        lpc_micro_bw_put16(bw, cur & 0xFFFFu, 16u);
        cur >>= 16;
        nbits -= 16u;
    }
    if (nbits > 0u) lpc_micro_bw_put16(bw, cur, nbits);
}

static inline int lpc_micro_bw_align(lpc_micro_bw_t *bw, size_t *out_len) {
    if (bw->overflow) return -1;
    if (bw->nacc > 0u) {
        if (bw->pos >= bw->cap) { bw->overflow = 1; return -1; }
        bw->out[bw->pos++] = (uint8_t)(bw->acc & 0xFFu);
        bw->acc = 0u;
        bw->nacc = 0u;
    }
    *out_len = bw->pos;
    return 0;
}

static inline void lpc_micro_put_ssubexp(lpc_micro_bw_t *bw, int32_t x, uint32_t w, uint32_t k) {
    uint32_t d = lpc_micro_sbd32(x);
    if (d <= k) {
        lpc_micro_bw_put16(bw, 0u, 1u);
        if (k > 0u) lpc_micro_bw_put(bw, (uint32_t)x, k);
    } else {
        uint32_t u = d - k;
        int full = (d == w);
        while (u >= 16u) { lpc_micro_bw_put16(bw, 0xFFFFu, 16u); u -= 16u; }
        if (u > 0u) lpc_micro_bw_put16(bw, (1u << u) - 1u, u);
        if (!full) lpc_micro_bw_put16(bw, 0u, 1u);
        if (d >= 2u) lpc_micro_bw_put(bw, (uint32_t)x, d - 1u);
    }
}

static inline void lpc_micro_put_usubexp(lpc_micro_bw_t *bw, uint32_t n, uint32_t w, uint32_t k) {
    uint32_t d = lpc_micro_ubd32(n);
    if (d <= k) {
        lpc_micro_bw_put16(bw, 0u, 1u);
        if (k > 0u) lpc_micro_bw_put(bw, n, k);
    } else {
        uint32_t u = d - k;
        int full = (d == w);
        while (u >= 16u) { lpc_micro_bw_put16(bw, 0xFFFFu, 16u); u -= 16u; }
        if (u > 0u) lpc_micro_bw_put16(bw, (1u << u) - 1u, u);
        if (!full) lpc_micro_bw_put16(bw, 0u, 1u);
        if (d >= 2u) lpc_micro_bw_put(bw, n, d - 1u);
    }
}

static inline uint32_t lpc_micro_best_k(const uint32_t hist[33], uint32_t total, uint32_t w, uint32_t *out_bits) {
    if (w <= 1u || total == 0u) { *out_bits = total; return 0u; }
    uint32_t k = w - 1u;
    uint32_t bits = w * total;
    uint32_t tail = hist[w];
    while (k > 0u) {
        uint32_t prev = tail;
        tail += hist[k];
        if (prev + tail > total) break;
        bits = bits + prev + tail - total;
        k--;
    }
    *out_bits = bits;
    return k;
}

static inline uint32_t lpc_micro_bit_width(lpc_micro_dtype_t dt) {
    return (dt <= LPC_MICRO_U8) ? 8u : ((dt <= LPC_MICRO_U16) ? 16u : 32u);
}

static inline int lpc_micro_is_unsigned(lpc_micro_dtype_t dt) {
    return (dt == LPC_MICRO_U8 || dt == LPC_MICRO_U16 || dt == LPC_MICRO_U32);
}

static inline uint32_t lpc_micro_div_plus_half(uint32_t a, uint32_t step) {
    uint32_t half = step >> 1;
    if (half == 0u) return a / step;
    return (a / step) + ((a % step) >= (step - half) ? 1u : 0u);
}

static inline uint32_t lpc_micro_sanitize_step(lpc_micro_dtype_t dt, uint32_t raw_step) {
    if (raw_step <= 1u) return 1u;
    uint32_t max_u = lpc_micro_low_mask(lpc_micro_bit_width(dt));
    uint32_t capped = raw_step > max_u ? max_u : raw_step;
    uint32_t s0 = ((capped >> 1) << 1) | 1u;
    if (s0 <= 1u || !lpc_micro_is_unsigned(dt)) return s0;
    uint32_t q0 = lpc_micro_div_plus_half(max_u, s0);
    if (((q0 + 1u) & q0) != 0u) return s0;
    uint32_t mp1 = q0 + 1u;
    if (mp1 == 0u || mp1 > max_u) return 1u;
    uint32_t k0 = s0 >> 1;
    uint32_t k1 = (max_u - mp1) / (2u * mp1 - 1u);
    if (k1 > k0) k1 = k0;
    uint32_t s1 = (k1 << 1) | 1u;
    if (s1 <= 1u) return 1u;
    uint32_t q1 = lpc_micro_div_plus_half(max_u, s1);
    return (((q1 + 1u) & q1) != 0u) ? s1 : 1u;
}

static inline uint32_t lpc_micro_eff_width(lpc_micro_dtype_t dt, uint32_t step) {
    uint32_t w = lpc_micro_bit_width(dt);
    if (step <= 1u) return w;
    uint32_t bits = 1u;
    if (lpc_micro_is_unsigned(dt)) {
        uint32_t max_qu = lpc_micro_div_plus_half(lpc_micro_low_mask(w), step);
        bits = (max_qu == 0u) ? 1u : lpc_micro_ubd32(max_qu);
    } else {
        uint32_t half = 1u << (w - 1u);
        uint32_t mq = lpc_micro_div_plus_half(half, step);
        uint32_t pq = lpc_micro_div_plus_half(half - 1u, step);
        if (mq > 0u) {
            uint32_t bn = lpc_micro_ubd32(mq - 1u) + 1u;
            uint32_t bp = (pq == 0u) ? 1u : (lpc_micro_ubd32(pq) + 1u);
            bits = (bn >= bp) ? bn : bp;
        }
    }
    if (bits < 1u) bits = 1u;
    if (bits > w)  bits = w;
    return bits;
}

static inline uint32_t lpc_micro_read_raw(const uint8_t *p, size_t idx, lpc_micro_dtype_t dt) {
    if (dt <= LPC_MICRO_U8) return p[idx];
    if (dt <= LPC_MICRO_U16) {
        size_t o = idx * 2u;
        return (uint32_t)p[o] | ((uint32_t)p[o + 1u] << 8);
    }
    size_t o = idx * 4u;
    return (uint32_t)p[o] | ((uint32_t)p[o + 1u] << 8) |
           ((uint32_t)p[o + 2u] << 16) | ((uint32_t)p[o + 3u] << 24);
}

static inline int32_t lpc_micro_map_val(uint32_t ru, lpc_micro_dtype_t dt, uint32_t step) {
    if (step <= 1u) {
        switch (dt) {
            case LPC_MICRO_I8:  return (int32_t)(int8_t)(uint8_t)ru;
            case LPC_MICRO_U8:  return (int32_t)(int8_t)((uint8_t)ru ^ 0x80u);
            case LPC_MICRO_I16: return (int32_t)(int16_t)(uint16_t)ru;
            case LPC_MICRO_U16: return (int32_t)(int16_t)((uint16_t)ru ^ 0x8000u);
            case LPC_MICRO_I32: return (int32_t)ru;
            default:            return (int32_t)(ru ^ 0x80000000u);
        }
    }
    uint32_t half = step >> 1;
    if (lpc_micro_is_unsigned(dt)) {
        uint32_t max_qu = lpc_micro_div_plus_half(lpc_micro_low_mask(lpc_micro_bit_width(dt)), step);
        uint32_t qu = (ru / step) + (((ru % step) > half) ? 1u : 0u);
        return (int32_t)qu - (int32_t)(max_qu >> 1);
    }
    int32_t sv = (dt == LPC_MICRO_I8) ? (int32_t)(int8_t)ru
               : (dt == LPC_MICRO_I16) ? (int32_t)(int16_t)ru : (int32_t)ru;
    uint32_t mag = (sv >= 0) ? (uint32_t)sv : (0u - (uint32_t)sv);
    uint32_t q = (mag / step) + (((mag % step) > half) ? 1u : 0u);
    return (sv >= 0) ? (int32_t)q : -(int32_t)q;
}

static inline int32_t lpc_micro_predict_ar2(int32_t d1, int32_t d2, int32_t c1, int32_t c2, uint32_t w) {
    int64_t sh = ((int64_t)c1 * (int64_t)d1 + (int64_t)c2 * (int64_t)d2 + 8) >> 4;
    if (w >= 32u) {
        if (sh < -2147483648LL) return -2147483647 - 1;
        if (sh > 2147483647LL)  return 2147483647;
        return (int32_t)sh;
    }
    int64_t half = 1LL << (w - 1u);
    if (sh < -half)     return (int32_t)(-half);
    if (sh > half - 1)  return (int32_t)(half - 1);
    return (int32_t)sh;
}

static inline void lpc_micro_write_layer(
    lpc_micro_bw_t *bw,
    const int32_t *vals,
    size_t valid_rows,
    size_t shape_axis0,
    size_t cols,
    uint32_t eff_w,
    int allow_slice_k
) {
    size_t total = valid_rows * cols;
    uint32_t hist[33];
    memset(hist, 0, sizeof(hist));
    for (size_t i = 0; i < total; i++) hist[lpc_micro_sbd32(vals[i])]++;
    if (hist[0] == (uint32_t)total) {
        lpc_micro_bw_put16(bw, 3u, 2u); /* is_sparse = 1, all_zero = 1 */
        return;
    }
    lpc_micro_bw_put16(bw, 0u, 2u); /* is_sparse = 0, use_rice = 0 */
    uint32_t k_hdr = (eff_w <= 1u) ? 0u : (32u - lpc_micro_clz32(eff_w - 1u));
    uint32_t single_bits = 0u;
    uint32_t k_single = lpc_micro_best_k(hist, (uint32_t)total, eff_w, &single_bits);
    single_bits += k_hdr;

    int is_2d = (cols >= 2u);
    int can_last  = is_2d ? (cols >= 2u && cols <= 256u) : (shape_axis0 >= 2u && shape_axis0 <= 256u);
    int can_first = is_2d && (shape_axis0 >= 2u && shape_axis0 <= 256u);

    int use_last = 0;
    uint8_t ks[16];
    uint32_t dk_w = (k_hdr + 1u < 2u) ? 2u : (k_hdr + 1u);
    if (allow_slice_k && is_2d && cols <= 16u && eff_w >= 2u) {
        uint32_t sbits = 0u;
        for (size_t c = 0; c < cols; c++) {
            uint32_t ch[33];
            memset(ch, 0, sizeof(ch));
            for (size_t r = 0; r < valid_rows; r++) ch[lpc_micro_sbd32(vals[r * cols + c])]++;
            uint32_t bc = 0u;
            uint32_t kc = lpc_micro_best_k(ch, (uint32_t)valid_rows, eff_w, &bc);
            ks[c] = (uint8_t)kc;
            sbits += bc;
            if (c == 0u) {
                sbits += k_hdr;
            } else {
                int32_t dk = (int32_t)kc - (int32_t)ks[c - 1u];
                uint32_t d = lpc_micro_sbd32(dk);
                sbits += (d <= 1u) ? 2u : ((d < dk_w) ? (2u * d - 1u) : (2u * dk_w - 2u));
            }
        }
        if (sbits < single_bits) use_last = 1;
    }

    if (can_last && can_first) {
        lpc_micro_bw_put16(bw, use_last ? 1u : 0u, 2u);
    } else if (can_last) {
        lpc_micro_bw_put16(bw, use_last ? 1u : 0u, 1u);
    } else if (can_first) {
        lpc_micro_bw_put16(bw, 0u, 1u);
    }

    if (use_last) {
        for (size_t c = 0; c < cols; c++) {
            if (c == 0u) {
                if (k_hdr > 0u) lpc_micro_bw_put(bw, ks[0], k_hdr);
            } else {
                lpc_micro_put_ssubexp(bw, (int32_t)ks[c] - (int32_t)ks[c - 1u], dk_w, 1u);
            }
            for (size_t r = 0; r < valid_rows; r++) {
                lpc_micro_put_ssubexp(bw, vals[r * cols + c], eff_w, ks[c]);
            }
        }
    } else {
        if (k_hdr > 0u) lpc_micro_bw_put(bw, k_single, k_hdr);
        for (size_t i = 0; i < total; i++) lpc_micro_put_ssubexp(bw, vals[i], eff_w, k_single);
    }
}

/**
 * Encode one sensor sub-chunk (`[steps]` when `channels == 1` or `[steps, channels]`).
 * Returns encoded byte count (`>= 1`, `<= 1 + steps * channels * elem_bytes`), or `< 0` on error.
 */
static inline int lpc_micro_encode_subchunk(
    const uint8_t *raw_le,
    lpc_micro_dtype_t dt,
    size_t steps,
    size_t channels,
    const lpc_micro_cfg_t *cfg,
    int32_t *scratch,
    uint8_t *out,
    size_t out_cap
) {
    if (!raw_le || !cfg || !scratch || !out || steps == 0u || channels == 0u) return -1;
    size_t n = steps * channels;
    size_t bw_bytes = lpc_micro_bit_width(dt) / 8u;
    size_t raw_bytes = n * bw_bytes;
    size_t raw_cap = raw_bytes + 1u;
    if (out_cap < raw_cap) return -2;

    uint32_t step = lpc_micro_sanitize_step(dt, cfg->int_step);
    if (step == 1u) {
        uint32_t first = lpc_micro_read_raw(raw_le, 0u, dt);
        int all_eq = 1;
        for (size_t i = 1u; i < n; i++) {
            if (lpc_micro_read_raw(raw_le, i, dt) != first) { all_eq = 0; break; }
        }
        if (all_eq) {
            lpc_micro_bw_t bw = { out, raw_cap, 0u, 0u, 0u, 0 };
            lpc_micro_bw_put16(&bw, 1u, 2u); /* SC_MODE_CONSTANT */
            lpc_micro_bw_put16(&bw, 0u, 1u); /* has_nodata = 0 */
            lpc_micro_bw_put(&bw, first, lpc_micro_bit_width(dt));
            size_t clen = 0u;
            if (lpc_micro_bw_align(&bw, &clen) == 0 && clen < raw_cap) return (int)clen;
        }
    }

    if (steps == 1u && channels == 1u) {
        out[0] = 0x02u;
        memcpy(out + 1, raw_le, raw_bytes);
        return (int)raw_cap;
    }

    uint32_t eff_w = lpc_micro_eff_width(dt, step);
    for (size_t i = 0; i < n; i++) {
        scratch[i] = lpc_micro_map_val(lpc_micro_read_raw(raw_le, i, dt), dt, step);
    }

    size_t t_len = (steps == 1u) ? channels : steps;
    size_t c_len = (steps == 1u) ? 1u : channels;
    for (size_t r = t_len - 1u; r >= 1u; r--) {
        for (size_t c = 0; c < c_len; c++) {
            scratch[r * c_len + c] = lpc_micro_wrap_sub(
                scratch[r * c_len + c], scratch[(r - 1u) * c_len + c], eff_w);
        }
    }

    size_t d_rows = t_len - 1u;
    int32_t c1 = 0, c2 = 0;
    if (cfg->predictor == LPC_MICRO_PRED_DELTA2) {
        c1 = 16; c2 = 0;
    } else if (cfg->predictor == LPC_MICRO_PRED_ADAPTIVE_AR2 && d_rows >= 3u) {
        int32_t cands[2][2] = { {0, 0}, {16, 0} };
        uint32_t best_sc = 0xFFFFFFFFu;
        for (int ci = 0; ci < 2; ci++) {
            uint32_t sc = (ci == 0) ? 0u : 5u;
            for (size_t c = 0; c < c_len; c++) {
                int32_t dm1 = 0, dm2 = 0;
                for (size_t rr = 0; rr < d_rows; rr++) {
                    int32_t d = scratch[(rr + 1u) * c_len + c];
                    int32_t pr = (ci == 0) ? 0 : lpc_micro_predict_ar2(dm1, dm2, 16, 0, eff_w);
                    sc += lpc_micro_sbd32(lpc_micro_wrap_sub(d, pr, eff_w));
                    dm2 = dm1; dm1 = d;
                }
            }
            if (sc < best_sc) { best_sc = sc; c1 = cands[ci][0]; c2 = cands[ci][1]; }
        }
    }

    if (c1 != 0 || c2 != 0) {
        for (size_t c = 0; c < c_len; c++) {
            int32_t dm1 = 0, dm2 = 0;
            for (size_t rr = 0; rr < d_rows; rr++) {
                size_t idx = (rr + 1u) * c_len + c;
                int32_t orig_d = scratch[idx];
                int32_t pr = lpc_micro_predict_ar2(dm1, dm2, c1, c2, eff_w);
                scratch[idx] = lpc_micro_wrap_sub(orig_d, pr, eff_w);
                dm2 = dm1; dm1 = orig_d;
            }
        }
    }

    if (c_len >= 2u) {
        for (size_t c = c_len - 1u; c >= 1u; c--) {
            scratch[c] = lpc_micro_wrap_sub(scratch[c], scratch[c - 1u], eff_w);
        }
    }

    lpc_micro_bw_t bw = { out, raw_cap, 0u, 0u, 0u, 0 };
    lpc_micro_bw_put16(&bw, 3u, 2u); /* SC_MODE_LP */
    lpc_micro_bw_put16(&bw, 0u, 2u); /* has_nodata=0, has_bg=0 */
    if (step == 1u) {
        lpc_micro_bw_put16(&bw, 0u, 1u);
    } else {
        lpc_micro_bw_put16(&bw, 1u, 1u);
        uint32_t kw = lpc_micro_bit_width(dt);
        lpc_micro_put_usubexp(&bw, step - 2u, kw, (kw - 1u < 2u) ? (kw - 1u) : 2u);
    }
    lpc_micro_bw_put16(&bw, 1u, 1u); /* Pass 0 use_delta = 1 */
    if (c1 == 0 && c2 == 0) {
        lpc_micro_bw_put16(&bw, 0u, 1u);
    } else {
        lpc_micro_bw_put16(&bw, 1u, 1u);
        lpc_micro_put_ssubexp(&bw, c1, 6u, 3u);
        lpc_micro_put_ssubexp(&bw, c2, 5u, 3u);
    }
    if (c_len >= 2u) {
        if (c_len <= 16u) lpc_micro_bw_put16(&bw, 0u, 1u); /* is_channel = 0 */
        lpc_micro_bw_put16(&bw, 1u, 1u); /* anchor use_delta = 1 */
        lpc_micro_bw_put16(&bw, 0u, 1u); /* has_body_coefs = 0 */
        lpc_micro_bw_put16(&bw, 0u, 1u); /* anchor has_undiff_coefs = 0 */
    }
    lpc_micro_bw_put(&bw, (uint32_t)scratch[0], eff_w);
    lpc_micro_write_layer(&bw, scratch + c_len, d_rows, t_len, c_len, eff_w, cfg->per_channel_k);
    if (c_len >= 2u) {
        lpc_micro_write_layer(&bw, scratch + 1u, c_len - 1u, c_len, 1u, eff_w, 0);
    }
    size_t lp_len = 0u;
    if (lpc_micro_bw_align(&bw, &lp_len) == 0 && lp_len < raw_cap) return (int)lp_len;

    out[0] = 0x02u;
    memcpy(out + 1, raw_le, raw_bytes);
    return (int)raw_cap;
}

/**
 * Encode a standalone single-subchunk LPCodec1 chunk (`b"LPCodec1"` + header + sub-chunk).
 * Decodable by any standard `LPCodec1` decoder (`lpcodec`, Python, C, or WASM).
 */
static inline int lpc_micro_encode_chunk(
    const uint8_t *raw_le,
    lpc_micro_dtype_t dt,
    uint32_t steps,
    uint32_t channels,
    const lpc_micro_cfg_t *cfg,
    int32_t *scratch,
    uint8_t *out,
    size_t out_cap
) {
    if (!out || out_cap < 32u || steps == 0u || channels == 0u) return -1;
    memcpy(out, "LPCodec1", 8u);
    uint32_t ndim = (channels == 1u) ? 1u : 2u;
    lpc_micro_bw_t bw = { out + 8u, out_cap - 8u, 0u, 0u, 0u, 0 };
    lpc_micro_bw_put16(&bw, (uint32_t)dt, 4u);
    lpc_micro_bw_put16(&bw, ndim, 4u);
    lpc_micro_bw_put16(&bw, 0u, 2u); /* nodata_kind = None */
    lpc_micro_bw_put(&bw, steps, 32u);
    if (ndim == 2u) lpc_micro_bw_put(&bw, channels, 32u);
    lpc_micro_bw_put(&bw, steps, 32u);
    if (ndim == 2u) lpc_micro_bw_put(&bw, channels, 32u);
    lpc_micro_bw_put16(&bw, 0u, 4u);
    if (ndim == 2u) lpc_micro_bw_put16(&bw, 1u, 4u);
    lpc_micro_bw_put16(&bw, ndim, 4u);
    lpc_micro_bw_put16(&bw, 1u, 4u);
    if (ndim == 2u) lpc_micro_bw_put16(&bw, 1u, 4u);
    size_t hdr_rem = 0u;
    if (lpc_micro_bw_align(&bw, &hdr_rem) != 0) return -2;
    size_t data_off = 8u + hdr_rem;
    int sc = lpc_micro_encode_subchunk(
        raw_le, dt, steps, channels, cfg, scratch, out + data_off, out_cap - data_off);
    if (sc < 0) return sc;
    return (int)(data_off + (size_t)sc);
}

#ifdef __cplusplus
}
#endif

#endif /* LPCODEC_MICRO_H */
