use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const C99_TEST_PROGRAM: &str = r#"
#include "lpcodec.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#define LPC_STR_(x) #x
#define LPC_STR(x) LPC_STR_(x)
#define LPC_EXPECTED_VER \
    LPC_STR(LPCODEC_VERSION_MAJOR) "." LPC_STR(LPCODEC_VERSION_MINOR) "." LPC_STR(LPCODEC_VERSION_PATCH)

static int test_subchunk_visit_all(
    size_t tile_idx,
    size_t ndim,
    const size_t *origin,
    const size_t *shape,
    const uint8_t *data_ptr,
    size_t data_len,
    void *user_ctx
) {
    size_t *cnt = (size_t *)user_ctx;
    assert(tile_idx == *cnt);
    assert(ndim == 2);
    assert(origin != NULL && shape != NULL && data_ptr != NULL);
    assert(shape[0] == 2 && shape[1] == 2);
    assert(data_len == 4 * sizeof(double));
    *cnt += 1;
    return 0;
}

static int test_subchunk_abort_after_2(
    size_t tile_idx,
    size_t ndim,
    const size_t *origin,
    const size_t *shape,
    const uint8_t *data_ptr,
    size_t data_len,
    void *user_ctx
) {
    (void)tile_idx;
    (void)ndim;
    (void)origin;
    (void)shape;
    (void)data_ptr;
    (void)data_len;
    size_t *cnt = (size_t *)user_ctx;
    *cnt += 1;
    return (*cnt >= 2) ? 7 : 0;
}

int main(void) {
    assert(strcmp(lpcodec_version(), LPC_EXPECTED_VER) == 0);
    assert(lpcodec_dtype_byte_width(LPCODEC_DTYPE_I16) == 2);
    assert(lpcodec_dtype_byte_width(LPCODEC_DTYPE_F64) == 8);

    /* 1. Lossless 2D int16 encode + decode_into + nodata helper */
    int16_t input[32 * 32];
    for (size_t i = 0; i < 32 * 32; ++i) {
        input[i] = (i % 97 == 0) ? -9999 : (int16_t)((int)(i * 3) % 400 - 200);
    }
    size_t shape[2] = {32, 32};
    size_t sc_shape[2] = {16, 16};

    lpcodec_encode_config_t cfg;
    lpcodec_encode_config_init(&cfg);
    assert(lpcodec_nodata_from_int(LPCODEC_DTYPE_I16, -9999, &cfg.nodata_kind, &cfg.nodata_bits) == LPCODEC_OK);
    cfg.subchunk_shape = sc_shape;
    cfg.subchunk_shape_ndim = 2;

    lpcodec_buffer_t encoded = {NULL, 0, 0};
    lpcodec_encode_stats_t stats;
    lpcodec_status_t st = lpcodec_encode(
        input, sizeof(input), LPCODEC_DTYPE_I16, shape, 2, &cfg, &encoded, &stats
    );
    assert(st == LPCODEC_OK);
    assert(encoded.len > 8);
    assert(memcmp(encoded.data, LPCODEC_MAGIC, LPCODEC_MAGIC_LEN) == 0);
    assert(stats.num_subchunks == 4);

    lpcodec_chunk_info_t info;
    assert(lpcodec_inspect_chunk(encoded.data, encoded.len, 32 * 32, &info) == LPCODEC_OK);
    assert(info.dtype == LPCODEC_DTYPE_I16);
    assert(info.ndim == 2);
    assert(info.shape[0] == 32 && info.shape[1] == 32);
    assert(info.num_subchunks == 4);

    int16_t restored[32 * 32];
    assert(lpcodec_decode_into(
        encoded.data, encoded.len, 32 * 32, 0, restored, sizeof(restored), NULL
    ) == LPCODEC_OK);
    assert(memcmp(input, restored, sizeof(input)) == 0);

    /* 2. Box partial decode [8..24, 8..24] across all 4 sub-chunks */
    size_t box_start[2] = {8, 8};
    size_t box_shape[2] = {16, 16};
    lpcodec_box_plan_t *plan = NULL;
    assert(lpcodec_box_plan_create(
        encoded.data, encoded.len, 32 * 32, box_start, box_shape, 2, &plan
    ) == LPCODEC_OK);
    size_t n_tiles = lpcodec_box_plan_num_tiles(plan);
    assert(n_tiles == 4);
    uint64_t plan_total_b = 0;
    assert(lpcodec_box_plan_total_bytes(plan, &plan_total_b));
    assert(plan_total_b > 0 && plan_total_b <= encoded.len);

    const uint8_t *tile_ptrs[4];
    size_t tile_lens[4];
    for (size_t i = 0; i < n_tiles; ++i) {
        size_t tid = 0;
        uint64_t off = 0, len = 0;
        bool to_end = false;
        assert(lpcodec_box_plan_tile_range(plan, i, &tid, &off, &len, &to_end) == LPCODEC_OK);
        tile_ptrs[i] = encoded.data + (size_t)off;
        tile_lens[i] = to_end ? (encoded.len - (size_t)off) : (size_t)len;
    }

    lpcodec_buffer_t box_out = {NULL, 0, 0};
    assert(lpcodec_box_plan_gather(plan, tile_ptrs, tile_lens, n_tiles, 1, &box_out) == LPCODEC_OK);
    assert(box_out.len == 16 * 16 * sizeof(int16_t));

    const int16_t *box_vals = (const int16_t *)box_out.data;
    size_t k = 0;
    for (size_t y = 8; y < 24; ++y) {
        for (size_t x = 8; x < 24; ++x) {
            assert(box_vals[k++] == input[y * 32 + x]);
        }
    }

    lpcodec_box_plan_free(plan);
    lpcodec_buffer_free(&box_out);
    lpcodec_buffer_free(&encoded);

    /* 3. Bounded-error float64 + deterministic chunk key derivation */
    double fdata[128];
    for (size_t i = 0; i < 128; ++i) {
        fdata[i] = 273.15 + 0.01 * (double)i;
    }
    size_t fshape[1] = {128};
    uint32_t seed[4] = {1u, 2u, 3u, 4u};
    uint64_t coords[2] = {10u, 20u};
    lpcodec_encode_config_init(&cfg);
    cfg.tolerance_mode = LPCODEC_TOL_ABSOLUTE;
    cfg.tolerance_param_a = 0.005;
    cfg.dither_mode = LPCODEC_DITHER_SEEDED;
    assert(lpcodec_derive_chunk_key(seed, coords, 2, cfg.dither_key) == LPCODEC_OK);

    lpcodec_buffer_t fenc = {NULL, 0, 0};
    lpcodec_buffer_t fdec = {NULL, 0, 0};
    assert(lpcodec_encode(fdata, sizeof(fdata), LPCODEC_DTYPE_F64, fshape, 1, &cfg, &fenc, NULL) == LPCODEC_OK);
    assert(lpcodec_decode(fenc.data, fenc.len, 128, 1, &fdec, NULL) == LPCODEC_OK);
    assert(fdec.len == sizeof(fdata));
    const double *fgot = (const double *)fdec.data;
    for (size_t i = 0; i < 128; ++i) {
        assert(fabs(fgot[i] - fdata[i]) <= 0.005);
    }

    lpcodec_buffer_free(&fdec);
    lpcodec_buffer_free(&fenc);

    /* 4. Heteroscedastic per-pixel sigma map (`lpcodec_encode_noise_sigma_map`) */
    double sig_map[128];
    for (size_t i = 0; i < 128; ++i) {
        sig_map[i] = (i < 64) ? 0.01 : 0.10;
    }
    size_t sc1[1] = {64};
    lpcodec_encode_config_init(&cfg);
    cfg.subchunk_shape = sc1;
    cfg.subchunk_shape_ndim = 1;
    cfg.dither_mode = LPCODEC_DITHER_SEEDED;
    assert(lpcodec_derive_chunk_key(seed, coords, 2, cfg.dither_key) == LPCODEC_OK);

    lpcodec_buffer_t henc = {NULL, 0, 0};
    lpcodec_buffer_t hdec = {NULL, 0, 0};
    assert(lpcodec_encode_noise_sigma_map(
        fdata, sizeof(fdata), LPCODEC_DTYPE_F64, fshape, 1, &cfg, sig_map, fshape, 1, 1.0, &henc, NULL
    ) == LPCODEC_OK);
    assert(lpcodec_decode(henc.data, henc.len, 128, 1, &hdec, NULL) == LPCODEC_OK);
    const double *hgot = (const double *)hdec.data;
    for (size_t i = 0; i < 128; ++i) {
        assert(fabs(hgot[i] - fdata[i]) <= 0.5 * sig_map[i]);
    }
    lpcodec_buffer_free(&hdec);
    lpcodec_buffer_free(&henc);

    /* 4b. Broadcast 1D channel max_error_map [4] onto [32, 4] */
    double bdata[32 * 4];
    for (size_t i = 0; i < 32 * 4; ++i) {
        bdata[i] = sin((double)i * 0.13);
    }
    size_t bshape[2] = {32, 4};
    size_t bsc[2] = {16, 1};
    double ch_errs[4] = {0.002, 0.01, 0.05, 0.20};
    size_t mshape[1] = {4};
    lpcodec_encode_config_init(&cfg);
    cfg.subchunk_shape = bsc;
    cfg.subchunk_shape_ndim = 2;
    cfg.dither_mode = LPCODEC_DITHER_SEEDED;
    assert(lpcodec_derive_chunk_key(seed, coords, 2, cfg.dither_key) == LPCODEC_OK);
    lpcodec_buffer_t benc = {NULL, 0, 0};
    lpcodec_buffer_t bdec = {NULL, 0, 0};
    assert(lpcodec_encode_heteroscedastic(
        bdata, sizeof(bdata), LPCODEC_DTYPE_F64, bshape, 2, &cfg, ch_errs, mshape, 1, &benc, NULL
    ) == LPCODEC_OK);
    assert(lpcodec_decode(benc.data, benc.len, 32 * 4, 1, &bdec, NULL) == LPCODEC_OK);
    const double *bgot = (const double *)bdec.data;
    for (size_t i = 0; i < 32 * 4; ++i) {
        assert(fabs(bgot[i] - bdata[i]) <= ch_errs[i % 4]);
    }
    lpcodec_buffer_free(&bdec);
    lpcodec_buffer_free(&benc);

    /* 5. Extended decode_ex / decode_into_ex / box_gather_ex & subchunk visitor callback */
    double ovf_in[16];
    ovf_in[0] = 70000.0;
    ovf_in[1] = INFINITY;
    ovf_in[2] = NAN;
    for (size_t i = 3; i < 16; ++i) {
        ovf_in[i] = (double)i * 1.5;
    }
    size_t shape16[2] = {4, 4};
    size_t sc16[2] = {2, 2};
    lpcodec_encode_config_init(&cfg);
    cfg.nodata_kind = LPCODEC_NODATA_FLOAT_NAN;
    cfg.subchunk_shape = sc16;
    cfg.subchunk_shape_ndim = 2;

    lpcodec_buffer_t enc16 = {NULL, 0, 0};
    assert(lpcodec_encode(ovf_in, sizeof(ovf_in), LPCODEC_DTYPE_F64, shape16, 2, &cfg, &enc16, NULL) == LPCODEC_OK);

    lpcodec_decode_options_t dopts;
    lpcodec_decode_options_init(&dopts);
    dopts.has_out_dtype = true;
    dopts.out_dtype = LPCODEC_DTYPE_F16;
    dopts.rounding = LPCODEC_ROUND_STOCHASTIC;
    dopts.rounding_seed[0] = 42u;
    dopts.saturate_overflow = true;
    dopts.num_threads = 2;

    uint16_t f16_out[16];
    assert(lpcodec_decode_into_ex(
        enc16.data, enc16.len, &dopts, f16_out, sizeof(f16_out), &info
    ) == LPCODEC_OK);
    assert(info.dtype == LPCODEC_DTYPE_F64);
    assert(f16_out[0] == 0x7BFFu); /* +65504.0 saturated */
    assert(f16_out[1] == 0x7C00u); /* +Inf preserved */
    assert(f16_out[2] == 0x7E00u); /* qNaN */

    lpcodec_buffer_t ex_buf = {NULL, 0, 0};
    assert(lpcodec_decode_ex(enc16.data, enc16.len, &dopts, &ex_buf, NULL) == LPCODEC_OK);
    assert(ex_buf.len == sizeof(f16_out));
    assert(memcmp(ex_buf.data, f16_out, sizeof(f16_out)) == 0);
    lpcodec_buffer_free(&ex_buf);

    /* Box gather with out_dtype = F16 */
    size_t bstart2[2] = {0, 0};
    size_t bshape2[2] = {2, 3};
    lpcodec_box_plan_t *bplan2 = NULL;
    assert(lpcodec_box_plan_create(enc16.data, enc16.len, 16, bstart2, bshape2, 2, &bplan2) == LPCODEC_OK);
    size_t nt2 = lpcodec_box_plan_num_tiles(bplan2);
    const uint8_t *tptrs2[4];
    size_t tlens2[4];
    for (size_t i = 0; i < nt2; ++i) {
        size_t tid = 0;
        uint64_t off = 0, len = 0;
        bool to_end = false;
        assert(lpcodec_box_plan_tile_range(bplan2, i, &tid, &off, &len, &to_end) == LPCODEC_OK);
        tptrs2[i] = enc16.data + (size_t)off;
        tlens2[i] = to_end ? (enc16.len - (size_t)off) : (size_t)len;
    }
    lpcodec_buffer_t box_f16 = {NULL, 0, 0};
    assert(lpcodec_box_gather_ex(bplan2, tptrs2, tlens2, nt2, &dopts, &box_f16) == LPCODEC_OK);
    assert(box_f16.len == 6 * sizeof(uint16_t));
    const uint16_t *bf16_ptr = (const uint16_t *)box_f16.data;
    assert(bf16_ptr[0] == 0x7BFFu && bf16_ptr[1] == 0x7C00u && bf16_ptr[2] == 0x7E00u);
    lpcodec_box_plan_free(bplan2);
    lpcodec_buffer_free(&box_f16);

    /* Subchunk visitor callback: full traversal + early abort */
    size_t cb_count = 0;
    assert(lpcodec_decode_subchunks_cb(
        enc16.data, enc16.len, 16, 2, test_subchunk_visit_all, &cb_count
    ) == LPCODEC_OK);
    assert(cb_count == 4);

    cb_count = 0;
    assert(lpcodec_decode_subchunks_cb(
        enc16.data, enc16.len, 16, 2, test_subchunk_abort_after_2, &cb_count
    ) == LPCODEC_ERR_CALLBACK_ABORTED);
    assert(cb_count == 2);

    lpcodec_buffer_free(&enc16);
    return 0;
}
"#;

fn build_staticlib(manifest_dir: &Path) -> PathBuf {
    let base_target = env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest_dir.join("../../target"));
    let c_target_dir = base_target.join("capi_test_build");
    let cargo = env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let manifest_path = manifest_dir.join("Cargo.toml");
    let build = Command::new(&cargo)
        .args([
            "build",
            "--manifest-path",
            manifest_path.to_str().unwrap(),
            "--target-dir",
            c_target_dir.to_str().unwrap(),
        ])
        .output()
        .expect("build lpcodec-capi staticlib for C99 smoke test");
    assert!(
        build.status.success(),
        "cargo build -p lpcodec-capi failed:\n{}",
        String::from_utf8_lossy(&build.stderr)
    );
    let candidates = [
        c_target_dir.join("debug/liblpcodec.a"),
        c_target_dir.join("debug/lpcodec.lib"),
    ];
    candidates
        .into_iter()
        .find(|p| p.exists())
        .unwrap_or_else(|| panic!("built staticlib not found under {}", c_target_dir.display()))
}

#[test]
fn c99_header_and_staticlib_link_and_execute() {
    let cc = env::var("CC").unwrap_or_else(|_| "cc".to_string());
    if Command::new(&cc).arg("--version").output().is_err() {
        eprintln!("skipping C99 smoke test: C compiler `{cc}` not available");
        return;
    }

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let staticlib = build_staticlib(&manifest_dir);

    let tmp_dir = env::temp_dir().join(format!("lpcodec_c99_smoke_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).expect("create temp dir");
    let c_src = tmp_dir.join("smoke.c");
    let exe = tmp_dir.join(if cfg!(windows) { "smoke.exe" } else { "smoke" });
    fs::write(&c_src, C99_TEST_PROGRAM).expect("write smoke.c");

    let include_dir = manifest_dir.join("include");
    let mut cmd = Command::new(&cc);
    cmd.args([
        "-std=c99",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Werror",
        "-I",
        include_dir.to_str().unwrap(),
        c_src.to_str().unwrap(),
        staticlib.to_str().unwrap(),
        "-o",
        exe.to_str().unwrap(),
    ]);
    if cfg!(target_os = "linux") {
        cmd.args(["-lpthread", "-ldl", "-lm"]);
    } else if cfg!(target_os = "macos") {
        cmd.args(["-lm"]);
    }

    let out = cmd.output().expect("invoke C99 compiler");
    assert!(
        out.status.success(),
        "C99 compile failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let run = Command::new(&exe).output().expect("execute C99 smoke binary");
    assert!(
        run.status.success(),
        "C99 smoke test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );

    let _ = fs::remove_dir_all(&tmp_dir);
}
