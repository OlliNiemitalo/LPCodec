"""Core Python binding tests: all 12 dtypes, ND shapes, tolerances, nodata, and partial decode."""

from __future__ import annotations

import ml_dtypes
import numpy as np
import pytest

import lpcodec
from lpcodec import (
    MAGIC,
    Tolerance,
    TruncatedInputError,
    decode,
    decode_one_subchunk,
    encode,
    encode_with_stats,
    gather_partial_decode,
    parse_chunk_directory,
    parse_chunk_directory_prefix,
    plan_partial_decode,
)


def _sample_array_for_dtype(dtype_name: str, shape: tuple[int, ...] = (12, 16)) -> tuple[np.ndarray, object]:
    n = int(np.prod(shape))
    if dtype_name == "bfloat16":
        dt = np.dtype(ml_dtypes.bfloat16)
        raw_u16 = np.array(
            [0x7FC0 if i % 11 == 0 else (0x3F80 + (i % 64)) for i in range(n)],
            dtype="<u2",
        )
        return raw_u16.view(dt).reshape(shape).copy(), "nan"
    if dtype_name == "float16":
        raw_u16 = np.array(
            [0x7E00 if i % 11 == 0 else (0x3C00 + (i % 64)) for i in range(n)],
            dtype="<u2",
        )
        return raw_u16.view(np.float16).reshape(shape).copy(), np.float16("nan")
    if dtype_name == "float32":
        arr = (250.0 + np.arange(n, dtype=np.float32) * 0.125).reshape(shape)
        arr.ravel()[::11] = np.nan
        return arr, np.float32("nan")
    if dtype_name == "float64":
        arr = (-0.5 + np.arange(n, dtype=np.float64) * 1e-4).reshape(shape)
        arr.ravel()[::11] = np.nan
        return arr, np.float64("nan")
    dt = np.dtype(dtype_name)
    info = np.iinfo(dt)
    nodata = info.min if info.min < 0 else info.max
    arr = ((np.arange(n, dtype=np.int64) * 7 + 3) % 100).astype(dt).reshape(shape)
    arr.ravel()[::13] = nodata
    return arr, nodata


@pytest.mark.parametrize("dtype_name", lpcodec.SUPPORTED_DTYPES)
def test_all_12_dtypes_bit_exact_roundtrip(dtype_name: str) -> None:
    assert MAGIC == b"LPCodec1"
    arr, nodata = _sample_array_for_dtype(dtype_name)
    encoded, stats = encode_with_stats(arr, nodata=nodata)
    assert encoded.startswith(MAGIC)
    assert stats.num_subchunks >= 1
    got = decode(encoded)
    assert got.dtype == arr.dtype
    assert got.shape == arr.shape
    assert got.tobytes() == arr.tobytes()


@pytest.mark.parametrize("shape", [(), (0,), (0, 5), (7,), (8, 12), (4, 6, 8), (2, 3, 4, 5)])
def test_shapes_0d_to_4d_and_empty(shape: tuple[int, ...]) -> None:
    n = int(np.prod(shape)) if shape else 1
    arr = np.arange(n, dtype=np.int16).reshape(shape)
    encoded = encode(arr)
    got = decode(encoded)
    assert got.shape == shape
    assert got.dtype == arr.dtype
    assert np.array_equal(got, arr)


def test_non_contiguous_and_big_endian_inputs() -> None:
    base = np.arange(24 * 18, dtype=">i2").reshape(24, 18)
    sliced = base[::2, ::-2]  # non-contiguous, negative stride, big-endian
    assert not sliced.flags.c_contiguous
    encoded = encode(sliced)
    got = decode(encoded)
    assert got.shape == sliced.shape
    assert np.array_equal(got, sliced)


def test_all_tolerance_modes_respect_bounds_and_preserve_nan() -> None:
    arr = (280.0 + np.arange(16 * 32, dtype=np.float32) * 0.037).reshape(16, 32)
    arr.ravel()[::11] = np.nan
    arr[0, 1] = np.inf
    arr[0, 2] = -np.inf

    cases = [
        (Tolerance.absolute(0.005), 0.005, None),
        (Tolerance.from_noise_sigma(0.01, 0.5), 0.005, None),
        (Tolerance.relative_keepbits(10), None, 1.0 / ((1 << 11) + 1)),
        (Tolerance.relative_max_error(1e-3), None, 1e-3),
        (Tolerance.relative_db(0.5), None, 10.0 ** (0.5 / 10.0) - 1.0),
    ]
    for tol, abs_lim, rel_lim in cases:
        enc = encode(arr, effort="fast", tolerance=tol, nodata="nan")
        got = decode(enc)
        assert got.shape == arr.shape
        assert got.dtype == arr.dtype
        assert np.array_equal(np.isnan(got), np.isnan(arr))
        assert np.array_equal(np.isposinf(got), np.isposinf(arr))
        assert np.array_equal(np.isneginf(got), np.isneginf(arr))
        finite = np.isfinite(arr)
        err = np.abs(got[finite].astype(np.float64) - arr[finite].astype(np.float64))
        if abs_lim is not None:
            assert np.all(err <= abs_lim + 1e-6)
        if rel_lim is not None:
            assert np.all(err <= rel_lim * np.abs(arr[finite].astype(np.float64)) + 1e-6)


def test_integer_absolute_tolerance_and_zero_exact() -> None:
    arr = (np.arange(16 * 32, dtype=np.int16) * 13 - 2000).reshape(16, 32)
    arr[3, 4] = 0
    arr[5, 6] = -9999
    enc = encode(arr, tolerance=Tolerance.absolute(10.0), nodata=-9999)
    got = decode(enc)
    assert got[3, 4] == 0
    assert got[5, 6] == -9999
    valid = arr != -9999
    assert np.all(np.abs(got[valid].astype(np.int64) - arr[valid].astype(np.int64)) <= 10)


def test_low_level_directory_and_partial_decode_api() -> None:
    vol = (np.arange(32 * 64 * 64, dtype=np.int16) % 4096).reshape(32, 64, 64)
    enc = encode(vol, effort="fast", subchunk_shape=(8, 16, 16))
    directory = parse_chunk_directory(enc)
    assert directory.dtype == "int16"
    assert directory.shape == [32, 64, 64]
    assert directory.num_subchunks == 64

    # Prefix parsing detects truncation cleanly and agrees with full directory once header fits.
    with pytest.raises(TruncatedInputError):
        parse_chunk_directory_prefix(enc[:12])
    dir_prefix = parse_chunk_directory_prefix(enc[: directory.data_offset])
    assert dir_prefix.sc_lens == directory.sc_lens
    assert dir_prefix.data_offset == directory.data_offset

    # Request 4 points from a single sub-chunk.
    coords = np.array([[10, 20, 36], [10, 21, 37], [11, 22, 38], [11, 23, 39]], dtype=np.uint64)
    plan = plan_partial_decode(dir_prefix, coords)
    assert len(plan.tile_ids) == 1
    fetched = [
        enc[off : off + length] if length is not None else enc[off:]
        for off, length in plan.tile_byte_ranges
    ]
    got = gather_partial_decode(dir_prefix, plan, fetched)
    expected = np.array([vol[tuple(c)] for c in coords], dtype=np.int16)
    assert np.array_equal(got, expected)

    # Decode single sub-chunk standalone.
    tile_arr = decode_one_subchunk(fetched[0], (8, 16, 16), dir_prefix)
    assert tile_arr.shape == (8, 16, 16)
    assert np.array_equal(tile_arr, vol[8:16, 16:32, 32:48])


def test_corrupt_input_and_max_elements_errors() -> None:
    arr = np.arange(64, dtype=np.int16)
    enc = encode(arr)
    with pytest.raises(ValueError):
        decode(enc, max_elements=10)
    with pytest.raises(ValueError):
        decode(b"not_lpcodec")
    with pytest.raises(ValueError):
        decode(enc[:-1])
    with pytest.raises(ValueError):
        decode(enc + b"\x00")


def test_python_dither_signed_zero_exact_value_and_inf() -> None:
    from lpcodec import Dither, derive_chunk_key

    # 1. Subtractive dithering eliminates ramp terracing and obeys exact bound + deterministic seed.
    y, x = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
    ramp = (1.0 + 0.0002 * x + 0.00013 * y).astype(np.float32)
    k0 = derive_chunk_key(999, [0, 0])
    k1 = derive_chunk_key(999, [0, 1])
    assert k0 != k1

    enc_u = encode(ramp, tolerance=Tolerance.absolute(0.005), dither=False)
    enc_d1 = encode(ramp, tolerance=Tolerance.absolute(0.005), dither=Dither.seeded(k0))
    enc_d2 = encode(ramp, tolerance=Tolerance.absolute(0.005), dither=Dither.seeded(k0))
    assert enc_d1 == enc_d2
    got_u = decode(enc_u)
    got_d = decode(enc_d1)
    assert np.max(np.abs(got_d - ramp)) <= 0.005 * (1.0 + 1e-6)
    assert np.mean(np.diff(got_u, axis=1) == 0) > 0.75
    assert np.mean(np.diff(got_d, axis=1) == 0) < 0.02

    # 2. Signed zero preservation vs canonicalization + ±Inf + exact_value.
    arr = np.array(
        [[0.0, -0.0, np.inf, -np.inf], [np.nan, -999.0, 1.25, -2.5]],
        dtype=np.float32,
    )
    got_ll_uz = decode(encode(arr, nodata="nan", preserve_signed_zero=False))
    assert np.copysign(1.0, got_ll_uz[0, 1]) == 1.0  # -0.0 -> +0.0
    assert np.isposinf(got_ll_uz[0, 2]) and np.isneginf(got_ll_uz[0, 3])
    assert np.isnan(got_ll_uz[1, 0])

    got_abs = decode(
        encode(
            arr,
            nodata="nan",
            tolerance=Tolerance.absolute(0.05),
            dither=Dither.seeded(12345),
            preserve_signed_zero=False,
            exact_value=-999.0,
        )
    )
    assert np.copysign(1.0, got_abs[0, 1]) == 1.0
    assert np.isposinf(got_abs[0, 2]) and np.isneginf(got_abs[0, 3])
    assert np.isnan(got_abs[1, 0])
    assert got_abs[1, 1] == np.float32(-999.0)


def test_box_partial_decode_and_memoryview_encode() -> None:
    from lpcodec import (
        gather_box_partial_decode,
        gather_partial_decode,
        parse_chunk_directory_prefix,
        plan_box_partial_decode,
        plan_partial_decode,
    )

    # 1. 0D scalar, non-contiguous view, and bfloat16 zero-`tobytes()` memoryview encode.
    s0 = np.array(12345, dtype=np.int32)
    assert np.array_equal(decode(encode(s0)), s0)

    strided = np.arange(300, dtype=np.int16).reshape(15, 20)[:, ::2]
    assert not strided.flags.c_contiguous
    assert np.array_equal(decode(encode(strided)), strided)

    bf16 = pytest.importorskip("ml_dtypes").bfloat16
    bf_arr = np.array([[1.0, -2.5, 0.0], [3.25, -0.0, 64.0]], dtype=bf16)
    got_bf = decode(encode(bf_arr))
    assert got_bf.dtype == bf_arr.dtype
    assert np.array_equal(got_bf.view(np.uint16), bf_arr.view(np.uint16))

    # 2. Box partial decode + threaded partial decode across multi-subchunk 3D array.
    vol = (np.arange(17 * 29 * 31, dtype=np.int32).reshape(17, 29, 31) * 7 - 5000)
    enc = encode(vol, subchunk_shape=(6, 10, 11))
    directory = parse_chunk_directory_prefix(enc[:4096], max_elements=vol.size)

    bplan = plan_box_partial_decode(directory, [4, 8, 9], [9, 15, 17])
    assert bplan.num_elems == 9 * 15 * 17
    assert bplan.box_start == [4, 8, 9]
    assert bplan.box_shape == [9, 15, 17]
    tiles = [
        enc[off:] if length is None else enc[off : off + length]
        for off, length in bplan.tile_byte_ranges
    ]
    for nth in (0, 1, 2):
        got_box = gather_box_partial_decode(directory, bplan, tiles, num_threads=nth)
        assert got_box.flags.writeable
        assert np.array_equal(got_box, vol[4:13, 8:23, 9:26])

    coords = np.array([[0, 0, 0], [4, 8, 9], [16, 28, 30]], dtype=np.uint64)
    cplan = plan_partial_decode(directory, coords)
    ctiles = [
        enc[off:] if length is None else enc[off : off + length]
        for off, length in cplan.tile_byte_ranges
    ]
    got_pts = gather_partial_decode(directory, cplan, ctiles, num_threads=2)
    assert got_pts.flags.writeable
    assert np.array_equal(got_pts, np.array([vol[0, 0, 0], vol[4, 8, 9], vol[16, 28, 30]]))


def test_package_version_and_py_typed_marker() -> None:
    from pathlib import Path

    assert isinstance(lpcodec.__version__, str) and lpcodec.__version__ == "0.1.0"
    pkg_dir = Path(lpcodec.__file__).resolve().parent
    assert (pkg_dir / "py.typed").is_file()



