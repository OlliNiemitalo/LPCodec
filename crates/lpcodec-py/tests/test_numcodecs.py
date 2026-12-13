"""`numcodecs` and Zarr v2 integration tests for `LPCodec`."""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import ml_dtypes
import numcodecs
import numpy as np
import pytest
import zarr
from zarr.storage import LocalStore

from lpcodec import LPCODEC_V3_NAME, LPCodec, Tolerance


def test_numcodecs_direct_ndarray_and_out_buffer() -> None:
    codec = LPCodec(effort="fast", nodata=-9999)
    cfg = codec.get_config()
    assert cfg["id"] == LPCODEC_V3_NAME
    rebuilt = numcodecs.get_codec(cfg)
    assert rebuilt == codec

    arr = (np.arange(12 * 16, dtype=np.int16) * 5 - 200).reshape(12, 16)
    arr[0, 0] = -9999
    enc = codec.encode(arr)
    dec = codec.decode(enc)
    assert isinstance(dec, np.ndarray)
    assert dec.shape == arr.shape
    assert dec.dtype == arr.dtype
    assert np.array_equal(dec, arr)

    # Decode into pre-allocated `out` buffer.
    out = np.empty_like(arr)
    ret = codec.decode(enc, out=out)
    assert ret is out
    assert np.array_equal(out, arr)


def test_numcodecs_bfloat16_and_raw_bytes() -> None:
    codec = LPCodec(effort="fast", nodata="nan")
    raw_u16 = np.array([0x7FC0 if i % 9 == 0 else (0x3F80 + (i % 64)) for i in range(64)], dtype="<u2")
    bf = raw_u16.view(ml_dtypes.bfloat16).reshape(8, 8).copy()
    enc = codec.encode(bf)
    dec = codec.decode(enc)
    assert dec.dtype == np.dtype(ml_dtypes.bfloat16)
    assert dec.tobytes() == bf.tobytes()

    # Raw bytes fallback encodes as 1D uint8.
    raw_codec = LPCodec(effort="fast")
    payload = bytes(range(128))
    dec_raw = raw_codec.decode(raw_codec.encode(payload))
    assert dec_raw.tobytes() == payload


def test_numcodecs_zarr_v2_roundtrip_and_entrypoint(tmp_path: Any) -> None:
    store_dir = tmp_path / "zarr_v2_store"
    store = LocalStore(store_dir)
    codec = LPCodec(effort="fast", tolerance=Tolerance.absolute(0.01), nodata="nan")
    arr = zarr.create_array(
        store=store,
        shape=(16, 32),
        chunks=(16, 32),
        dtype="float32",
        fill_value=np.float32("nan"),
        zarr_format=2,
        compressors=codec,
    )
    data = (280.0 + np.arange(16 * 32, dtype=np.float32) * 0.05).reshape(16, 32)
    data.ravel()[::13] = np.nan
    arr[:] = data

    # Open in a fresh Python interpreter without importing `lpcodec` to test numcodecs entrypoint.
    code = (
        "import zarr, numpy as np\n"
        f"a = zarr.open_array({str(store_dir)!r}, mode='r')\n"
        "got = a[:]\n"
        "assert got.shape == (16, 32)\n"
        "assert np.isnan(got.ravel()[0])\n"
        "assert abs(float(got.ravel()[1]) - 280.05) <= 0.01 + 1e-6\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"

    # Explicit num_threads round-trips and produces identical bytes to single-threaded encode.
    c1 = LPCodec(effort="default", subchunk_shape=(8, 8), num_threads=1)
    c4 = LPCodec(effort="default", subchunk_shape=(8, 8), num_threads=4)
    assert c4.get_config()["num_threads"] == 4
    assert numcodecs.get_codec(c4.get_config()) == c4
    sample = (np.arange(16 * 32, dtype=np.int16) * 7 - 300).reshape(16, 32)
    b1 = c1.encode(sample)
    b4 = c4.encode(sample)
    assert b1 == b4
    assert np.array_equal(c4.decode(b4), sample)


def test_numcodecs_reader_out_dtype_from_out_buffer_and_config() -> None:
    src = (np.linspace(-50.0, 50.0, 128, dtype=np.float64)).reshape(8, 16)
    src[2, 3] = np.nan
    codec = LPCodec(effort="fast", nodata="nan", subchunk_shape=(4, 8))
    enc = codec.encode(src)

    # Passing `out` of a narrower dtype (`float16`) converts per sub-chunk in Rust:
    out_f16 = np.empty(src.shape, dtype=np.float16)
    ret = codec.decode(enc, out=out_f16)
    assert ret is out_f16
    expected_f16 = src.astype(np.float16)
    assert np.isnan(out_f16[2, 3])
    assert np.array_equal(out_f16[~np.isnan(src)], expected_f16[~np.isnan(src)])

    # Raw flat `uint8` byte destination (`size == num_elems * 8`) still receives raw stored f64 bytes:
    raw_dst = np.empty(src.nbytes, dtype=np.uint8)
    codec.decode(enc, out=raw_dst)
    reinterpreted = raw_dst.view(np.float64).reshape(src.shape)
    assert np.isnan(reinterpreted[2, 3])
    assert np.array_equal(reinterpreted[~np.isnan(src)], src[~np.isnan(src)])

    # Reader-side `out_dtype` + `nodata_to_nan` works per decode call without polluting Zarr v2 `.zarray` config:
    c_i16 = LPCodec(effort="fast", nodata=-9999)
    assert "out_dtype" not in c_i16.get_config()
    i16 = np.array([[10, -9999, 25]], dtype=np.int16)
    dec = c_i16.decode(c_i16.encode(i16), out_dtype="float32", nodata_to_nan=True)
    assert dec.dtype == np.float32
    assert dec[0, 0] == 10.0 and np.isnan(dec[0, 1]) and dec[0, 2] == 25.0

