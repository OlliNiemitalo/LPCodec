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
