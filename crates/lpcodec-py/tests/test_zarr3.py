"""Zarr v3 integration tests: auto-discovery, metadata, all dtypes, tolerances, and partial decode."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterable
from typing import Any

import numpy as np
import pytest
import zarr
from zarr.abc.store import ByteRequest
from zarr.core.buffer import Buffer, BufferPrototype
from zarr.storage import LocalStore, MemoryStore

from lpcodec import LPCODEC_V3_NAME, LPCODEC_V3_URI, LpcodecCodec, Tolerance


class CountingStore(MemoryStore):
    """MemoryStore subclass tracking bytes read and range requests to verify sub-chunk partial I/O."""

    def __init__(
        self,
        store_dict: Any = None,
        *,
        read_only: bool = False,
        _counters: dict[str, int] | None = None,
    ) -> None:
        super().__init__(store_dict=store_dict, read_only=read_only)
        self._counters = (
            _counters
            if _counters is not None
            else {"bytes_read": 0, "range_requests": 0, "full_gets": 0}
        )

    def with_read_only(self, read_only: bool = False) -> CountingStore:
        return CountingStore(
            store_dict=self._store_dict,
            read_only=read_only,
            _counters=self._counters,
        )

    @property
    def bytes_read(self) -> int:
        return self._counters["bytes_read"]

    @property
    def range_requests(self) -> int:
        return self._counters["range_requests"]

    @property
    def full_gets(self) -> int:
        return self._counters["full_gets"]

    def reset_counters(self) -> None:
        self._counters["bytes_read"] = 0
        self._counters["range_requests"] = 0
        self._counters["full_gets"] = 0

    async def get(
        self,
        key: str,
        prototype: BufferPrototype,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        if byte_range is None:
            self._counters["full_gets"] += 1
        else:
            self._counters["range_requests"] += 1
        buf = await super().get(key, prototype, byte_range=byte_range)
        if buf is not None:
            self._counters["bytes_read"] += len(buf)
        return buf

    async def get_partial_values(
        self,
        prototype: BufferPrototype,
        key_ranges: Iterable[tuple[str, ByteRequest | None]],
    ) -> list[Buffer | None]:
        kr = list(key_ranges)
        self._counters["range_requests"] += len(kr)
        res = await super().get_partial_values(prototype, kr)
        for b in res:
            if b is not None:
                self._counters["bytes_read"] += len(b)
        return res


ZARR_V3_NATIVE_DTYPES = [
    ("int8", np.int8(-128)),
    ("uint8", np.uint8(255)),
    ("int16", np.int16(-9999)),
    ("uint16", np.uint16(65535)),
    ("int32", np.int32(-99999)),
    ("uint32", np.uint32(0)),
    ("int64", np.int64(-1)),
    ("uint64", np.uint64(0)),
    ("float16", np.float16("nan")),
    ("float32", np.float32("nan")),
    ("float64", np.float64("nan")),
]


@pytest.mark.parametrize("dtype_name,fill_value", ZARR_V3_NATIVE_DTYPES)
def test_zarr_v3_all_native_dtypes_roundtrip_and_reopen(
    tmp_path: Any, dtype_name: str, fill_value: Any
) -> None:
    assert LPCODEC_V3_NAME == "lpcodec"
    assert LPCODEC_V3_URI == "https://github.com/OlliNiemitalo/LPCodec#lpcodec-v1"
    store = LocalStore(tmp_path / f"store_{dtype_name}")
    codec = LpcodecCodec(effort="fast")
    arr = zarr.create_array(
        store=store,
        shape=(12, 16),
        chunks=(12, 16),
        dtype=dtype_name,
        fill_value=fill_value,
        serializer=codec,
        compressors=None,
    )
    meta_dict = json.loads((tmp_path / f"store_{dtype_name}" / "zarr.json").read_text())
    assert meta_dict["codecs"] == [
        {
            "name": LPCODEC_V3_NAME,
            "configuration": {
                "effort": "fast",
                "tolerance": {"mode": "lossless"},
                "nodata_mode": "fill_value",
                "subchunk_target_elems": 16384,
            },
        }
    ]

    n = 12 * 16
    if dtype_name == "float16":
        raw_u16 = np.array([0x7E00 if i % 13 == 0 else (0x3C00 + (i % 64)) for i in range(n)], dtype="<u2")
        data = raw_u16.view(np.float16).reshape(12, 16).copy()
    elif dtype_name in ("float32", "float64"):
        data = (250.0 + np.arange(n, dtype=dtype_name) * 0.125).reshape(12, 16)
        data.ravel()[::13] = np.nan
    else:
        data = ((np.arange(n, dtype=np.int64) * 5 + 3) % 100).astype(dtype_name).reshape(12, 16)
        data.ravel()[::13] = fill_value

    arr[:] = data

    reopened = zarr.open_array(store=store, mode="r")
    got = reopened[:]
    assert got.dtype == data.dtype
    assert got.tobytes() == data.tobytes()


def test_zarr_v3_entrypoint_autodiscovery_fresh_interpreter(tmp_path: Any) -> None:
    """Opening an LPCodec Zarr v3 array works in a fresh Python process without importing lpcodec."""
    store_dir = tmp_path / "entrypoint_store"
    store = LocalStore(store_dir)
    arr = zarr.create_array(
        store=store,
        shape=(8, 12),
        chunks=(8, 12),
        dtype="int16",
        fill_value=-9999,
        serializer=LpcodecCodec(effort="fast"),
        compressors=None,
    )
    data = np.arange(96, dtype=np.int16).reshape(8, 12)
    arr[:] = data

    code = (
        "import zarr, numpy as np\n"
        f"a = zarr.open_array({str(store_dir)!r}, mode='r')\n"
        "got = a[:]\n"
        "assert np.array_equal(got, np.arange(96, dtype=np.int16).reshape(8, 12))\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"


def test_zarr_v3_partial_decode_reads_only_intersecting_subchunks() -> None:
    store = CountingStore()
    codec = LpcodecCodec(
        effort="fast",
        subchunk_target_elems=4096,
        subchunk_shape=(8, 16, 16),  # 64 sub-chunks inside 32x64x64 chunk
    )
    arr = zarr.create_array(
        store=store,
        shape=(32, 64, 64),
        chunks=(32, 64, 64),
        dtype="int16",
        fill_value=-9999,
        serializer=codec,
        compressors=None,
    )

    z = np.arange(32, dtype=np.int32)[:, None, None]
    y = np.arange(64, dtype=np.int32)[None, :, None]
    x = np.arange(64, dtype=np.int32)[None, None, :]
    h = ((z * 131 + y * 37 + x * 17) ^ (z * y * 7)) & 31
    vol = (z * 40 + y * 10 + x * 3 + h).astype(np.int16)
    vol[:, :3, :3] = -9999
    arr[:] = vol

    total_chunk_bytes = len(store._store_dict["c/0/0/0"])
    assert total_chunk_bytes > 10_000

    reopened = zarr.open_array(store=store, mode="r")

    # 1. Tiny 2x4x4 subset inside ONE sub-chunk near the end of the chunk (beyond initial 16 KiB prefix).
    store.reset_counters()
    got_sub = reopened[26:28, 50:54, 52:56]
    assert np.array_equal(got_sub, vol[26:28, 50:54, 52:56])
    assert store.full_gets == 0, "expected partial decode, not full chunk get"
    assert store.bytes_read < total_chunk_bytes / 2, (
        f"partial decode read {store.bytes_read} / {total_chunk_bytes} bytes"
    )

    # 2. Integer index + positive stepped slice.
    store.reset_counters()
    got_stepped = reopened[10, 16:32:3, 32:48:2]
    assert np.array_equal(got_stepped, vol[10, 16:32:3, 32:48:2])
    assert store.full_gets == 0

    # 3. Single scalar element.
    store.reset_counters()
    got_scalar = reopened[15, 25, 35]
    assert got_scalar == vol[15, 25, 35]
    assert store.full_gets == 0

    # 4. Orthogonal indexing (`oindex`).
    store.reset_counters()
    got_oindex = reopened.oindex[[1, 9, 25], 2:5, [0, 33]]
    assert np.array_equal(got_oindex, vol[np.ix_([1, 9, 25], [2, 3, 4], [0, 33])])
    assert store.full_gets == 0

    # 5. Coordinate fancy indexing (`vindex`).
    store.reset_counters()
    rz, ry, rx = np.array([0, 10, 31]), np.array([1, 20, 63]), np.array([2, 36, 60])
    got_vindex = reopened.vindex[rz, ry, rx]
    assert np.array_equal(got_vindex, vol[rz, ry, rx])
    assert store.full_gets == 0

    # 6. Boolean mask indexing (`vindex`).
    mask = np.zeros((32, 64, 64), dtype=bool)
    mask[10, 20, 36] = True
    mask[30, 60, 62] = True
    store.reset_counters()
    got_mask = reopened.vindex[mask]
    assert np.array_equal(got_mask, vol[mask])
    assert store.full_gets == 0

    # 7. Empty slice.
    store.reset_counters()
    got_empty = reopened[5:5, 10:12, 0:4]
    assert got_empty.shape == (0, 2, 4)
    assert got_empty.dtype == np.int16


def test_zarr_v3_missing_chunk_returns_fill_value() -> None:
    store = CountingStore()
    arr = zarr.create_array(
        store=store,
        shape=(16, 16),
        chunks=(8, 8),
        dtype="int16",
        fill_value=-9999,
        serializer=LpcodecCodec(effort="fast"),
        compressors=None,
    )
    got = arr[2:6, 3:7]
    assert got.shape == (4, 4)
    assert np.all(got == -9999)


def test_zarr_v3_tolerance_modes_and_config_validation() -> None:
    # URI alias works in from_dict.
    c_uri = LpcodecCodec.from_dict({"name": LPCODEC_V3_URI})
    assert c_uri == LpcodecCodec()

    # Unknown fields are rejected (matching serde deny_unknown_fields in lpcodec-zarrs).
    with pytest.raises(ValueError, match="Unknown"):
        LpcodecCodec.from_dict(
            {"name": LPCODEC_V3_NAME, "configuration": {"bogus_key": 123}}
        )

    # Tolerance modes round-trip via Zarr v3 metadata.
    for tol in [
        Tolerance.absolute(0.005),
        Tolerance.from_cf_physical_error(0.05, 10.0),
        Tolerance.from_scale_offset_error(0.05, 0.1),
        Tolerance.from_noise_sigma(0.01, 0.5),
        Tolerance.relative_keepbits(10),
        Tolerance.relative_max_error(1e-3),
        Tolerance.relative_db(0.5),
    ]:
        store = MemoryStore()
        arr = zarr.create_array(
            store=store,
            shape=(16, 32),
            chunks=(16, 32),
            dtype="float32",
            fill_value=np.float32("nan"),
            serializer=LpcodecCodec(effort="fast", tolerance=tol, nodata_mode="nan_only"),
            compressors=None,
        )
        data = (280.0 + np.arange(16 * 32, dtype=np.float32) * 0.037).reshape(16, 32)
        data.ravel()[::11] = np.nan
        arr[:] = data

        reopened = zarr.open_array(store=store, mode="r")
        got = reopened[:]
        assert np.array_equal(np.isnan(got), np.isnan(data))

    # Dither, preserve_signed_zero=False, exact_special_bits, and ±Inf round-trip through Zarr v3 metadata.
    from lpcodec import Dither

    special_bits = int(np.float32(-999.0).view(np.uint32))
    codec_d = LpcodecCodec(
        effort="default",
        tolerance=Tolerance.absolute(0.02),
        nodata_mode="nan_only",
        dither=Dither.seeded([11, 22, 33, 44]),
        preserve_signed_zero=False,
        exact_special_bits=special_bits,
    )
    assert LpcodecCodec.from_dict(codec_d.to_dict()) == codec_d
    s_d = MemoryStore()
    arr_d = zarr.create_array(
        store=s_d,
        shape=(16, 16),
        chunks=(16, 16),
        dtype="float32",
        fill_value=np.float32("nan"),
        serializer=codec_d,
        compressors=None,
    )
    src = (np.arange(256, dtype=np.float32).reshape(16, 16) * 0.01) - 1.0
    src[0, 0] = -0.0
    src[0, 1] = np.inf
    src[0, 2] = -np.inf
    src[0, 3] = np.nan
    src[0, 4] = -999.0
    arr_d[:] = src
    got_z = zarr.open_array(store=s_d, mode="r")[:]
    assert np.copysign(1.0, got_z[0, 0]) == 1.0
    assert np.isposinf(got_z[0, 1]) and np.isneginf(got_z[0, 2]) and np.isnan(got_z[0, 3])
    assert got_z[0, 4] == np.float32(-999.0)


def test_zarr_v3_0d_scalar_and_multichunk_local_store(tmp_path: Any) -> None:
    # 0D scalar array round-trip.
    s0 = LocalStore(tmp_path / "scalar0d")
    a0 = zarr.create_array(
        store=s0,
        shape=(),
        chunks=(),
        dtype="int32",
        fill_value=-1,
        serializer=LpcodecCodec(effort="fast"),
        compressors=None,
    )
    a0[()] = 4242
    assert int(zarr.open_array(store=s0, mode="r")[()]) == 4242

    # Multi-chunk 2D array with cross-chunk partial slice and <16 KiB chunks on LocalStore.
    sm = LocalStore(tmp_path / "multichunk")
    am = zarr.create_array(
        store=sm,
        shape=(32, 48),
        chunks=(16, 24),
        dtype="int16",
        fill_value=-9999,
        serializer=LpcodecCodec(effort="fast", subchunk_shape=(8, 8)),
        compressors=None,
    )
    data = (np.arange(32 * 48, dtype=np.int16) * 3 - 500).reshape(32, 48)
    data[5:7, 10:14] = -9999
    am[:] = data
    reopened = zarr.open_array(store=sm, mode="r")
    assert np.array_equal(reopened[12:20, 20:30], data[12:20, 20:30])


def test_zarr_v3_scale_offset_and_fixedscaleoffset_pipelines() -> None:
    import zarr.codecs as zc

    # 1. Zarr extension `scale_offset` on integer range shift (`uint16` [1000, 1255]) + LpcodecCodec.
    s_u16 = MemoryStore()
    arr_u16 = zarr.create_array(
        store=s_u16,
        shape=(32, 32),
        chunks=(16, 16),
        dtype="uint16",
        fill_value=1000,
        filters=[zc.ScaleOffset(offset=1000, scale=1)],
        serializer=LpcodecCodec(effort="fast"),
        compressors=None,
    )
    u16_data = (1000 + (np.arange(32 * 32, dtype=np.uint16).reshape(32, 32) % 256))
    arr_u16[:] = u16_data
    got_u16 = zarr.open_array(store=s_u16, mode="r")[:]
    assert np.array_equal(got_u16, u16_data)

    # 2. `numcodecs.fixedscaleoffset` (`float32 -> int16`, `scale=100.0`) + LpcodecCodec
    #    with `Tolerance.from_scale_offset_error(0.05, scale=100.0)` (stored int16 max_error = 5).
    s_fso = MemoryStore()
    arr_fso = zarr.create_array(
        store=s_fso,
        shape=(32, 48),
        chunks=(16, 24),
        dtype="float32",
        fill_value=0.0,
        filters=[
            zc.numcodecs.FixedScaleOffset(offset=270.0, scale=100.0, dtype="f4", astype="i2")
        ],
        serializer=LpcodecCodec(
            effort="default",
            tolerance=Tolerance.from_scale_offset_error(0.05, scale=100.0),
        ),
        compressors=None,
    )
    sst = (275.0 + np.sin(np.linspace(0, 4, 32))[:, None] * 5.0 + np.cos(np.linspace(0, 4, 48))[None, :] * 3.0).astype(
        np.float32
    )
    arr_fso[:] = sst
    got_fso = zarr.open_array(store=s_fso, mode="r")[:]
    # Total physical error <= 0.005 (FixedScaleOffset 0.01 step) + 0.05 (LPCodec1 int_step) = 0.055.
    assert float(np.max(np.abs(got_fso - sst))) <= 0.055 + 1e-5

    # Runtime `num_threads` is excluded from Zarr v3 JSON metadata (preserving Rust `deny_unknown_fields`
    # compatibility) and concurrent multi-chunk writes/reads succeed without oversubscription.
    c_mt = LpcodecCodec(effort="default", subchunk_shape=(8, 8), num_threads=2)
    assert "num_threads" not in c_mt.to_dict()["configuration"]  # type: ignore[index]
    assert LpcodecCodec.from_dict(c_mt.to_dict()) == c_mt
    s_mt = MemoryStore()
    a_mt = zarr.create_array(
        store=s_mt,
        shape=(64, 64),
        chunks=(16, 16),
        dtype="int16",
        fill_value=-9999,
        serializer=LpcodecCodec(effort="default", subchunk_shape=(8, 8)),
        compressors=None,
    )
    grid_data = (np.arange(64 * 64, dtype=np.int16) * 3 - 1000).reshape(64, 64)
    a_mt[:] = grid_data
    assert np.array_equal(zarr.open_array(store=s_mt, mode="r")[:], grid_data)


def test_zarr_view_and_iter_zarr_subchunks_unsharded_and_sharded() -> None:
    import lpcodec

    # 1. Unsharded multi-chunk int16 Zarr array with missing chunks + nodata_to_nan -> float32:
    store_u = CountingStore()
    arr_u = zarr.create_array(
        store=store_u,
        shape=(32, 48),
        chunks=(16, 16),
        dtype="int16",
        fill_value=-9999,
        serializer=LpcodecCodec(effort="fast", subchunk_shape=(8, 8)),
        compressors=None,
    )
    src_i16 = (np.arange(32 * 48, dtype=np.int16) * 2 - 300).reshape(32, 48)
    src_i16[2, 3] = -9999
    # Write only the first 2 columns of chunks (`[:, :32]`), leaving `[:, 32:48]` uninitialized!
    arr_u[:, :32] = src_i16[:, :32]

    view_f32 = lpcodec.zarr_view(arr_u, out_dtype="float32", nodata_to_nan=True)
    assert view_f32.shape == (32, 48)
    assert view_f32.chunks == (16, 16)
    assert view_f32.dtype == np.float32

    got_slice = view_f32[1:20, 2:40]
    assert got_slice.shape == (19, 38)
    assert got_slice.dtype == np.float32
    assert np.isnan(got_slice[2 - 1, 3 - 2])
    assert np.all(np.isnan(got_slice[:, 30:]))  # uninitialized chunk filled with cast fill_value (NaN)
    valid_left = src_i16[1:20, 2:32] != -9999
    assert np.array_equal(
        got_slice[:, :30][valid_left], src_i16[1:20, 2:32][valid_left].astype(np.float32)
    )

    # Scalar & strided indexing + np.asarray(__array__) on zarr_view:
    assert float(view_f32[0, 0]) == float(src_i16[0, 0])
    assert np.isnan(view_f32[2, 3])
    strided = view_f32[0:16:3, 0:20:4]
    ref_full = np.asarray(view_f32)
    assert np.array_equal(strided, ref_full[0:16:3, 0:20:4], equal_nan=True)

    # Streaming shape-changing user reduction via `iter_zarr_subchunks` (e.g. row-sum / dot product
    # over initialized sub-chunks using `sc.slices` without materializing the full float32 window):
    win_u = (slice(0, 12), slice(0, 20))
    row_acc = np.zeros((12,), dtype=np.float64)
    for sc in lpcodec.iter_zarr_subchunks(
        arr_u, selection=win_u, out_dtype="float32", nodata_to_nan=True
    ):
        row_acc[sc.slices[0]] += np.nansum(sc.data, axis=1, dtype=np.float64)
    assert np.allclose(row_acc, np.nansum(ref_full[0:12, 0:20], axis=1, dtype=np.float64))

    # 2. Sharded (`ShardingCodec`) float64 Zarr array -> float16 / bfloat16_as_uint16 partial reads:
    store_s = CountingStore()
    arr_s = zarr.create_array(
        store=store_s,
        shape=(64, 64),
        shards=(32, 32),
        chunks=(16, 16),
        dtype="float64",
        fill_value=np.nan,
        serializer=LpcodecCodec(effort="fast", subchunk_shape=(4, 4)),
        compressors=None,
    )
    y = np.linspace(-10.0, 10.0, 64)[:, None]
    x = np.linspace(0.0, 20.0, 64)[None, :]
    f64_grid = (280.0 + 3.5 * np.sin(y) + 2.1 * np.cos(x)).astype(np.float64)
    f64_grid[5, 6] = np.nan
    arr_s[:32, :] = f64_grid[:32, :]  # leave bottom shards `[32:64, :]` unwritten

    shard_bytes = len(store_s._store_dict["c/0/0"])
    store_s.reset_counters()

    view_s_f16 = lpcodec.zarr_view(
        arr_s,
        out_dtype="float16",
        rounding=lpcodec.Rounding.stochastic(424242),
    )
    sub_f16 = view_s_f16[4:10, 5:11]
    assert sub_f16.shape == (6, 6) and sub_f16.dtype == np.float16
    assert np.isnan(sub_f16[1, 1])
    assert store_s.full_gets == 0, "sharded zarr_view must use byte-range reads, not full shard get"
    assert store_s.bytes_read < shard_bytes, (
        f"expected partial shard read < {shard_bytes} B, got {store_s.bytes_read} B"
    )

    # Missing bottom shard returns NaN in float16:
    missing_f16 = view_s_f16[40:44, 10:14]
    assert np.all(np.isnan(missing_f16))

    # `iter_zarr_subchunks` over a cross-chunk/cross-shard window matches `zarr_view` bit-for-bit via `sc.slices`!
    win_y, win_x = slice(12, 28), slice(20, 44)
    win_ref = view_s_f16[win_y, win_x]
    win_assembled = np.empty_like(win_ref)
    sc_seen = 0
    for sc in lpcodec.iter_zarr_subchunks(
        arr_s,
        selection=(win_y, win_x),
        out_dtype="float16",
        rounding=lpcodec.Rounding.stochastic(424242),
        batch_tiles=2,
        num_threads=2,
    ):
        assert sc.array_offset is not None and sc.chunk_coords is not None
        win_assembled[sc.slices] = sc.data
        sc_seen += 1
    assert sc_seen > 0
    assert np.array_equal(win_assembled.view(np.uint16), win_ref.view(np.uint16))

    # `bfloat16_as_uint16=True` on sharded Zarr view:
    view_bf16_u16 = lpcodec.zarr_view(arr_s, out_dtype="bfloat16", bfloat16_as_uint16=True)
    assert view_bf16_u16.dtype == np.uint16
    got_bf = view_bf16_u16[0:8, 0:8]
    assert got_bf.dtype == np.uint16 and got_bf.shape == (8, 8)


def test_zarr_v3_per_axis_absolute_nodata_nan_alias_and_write_zarr() -> None:
    import lpcodec
    from zarr.codecs.sharding import ShardingCodec

    # 1. Declarative `Tolerance.per_axis_absolute` + `nodata_mode="nan"` alias on unsharded Zarr v3:
    store = CountingStore()
    ch_errs = [0.002, 0.01, 0.05, 0.20]
    codec = LpcodecCodec(
        effort="fast",
        nodata_mode="nan",
        subchunk_shape=(8, 8, 1),
        tolerance=Tolerance.per_axis_absolute(2, ch_errs),
    )
    assert codec.nodata_mode == "nan_only"
    assert codec.to_dict()["configuration"]["tolerance"] == {
        "mode": "per_axis_absolute",
        "axis": 2,
        "max_errors": ch_errs,
    }
    z = zarr.create_array(
        store,
        shape=(32, 32, 4),
        chunks=(16, 16, 4),
        dtype="float32",
        fill_value=np.nan,
        serializer=codec,
        compressors=None,
    )
    rng = np.random.default_rng(101)
    data = rng.normal(0.0, 0.3, size=(32, 32, 4)).astype(np.float32)
    data[16:, 16:, :] = np.nan  # chunk (1, 1, 0) is 100% NaN!

    written1 = lpcodec.write_zarr(z, data, dataset_seed=123456789)
    assert written1 > 0
    assert "c/1/1/0" not in store._store_dict, "100% NaN chunk must be omitted from store"
    c00_bytes = store._store_dict["c/0/0/0"]
    # Re-writing with identical `dataset_seed` is byte-for-byte deterministic:
    written2 = lpcodec.write_zarr(z, data, dataset_seed=123456789)
    assert written2 == written1
    assert store._store_dict["c/0/0/0"] == c00_bytes

    reopened = zarr.open_array(store, mode="r")
    got = reopened[:]
    assert np.all(np.isnan(got[16:, 16:, :]))
    valid = ~np.isnan(data)
    for c, bound in enumerate(ch_errs):
        vc = valid[..., c]
        assert np.all(np.abs(got[..., c][vc] - data[..., c][vc]) <= bound + 1e-9)

    # Misaligned selection must raise ValueError:
    with pytest.raises(ValueError, match="aligned to chunk extent"):
        lpcodec.write_zarr(z, data[:10, :, :], selection=(slice(0, 10), slice(None), slice(None)))

    # 2. `write_zarr` on sharded (`ShardingCodec`) Zarr v3 array with broadcasted `(64, 32, 1)` `noise_sigma_map`
    #    and empty-shard / empty-inner-slot `0 B` elision (`index_location="end"` and `"start"`):
    s_data = np.full((64, 32, 4), np.nan, dtype=np.float32)
    s_data[:32, :, :] = data  # shard (1, 0, 0) is 100% NaN!
    sigma_spatial = np.where(np.arange(64)[:, None, None] < 16, 0.01, 0.12).astype(np.float32)
    sigma_spatial = np.broadcast_to(sigma_spatial, (64, 32, 1))

    for idx_loc in ("end", "start"):
        s_store = CountingStore()
        sh_codec = ShardingCodec(
            chunk_shape=(16, 16, 4),
            codecs=[LpcodecCodec(effort="fast", subchunk_shape=(8, 8, 4))],
            index_location=idx_loc,
        )
        sz = zarr.create_array(
            s_store,
            shape=(64, 32, 4),
            chunks=(32, 32, 4),
            dtype="float32",
            fill_value=np.nan,
            serializer=sh_codec,
            compressors=None,
        )
        sb = lpcodec.write_zarr(
            sz,
            s_data,
            noise_sigma_map=sigma_spatial,
            step_over_sigma=1.0,
            dataset_seed=999,
        )
        assert sb > 0
        assert "c/1/0/0" not in s_store._store_dict, "100% NaN shard must be omitted"
        assert "c/0/0/0" in s_store._store_dict
        s_reopened = zarr.open_array(s_store, mode="r")
        s_got = s_reopened[:]
        assert np.all(np.isnan(s_got[32:, :, :]))
        assert np.all(np.isnan(s_got[16:32, 16:32, :]))
        v0 = ~np.isnan(s_data)
        err = np.abs(s_got - s_data)
        bound_grid = np.broadcast_to(0.5 * sigma_spatial, s_data.shape)
        assert np.all(err[v0] <= bound_grid[v0] + 1e-9)

