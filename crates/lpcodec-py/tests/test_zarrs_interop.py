"""Bidirectional Zarr v3 interoperability tests between Rust `zarrs` and Python `zarr`."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import zarr
from zarr.storage import LocalStore

from lpcodec import LpcodecCodec, Tolerance
from lpcodec._types import lpcodec_dtype_to_numpy

REPO_ROOT = Path(__file__).resolve().parents[3]


def _run_zarrs_interop(cmd: str, store_dir: Path, expected_dir: Path) -> None:
    res = subprocess.run(
        [
            "cargo",
            "run",
            "--quiet",
            "--manifest-path",
            str(REPO_ROOT / "Cargo.toml"),
            "-p",
            "lpcodec-zarrs",
            "--example",
            "zarrs_interop",
            "--",
            cmd,
            str(store_dir),
            str(expected_dir),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"zarrs_interop {cmd} failed:\nSTDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}"


def test_rust_zarrs_write_python_zarr_read(tmp_path: Path) -> None:
    """Rust `lpcodec-zarrs` writes a Zarr v3 store -> Python `zarr` reads full & partial arrays."""
    store_dir = tmp_path / "rust_written_store"
    expected_dir = tmp_path / "rust_expected"
    _run_zarrs_interop("write", store_dir, expected_dir)

    manifest = json.loads((expected_dir / "manifest.json").read_text())
    assert len(manifest) >= 17  # 11 dtypes + 1 partial cube + 5 tolerance modes

    store = LocalStore(store_dir)
    for spec in manifest:
        path = spec["path"].lstrip("/")
        arr = zarr.open_array(store=store, path=path, mode="r")
        got = arr[:]

        le_dt = lpcodec_dtype_to_numpy(spec["dtype"], little_endian=True)
        expected = np.frombuffer(
            (expected_dir / spec["raw_file"]).read_bytes(), dtype=le_dt
        ).reshape(tuple(spec["shape"]))

        assert got.shape == expected.shape, f"shape mismatch for {path}"
        if spec.get("abs_tol") is None and spec.get("rel_tol") is None:
            assert got.astype(le_dt, copy=False).tobytes() == expected.tobytes(), (
                f"bit-exact mismatch reading Rust zarrs array {path}"
            )
        else:
            assert np.array_equal(np.isnan(got), np.isnan(expected)), f"NaN mismatch for {path}"
            finite = np.isfinite(expected)
            err = np.abs(got[finite].astype(np.float64) - expected[finite].astype(np.float64))
            if spec.get("abs_tol") is not None:
                assert np.all(err <= spec["abs_tol"] + 1e-6), f"abs tol exceeded for {path}"
            if spec.get("rel_tol") is not None:
                lim = spec["rel_tol"] * np.abs(expected[finite].astype(np.float64))
                assert np.all(err <= lim + 1e-6), f"rel tol exceeded for {path}"

        if spec.get("subset_starts") is not None and spec.get("subset_ends") is not None:
            slices = tuple(
                slice(s, e) for s, e in zip(spec["subset_starts"], spec["subset_ends"], strict=True)
            )
            got_sub = arr[slices]
            assert np.array_equal(got_sub, expected[slices]), f"partial decode mismatch for {path}"


def test_python_zarr_write_rust_zarrs_read(tmp_path: Path) -> None:
    """Python `zarr` writes a Zarr v3 store -> Rust `lpcodec-zarrs` opens & verifies full & partial."""
    store_dir = tmp_path / "py_written_store"
    expected_dir = tmp_path / "py_expected"
    expected_dir.mkdir(parents=True, exist_ok=True)
    store = LocalStore(store_dir)

    specs: list[dict[str, object]] = []

    # 1. All 11 Zarr-Python-native dtypes (lossless).
    dtype_cases = [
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
    for name, fv in dtype_cases:
        path = f"py_dt_{name}"
        arr = zarr.create_array(
            store=store,
            name=path,
            shape=(12, 16),
            chunks=(12, 16),
            dtype=name,
            fill_value=fv,
            serializer=LpcodecCodec(effort="default"),
            compressors=None,
        )
        n = 12 * 16
        if name == "float16":
            raw_u16 = np.array([0x7E00 if i % 13 == 0 else (0x3C00 + (i % 64)) for i in range(n)], dtype="<u2")
            data = raw_u16.view(np.float16).reshape(12, 16).copy()
        elif name in ("float32", "float64"):
            data = (250.0 + np.arange(n, dtype=name) * 0.125).reshape(12, 16)
            data.ravel()[::13] = np.nan
        else:
            data = ((np.arange(n, dtype=np.int64) * 5 + 3) % 100).astype(name).reshape(12, 16)
            data.ravel()[::13] = fv
        arr[:] = data
        le_dt = lpcodec_dtype_to_numpy(name, little_endian=True)
        raw_file = f"{path}.bin"
        (expected_dir / raw_file).write_bytes(data.astype(le_dt, copy=False).tobytes())
        specs.append(
            {
                "path": f"/{path}",
                "dtype": name,
                "shape": [12, 16],
                "raw_file": raw_file,
            }
        )

    # 2. Multi-subchunk 3D cube with explicit subchunk_shape + dim_order + subset check in Rust.
    cube_arr = zarr.create_array(
        store=store,
        name="py_cube_partial",
        shape=(32, 64, 64),
        chunks=(32, 64, 64),
        dtype="int16",
        fill_value=np.int16(-9999),
        serializer=LpcodecCodec(
            effort="fast",
            subchunk_target_elems=4096,
            subchunk_shape=(8, 16, 16),
            dim_order=(2, 1, 0),
        ),
        compressors=None,
    )
    z = np.arange(32, dtype=np.int32)[:, None, None]
    y = np.arange(64, dtype=np.int32)[None, :, None]
    x = np.arange(64, dtype=np.int32)[None, None, :]
    vol = (z * 30 + y * 7 + x * 2).astype(np.int16)
    vol[:, :4, :4] = -9999
    cube_arr[:] = vol
    (expected_dir / "py_cube_partial.bin").write_bytes(vol.astype("<i2", copy=False).tobytes())
    sub = vol[10:12, 20:24, 36:40]
    (expected_dir / "py_cube_partial_sub.bin").write_bytes(
        np.ascontiguousarray(sub, dtype="<i2").tobytes()
    )
    specs.append(
        {
            "path": "/py_cube_partial",
            "dtype": "int16",
            "shape": [32, 64, 64],
            "raw_file": "py_cube_partial.bin",
            "subset_starts": [10, 20, 36],
            "subset_ends": [12, 24, 40],
            "subset_raw_file": "py_cube_partial_sub.bin",
        }
    )

    # 3. Tolerance modes written by Python -> verified by Rust `zarrs`.
    tol_cases = [
        ("py_tol_abs", Tolerance.absolute(0.005), 0.005, None),
        ("py_tol_cf", Tolerance.from_cf_physical_error(0.005, 1.0), 0.005, None),
        ("py_tol_so", Tolerance.from_scale_offset_error(0.005, 1.0), 0.005, None),
        ("py_tol_sigma", Tolerance.from_noise_sigma(0.01, 0.5), 0.005, None),
        ("py_tol_db", Tolerance.relative_db(0.5), None, 10.0 ** (0.5 / 10.0) - 1.0),
    ]
    for name, tol, abs_tol, rel_tol in tol_cases:
        arr = zarr.create_array(
            store=store,
            name=name,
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
        raw_file = f"{name}.bin"
        (expected_dir / raw_file).write_bytes(data.astype("<f4", copy=False).tobytes())
        specs.append(
            {
                "path": f"/{name}",
                "dtype": "float32",
                "shape": [16, 32],
                "raw_file": raw_file,
                "abs_tol": abs_tol,
                "rel_tol": rel_tol,
            }
        )

    (expected_dir / "manifest.json").write_text(json.dumps(specs, indent=2))
    _run_zarrs_interop("verify", store_dir, expected_dir)
