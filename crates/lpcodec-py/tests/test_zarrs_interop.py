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

        if spec["dtype"] == "complex64":
            le_dt = np.dtype("<c8")
        elif spec["dtype"] == "complex128":
            le_dt = np.dtype("<c16")
        else:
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
            assert (
                got_sub.astype(le_dt, copy=False).tobytes()
                == np.ascontiguousarray(expected[slices], dtype=le_dt).tobytes()
            ), f"partial decode mismatch for {path}"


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


def test_python_complex_and_step_over_sigma_alias_to_rust_zarrs(tmp_path: Path) -> None:
    """Verify Python `complex64`/`complex128` + `step_over_sigma` JSON alias -> Rust `lpcodec-zarrs`."""
    store_dir = tmp_path / "py_cplx_store"
    expected_dir = tmp_path / "py_cplx_expected"
    expected_dir.mkdir(parents=True, exist_ok=True)
    store = LocalStore(store_dir)
    specs: list[dict[str, object]] = []

    for cname, le_str in [("complex64", "<c8"), ("complex128", "<c16")]:
        arr_z = zarr.create_array(
            store=store,
            name=f"py_{cname}",
            shape=(12, 20),
            chunks=(12, 20),
            dtype=cname,
            fill_value=np.asarray(complex(np.nan, np.nan), dtype=cname).item(),
            serializer=LpcodecCodec(subchunk_shape=(6, 10), dim_order=(1, 0)),
            compressors=None,
        )
        t = np.arange(12 * 20, dtype=np.float64).reshape(12, 20) * 0.1
        cplx = (np.cos(t) + 1j * np.sin(t)).astype(cname)
        cplx[0, :3] = complex(np.nan, np.nan)
        arr_z[:] = cplx
        # Verify Python partial slice (box + strided coordinate path) too!
        assert np.array_equal(arr_z[2:10, 4:16], cplx[2:10, 4:16], equal_nan=True)
        assert np.array_equal(arr_z[::3, ::4], cplx[::3, ::4], equal_nan=True)

        raw_file = f"py_{cname}.bin"
        (expected_dir / raw_file).write_bytes(cplx.astype(le_str, copy=False).tobytes())
        sub = np.ascontiguousarray(cplx[2:10, 4:16], dtype=le_str)
        sub_file = f"py_{cname}_sub.bin"
        (expected_dir / sub_file).write_bytes(sub.tobytes())
        specs.append(
            {
                "path": f"/py_{cname}",
                "dtype": cname,
                "shape": [12, 20],
                "raw_file": raw_file,
                "subset_starts": [2, 4],
                "subset_ends": [10, 16],
                "subset_raw_file": sub_file,
            }
        )

    # Also rewrite `zarr.json` of a noise_sigma array to use `"step_over_sigma"` alias (as emitted by JS callers)
    sig_arr = zarr.create_array(
        store=store,
        name="py_sigma_alias",
        shape=(16, 16),
        chunks=(16, 16),
        dtype="float32",
        fill_value=np.float32("nan"),
        serializer=LpcodecCodec(tolerance=Tolerance.from_noise_sigma(0.02, step_over_sigma=1.0)),
        compressors=None,
    )
    f_data = (300.0 + np.arange(256, dtype=np.float32) * 0.05).reshape(16, 16)
    sig_arr[:] = f_data
    zjson_path = store_dir / "py_sigma_alias" / "zarr.json"
    meta = json.loads(zjson_path.read_text())
    for c in meta["codecs"]:
        if c["name"] == "lpcodec":
            tol_d = c["configuration"]["tolerance"]
            tol_d["step_over_sigma"] = tol_d.pop("factor")
    zjson_path.write_text(json.dumps(meta, indent=2))
    # Reopen in Python AND verify in Rust `lpcodec-zarrs`!
    reopened_py = zarr.open_array(store=store, path="py_sigma_alias", mode="r")[:]
    assert np.max(np.abs(reopened_py - f_data)) <= 0.01 + 1e-6

    (expected_dir / "py_sigma_alias.bin").write_bytes(f_data.astype("<f4", copy=False).tobytes())
    specs.append(
        {
            "path": "/py_sigma_alias",
            "dtype": "float32",
            "shape": [16, 16],
            "raw_file": "py_sigma_alias.bin",
            "abs_tol": 0.01,
        }
    )
    (expected_dir / "manifest.json").write_text(json.dumps(specs, indent=2))
    _run_zarrs_interop("verify", store_dir, expected_dir)


def test_cli_and_python_cross_implementation_files(tmp_path: Path) -> None:
    """Verify CLI `lpcodec` binary <-> Python `lpcodec` file & partial-box interoperability."""
    import lpcodec

    data = (100.0 + np.arange(8 * 16 * 16, dtype=np.float32).reshape(8, 16, 16) * 0.125)
    data[1, :4, :4] = np.nan
    sigma = np.where(np.isnan(data), np.nan, 0.04)
    lpc_from_py = tmp_path / "from_py.lpc"
    out_box_npy = tmp_path / "box_from_cli.npy"
    lpc_from_py.write_bytes(
        lpcodec.encode(
            data,
            nodata=np.nan,
            noise_sigma_map=sigma,
            step_over_sigma=1.0,
            subchunk_shape=(4, 8, 8),
        )
    )

    res = subprocess.run(
        [
            "cargo",
            "run",
            "--quiet",
            "--manifest-path",
            str(REPO_ROOT / "Cargo.toml"),
            "-p",
            "lpcodec-cli",
            "--",
            "decode",
            str(lpc_from_py),
            "-o",
            str(out_box_npy),
            "--box",
            "0:4,4:12,4:12",
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"CLI decode --box failed:\n{res.stderr}"
    got_box = np.load(out_box_npy)
    exp_box = data[0:4, 4:12, 4:12]
    assert np.array_equal(np.isnan(got_box), np.isnan(exp_box))
    fin = np.isfinite(exp_box)
    assert np.max(np.abs(got_box[fin] - exp_box[fin])) <= 0.02 + 1e-6
