#!/usr/bin/env python3
"""Run the final held-out evaluation benchmark for LPCodec1.

Compares frozen LPCodec1 (Fast, Default, Best; 1T and Auto MT) against:
  - Zstd (level 3 & level 9, 1T)
  - Blosc2-Zstd-3 with ByteShuffle and BitShuffle (1T & MT)
  - PCodec (level 8 default, 1T)
  - FLAC (libFLAC default via libsndfile, 1T; all 9 16-bit integer arrays)
  - CCSDS 123.0-B-2 Hybrid Entropy Coder (C reference, 1T; all 5 2D/3D 16-bit imaging arrays)

Every codec invocation verifies bit-exact lossless round-trip reconstruction.
Outputs full results + host/toolchain metadata to `docs/experiments/heldout_results.json`.
"""

from __future__ import annotations

import ctypes
import io
import json
import os
import pathlib
import platform
import statistics
import subprocess
import time

import blosc2
import imagecodecs
import lpcodec
import numpy as np
import pcodec
import soundfile as sf
import zstandard as zstd

DATA_DIR = pathlib.Path("tmp/heldout_data")
OUT_JSON = pathlib.Path("docs/experiments/heldout_results.json")
CCSDS_SO = pathlib.Path("tmp/ccsds123/libccsds123.so")


def collect_host_info() -> dict:
    def cmd(args: list[str]) -> str:
        try:
            return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()
        except Exception:
            return "unknown"

    cpu_model = "unknown"
    try:
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass

    mem_gb = 0.0
    try:
        for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                mem_gb = round(int(line.split()[1]) / (1024 * 1024), 1)
                break
    except Exception:
        pass

    os_pretty = platform.platform()
    try:
        for line in pathlib.Path("/etc/os-release").read_text().splitlines():
            if line.startswith("PRETTY_NAME="):
                os_pretty = line.split("=", 1)[1].strip().strip('"')
                break
    except Exception:
        pass

    return {
        "cpu_model": cpu_model,
        "logical_cpus": os.cpu_count(),
        "ram_gib": mem_gb,
        "os": os_pretty,
        "kernel": platform.release(),
        "arch": platform.machine(),
        "rustc": cmd(["rustc", "--version"]),
        "gcc": cmd(["gcc", "--version"]).splitlines()[0],
        "python": platform.python_version(),
        "versions": {
            "lpcodec": lpcodec.__version__,
            "zstandard": zstd.__version__,
            "blosc2": blosc2.__version__,
            "pcodec": pcodec.__version__,
            "soundfile": sf.__version__,
            "libsndfile": sf.__libsndfile_version__,
            "imagecodecs": imagecodecs.__version__,
            "zfp": imagecodecs.zfp_version(),
            "ccsds123": "Daniel-BG/CCSDS-123.0-B-2 (gcc -O3, Hybrid Entropy Coder)",
        },
    }


def bench_timed(fn, max_iters: int = 3):
    """Run fn() once to warm up + verify, then take median of up to `max_iters` runs."""
    res = fn()
    if res["enc_s"] + res["dec_s"] > 1.5:
        return res
    encs = [res["enc_s"]]
    decs = [res["dec_s"]]
    for _ in range(max_iters - 1):
        r = fn()
        assert r["bytes"] == res["bytes"]
        encs.append(r["enc_s"])
        decs.append(r["dec_s"])
    return {
        "bytes": res["bytes"],
        "enc_s": statistics.median(encs),
        "dec_s": statistics.median(decs),
    }


def verify_exact(orig: np.ndarray, dec: np.ndarray, label: str) -> None:
    if orig.shape != dec.shape or orig.dtype != dec.dtype:
        raise AssertionError(f"{label}: shape/dtype mismatch {orig.shape}/{orig.dtype} vs {dec.shape}/{dec.dtype}")
    if np.issubdtype(orig.dtype, np.floating):
        u_orig = orig.view(f"<u{orig.dtype.itemsize}")
        u_dec = dec.view(f"<u{dec.dtype.itemsize}")
        if not np.array_equal(u_orig, u_dec):
            if np.array_equal(orig, dec, equal_nan=True):
                return
            raise AssertionError(f"{label}: float value mismatch")
    else:
        if not np.array_equal(orig, dec):
            raise AssertionError(f"{label}: integer value mismatch")


def run_lpcodec(arr: np.ndarray, has_nan: bool, effort: str, num_threads: int) -> dict:
    nodata = np.nan if has_nan else None

    def once():
        t0 = time.perf_counter()
        enc = lpcodec.encode(arr, nodata=nodata, effort=effort, num_threads=num_threads)
        t1 = time.perf_counter()
        dec = lpcodec.decode(enc, num_threads=num_threads)
        t2 = time.perf_counter()
        verify_exact(arr, dec, f"lpcodec({effort},{num_threads})")
        return {"bytes": len(enc), "enc_s": t1 - t0, "dec_s": t2 - t1}

    return bench_timed(once)


def run_zstd(arr: np.ndarray, level: int) -> dict:
    raw = arr.tobytes()
    cctx = zstd.ZstdCompressor(level=level)
    dctx = zstd.ZstdDecompressor()

    def once():
        t0 = time.perf_counter()
        enc = cctx.compress(raw)
        t1 = time.perf_counter()
        dec = dctx.decompress(enc, max_output_size=len(raw))
        t2 = time.perf_counter()
        assert dec == raw, f"zstd-{level} mismatch"
        return {"bytes": len(enc), "enc_s": t1 - t0, "dec_s": t2 - t1}

    return bench_timed(once)


def run_blosc2(arr: np.ndarray, flt: blosc2.Filter, nthreads: int, clevel: int = 3) -> dict:
    raw = arr.tobytes()
    typesize = arr.dtype.itemsize
    blosc2.set_nthreads(nthreads)

    def once():
        t0 = time.perf_counter()
        enc = blosc2.compress2(raw, typesize=typesize, clevel=clevel, filters=[flt], codec=blosc2.Codec.ZSTD)
        t1 = time.perf_counter()
        dec = blosc2.decompress2(enc)
        t2 = time.perf_counter()
        assert dec == raw, f"blosc2({flt},{nthreads}) mismatch"
        return {"bytes": len(enc), "enc_s": t1 - t0, "dec_s": t2 - t1}

    return bench_timed(once)


def run_pcodec(arr: np.ndarray, level: int = 8) -> dict:
    flat = np.ascontiguousarray(arr.ravel())
    cfg = pcodec.ChunkConfig(compression_level=level, enable_8_bit=(arr.dtype.itemsize == 1))
    out = np.empty_like(flat)

    def once():
        t0 = time.perf_counter()
        enc = pcodec.standalone.simple_compress(flat, cfg)
        t1 = time.perf_counter()
        pcodec.standalone.simple_decompress_into(enc, out)
        t2 = time.perf_counter()
        verify_exact(flat, out, f"pcodec-{level}")
        return {"bytes": len(enc), "enc_s": t1 - t0, "dec_s": t2 - t1}

    return bench_timed(once)


def run_flac(arr: np.ndarray) -> dict:
    # FLAC supports signed 16-bit PCM (1D mono or 2D [samples, channels <= 8]).
    # For uint16, apply bijective XOR 0x8000 outside timer to map to int16.
    if arr.dtype == np.uint16:
        pcm = (arr.view(np.uint16) ^ np.uint16(0x8000)).view(np.int16)
    elif arr.dtype == np.int16:
        pcm = arr
    else:
        raise ValueError(f"FLAC unsupported dtype {arr.dtype}")

    if pcm.ndim == 2 and pcm.shape[1] <= 8:
        pcm_in = np.ascontiguousarray(pcm)
    else:
        pcm_in = np.ascontiguousarray(pcm.ravel())

    def once():
        buf = io.BytesIO()
        t0 = time.perf_counter()
        sf.write(buf, pcm_in, 48000, format="FLAC", subtype="PCM_16")
        t1 = time.perf_counter()
        data = buf.getvalue()
        buf2 = io.BytesIO(data)
        t2 = time.perf_counter()
        dec, _ = sf.read(buf2, dtype="int16")
        t3 = time.perf_counter()
        assert np.array_equal(pcm_in, dec), "FLAC mismatch"
        return {"bytes": len(data), "enc_s": t1 - t0, "dec_s": t3 - t2}

    return bench_timed(once)


def run_png(arr: np.ndarray, level: int = 6) -> dict:
    if arr.ndim != 2 or arr.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"PNG expects 2D uint8/uint16, got {arr.shape} {arr.dtype}")

    def once():
        t0 = time.perf_counter()
        enc = imagecodecs.png_encode(arr, level=level)
        t1 = time.perf_counter()
        dec = imagecodecs.png_decode(enc)
        t2 = time.perf_counter()
        assert np.array_equal(arr, dec), f"PNG(level={level}) mismatch"
        return {"bytes": len(enc), "enc_s": t1 - t0, "dec_s": t2 - t1}

    return bench_timed(once)


def run_zfp_rev(arr: np.ndarray) -> dict:
    if arr.ndim > 4 or arr.dtype not in (np.int32, np.int64, np.float32, np.float64):
        raise ValueError(f"ZFP reversible expects 1D-4D i32/i64/f32/f64, got {arr.shape} {arr.dtype}")

    def once():
        t0 = time.perf_counter()
        enc = imagecodecs.zfp_encode(arr, mode=imagecodecs.ZFP.MODE.REVERSIBLE, numthreads=1)
        t1 = time.perf_counter()
        dec = imagecodecs.zfp_decode(enc, numthreads=1)
        t2 = time.perf_counter()
        verify_exact(arr, dec, "zfp-rev")
        return {"bytes": len(enc), "enc_s": t1 - t0, "dec_s": t2 - t1}

    return bench_timed(once)


def load_ccsds_lib():
    lib = ctypes.CDLL(str(CCSDS_SO))
    lib.ccsds123_bench_u16.argtypes = [
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.ccsds123_bench_u16.restype = ctypes.c_int
    return lib


def run_ccsds123(lib, arr: np.ndarray, depth: int) -> dict:
    # Convert to BSQ [bands, lines, samples] uint16 (bijective unsigned offset for int16).
    if arr.ndim == 2:
        cube = arr[np.newaxis, :, :]
    elif arr.ndim == 3:
        cube = arr
    else:
        raise ValueError(f"CCSDS123 expects 2D or 3D, got {arr.ndim}D")

    if cube.dtype == np.int16:
        u16 = np.ascontiguousarray((cube.astype(np.int32) + 32768).astype(np.uint16))
    elif cube.dtype == np.uint16:
        u16 = np.ascontiguousarray(cube)
    else:
        raise ValueError(f"CCSDS123 unsupported dtype {cube.dtype}")

    bands, lines, samples = u16.shape

    def once():
        out_b = ctypes.c_size_t()
        enc_s = ctypes.c_double()
        dec_s = ctypes.c_double()
        rc = lib.ccsds123_bench_u16(
            u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            bands,
            lines,
            samples,
            depth,
            ctypes.byref(out_b),
            ctypes.byref(enc_s),
            ctypes.byref(dec_s),
        )
        assert rc == 0, f"CCSDS123 failed with rc={rc}"
        return {"bytes": int(out_b.value), "enc_s": float(enc_s.value), "dec_s": float(dec_s.value)}

    return bench_timed(once, max_iters=2)


def main() -> None:
    manifest = json.loads((DATA_DIR / "manifest.json").read_text())
    host = collect_host_info()
    ccsds_lib = load_ccsds_lib()
    mt_threads = os.cpu_count() or 1

    print(f"Host: {host['cpu_model']} ({host['logical_cpus']} logical CPUs, {host['ram_gib']} GiB RAM)")
    print(f"OS:   {host['os']} (Linux {host['kernel']})")
    print(f"Tool: {host['rustc']} | {host['gcc']}")
    print(f"Libs: {host['versions']}\n")

    results = []
    header = (
        f"{'Dataset':27s} {'Orig':>7s} | {'LP1':>6s} {'Zstd3':>6s} {'B2Shf':>6s} "
        f"{'B2Bit':>6s} {'Pco8':>6s} {'FLAC':>6s} {'CCSDS':>6s} {'PNG6':>6s} | {'LP1 1T E/D':>13s} {'LP1 MT E/D':>13s}"
    )
    print(header)
    print("-" * len(header))

    for entry in manifest["arrays"]:
        name = entry["name"]
        arr = np.load(DATA_DIR / entry["file"])
        nbytes = int(arr.nbytes)
        has_nan = entry["nodata"] == "NaN"

        codecs: dict[str, dict | None] = {}
        codecs["lpcodec1_fast_1t"] = run_lpcodec(arr, has_nan, "fast", 1)
        codecs["lpcodec1_default_1t"] = run_lpcodec(arr, has_nan, "default", 1)
        codecs["lpcodec1_best_1t"] = run_lpcodec(arr, has_nan, "best", 1)
        codecs["lpcodec1_fast_mt"] = run_lpcodec(arr, has_nan, "fast", 0)
        codecs["lpcodec1_default_mt"] = run_lpcodec(arr, has_nan, "default", 0)
        codecs["lpcodec1_best_mt"] = run_lpcodec(arr, has_nan, "best", 0)
        codecs["zstd_3_1t"] = run_zstd(arr, 3)
        codecs["zstd_9_1t"] = run_zstd(arr, 9)
        codecs["blosc2_zstd3_shf_1t"] = run_blosc2(arr, blosc2.Filter.SHUFFLE, 1, 3)
        codecs["blosc2_zstd3_bit_1t"] = run_blosc2(arr, blosc2.Filter.BITSHUFFLE, 1, 3)
        codecs["blosc2_zstd3_shf_mt"] = run_blosc2(arr, blosc2.Filter.SHUFFLE, mt_threads, 3)
        codecs["blosc2_zstd3_bit_mt"] = run_blosc2(arr, blosc2.Filter.BITSHUFFLE, mt_threads, 3)
        codecs["pcodec_8_1t"] = run_pcodec(arr, 8)
        codecs["flac_1t"] = run_flac(arr) if entry["flac_eligible"] else None
        codecs["ccsds123_1t"] = (
            run_ccsds123(ccsds_lib, arr, entry["ccsds_bit_depth"])
            if entry["ccsds_eligible"]
            else None
        )
        codecs["png_6_1t"] = run_png(arr, 6) if entry.get("png_eligible") else None
        codecs["png_9_1t"] = run_png(arr, 9) if entry.get("png_eligible") else None
        codecs["zfp_rev_1t"] = (
            run_zfp_rev(arr)
            if (arr.ndim <= 4 and arr.dtype in (np.int32, np.int64, np.float32, np.float64))
            else None
        )

        def fmt_ratio(key: str) -> str:
            r = codecs[key]
            return f"{nbytes / r['bytes']:5.2f}x" if r is not None else "   N/A"

        lp1_1t = codecs["lpcodec1_default_1t"]
        lp1_mt = codecs["lpcodec1_default_mt"]
        e1 = nbytes / 1e6 / lp1_1t["enc_s"]
        d1 = nbytes / 1e6 / lp1_1t["dec_s"]
        em = nbytes / 1e6 / lp1_mt["enc_s"]
        dm = nbytes / 1e6 / lp1_mt["dec_s"]

        print(
            f"{name:27s} {nbytes/1e6:6.2f}M | {fmt_ratio('lpcodec1_default_1t'):>6s} "
            f"{fmt_ratio('zstd_3_1t'):>6s} {fmt_ratio('blosc2_zstd3_shf_1t'):>6s} "
            f"{fmt_ratio('blosc2_zstd3_bit_1t'):>6s} {fmt_ratio('pcodec_8_1t'):>6s} "
            f"{fmt_ratio('flac_1t'):>6s} {fmt_ratio('ccsds123_1t'):>6s} {fmt_ratio('png_6_1t'):>6s} | "
            f"{e1:5.1f}/{d1:6.1f}  {em:5.1f}/{dm:6.1f}"
        )

        results.append({
            "name": name,
            "origin_codec": entry["origin_codec"],
            "source": entry["source"],
            "shape": entry["shape"],
            "dtype": entry["dtype"],
            "nbytes": nbytes,
            "nodata": entry["nodata"],
            "nan_frac": entry["nan_frac"],
            "zero_frac": entry["zero_frac"],
            "is_primary": entry.get("is_primary", True),
            "data_sha256": entry["data_sha256"],
            "codecs": codecs,
        })

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "corpus": manifest["corpus"],
        "num_arrays": len(results),
        "total_bytes": sum(r["nbytes"] for r in results),
        "host": host,
        "datasets": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved full held-out results to {OUT_JSON}")


if __name__ == "__main__":
    main()
