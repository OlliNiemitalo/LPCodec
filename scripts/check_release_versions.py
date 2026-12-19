#!/usr/bin/env python3
"""Verify that package and header versions across the LPCodec repository are synchronized.

Checks:
- Root `Cargo.toml` (`[workspace.package].version`)
- Internal dependency pins on `lpcodec` in `crates/lpcodec-zarrs/Cargo.toml`,
  `crates/lpcodec-cli/Cargo.toml`, `crates/lpcodec-capi/Cargo.toml`, and
  `crates/lpcodec-py/Cargo.toml`
- `crates/lpcodec-py/Cargo.toml` (`[package].version`)
- `crates/lpcodec-py/pyproject.toml` (`[project].version`)
- `crates/lpcodec-py/python/lpcodec/__init__.py` (`__version__`)
- `crates/lpcodec-capi/include/lpcodec.h` (`LPCODEC_VERSION_MAJOR/MINOR/PATCH`)
- Optional `--tag vX.Y.Z` argument (used in `.github/workflows/release.yml`)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_toml(rel_path: str) -> dict:
    with (ROOT / rel_path).open("rb") as f:
        return tomllib.load(f)


def parse_c_header_version(rel_path: str) -> str:
    text = (ROOT / rel_path).read_text(encoding="utf-8")
    parts: dict[str, str] = {}
    for macro in ("LPCODEC_VERSION_MAJOR", "LPCODEC_VERSION_MINOR", "LPCODEC_VERSION_PATCH"):
        m = re.search(rf"^#define\s+{macro}\s+(\d+)\s*$", text, flags=re.MULTILINE)
        if not m:
            raise ValueError(f"missing {macro} in {rel_path}")
        parts[macro] = m.group(1)
    return f"{parts['LPCODEC_VERSION_MAJOR']}.{parts['LPCODEC_VERSION_MINOR']}.{parts['LPCODEC_VERSION_PATCH']}"


def parse_python_dunder_version(rel_path: str) -> str:
    text = (ROOT / rel_path).read_text(encoding="utf-8")
    m = re.search(r'^__version__\s*=\s*"([^"]+)"\s*$', text, flags=re.MULTILINE)
    if not m:
        raise ValueError(f"missing __version__ in {rel_path}")
    return m.group(1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", help="Optional git release tag (e.g. v0.1.0 or refs/tags/v0.1.0)")
    args = parser.parse_args()

    ws_cargo = read_toml("Cargo.toml")
    canonical = ws_cargo["workspace"]["package"]["version"]

    zarrs_cargo = read_toml("crates/lpcodec-zarrs/Cargo.toml")
    cli_cargo = read_toml("crates/lpcodec-cli/Cargo.toml")
    capi_cargo = read_toml("crates/lpcodec-capi/Cargo.toml")
    wasm_cargo = read_toml("crates/lpcodec-wasm/Cargo.toml")
    py_cargo = read_toml("crates/lpcodec-py/Cargo.toml")
    pyproject = read_toml("crates/lpcodec-py/pyproject.toml")
    wasm_pkg = json.loads((ROOT / "crates/lpcodec-wasm/package.json").read_text(encoding="utf-8"))

    observed = {
        "Cargo.toml [workspace.package].version": canonical,
        "crates/lpcodec-zarrs/Cargo.toml dependencies.lpcodec.version": zarrs_cargo["dependencies"]["lpcodec"]["version"],
        "crates/lpcodec-cli/Cargo.toml dependencies.lpcodec.version": cli_cargo["dependencies"]["lpcodec"]["version"],
        "crates/lpcodec-capi/Cargo.toml dependencies.lpcodec_core.version": capi_cargo["dependencies"]["lpcodec_core"]["version"],
        "crates/lpcodec-wasm/Cargo.toml dependencies.lpcodec.version": wasm_cargo["dependencies"]["lpcodec"]["version"],
        "crates/lpcodec-wasm/package.json version": wasm_pkg["version"],
        "crates/lpcodec-py/Cargo.toml [package].version": py_cargo["package"]["version"],
        "crates/lpcodec-py/Cargo.toml dependencies.lpcodec.version": py_cargo["dependencies"]["lpcodec"]["version"],
        "crates/lpcodec-py/pyproject.toml [project].version": pyproject["project"]["version"],
        "crates/lpcodec-py/python/lpcodec/__init__.py __version__": parse_python_dunder_version(
            "crates/lpcodec-py/python/lpcodec/__init__.py"
        ),
        "crates/lpcodec-capi/include/lpcodec.h LPCODEC_VERSION_*": parse_c_header_version(
            "crates/lpcodec-capi/include/lpcodec.h"
        ),
    }

    if args.tag:
        tag = args.tag.strip()
        if tag.startswith("refs/tags/"):
            tag = tag[len("refs/tags/") :]
        if not tag.startswith("v"):
            print(f"ERROR: expected release tag to start with 'v', got {args.tag!r}", file=sys.stderr)
            return 1
        observed[f"git tag ({args.tag})"] = tag[1:]

    # Base X.Y.Z for C header macro comparison (strips optional pre-release suffix like -rc.1)
    base_canonical = canonical.split("-", 1)[0].split("+", 1)[0]

    errors: list[str] = []
    for label, val in observed.items():
        target = base_canonical if "lpcodec.h" in label else canonical
        if val != target:
            errors.append(f"  - {label}: got {val!r}, expected {target!r}")

    if errors:
        print("ERROR: version mismatch detected across manifests/headers:", file=sys.stderr)
        print("\n".join(errors), file=sys.stderr)
        return 1

    # Also enforce that Verus verified-item counts in documentation match EXPECTED_VERIFIED_COUNT
    verus_script = (ROOT / "scripts/verify_verus_report.py").read_text(encoding="utf-8")
    m_verus = re.search(r"^EXPECTED_VERIFIED_COUNT\s*=\s*(\d+)\s*$", verus_script, flags=re.MULTILINE)
    if not m_verus:
        print("ERROR: missing EXPECTED_VERIFIED_COUNT in scripts/verify_verus_report.py", file=sys.stderr)
        return 1
    expected_cnt = int(m_verus.group(1))
    expected_phrase = f"{expected_cnt:,} verified, 0 errors"
    required_doc_files = (
        "docs/verification.md",
        "crates/lpcodec/README.md",
    )
    optional_doc_files = (
        "README.md",
        "AGENTS.md",
    )
    count_errors: list[str] = []
    for rel_doc in required_doc_files:
        doc_path = ROOT / rel_doc
        if not doc_path.exists():
            continue
        doc_text = doc_path.read_text(encoding="utf-8")
        found = re.findall(r"\b\d{1,3}(?:,\d{3})*\s+verified,\s*0\s+errors\b", doc_text)
        if not found:
            count_errors.append(f"  - {rel_doc}: missing '{expected_phrase}'")
        for phrase in found:
            if phrase != expected_phrase:
                count_errors.append(f"  - {rel_doc}: found stale '{phrase}', expected '{expected_phrase}'")
    for rel_doc in optional_doc_files:
        doc_path = ROOT / rel_doc
        if not doc_path.exists():
            continue
        doc_text = doc_path.read_text(encoding="utf-8")
        for phrase in re.findall(r"\b\d{1,3}(?:,\d{3})*\s+verified,\s*0\s+errors\b", doc_text):
            if phrase != expected_phrase:
                count_errors.append(f"  - {rel_doc}: found stale '{phrase}', expected '{expected_phrase}'")
    if count_errors:
        print("ERROR: Verus verified-item count mismatch across documentation:", file=sys.stderr)
        print("\n".join(count_errors), file=sys.stderr)
        return 1

    print(
        f"Release version & Verus doc-count check OK: all {len(observed)} version sources match "
        f"{canonical!r} and Verus counts match '{expected_phrase}'."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
