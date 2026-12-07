#!/usr/bin/env python3
"""Verify Verus `--time --output-json` report for `crates/lpcodec`.

Checks that:
1. Verus verified the entire `lpcodec` crate (`is-verifying-entire-crate == true`) with 0 errors.
2. Module `theorem_audit` actually ran in Verus SMT verification (not skipped by `cfg` or attributes),
   and all 6 public-API sentinels (`audit_e2e_lossless`, `audit_e2e_relative`,
   `audit_e2e_int_absolute`, `audit_e2e_float_absolute`, `audit_corrupt_input_decoder_no_panic`,
   `audit_e2e_partial_decode`) succeeded (`success == true`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REQUIRED_SENTINELS = (
    "lpcodec::theorem_audit::audit_e2e_lossless",
    "lpcodec::theorem_audit::audit_e2e_relative",
    "lpcodec::theorem_audit::audit_e2e_int_absolute",
    "lpcodec::theorem_audit::audit_e2e_float_absolute",
    "lpcodec::theorem_audit::audit_corrupt_input_decoder_no_panic",
    "lpcodec::theorem_audit::audit_e2e_partial_decode",
)


def extract_json_objects(text: str) -> list[dict]:
    decoder = json.JSONDecoder()
    objs: list[dict] = []
    idx = 0
    n = len(text)
    while idx < n:
        brace = text.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, brace)
        except json.JSONDecodeError:
            idx = brace + 1
            continue
        if isinstance(obj, dict) and "verification-results" in obj:
            objs.append(obj)
        idx = end
    return objs


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <verus-json-output-file>", file=sys.stderr)
        return 2

    raw = Path(sys.argv[1]).read_text(encoding="utf-8")
    reports = extract_json_objects(raw)
    if not reports:
        print("ERROR: no Verus JSON verification-results object found in output", file=sys.stderr)
        return 1

    # When `vstd` is checked in the same invocation, its JSON precedes `lpcodec`'s JSON.
    report = reports[-1]
    vr = report.get("verification-results", {})
    if vr.get("encountered-error") is not False or vr.get("encountered-vir-error") is not False:
        print(f"ERROR: Verus encountered compiler/VIR error: {vr}", file=sys.stderr)
        return 1
    if vr.get("errors") != 0:
        print(f"ERROR: Verus reported non-zero errors: {vr}", file=sys.stderr)
        return 1
    if vr.get("is-verifying-entire-crate") is not True:
        print(
            f"ERROR: Verus partial verification detected (`is-verifying-entire-crate` != true): {vr}",
            file=sys.stderr,
        )
        return 1
    verified_count = vr.get("verified", 0)
    if not isinstance(verified_count, int) or verified_count < 1500:
        print(f"ERROR: unexpected verified item count ({verified_count} < 1500): {vr}", file=sys.stderr)
        return 1

    smt_modules = (
        report.get("times-ms", {})
        .get("smt", {})
        .get("smt-run-module-times", [])
    )
    audit_mod = next((m for m in smt_modules if m.get("module") == "theorem_audit"), None)
    if audit_mod is None:
        print(
            "ERROR: module `theorem_audit` missing from Verus `smt-run-module-times` "
            "(sentinels were not SMT-verified!)",
            file=sys.stderr,
        )
        return 1

    fn_status = {
        entry.get("function"): entry.get("success")
        for entry in audit_mod.get("function-breakdown", [])
    }
    missing_or_failed = [s for s in REQUIRED_SENTINELS if fn_status.get(s) is not True]
    if missing_or_failed:
        print(
            f"ERROR: required sentinels missing or failed in `theorem_audit`: {missing_or_failed}",
            file=sys.stderr,
        )
        return 1

    print(
        f"Verus JSON audit OK: {verified_count} verified, 0 errors, full crate verified, "
        f"all {len(REQUIRED_SENTINELS)} `theorem_audit` sentinels SMT-verified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
