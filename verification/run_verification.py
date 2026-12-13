#!/usr/bin/env python3
"""Canonical verification front door for cuscuton-cycles (V1-V4).

Runs all six self-contained LQC-Cuscuton verification modules in dependency
order, checks exit codes, parses every output JSON artifact, validates
verification/registry.json, and (in --check mode) compares numeric/structural
outputs against the committed reference JSONs without modifying tracked files.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

VERIFICATION_DIR = Path(__file__).resolve().parent
ROOT = VERIFICATION_DIR.parent
REGISTRY_PATH = VERIFICATION_DIR / "registry.json"
FIGURES_DIR = ROOT / "docs" / "figures"

if str(VERIFICATION_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFICATION_DIR))

from cuscuton_common import require  # noqa: E402


VOLATILE_KEYS = {
    "elapsed_seconds",
    "step_convergence_diff",
    "wronskian_err",
    "primary_A_turn_0p80_convergence_diff",
}


# Absolute tolerances only for O(1)-normalized quantities that may legitimately sit near zero
# (oscillating mode amplitudes, time fractions). Everything else is compared relatively, so
# physically tiny values (V_DE ~ 1e-112, r_CMB ~ 1e-57, ...) are genuinely checked.
ABS_TOL_BY_KEY = {
    "zeta1_end": 1e-3,
    "frac_time_cs2_negative": 5e-3,
}


def _python_cmd() -> list[str]:
    """Interpreter command that propagates `python -O` to child processes."""
    return [sys.executable] + (["-O"] if sys.flags.optimize else [])


def _is_volatile_key(key: str) -> bool:
    return (
        key in VOLATILE_KEYS
        or key.endswith("_err")
        or key.endswith("_error")
        or key.endswith("_err_rel")
    )


def compare_with_reference(
    ref,
    new,
    rel_tol: float = 2e-2,
    abs_tol: float = 0.0,
    path: str = "",
) -> list[str]:
    """Recursively compare regenerated JSON against committed reference JSON."""
    diffs: list[str] = []
    if isinstance(ref, dict) and isinstance(new, dict):
        ref_keys = set(ref.keys())
        new_keys = set(new.keys())
        for missing in sorted(ref_keys - new_keys):
            diffs.append(f"{path}.{missing}: missing key in regenerated JSON")
        for extra in sorted(new_keys - ref_keys):
            diffs.append(f"{path}.{extra}: unexpected extra key in regenerated JSON")
        for k in sorted(ref_keys & new_keys):
            if _is_volatile_key(k):
                continue
            child_path = f"{path}.{k}" if path else k
            diffs.extend(compare_with_reference(ref[k], new[k], rel_tol=rel_tol, abs_tol=ABS_TOL_BY_KEY.get(k, abs_tol), path=child_path))
    elif isinstance(ref, list) and isinstance(new, list):
        if len(ref) != len(new):
            diffs.append(f"{path}: list length mismatch ref={len(ref)} vs new={len(new)}")
        else:
            for idx, (rv, nv) in enumerate(zip(ref, new)):
                diffs.extend(compare_with_reference(rv, nv, rel_tol=rel_tol, abs_tol=abs_tol, path=f"{path}[{idx}]"))
    elif isinstance(ref, bool) or isinstance(new, bool):
        if type(ref) is not type(new) or ref != new:
            diffs.append(f"{path}: bool mismatch ref={ref!r} vs new={new!r}")
    elif isinstance(ref, (int, float)) and isinstance(new, (int, float)):
        tol = max(abs_tol, rel_tol * max(abs(float(ref)), abs(float(new))))
        # `not <=` (rather than `>`) so that NaN is reported as drift
        if not abs(float(ref) - float(new)) <= tol:
            diffs.append(f"{path}: numeric drift ref={ref!r} vs new={new!r} (tol={tol:.2e})")
    else:
        if ref != new:
            diffs.append(f"{path}: value mismatch ref={ref!r} vs new={new!r}")
    return diffs


def load_registry() -> list[dict]:
    data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    modules = data.get("modules", [])
    require(len(modules) == 6, f"Expected 6 modules in registry.json, found {len(modules)}")
    orders = [m["order"] for m in modules]
    require(orders == sorted(orders) and orders == [1, 2, 3, 4, 5, 6], f"Bad module order: {orders}")
    return modules


def verify_figures_exist() -> None:
    expected = [
        "hbb_5cycle_evolution.png",
        "attractor_and_reheating_phase.png",
        "observational_windows.png",
    ]
    for name in expected:
        p = FIGURES_DIR / name
        require(p.exists() and p.stat().st_size > 1000, f"Missing or empty figure: {p}")


def run_unit_tests(env: dict[str, str]) -> float:
    test_file = VERIFICATION_DIR / "test_cuscuton_common.py"
    if not test_file.exists():
        return 0.0
    t0 = time.time()
    proc = subprocess.run(
        _python_cmd() + ["-m", "unittest", str(test_file)],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    dt = time.time() - t0
    if proc.returncode != 0:
        print(f"[FAIL] unit tests ({test_file.name}) exited with {proc.returncode}")
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        sys.exit(proc.returncode)
    print(f"[PASS] {'unit_tests':<26} {dt:6.2f}s  (cuscuton_common)")
    return dt


def run_modules(modules: list[dict], output_dir: Path | None, env: dict[str, str], check_regression: bool) -> list[dict]:
    results = []
    for m in modules:
        script_path = ROOT / m["script"]
        ref_json_path = ROOT / m["output_json"]
        json_path = (output_dir / Path(m["output_json"]).name) if output_dir else ref_json_path
        report_path = ROOT / m["report_ru"]

        require(script_path.exists(), f"Missing script: {script_path}")
        require(report_path.exists(), f"Missing report: {report_path}")

        t0 = time.time()
        proc = subprocess.run(
            _python_cmd() + [str(script_path)],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
        )
        dt = time.time() - t0
        if proc.returncode != 0:
            print(f"[FAIL] {m['id']} ({script_path.name}) exited with {proc.returncode}")
            print(proc.stdout)
            print(proc.stderr, file=sys.stderr)
            sys.exit(proc.returncode)

        require(json_path.exists(), f"Expected JSON output missing: {json_path}")
        parsed = json.loads(json_path.read_text(encoding="utf-8"))
        require("model_status" in parsed, f"Invalid schema in {json_path.name}")

        if check_regression:
            require(ref_json_path.exists(), f"Missing reference JSON: {ref_json_path}")
            ref_parsed = json.loads(ref_json_path.read_text(encoding="utf-8"))
            diffs = compare_with_reference(ref_parsed, parsed)
            if diffs:
                print(f"[FAIL] {m['id']} regression mismatch vs {ref_json_path.name}:")
                for d in diffs[:20]:
                    print(f"  - {d}")
                sys.exit(1)

        results.append(
            {
                "id": m["id"],
                "script": script_path.name,
                "elapsed_s": round(dt, 2),
                "model_status": parsed["model_status"],
            }
        )
        print(f"[PASS] {m['id']:<26} {dt:6.2f}s  ({parsed['model_status']})")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cuscuton-cycles verification suite.")
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Optional substring filter on module id or script filename.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run verification in a temp dir and compare outputs against committed reference JSONs.",
    )
    args = parser.parse_args()

    modules = load_registry()
    if args.only:
        modules = [
            m for m in modules
            if args.only in m["id"] or args.only in m["script"]
        ]
        require(bool(modules), f"No modules matched filter --only={args.only!r}")
    else:
        verify_figures_exist()

    t_total_start = time.time()
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{VERIFICATION_DIR}{os.pathsep}{existing_pp}" if existing_pp else str(VERIFICATION_DIR)

    if args.check:
        with tempfile.TemporaryDirectory(prefix="cuscuton_verify_") as tmpdir:
            tmp_path = Path(tmpdir)
            env["CUSCUTON_OUTPUT_DIR"] = str(tmp_path)
            if not args.only:
                run_unit_tests(env)
            results = run_modules(modules, tmp_path, env, check_regression=True)
    else:
        if not args.only:
            run_unit_tests(env)
        results = run_modules(modules, None, env, check_regression=False)

    total_dt = time.time() - t_total_start
    mode = "check-only, regression=PASS" if args.check else "write"
    print(f"\nVerified {len(results)}/{len(modules)} modules ({mode}) in {total_dt:.2f}s cleanly.")


if __name__ == "__main__":
    main()
