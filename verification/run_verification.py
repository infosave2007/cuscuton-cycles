#!/usr/bin/env python3
"""Canonical verification front door for cuscuton-cycles (V1-V9).

Run the selected solvers in dependency order, always in a fresh directory.
In --check mode compare with the committed references. Otherwise publish
the staged artifacts only after all selected solvers have succeeded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

if __package__:
    from .cuscuton_common import require
else:
    from cuscuton_common import require

VERIFICATION_DIR = Path(__file__).resolve().parent
ROOT = VERIFICATION_DIR.parent
REGISTRY_PATH = VERIFICATION_DIR / "registry.json"
FIGURES_DIR = ROOT / "docs" / "figures"


# The registry provides descriptions, not arbitrary programs to execute. Its
# ordered identities also enforce that V3 follows V2 and V8 follows V4 and V7.
# Each entry identifies a required non-empty section of the corresponding JSON.
MODULE_SECTIONS = {
    "v1_cyclic_attractor": "symbolic_theorem",
    "v1b_turnaround_closure": "symbolic_turnaround_theorem",
    "v1c_deep_closure": "section1_uv_kessence_nogo",
    "v2_complete": "section3_dynamic_2field_conversion",
    "v3_observables": "section1_nonlinear_fnl_local",
    "v4_hot_big_bang": "section1_hot_big_bang_attractor",
    "v5_turnaround": "section3_nonlinear_turnaround",
    "v6_full_cycle": "section2_full_cycles",
    "v7_origin_structure": "section2_spectrum",
    "v8_data_comparison": "section4_likelihood_fits",
    "v9_action_posteriors": "section3_posteriors",
}

# Round-off diagnostics fluctuate between integrator builds. They are
# non-negative and bounded by the solvers' acceptance criteria, never ignored.
# Unknown keys (even *_err) retain normal regression checks.
DIAGNOSTIC_LIMITS = {
    "elapsed_seconds": math.inf,
    "max_abs_energy_constraint_error": 1e-10,
    "restart_constraint_error": 1e-10,
    "max_bg_constraint_error": 1e-11,
    "max_wronskian_error": 1e-8,
    "max_relative_transfer_mismatch": 1e-8,
    "max_spectator_wronskian_error": 1e-6,
    "wronskian_err": 1e-6,
    "max_lattice_constraint_error_1d": 1e-6,
    "max_lattice_constraint_error_3d": 1e-5,
    "primary_A_turn_0p80_convergence_diff": 0.05,
    "step_convergence_diff": 1e-2,
    "bounce_exit_H_rel_err": 1e-9,
    "bounce_entry_rho_err": 1e-9,
    "max_bounce_H_or_rho_err": 1e-9,
    "turnaround_H_rel_err": 1e-5,
    "max_turnaround_H_err": 1e-5,
    "turnaround_constraint_error": 1e-5,
    "background_constraint_error": 1e-5,
    "wkb_det_err": 1e-5,
    "phase_error_after_one_cycle": 1e-6,
    "phase_noise_max": 1e-6,
    "error_over_shift": 1e-4,  # phase error / |shift| >= 0.01
    "phase_contraction_factor_upper_bound": 1e-5,  # 2 x phase tolerance / 0.3
    "max_relative_difference_number_above_1e-2": 5e-3,
    "max_relative_difference_all": 0.1,
    "hamiltonian_error": 1e-6,
    "momentum_error": 1e-6,
    "radiation_transfer_max_difference": 1e-3,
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
    return [sys.executable] + ["-O"] * sys.flags.optimize


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Non-finite number: {value}")
    return number


def _unique_object(pairs: list[tuple]) -> dict:
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate key: {key}")
        obj[key] = value
    return obj


def read_json(path: Path) -> dict:
    """Reject duplicate keys, NaN, Infinity and overflowing literals (e.g. 1e400)."""
    try:
        data = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_finite_float,
            parse_float=_finite_float,
            object_pairs_hook=_unique_object,
        )
    except ValueError as exc:
        raise RuntimeError(f"Invalid JSON in {path}: {exc}") from exc
    require(isinstance(data, dict), f"Expected a JSON object in {path}")
    return data


def compare_with_reference(
    ref,
    new,
    rel_tol: float = 2e-2,
    abs_tol: float = 0.0,
    path: str = "",
) -> list[str]:
    """Recursively compare regenerated JSON against committed reference JSON."""
    diffs: list[str] = []
    key = path.rsplit(".", 1)[-1]
    if type(ref) is not type(new):
        return [f"{path}: type mismatch {type(ref).__name__} vs {type(new).__name__}"]
    if isinstance(ref, float) and not (math.isfinite(ref) and math.isfinite(new)):
        return [f"{path}: non-finite value ref={ref!r} vs new={new!r}"]
    if key in DIAGNOSTIC_LIMITS:
        limit = DIAGNOSTIC_LIMITS[key]
        if type(new) not in (int, float) or not (0 <= ref < limit and 0 <= new < limit):
            diffs.append(f"{path}: expected [0, {limit}), got ref={ref!r} vs new={new!r}")
    elif isinstance(ref, dict):
        ref_keys = set(ref.keys())
        new_keys = set(new.keys())
        for missing in sorted(ref_keys - new_keys):
            diffs.append(f"{path}.{missing}: missing key in regenerated JSON")
        for extra in sorted(new_keys - ref_keys):
            diffs.append(f"{path}.{extra}: unexpected extra key in regenerated JSON")
        for k in sorted(ref_keys & new_keys):
            child_path = f"{path}.{k}" if path else k
            diffs.extend(compare_with_reference(ref[k], new[k], rel_tol, abs_tol, child_path))
    elif isinstance(ref, list):
        if len(ref) != len(new):
            diffs.append(f"{path}: list length mismatch ref={len(ref)} vs new={len(new)}")
        else:
            for idx, (rv, nv) in enumerate(zip(ref, new)):
                diffs.extend(compare_with_reference(rv, nv, rel_tol, abs_tol, f"{path}[{idx}]"))
    elif isinstance(ref, float):
        tol = max(ABS_TOL_BY_KEY.get(key, abs_tol), rel_tol * max(abs(ref), abs(new)))
        if abs(ref - new) > tol:
            diffs.append(f"{path}: numeric drift ref={ref!r} vs new={new!r} (tol={tol:.2e})")
    elif ref != new:  # integers (including counters), booleans and text are exact
        diffs.append(f"{path}: value mismatch ref={ref!r} vs new={new!r}")
    return diffs


def load_registry() -> list[dict]:
    data = read_json(REGISTRY_PATH)
    modules = data.get("modules", [])
    require(
        isinstance(modules, list) and len(modules) == len(MODULE_SECTIONS),
        f"Expected {len(MODULE_SECTIONS)} modules in registry.json",
    )
    for order, module_id in enumerate(MODULE_SECTIONS, 1):
        module = modules[order - 1]
        require(
            isinstance(module, dict) and module.get("id") == module_id,
            f"Expected {module_id} at position {order}",
        )
        require(
            type(module.get("order")) is int and module["order"] == order, f"Bad module order for {module_id}"
        )
        name = module_id.split("_", 1)[1] if module_id.startswith("v1") else module_id
        base = f"verification/research_lqc_cuscuton_{name}"
        require(module.get("script") == f"{base}.py", f"Bad script for {module_id}")
        require(module.get("output_json") == f"{base}.json", f"Bad output_json for {module_id}")
        require(
            module.get("report_ru") == f"research_notes/LQC_CUSCUTON_{name.upper()}_RU.md",
            f"Bad report_ru for {module_id}",
        )
    return modules


def verify_figures_exist(*, check_source: bool = False) -> None:
    """Optionally check the PNGs' provenance when the figure extras are installed."""
    if check_source:
        from PIL import Image

        source = VERIFICATION_DIR / "research_lqc_cuscuton_v4_hot_big_bang.json"
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
    expected = [
        "hbb_5cycle_evolution.png",
        "attractor_and_reheating_phase.png",
        "observational_windows.png",
    ]
    for name in expected:
        p = FIGURES_DIR / name
        require(p.is_file() and p.stat().st_size > 1000, f"Missing or empty figure: {p}")
        with p.open("rb") as stream:
            require(stream.read(8) == b"\x89PNG\r\n\x1a\n", f"Not a PNG: {p}")
        if check_source:
            with Image.open(p) as image:
                require(image.info.get("V4 SHA256") == digest, f"Stale figure: {p}; regenerate figures")
                image.verify()


def run_unit_tests(env: dict[str, str]) -> float:
    # Discover additional tests, but never silently lose a core suite.
    for name in (
        "test_cuscuton_common.py",
        "test_runner.py",
        "test_early.py",
        "test_observables.py",
        "test_v4.py",
        "test_v5.py",
        "test_v6.py",
        "test_v7.py",
        "test_wave_numerics.py",
        "test_v8.py",
        "test_v9.py",
    ):
        require((VERIFICATION_DIR / name).is_file(), f"Missing unit tests: {name}")
    t0 = time.time()
    proc = subprocess.run(
        _python_cmd() + ["-m", "unittest", "discover", "-s", str(VERIFICATION_DIR), "-p", "test_*.py"],
        cwd=str(ROOT),
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    dt = time.time() - t0
    if proc.returncode != 0:
        print(f"[FAIL] unit tests exited with {proc.returncode}")
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        sys.exit(proc.returncode)
    print(f"[PASS] {'unit_tests':<26} {dt:6.2f}s")
    return dt


def read_artifact(path: Path, module_id: str) -> dict:
    require(path.is_file() and not path.is_symlink(), f"Missing or invalid artifact: {path}")
    parsed = read_json(path)
    section = parsed.get(MODULE_SECTIONS[module_id])
    require(isinstance(section, dict) and section, f"Missing {module_id} results in {path}")
    require(
        isinstance(parsed.get("model_status"), str) and parsed["model_status"],
        f"Invalid model_status in {path}",
    )
    return parsed


def run_modules(
    modules: list[dict], output_dir: Path, env: dict[str, str], check_regression: bool
) -> list[dict]:
    """Run in a private staging directory; never accept an existing file as fresh output."""
    env = {**env, "CUSCUTON_OUTPUT_DIR": str(output_dir)}
    results = []
    for m in modules:
        script_path = ROOT / m["script"]
        ref_json_path = ROOT / m["output_json"]
        json_path = output_dir / ref_json_path.name
        report_path = ROOT / m["report_ru"]

        require(script_path.is_file(), f"Missing script: {script_path}")
        require(report_path.is_file(), f"Missing report: {report_path}")
        require(not json_path.exists(), f"Unexpected pre-existing output: {json_path}")
        if m["id"] == "v3_observables":
            # --only v3 uses the committed V2. A full run must use its freshly generated V2.
            v2_dir = output_dir if any(r["id"] == "v2_complete" for r in results) else VERIFICATION_DIR
            read_artifact(v2_dir / "research_lqc_cuscuton_v2_complete.json", "v2_complete")
        if m["id"] == "v8_data_comparison":
            v4_dir = output_dir if any(r["id"] == "v4_hot_big_bang" for r in results) else VERIFICATION_DIR
            read_artifact(v4_dir / "research_lqc_cuscuton_v4_hot_big_bang.json", "v4_hot_big_bang")
            v7_dir = output_dir if any(r["id"] == "v7_origin_structure" for r in results) else VERIFICATION_DIR
            read_artifact(v7_dir / "research_lqc_cuscuton_v7_origin_structure.json", "v7_origin_structure")

        t0 = time.time()
        proc = subprocess.run(
            _python_cmd() + [str(script_path)],
            cwd=str(ROOT),
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        dt = time.time() - t0
        if proc.returncode != 0:
            print(f"[FAIL] {m['id']} ({script_path.name}) exited with {proc.returncode}")
            print(proc.stdout)
            print(proc.stderr, file=sys.stderr)
            sys.exit(proc.returncode)

        parsed = read_artifact(json_path, m["id"])
        # Also enforce diagnostic limits on a deliberate regeneration.
        ref = read_artifact(ref_json_path, m["id"]) if check_regression else parsed
        diffs = compare_with_reference(ref, parsed)
        if diffs:
            print(f"[FAIL] {m['id']} validation failed for {ref_json_path.name}:")
            for diff in diffs:
                print(f"  - {diff}")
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
    parser = argparse.ArgumentParser(
        description="Verify cuscuton-cycles, writing to CUSCUTON_OUTPUT_DIR or verification/ by default."
    )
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
        modules = [m for m in modules if args.only in m["id"] or args.only in m["script"]]
        require(bool(modules), f"No modules matched filter --only={args.only!r}")
    else:
        verify_figures_exist()

    t_total_start = time.time()
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{VERIFICATION_DIR}{os.pathsep}{existing_pp}" if existing_pp else str(VERIFICATION_DIR)
    )

    destination = None
    if not args.check:
        destination = Path(env.get("CUSCUTON_OUTPUT_DIR") or VERIFICATION_DIR).resolve()
        destination.mkdir(parents=True, exist_ok=True)
    # In write mode stage on the same filesystem for atomic per-file replacement.
    with tempfile.TemporaryDirectory(prefix="cuscuton_verify_", dir=destination) as tmpdir:
        stage = Path(tmpdir)
        env["CUSCUTON_OUTPUT_DIR"] = str(stage)
        if not args.only:
            run_unit_tests(env)
        results = run_modules(modules, stage, env, check_regression=args.check)
        if destination is not None:
            for module in modules:
                name = Path(module["output_json"]).name
                (stage / name).replace(destination / name)

    total_dt = time.time() - t_total_start
    mode = "check-only, regression=PASS" if args.check else f"write to {destination}"
    print(f"\nVerified {len(results)}/{len(modules)} modules ({mode}) in {total_dt:.2f}s cleanly.")


if __name__ == "__main__":
    main()
