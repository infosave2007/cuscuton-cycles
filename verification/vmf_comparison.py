#!/usr/bin/env python3
"""Offline comparison with vmf master (background + DESI F109) and the E1 grid.

Exploratory, separate from the V1–V9 benchmarks. Neither repository is imported
from the network. Never substitute a CPL fit for the late part of a V4 cycle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

import radiation_split
import research_lqc_cuscuton_v4_hot_big_bang as v4
import research_lqc_cuscuton_v6_full_cycle as v6
import research_lqc_cuscuton_v7_origin_structure as v7
import research_lqc_cuscuton_v8_data_comparison as v8
import vmf_background
import vmf_bao
from cuscuton_common import require
from run_verification import compare_with_reference, read_json

GRID = Path(__file__).parent / "data" / "vmf_e1_grid.json"
OUTPUT = Path(__file__).with_suffix(".json")
E1_SHA256 = "fe7e191745b7c10bf0d2f0c34ff097f37532d7b6e9b3c391aeaaeb314e8f3f1a"
COLUMNS = ("E_b_GeV", "c_gam_r", "V4_ok", "g_without_quanta", "thermal_charge", "T_peak_over_ceiling")
RESPONSE_TOL = 1e-3


def extract_grid(source: Path) -> dict:
    """Verify and project the archived table; do not execute vmf scripts."""
    require(hashlib.sha256(source.read_bytes()).hexdigest() == E1_SHA256, "Not the audited vmf E1 grid")
    data = read_json(source)
    return {"source": "infosave2007/vmf@7fdc88799ff71ec9a7d868a761209f1c3bb6ea23:"
            "research_notes/session_2026_12_unified_system/E1_radiation/a2_grid.json",
            "sha256": E1_SHA256, "columns": list(COLUMNS), "charges": data["charges"],
            "rows": [[row[key] for key in COLUMNS] for row in data["rows"]]}


def screen(grid: dict, grav: dict, chi: dict) -> dict:
    """Approximate prefilter, not 91 fresh calibrations. Keep the E1 cuts."""
    require(grid["sha256"] == E1_SHA256 and grid["columns"] == list(COLUMNS), "Invalid grid schema")
    per_hbar = grav["thermal_charge_benchmark"] / (v8.DNEFF_PER_RATIO * v7.HBAR)
    charges = {k: x * per_hbar for k, x in v8.benchmark_radiation(grav, chi).items()}
    counts = {"all": len(grid["rows"]), "archived_V4": 0, "also_g": 0, "also_radiation": 0}
    selected, seen = [], set()
    for energy, coupling, passed, g0, thermal, peak in grid["rows"]:
        key = (energy, coupling)
        require(key not in seen and type(passed) is bool and
                all(math.isfinite(x) and x > 0 for x in (energy, coupling, g0, thermal, peak)), "Invalid E1 row")
        seen.add(key)
        if not passed:
            continue
        counts["archived_V4"] += 1
        q = sum(charges.values()) * (energy / v6.M_PL_GEV)**4 / thermal
        if g0 * (1 + q) > 1:
            continue
        counts["also_g"] += 1
        if q * v8.DNEFF_PER_RATIO >= v8.PROJECT_CUT:
            continue
        counts["also_radiation"] += 1
        if abs(0.25 / (1 + q) - 0.25) < RESPONSE_TOL:
            selected.append({"energy": energy, "coupling": coupling, "archived_peak_fraction": peak})
    # Prefer headroom below the peak ceiling, not the best BAO score.
    selected.sort(key=lambda p: p["archived_peak_fraction"])
    return {"source": grid["source"], "source_sha256": grid["sha256"], "counts": counts,
            "charge_over_hbar": charges, "vmf_charge_over_hbar": grid["charges"],
            "approx_response_cut_delta_N_eff": v8.DNEFF_PER_RATIO * RESPONSE_TOL / (0.25 - RESPONSE_TOL),
            "selected": selected}


def integrate_waves(grav: dict, chi: dict, point: dict, ref: dict) -> dict:
    """Check the projection on the new trajectory, without a nonlinear feedback iteration."""
    model = v7.Background(ref)
    trace, end = model.full()
    return integrate_wave_trace(grav, chi, point, model, trace, end)


def integrate_wave_trace(grav, chi, point, model, trace, end) -> dict:
    """One production integral on each of the archived V7/V8 wavenumber grids."""
    tilt = point["kinetic_exponent_shift_delta"]
    factor = lambda phi: v7.kinetic_factor(phi, tilt)[:2]  # noqa: E731

    def integral(source, solver, *args, polarizations=1):
        k = np.array(source["k_over_a_bounce"])
        require(np.all(k > 0) and np.all(np.diff(k) > 0), "Invalid wavenumbers")
        occupation = [solver(float(x), model, trace, end, *args) for x in k]
        spectrum = polarizations * v7.quanta_energy(np.log10(k), occupation, hbar=model.hbar)
        require(max(spectrum[0], spectrum[-1]) < 0.05 * max(spectrum), "Truncated spectrum")
        coarse = np.unique(np.r_[np.arange(0, len(k), 2), len(k) - 1])
        charge = float(trapezoid(spectrum, np.log(k)))
        lower = float(trapezoid(spectrum[coarse], np.log(k[coarse])))
        require(abs(lower / charge - 1) < 0.01, "Refine the production grid")
        return {"modes": len(k), "charge": charge, "coarse_over_full": lower / charge}

    rows = {"phi": integral(grav["phi_quanta"], v8.phi_number),
            "gravitons": integral(grav, v7.wave_number, polarizations=2),
            "chi": integral(chi, v7.wave_number, factor)}
    total = sum(r["charge"] for r in rows.values())
    return {"components": rows, "total_over_injected": total / model.ref["rho_r0"],
            "delta_N_eff": total * v8.DNEFF_PER_RATIO / point["thermal_charge"]}


def inputs():
    v7_record = read_json(v7.OUT_JSON)["section2_spectrum"]
    v8_record = read_json(v8.OUT_JSON)
    return v8_record["section3_gravitons"], v7_record["chi_quanta"], v8_record["section5_radiation_candidate"]


def response_checks(ref: dict) -> dict:
    """Repeat the two original E1 finite differences with Q fixed, then halve the step."""
    matter_density = 1e-102 * (v4.E_B_BENCH_GEV / ref["E_b_GeV"])**4
    results = {}
    for epoch, density in (("radiation", 1e-70), ("matter", matter_density)):
        first, second = v7.efold_response(ref, v7.MATTER_POWER, density, step=0.01)
        finer, _ = v7.efold_response(ref, v7.MATTER_POWER, density, step=0.005)
        require(abs(first - finer) < 1e-6, f"Step dependence in {epoch}")
        results[epoch] = {"first": first, "second": second, "first_half_step": finer}
    results["passes_E1_response"] = all(abs(results[epoch][key] - 0.25) < RESPONSE_TOL
                                         for epoch in ("radiation", "matter") for key in ("first", "first_half_step"))
    results["passes_V7_radiation_second_derivative"] = abs(results["radiation"]["second"]) < 1e-3
    # Independent linear evolution: this entropy is relative to total radiation,
    # NOT the matter-photon isocurvature when a free-streaming component is present.
    linear = v7.ModulatedCycle(ref["k0"], ref["x_s"], params=ref["params"])
    samples = {"radiation": 30.0}
    linear.cycle(linear.start(ref["phi"], ref["rho_r0"]), stop_N=31.0, samples=samples)
    rad = samples["radiation"]
    results["linear_response"] = float(rad["zeta"][1])
    results["total_radiation_minus_matter_entropy"] = float(rad["entropy"][1])
    require(abs(results["linear_response"] - results["radiation"]["first"]) < 1e-6,
            "Linear transfer and finite difference disagree")
    return results


def split_checks(ref: dict, point: dict, response: dict) -> dict:
    """Test the two perfect radiation components against V7 and the V8 charges."""
    split = radiation_split.compare(ref)
    q = point["quanta_over_thermal"]
    require(abs(split["quanta_fraction"] - q / (1 + q)) < 1e-9, "Split and V8 charges disagree")
    require(abs(split["zeta_total_radiation"] - response["linear_response"]) < 1e-8 and
            abs(split["S_total_radiation_m"] - response["total_radiation_minus_matter_entropy"]) < 1e-8,
            "Split and unsplit V7 modes disagree")
    return split


def phi_freeze(ref: dict) -> float:
    """Frozen field of this cycle, after reheating and before late-time rolling."""
    model = v7.Background(ref)
    initial, _ = model.leave_bounce()
    frozen, _ = model.run(initial, "density", lambda y, _b: y[5] - 35, 1)
    later, _ = model.run(frozen, "density", lambda y, _b: y[5] - 40, 1)
    require(abs(frozen[0] - later[0]) < 1e-9, "Field not frozen from N=35 to N=40")
    return float(frozen[0])


def late_history(ref: dict, max_step: float) -> tuple[np.ndarray, np.ndarray]:
    """Integrate the refitted trajectory itself, not the benchmark freeze-out field."""
    model = v7.Background(ref)
    today = ref["N_today"]
    initial, _ = model.leave_bounce()
    early, _ = model.run(initial, "density", lambda y, _b: y[5] - today + 1.4, 1)
    _, path = model.run(early, "density", lambda y, _b: y[5] - today, 1, max_step=max_step)
    hubble = np.array([model.background(y, "density")["H"] for y in path])
    require(abs(hubble[-1] * math.exp(today) / ref["k0"] - 1) < 1e-6, "Late Hubble normalization drift")
    return path[:, 5] - path[-1, 5], hubble / hubble[-1]


def compare_geometry(refs: dict) -> dict:
    fits = v8.load_fits()
    histories = {name: late_history(ref, 0.005) for name, ref in refs.items()}
    histories["V4_no_quanta"] = late_history(v6.reference_cycle(), 0.005)
    # Existing V8 best-fit late-time parameters are controls, not refits of the new candidates.
    for name, params in v8.strong_cases(fits).items():
        late = v8.late_universe(params["omega_m"], params["h"], params["c_de"], params["x_s_over_x0"])
        histories["V8_strong_" + name] = late["N"], np.sqrt(late["x"])
    result = vmf_bao.compare(histories)
    require(result["bundle_sha256"] == fits["sha256"]["planck2018_plik_lite_lensing_desi_dr2.npz"],
            "F109 and V8 refer to different data bundles")
    coarser = vmf_bao.compare({name: late_history(ref, 0.01) for name, ref in refs.items()})
    for name in refs:
        require(abs(result["models"][name]["chi2"] - coarser["models"][name]["chi2"]) < 1e-5,
                f"BAO integration not converged for {name}")
    return result


def compare_points(grid: dict):
    grav, chi, original = inputs()
    selection = screen(grid, grav, chi)
    require(selection["selected"], "No vmf rows pass the preliminary screen")
    targets = {"V8_candidate": (original["E_b_GeV"], original["c_gam_r"])}
    for i, p in enumerate(selection["selected"], 1):
        targets[f"E1_{i}"] = (p["energy"], p["coupling"])
    points, refs = {}, {}
    for name, (energy, coupling) in targets.items():
        point, ref, row = v8.solve_radiation_point(grav, chi, energy, coupling)
        response = response_checks(ref)
        require(point["within_original_0p25_tolerance"] == (abs(response["radiation"]["first"] - 0.25) < RESPONSE_TOL),
                "V8 and E1 radiation responses disagree")
        point["response"] = response
        point["split"] = split_checks(ref, point, response)
        point["phi_freeze"] = phi_freeze(ref)
        point["N_matter"] = row["N_matter"]
        point["N_dark_energy"] = row["N_dark_energy"]
        point["H_b_over_ceiling"] = energy**2 / (math.sqrt(12) * v6.M_PL_GEV * v4.M_STAR_MAX_GEV)
        point["passes_local_cuts"] = bool(point["below_project_cut"] and point["modulation_g"] <= 1
                                           and max(point["T_peak_over_ceiling"], point["H_b_over_ceiling"]) < 1
                                           and row["N_matter"] > 5
                                           and row["N_dark_energy"] > 1 and response["passes_E1_response"]
                                           and response["passes_V7_radiation_second_derivative"])
        points[name], refs[name] = point, ref
    require(abs(points["V8_candidate"]["delta_N_eff_total"] / original["delta_N_eff_total"] - 1) < 1e-6,
            "The original V8 candidate no longer reproduces")
    return {"screen": selection, "points": points, "background": vmf_background.compare(points),
            "bao_geometry_only": compare_geometry(refs)}, refs


def compute(grid: dict) -> dict:
    result, refs = compare_points(grid)
    grav, chi, _ = inputs()
    key = "E1_1"  # selected by peak margin before evaluating DESI
    result["production_check"] = {"point": key, **integrate_waves(grav, chi, result["points"][key], refs[key])}
    result["scope"] = ("Exploratory grid screen, not a continuous allowed region. Linear production check on one "
                       "refitted background, not a nonlinear feedback solution. DESI geometry with a free distance "
                       "scale only. Superhorizon radiation split with perfect fluids. No shared microscopic action, "
                       "free-streaming hierarchy or new V9 chains.")
    return result


def regression_record(result: dict) -> dict:
    # Round-off near zero is checked against absolute bounds, not percentage drift.
    background = dict(result["background"])
    errors = background.pop("unscreened_max_abs_errors")
    require(set(errors) == {"dust", "radiation", "stiff"}, "Incomplete background comparison")
    for residuals in errors.values():
        require(set(residuals) == {"a", "density_ratio", "H_tchar", "dH_dt_tchar2"} and
                all(0 <= v < 1e-9 for v in residuals.values()), "Invalid bounce residual")
    points = {}
    for name, point in result["points"].items():
        split = dict(point["split"])
        inferred = split["quanta_fraction"] * split["S_Q_thermal"] - split["S_total_radiation_m"]
        entropy = split.pop("S_m_thermal")
        require(abs(entropy - inferred) < 1e-8 and abs(entropy) < 1e-6 and
                abs(split.pop("zeta_Q")) < 1e-7 and 0 <= split.pop("max_additivity_error") < 1e-7,
                f"Invalid radiation split for {name}")
        points[name] = {**point, "split": split}
    return {**result, "background": background, "points": points}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, help="Optional original vmf E1 a2_grid.json for provenance verification")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Recompute and compare without writing")
    mode.add_argument("--write", action="store_true", help="Regenerate only the supplementary comparison JSON")
    args = parser.parse_args()
    grid = read_json(GRID)
    if args.grid:
        require(extract_grid(args.grid) == grid, "E1 extract differs from the source")
    result = compute(grid)
    record = regression_record(result)
    output = json.dumps(result, indent=2, allow_nan=False)
    if args.check:
        differences = compare_with_reference(regression_record(read_json(OUTPUT)), record, rel_tol=1e-4)
        require(not differences, "\n".join(differences[:10]))
        print("VMF comparison reproduced (not a joint fit).")
    elif args.write:
        OUTPUT.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    main()
