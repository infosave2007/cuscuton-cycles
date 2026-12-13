#!/usr/bin/env python3
"""Plot the checked-in V4 data and a matching, freshly integrated background trace."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VERIFICATION_DIR = ROOT / "verification"
FIG_DIR = ROOT / "docs" / "figures"
V4_JSON = VERIFICATION_DIR / "research_lqc_cuscuton_v4_hot_big_bang.json"

if str(VERIFICATION_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFICATION_DIR))

from cuscuton_common import require  # noqa: E402
from research_lqc_cuscuton_v4_hot_big_bang import simulate_hbb_cycles  # noqa: E402


RAD, MAT, FIELD = "#c44d08", "#007963", "#6e56a4"
INK, BLUE, RED = "#23354b", "#2168a1", "#ae3045"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlepad": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "legend.frameon": False,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.22,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": INK,
        }
    )


def save_figure(fig: plt.Figure, name: str, metadata: dict[str, str]) -> Path:
    out_path = FIG_DIR / name
    fig.savefig(out_path, dpi=180, bbox_inches="tight", metadata=metadata)
    plt.close(fig)
    return out_path


def checked_benchmark(section: dict) -> dict:
    """Refuse to mix a new trajectory with stale cycle labels or calibration."""
    sim = simulate_hbb_cycles(record_trace=True, extract_w0_wa=True)
    reference = section["benchmark_5cycle_runs"]
    require(sim["closed"] and len(sim["cycles"]) == len(reference) == 5, "Expected five complete V4 cycles")
    for current, saved in zip(sim["cycles"], reference):
        require(current["cycle"] == saved["cycle"], "V4 cycle numbers differ")
        for key in ("dN_total", "N_kination", "N_radiation", "N_matter", "N_dark_energy",
                    "N_equality", "N_today", "z_eq_est", "rho_phi_today", "T_reh_GeV", "T_peak_GeV"):
            require(math.isclose(current[key], saved[key], rel_tol=1e-5),
                    f"V4 JSON/trace mismatch: cycle {current['cycle']}, {key}. Regenerate V4 first.")
    return sim


def make_hbb_5cycle_figure(v4_data: dict, metadata: dict[str, str]) -> Path:
    section = v4_data["section1_hot_big_bang_attractor"]
    sim = checked_benchmark(section)
    arr = np.asarray(sim["trace"], dtype=float)
    c = sim["cycles"][-1]
    cycle = arr[arr[:, 0] == c["cycle"]]
    expansion = cycle[:np.argmax(cycle[:, 1]) + 1]
    N = expansion[:, 1] - expansion[0, 1]
    eq, today = c["N_equality"], c["N_today"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.7, 7.2), layout="constrained")
    # Kinetic and potential contributions already belong to the scalar fraction.
    for index, color, label in [(8, RAD, r"$\Omega_r$"), (9, MAT, r"$\Omega_m$"), (10, FIELD, r"$\Omega_\phi$")]:
        ax1.plot(N, expansion[:, index], color=color, lw=2.1, label=label)
    for x, label in [(eq, "Equality"), (today, "Today")]:
        ax1.axvline(x, color=INK, ls=":", lw=1.1)
        ax1.text(x - 2.5, 0.43, label, rotation=90, va="center", ha="right", fontsize=8)
    for center, label, duration, color in [
        (c["N_kination"] / 2, "Kination", c["N_kination"], FIELD),
        (eq - c["N_radiation"] / 2, "Radiation", c["N_radiation"], RAD),
        (eq + c["N_matter"] / 2, "Matter", c["N_matter"], MAT),
        (N[-1] - c["N_dark_energy"] / 2, "DE", c["N_dark_energy"], FIELD),
    ]:
        ax1.text(center, 0.77, f"{label}\n{duration:.2f}", ha="center", fontsize=8.5, color=color, weight="bold")
    ax1.set_xlim(0, N[-1])
    ax1.set_ylim(-0.04, 1.06)
    ax1.set_xlabel("Expansion since bounce (e-folds)")
    ax1.set_ylabel(r"Density fraction $\Omega_i$")
    ax1.set_title(
        f"Cycle {c['cycle']}    |    Radiation + matter: {c['N_HBB_rad_plus_mat']:.2f} e-folds"
        + rf"    |    $z_{{\rm eq}}={c['z_eq_est']:.0f}$"
    )
    ax1.legend(loc="center", bbox_to_anchor=(0.42, 0.35), ncol=3)

    # Preserve the order and direction of all branches, including contraction.
    # Zero initial fluid densities have no finite logarithm; do not invent a floor.
    for values, color, style, label in [
        (arr[:, 2], INK, "-", r"$\rho_{\rm tot}$"),
        (arr[:, 3], RAD, "-", r"$\rho_r$"),
        (arr[:, 4], MAT, "-", r"$\rho_m$"),
        (arr[:, 5] + arr[:, 6], FIELD, "--", r"$\rho_\phi$"),
    ]:
        log_rho = np.ma.log10(np.ma.masked_less_equal(values, 0.0))
        ax2.plot(arr[:, 1], log_rho, color=color, lw=1.4, ls=style, label=label)
    ax2.axhline(math.log10(section["target_rho_DE_over_rho_c"]), color=BLUE, ls=":", lw=1.3,
                label=r"Target $\rho_{\phi,0}$")
    ax2.set_xlim(arr[:, 1].min(), arr[:, 1].max())
    ax2.set_xlabel(r"Cumulative e-folds $N$")
    ax2.set_ylabel(r"$\log_{10}(\rho_i/\rho_c)$")
    ax2.set_title(f"Background evolution across {len(sim['cycles'])} cycles")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=5)
    return save_figure(fig, "hbb_5cycle_evolution.png", metadata)


def make_attractor_and_phase_figure(v4_data: dict, metadata: dict[str, str]) -> Path:
    s1 = v4_data["section1_hot_big_bang_attractor"]
    runs = s1["attractor_convergence_runs"]
    phase = s1["reheating_phase_diagram"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 5.5), layout="constrained")
    colors = [BLUE, MAT, INK, RAD, "#c07828", FIELD, RED]
    markers = ["v", "o", "s", "^", "P", "D", "X"]
    for i, row in enumerate(runs):
        label = rf"$\phi_0={row['phi0_shift']:g}$"
        if row["rho_r0"] > 0:
            label += rf", $\rho_{{r,0}}={row['rho_r0']:g}$"
        dN = row["dN_cycles_1_to_3"]
        ax1.plot(range(1, len(dN) + 1), dN, color=colors[i % len(colors)],
                 marker=markers[i % len(markers)], lw=1.6, ms=6, label=label)
    final = s1["benchmark_5cycle_runs"][-1]
    ax1.axhline(final["dN_total"], color=INK, ls=":", lw=1.2, label=f"Cycle {final['cycle']} reference")
    ax1.set_xticks([1, 2, 3])
    ax1.set_xlabel("Cycle number")
    ax1.set_ylabel(r"Net expansion per cycle $\Delta N$")
    ax1.set_title(f"Convergence for {len(runs)} sampled initial conditions")
    ax1.legend(loc="lower right", ncol=2)

    # Categorical spacing keeps adjacent threshold samples distinguishable.
    # No interpolated phase boundary or unsampled range is labelled as passing.
    xs = np.arange(len(phase))
    for offset, key, color, marker, label in [
        (-0.25, "N_rad", RAD, "o", "Radiation"),
        (0.0, "N_mat", MAT, "s", "Matter"),
        (0.25, "N_DE", FIELD, "^", "Dark energy"),
    ]:
        ax2.scatter(xs + offset, [r[key] for r in phase], color=color, marker=marker, s=28, label=label)
    status = ["Incomplete" if row["regime"] != "HBB_eras_present"
              else "Below cap" if row["peak_below_0p2_Mstar"] else "Above cap" for row in phase]
    for label, color, marker in [("Below cap", MAT, "o"), ("Above cap", RAD, "D"), ("Incomplete", RED, "X")]:
        idx = xs[np.array(status) == label]
        ax2.scatter(idx, [1.04] * len(idx), transform=ax2.get_xaxis_transform(), clip_on=False,
                    color=color, marker=marker, s=32, label=label)
    ax2.text(-0.01, 1.04, "Status", transform=ax2.transAxes, va="center", ha="right", fontsize=8)
    ax2.set_ylim(-2, 1.08 * max(r["N_rad"] for r in phase))
    ax2.set_xticks(xs, [f"{row['c_gam_r']:g}" for row in phase], rotation=55, ha="right")
    ax2.set_xlabel(r"Sampled $c_{\Gamma,r}$ (equal spacing)")
    ax2.set_ylabel("Duration in cycle 3 (e-folds)")
    ax2.set_title(r"Hot eras and peak cap $T_{\rm peak}<0.2\,M_*^{\max}$", pad=28)
    handles, labels = ax2.get_legend_handles_labels()
    order = [0, 3, 1, 4, 2, 5]
    ax2.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=3)
    return save_figure(fig, "attractor_and_reheating_phase.png", metadata)


def make_observational_windows_figure(v4_data: dict, metadata: dict[str, str]) -> Path:
    s1 = v4_data["section1_hot_big_bang_attractor"]
    s2 = v4_data["section2_two_sided_treh_eb_window"]
    s3 = v4_data["section3_twofield_band"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 5.1), layout="constrained")

    scan = s2["E_b_scan"]
    eb = np.array([r["E_b_GeV"] for r in scan])
    for key, label, color, style in [
        ("T_reh_min_BBN_GeV", "GW integral, slope 3", MAT, "-o"),
        ("T_reh_min_BBN_slope1_GeV", "GW integral, slope 1", MAT, "--"),
        ("T_reh_max_peak_EFT_GeV", "Peak ceiling", BLUE, "-s"),
        ("T_reh_max_delayed_therm_GeV", "Delayed thermalization", RAD, "--"),
    ]:
        ax1.loglog(eb, [r[key] for r in scan], style, color=color, lw=1.8, ms=4.5, label=label)
    ax1.axvline(s2["E_b_max_for_Hb_lt_Mstar_GeV"], color=RED, ls=":", lw=1.6,
                label=r"$H_b=M_*^{\max}$")
    refit = s2["refitted_coupling_scan"]["rows"]
    for passes, marker, color, label in [(True, "o", INK, "Refitted cycles, pass"),
                                         (False, "x", RED, "Refitted cycles, fail")]:
        temps = [r["T_reh_GeV"] for r in refit if r["passes"] == passes]
        ax1.scatter([s1["benchmark_E_b_GeV"]] * len(temps), temps, color=color, marker=marker, s=20,
                    zorder=5, label=label)
    ax1.scatter(s1["benchmark_E_b_GeV"], s1["benchmark_5cycle_runs"][-1]["T_reh_GeV"],
                color=INK, marker="*", s=145, zorder=6, label="V4 benchmark")
    ax1.set_xlabel(r"Bounce scale $E_b=\rho_c^{1/4}$ (GeV)")
    ax1.set_ylabel(r"Reheating temperature $T_{\rm reh}$ (GeV)")
    ax1.set_title("Conditional analytical temperature bounds")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)

    grid = [r for r in s3["grid"] if r["within_Planck_2sigma"]]
    require(grid, "No V4 grid points in the Planck comparison interval")
    colors = [INK, RAD, MAT, FIELD]
    markers = ["o", "s", "D", "^"]
    for i, c_val in enumerate(sorted({r["c_ek"] for r in grid})):
        points = [r for r in grid if r["c_ek"] == c_val]
        for point in points:
            x, y = point["M_star_over_H_b_at_k_CMB"], point["f_NL_local"]
            color = colors[i % len(colors)]
            ax2.scatter(x, y, edgecolor=color, facecolor=color if point["within_Planck_1sigma"] else "none",
                        marker=markers[i % len(markers)], s=56, lw=1.5,
                        label=rf"$c_{{\rm ek}}={c_val:g}$" if point is points[0] else None)
            ax2.annotate(f"{point['A_turn']:.1f}", (x, y), xytext=(9 if i else -9, 0),
                         textcoords="offset points", ha="left" if i else "right", va="center",
                         fontsize=8.5, color=color)
    ax2.margins(0.13)
    ax2.set_xlabel(r"Scale ratio $M_*^{\max}/H_b$ at the extrapolated CMB pivot")
    ax2.set_ylabel(r"Local $\delta N$ estimate $f_{\rm NL}^{\rm local}$")
    ax2.set_title(rf"Two-field grid: {len(grid)}/{len(s3['grid'])} points within Planck $2\sigma$")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4)
    ax2.text(0.5, -0.31, r"Labels: $A_{\rm turn}$    |    Filled: within $1\sigma$    |    Open: $1\sigma$ to $2\sigma$",
             transform=ax2.transAxes, ha="center", fontsize=8.5)
    return save_figure(fig, "observational_windows.png", metadata)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()
    source = V4_JSON.read_bytes()
    v4_data = json.loads(source)
    metadata = {"V4 SHA256": hashlib.sha256(source).hexdigest()}
    for render in (make_hbb_5cycle_figure, make_attractor_and_phase_figure, make_observational_windows_figure):
        print(f"Generated {render(v4_data, metadata)}")


if __name__ == "__main__":
    main()
