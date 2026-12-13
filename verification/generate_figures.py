#!/usr/bin/env python3
"""Generate publication-quality PNG figures for cuscuton-cycles from V4 simulations and JSON."""

from __future__ import annotations

import json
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

from research_lqc_cuscuton_v4_hot_big_bang import E_B_BENCH_GEV, V_DE_BENCH, simulate_hbb_cycles  # noqa: E402


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def make_hbb_5cycle_figure(v4_data: dict) -> Path:
    sim = simulate_hbb_cycles(
        V_DE=V_DE_BENCH,
        c_gam_r=3e-8,
        f_mat=1.40e-24,
        P=40.0,
        c_de=1.3,
        alpha=1100.0,
        n_cycles=5,
        E_b_ref_GeV=E_B_BENCH_GEV,
        record_trace=True,
    )
    assert sim["closed"]
    arr = np.array(sim["trace"], dtype=float)
    cyc = arr[:, 0]
    N = arr[:, 1]
    rho_tot = np.maximum(arr[:, 2], 1e-125)
    rho_r = np.maximum(arr[:, 3], 1e-125)
    rho_m = np.maximum(arr[:, 4], 1e-125)
    rho_phi = np.maximum(np.abs(arr[:, 5] + arr[:, 6]), 1e-125)
    Om_k = np.clip(arr[:, 7], 0.0, 1.05)
    Om_r = np.clip(arr[:, 8], 0.0, 1.05)
    Om_m = np.clip(arr[:, 9], 0.0, 1.05)
    Om_phi = np.clip(arr[:, 10], -0.2, 1.05)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10.5, 7.2), gridspec_kw={"height_ratios": [1.0, 1.05], "hspace": 0.36}
    )

    m5 = cyc == 5
    N5 = N[m5] - N[m5][0]
    i_peak = int(np.argmax(N5))
    sl = slice(0, i_peak + 1)
    omk5, omr5, omm5, omp5 = Om_k[m5][sl], Om_r[m5][sl], Om_m[m5][sl], Om_phi[m5][sl]
    N5_exp = N5[sl]

    idx_m_dom = np.where(omm5 > 0.5)[0]
    i_eq = int(idx_m_dom[0])
    for k in range(i_eq, 0, -1):
        if omr5[k] >= omm5[k]:
            i_eq = k
            break
    N_eq_5 = float(N5_exp[i_eq])
    idx_tod = int(idx_m_dom[0] + np.where(omp5[idx_m_dom[0] :] >= 0.69)[0][0])
    N_tod_5 = float(N5_exp[idx_tod])

    ax1.plot(N5_exp, omk5, color="#5c677d", lw=1.8, label=r"$\Omega_{\mathrm{kin}}$ (Kination)")
    ax1.plot(N5_exp, omr5, color="#d95f02", lw=2.1, label=r"$\Omega_r$ (Radiation)")
    ax1.plot(N5_exp, omm5, color="#1b9e77", lw=2.1, label=r"$\Omega_m$ (Matter)")
    ax1.plot(N5_exp, omp5, color="#7570b3", lw=2.1, label=r"$\Omega_\phi$ (Dark Energy)")

    c5_stats = v4_data["section1_hot_big_bang_attractor"]["benchmark_5cycle_runs"][4]
    z_eq_lbl = int(round(c5_stats["z_eq_est"]))
    ax1.axvline(N_eq_5, color="#444444", ls=":", lw=1.2)
    ax1.axvline(N_tod_5, color="#444444", ls="-.", lw=1.2)
    ax1.text(N_eq_5 - 0.8, 0.52, rf"$z_{{\mathrm{{eq}}}} = {z_eq_lbl}$", rotation=90, va="center", ha="right", fontsize=8.5, color="#333333")
    ax1.text(N_tod_5 + 0.7, 0.52, r"Today ($\Omega_{\mathrm{DE}} = 0.69$)", rotation=90, va="center", ha="left", fontsize=8.5, color="#333333")

    ax1.text(4.2, 0.86, f"Kin\n{c5_stats['N_kination']:.2f}", ha="center", fontsize=8, color="#495057")
    ax1.text(31.0, 0.86, f"Radiation\n{c5_stats['N_radiation']:.2f} e-folds", ha="center", fontsize=8.5, color="#b34700", fontweight="bold")
    ax1.text(N_eq_5 + 3.8, 0.86, f"Matter\n{c5_stats['N_matter']:.2f}", ha="center", fontsize=8, color="#127355", fontweight="bold")
    ax1.text(N_tod_5 + 4.2, 0.86, f"DE\n{c5_stats['N_dark_energy']:.2f}", ha="center", fontsize=8, color="#555090", fontweight="bold")

    ax1.set_xlim(0.0, float(N5_exp.max()) + 0.5)
    ax1.set_ylim(-0.04, 1.08)
    ax1.set_xlabel(r"e-folds within Cycle 5 ($N - N_{\mathrm{bounce},5}$)")
    ax1.set_ylabel(r"Density fraction $\Omega_i$")
    ax1.set_title(rf"Cycle 5 Hot Big Bang Eras (${c5_stats['N_HBB_rad_plus_mat']:.2f}$ e-folds Rad+Mat, $T_{{\mathrm{{peak}}}} < 0.2\,M_*$)")
    ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.48), frameon=True, framealpha=0.92)

    ax2.plot(N, np.log10(rho_tot), color="#111111", lw=1.6, label=r"$\rho_{\mathrm{tot}}/\rho_c$")
    ax2.plot(N, np.log10(rho_r), color="#d95f02", lw=1.3, alpha=0.9, label=r"$\rho_r/\rho_c$")
    ax2.plot(N, np.log10(rho_m), color="#1b9e77", lw=1.3, alpha=0.9, label=r"$\rho_m/\rho_c$")
    ax2.plot(N, np.log10(rho_phi), color="#7570b3", lw=1.2, ls="--", alpha=0.9, label=r"$|\rho_\phi|/\rho_c$")

    ax2.axhline(-112.0, color="#7570b3", ls=":", lw=1.0, alpha=0.7)
    ax2.text(5.0, -108.5, r"$V_{\mathrm{DE}}/\rho_c = 1.09\times 10^{-112}$ ($E_b=2.2\times 10^{16}$ GeV)", fontsize=8.3, color="#555090")
    ax2.set_xlim(float(N.min()), float(N.max()))
    ax2.set_ylim(-119.0, 5.0)
    ax2.set_xlabel(r"Cumulative e-folds $N$ across 5 consecutive cycles")
    ax2.set_ylabel(r"$\log_{10}(\rho / \rho_c)$")
    ax2.set_title(r"Self-Consistent 112-Order IR-Screened ($X > 0$) Limit-Cycle Attractor")
    ax2.legend(loc="lower right", ncol=4, frameon=True, framealpha=0.92)

    out_path = FIG_DIR / "hbb_5cycle_evolution.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_attractor_and_phase_figure(v4_data: dict) -> Path:
    s1 = v4_data["section1_hot_big_bang_attractor"]
    runs = s1["attractor_convergence_runs"]
    phase = s1["reheating_phase_diagram"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.6), gridspec_kw={"wspace": 0.26})

    colors = ["#264653", "#1b9e77", "#2b2d42", "#d95f02", "#e76f51", "#7570b3"]
    markers = ["v", "o", "s", "^", "P", "D"]
    cycs = [1, 2, 3]
    for r, col, mk in zip(runs, colors, markers):
        if r["rho_r0"] > 0:
            lbl = r"$\phi_0=0,\,\rho_{r,0}=10^{-4}$"
        else:
            lbl = rf"$\phi_0={r['phi0_shift']:+.1f},\,\rho_{{r,0}}=0$"
        ax1.plot(cycs, r["dN_cycles_1_to_3"], color=col, marker=mk, lw=1.7, ms=6.0, label=lbl)

    dN_lim = s1["benchmark_5cycle_runs"][4]["dN_total"]
    ax1.axhline(dN_lim, color="#333333", ls="--", lw=1.1)
    ax1.text(2.05, dN_lim + 3.0, rf"Attractor $\Delta N = {dN_lim:.4f}$", fontsize=8.5, color="#222222")
    ax1.set_xticks(cycs)
    ax1.set_xlim(0.85, 3.15)
    ax1.set_xlabel("Cycle number")
    ax1.set_ylabel(r"Total expansion per cycle $\Delta N_{\mathrm{cycle}}$")
    ax1.set_title(r"Wide-Basin Attractor Lock ($\phi_0 \in [-10, +10]$)")
    ax1.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.94)

    cg = np.array([row["c_gam_r"] for row in phase])
    n_rad = np.array([row["N_rad"] for row in phase])
    n_mat = np.array([row["N_mat"] for row in phase])
    n_de = np.array([row["N_DE"] for row in phase])

    ax2.axvspan(8e-9, 5e-8, color="#b7e4c7", alpha=0.65, label=r"$T_{\mathrm{peak}} < 0.2\,M_*$ + HBB")
    ax2.axvspan(5e-8, 5e-2, color="#e9f5db", alpha=0.55, label=r"HBB plateau ($T_{\mathrm{peak}}$ higher)")
    ax2.axvspan(5e-2, 3.5, color="#ffd6d6", alpha=0.45, label=r"Quenched ($\mathrm{MAT}=\mathrm{DE}=0$)")
    ax2.axvline(5e-2, color="#b00020", ls="--", lw=1.2)

    ax2.semilogx(cg, n_rad, color="#d95f02", marker="o", lw=2.0, ms=5.0, label=r"$N_{\mathrm{radiation}}$")
    ax2.semilogx(cg, n_mat, color="#1b9e77", marker="s", lw=2.0, ms=5.0, label=r"$N_{\mathrm{matter}}$")
    ax2.semilogx(cg, n_de, color="#7570b3", marker="^", lw=2.0, ms=5.0, label=r"$N_{\mathrm{DE}}$")

    ax2.text(6.5e-2, 47.0, r"$c_{\Gamma,r} \geq 0.1$" + "\n(no plateau)", fontsize=8.0, color="#900018")
    ax2.set_xlim(6e-11, 3.5)
    ax2.set_ylim(-2.5, 62.0)
    ax2.set_xlabel(r"Derivative reheating coupling $c_{\Gamma,r}$")
    ax2.set_ylabel("Duration per cycle (e-folds)")
    ax2.set_title("10-Order Reheating Stability & Peak-EFT Phase Diagram")
    ax2.legend(loc="center left", bbox_to_anchor=(0.015, 0.56), fontsize=7.5, frameon=True, framealpha=0.94)

    out_path = FIG_DIR / "attractor_and_reheating_phase.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_observational_windows_figure(v4_data: dict) -> Path:
    s1 = v4_data["section1_hot_big_bang_attractor"]
    s2 = v4_data["section2_two_sided_treh_eb_window"]
    s3 = v4_data["section3_twofield_band"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.6), gridspec_kw={"wspace": 0.28})

    scan = s2["E_b_scan"]
    eb = np.array([r["E_b_GeV"] for r in scan])
    tmin = np.array([r["T_reh_min_BBN_GeV"] for r in scan])
    tmax_pk = np.array([r["T_reh_max_peak_EFT_GeV"] for r in scan])
    tmax_del = np.array([r["T_reh_max_delayed_therm_GeV"] for r in scan])
    eb_cap = float(s2["E_b_max_for_Hb_lt_Mstar_GeV"])

    mask_cap = eb < eb_cap
    ax1.fill_between(eb[mask_cap], tmin[mask_cap], tmax_pk[mask_cap], color="#b7e4c7", alpha=0.75, label=r"Strict $T_{\mathrm{peak}} \leq 0.2\,M_*$ window")
    ax1.fill_between(eb[mask_cap], tmax_pk[mask_cap], tmax_del[mask_cap], color="#edf6f9", alpha=0.75, label="Delayed-therm. extension")
    ax1.loglog(eb, tmin, color="#1b9e77", lw=2.2, marker="o", ms=5, label=r"$T_{\min}$ (BBN $\Delta N_{\mathrm{eff}} < 0.3$)")
    ax1.loglog(eb, tmax_pk, color="#006d77", lw=2.2, ls="-", marker="s", ms=4.5, label=r"$T_{\mathrm{reh},\max}$ ($T_{\mathrm{peak}} \leq 0.2\,M_*$)")
    ax1.loglog(eb, tmax_del, color="#d95f02", lw=1.8, ls="--", label=r"$0.2\,M_*^{\max}$ ceiling")
    ax1.axvline(eb_cap, color="#b00020", ls=":", lw=1.6, label=r"$H_b = M_*^{\max}$ ($8.06\times 10^{16}$ GeV)")

    t_bench = s1["benchmark_5cycle_runs"][4]["T_reh_GeV"]
    bench_row = min(scan, key=lambda r: abs(r["E_b_GeV"] - E_B_BENCH_GEV))
    dec_strict = bench_row["open_decades_T_reh_peak_limited"]
    ax1.scatter([E_B_BENCH_GEV], [t_bench], color="#111111", marker="*", s=150, zorder=6, label=rf"V4 benchmark (${dec_strict:.2f}$ dec strict)")
    ax1.set_xlim(4.5e15, 1.15e17)
    ax1.set_ylim(5e4, 2e17)
    ax1.set_xlabel(r"Bounce energy scale $E_b = \rho_c^{1/4}$ (GeV)")
    ax1.set_ylabel(r"Reheating temperature $T_{\mathrm{reh}}$ (GeV)")
    ax1.set_title(r"Peak-Limited $(E_b, T_{\mathrm{reh}})$ Window: BBN GW vs. Pulsar PPN")
    ax1.legend(loc="upper left", ncol=2, fontsize=7.0, frameon=True, framealpha=0.94)

    grid = [r for r in s3["grid"] if abs(r["f_NL_local"]) < 20.0]
    ax2.axhspan(-0.9 - 10.2, -0.9 + 10.2, color="#edf2fb", alpha=0.7, label=r"Planck $2\sigma$ ($-0.9 \pm 10.2$)")
    ax2.axhspan(-0.9 - 5.1, -0.9 + 5.1, color="#caf0f8", alpha=0.65, label=r"Planck $1\sigma$ ($-0.9 \pm 5.1$)")
    ax2.axhline(-0.9, color="#0077b6", ls=":", lw=1.2)

    c_styles = {
        6.0: ("#5c677d", "o"),
        8.0: ("#d95f02", "s"),
        10.0: ("#1b9e77", "D"),
        12.0: ("#7570b3", "^"),
    }
    for c_val, (col, mk) in c_styles.items():
        pts = [r for r in grid if r["c_ek"] == c_val]
        xs = [r["M_star_over_H_b_at_k_CMB"] for r in pts]
        ys = [r["f_NL_local"] for r in pts]
        ax2.plot(xs, ys, color=col, marker=mk, lw=1.5, ms=6.5, label=rf"$c_{{\mathrm{{ek}}}}={c_val:.0f}$")

    sweet = [r for r in grid if r["c_ek"] == 10.0 and r["A_turn"] == 0.80][0]
    ax2.scatter([sweet["M_star_over_H_b_at_k_CMB"]], [sweet["f_NL_local"]], color="#111111", marker="*", s=150, zorder=6)
    ax2.annotate(
        f"Sweet spot (10, 0.80)\n" + rf"$f_{{\mathrm{{NL}}}}={sweet['f_NL_local']:.2f},\,{sweet['M_star_over_H_b_at_k_CMB']:.1f}\times$",
        xy=(sweet["M_star_over_H_b_at_k_CMB"], sweet["f_NL_local"]),
        xytext=(sweet["M_star_over_H_b_at_k_CMB"] - 5.2, sweet["f_NL_local"] + 3.4),
        arrowprops={"arrowstyle": "->", "color": "#222222", "lw": 1.0},
        fontsize=8.2,
        fontweight="bold",
    )
    ax2.set_xlim(6.5, 24.5)
    ax2.set_ylim(-12.2, 16.8)
    ax2.set_xlabel(r"EFT hierarchy margin $M_*^{\max}/H_b$ at $k_{\mathrm{CMB}}$")
    ax2.set_ylabel(r"Exact $\delta N$ local non-Gaussianity $f_{\mathrm{NL}}^{\mathrm{local}}$")
    ax2.set_title(r"Covariant 2-Field Band ($P_{\mathcal{R}}^{\mathrm{cov}}/P_{\mathcal{R}}^{\delta N} \approx 0.92\text{–}0.95$)")
    ax2.legend(loc="upper right", ncol=2, fontsize=7.6, frameon=True, framealpha=0.94)

    out_path = FIG_DIR / "observational_windows.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()
    v4_data = json.loads(V4_JSON.read_text(encoding="utf-8"))

    p1 = make_hbb_5cycle_figure(v4_data)
    p2 = make_attractor_and_phase_figure(v4_data)
    p3 = make_observational_windows_figure(v4_data)
    for p in (p1, p2, p3):
        print(f"Generated {p}")


if __name__ == "__main__":
    main()
