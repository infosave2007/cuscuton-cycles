#!/usr/bin/env python3
"""V9: the expansion law from an action, cuscuton perturbations in CLASS, full parameter errors.

1. Vary R/2 - (d phi)^2/2 - V - mu^2 sqrt(2X) - U(Psi) with a lapse, recover the law
   and its cuscuton potential for the whole cycle and in closed form at low density.
   The minus sign is the branch that allows a bounce (Quintin & Yoshida 2020, Eq. 17):
   with Psidot>0 it gives 2Hdot=-(rho+p)+Psidot, the convention of V1-V8.
2. Derive the linear cuscuton constraint and compare the V6 growth with the CLASS run
   that solves the same equations without the PPF approximation.
3. Read the recorded posteriors and recompute the equation of state for their samples.
4. Read the toy calibration of the likelihood ratio and the independent ensembles.

Scope: the action makes the law covariant; it does not select it. Any law
3H^2=f(rho) with a monotonic inverse follows from some U. Sections 2 and 3 read
data/v9_class_posteriors.json, made outside CI by likelihood/mcmc_v9.py; section 4
reads data/v9_significance.json, made by likelihood/significance_v9.py.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

import research_lqc_cuscuton_v6_full_cycle as v6
import research_lqc_cuscuton_v8_data_comparison as v8
from cuscuton_common import cuscuton_screened_bg, require, resolve_out_json


OUT_JSON = Path(__file__).with_name("research_lqc_cuscuton_v9_action_posteriors.json")
POSTERIORS_JSON = Path(__file__).parent / "data" / "v9_class_posteriors.json"
SIGNIFICANCE_JSON = Path(__file__).parent / "data" / "v9_significance.json"


# ---------------------------------------------------------------------------
# 1. Action
# ---------------------------------------------------------------------------
def minisuperspace() -> dict:
    """Euler-Lagrange equations of the homogeneous action, lapse set to one afterwards."""
    t = sp.symbols("t", real=True)
    a, N, phi, psi = (sp.Function(n)(t) for n in ("a", "N", "phi", "Psi"))
    V, U = sp.Function("V"), sp.Function("U")
    # mu^2 is absorbed in Psi; sqrt(2X)=Psidot/N on the branch Psidot>0 used below.
    L = -3 * a * a.diff(t)**2 / N + a**3 * (phi.diff(t)**2 / (2 * N) - N * V(phi)) - a**3 * (psi.diff(t) + N * U(psi))

    def vary(q):
        return (L.diff(q) - L.diff(q.diff(t)).diff(t)).subs(N, 1).doit()

    H = a.diff(t) / a
    rho, p = phi.diff(t)**2 / 2 + V(phi), phi.diff(t)**2 / 2 - V(phi)
    slope = U(psi).diff(psi)
    residuals = {
        "friedmann_3H2_equals_rho_plus_U": vary(N) / a**3 - (3 * H**2 - rho - U(psi)),
        "constraint_U_Psi_equals_3H": vary(psi) / a**3 - (3 * H - slope),
        "acceleration": vary(a) / (3 * a**2) - (2 * H.diff(t) + 3 * H**2 + p - psi.diff(t) - U(psi)),
        "scalar_equation": vary(phi) / a**3 + phi.diff(t, 2) + 3 * H * phi.diff(t) + V(phi).diff(phi),
    }
    return {k: str(sp.simplify(v.doit())) for k, v in residuals.items()}


def reconstruction() -> dict:
    """U for the V1b law with bounce, and the closed form for x<<1."""
    q, x, xs, d, theta = sp.symbols("q x x_s delta_0 theta", positive=True)
    U = -x**2 - 2 * d * xs * (1 - sp.exp(-x / xs))
    rho = x + 2 * d * xs * (1 - sp.exp(-x / xs))
    f = x + d * sp.exp(-x / xs)
    law = sp.simplify(rho + U - x * (1 - x))
    # x=cos^2 q covers contraction, bounce and expansion; 3H=theta=(sqrt3/2) sin 2q.
    on_cycle = {x: sp.cos(q)**2}
    rate = sp.sqrt(3) * sp.sin(2 * q) / 2
    psi_q = 4 * f.subs(on_cycle) / sp.sqrt(3)
    expansion = sp.simplify(rate**2 - 3 * (x * (1 - x)).subs(on_cycle))
    # U_Psi = theta
    constraint = sp.simplify(sp.expand_trig(U.subs(on_cycle).diff(q) / psi_q - rate))
    second = sp.simplify(sp.expand_trig((rate.diff(q) / psi_q) - (3 * (2 * x - 1) / (4 * f)).subs(on_cycle)))
    # The sign test: rho dot=-theta (rho+p) fixes qdot>0; the law and the action must give the same Hdot.
    w = sp.symbols("w", positive=True)
    qdot = sp.sqrt(3) / 2 * w / sp.diff(rho, x).subs(on_cycle)
    hdot_law = sp.Rational(2, 3) * rate.diff(q) * qdot
    hdot_action = -w + psi_q * qdot
    raychaudhuri = sp.simplify(sp.expand_trig(hdot_law - hdot_action))
    at_bounce = {q: 0, w: 1, d: 1, xs: sp.Rational(1, 500)}
    # low density: x=theta^2/3; Psi grows as theta falls
    low = -2 * d * xs * (1 - sp.exp(-theta**2 / (3 * xs)))
    psi_low = 2 * d * sp.sqrt(3 * sp.pi * xs) / 3 * sp.erfc(theta / sp.sqrt(3 * xs))
    closed = sp.simplify(low.diff(theta) - theta * psi_low.diff(theta))
    mass = sp.simplify(sp.limit(1 / psi_low.diff(theta), theta, 0))
    return {
        "law_residual": str(law), "expansion_residual": str(expansion), "constraint_residual": str(constraint),
        "U_second_derivative_residual": str(second), "raychaudhuri_on_cycle_residual": str(raychaudhuri),
        "low_density_constraint_residual": str(closed),
        "bounce_2Hdot_law_and_action_for_unit_rho_plus_p": [float(hdot_law.subs(at_bounce)), float(hdot_action.subs(at_bounce))],
        # Negative control: +mu^2 sqrt(2X) on the same solution reverses Psidot in the Raychaudhuri equation.
        "bounce_2Hdot_with_plus_mu2_sqrt_2X": float((-w - psi_q * qdot).subs(at_bounce)),
        "Psi_low_density": str(psi_low), "U_low_density": str(low), "U_second_derivative_at_H0_low_density": str(mass),
        "dPsi_dq": "4*(x + delta_0*exp(-x/x_s))/sqrt(3)",
    }


def one_cycle_potential(delta0: float = 1.0, x_s: float = 0.002) -> dict:
    """Psi changes monotonically through bounce and turnaround, so U(Psi) is single valued."""
    out = solve_ivp(lambda q, y: [4 * cuscuton_screened_bg(q, delta0, x_s)[4] / math.sqrt(3)], (0, math.pi), [0.0],
                    rtol=1e-11, atol=1e-13, t_eval=np.linspace(0, math.pi, 4001), max_step=1e-3)
    q, psi = out.t, out.y[0]
    x = np.cos(q)**2
    U = -x**2 + 2 * delta0 * x_s * np.expm1(-x / x_s)
    slope = np.gradient(U, psi, edge_order=2)
    error = np.abs(slope - math.sqrt(3) / 2 * np.sin(2 * q)).max()
    # q grows with time (qdot>0), so Psidot>0 as the square root in the action assumes
    require(np.all(np.diff(psi) > 0), "cuscuton field is not monotonic")
    require(error < 1e-3, f"numerical constraint error {error}")
    return {"delta0": delta0, "x_s": x_s, "Psi_range_per_half_period": float(psi[-1] - psi[0]), "U_min": float(U.min()),
            "max_constraint_error": float(error)}


# ---------------------------------------------------------------------------
# 2. Linear perturbations
# ---------------------------------------------------------------------------
def cuscuton_constraint() -> dict:
    """div n = U_Psi linearised for ds^2=-dt^2+a^2(delta_ij+h_ij)dx^i dx^j, one plane wave.

    n is the future unit normal of the Psi slices (Psidot>0). Its background value 3H(Psi) fixes
    the first-order right side 3 Hdot pi; the result does not depend on the sign of mu^2.
    """
    t, X, Y, Z, e, k = sp.symbols("t x y z epsilon k", real=True)
    a, h, g, p, Psi = (sp.Function(n) for n in ("a", "h", "g", "pi", "Psi"))
    wave = sp.cos(k * X)
    # h_xx=(h-2g) , h_yy=h_zz=g: trace h, any scalar traceless part
    metric = sp.diag(-1, a(t)**2 * (1 + e * (h(t) - 2 * g(t)) * wave), a(t)**2 * (1 + e * g(t) * wave), a(t)**2 * (1 + e * g(t) * wave))
    field = Psi(t) + e * Psi(t).diff(t) * p(t) * wave
    inverse = metric.inv()
    coordinates = (t, X, Y, Z)
    gradient = [field.diff(c) for c in coordinates]
    norm = sp.sqrt(-sum(inverse[i, i] * gradient[i]**2 for i in range(4)))
    root = sp.sqrt(metric[1, 1] * metric[2, 2] * metric[3, 3])
    divergence = sum((root * -inverse[i, i] * gradient[i] / norm).diff(c) for i, c in enumerate(coordinates)) / root
    rate = sp.symbols("s", positive=True)
    first = sp.series(divergence.diff(e).subs(e, 0), e, 0, 1).removeO().subs(sp.sqrt(Psi(t).diff(t)**2), Psi(t).diff(t))
    H = a(t).diff(t) / a(t)
    first = sp.simplify(sp.refine(first.subs(Psi(t), rate * t).doit()) / wave)
    expected = h(t).diff(t) / 2 + k**2 / a(t)**2 * p(t)
    solution = sp.solve(expected - 3 * H.diff(t) * p(t), p(t))[0]
    target = -h(t).diff(t) / 2 / (k**2 / a(t)**2 - 3 * H.diff(t))
    return {"divergence_residual": str(sp.simplify(first - expected)), "solution_residual": str(sp.simplify(solution - target)),
            "pi": "-(hdot/2)/(k^2/a^2-3*Hdot)", "delta_rho": "-3H(rho+p)pi", "momentum": "(rho+p)k^2 pi/a"}


def growth_and_potential(case: dict, k_over_k0: float) -> dict:
    """z=3 to 0 in V6: comoving matter contrast and Newtonian potential."""
    ref = case["ref"]
    contrast, potential = [], []
    model = v6.FullCycle(k_over_k0 * ref["k0"], ref["x_s"], 1e-9)
    for z in (3.0, 0.0):
        y, _ = model.cycle(model.start(ref["phi"]), stop_N=ref["N_today"] - math.log1p(z))
        b = model.background(y, "density")
        mode = y[6:].reshape(8, -1)[:, 0]
        contrast.append((mode[5] * b["W2"] + 3 * b["H"] * mode[6] * math.sqrt(b["W2"])) / b["rm"])
        potential.append(model.observe(y, "density", 1.0)["Phi"][0])
    return {"k_over_k0": k_over_k0, "growth": float(contrast[1] / contrast[0]), "potential_ratio": float(potential[1] / potential[0])}


def section2_perturbations(recorded: dict) -> dict:
    rows = []
    check = recorded["class_check"]
    with v8.variant(check["parameters"]) as case:
        for row in check["rows"]:
            mine = growth_and_potential(case, row["k_over_k0"])
            rows.append({**mine, "CLASS_growth": row["growth"], "CLASS_potential_ratio": row["potential_ratio"],
                         "PPF_potential_ratio": row["ppf_potential_ratio"],
                         "growth_difference": mine["growth"] / row["growth"] - 1,
                         "potential_difference": mine["potential_ratio"] / row["potential_ratio"] - 1})
    require(max(abs(r["growth_difference"]) for r in rows) < 2e-3, "V6 and CLASS growth differ")
    require(max(abs(r["potential_difference"]) for r in rows) < 2e-3, "V6 and CLASS potentials differ")
    return {"constraint": cuscuton_constraint(), "parameters": check["parameters"], "rows": rows,
            "low_multipoles_muK2": check["low_multipoles_muK2"]}


# ---------------------------------------------------------------------------
# 3. Posteriors
# ---------------------------------------------------------------------------
def load_posteriors() -> dict:
    return json.loads(POSTERIORS_JSON.read_text(encoding="utf-8"))


def describe(late: dict) -> tuple[float, float, float]:
    """w today, w at z=1 and the latest crossing of w=-1 (nan if there is none)."""
    N, w = late["N"], late["w"]
    crossing = np.flatnonzero((w[:-1] < -1 - 1e-6) & (w[1:] >= -1 - 1e-6) & (N[1:] > -3))
    z = math.nan
    if len(crossing):
        i = crossing[-1]
        z = math.exp(-np.interp(-1.0, w[i:i + 2], N[i:i + 2])) - 1
    return float(w[-1]), float(np.interp(-math.log(2), N, w)), z


def quantiles(values: np.ndarray) -> dict:
    q = np.quantile(values, [0.025, 0.16, 0.5, 0.84, 0.975])
    return {k: float(v) for k, v in zip(("q025", "q16", "median", "q84", "q975"), q)}


def section3_posteriors(recorded: dict) -> dict:
    lcdm = {r["data"]: r for r in recorded["posteriors"] if r["model"] == "lcdm"}
    rows = []
    for r in recorded["posteriors"]:
        require(abs(sum(r["chi2_parts"].values()) - r["chi2_min"]) < 1e-6, f"chi2 parts do not add up: {r['data']}")
        require(r["r_hat_max"] < 1.02, f"chains not converged: {r['data']}")
        require(r["effective_samples"] > 100, f"too few effective samples: {r['data']}")
        row = {"model": r["model"], "delta0": r["delta0"], "data": r["data"], "chi2_min": r["chi2_min"],
               "r_hat_max": r["r_hat_max"], "effective_samples": r["effective_samples"],
               "parameters": {k: r["posterior"][k] for k in ("h", "Omega_m", "sigma8", "c_de", "x_s_over_x0") if k in r["posterior"]}}
        if r["model"] != "lcdm":
            row["delta_chi2"] = r["chi2_min"] - lcdm[r["data"]]["chi2_min"]
            row["delta_AIC"] = row["delta_chi2"] + 4
            best = r["best"]
            late = v8.late_universe(best["Omega_m"], best["h"], best["c_de"], max(best["x_s_over_x0"], 1e-3), r["delta0"])
            row["best_w0_w1_zcross"] = describe(late)
            found = np.array([describe(v8.late_universe(om, h, c, max(s, 1e-3), r["delta0"])) for om, h, c, s in r["samples"]])
            z = found[:, 2]
            row["w_today"], row["w_at_z1"] = quantiles(found[:, 0]), quantiles(found[:, 1])
            row["fraction_crossing"] = float(np.isfinite(z).mean())
            row["z_crossing_if_any"] = quantiles(z[np.isfinite(z)])
        rows.append(row)
    return {"data_note": recorded["note"], "rows": rows}


def section4_significance(recorded: dict) -> dict:
    """LCDM lies on the boundary of the prior box, so the nominal chi-square significance is checked with toys."""
    stored = json.loads(SIGNIFICANCE_JSON.read_text(encoding="utf-8"))
    chi2 = {(r["delta0"], r["data"]): r["chi2_min"] for r in recorded["posteriors"]}
    require(stored["toys"] >= 100000, f"too few toys: {stored['toys']}")
    rows = []
    for r in stored["significance"]:
        row = {"data": r["data"]}
        for key, delta0 in (("delta0=1", 1.0), ("delta0=0.3", 0.3), ("max_over_delta0", None)):
            s = r[key]
            if delta0 is not None:
                exact = chi2[(delta0, r["data"])] - chi2[(None, r["data"])]
                require(abs(s["delta_chi2_exact"] - exact) < 1e-9, f"toys used another record: {r['data']}")
            require(0 < s["p_toys"] < 1 and 0 < s["p_chi2_2dof"] < 1, f"p-values: {r['data']} {key}")
            row[key] = {k: s[k] for k in ("delta_chi2_exact", "p_toys", "sigma_toys", "p_chi2_2dof", "sigma_chi2_2dof")}
        rows.append(row)
    runs = []
    for e in stored["ensembles"]:
        require(e["r_hat_between_max"] < 1.02, f"ensembles disagree: {e['delta0']} {e['data']}")
        runs.append({"delta0": e["delta0"], "data": e["data"], "r_hat_between_max": e["r_hat_between_max"],
                     "median_x_s_over_x0": {k: v["median_x_s_over_x0"] for k, v in e["ensembles"].items()}})
    return {"note": stored["note"], "toys": stored["toys"], "rows": rows, "ensembles": runs}


def main() -> None:
    recorded = load_posteriors()
    equations, potential = minisuperspace(), reconstruction()
    require(all(v == "0" for v in equations.values()), f"action equations: {equations}")
    require(all(v == "0" for k, v in potential.items() if k.endswith("residual")), f"reconstruction: {potential}")
    law, action = potential["bounce_2Hdot_law_and_action_for_unit_rho_plus_p"]
    require(abs(law - action) < 1e-12 and law > 0 > potential["bounce_2Hdot_with_plus_mu2_sqrt_2X"], f"bounce: {law}, {action}")
    s1 = {"action": "R/2 - (d phi)^2/2 - V(phi) - mu^2 sqrt(2X_Psi) - U(Psi), Psidot>0", "equations": equations,
          "potential": potential, "cycle": one_cycle_potential()}
    print(json.dumps(s1, indent=1))
    s2 = section2_perturbations(recorded)
    require(s2["constraint"]["divergence_residual"] == s2["constraint"]["solution_residual"] == "0", f"constraint: {s2['constraint']}")
    print(json.dumps(s2, indent=1))
    s3 = section3_posteriors(recorded)
    print(json.dumps(s3, indent=1))
    s4 = section4_significance(recorded)
    print(json.dumps(s4, indent=1))
    payload = {
        "model_status": "standalone_lqc_cuscuton_v9_action_and_posteriors_fitted_screening_scale_not_NVG",
        "section1_action": s1,
        "section2_perturbations": s2,
        "section3_posteriors": s3,
        "section4_significance": s4,
        "open_theoretical_questions": [
            "A principle that selects U(Psi), and why x_s is close to today's density.",
            "Planck polarisation likelihood below l=30 and galaxy clustering.",
            "A spectrum source compatible with strong screening.",
        ],
    }
    out_json = resolve_out_json(OUT_JSON)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved JSON -> {out_json}")


if __name__ == "__main__":
    main()
