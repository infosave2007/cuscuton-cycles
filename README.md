# Screened LQC-Cuscuton Cyclic Cosmology (`cuscuton-cycles`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-green.svg)](https://python.org)
[![Verification CI](https://github.com/infosave2007/cuscuton-cycles/actions/workflows/verify.yml/badge.svg)](https://github.com/infosave2007/cuscuton-cycles/actions/workflows/verify.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25151442.svg)](https://doi.org/10.5281/zenodo.25151442)

**Русская версия:** [README_RU.md](README_RU.md) · **Scientific Status & Audit Trail:** [docs/SCIENTIFIC_STATUS.md](docs/SCIENTIFIC_STATUS.md) · **Verification Registry:** [verification/registry.json](verification/registry.json)

**`cuscuton-cycles`** is a standalone effective field theory (EFT) and symbolic/numerical verification suite (`V1–V4`) for a **ghost-free, non-singular cyclic cosmology** structured into two explicitly separated EFT modules:
1. **Single-field Hot Big Bang limit-cycle background (`V1`–`V1c`, `V4`):** an LQC-type cuscuton bounce, an IR-screened $X > 0$ turnaround, covariant derivative reheating, and a **112-order-of-magnitude Hot Big Bang attractor**;
2. **Two-field constant-slope ekpyrotic perturbation sector (`V2`–`V3`, `V4` Sec. 3):** a Hořava–Lifshitz UV completion ($z = 2$ at $H = 0$, $z = 3$ away from $H = 0$) generating Planck-compatible $n_s$, $f_{\text{NL}}^{\text{local}}$, and $r$.

Unifying both modules inside one continuous 2-field 112-order periodic simulation remains an open task ([docs/SCIENTIFIC_STATUS.md](docs/SCIENTIFIC_STATUS.md)).

> [!IMPORTANT]
> **Scientific Boundary & Scope (`not NVG`, `calibrated vs predicted`):**
> This repository is completely independent of legacy Null-Vector Gravity (`NVG/VMF`) hadronic scales and regular black-hole phenomenology ([`regbh-bench`](https://github.com/infosave2007/regbh-bench)). The bounce scale $\rho_c$ is a free EFT parameter fixed by *Planck* observations rather than nuclear physics:
> - **Calibrated inputs:** bounce scale $E_b \in [2.75, 4.52]\times 10^{16}\,\text{GeV}$ at numerical pivot $k=0.01$ (or $[1.67, 2.75]\times 10^{16}\,\text{GeV}$ extrapolated via the derived `V4` expansion history to $k_{\text{CMB}} = 0.05\,\text{Mpc}^{-1}$ using *Planck* $A_s = 2.10\times 10^{-9}$), kinetic-coupling slope $\beta/c_{\text{ek}}$ (via $n_s \approx 0.965$), self-consistent dark-energy plateau $V_{\text{DE}}/\rho_c = \rho_{\text{DE}}^{\text{obs}}/E_b^4 = 1.09\times 10^{-112}$ at $E_b = 2.20\times 10^{16}\,\text{GeV}$, and matter fraction $f_{\text{mat}} = 1.40\times 10^{-24}$ (via $z_{\text{eq}} \approx 3414$).
> - **Genuine dynamical results & falsifiable predictions:** closed 5-cycle IR-screened Hot Big Bang attractor (`54.65` e-folds Radiation + Matter, $\dot{\Psi} > 0$ everywhere, wide-basin convergence for $\phi_0 \in [-10, +10]$), strong blue tensor tilt $n_t \approx +2.17$ with $r(k_{\text{CMB}}) \approx 7\times 10^{-58} \ll 0.036$, local non-Gaussianity $f_{\text{NL}}^{\text{local}} \in [-6.8, +0.4]$ for $A_{\text{turn}} \le 0.80$ (and at $(10.0, 1.20)$), GHz kination gravitational waves within a peak-limited **3.29-decade** $T_{\text{reh}}$ window ($T_{\text{peak}} < 0.2\,M_*$), and canonical thawing dark energy ($-0.990 \le w_0 \le -0.917$, $w_a < 0$, parametrized by plateau slope $c_{\text{de}} \in [0.5, 1.4]$, without phantom crossing).

### Contents
1. [The Core Idea in 60 Seconds: 3 Equations](#1-the-core-idea-in-60-seconds-3-equations)
2. [V4 Breakthrough: Real 112-Order Hot Big Bang Limit Cycle](#2-v4-breakthrough-real-112-order-hot-big-bang-limit-cycle)
3. [Observational Windows & Predictions](#3-observational-windows--predictions)
4. [Master Verification Ledger (`V1–V4`)](#4-master-verification-ledger-v1v4)
5. [Quick Start & Reproducible Verification](#5-quick-start--reproducible-verification)
6. [Repository Structure & Technical Reports](#6-repository-structure--technical-reports)

---

## 1. The Core Idea in 60 Seconds: 3 Equations

### Formula 1 — Non-Singular LQC-Cuscuton Bounce & Scalar-Sector ADM Stability

$$3 M_{\text{Pl}}^2 H^2 = \rho_{\text{tot}}\left(1 - \frac{\rho_{\text{tot}}}{\rho_c}\right), \qquad Q_s(K) > 0, \qquad c_s^2\Big|_{\text{unscreened massless}} \in \left[\tfrac{1}{3},\, 3\right]$$

* Derived symbolically in ADM gauge (`SymPy`, exact `0` residual against GR and [Quintin–Yoshida 2019](https://arxiv.org/abs/1911.06040)) for the scalar $\phi$ + cuscuton $\Psi$ sector ($X = -\frac{1}{2}g^{\mu\nu}\partial_\mu\Psi\partial_\nu\Psi > 0$; radiation and matter fluids enter through the background constraint while fluid perturbations are treated separately): $Q_s > 0$ holds everywhere (zero ghosts). The strict bound $c_s^2 \in [1/3, 3]$ holds only in the unscreened massless bounce limit; with scalar potentials and IR turnaround screening, $c_s^2$ dips transiently into negative Jeans windows ($\min c_s^2 = 0.320$ in `V1`, $-4.21$ in `V1b`, and $-17.39$ at the 112-order `V4` turnaround). The resulting growth per `V4` turnaround is finite but not $O(1)$: the WKB-normalized mode amplitude increases by up to `45×` (`14×` for modes with $k/aH \ge 10$ at both ends). $c_s^2 > 0$ returns when the screening transition ends; UV operators are negligible at these near-Hubble scales, and accumulation over many cycles is untested.

### Formula 2 — Two-Scale $X > 0$ Turnaround Closure + Hořava–Lifshitz UV Completion

$$f(x) = x + \delta_0\,e^{-x/x_s}, \quad x \equiv \frac{\rho_{\text{tot}}}{\rho_c}, \quad \omega^2(H=0, K \to \infty) \simeq \frac{16\,Y\,c_6}{3\,M_*^4}\,K^2 \;(z=2), \quad \omega^2(H \neq 0, K \to \infty) \simeq \frac{8\,H^2\,c_6}{M_*^4\,Y}\,K^3 \;(z=3)$$

* **Turnaround No-Go & Fix (`V1b/V2/V4`):** Pure polynomial k-essence smoothing either introduces a ghost or fails gradient stability at $H = 0$, and single-scale $X > 0$ models fail either UV stability or BBN. Two-scale IR screening ($\delta_0 = 1 > 0.5$, $x_s = 10^{-3}\,x_{\text{today}}$) is integrated directly inside the 112-order `V4` ODE, keeping $\dot{\Psi} \ge 9.85\times 10^{-116} > 0$ at every turnaround and reducing future-turnaround $G_{\text{eff}}/G_N \to 1/(1+2\delta_0) = 1/3$ while keeping screening $< 10^{-300}$ at BBN/CMB/$z=0$. In [v2_complete.py](verification/research_lqc_cuscuton_v2_complete.py), adding $(R^{(3)})^2 + (\nabla R^{(3)})^2$ in `SymPy` proves $0$ new degrees of freedom (`Qs_diff_symbolic = 0`, `C_cross_diff_symbolic = 0`), with $z = 2$ ($\omega^2 \propto K^2 = k^4$) at the exact $H = 0$ bounce/turnaround points and $z = 3$ Lifshitz scaling ($\omega^2 \propto K^3 = k^6$) away from $H = 0$.

### Formula 3 — Self-Consistent 112-Order Hot Big Bang Limit Cycle with Covariant Reheating (`V4`)

$$V(\phi + P) = V(\phi), \qquad Q_{r,m} = c_{\Gamma,\{r,m\}}\,(u^\mu\partial_\mu\phi)^4\,S\!\left(\frac{\theta}{3}\right), \qquad S(x) = \frac{x^4}{x^4 + H_{\text{sw}}^4}\,\Theta(x), \qquad \gamma_{\text{attractor}} = e^{-3\Delta N}$$

* Because the IR-screened cuscuton keeps $X > 0$ everywhere, its unit normal $u_\mu = \partial_\mu\Psi/\sqrt{2X}$ defines a strictly local covariant expansion scalar $\theta = \nabla_\mu u^\mu$ ($\theta = 3H$ on FLRW). Together with the $C^3$-smooth switch $S(\theta/3)$ (zero jump at $H = 0$), post-bounce kination dilutes $\dot{\phi}^4 \propto a^{-12}$, automatically keeping peak radiation temperature $T_{\text{peak}} = 1.20\times 10^{14}\,\text{GeV} < 0.2\,M_*$ as the scalar freezes on the Dark Energy plateau for **54.65 e-folds of genuine Radiation + Matter domination** ($z_{\text{eq}} = 3414$), then thaws, passes the IR-screened $X > 0$ turnaround, crushes anisotropic shear during ekpyrotic contraction ($\sigma^2 \propto a^{-6}$ vs. $V_{\text{ek}}$), and bounces into the next identical cycle.

---

## 2. V4 Breakthrough: Real 112-Order Hot Big Bang Limit Cycle

Using a zero-drift 5-branch IR-screened solver with `dense_output` root-finding (`DOP853` in linear $(\rho_r,\rho_m)$ at the bounce and log-density variables $(u_r, u_m)$ across the $10^{-112}$ plateau), [research_lqc_cuscuton_v4_hot_big_bang.py](verification/research_lqc_cuscuton_v4_hot_big_bang.py) integrates **5 consecutive cycles** at self-consistent vacuum hierarchy $V_{\text{DE}}/\rho_c = \rho_{\text{DE}}^{\text{obs}}/E_b^4 = 1.094\times 10^{-112}$ for $E_b = 2.20\times 10^{16}\,\text{GeV}$ ($c_{\Gamma,r} = 3\times 10^{-8}$, $f_{\text{mat}} = 1.40\times 10^{-24}$):

| Cycle | $\Delta N_{\text{total}}$ | Kination | Radiation | Matter | Hot Era (`RAD+MAT`) | Dark Energy | $T_{\text{reh}}$ (`T_peak = 1.20e14 GeV`) | $\phi_{\text{bounce}} \bmod P$ |
|---|---|---|---|---|---|---|---|---|
| 1 | `72.7459` | `8.18` | `46.93` | `7.55` | **`54.48`** | `10.60` | `4.99 × 10¹⁰ GeV` | `1.30902` |
| 2 | `70.7819` | `8.26` | `47.01` | `7.64` | **`54.66`** | `8.37` | `4.50 × 10¹⁰ GeV` | `1.30902` |
| 3 | `70.7819` | `8.26` | `47.01` | `7.64` | **`54.65`** | `8.38` | `4.50 × 10¹⁰ GeV` | `1.30902` |
| 4 | `70.7819` | `8.26` | `47.01` | `7.64` | **`54.65`** | `8.38` | `4.50 × 10¹⁰ GeV` | `1.30902` |
| 5 | **`70.7819`** | `8.26` | `47.01` | `7.64` | **`54.65`** | `8.38` | **`4.50 × 10¹⁰ GeV`** | **`1.30902`** |

* **Constraint accuracy, $X > 0$ & turnaround perturbations:** max bounce $H/\rho$ error `4.35 × 10⁻¹¹`; max turnaround handoff error `5.30 × 10⁻⁷`; min turnaround $\dot{\Psi} = 9.85 \times 10^{-116} > 0$; peak $\Omega_r \approx 1.000$, $\Omega_m = 0.9951$, $z_{\text{eq}} = 3414$. Direct 2-basis integration across the actual `V4` turnaround finds $Q_s > 0$ everywhere, with a worst-case WKB amplitude gain of `45×` per turnaround over all initial phases (`14×` for modes with $k/aH \ge 10$ at both ends). The zero-momentum solution alone reaches only $\max|\zeta_1| = 3.21$ and understates the growth.
* **Wide-basin attractor convergence:** shifting initial $\phi_0 \in \{-10, -0.4, 0, +0.4, +10\}$ or injecting $\rho_{r,0} = 10^{-4}$ locks onto the exact same limit cycle (`70.7819`, `1.30902`) by Cycle 2.
* **Peak-EFT & plateau-capture thresholds (`10`-order scan):** plateau capture with full Matter/DE eras ($> 1$ e-fold) holds for $c_{\Gamma,r} \in [10^{-8}, 3\times 10^{-2}]$, while enforcing strict $T_{\text{peak}} < 0.2\,M_* = 1.54\times 10^{14}\,\text{GeV}$ selects $c_{\Gamma,r} \le 3\times 10^{-8}$ ($T_{\text{peak}} = 2.89\times 10^{14}\,\text{GeV}$ at $10^{-6}$, $> M_*$ at $\ge 10^{-4}$); above $c_{\Gamma,r} \ge 10^{-1}$, early radiation friction traps the field before the plateau crest (`MAT = DE = 0`).

![112-Order Hot Big Bang 5-Cycle Evolution](docs/figures/hbb_5cycle_evolution.png)

![Attractor Lock and Reheating Stability Phase Diagram](docs/figures/attractor_and_reheating_phase.png)

---

## 3. Observational Windows & Predictions

| Sector | Verified Result / Window | Observational Benchmark / Test |
|---|---|---|
| **Peak-Limited EFT UV vs. BBN GW Window (`V4`)** | At $E_b = 2.20\times 10^{16}\,\text{GeV}$: strict $T_{\text{peak}} \le 0.2\,M_*$ gives $T_{\text{reh}} \in [4.91\times 10^7,\, 9.49\times 10^{10}]\,\text{GeV}$ (**`3.29` decades open**, or **`2.31` decades** at $E_b = 3.20\times 10^{16}\,\text{GeV}$) | Satisfies both BBN $\Delta N_{\text{eff}} < 0.3$ (kination GHz GWs: $f_{\text{peak}} \approx 8.83\,\text{GHz}$, $\Omega_{\text{GW}}h^2 \approx 1.89\times 10^{-10}$ at $T_{\text{reh}} = 4.50\times 10^{10}\,\text{GeV}$) and instantaneous peak temperature $T_{\text{peak}} \le 0.2\,M_* = 1.54\times 10^{14}\,\text{GeV}$ (pulsar PPN $\alpha_H < 10^{-7}$ + *GRB 090510* + *GW170817* $c_T = 1$; delayed-thermalization bound extends higher only if thermalization occurs well after the post-bounce peak). |
| **Covariant 2-Field Ekpyrotic Band (`V2–V4`)** | Allowed *Planck* $A_s$ band $E_b \in [2.75, 4.52]\times 10^{16}\,\text{GeV}$ at $k=0.01$ ($[1.67, 2.75]\times 10^{16}\,\text{GeV}$ at derived $k_{\text{CMB}}$ with $\Delta N_{\text{pivot}} \approx 56.64$), cross-checked vs. $\delta N$ (`0.92–0.95`); **`(c_ek = 10.0, A_turn = 0.80)` sweet spot:** $E_b = 2.95\times 10^{16}\,\text{GeV}$ ($1.80\times 10^{16}$ at $k_{\text{CMB}}$), **`7.4×`** (`20.0×` at $k_{\text{CMB}}$) $M_*/H_b$ margin, $f_{\text{NL}}^{\text{local}} = -0.364$ | Benchmarks: `(-4.301)` at $(6.0, 0.80)$ [`0.67σ`], `(-0.364)` at $(10.0, 0.80)$ [`0.11σ`] vs. *Planck* $-0.9 \pm 5.1$; off-band $(8.0, 1.20)$ gives $f_{\text{NL}} = +116.3$. |
| **Tensor Sector (`V2`)** | Blue tensor tilt $n_t \approx +2.17$: numerical-box $r_{\text{box}} \in [8.39\times 10^{-5},\, 9.04\times 10^{-3}]$, extrapolated **$r(k_{\text{CMB}}) \approx 7.22\times 10^{-58}$** | Falsified immediately if CMB-S4 / LiteBIRD detects standard scale-invariant inflationary $r \gtrsim 10^{-2}$. |
| **Thawing Dark Energy (`V4`)** | $w_0 \in [-0.9898, -0.9172]$, $w_a \in [-0.0162, -0.1280]$ across plateau slope $c_{\text{de}} \in [0.5, 1.4]$ | Canonical thawing parametrization without phantom crossing ($w < -1$ forbidden); deep $w_a < -0.5$ in DESI/Euclid would require extending the DE sector. |

![Observational Windows: BBN vs Horava EFT and 2-Field Band](docs/figures/observational_windows.png)

---

## 4. Master Verification Ledger (`V1–V4`)

All modules are registered in [verification/registry.json](verification/registry.json) and executed sequentially by `python verification/run_verification.py` (with runtime `require()` invariant checks immune to `python -O`, and numeric/structural JSON regression verification in `--check`):

| Module | Script & Report (RU) | Key Verified Deliverables | Status |
|---|---|---|---|
| `v1_cyclic_attractor` | [cyclic_attractor.py](verification/research_lqc_cuscuton_cyclic_attractor.py) · [Note](research_notes/LQC_CUSCUTON_CYCLIC_ATTRACTOR_RU.md) | Symbolic ADM theorem (`0` residual), `85` ($\Gamma=0$) & `79` ($\Gamma=0.008$) bounces, Bianchi I shear `0.10 -> 3.45e-14`, 2-basis bounce mode transfer | Verified |
| `v1b_turnaround_closure` | [turnaround_closure.py](verification/research_lqc_cuscuton_turnaround_closure.py) · [Note](research_notes/LQC_CUSCUTON_TURNAROUND_CLOSURE_RU.md) | $H=0$ turnaround no-go theorem, $C^\infty$ two-scale IR-screened $X > 0$ closure (`59` cycles, $c_s^2(\text{UV})=+1/3$, transient IR $\min c_s^2 = -4.21$), continuous 5-cycle mode integration | Verified |
| `v1c_deep_closure` | [deep_closure.py](verification/research_lqc_cuscuton_deep_closure.py) · [Note](research_notes/LQC_CUSCUTON_DEEP_CLOSURE_RU.md) | UV k-essence no-go, nonlinear Bianchi IX Mixmaster (`22` bounces, shear `-> 6.51e-14`), multi-$k$ ($k \in [0.01, 5.0]$) turnaround IR scaling down to $x_s = 2\times 10^{-5}$ (all 5 `k_scale` points survived without breakdown) | Verified |
| `v2_complete` | [v2_complete.py](verification/research_lqc_cuscuton_v2_complete.py) · [Note](research_notes/LQC_CUSCUTON_V2_COMPLETE_RU.md) | Genuine `SymPy` ADM+UV derivation (`0` extra DoF, $z=2$ at $H=0$, $z=3$ away from $H=0$), 73.4-e-fold vacuum cycle, covariant 2-field conversion $Q_s \to \mathcal{R}_k$ ($n_s=0.9651$, $n_t=+2.17$, $r(k_{\text{CMB}}) \approx 7.22\times 10^{-58}$), 1+1D test-field lattice ($P=4.0$) | Verified + Errata |
| `v3_observables` | [v3_observables.py](verification/research_lqc_cuscuton_v3_observables.py) · [Note](research_notes/LQC_CUSCUTON_V3_OBSERVABLES_RU.md) | Nonlinear $\delta N$ $f_{\text{NL}}^{\text{local}} = -4.3011$ (`conv = 1.14e-5`), 3+1D `16³` test-field lattice ($P=4.0$, $\rho_{\text{grad}}$ `66.2×` drop, Poisson $\Phi = 0.0913$ at $10^{-5}$ and $\Phi = 11.1$ at $10^{-3}$ without metric backreaction), $H_b < M_* < 7.70\times 10^{14}\,\text{GeV}$ window at $k=0.01$ & $k_{\text{CMB}}$ | Verified |
| `v4_hot_big_bang` | [v4_hot_big_bang.py](verification/research_lqc_cuscuton_v4_hot_big_bang.py) · [Note](research_notes/LQC_CUSCUTON_V4_HOT_BIG_BANG_RU.md) | **Self-consistent 112-order IR-screened ($X > 0$) 5-cycle HBB attractor (`54.65` e-folds Rad+Mat, $z_{\text{eq}}=3414$, $T_{\text{peak}} < 0.2\,M_*$, $C^3$ reheating gate)**, wide-basin $\phi_0 \in [-10, +10]$ lock, turnaround Jeans audit ($\min c_s^2 = -17.39$, amplitude gain up to `45×`), peak-limited $T_{\text{reh}}$ window, covariant $(c_{\text{ek}}, A_{\text{turn}})$ band vs. $\delta N$, $(w_0, w_a)$ scan | **Verified (Latest)** |

---

## 5. Quick Start & Reproducible Verification

```bash
git clone https://github.com/infosave2007/cuscuton-cycles.git
cd cuscuton-cycles
python -m pip install -r requirements.txt

# Run unit tests on shared physics kernels
python -m unittest discover -s verification -p "test_*.py" -v

# Non-mutating verification check of all 6 V1-V4 modules (writes JSON to temp dir)
python verification/run_verification.py --check

# Regenerate committed JSON artifacts in verification/
python verification/run_verification.py

# Or check only the latest V4 Hot Big Bang closure
python verification/run_verification.py --only v4_hot_big_bang --check

# Optional: regenerate figures in docs/figures/ (install requirements-figures.txt)
python -m pip install -r requirements-figures.txt
python verification/generate_figures.py
```

---

## 6. Repository Structure & Technical Reports

```text
cuscuton-cycles/
├── README.md                              # English overview & ledger
├── README_RU.md                           # Russian overview & ledger
├── CHANGELOG.md                           # Release history (v0.3.0)
├── CITATION.cff                           # Machine-readable citation metadata
├── LICENSE                                # MIT License
├── requirements.txt                       # numpy, scipy, sympy
├── requirements-figures.txt               # matplotlib (optional figure regeneration)
├── .github/workflows/verify.yml           # CI running unit tests, -O safety, figures & --check
├── docs/
│   ├── SCIENTIFIC_STATUS.md               # Provenance, audit fixes, peer-review notes & open problems
│   └── figures/                           # Generated V4 figures embedded in READMEs
│       ├── hbb_5cycle_evolution.png
│       ├── attractor_and_reheating_phase.png
│       └── observational_windows.png
├── research_notes/                        # Detailed Russian derivation & audit reports (V1-V4)
│   ├── LQC_CUSCUTON_CYCLIC_ATTRACTOR_RU.md
│   ├── LQC_CUSCUTON_TURNAROUND_CLOSURE_RU.md
│   ├── LQC_CUSCUTON_DEEP_CLOSURE_RU.md
│   ├── LQC_CUSCUTON_V2_COMPLETE_RU.md
│   ├── LQC_CUSCUTON_V3_OBSERVABLES_RU.md
│   └── LQC_CUSCUTON_V4_HOT_BIG_BANG_RU.md
└── verification/                          # Shared kernels, unit tests, SymPy/SciPy scripts & JSON
    ├── cuscuton_common.py
    ├── test_cuscuton_common.py
    ├── generate_figures.py
    ├── run_verification.py
    ├── registry.json
    ├── research_lqc_cuscuton_cyclic_attractor.{py,json}
    ├── research_lqc_cuscuton_turnaround_closure.{py,json}
    ├── research_lqc_cuscuton_deep_closure.{py,json}
    ├── research_lqc_cuscuton_v2_complete.{py,json}
    ├── research_lqc_cuscuton_v3_observables.{py,json}
    └── research_lqc_cuscuton_v4_hot_big_bang.{py,json}
```
