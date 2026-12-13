# Screened LQC-Cuscuton Cyclic Cosmology (`cuscuton-cycles`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-green.svg)](https://python.org)
[![Verification CI](https://github.com/infosave2007/cuscuton-cycles/actions/workflows/verify.yml/badge.svg)](https://github.com/infosave2007/cuscuton-cycles/actions/workflows/verify.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25151442.svg)](https://doi.org/10.5281/zenodo.25151442)

**Русская версия:** [README_RU.md](README_RU.md) · **Scientific Status & Audit Trail:** [docs/SCIENTIFIC_STATUS.md](docs/SCIENTIFIC_STATUS.md) · **Verification Registry:** [verification/registry.json](verification/registry.json)

**`cuscuton-cycles`** is a standalone effective field theory (EFT) and symbolic/numerical verification suite (`V1–V4`) for a **ghost-free, non-singular cyclic cosmology** combining an LQC-type cuscuton bounce, an infrared-screened $X > 0$ turnaround, a $z = 3$ Hořava–Lifshitz UV completion, covariant two-field ekpyrotic perturbations, and a **112-order-of-magnitude Hot Big Bang limit-cycle attractor**.

> [!IMPORTANT]
> **Scientific Boundary & Scope (`not NVG`, `calibrated vs predicted`):**
> This repository is completely independent of legacy Null-Vector Gravity (`NVG/VMF`) hadronic scales and regular black-hole phenomenology ([`regbh-bench`](https://github.com/infosave2007/regbh-bench)). The bounce scale $\rho_c$ is a free EFT parameter fixed by *Planck* observations rather than nuclear physics:
> - **Calibrated inputs:** bounce scale $E_b \in [2.75, 4.52]\times 10^{16}\,\text{GeV}$ at numerical pivot $k=0.01$ (or $[1.75, 2.88]\times 10^{16}\,\text{GeV}$ extrapolated to $k_{\text{CMB}}$ via $A_s = 2.10\times 10^{-9}$), kinetic-coupling slope $\beta/c_{\text{ek}}$ (via $n_s \approx 0.965$), dark-energy plateau $V_{\text{DE}} = 10^{-112}\,\rho_c$, and matter fraction $f_{\text{mat}} = 1.10\times 10^{-24}$ (via $z_{\text{eq}} \approx 3384$).
> - **Genuine dynamical results & falsifiable predictions:** closed 5-cycle IR-screened Hot Big Bang attractor (`56.62` e-folds Radiation + Matter, $\dot{\Psi} > 0$ everywhere, $e^{-3\Delta N}$ initial-condition erasure), strong blue tensor tilt $n_t \approx +2.17$ with $r(k_{\text{CMB}}) \approx 4.5\times 10^{-53} \ll 0.036$, local non-Gaussianity $f_{\text{NL}}^{\text{local}} \in [-6.8, +0.4]$ for $A_{\text{turn}} \le 0.80$ (and at $(10.0, 1.20)$), GHz kination gravitational waves within a two-sided $T_{\text{reh}}$ window, and canonical thawing dark energy ($-0.993 \le w_0 \le -0.942$, $w_a < 0$, no phantom crossing).

### Contents
1. [The Core Idea in 60 Seconds: 3 Equations](#1-the-core-idea-in-60-seconds-3-equations)
2. [V4 Breakthrough: Real 112-Order Hot Big Bang Limit Cycle](#2-v4-breakthrough-real-112-order-hot-big-bang-limit-cycle)
3. [Observational Windows & Predictions](#3-observational-windows--predictions)
4. [Master Verification Ledger (`V1–V4`)](#4-master-verification-ledger-v1v4)
5. [Quick Start & Reproducible Verification](#5-quick-start--reproducible-verification)
6. [Repository Structure & Technical Reports](#6-repository-structure--technical-reports)

---

## 1. The Core Idea in 60 Seconds: 3 Equations

### Formula 1 — Non-Singular LQC-Cuscuton Bounce & Exact ADM Stability

$$3 M_{\text{Pl}}^2 H^2 = \rho_{\text{tot}}\left(1 - \frac{\rho_{\text{tot}}}{\rho_c}\right), \qquad Q_s(K) > 0, \qquad c_s^2 \in \left[\tfrac{1}{3},\, 3\right] > 0$$

* Derived symbolically in ADM gauge (`SymPy`, exact `0` residual against GR and [Quintin–Yoshida 2019](https://arxiv.org/abs/1911.06040)): an arbitrary scalar potential $V(\phi)$ with radiation/matter plus a cuscuton scalar $\Psi$ ($X = -\frac{1}{2}g^{\mu\nu}\partial_\mu\Psi\partial_\nu\Psi > 0$) replaces the Big Bang singularity with a ghost-free bounce at $\rho_{\text{tot}} = \rho_c$.

### Formula 2 — Two-Scale $X > 0$ Turnaround Closure + $z = 3$ Hořava–Lifshitz UV Completion

$$f(x) = x + \delta_0\,e^{-x/x_s}, \qquad x \equiv \frac{\rho_{\text{tot}}}{\rho_c}, \qquad \lim_{K \to \infty}\frac{\omega^2(H=0, K)}{K^2} = \frac{32\,Y\,c_6}{3\,M_*^4} > 0$$

* **Turnaround No-Go & Fix (`V1b/V2/V4`):** Pure polynomial k-essence smoothing either introduces a ghost or fails gradient stability at $H = 0$, and single-scale $X > 0$ models fail either UV stability or BBN. Two-scale IR screening ($\delta_0 = 1 > 0.5$, $x_s = 10^{-3}\,x_{\text{today}}$) is integrated directly inside the 112-order `V4` ODE, keeping $\dot{\Psi} \ge 9.02\times 10^{-116} > 0$ at every turnaround, reducing future-turnaround $G_{\text{eff}}/G_N \to 1/(1+2\delta_0) = 1/3$ while keeping screening $< 10^{-300}$ at BBN/CMB/$z=0$, and adding $(R^{(3)})^2 + (\nabla R^{(3)})^2$ yields $0$ new degrees of freedom with $z=3$ UV stability.

### Formula 3 — 112-Order Hot Big Bang Limit Cycle with Covariant Smooth Reheating (`V4`)

$$V(\phi + P) = V(\phi), \qquad Q_{r,m} = c_{\Gamma,\{r,m\}}\,(u^\mu\partial_\mu\phi)^4\,S\!\left(\frac{\theta}{3}\right), \qquad S(x) = \frac{x^4}{x^4 + H_{\text{sw}}^4}\,\Theta(x), \qquad \gamma_{\text{attractor}} = e^{-3\Delta N}$$

* Because the IR-screened cuscuton keeps $X > 0$ everywhere, its unit normal $u_\mu = \partial_\mu\Psi/\sqrt{2X}$ defines a strictly local covariant expansion scalar $\theta = \nabla_\mu u^\mu$ ($\theta = 3H$ on FLRW). Together with the $C^3$-smooth switch $S(\theta/3)$ (zero jump at $H = 0$), post-bounce kination dilutes $\dot{\phi}^4 \propto a^{-12}$, automatically shutting off reheating below $M_*$ as the scalar freezes on the Dark Energy plateau for **56.62 e-folds of genuine Radiation + Matter domination** ($z_{\text{eq}} = 3384$), then thaws, passes the IR-screened $X > 0$ turnaround, crushes anisotropic shear during ekpyrotic contraction ($\sigma^2 \propto a^{-6}$ vs. $V_{\text{ek}}$), and bounces into the next identical cycle.

---

## 2. V4 Breakthrough: Real 112-Order Hot Big Bang Limit Cycle

Using a zero-drift 5-branch IR-screened solver with `dense_output` root-finding (`DOP853` in linear $(\rho_r,\rho_m)$ at the bounce and log-density variables $(u_r, u_m)$ across the $10^{-112}$ plateau), [research_lqc_cuscuton_v4_hot_big_bang.py](verification/research_lqc_cuscuton_v4_hot_big_bang.py) integrates **5 consecutive cycles** at physical vacuum hierarchy $V_{\text{DE}}/\rho_c = 10^{-112}$:

| Cycle | $\Delta N_{\text{total}}$ | Kination | Radiation | Matter | Hot Era (`RAD+MAT`) | Dark Energy | $T_{\text{reh}}$ (at $E_b=3.2\times 10^{16}$ GeV) | $\phi_{\text{bounce}} \bmod P$ |
|---|---|---|---|---|---|---|---|---|
| 1 | `80.2521` | `6.51` | `48.96` | `7.41` | **`56.37`** | `17.88` | `9.16 × 10¹¹ GeV` | `1.30902` |
| 2 | `78.0517` | `6.56` | `48.91` | `7.80` | **`56.71`** | `15.30` | `8.58 × 10¹¹ GeV` | `1.30902` |
| 3 | `78.0517` | `6.55` | `48.91` | `7.71` | **`56.62`** | `15.39` | `8.58 × 10¹¹ GeV` | `1.30902` |
| 4 | `78.0517` | `6.55` | `48.91` | `7.71` | **`56.62`** | `15.39` | `8.58 × 10¹¹ GeV` | `1.30902` |
| 5 | **`78.0517`** | `6.55` | `48.91` | `7.71` | **`56.62`** | `15.39` | **`8.58 × 10¹¹ GeV`** | **`1.30902`** |

* **Constraint accuracy & $X > 0$:** max bounce $H/\rho$ error `4.35 × 10⁻¹¹`; max turnaround handoff error `5.74 × 10⁻⁷`; min turnaround $\dot{\Psi} = 9.02 \times 10^{-116} > 0$; peak $\Omega_r \approx 1.000$, $\Omega_m = 0.9951$, $z_{\text{eq}} = 3384$.
* **Attractor convergence:** shifting initial $\phi_0 \in \{-0.4, 0, +0.4\}$ or injecting $\rho_{r,0} = 10^{-4}$ locks onto the exact same limit cycle (`78.0517`, `1.30902`) by Cycle 2.
* **Reheating plateau-capture threshold (`10`-order scan):** cycles capture the Dark Energy plateau with full Matter/DE eras ($> 1$ e-fold) for $c_{\Gamma,r} \in [10^{-8}, 3\times 10^{-2}]$ ($T_{\text{reh}} \in [2.65\times 10^{10}, 2.21\times 10^{15}]\,\text{GeV}$); above $c_{\Gamma,r} \ge 10^{-1}$ ($T_{\text{reh}} \ge 4.74\times 10^{15}\,\text{GeV}$), early radiation friction traps the field before the plateau crest (`MAT = DE = 0`).

![112-Order Hot Big Bang 5-Cycle Evolution](docs/figures/hbb_5cycle_evolution.png)

![Attractor Lock and Reheating Stability Phase Diagram](docs/figures/attractor_and_reheating_phase.png)

---

## 3. Observational Windows & Predictions

| Sector | Verified Result / Window | Observational Benchmark / Test |
|---|---|---|
| **EFT UV vs. BBN GW Window (`V4`)** | At $E_b = 3.2\times 10^{16}\,\text{GeV}$: $T_{\text{reh}} \in [2.20\times 10^8,\, 1.54\times 10^{14}]\,\text{GeV}$ (**`5.85` decades open**) | Satisfies both BBN $\Delta N_{\text{eff}} < 0.3$ (kination GHz GWs: $f_b \approx 5.18\,\text{GHz}$, $\Omega_{\text{GW}}h^2 \approx 2.23\times 10^{-11}$ at $T_{\text{reh}}=10^{12}\,\text{GeV}$) and thermal EFT $T_{\text{reh}} < M_* < 7.70\times 10^{14}\,\text{GeV}$ (pulsar PPN $\alpha_H < 10^{-7}$ + *GRB 090510* $M_* \ge 10^{11}\,\text{GeV}$ + *GW170817* $c_T = 1$). |
| **Covariant 2-Field Ekpyrotic Band (`V2–V4`)** | Allowed *Planck* $A_s$ band $E_b \in [2.75, 4.52]\times 10^{16}\,\text{GeV}$ at $k=0.01$ ($[1.75, 2.88]\times 10^{16}\,\text{GeV}$ at $k_{\text{CMB}}$), cross-checked vs. $\delta N$ (`0.92–0.95`); **`(c_ek = 10.0, A_turn = 0.80)` sweet spot:** $E_b = 2.95\times 10^{16}\,\text{GeV}$ ($1.88\times 10^{16}$ at $k_{\text{CMB}}$), **`7.4×`** (`18.4×` at $k_{\text{CMB}}$) $M_*/H_b$ margin, $f_{\text{NL}}^{\text{local}} = -0.364$ | Benchmarks: `(-4.301)` at $(6.0, 0.80)$ [`0.67σ`], `(-0.364)` at $(10.0, 0.80)$ [`0.11σ`] vs. *Planck* $-0.9 \pm 5.1$; off-band $(8.0, 1.20)$ gives $f_{\text{NL}} = +116.3$. |
| **Tensor Sector (`V2`)** | Blue tensor tilt $n_t \approx +2.17$: numerical-box $r_{\text{box}} \in [8.39\times 10^{-5},\, 9.04\times 10^{-3}]$, extrapolated **$r(k_{\text{CMB}}) \approx 4.52\times 10^{-53}$** | Falsified immediately if CMB-S4 / LiteBIRD detects standard scale-invariant inflationary $r \gtrsim 10^{-2}$. |
| **Thawing Dark Energy (`V4`)** | $w_0 \in [-0.9926, -0.9419]$, $w_a \in [-0.0117, -0.0896]$ for $c_{\text{de}} \in [0.5, 1.4]$ | Canonical thawing without phantom crossing ($w < -1$ forbidden); deep $w_a < -0.5$ in DESI/Euclid would require extending the DE sector. |

![Observational Windows: BBN vs Horava EFT and 2-Field Band](docs/figures/observational_windows.png)

---

## 4. Master Verification Ledger (`V1–V4`)

All modules are registered in [verification/registry.json](verification/registry.json) and executed sequentially by `python verification/run_verification.py`:

| Module | Script & Report (RU) | Key Verified Deliverables | Status |
|---|---|---|---|
| `v1_cyclic_attractor` | [cyclic_attractor.py](verification/research_lqc_cuscuton_cyclic_attractor.py) · [Note](research_notes/LQC_CUSCUTON_CYCLIC_ATTRACTOR_RU.md) | Symbolic ADM theorem (`0` residual), `85` ($\Gamma=0$) & `79` ($\Gamma=0.008$) bounces, Bianchi I shear `0.10 -> 3.45e-14`, 2-basis bounce mode transfer | Verified |
| `v1b_turnaround_closure` | [turnaround_closure.py](verification/research_lqc_cuscuton_turnaround_closure.py) · [Note](research_notes/LQC_CUSCUTON_TURNAROUND_CLOSURE_RU.md) | $H=0$ turnaround no-go theorem, $C^\infty$ two-scale IR-screened $X > 0$ closure (`59` cycles, $c_s^2(\text{UV})=+1/3$), continuous 5-cycle mode integration | Verified |
| `v1c_deep_closure` | [deep_closure.py](verification/research_lqc_cuscuton_deep_closure.py) · [Note](research_notes/LQC_CUSCUTON_DEEP_CLOSURE_RU.md) | UV k-essence no-go, nonlinear Bianchi IX Mixmaster (`22` bounces, shear `-> 6.51e-14`), multi-$k$ ($k \in [0.01, 5.0]$) turnaround IR scaling down to $x_s = 2\times 10^{-5}$ | Verified |
| `v2_complete` | [v2_complete.py](verification/research_lqc_cuscuton_v2_complete.py) · [Note](research_notes/LQC_CUSCUTON_V2_COMPLETE_RU.md) | $z=3$ Hořava–Lifshitz UV completion (`0` ghosts), 73.4-e-fold vacuum cycle, covariant 2-field conversion $Q_s \to \mathcal{R}_k$ ($n_s=0.9651$, $n_t=+2.17$, $r(k_{\text{CMB}}) \sim 10^{-53}$), 1+1D test-field lattice ($P=4.0$) | Verified + Errata |
| `v3_observables` | [v3_observables.py](verification/research_lqc_cuscuton_v3_observables.py) · [Note](research_notes/LQC_CUSCUTON_V3_OBSERVABLES_RU.md) | Nonlinear $\delta N$ $f_{\text{NL}}^{\text{local}} = -4.3011$ (`conv = 1.14e-5`), 3+1D `16³` lattice ($P=4.0$, $\rho_{\text{grad}}$ `66.2×` drop, test-field $\Phi = 0.0913$ at $10^{-5}$), $H_b < M_* < 7.70\times 10^{14}\,\text{GeV}$ window at $k=0.01$ & $k_{\text{CMB}}$ | Verified |
| `v4_hot_big_bang` | [v4_hot_big_bang.py](verification/research_lqc_cuscuton_v4_hot_big_bang.py) · [Note](research_notes/LQC_CUSCUTON_V4_HOT_BIG_BANG_RU.md) | **112-order IR-screened ($X > 0$) 5-cycle HBB attractor (`56.62` e-folds Rad+Mat, $z_{\text{eq}}=3384$, $C^3$ reheating gate)**, initial-shift lock, 10-order reheating threshold, covariant $(c_{\text{ek}}, A_{\text{turn}})$ band cross-checked vs. $\delta N$, dense $(w_0, w_a)$ | **Verified (Latest)** |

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

# Optional: regenerate figures in docs/figures/ (requires matplotlib)
python verification/generate_figures.py
```

---

## 6. Repository Structure & Technical Reports

```text
cuscuton-cycles/
├── README.md                              # English overview & ledger
├── README_RU.md                           # Russian overview & ledger
├── CHANGELOG.md                           # Release history (v0.2.0)
├── CITATION.cff                           # Machine-readable citation metadata
├── LICENSE                                # MIT License
├── requirements.txt                       # numpy, scipy, sympy
├── .github/workflows/verify.yml           # GitHub Actions CI running unit tests + --check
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
