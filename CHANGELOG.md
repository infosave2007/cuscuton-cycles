# Changelog

All notable changes to **cuscuton-cycles** will be documented in this file.

## [Unreleased]

- **V1:** Add a symbolic control against the general-potential scalar coefficients of [Dehghani, Geshnizjani & Quintin](https://arxiv.org/abs/2503.01992), Eqs. (2.25)–(2.26). Both residuals vanish identically. No existing result changes.
- **V1b:** Derive and check symbolically a scalar system on constant-$\Psi$ slices that is equivalent to the comoving $\zeta$ equation but regular at $H=0$ and free of $\dot H$. Short waves cross the turnaround without reflection although comoving $c_s^2$ can be negative. Add a turnaround scan and a 45-cycle transfer. The earlier exclusion of $\delta_0\le1/2$ based on $c_s^2<0$ is withdrawn.
- **V4:** Report turnaround gains in the regular variables (8.5–29.5 at the first exit, instead of the coordinate-dependent 47.87) and four screening strengths. The growth persists at a similar level without the cuscuton modification and is attributed to the steep edge of $V$. Earlier values are unchanged.
- **V5 (new):** Add radiation and matter perturbations at the turnaround, measure the comoving curvature directly and evolve nonlinear plane-symmetric metric and scalar perturbations through $H=0$. The rms $\zeta$ grows by at most 1.49 on the sampled grid; all 11 nonlinear runs satisfy both constraints.
- **V6 (new):** Evolve scalar, radiation and matter perturbations through complete V4 cycles with reheating. Growing-mode $\zeta$ is not amplified and stays constant in later cycles. Add a tree-level quantum estimate at the turnaround; loops remain open.
- **V7 (new):** Estimate scalar one-loop terms, add an assumed light-field source of the primordial spectrum and compute spherical collapse on V4. The source is calibrated to $A_s$ and $n_s$ and needs damping between cycles; its dark-energy perturbation raises the CMB quadrupole by 23%, which low-multipole Planck temperature data do not exclude. The suite then had nine modules.
- **V8 (new):** Compare the model with Planck 2018, DESI DR2 and four supernova samples. With $x_s$ near the present density the inferred $w$ crosses −1 without a ghost and the cycle still closes. $\Delta\chi^2$ relative to ΛCDM is −10.2 without supernovae and −4.6 to −16.5 with them, for two fitted parameters. $x_s$ is not explained. The fits are made by `verification/likelihood/fit_v8.py` outside CI; the suite checks the recorded points. The suite then had ten modules.
- **V9 (new):** Derive the expansion law from a cuscuton action and reconstruct its potential for the whole cycle; the action does not select the law. Solve the model's perturbations in a patched CLASS 3.4.5 instead of PPF; $\Delta\chi^2$ changes by at most 0.2. Add posteriors for five data combinations and two values of $\delta_0$. With Pantheon+ at $\delta_0=1$ strong and weak screening are not distinguished. Record the closest published models. The suite now has eleven modules.
- **V4 gravitational waves (correction):** Graviton modes evolved in V8 carry 205 times the energy of the spectrum postulated in V4. Only six of the nine refitted reheating couplings satisfy $\Delta N_{\rm eff}<0.3$; the minimum $T_{\rm reh}$ is $2.7\times10^9$ GeV, not $4.9\times10^7$ GeV. The benchmark still passes. V4 numbers and figures are kept as a conditional estimate.
- **Citation:** Record the Zenodo DOI of version 0.4.0 in `CITATION.cff`. The main DOI still covers all versions.

## [0.4.0] - 2026-12-13

This section supersedes the numerical claims in the historical release notes below. See the [pre-fix audit](docs/AUDIT_2026-12-13_RU.md) and [current scientific scope](docs/SCIENTIFIC_STATUS.md). All six JSON references and the three figures have been regenerated. Version 0.3.0 below was never tagged or released; its changes ship with this version.

### Physics and numerical corrections

- **V1–V1c:** Restart transfer calculations at the bounce event, check the constraint after restart, integrate two basis states and measure negative-$c_s^2$ intervals in cosmic time. Correct the Bianchi IX shear and force normalization (23 bounces in the reference case), distinguish $P$ from $P_X$ and expand the screening scan to 45 points. The scan does not support general monotonicity.
- **Shared kernels:** Preserve accuracy when $\rho\ll x_s$, evaluate potential derivatives without exponent clipping and distinguish $3H^2/\rho$ from $d(3H^2)/d\rho$. Use a future-directed normal for expansion-only heating.
- **V2–V3:** Specify the constant-$\phi$ foliation and distinguish the two $H=0$ dispersion coefficients. Use the actual mode and bounce scale factor for the CMB pivot and report final-slice dependence. Require a validated V2 spectrum in V3. Correct the sign of the comoving-density term, compare lattice resolutions and separate input bounds from numerical tests.
- **V4 background:** Fit the field density and equality simultaneously, refit six slopes and fix the local equation-of-state intercept. Locate epochs and the radiation peak using dense output. Track the full homogeneous return state and distinguish solver failure from exhaustion of the integration interval. The recalibrated cycle gives $\Delta N=72.6770$, 54.1090 radiation + matter e-folds and $T_{\rm reh}=4.14537\times10^{10}$ GeV.
- **V4 interpretation:** Integrate an explicit conditional GW spectrum, compare two slopes and intersect the temperature bounds with the sampled cycle criteria. Recompute all 12 two-field rows with step refinement and one consistent filter. The eight points with $A_{\rm turn}\le0.8$ span $f_{\rm NL}=[-6.807,+5.672]$.
- **V4 refitted couplings:** Refit $V_{\rm DE}$ and $f_{\rm mat}$ at 11 reheating couplings instead of testing only whether fixed inputs keep their calibration. Nine pass, $c_{\Gamma,r}=3\times10^{-11}$–$8\times10^{-8}$, $T_{\rm reh}=2.33\times10^8$–$8.65\times10^{10}$ GeV.
- **V4 return map:** Add 13 starts across the field period and a local displacement test. A phase shift of 0.3 falls below $10^{-6}$ in one cycle. New JSON keys: `period_coverage_runs`, `local_return_map`, `refitted_coupling_scan`.
- **V4 turnaround:** Keep the background fluid densities, measure the constraint and integrate both scalar basis solutions. The largest sampled instantaneous singular value is 47.87, not an asymptotic WKB gain. Endpoint adiabaticity, exit-time sensitivity and missing perturbation sectors are explicit.

### Verification and artifacts

- `--check` rejects nonfinite numbers, duplicate keys, type or counter changes, missing tests and incorrect module artifacts. Tiny physical values use relative comparisons; named residuals have explicit limits. Optimized Python flags propagate to child processes.
- Stage all outputs in a fresh directory, respect `CUSCUTON_OUTPUT_DIR` for publication and avoid publishing solver results when another selected module fails. Filtered V3 runs use the repository V2 reference.
- Add tests for event accuracy, return-state drift, grid and scale conventions, integral normalization and failure paths. Add a hashed Python 3.12 lock, a separate compatibility job, and PNG provenance checks before and after plotting.
- **Artifact compatibility:** Several keys and meanings changed. `frac_time_cs2_negative` is a time fraction; `N_contraction` now covers the entire contraction; `instantaneous_gain` is endpoint dependent. V3 requires V2 spectrum schema 2. Do not mix pre- and post-audit JSON files.

## [0.3.0] - 2026-12-13

### Changed & Fixed (Independent Audit Remediation)
- **Peak-temperature EFT limit & self-consistent `V4` hierarchy:** Updated `V4` benchmark to self-consistent $E_b = 2.20\times 10^{16}\,\text{GeV}$, $V_{\text{DE}}/\rho_c = \rho_{\text{DE}}^{\text{obs}}/E_b^4 = 1.094\times 10^{-112}$, $c_{\Gamma,r} = 3\times 10^{-8}$, and $f_{\text{mat}} = 1.40\times 10^{-24}$ ($z_{\text{eq}} = 3413.6$, `54.65` e-folds Rad+Mat, wide-basin attractor lock tested across $\phi_0 \in [-10, +10]$). Capping the instantaneous post-bounce radiation peak $T_{\text{peak}} = 1.201\times 10^{14}\,\text{GeV} < 0.2\,M_* = 1.54\times 10^{14}\,\text{GeV}$ yields a strict **3.29-decade** $(E_b, T_{\text{reh}})$ window at $2.20\times 10^{16}\,\text{GeV}$ (**2.31 decades** at $3.20\times 10^{16}\,\text{GeV}$), alongside peak diagnostics `T_peak_GeV` and `peak_below_0p2_Mstar` across the phase scan.
- **V4 turnaround perturbation audit & honest $c_s^2$ scope:** Added direct 2-basis scalar perturbation integration across `V4`'s 112-order screened turnaround (`Q_s > 0`, transient IR Jeans dip to $\min c_s^2 = -17.39$, bounded amplification $\max|\zeta_1| = 3.21$ at $k/H_{e2}=500$ and $\le 1.00$ turnaround-normalized). Clarified that $c_s^2 \in [1/3, 3]$ holds only in the unscreened massless bounce limit ($\min c_s^2 = 0.320$ in `V1`, $-4.21$ in `V1b`), and ADM symbolic proofs omit explicit fluid perturbations.
- **Genuine SymPy ADM+UV derivation (`z=2` at `H=0` vs `z=3` away from `H=0`):** Replaced the hardcoded UV dispersion law in `V2` with an explicit 2nd-order `SymPy` ADM+UV derivation (`Qs_diff_symbolic = 0`, `C_cross_diff_symbolic = 0`), distinguishing $\omega^2 \propto K^2 = k^4$ ($z=2$, coeff $\frac{16 Y c_6}{3 M_*^4}$) at $H=0$ from $\omega^2 \propto K^3 = k^6$ ($z=3$, coeff $\frac{8 H^2 c_6}{M_*^4 Y}$) away from $H=0$.
- **Derived CMB pivot & explicit two-module architecture:** Derived $\ln(k_b/k_{\text{CMB}}) \approx 60.0$ ($\Delta N_{\text{pivot}} \approx 56.64$, $r(k_{\text{CMB}}) \approx 7.2\times 10^{-58}$) dynamically via `compute_cmb_pivot_efolds()` in `cuscuton_common.py`, and separated the 1-field periodic HBB cycle from the 2-field constant-slope ekpyrotic perturbation sector upfront in all docs.
- **Verification hardening & minor fixes:** Replaced all `assert` statements across all 6 modules and `run_verification.py` with `require()` (active under `python -O`), added numeric/structural JSON regression comparison in `run_verification.py --check`, added `axes=(0,1,2)` to all `irfftn` calls in `V3`, added `requirements-figures.txt`, noted `V3` $\Phi = 11.10$ at `amp = 1e-3` and `V1c` curvature-scan survival, and extended CI (`.github/workflows/verify.yml`) with `-O` and figure-generation checks.

## [0.2.0] - 2026-12-13

### Changed
- Extracted shared physics kernels and non-mutating I/O routing into `verification/cuscuton_common.py` and added unit tests in `verification/test_cuscuton_common.py`.
- Added `--check` mode to `verification/run_verification.py` (writes outputs to a temporary directory without dirtying tracked JSONs) and updated CI (`.github/workflows/verify.yml`) to run unit tests + `--check`.
- Integrated two-scale $C^\infty$ IR turnaround screening ($X > 0$, $\dot{\Psi}_{\text{turn}} \ge 9.02\times 10^{-116}$) and a $C^3$-smooth covariant foliation reheating gate $S(\theta/3)$ ($\theta = \nabla_\mu u^\mu = 3H$) directly into the 112-order 5-branch `V4` solver, with `dense_output` + `brentq` root-finding for $z_{\text{eq}} \approx 3384$ and CPL $(w_0, w_a)$.
- Upgraded `V2` and `V4` 2-field linear perturbations to covariant canonical $Q_s = N_I Q^I$ (including $W_{NN}$ and field-space Ricci curvature $R_{\text{fs}}$), cross-checked against $\delta N$ (`cov/dN = 0.920–0.955`), and added explicit CMB-pivot extrapolation ($r(k_{\text{CMB}}) \approx 4.52\times 10^{-53}$).
- Expanded `V1c` turnaround IR scaling to multi-$k$ ($k \in [0.01, 5.0]$) down to $x_s = 2\times 10^{-5}$, fixed `V3` amplitude-dependent `poisson_note` and BBN wording, and removed dead code in `V4`.
- Added `verification/generate_figures.py` and 3 figures in `docs/figures/` embedded into `README.md` / `README_RU.md`, plus preemptive peer-review clarifications in `docs/SCIENTIFIC_STATUS.md`.

## [0.1.0] - 2026-12-12

### Added
- Standalone `cuscuton-cycles` repository decoupled cleanly from legacy `NVG` / `VMF` scales and black-hole phenomenology (`regbh-bench`).
- Full `V1–V4` reproducible symbolic (`SymPy`) and numerical (`SciPy`) verification suite (`6/6` modules via `python verification/run_verification.py`).
- Bilingual `README.md` / `README_RU.md`, `docs/SCIENTIFIC_STATUS.md`, `CITATION.cff`, MIT `LICENSE`, and GitHub Actions CI (`.github/workflows/verify.yml`).
