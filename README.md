# Screened LQC-Cuscuton Cyclic Cosmology (`cuscuton-cycles`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-green.svg)](https://python.org)
[![Verification CI](https://github.com/infosave2007/cuscuton-cycles/actions/workflows/verify.yml/badge.svg)](https://github.com/infosave2007/cuscuton-cycles/actions/workflows/verify.yml)
[![Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25151442.svg)](https://doi.org/10.5281/zenodo.25151442 "Software DOI · all versions")

**Русская версия:** [README_RU.md](README_RU.md) · **Scientific Status & Audit Trail:** [docs/SCIENTIFIC_STATUS.md](docs/SCIENTIFIC_STATUS.md) · **Verification Registry:** [verification/registry.json](verification/registry.json)

**Preprint on Zenodo:** [Does Radiation Build Up in a Cyclic Universe? Simulating 50 Cycles of Expansion and Contraction](https://zenodo.org/records/25783898)

Oleg Kirichenko (2026) · [DOI: 10.5281/zenodo.25783898](https://doi.org/10.5281/zenodo.25783898) · [PDF](output/pdf/Cuscuton_Fifty_Cycles.pdf) · [Source, figures and data](output/pdf/) · Paper and figures: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

This repository contains eleven reproducible calculations in cyclic cosmology. The **V4 benchmark** follows five consecutive cycles of a homogeneous model with radiation and matter. After the first transient, the net change in $\ln a$ and the bounce phase repeat to numerical tolerance. This is not a proof of a global attractor or stability under inhomogeneous perturbations.

There are **two distinct models**. A periodic scalar drives the Hot Big Bang background in V4. A separate two-field potential is used for conversion estimates in V2, V3 and section 3 of V4. No simulation evolves both together. The EFT scale $\rho_c=E_b^4$ is a free input, independent of legacy NVG/VMF scales.

[Changes since the audit](CHANGELOG.md#040---2026-12-13) · [Original audit (Russian)](docs/AUDIT_2026-12-13_RU.md) · [V4 results](verification/research_lqc_cuscuton_v4_hot_big_bang.json)

**Radiation budget.** The benchmark gives 0.312 from gravitons and φ quanta, or 0.321 including the optional χ field, exceeding the project's 0.3 cut. At lower bounce energy a conditional refit gives **about 0.027**. Three solvers now track the same candidate cycle, but the reheating response misses the original tolerance. The benchmark is unchanged. [Scope](docs/SCIENTIFIC_STATUS.md) · [Results and reproduction steps in Russian](docs/RADIATION_RESULTS_RU.md).

**Comparison with vmf.** Two other points selected from 91 archived rows pass the original response test. At 1.5 × 10¹⁶ GeV and coupling 3 × 10⁻⁷, reintegrating 176 modes gives ΔN_eff ≈ 0.006945. At this point a separate conditional Planck + DESI test finds a +0.25 or +0.43 shift in χ² from unmodulated quanta. Both fitted backgrounds reach another bounce after roughly doubling the matter source; perturbations were not evolved through these new cycles. [Scope and results](docs/SCIENTIFIC_STATUS.md#vmf-comparison) · [Grid comparison](docs/VMF_INTERSECTIONS_RU.md) · [Joint test in Russian](docs/JOINT_RADIATION_RU.md).

**E1_1 with the V9 equations.** At fixed fit parameters, including the field perturbation from modulated reheating removes the apparent strong-screening advantage on Planck + DESI. The weak branch scores better than the fixed ΛCDM reference on each supernova sample separately, not on Planck + DESI alone. These are not posterior constraints. [Results and limitations](docs/E1_V9_RESULTS_RU.md).

**Weak E1_1 refit.** Seven V9 parameters were fitted for each of five data combinations. At the new Planck + DESI profile, three cycles with discrete energy transfer at the bounces give ΔN_eff ≈ 0.00694 without a build-up of radiation. This is a finite numerical check, not a stability proof. [Results in Russian](docs/E1_WEAK_FIT_RU.md) · [Scope](docs/SCIENTIFIC_STATUS.md#weak-e1_1-refit).

**Fifty-cycle tests (E1_1).** In five separate runs of 50 cycles each, the extra radiation fraction did not build up. At modified screening scales 18 sampled points pass the original local and V5 tests, but changing the initial perturbations changes the verdict. [Scope and limitations](docs/SCIENTIFIC_STATUS.md#e1_1-50-cycle-experiments) · [Detailed report in Russian](docs/E1_STABILITY_RU.md).

## Reproduce the results

From the repository root, using Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: --require-hashes -r requirements-locked.txt
python -m pip check
python verification/run_verification.py --check
```

`--check` runs unit tests and all eleven calculations in a temporary directory. It compares results to the working tree's JSON references without overwriting them. Allow several minutes. A filtered `--only` run skips unit tests; running V3 alone requires the V2 reference, and V8 the V4 reference.

```bash
python -m unittest discover -s verification -p 'test_*.py' -v
python -O verification/run_verification.py --only v1_cyclic_attractor --check
python verification/run_verification.py --only v4_hot_big_bang --check
```

**Updating references is a separate operation.** Running `python verification/run_verification.py` without `--check` replaces JSON files after all selected solvers succeed. Set `CUSCUTON_OUTPUT_DIR` to write a separate copy. After updating in-tree references, run `MPLBACKEND=Agg python verification/generate_figures.py`. Each PNG records the source V4 JSON's SHA-256. For a compatibility run, install [solver requirements](requirements.txt) and [figure requirements](requirements-figures.txt) instead of the lock file.

## V4 background

In dimensionless units, the source density $\rho$ is a nonlinear function of $x$:

$$\rho(x)=x+2\delta_0 x_s(1-e^{-x/x_s}),\qquad 3H^2=x(1-x).$$

The bounce occurs at $x=1$ and the expansion-to-contraction turnaround at $x=0$. With $\delta_0=1$ and $x_s=10^{-3}x_0$, the present static ratio $3H^2/\rho\simeq0.998004$ differs from $d(3H^2)/d\rho\simeq1$. Both tend to $1/3$ as $x\to0$. Neither measures a local Newton constant.

For $\dot\Psi>0$ the future-directed normal is $u_\mu=-\partial_\mu\Psi/\sqrt{2X}$, where $X=-\partial_\mu\Psi\,\partial^\mu\Psi/2$. On FLRW, $\nabla_\mu u^\mu=3H$. The radiation and matter sources $Q_i=c_{\Gamma,i}\dot\phi^4 S(H)$ operate only during expansion: $S(H)=H^4/(H^4+H_{\rm sw}^4)$ for $H>0$ and zero otherwise.

**Calibration.** At $E_b=2.20\times10^{16}$ GeV, $c_{\Gamma,r}=3\times10^{-8}$ and $c_{\rm de}=1.3$, the potential amplitude $V_{\rm DE}/\rho_c=1.15714313\times10^{-111}$ and injection ratio $f_{\rm mat}=2.52529848\times10^{-24}$ are fitted to the physical field density at the post-equality $\Omega_\phi=0.69$ crossing and to $z_{\rm eq}=3413.6$. The potential amplitude is **not** today's field density.

| Quantity | Cycle 1 | Cycle 5 |
|---|---:|---:|
| Bounce-to-bounce $\Delta\ln a$ | 74.67712 | 72.67701 |
| Radiation + matter, e-folds | 53.87697 | 54.10896 |
| $z_{\rm eq}$ | 2562.88 | 3413.60 |
| $\rho_{\phi,0}/\rho_c$ | $2.965\times10^{-112}$ | $1.094\times10^{-112}$ |
| $T_{\rm reh}$ at $\Omega_r=1/2$, GeV | $4.520\times10^{10}$ | $4.145\times10^{10}$ |
| Peak temperature, GeV | $1.255\times10^{14}$ | $1.202\times10^{14}$ |

Both temperatures use the **radiation density** and assume prompt thermalization. Radiation and matter dominate for 46.256 and 7.853 e-folds respectively on cycle 5. By cycle 3 the seven tested starts agree within tolerance in bounce phase, field velocity, both fluid densities and net expansion. For $\phi_0=-1.31$, the net first-cycle growth is **negative**. Thirteen further starts spread over the full field period ($\dot\phi>0$, no initial fluids) reach the same cycle. Near the cycle, a phase displacement of 0.3 shrinks to below $10^{-6}$ after one bounce-to-bounce map. This is a numerical test of sampled states, not a proof of a global attractor.

![Five cycles: densities and changes in the dominant component](docs/figures/hbb_5cycle_evolution.png)

![Initial-state dependence and sampled reheating couplings](docs/figures/attractor_and_reheating_phase.png)

## Interpretation and limitations

- **Turnaround.** The negative comoving $c_s^2$ (down to −20.07) is not a gradient instability: on uniform-expansion slices the same mode obeys equations regular at $H=0$, and short waves cross without amplification. V5 adds radiation and matter perturbations. Through the V4 turnaround the rms comoving curvature $\zeta$ grows by at most 1.55 along the sampled paths (before $H=0$) and falls for short waves. The V4 gain of up to 29.8 is growth of the canonical normalization on the steep edge of $V$, present also without the cuscuton. Nonlinear plane-symmetric runs with density spreads up to 66% of the kinetic energy cross $H=0$ with both constraints below $2\times10^{-9}$. General 3D geometry remains open.
- **Complete cycles.** V6 evolves linear perturbations from bounce to bounce with reheating. Growing-mode $\zeta$ is not amplified for the six sampled modes and stays constant in the later cycles tested. The standard radiation- and matter-era potentials are recovered. A tree-level estimate finds no strong coupling at the turnaround as $\delta_0\to0$. However, scales with $k>30k_0$ were above the reduced Planck mass at the previous bounce. The single-scalar model does not explain the origin of observed fluctuations.
- **Spectrum source (assumed extension).** V7 adds a light field whose kinetic factor follows the V4 trough. Its tilt is $n_s=0.986$ before tuning; 0.965 needs a 1% change in the exponent, and the observed amplitude needs a modulation $g=0.36$. Its kinetic factor must reach 1 smoothly before the bounce: smoothed over two units of $\phi$ it adds $\Delta N_{\rm eff}=0.009$, with a kink about 0.33 on the sampled grid. The extension also needs damping between cycles and perturbs dark energy on superhorizon scales. This raises the CMB quadrupole by 23%, well within cosmic variance, so low-multipole Planck temperature data neither exclude nor favour it. With the calibrated spectrum $\sigma_8=0.83$.
- **Non-Gaussianity.** At eight grid points with $A_{\rm turn}\le0.8$, the single-source $\delta N$ estimate of $f_{\rm NL}^{\rm local}$ ranges from −6.807 to +5.672. At $(c_{\rm ek},A_{\rm turn})=(8,1.2)$ it reaches +116.31. The grid cannot establish a continuous allowed region.
- **CMB normalization.** V2 uses the actual nearest mode $k=0.00974288$ and $a_b=0.414773$. An analytic thermal history gives a shift of 57.519 e-folds. Continuing constant tilts across this interval gives $r_{\rm CMB}\simeq9.77\times10^{-59}$ or $2.28\times10^{-59}$ depending on the final slice. These are extrapolations, not directly evolved CMB modes.
- **Gravitational waves and $\phi$ quanta.** V8 computes both directly and **corrects V4**: the graviton energy is 205 times the postulated value, and quanta of $\phi$ made near the bounce carry 40 times more. At the benchmark they give $\Delta N_{\rm eff}=0.305$ and gravitons 0.008. The sum 0.312 is **slightly above** the threshold 0.3 used here. $\Delta N_{\rm eff}<0.3$ requires $T_{\rm reh}>4.3\times10^{10}$ GeV. The earlier conditional $T_{\rm reh}$ interval of $4.91\times10^7$–$8.73\times10^{10}$ GeV assumes a spectral shape and peak scaling. It contains examples without a matter era. Requiring the eras, measured peak cap and original calibration as well leaves only the benchmark among 15 sampled couplings; that filter does not count the $\phi$ quanta. The other parameters were not refitted in that scan.
- **Refitted reheating range.** Refitting $V_{\rm DE}$ and $f_{\rm mat}$ at each coupling restores the target density and $z_{\rm eq}$. Then nine of 11 sampled couplings pass the V4 criteria, but only **two**, $7\times10^{-8}$ and $8\times10^{-8}$, also satisfy $\Delta N_{\rm eff}<0.3$ with the V8 gravitons and $\phi$ quanta. None meets the stricter [project cut](docs/SCIENTIFIC_STATUS.md) of 0.076 at this $E_b$. The nine span $c_{\Gamma,r}=3\times10^{-11}$ to $8\times10^{-8}$, with $T_{\rm reh}=2.33\times10^8$–$8.65\times10^{10}$ GeV. At $9\times10^{-8}$ the peak exceeds the cap. At $10^{-11}$ no tested potential amplitude gives a dark-energy era. The weak end has $w_0\simeq-0.85$ and has not been compared with survey data.
- **Dark energy.** Six independently recalibrated slopes $c_{\rm de}=0.5$–$1.4$ give $-0.990\lesssim w_0\lesssim-0.919$ and $w_a<0$. This is a local trajectory fit. Against Planck and DESI DR2 the benchmark is worse than ΛCDM by $\Delta\chi^2=1.8$.
- **Strong screening and data.** With $x_s$ 1.3–2.3 times the present $3H^2$, the inferred $w$ crosses −1 at $z\simeq0.3$–0.6 without a ghost, and the cycle still closes. Two fitted parameters give $\Delta\chi^2=-10.2$ for Planck + DESI and −4.6 to −16.5 with different supernova samples, nominally 1.6–3.7σ. Simulated LCDM data give 1.8–3.7σ, so the boundary of the parameter space does not inflate these numbers, but the screening region was chosen after seeing the data. The value of $x_s$ is unexplained, and the V7 spectrum source fits this variant less well.
- **Action and parameter errors.** V9 derives the expansion law from a covariant cuscuton action and solves the model's own perturbation equations in a patched CLASS; $\Delta\chi^2$ changes by at most 0.2. The action does not select the law: other potentials $U(\Psi)$ give other laws. Full posteriors at $\delta_0=1$ give $x_s/x_0=2.2\pm0.4$ for Planck + DESI, but with Pantheon+ strong and weak screening are not distinguished. Ghost-free crossing of $w=-1$ with a non-dynamical field, and its fit to DESI, are [already published](https://arxiv.org/abs/2611.17374) for VCDM.

![Conditional temperature bounds and the two-field grid](docs/figures/observational_windows.png)

The left panel uses the V4 spectrum. The V8 calculation, with $\phi$ quanta, puts the lower bound at $E_b=2.20\times10^{16}$ GeV at $4.3\times10^{10}$ GeV. Of the passing reheating points shown only the two highest remain; the benchmark star lies just below the bound.

## Verification map

| Technical note (Russian) | Scope |
|---|---|
| [V1](research_notes/LQC_CUSCUTON_CYCLIC_ATTRACTOR_RU.md) | Quadratic scalar action, 85 and 79 bounces, Bianchi I, two basis modes |
| [V1b](research_notes/LQC_CUSCUTON_TURNAROUND_CLOSURE_RU.md) | Screening, 59 bounces, regular turnaround equations and 45-cycle scalar transfer |
| [V1c](research_notes/LQC_CUSCUTON_DEEP_CLOSURE_RU.md) | Two $P(X)$ examples, Bianchi IX and a 45-point transfer scan |
| [V2](research_notes/LQC_CUSCUTON_V2_COMPLETE_RU.md) | Spatial operators on constant-$\phi$ slices, vacuum cycle, ten modes and 64/128/256-site lattices |
| [V3](research_notes/LQC_CUSCUTON_V3_OBSERVABLES_RU.md) | $\delta N$, Poisson diagnostic at $12^3$ and $16^3$, validated V2 spectrum |
| [V4](research_notes/LQC_CUSCUTON_V4_HOT_BIG_BANG_RU.md) | Five cycles, reheating scan, spectral estimates, two-field grid and turnaround |
| [V5](research_notes/LQC_CUSCUTON_V5_TURNAROUND_RU.md) | Turnaround with radiation and matter, physical curvature, nonlinear plane-symmetric evolution |
| [V6](research_notes/LQC_CUSCUTON_V6_FULL_CYCLE_RU.md) | Perturbations through complete V4 cycles with reheating; tree-level quantum estimate |
| [V7](research_notes/LQC_CUSCUTON_V7_ORIGIN_STRUCTURE_RU.md) | One-loop size, assumed second-field source of the spectrum, spherical collapse and halos |
| [V8](research_notes/LQC_CUSCUTON_V8_DATA_COMPARISON_RU.md) | Strong screening, comparison with Planck, DESI and supernovae, relic gravitons and $\phi$ quanta |
| [V9](research_notes/LQC_CUSCUTON_V9_ACTION_POSTERIORS_RU.md) | Action for the expansion law, cuscuton equations in CLASS, full parameter errors, literature comparison |

[Scripts and JSON](verification/registry.json) · [Scope and references](docs/SCIENTIFIC_STATUS.md) · [Citation](CITATION.cff) · [MIT](LICENSE)
