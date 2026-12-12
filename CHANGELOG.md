# Changelog

All notable changes to **cuscuton-cycles** will be documented in this file.

## [0.1.0] - 2026-12-12

### Added
- Standalone `cuscuton-cycles` repository decoupled cleanly from legacy `NVG` / `VMF` scales and black-hole phenomenology (`regbh-bench`).
- Full `V1–V4` reproducible symbolic (`SymPy`) and numerical (`SciPy`) verification suite (`6/6` modules via `python verification/run_verification.py`):
  - `research_lqc_cuscuton_cyclic_attractor.py`: exact ADM perturbation theorem, `85`/`79`-bounce cycles, Bianchi I shear crushing, 2-basis mode transfer.
  - `research_lqc_cuscuton_turnaround_closure.py`: $H=0$ turnaround no-go theorem, $C^\infty$ two-scale IR-screened $X>0$ closure (`59` cycles), 5-cycle mode transfer.
  - `research_lqc_cuscuton_deep_closure.py`: UV k-essence no-go, nonlinear Bianchi IX Mixmaster shear damping across `22` bounces, turnaround IR scaling.
  - `research_lqc_cuscuton_v2_complete.py`: $z=3$ Hořava–Lifshitz UV completion, dynamic 2-field CMB conversion, 1+1D test-field lattice, plus explicit `[!WARNING]` errata separating calibrated inputs from predictions.
  - `research_lqc_cuscuton_v3_observables.py`: exact nonlinear $\delta N$ $f_{\text{NL}}^{\text{local}} = -4.3011$, 3+1D `16^3` compact-cycle lattice, Planck $A_s$ + pulsar PPN UV window.
  - `research_lqc_cuscuton_v4_hot_big_bang.py`: zero-drift 112-order (`V_DE/rho_c = 1e-112`) 5-cycle Hot Big Bang attractor (`56.82` e-folds Radiation + Matter), initial-shift convergence, 10-order reheating phase diagram, BBN-vs-Hořava $T_{\text{reh}}$ window, $(c_{\text{ek}}, A_{\text{turn}})$ observables band (`c_ek=10` sweet spot with `f_NL=-0.36` and `12.8x` EFT margin), and thawing $(w_0, w_a)$ audit.
- Bilingual `README.md` / `README_RU.md`, `docs/SCIENTIFIC_STATUS.md`, `CITATION.cff`, MIT `LICENSE`, and GitHub Actions CI (`.github/workflows/verify.yml`).
