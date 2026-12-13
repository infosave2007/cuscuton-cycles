# Changelog

All notable changes to **cuscuton-cycles** will be documented in this file.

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
