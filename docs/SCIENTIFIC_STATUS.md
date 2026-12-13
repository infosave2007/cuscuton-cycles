# Scientific Status, Provenance & Open Problems

**Repository:** [cuscuton-cycles](https://github.com/infosave2007/cuscuton-cycles) · **Main README:** [README.md](../README.md) · [README_RU.md](../README_RU.md)

---

## 1. Provenance & Clean Separation from Legacy NVG/VMF

`cuscuton-cycles` is a **standalone effective field theory (EFT) cosmology project**. It is **not** derived from legacy Null-Vector Gravity (`NVG`) or Vacuum Mass Fraction (`VMF`) hadronic scales:

- Legacy NVG attempted to link nuclear physics ($\sim 0.8\,\text{GeV}$), regular black-hole cores ($\ell \approx 2.2\,\text{km}$), and cosmic bounces through one shared $\rho_c^{\text{NVG}}$. Independent checks showed that pushing a $2.2\,\text{km}$ bounce into cosmology fails *Planck* $A_s$ by a factor of $\sim 7.35\times 10^{66}$ and produces unstable closed-universe bounces (Task K).
- Meanwhile, the LQC-style bounce law $3H^2 = \rho(1-\rho/\rho_c)$ arising in covariant cuscuton / khronometric completions (e.g., [Quintin & Yoshida 2019](https://arxiv.org/abs/1911.06040), Boruah et al. 2018, `arXiv:2609.35222` single-bounce constructions) is ghost-free and admits stable multi-cycle attractors when $\rho_c$ is set at the GUT scale ($E_b \sim 1.8\text{–}4.5\times 10^{16}\,\text{GeV}$).
- Regular black-hole phenomenology ($\ell \approx 2.2\,\text{km}$) lives separately in [`infosave2007/regbh-bench`](https://github.com/infosave2007/regbh-bench). The two projects share **no parameters** beyond $G, \hbar, c$.

---

## 2. Independent Peer-Verification Audit & What Was Corrected

Prior versions (`V2-Complete` and cross-sector notes) underwent independent clean-room re-implementation and adversarial verification, followed by a `V4.1` code/physics audit. The following points were caught and explicitly fixed:

1. **Empty plateau vs. Hot Big Bang (`V2 -> V4`):** In `V2-Complete`, nearly all ~73 e-folds were vacuum Dark Energy plateau rather than Radiation + Matter domination. `V4` fixes this with delayed shift-symmetric derivative reheating ($Q_{r,m} \propto \dot{\phi}^4$) over the real $10^{-112}$ hierarchy, yielding **56.62 e-folds of genuine Radiation (`48.91`) + Matter (`7.71`) domination** inside a closed 5-cycle limit attractor ($\Delta N = 78.0517$).
2. **IR turnaround screening integrated inside the 112-order ODE (`V4.1`):** Instead of checking $G_{\text{eff}}/G_N$ only algebraically, `simulate_hbb_cycles` now integrates the exact two-scale $C^\infty$ IR-screened law ($\delta_0 = 1$, $x_s = 10^{-3}\,x_{\text{today}}$) directly across all 5 branches via `invert_screened_rho_to_x`, verifying $\dot{\Psi}_{\text{turn}} \ge 9.02\times 10^{-116} > 0$ dynamically across all 5 cycles.
3. **$C^3$-smooth reheating gate & exact dense-output observables (`V4.1`):** Replaced the discontinuous $\Theta(H)$ reheating step at $H = 0$ with $S(H) = \frac{H^4}{H^4 + H_{\text{sw}}^4}\Theta(H)$ ($C^3$-smooth), replaced grid-step index lookups with `dense_output` + `brentq` root-finding for $z_{\text{eq}} = 3384$ (at $f_{\text{mat}} = 1.10\times 10^{-24}$) and CPL $(w_0, w_a)$, and fixed the 3+1D Poisson diagnostic note in `V3`.
4. **Covariant 2-field perturbations & CMB-pivot extrapolation (`V4.1`):** Upgraded `V2` and `V4` linear 2-field perturbation ODEs to the covariant canonical entropic variable $Q_s = N_I Q^I$ including $W_{NN}$ and field-space Ricci curvature $R_{\text{fs}}$, cross-checked across all 12 `(c_ek, A_turn)` grid points against nonlinear $\delta N$ (`P_R_cov / P_R_deltaN = 0.920–0.955`), and explicitly separated numerical-box $r_{\text{box}} \in [8.39\times 10^{-5}, 9.04\times 10^{-3}]$ from CMB-pivot extrapolated $r(k_{\text{CMB}}) \approx 4.52\times 10^{-53}$.
5. **Calibrated parameters vs. zero-parameter predictions:** $\rho_c$ (setting $E_b$ from *Planck* $A_s$), $\beta/c_{\text{ek}}$ (setting $n_s = 0.965$), $V_{\text{DE}} = 10^{-112}$, and $f_{\text{mat}} = 1.10\times 10^{-24}$ (setting $z_{\text{eq}} = 3384$) are **calibrated inputs**, not predictions.
6. **Thermal EFT bound ($T_{\text{reh}} \ll M_*$):** Because pulsar PPN + perturbativity bounds cap $M_* < 7.70\times 10^{14}\,\text{GeV} < E_b$, instantaneous reheating at $T \sim E_b$ violates the Hořava EFT. Delayed post-bounce kination reheating opens a **5.85-decade two-sided window** at $E_b = 3.2\times 10^{16}\,\text{GeV}$ between BBN GW limits ($T_{\min} = 2.20\times 10^8\,\text{GeV}$) and thermal EFT validity ($T_{\max} = 1.54\times 10^{14}\,\text{GeV}$).
7. **Lattice scope & non-mutating verification:** The 1+1D (`V2`) and 3+1D `16³` (`V3`) scalar lattices ran on a compact toy cycle ($P = 4.0$, $\Delta N \approx 0.31$) with spatially averaged FLRW expansion (diagnostic comoving Poisson $\Phi$, not full 3+1D BSSN Einstein evolution). Multi-$k$ turnaround IR scaling (`V1c`) is now checked for $k \in [0.01, 5.0]$ down to $x_s = 2\times 10^{-5}$, and `run_verification.py --check` avoids mutating tracked JSON artifacts.

---

## 2B. Preemptive Clarifications for Peer Review

1. **Covariant local formulation of the reheating gate:** Because the two-scale IR-screened cuscuton maintains $X = -\frac{1}{2}g^{\mu\nu}\partial_\mu\Psi\partial_\nu\Psi > 0$ everywhere (verified dynamically at every turnaround down to $\dot{\Psi} \ge 9.02\times 10^{-116}$ in `V4`), the foliation unit normal $u_\mu = \partial_\mu\Psi / \sqrt{2X}$ is well-defined globally and determines a strictly local covariant expansion scalar $\theta = \nabla_\mu u^\mu$ ($\theta = 3H$ on FLRW). The $C^3$-smooth post-bounce reheating source is therefore written covariantly as
   $$Q_{r,m} = c_{\Gamma,\{r,m\}}\,(u^\mu\partial_\mu\phi)^4\,S\!\left(\frac{\theta}{3}\right), \qquad S(x) = \frac{x^4}{x^4 + H_{\text{sw}}^4}\,\Theta(x),$$
   requiring no non-local reference to a global Hubble parameter on an inhomogeneous background.
2. **Fine-tuning vs. dynamical attractor (cosmological constant problem):** The vacuum hierarchy $V_{\text{DE}}/\rho_c = 10^{-112}$ and matter branching ratio $f_{\text{mat}} = 1.10\times 10^{-24}$ are **calibrated EFT inputs**, not predictions. The suite demonstrates that *given* the observed dark-energy scale and matter-radiation ratio, the cyclic cuscuton dynamics forms a stable, zero-drift Hot Big Bang limit-cycle attractor; it does not claim to solve the cosmological constant problem.
3. **Bounded basin of attraction in reheating coupling:** As mapped across 10 orders of magnitude in `V4`, plateau capture with genuine Matter and Dark Energy eras holds only below the upper friction bound $c_{\Gamma,r} \le 3\times 10^{-2}$ ($T_{\text{reh}} \le 2.21\times 10^{15}\,\text{GeV}$). For $c_{\Gamma,r} \ge 10^{-1}$, early radiation friction stalls $\phi$ before the plateau crest (`N_mat = N_DE = 0`).
4. **3+1D `16³` test-field lattice scope:** The `16³` lattice in `V3` is a compact-cycle ($P=4.0$) test-field benchmark with spatially averaged FLRW scale factor evolution (`smooth_3d_dilution` at cosmological $\text{amp} \le 10^{-3}$, nonlinear tachyonic fragmentation at $\text{amp} \ge 10^{-2}$). Ruling out inhomogeneous black-hole formation or fragmentation on realistic cycles requires full 3+1D BSSN numerical relativity (`64³–256³`) with local metric backreaction.

---

## 3. Open Theoretical Problems (for Future `V5`)

1. **Unified single Lagrangian** combining the 2-field ekpyrotic conversion sector (with $\sigma$ stabilized on the DE plateau) and the 112-order periodic HBB limit cycle in one global potential.
2. **Microscopic UV origin** of the periodic scalar potential $V(\phi)$ and derivative reheating coupling $c_{\Gamma,r}$ (and smooth preheating channel without relying on a phenomenological Hubble gate).
3. **Full 3+1D numerical relativity (BSSN/ADM)** with local metric backreaction across both bounce and turnaround.
4. **Joint Bayesian MCMC fit** of thawing $(w_0, w_a)$ against DESI DR2 / Euclid / CMB / SNe datasets to quantify any preference for phantom-crossing dark energy.
