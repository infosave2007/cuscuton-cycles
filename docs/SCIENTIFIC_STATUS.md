# Scientific Status, Provenance & Open Problems

**Repository:** [cuscuton-cycles](https://github.com/infosave2007/cuscuton-cycles) · **Main README:** [README.md](../README.md) · [README_RU.md](../README_RU.md)

---

## 1. Provenance & Clean Separation from Legacy NVG/VMF

`cuscuton-cycles` is a **standalone effective field theory (EFT) cosmology project**. It is **not** derived from legacy Null-Vector Gravity (`NVG`) or Vacuum Mass Fraction (`VMF`) hadronic scales:

- Legacy NVG attempted to link nuclear physics ($\sim 0.8\,\text{GeV}$), regular black-hole cores ($\ell \approx 2.2\,\text{km}$), and cosmic bounces through one shared $\rho_c^{\text{NVG}}$. Independent checks showed that pushing a $2.2\,\text{km}$ bounce into cosmology fails *Planck* $A_s$ by a factor of $\sim 7.35\times 10^{66}$ and produces unstable closed-universe bounces (Task K).
- Meanwhile, the LQC-style bounce law $3H^2 = \rho(1-\rho/\rho_c)$ arising in covariant cuscuton / khronometric completions (e.g., [Quintin & Yoshida 2019](https://arxiv.org/abs/1911.06040), Boruah et al. 2018, `arXiv:2609.35222` single-bounce constructions) is ghost-free and admits stable multi-cycle attractors when $\rho_c$ is set at the GUT scale ($E_b \sim 2.2\text{–}4.4\times 10^{16}\,\text{GeV}$).
- Regular black-hole phenomenology ($\ell \approx 2.2\,\text{km}$) lives separately in [`infosave2007/regbh-bench`](https://github.com/infosave2007/regbh-bench). The two projects share **no parameters** beyond $G, \hbar, c$.

---

## 2. Independent Peer-Verification Audit & What Was Corrected

Prior versions (`V2-Complete` and cross-sector notes) underwent independent clean-room re-implementation and adversarial verification. The following points were caught and explicitly corrected in `V4`:

1. **Empty plateau vs. Hot Big Bang (`V2 -> V4`):** In `V2-Complete`, nearly all ~73 e-folds were vacuum Dark Energy plateau rather than Radiation + Matter domination. `V4` fixes this with delayed shift-symmetric derivative reheating ($Q_{r,m} \propto \dot{\phi}^4$) over the real $10^{-112}$ hierarchy, yielding **56.82 e-folds of genuine Radiation (`48.82`) + Matter (`8.00`) domination** inside a closed 5-cycle limit attractor ($\Delta N = 82.5921$).
2. **Calibrated parameters vs. zero-parameter predictions:** $\rho_c$ (setting $E_b$ from *Planck* $A_s$), $\beta/c_{\text{ek}}$ (setting $n_s = 0.965$), $V_{\text{DE}} = 10^{-112}$, and $f_{\text{mat}} = 1.15\times 10^{-24}$ (setting $z_{\text{eq}}$) are **calibrated inputs**, not predictions.
3. **Thermal EFT bound ($T_{\text{reh}} \ll M_*$):** Because pulsar PPN + perturbativity bounds cap $M_* < 7.70\times 10^{14}\,\text{GeV} < E_b$, instantaneous reheating at $T \sim E_b$ violates the Hořava EFT. Delayed post-bounce kination reheating opens a **5.85-decade two-sided window** at $E_b = 3.2\times 10^{16}\,\text{GeV}$ between BBN GW limits ($T_{\min} = 2.20\times 10^8\,\text{GeV}$) and thermal EFT validity ($T_{\max} = 1.54\times 10^{14}\,\text{GeV}$).
4. **Lattice scope:** The 1+1D (`V2`) and 3+1D `16³` (`V3`) scalar lattices ran on a compact toy cycle ($P = 4.0$, $\Delta N \approx 0.31$) with spatially averaged FLRW expansion (diagnostic comoving Poisson $\Phi$, not full 3+1D BSSN Einstein evolution).
5. **IR screening vs. bounce factor:** "12-digit accuracy at $x = 10^{-4}$" applied strictly to the IR turnaround screening factor $e^{-x/x_s}$, whereas the bounce term $(1-x)$ gives $O(10^{-4})$ at $x = 10^{-4}$ and $< 10^{-78}$ at physical BBN ($x_{\text{BBN}} \sim 9.5\times 10^{-79}$). Full Hořava–khronometric completions carry nonzero (experimentally bounded) PPN residuals rather than exact zero.

---

## 3. Open Theoretical Problems

1. **Microscopic UV origin** of the periodic scalar potential $V(\phi)$ and derivative reheating coupling $c_{\Gamma,r}$.
2. **Full 3+1D numerical relativity (BSSN/ADM)** with local metric backreaction across both bounce and turnaround.
3. **Joint Bayesian MCMC fit** of thawing $(w_0, w_a)$ against DESI DR2 / Euclid / CMB / SNe datasets to quantify any preference for phantom-crossing dark energy.
