# Scientific status and scope of verification

[Overview](../README.md) · [Русское описание](../README_RU.md) · [Original audit](AUDIT_2026-12-13_RU.md) · [Change log](../CHANGELOG.md) · [Module registry](../verification/registry.json)

**What a passing run establishes:** nine specified calculations reproduce their numerical references and satisfy the checks in their scripts. It does not establish a unique action, a fully stable cyclic solution, or agreement with a joint observational likelihood. The [audit](AUDIT_2026-12-13_RU.md) describes the pre-fix revisions. The figures and numbers below refer to the recalculated working tree.

## 1. Provenance and conventions

This is a standalone effective model, not a derivation from Null-Vector Gravity (NVG), Vacuum Mass Fraction (VMF), nuclear scales or [regular black-hole phenomenology](https://github.com/infosave2007/regbh-bench). The critical density $\rho_c=E_b^4$ is free. An LQC-type background law is not an identification with a microscopic theory. See [Quintin & Yoshida](https://arxiv.org/abs/1911.06040) for the scalar perturbation comparison and [Afshordi & Giesel](https://arxiv.org/abs/2609.35222) for the distinction between background and perturbation dynamics.

Densities below are in units of $\rho_c$, Hubble rates in units of $E_b^2/M_{\rm Pl}$. The screened constraint and two distinct responses are

$$\rho=x+2\delta_0x_s(1-e^{-x/x_s}),\qquad
3H^2=x(1-x),\qquad
\frac{3H^2}{\rho}=\frac{x(1-x)}{\rho(x)},\qquad
\frac{d(3H^2)}{d\rho}=\frac{1-2x}{1+2\delta_0 e^{-x/x_s}}.$$

Setting $x=\rho$ is exact only without the screening term. At $x=0$ both responses are defined by continuity. At $x_0/x_s=1000$ the exponential is negligible but the density offset is not: the static ratio is 0.998004, the derivative approximately unity. The BBN and recombination entries in V4 use illustrative density inputs, not an integrated reaction or recombination history. Neither response is a measured perturbative Newton constant.

For $X=-\partial_\mu\Psi\,\partial^\mu\Psi/2>0$ and $\dot\Psi>0$, choose the future normal $u_\mu=-\partial_\mu\Psi/\sqrt{2X}$. Then $\theta=\nabla_\mu u^\mu=3H$ on FLRW. The phenomenological source

$$Q_i=c_{\Gamma,i}(u^\mu\partial_\mu\phi)^4 S(\theta/3),\qquad
S(h)=\Theta(h)\frac{h^4}{h^4+H_{\rm sw}^4}$$

reduces to expansion-only heating. The switch is $C^3$ at zero. The code evolves homogeneous transfers, not a microscopic decay process or perturbed energy-momentum exchange.

## 2. What is calculated

| Calculation | Reproduced result | Limit of the inference |
|---|---|---|
| [V1](../research_notes/LQC_CUSCUTON_CYCLIC_ATTRACTOR_RU.md) | Symbolic scalar identities, 85/79 bounces, Bianchi I, mode restart at an event on the constraint surface | The massless unscreened $1/3\le c_s^2\le3$ result is not a bound for general potentials or screening. |
| [V1b](../research_notes/LQC_CUSCUTON_TURNAROUND_CLOSURE_RU.md) | 59 bounces, regular turnaround equations equivalent to the $\zeta$ equation, a reflectionless short-wave limit and 45-cycle transfer | Linear, one canonical scalar plus the cuscuton. No fluid perturbations, nonlinear strong coupling or proof for all backgrounds. |
| [V1c](../research_notes/LQC_CUSCUTON_DEEP_CLOSURE_RU.md) | Two kinetic deformations, 23 bounces in a Bianchi IX example, 45 sampled transfer points | The corrected shear convention changes the decay history. No universal monotonic IR bound follows from the grid. |
| [V2](../research_notes/LQC_CUSCUTON_V2_COMPLETE_RU.md) | Quadratic spatial operators, 73.416 e-fold vacuum cycle, two-field conversion and 1D lattice | Separate potentials and initial conditions; no complete UV theory. |
| [V3](../research_notes/LQC_CUSCUTON_V3_OBSERVABLES_RU.md) | Single-source finite differences, comoving density on two 3D grids, validated V2 normalization | A test field in an averaged metric is not local gravitational backreaction. |
| [V4](../research_notes/LQC_CUSCUTON_V4_HOT_BIG_BANG_RU.md) | Five periodic-background cycles; scans over 20 starts, 15 fixed-input and 11 refitted couplings, six slopes, 12 separate two-field points | Finite samples with different controls. Not one coupled evolution or a posterior distribution. |
| [V5](../research_notes/LQC_CUSCUTON_V5_TURNAROUND_RU.md) | Scalar, radiation and matter transfer of $\zeta$ through the V4 turnaround; 11 nonlinear plane-symmetric runs with constraint monitoring | Classical, chosen initial data. Nonlinear runs contain the scalar only. |
| [V6](../research_notes/LQC_CUSCUTON_V6_FULL_CYCLE_RU.md) | Linear scalar, radiation and matter perturbations through up to three complete V4 cycles with reheating; tree-level vacuum amplitudes | Six wavenumbers up to $1000k_0$, perfect fluids, unit initial $\zeta$. No primordial spectrum, loops or nonlinear structure. |
| [V7](../research_notes/LQC_CUSCUTON_V7_ORIGIN_STRUCTURE_RU.md) | One-loop scalar estimates; vacuum spectrum of an added field; spherical collapse and halo abundance; low CMB multipoles | The added field, its damping and modulated couplings are assumed. $A_s$ and $n_s$ are calibrated. External baryon and halo fits. |

### Background calibration

For the V4 periodic model, $E_b=2.20\times10^{16}$ GeV, $c_{\Gamma,r}=3\times10^{-8}$ and the screening ratio are fixed. The post-equality root $\Omega_\phi=0.69$ defines today. At each slope the potential amplitude and matter source ratio are adjusted so that

$$\rho_{\phi,0}E_b^4=(2.25\times10^{-12}\ {\rm GeV})^4,\qquad
1+z_{\rm eq}=\exp(N_0-N_{\rm eq})=3414.6.$$

These are calibration targets, not predictions or a solution of the cosmological constant problem. At $c_{\rm de}=1.3$ the fitted amplitude is $1.15714\times10^{-111}$ and the field density today is $1.09406\times10^{-112}$. Cycle 1 is transient. On cycles 2–5 the net expansion is 72.6770 e-folds and the radiation and matter intervals sum to 54.1090. The return test compares the phase modulo the period, field velocity, both fluid densities at $H=0$ and net expansion. Seven starts near the periodic state (phase displaced by up to 0.3, or initial $\rho_r=10^{-6}$) return with a phase error below the $10^{-6}$ tolerance after one cycle. The remaining error is integrator noise, so the implied phase contraction factor, below $3.4\times10^{-6}$, is only an upper bound. Thirteen more starts cover the field period in steps of 2.5. These tests sample $\dot\phi>0$ and do not displace matter at $H=0$; they are strong numerical evidence for local contraction of the homogeneous map, not a proof, and say nothing about inhomogeneous perturbations.

The radiation crossing and the maximum of $\rho_r$ give different temperatures. The value $4.14537\times10^{10}$ GeV used in V2–V3 is checked against V4. The analytic thermal approximation gives $\ln(a_0/a_b)=62.5940$ versus 62.5865 on the numerical cycle. This difference is not folded into a precision error bar. The epoch fit $w(a)=w_0+w_a(1-a)$ fixes the intercept to the measured value and uses only the last 0.5 e-fold before today.

### Scalar dynamics and UV terms

The V1 coefficients $Q_s$ and $c_s^2$ agree identically with Eqs. (2.25)–(2.26) of [Dehghani, Geshnizjani & Quintin](https://arxiv.org/abs/2503.01992) for arbitrary $V$, $H$, $\dot H$ and $\ddot H$. This checks the quadratic action for one canonical scalar plus the cuscuton against a published derivation. It is a reproduction, not a new formula. That paper studies a single bounce; its stability conclusions do not extend to the screened turnaround, where the comoving $c_s^2$ is negative, or to many cycles.

**Regular turnaround variables.** Let $u=\delta\phi$ and let $z$ be the curvature perturbation on slices with $\delta\Psi=0$. There the cuscuton equation sets $\delta\theta=0$. With $v=\dot\phi$ and $S=K+3Y$,

$$\dot u=\frac{V'}{v}u+\frac{2K}{vS}\left[(K-Y)z-V'u\right],\qquad
\dot z=\frac{H(3V'u-4Kz)}{S}-\frac{v}{2}u,\qquad
\zeta=z-\frac{H}{v}u.$$

V1b proves symbolically that this system is equivalent to the comoving $\zeta$ equation for arbitrary $H,\dot H,\ddot H$. It contains neither $\dot H$ nor $1/H$, so the linear transfer is finite wherever $\dot\phi\ne0$, and its short-wave limit has unit speed at every time. Near $H=0$ the comoving equation has the exact short-wave solution $\zeta\propto(s-i/r)e^{is}$, $s=\sqrt K\,t$, $r=\dot H/Y$: no reflection, even for $-1<r<-1/2$ where $c_s^2(K\to\infty)=2r+1<0$. Negative comoving $c_s^2$ at $H=0$ is therefore not a criterion for excluding $\delta_0\le1/2$. Other criteria are not removed: as $\delta_0\to0$, $\dot\Psi\to0$ at the turnaround and only a tree-level quantum estimate is available (V6). The derivation covers one canonical scalar plus the cuscuton; we do not claim that it is new to the literature.

The V2 operator is defined on constant-$\phi$ slices, with $\delta\Psi$ retained. This is not the same as constructing intrinsic curvature on the reheating normal's constant-$\Psi$ slices. For $K=k^2/a^2$, $Y=\dot\phi^2/2$ and $r=\dot H/Y$, the high-$K$ contribution of the specified operator at exactly $H=0$ is

$$\omega^2\sim\frac{8(1+r)Yc_6}{M_*^4}K^2.$$

The coefficients are $16Yc_6/M_*^4$ for $r=1$ and $16Yc_6/(3M_*^4)$ for $r=-1/3$. At fixed nonzero $H$ the leading term is $8H^2c_6K^3/(YM_*^4)$. Unchanged kinetic and mixed coefficients in this quadratic scalar calculation do not establish the nonlinear degree-of-freedom count.

V4 reuses the second cycle's background with homogeneous radiation and matter. It does **not** evolve their perturbations, an independent entropy sector or the V2 UV operators. The scalar diagnostic gives $\min c_s^2=-20.07$ across the two sampling windows. The observed recovery of positive $c_s^2$ at the transfer endpoints is not attributed to the absent UV terms.

In the regular variables the V4 gain at $H/H_{\rm in}=-6$ is 8.5–29.5 for the six sampled modes. This is growth of the canonical amplitude, not of the curvature (see V5 below), and it is not a cuscuton effect: from the same field state with $\delta_0=0$ (general relativity) the gains at $k/H_{\rm in}=100,300,1000$ are 10.4, 21.7 and 23.3, against 21.5, 28.8 and 29.5 at $\delta_0=1$. The cause is the steep edge of $V$, where $V''/H_{\rm in}^2$ falls from $-1.9\times10^6$ at $H=0$ to $-6.6\times10^8$ at the first exit. Waves with $K\gg|V''|$ are not amplified: the gain at $H=0$ is 1.155 for $K/|V''|=6.0$. Strong screening does prolong the stay at the edge. Up to $H=0$ the $k/H_{\rm in}=100$ gain is 20.3 at $\delta_0=1$ but 1.024 at $\delta_0=0.3$. The benchmark keeps $\delta_0=1$; a weaker value would need a new calibration; V6 gives only a tree-level quantum estimate.

**V5: fluids and nonlinearity.** On slices with $\delta\Psi=\delta\theta=0$, radiation and matter enter through

$$\alpha=\frac{-4Kz+3V'u+\tfrac32\sum_i(\delta\rho_i-\delta p_i)}{K+3Y+\tfrac32\sum_i(\rho+p)_i},$$

again without $1/H$ or $\dot H$. Energy conservation and the trace-free Einstein equation are verified symbolically. For canonical scalar data of random phase at the V4 entry, the rms $\zeta$ at the exit is 1.049–1.493 times its initial value for $k/H_{\rm in}=0.1$–1 and 0.027–0.584 for $k/H_{\rm in}=2$–1000. Without the cuscuton the largest ratio is 1.536. Matter is $2.0\times10^{-9}$ of the scalar kinetic energy at entry; a unit matter contrast changes $\zeta$ by at most $4\times10^{-10}$, and by $3.4\times10^{-3}$ when both fluids are increased by $10^7$. A constant long-wave $\zeta$ shifts as $k^2$ ($9.2\times10^{-5}$ at $k/H_{\rm in}=0.01$). Since $k/a$ at a given phase falls by $e^{72.677}$ per cycle, such shifts at later turnarounds form a rapidly convergent series. This argument covers turnarounds only, not bounces or reheating.

In the nonlinear problem the lapse obeys $(D^2-M^2)N=3\dot H-\tfrac32\mu^2\dot\Psi$, with $M^2=K_{ij}K^{ij}+\tfrac12(\rho+S)-U$. On the background the right side is $-3Y$ for any $\delta_0$, so the classical equations do not become singular as $\delta_0\to0$. Eight runs with $\delta_0=1,0.3,0.05,0$ keep $N>0$ and $M^2>0$. Three runs on the V4 potential edge reduce the relative kinetic contrast, from 0.42–1.21 to below $2\times10^{-3}$. The difference from linear theory scales as the second power of amplitude. Initial data were chosen with uniform $\phi$ and zero shear; for amplitude 1 at $k=1$ such data do not exist. Uniform expansion also makes all points turn around on one slice by construction. These runs do not determine the quantum cutoff.

**V6: complete cycles and quantum estimate.** Adding the perturbed exchange $F_i=c_i\dot\phi^3S(H)$ preserves both constraints symbolically. For unit $\zeta$ at the bounce, $\zeta$ at the next bounce is 1.000, 0.811, $1.10\times10^{-3}$ and $2.82\times10^{-6}$ at $k/k_0=10^{-3},1,100,1000$, where $k_0=aH$ today. Three modes followed for two more cycles change by less than $10^{-6}$ relative. $\Phi/\zeta$ is $-2/3$ in the radiation era and close to $-3/5$ in the matter era; the radiation transfer agrees with the analytic function within $1.3\times10^{-4}$. Radiation–matter entropy in the growing mode is below $10^{-12}\zeta$. The other initial mode displaces the frozen scalar and shifts its own $\zeta$ by 11% at $k=10^{-3}k_0$ during dark-energy domination.

On constant-$\Psi$ slices the cuscuton enters the action only as functions of time, and $[u,z]=i\hbar\dot\phi/[2a^3(K+3Y)]$. Vacuum modes reach $H=0$ with amplitudes set by $\sqrt\hbar\,\dot\phi$, independent of $\delta_0$ in the short-wave limit. Tensor fluctuations reach unity at $k/a\simeq2.2M_{\rm Pl}$. This tree-level estimate shows no additional low cutoff; it does not address loops. The present Hubble scale had $k/a=0.033M_{\rm Pl}$ at the previous bounce, and modes with $k>30k_0$ exceeded $M_{\rm Pl}$. Observable fluctuations therefore cannot be followed classically through many earlier cycles.

**V7: loops, spectrum source and structure.** In dimensional regularization the scalar one-loop terms stay below $10^{-8}$ of the background energy. Power divergences and graviton or cuscuton loops are excluded. The spectrum requires an extension: a field with kinetic factor $e^{2b}\propto|V_{\rm trough}|^{1+\delta}$, modulated reheating and damping. Its vacuum spectrum has $n_s=0.986$ at $\delta=0$ and 0.965 at $\delta=0.0107$. Direct background runs give $\zeta=g\chi/4$, so $A_s$ fixes $g=0.357$. Equal modulation of both couplings would create a matter entropy mode as large as $\zeta$; $c_m\propto c_r^{3/4}$ avoids it. Without damping, old modes grow by $e^{226}$ or more at the reset; the damping is assumed. The shifted freeze-out of $\phi$ also raises superhorizon $\zeta$ threefold by today. Evolving this perturbation directly changes the CMB quadrupole by 23% and the octopole by 8%, with under 1% at $\ell=10$. A simple likelihood for Planck TT at $\ell=2$–10 gives $\Delta\chi^2=0.78$ against the modulation: neither excluded nor favoured. Recombination is instantaneous and polarization is omitted. With calibrated input, $\sigma_8=0.834$ after an external baryon correction, and the spherical threshold is 1.675 today and 1.686 at $z=3$.

The canonical transfer preserves its determinant within tolerance, yet can have large singular values. At $k/H_{\rm in}=100$ the largest one changes from 47.87 to 44.59 when the exit changes from $H/H_{\rm in}=-6$ to $-12$. Only two of six modes have $k/(a|H|)\ge10$ on **all three** slices. Even the highest sampled mode fails the endpoint adiabaticity test. The result depends on the basis and interval; neither multiplication of these gains across cycles nor a bound on multi-cycle growth is justified; V6 follows $\zeta$ directly instead. In the V1b toy cycle, where the mode can be followed directly, $\zeta$ freezes after leaving the horizon: four wavenumbers over 45 cycles change by less than 1% during the last five.

## 3. Observational comparisons

- **Scalar amplitude and tilt.** The slope ratio is calibrated with reference to [Planck VI](https://arxiv.org/abs/1807.06209). The V2 box spans only $\ln(0.025/0.003)=2.12$ in log wavenumber. Conversion uses a one-way large-scale curvature source, not all finite-$k$ metric gradients; see [Gordon et al.](https://arxiv.org/pdf/astro-ph/0009131#page=5). For finite $k$ the condition $k\ll a|H|$ cannot hold at $H=0$.
- **CMB pivot.** Keep $k/a_b$ invariant when changing comoving coordinates. The scale labelled $H_b$ in the analytic formulas is $E_b^2/(\sqrt{12}M_{\rm Pl})$, not $H$ at the bounce. V2 and V3 use $k=0.0097428772$ with $a_b=0.414773$. At fixed thermal inputs a 57.519 e-fold power-law continuation gives $r_{\rm CMB}=9.77\times10^{-59}$ at $q=0.35\pi$ and $2.28\times10^{-59}$ at $0.45\pi$. The V4 grid uses $k=0.01$, its own $a_b$ per row and a fixed assumed $n_s=0.965$. The inferred energy scales are not iterated into a new thermal history. V1c's pre-conversion $P_t/P_{\delta\sigma}$ is not the tensor-to-curvature ratio constrained by [BICEP/Keck](https://arxiv.org/abs/2110.00483).
- **Local non-Gaussianity.** Ten of 12 points satisfy the one-dimensional filter $\lvert f_{\rm NL}+0.9\rvert\le10.2$ based on [Planck IX](https://arxiv.org/abs/1905.05697). The two exceptions are $(6,1.2)$ and $(8,1.2)$. The range at $A_{\rm turn}\le0.8$ is [−6.807, +5.672]. A $\delta N$ estimate is not a full bispectrum.
- **GW energy.** The [BBN integral](https://arxiv.org/pdf/gr-qc/9909001#page=44) is evaluated for a postulated broken power law, not the V2 tensor spectrum. At fixed normalization, changing the high-frequency exponent from 3 to 1 shifts the lower temperature estimate from $4.91\times10^7$ to $1.12\times10^8$ GeV. The upper estimate $8.73\times10^{10}$ GeV assumes a fixed peak scaling and $T_{\rm peak}<0.2M_*$. A point with $T_{\rm reh}=5.14\times10^7$ GeV has no matter era despite passing the first temperature filter. The adopted $M_*$ ceiling is an external assumption, not derived from pulsar data here.
- **Refitted couplings.** The fixed-input scan can retain the calibration only at the benchmark by construction. Refitting $V_{\rm DE}$ and $f_{\rm mat}$ at 11 couplings gives nine passing cycles for $3\times10^{-11}\le c_{\Gamma,r}\le8\times10^{-8}$, or $T_{\rm reh}=2.33\times10^8$–$8.65\times10^{10}$ GeV. They pass the GW estimate for both exponents. The upper edge lies between $8\times10^{-8}$ and $9\times10^{-8}$ from the measured peak. At $10^{-11}$ the field freezes too far past the potential crest ($\phi\bmod P\simeq31.3$): five amplitudes from $10^{-112}$ to $10^{-104}$ give no $\Omega_\phi=0.69$ epoch. $E_b$, $c_{\rm de}$ and the screening ratio stay fixed, and $(w_0,w_a)$, down to $(-0.846,-0.213)$ at the weak end, are not filtered against data.
- **Lattices.** With $\delta q=-\bar{\dot\phi}\delta\phi$, the [comoving density](https://arxiv.org/pdf/astro-ph/0009131#page=2) is $\delta\rho-3H\delta q$. At amplitude $10^{-3}$ the V3 linear Poisson diagnostic reaches about 16, far outside the small-potential regime. In V2, the high-amplitude final gradient density shifts from 0.191 at 64 sites to 0.105 at 128/256 sites. Neither calculation predicts collapse or rules it out.

## 4. Numerical controls and remaining work

The [runner](../verification/run_verification.py) checks ordered identities, mandatory tests, artifact structure and finite numbers. Integer counts, strings, booleans and types must match exactly. The default floating tolerance is 2% relative; only `zeta1_end` and `frac_time_cs2_negative` have nonzero absolute floors. Named numerical residuals have explicit upper bounds instead of relative comparisons to round-off noise. Runtime is not a performance target. Module-specific invariants can be much tighter. PNG hashes check provenance of the input JSON, not pixel equality across renderers.

A stronger physical claim would require a shared periodic two-field action, a microscopic origin for the V7 field, its damping and couplings, a full CMB likelihood including polarization, graviton and cuscuton loops, and nonlinear evolution beyond spherical or plane symmetry with fluids. Microphysical reheating, a tensor transfer function, thermal history at each fitted scale and a joint observational likelihood remain open.
