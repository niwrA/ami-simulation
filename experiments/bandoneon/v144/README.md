# v1.44 — wall thermoviscous and nonlinear outlet losses

## Motivation

The v1.43 distributed channel improved D2 tuning and harmonic richness, but
a level-matched listening comparison suggested overexcitation. Playback
was not digitally clipped (v1.43 peak -3 dBFS, v1.39 peak -11.05 dBFS).
The model itself nearly doubled the early lower-reed modal peak-to-peak
excursion (5.08 vs 9.72 mm for the 40 mm reed; not a measured tip
displacement). Late H25–64 median rose from -40.36 to -20.43 dB, whereas
the recorded benchmark is about -33.4 dB. The v1.43 wall resistance was
estimated at 1 kHz and held constant down to DC. This work asks whether
more physically grounded losses moderate the response **inside the coupled
simulation**, rather than imposing output EQ or clipping.

## Circular-duct approximation

Use the same v1.43 geometry, air volume, neck and source coupling. The
new model assumes a rigid circular cross-section of equivalent area A,
radius a=sqrt(A/pi), length cell dx, laminar linear oscillations,
adiabatic bulk compliance Cc, gamma=1.4 and thermal diffusivity
alpha=2.15e-5 m²/s. The gas is taken as rho=1.2 kg/m³, dynamic viscosity
mu=1.81e-5 Pa s and sound speed 343 m/s. Wall temperature is fixed.
These air properties and shape are assumptions, not measurements.

The exact circular-duct viscous series impedance and thermal shunt
admittance (Laplace variable s, modified Bessel I_n) are:
  xv = s a² / nu, nu = mu/rho
  xt = s a² / alpha
  Z = mu dx/(A a²) * xv * I0(sqrt(xv))/I2(sqrt(xv))
  Y = s Cc * [1 + (gamma-1) * 2 I1(sqrt(xt))/(sqrt(xt) I0(sqrt(xt)))].
The passive rational approach follows the family of Zwikker–Kosten
approximations discussed by Bilbao and Harrison, [Optimisation techniques
for finite order viscothermal loss modeling in acoustic tubes](https://www.ness.music.ed.ac.uk/wp-content/uploads/2016/12/ISMRA_2016_bilbaoharrison.pdf)
(ISMRA 2016). See also the [frequency-dependent viscous resistance and
low-frequency limitation of boundary-layer estimates](https://pmc.ncbi.nlm.nih.gov/articles/PMC4257962/)
in the tube benchmark literature.

Subtract bulk inertance and exact Poiseuille resistance Rdc=8 mu
dx/(A a²) from Z. Subtract adiabatic shunt from Y. Fit dimensionless
remaining terms to sum(w_k x/(x+lambda_k)) by nonnegative least squares,
using log frequency sampling over x=i*[0.01,2e7], poles from low Bessel
eigenvalues and a geometric high-frequency grid. This does not fit
recorded bandoneon spectra. The universal dimensionless viscous
approximation has 14 positive weights (maximum relative complex error
0.3615%, RMS 0.1472%); thermal has 15 (max 0.2805%, RMS 0.1277%).
DC slopes are 0.333408 and 0.999870 respectively, near their exact
1/3 and 1 limits. See fit_pipe.py and pipe_fit.json.

The time-domain realization for each memory element is
  z' = lambda (x-z), y = w(x-z).
Its stored energy is w z²/(2 lambda), absorbed power x*y,
and dissipated power w(x-z)². Scale the rate and weights by the
physical diffusivity and geometry. Use x=q for series pressure-drop
elements, x=p for shunt volume-flow elements. All weights and rates
are nonnegative. At the implicit midpoint the histories and linear
coefficients can be eliminated analytically; the network retains its
pre-factored tridiagonal pressure solve. Include storage and dissipation
in the same-time energy audit.

In the independent finite-volume frequency-domain test, rational vs
exact Bessel line gain differs by at most 0.00936 dB on the evaluated
2–8000 Hz grid, with all sampled driving-point real impedances positive.
For 160 mm/80 cells, the first three v1.43 peaks (516, 1550, 2584 Hz)
give approximately 27.16, 27.19, 27.23 dB flow gain, vs the new peaks
(510, 1540, 2572 Hz) and 26.87, 24.70, 23.39 dB. The higher modes
are damped more in the linear network, but the nonlinear reed excitation
must be tested directly.

## Additional outlet loss

At high acoustic amplitudes, flow separation at an open tube can
dissipate energy, depending on edge geometry: Buick et al.
[JASA 129(3), 1261–1272 (2011)](https://pubmed.ncbi.nlm.nih.gov/21428489/)
and Atig, Dalmont and Gilbert [CR Mécanique 332, 299–304 (2004)](https://comptes-rendus.academie-sciences.fr/mecanique/articles/10.1016/j.crme.2004.02.008/).
We add a deliberately simple quasi-steady bidirectional quadratic
outlet loss, not a reconstruction of their unsteady experiments:
  delta p_loss = K_exit q |q|,
  K_exit = xi * rho/(2 A_out²), A_out=rho*0.008/I_out.
xi=1 corresponds to fully dissipating the exit velocity head in a
large reservoir; 0.5 and 2 are sensitivity values, not measurements.
Prior empirical linear neck resistance remains intact, since its
physical constituents are not documented. This could double count
some losses, so it is only a diagnostic hypothesis.
The pressure system with prescribed terminal outflow is linear.
Compute the response to unit outlet flow and solve the resulting scalar
monotone quadratic for midpoint outlet flow exactly. Dissipated power
is K_exit |q|³; no output amplitude limiter is applied.

## Results (screen at 96 kHz)

Same B founder, 650 to 350 Pa, duration 2.2 s, early 0.50–0.75 s,
late 1.65–1.90 s. All rows use inherited harmonic and mechanical
diagnostics. Absolute band dB is a model-unit reference, not calibrated SPL.

| Case | Early reed p-p mm | Late reed p-p mm | Late pitch cents | Late H25–64 median dB | Late 4–8 kHz dB |
|---|---:|---:|---:|---:|---:|
| v1.39 lumped control | 5.08 | 4.48 | +21.50 | -40.40 | -68.94 |
| v1.43 160mm | 9.71 | 7.39 | +3.59 | -20.54 | -49.79 |
| v1.44 160mm viscosity only | 10.29 | 8.15 | +4.61 | -17.25 | -49.51 |
| 160mm thermoviscous | 10.29 | 8.15 | +4.54 | -17.78 | -50.64 |
| 160mm thermoviscous, exit xi=0.5 | 10.17 | 8.05 | +4.01 | -18.57 | -51.66 |
| 160mm thermoviscous, exit xi=1 | 10.06 | 7.96 | +3.50 | -19.42 | -52.24 |
| 160mm thermoviscous, exit xi=2 | 9.85 | 7.78 | +2.51 | -19.71 | -51.91 |
| 120mm thermoviscous | 9.01 | 7.56 | +18.13 | -21.11 | -50.35 |
| 80mm thermoviscous | 7.20 | 6.46 | +24.89 | -27.26 | -51.98 |
| 80mm thermoviscous, exit xi=1 | 6.94 | 6.30 | +23.14 | -28.71 | -53.76 |
| 40mm thermoviscous | 5.62 | 4.93 | +23.03 | -35.68 | -59.65 |

The 160 mm wall loss drops from 0.1021 J in v1.43 to 0.01589 J in
v1.44 (0.01520 J viscous + 0.000688 J thermal). The constant 1 kHz
resistance was also providing substantial artificial steady-flow loss;
more realistic frequency-dependent loss increases pressure-source work
from 0.5960 to 0.6795 J and the reed drive, even as it damps the higher
linear resonances. Adding a simple outlet
loss partly reverses the effect, but no case combines the earlier
tuning improvement, restrained mechanical excitation and representative
highest harmonics. The 80 mm path is a moderate candidate but pitch
error and H22 remain problematic; shorter path lengths are not evidence
of measured geometry.

## Refinement and decision

12 full coupled runs completed, including combined refinements at
192 kHz and half cell length for selected cases:

| Case at 192 kHz | Early p-p mm | Late p-p mm | Late pitch cents | Late H25–64 median dB | Late 4–8 kHz model dB |
|---|---:|---:|---:|---:|---:|
| 160mm N80, xi=1 | 10.08 | 7.97 | +3.08 | -20.13 | -52.08 |
| 160mm N80, xi=2 | 9.87 | 7.79 | +2.11 | -20.05 | -51.62 |
| 80mm N40, xi=1 | 6.99 | 6.33 | +23.07 | -28.23 | -55.13 |

Combined time and mesh refinement changes the late absolute high band by
0.17/0.29/-1.37 dB respectively. The 64-harmonic RMS differences are
0.91/1.19/3.59 dB respectively: the shorter model is not spectrally
converged. Time and mesh error are not independently separated.
No run failed nonlinear iteration; max scaled accepted equation
residual 1.66e-10, max duct-step energy discrepancy 6.06e-16 J,
max whole-run accounting discrepancy 7.55e-13 J. The old empirical
reed work and geometry-dependent inertance remain unresolved, as in v1.43.
Neither numerical accounting nor the exact circular-pipe reference
establishes that the hypothesized uniform channel corresponds to the
actual instrument. Linear thermoviscous assumptions also do not capture
turbulence, bends, edges or large mean flow, and the final sound proxy is
still uncalibrated.

**Decision:** retain the passive thermoviscous implementation as
research infrastructure, but do not adopt any variant as a better
listening candidate. No new audio is claimed. Next explore a shorter
local reed chamber opening into a wider housing with measured or
plausibility-constrained volume, multiple flow paths and a radiation
termination. Explicitly track local pressure and reed displacement,
rather than optimising just the output spectrum. The aim is to retain
the genuine spatial acoustic feedback without the excessive resonant
drive of one narrow uniform long channel. The preferred musical F
reference remains unchanged.

## Reproduce

Node.js and Python (NumPy/SciPy for fit and independent network screen):

```sh
python fit_pipe.py
python network_screen.py
python run_screen.py /tmp/v144 --jobs 2
# Or collect finished raw runs:
python run_screen.py /tmp/v144 --collect-only
```

Files: fit_pipe.py + pipe_fit.json (dimensionless positive fit),
thermoviscous_duct.mjs (passive state realization and optional
nonlinear exit), coupled.mjs (same-time inherited nonlinear reed solver),
network_screen.py + network_results.json (independent frequency check),
run_screen.py + coupled_results.json (full run metrics and audits).
No actual sound recordings or private recordings are included.
