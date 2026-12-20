# v1.39 — coherent midpoint integration for the coupled D2 model

## Question

v1.37 removed excessive numerical damping of the outlet branch. v1.38 changed the integrator of the local jet equations alone, while the chamber pressures, reed motion and inlet still used a staggered sequence. Its large low-rate H22 changes did not survive refinement. This experiment asks whether the **same existing differential equations**, integrated at a common midpoint, converge more consistently.

This is an isolated research solver, not a change to the musical F reference or the production kernel. Frozen D2 B/C parameters and bounded emerging-edge coefficient are taken from v1.34; the acoustic source summation and harmonic estimator are inherited from v1.38. No fitted resonances, new harmonics, retuning, EQ or geometrical changes were introduced.

## Method

The state comprises six mechanical modal displacements and velocities, 64 local jet flows, the upstream/downstream cavity pressures, and the inlet/outlet flows. The reservoir pressure and valve lift are evaluated at the step midpoint. Block Gauss-Seidel iteration solves the implicit midpoint equations at a common time: chamber/port midpoint from the guessed flow and swept reed volume, local jet midpoint using the current midpoint clearance/losses and pressure difference, and modal velocity/displacement midpoint using the resulting jet force and pressure. Signed quadratic flow equations are solved analytically. Endpoints are recovered as twice the midpoint minus the old endpoint. The accepted state is independently substituted back into all midpoint equations to check the residual. Acoustic sources and displacement are sampled at the midpoint consistently.

Fixed-point tolerance 1e-9 in scaled variables (1000 Pa, 1e-3 m³/s ports, 1e-5 m³/s local flows, 1 mm displacement, 1 m/s velocity); limit 40 iterations. No fallback or implicit acceptance of a failed iteration: it throws. The tolerance sensitivity test uses 1e-11. The reference executable copies the v1.38 simulate function unchanged, and uses the same expanded analyzer. The reference is still staggered and uses outlet midpoint for both jet BE and jet midpoint comparisons.

Each complete run is 2.2 s, pressure ramps 650→350 Pa or 800→200 Pa, with 0.50–0.75 s and 1.65–1.90 s analysis windows. The normalized harmonic vectors are 64 independently selected spectral peaks relative to the strongest harmonic in each window; the RMS differences of the vectors give each harmonic equal weight, including weak ones. They are dB shape errors, not waveform or loudness errors. The 384 kHz coherent run is a numerical comparison reference, not ground truth or a physical recording. Bands are integrated one-sided, Hann-window-corrected squared pressure-proxy spectra, in dB relative to one squared model unit (not calibrated SPL). Finite-difference source derivatives retain their sample-rate-dependent attenuation, particularly at high frequencies. Source phases are relative to the coherent combined pressure at each harmonic peak; component magnitudes are not additive power fractions.

## Primary results: founder B, 650→350 Pa

| Solver | rate | Early H22 (dB) | Late H22 (dB) | Late H17–24 median | Late 4–8 kHz band | Late pitch error (cents) |
|---|---:|---:|---:|---:|---:|---:|
| Staggered outlet midpoint / jet BE | 96k | -19.34 | -17.86 | -17.91 | -69.94 | +21.30 |
| Staggered outlet midpoint / jet midpoint | 96k | -18.73 | -15.28 | -19.15 | -71.32 | +20.81 |
| Coherent midpoint | 48k | -20.70 | -17.89 | -18.17 | -69.48 | +21.50 |
| Coherent midpoint | 96k | -20.21 | -18.05 | -18.21 | -68.94 | +21.50 |
| Coherent midpoint | 192k | -20.14 | -18.09 | -18.22 | -68.81 | +21.50 |
| Coherent midpoint | 384k | -20.13 | -18.10 | -18.22 | -68.78 | +21.50 |

Against the coherent 384 kHz reference, late 64-harmonic-vector RMS error is 1.319 dB (staggered BE 96k), 3.026 dB (staggered jet midpoint 96k), 0.098 dB (coherent 96k), 0.020 dB (coherent 192k). Early errors respectively 0.777, 1.241, 0.124 and 0.023 dB. At 384k the staggered BE and jet midpoint late errors are still 0.270 and 1.287 dB. This is strong evidence for the numerical change, not for better physical timbre. The coherent 96k/384k late H22 difference is 0.051 dB. Outlet is still the dominant H22 pressure source (96k late magnitudes of lower jet, upper jet and outlet relative to combined: -21.25, -16.25 and -0.52 dB respectively; phases -152.0°, -24.1° and +6.3°).

The 96k B case requires mean 4.03 and maximum 5 iterations; max scaled equation residual 5.54e-12. Reducing the iteration tolerance 100-fold changes any early/late harmonic by at most 6.20e-8 dB. The integration discretization, not nonlinear iteration accuracy, dominates the differences above. Compare pitch to the inherited nominal D2 of 73.416 Hz; pressure sensitivity (roughly -5.1 to +21.5 cents) is not fixed.

## Robustness across geometry and pressure

All 11 coherent runs completed without fallback (including the tighter tolerance run), plus eight matched staggered reference runs. Alternative cases are not equally well resolved at 96 kHz:

| Case | Rate | Late H22 (dB) | Late H17–24 median | Late pitch error (cents) | 64-harmonic RMS error to same-case 384k (early / late dB) |
|---|---:|---:|---:|---:|---:|
| C, 650→350 Pa | 96k | -26.09 | -25.43 | +17.16 | 0.963 / 0.806 |
| C, 650→350 Pa | 192k | -25.86 | -25.28 | +17.22 | 0.188 / 0.087 |
| C, 650→350 Pa | 384k | -25.85 | -25.25 | +17.23 | 0 / 0 |
| B, 800→200 Pa | 96k | -19.19 | -20.30 | +31.05 | 0.238 / 0.523 |
| B, 800→200 Pa | 192k | -19.81 | -20.09 | +30.99 | 0.044 / 0.088 |
| B, 800→200 Pa | 384k | -19.90 | -20.04 | +30.97 | 0 / 0 |

C's late H22 was -21.21 dB in the staggered v1.38 jet-midpoint 96k run, substantially overstating its level relative to the converged coupled solution. The alternate B pressure regime's late pitch error was +23.86 cents in the staggered 96k run; the coherent high-rate result is +30.97 cents. Thus neither the apparent C harmonic improvement nor the apparent alternative-pressure pitch improvement is supported by this time-refinement test. The additional geometries/pressure regimes support 192 kHz for further screening, with higher-rate checks for important conclusions.

## Energy accounting

For frozen midpoint inertance, the existing pressure-volume exchange cancels algebraically between the chambers, jets, and reed modal pressure force. The discrete residual checks the remaining stored-energy changes against reservoir work, viscous/quadratic losses, port loss, modal damping, empirical drag, and empirical jet force work. The discrete identity is satisfied to numerical accuracy.

The existing local equation is I(x) dq/dt = dp − Rq − Kq|q|. It does **not** by itself account for the changing inertance contribution to d(0.5 I(x) q²)/dt. The experiment explicitly records the exact endpoint difference between actual and frozen-midpoint kinetic energy:
gdelta = 0.5 * ((I1-Im)*q1² − (I0-Im)*q0²).
This is an accounting term, not a new force or energy correction. The jet-force work term also has no explicit reciprocal term in the local flow equation. Both warrant physical derivation before changing the model: a moving fluid control volume can exchange energy through boundaries and momentum fluxes, so the correct additional terms cannot be inferred merely by forcing a bookkeeping identity to zero. At valve closure the inherited fixed zero-flow condition removes remaining inlet stored kinetic energy; the experiment logs that separately.

| Integrated term | B 96 kHz |
|---|---:|
| Reservoir work | 0.636383 J |
| Port inlet dissipation | 0.184050 J |
| Port outlet dissipation | 0.109302 J |
| Jet loss | 0.353627 J |
| Mechanical damping + drag loss | 0.003744 J |
| Empirical jet force work | +0.003287 J |
| Geometry term, signed accumulated | +0.011100 J |
| Geometry term, sum absolute step changes | 0.028482 J |
| Inlet closure loss | 6.12e-13 J |
| Stored state energy at end | 4.7146e-5 J |
| Whole-run identity residual after explicit accounting | 6.09e-13 J |

The signed geometry term is 1.74% of supplied work and the sum of absolute changes is 4.48%; signed geometry term remains +0.011104 J at 384 kHz. This persistence under time refinement is significant: the excess term is part of the continuous model's accounting, not a typical time-step error. It is not proof of unphysical energy creation without a verified moving-control-volume model. The near-zero residual is not evidence that the physical fluid–reed model conserves energy.

## Reproduce

From this directory (Node.js v24 was used):

    node coupled_midpoint.mjs B 96000 650 350
    node coupled_midpoint.mjs B 96000 650 350 1e-11
    node coupled_midpoint.mjs B 384000 650 350
    node coupled_midpoint.mjs C 192000 650 350
    node coupled_midpoint.mjs B 192000 800 200
    node reference_screen.mjs B 96000 650 350 mid
    node reference_screen.mjs B 96000 650 350 be

Each writes JSON with two windows, harmonic vectors, absolute band proxies, mechanical pitch differences, peak displacement, diagnostic source contributions and phases. Coupled runs additionally include pressure and energy statistics, iteration counts and accepted equation residuals. The saved result collections contain the original experimental outputs (reformatted only). Source and both CLI entrypoints were executed, and the copied reference simulation function was compared byte for byte with v1.38.

## Decision and limitations

Adopt the coherent integration approach for further *research* on this model, pending independent implementation parity and cross-note validation. Do not select or retune B/C on H22 alone. The real D2 recording has H10 and H22 near dominant levels; the model still substantially underpredicts those higher harmonics. The outlet-dominated H22 is now much less likely to be mistaken for a sampling artifact. No new audio or musical-version release; the listening F baseline remains untouched.

Next: derive local moving-volume inertance and reciprocal reed/flow work from the geometry and balance laws; test a physically defensible formulation without fitting the harmonic data first. Then test transferability to E2 and distinct notes/pressure regimes, and investigate physically measured housing/air-column resonances if needed. No attack-time metric was measured here; no physical calibration or independent recording validation was done.
