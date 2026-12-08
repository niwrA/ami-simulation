# v1.04 - Downstream convection and rotational-flow pressure budget

Continuation of v1.03 and v1.02, unchanged prescribed D5 strip at 800 Pa: reed width 3 mm, side clearances 100 um, thickness 220 um, plate depth 2.5 mm, rest offset 100 um, bending amplitude 148.5018 um, frequency 6407.3/11 Hz. This is a two-dimensional immersed-boundary CFD calculation, not a freely oscillating reed or a measured instrument. No audio or playable-instrument changes.

## New diagnostics

`momentum_budget.py` resumes the archived v1.02 fine-grid checkpoint at the end of period 5 and advances one full period. For the existing staggered-grid vertical momentum equation, reconstruct the individual pressure contributions by integrating each acceleration term vertically from the zero-pressure downstream boundary. The last half-cell receives half weight. Use precisely the advection, viscosity, and penalty terms of the original solver. The reconstructed contributions sum to the original pressure in the sampled columns to floating-point precision. This is an algebraic identity of the discrete equations, not continuum validation. Probe locations follow the moving reed; the central half and outer quarters of the width are integrated separately. Pressure work proxies are cycle averages of mean-subtracted span-integrated pressure times prescribed reed velocity, not separately measured surface tractions.

`convection_budget.py` resumes the new period-6 checkpoint and advances period 7. The vertical convective acceleration is decomposed using the continuous identity (u*d_x+v*d_y)v = d_y((u^2+v^2)/2)+u*(d_x v-d_y u). The implementation uses centered differences and the interpolated transverse velocity. The kinetic term is a product-form approximation, not the exact discrete gradient of squared velocity. The rotational term is a centered vorticity proxy. The upwind remainder is the exact difference between the original donor-cell transport and the sum of these centered estimates; its interpretation includes numerical discretization effects. Neither the remainder nor the rotational estimate alone establishes the true physical dissipation. A finer-grid and less diffusive scheme comparison are needed.

`potential_convective.py` extends v1.03 fixed-interface stepped potential-flow basis at 50, 25 and 12.5 um. Supply measured CFD inlet flux plus W times reed velocity as gap flow, as in v1.03. Include a column-wise Bernoulli kinetic pressure difference relative to outlet, estimated from gradients of the potential basis. This is a diagnostic pressure correction only, not a new dynamically coupled energy-consistent model. Fixed-interface locations do not exactly match the moving CFD probes; potential outlet boundary and velocity sampling also limit the comparison. No fitted coefficients. Archived coarse/fine period 5 and new fine period 6 are evaluated. These are different resolutions and successive periods of the same imposed motion, not independently varied experimental conditions.

## Results

Fine CFD periods 6 and 7 each take 3861 steps. Total corrected reed force work: 12.77710 and 12.78520 mW/m (cycle 5: 12.76367). Maximum pressure-budget closure across probe samples: 6.4e-16 and 6.1e-16 N/m, respectively. Full field convergence and grid convergence are not established.

At 100 um in period 6, downstream total pressure-work proxy 9.27192 mW/m = 21.32649 unsteady - 12.28824 convection + 0.23367 viscous. Penalty contribution zero at these probes. Period 7: 9.28155 = 21.32224 - 12.27429 + 0.23360. Period 7 convection partition: -0.26664 kinetic gradient, -8.63604 rotational estimate, -3.37161 upwind remainder. Of rotational contribution, -6.12594 is from outer quarters, -2.51011 from central half. At 300 um, pressure work 7.01256, unsteady 19.64169, convection -12.93496, viscous 0.30583 mW/m. At 1000 um, pressure work -0.86318, unsteady 15.06637, convection -16.14014, viscous 0.21060. These are sampled pressure correlations, not local energy generation or irreversible dissipation measurements.

At 12.5 um potential resolution, using period-6 CFD airflow, the 100 um downstream combined-region H1 error relative to CFD pressure is 49.58% without kinetic correction and 135.82% with it. H1-H12 errors 42.62% and 105.27%. Work/phase: unsteady prediction 15.07876 mW/m / -23.32788 deg, with correction 15.29353 / +26.15232 deg, CFD reference 9.27192 / -46.82324 deg. Compared to the decomposed CFD unsteady term alone, potential unsteady H1 error 27.97%. The kinetic correction has the wrong magnitude/phase to account for the original convective pressure contribution. Results point to resolved rotational flow and moving-boundary geometry as candidates, not a validated new aerodynamic closure. Coarse and fine period-5 data also show worsening total H1 error with the kinetic correction. No claim that these diagnostics determine real instrument timbre or high-harmonic sound.

## Reproduction

Requires Python, NumPy, SciPy, pandas, numba. All new scripts completed in the research environment. To reproduce from the included v1.02 initial checkpoint, move the generated `cycle6_budget.csv`, `cycle6_checkpoint.npz`, `cycle7_budget.csv`, `cycle7_checkpoint.npz` outside the working folder first. Keep checkpoint and matching CSV together during resumptions. From archive root:

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python momentum_budget.py 10000
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python convection_budget.py 10000
PYTHONPATH=prior OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python potential_convective.py
```

Smaller step limits permit chunked continuation. The archived results and checkpoints are included, along with prior solver, potential basis dependencies and reference histories. No raw user recordings, no new GitHub commit in this turn.

Next numerical validation: repeat the pressure decomposition at 25 um CFD resolution, and compare the donor-cell calculation with a verified less diffusive transport method. Examine local time-resolved vorticity and convection in the jet region, rather than adding an empirical force multiplier. Subsequently test pressure/amplitude variation and coupled reed dynamics.
