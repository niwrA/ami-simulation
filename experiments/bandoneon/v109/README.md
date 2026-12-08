# v1.09 - Absolute harmonic content, fixed-slot momentum balance, grid and penalty sensitivity

Continuation of v1.08. All runs use the prescribed D5 strip, 582.48 Hz,
148.5018 um bending amplitude, 800 Pa. No self-excited mechanical motion,
no leather model, no acoustic radiation or audio render in this experiment.

## Main results

Archived v1.08 H8-24 absolute squared coefficient sums (not normalized to
H1-24) increase by 1.95 to 3.85 dB at all six downstream planes at 800 Pa.
At 500 Pa the change is +1.52,+2.86,+0.82,-8.81,-4.80,-3.53 dB at
200,500,1000,2000,2600,3500 um, respectively. Relative harmonic share
and absolute harmonic strength are different. The values are local
momentum-flux derivative proxies, not SPL or acoustic energy.

Two 50 um full periods replayed from v1.08 end-of-second-period states,
with the same one-time symmetrization of the control and initial momentum
correction. Replayed plane histories have maximum relative AC RMS
error <8e-10 percent against archived output, despite chunk restarts.
The seeded case has strong asymmetry at start: not a fresh perturbation.

`refine.py` records normal momentum flux and sampled cross-sectional
pressure thrust. Pressure is the average of adjacent cell pressures at
velocity faces, with zero reservoir pressure at 3500 um. Sum of the two
is an approximate stress-flux diagnostic, not far-field radiation, not
an exact surface integral including viscous stress. At 200 um the
asymmetric/symmetric H8-24 change falls from +3.847 dB (momentum only)
to +0.510 dB (momentum + pressure); at 1000 um from +2.962 to +1.860 dB.
At 2000 um it rises from +1.962 to +3.817 dB. The harmonic projections
use actual increments including the initial value, over one period only.
This does not assume a stationary periodic spectrum.

Two fixed vertical-momentum control volumes span velocity-node rows
from 200 to 1000 and 1000 to 2000 um, inclusive, on each grid. Actual
control-volume boundaries are half a grid cell outside those nodes.
There is no moving-mask overlap in these slabs. Storage equals the sum
of discrete conservative convective transport, viscosity, and pressure
gradient from both projections. Convection also equals the difference
in the actual numerical fluxes at the dual faces. All residuals are
below 4.2e-15 N/m over recorded steps. This verifies discrete accounting,
not continuum accuracy. At 200-1000 um in 50 um control/seeded, mean
convection = -0.4603/-0.2473 N/m; mean pressure = +0.4660/+0.2513 N/m.
The mean and fluctuating balances must be considered together.

The 25 um starts are bilinear interpolation of the respective 50 um
fields, static-wall masking and homogeneous pressure projection. They
are not settled fine-grid solutions or conservative exact prolongation.
Completed 0.28966 control and 0.26463 seeded periods, not full periods.
Matched comparison is over phase 0.002-0.25 (uniform end-of-step phase
interpolation). At phase .25 the seeded odd velocity RMS is 5.721 m/s
(50 um) and 6.648 m/s (25 um). At 1000 um momentum AC RMS over this
interval: control/seeded .13466/.23140 N/m (50 um), .23239/.36481 N/m
(25 um). Combined momentum-plus-pressure AC RMS: .09927/.12542 and
.15781/.05323 N/m respectively. The sign of the seeded-control change
in the combined proxy reverses. No fine-grid spectrum or cycle work
claim is justified yet.

At 50 um two additional full seeded periods use half and double the
original immersed-boundary penalty time scale eta=1.25e-8 s. Same
initial velocity and pressure; first quarter checkpoint boundaries
may differ from baseline adaptive step schedule. Maximum RMS boundary
slip is .02338/.04534/.09115 m/s for eta scales .5/1/2. Final odd RMS
4.566/4.951/4.868 m/s. Mean bending work +35.09/-138.01/-45.54 mW/m.
These are single nonlinear trajectories, not converged statistical
estimates; changing the penalty can alter the trajectory, not just
surface-force evaluation. Do not select eta by desired excitation sign.
Strong asymmetry persists but work and local source statistics remain
sensitive to boundary treatment. No calibrated new synthesis candidate.

`fast_pressure.py` tests alternative full sparse graph LU reuse with
preconditioned CG and full operator residual checks. 100-step comparison
against existing Schur method from 50 and 25 um checkpoints. Relative
pressure residual <1e-12, maximum velocity difference <2.4e-13 m/s,
pressure <1.2e-10 Pa. Slower on current runtime: 1.40 vs .88 s at 50 um,
4.92 vs 4.11 s at 25 um. Not used in measurement trajectories.

## Reproduction and restart

Requires Python, NumPy, pandas, SciPy. Set OPENBLAS_NUM_THREADS=1 and
OMP_NUM_THREADS=1. Included prior/ contains exact source dependencies,
initial states and reference histories used for analysis. To continue
fine cases from supplied checkpoints, run in archive root:

```
python refine.py 25 control --seconds 15
python refine.py 25 seeded --seconds 15
```

Repeat for complete first period; `--periods 1` is default. To reproduce
fresh runs move output directories aside. Use `python refine.py 50
control --seconds 15` and equivalent seeded. For penalty variants use
`python refine.py 50 seeded --eta-scale .5 --periods .25 --seconds 15`
(and 2 instead of .5), then --periods 1 after the quarter completes.
Chunk timings vary and long nonlinear trajectories may diverge at roundoff.
The saved histories are the exact analyzed results. Run
`python analyze_refinement.py`, `python analyze_penalty.py`, optionally
`python benchmark_pressure.py` (timing not deterministic). For further
fine-grid study complete full cycles at 25 um, compare statistics over
multiple phases/periods and boundary treatments. Improve immersed
boundary and eventually use a consistent acoustic source integral;
only then couple validated forces to freely moving reeds.

No new audio or GitHub commit. Original playable instrument and approved
Oblivion reference unchanged. Private real recordings not included.
