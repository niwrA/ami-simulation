# v1.07 - Controlled reflection-odd flow perturbations

Continues v1.06 prescribed D5 strip, 800 Pa, 148.5018 um bending amplitude,
582.48 Hz; 3 mm width, 220 um thick reed, 100 um clearance and 2.5 mm plate.
No free reed motion, no audio output and no changes to the playable instrument.

## Method

`perturbation.py`: symmetrize the archived starting velocity and pressure
once, then add a compact divergence-free velocity perturbation constructed
as the discrete curl of a symmetric streamfunction. Its support is in the
fluid on the downstream side; it has odd reflection symmetry as a velocity
field. No symmetry enforcement during subsequent evolution. Initial global
active-face RMS amplitude 1e-4 m/s, with an additional 1e-2 m/s sensitivity
case and a zero-amplitude control. Initial divergence <=2.85e-10 /s.
50 um cases start from the original shared cycle-7 checkpoint; 25 um starts
from the archived conservative limited cycle-8 checkpoint. The matched
coarse case restricts fine velocity by face averaging, masks the slightly
different outer voxel wall, and uses a homogeneous pressure projection to
repair divergence before seeding. This matches the time and approximately
the resolved starting field, not the exact physical wall geometry or an
established periodic solution. CFL-adaptive time steps; resume from saved
state in bounded execution chunks, reconstruct pressure factorization.

Odd RMS: half-sum of horizontal velocity with its horizontal reflection,
half-difference of vertical velocity with its reflection, RMS across all
active staggered faces (unweighted, including fictitious fluid within reed).
`matched_phases.csv` interpolates this measure at identical cycle phases.
`cycle_summary.csv` uses overlap-weighted time integrals across each period.

## Results

Seven perturbation histories, ten full vibration periods. Small 50 um
limited seed grows to 0.104465 m/s after one period, versus 0.0523448 m/s
at half dt and 9.46327e-5 m/s with donor-cell. At 0.75 periods, limited
amplitudes 0.00527903 and 0.00495068 m/s respectively. The 100x larger seed
has approximately 96x the amplitude at 0.5 periods; nonlinear saturation
and differing trajectories subsequently invalidate linear scaling. Zero
seed remains <=2.28e-12 m/s for one period. The small donor case grows in
its second period to 0.001517 m/s, so it is not proven stable.

Matched initial fine/coarse: initial amplitude 1e-4 m/s; after one period
25 um 2.13827 m/s and restricted 50 um 0.0658019 m/s. Mean bending work
+13.4213 and -72.9240 mW/m respectively: force sign and magnitude still not
spatially converged. These are transient periods, not Floquet multipliers,
stationary statistics or measurements of an actual instrument.

`energy_budget.py`: exact discrete reflection-odd kinetic-energy identity
for explicit momentum update (advective work, viscous work, quadratic
forward-Euler increment), first projection, and moving-mask plus second
projection. Uses half-volume reservoir-normal faces. The state evolution
uses the same solver equations; floating-point roundoff can differ.
Three complete 50 um audited periods: limited full/half dt and donor.
Limited full-dt advective work +2.681e-7 J/m, viscosity -2.686e-8 J/m,
explicit increment +4.838e-9 J/m; half dt +6.814e-8, -6.954e-9,
+7.776e-10 J/m. First projection and combined mask stage net negative.
Maximum per-step closure <=8.21e-23 J/m on these 50 um audits.

`flux_split.py`: center-vs-reconstructed flux diagnostic, using exactly the
same advecting speeds, masks and reservoir fluxes. Centered flux not used
to advance state. Continued fine and matched coarse histories from their
respective saved states. Fine audited interval 0.595596--1 period:
centered transport +1.35845e-4 J/m; reconstruction correction -1.09176e-5
J/m; viscosity -2.70357e-5 J/m; explicit increment +6.13514e-6 J/m.
Matched coarse interval 0.541155--1: centered +1.20131e-7 J/m;
reconstruction -9.94180e-9 J/m. Combined mask/second projection negative
in both. Maximum per-step closure <=5.31e-20 J/m. Intervals differ; do not
interpret their integrated magnitudes as a convergence ratio. These are
numerical energy decompositions (including fictitious fluid), not an exact
physical shear-production or whole fluid/solid energy balance.

`summarize.py` also calculates an illustrative one-way isolated strip
response to the recorded generalized torsional force. Dry frequency
6407.3 Hz and modal mass per span 0.001716 kg/m; Q=30/100/300 is assumed,
not measured. Exact constant-force integration from rest, no torsional
feedback or axial projection. At Q=100 the fine case reaches only
0.0220 um peak edge motion over one cycle, versus 0.000341 um for matched
coarse. Longer 50 um histories are not directly comparable with one
period. This is not a prediction of the actual reed torsion or sound.

## Reproduction

The included prior/work subset contains the v1.06 solver and two initial
checkpoints required by this iteration. From the extracted archive:
```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python perturbation.py --name limited_small --cycles 2 --seconds 15
python perturbation.py --name limited_large --amplitude .01 --cycles 2 --seconds 15
python perturbation.py --name donor_small --scheme fluxdonor --cycles 2 --seconds 15
python perturbation.py --name limited_half --dt .5 --cycles 1 --seconds 15
python perturbation.py --name limited_zero --amplitude 0 --cycles 1 --seconds 15
python perturbation.py --name fine_small --dx 25 --cycles 1 --seconds 15
python perturbation.py --name matched_coarse --matched-fine --cycles 1 --seconds 15
python energy_budget.py fluxlimited 1 budget_limited 15
python energy_budget.py fluxlimited .5 budget_half 15
python energy_budget.py fluxdonor 1 budget_donor 15
python summarize.py
```
Repeat chunk commands until target period reached. Move named output
folders aside for fresh runs. For flux-split reproduction switch from
perturbation.py to `python flux_split.py fine_small 25 15` near 0.5956
period, and `python flux_split.py matched_coarse 50 15` near 0.5412 period;
wall-time chunk stopping points vary. All provided histories are complete.
No new GitHub commit. No audio review needed yet: evidence of asymmetric
flow amplification strengthens, but neither bending work nor torsion
magnitude has converged. Next: matched-state 25 um time-step refinement,
longer fine histories, and investigate sensitivity to immersed boundary
and near-edge geometry before feeding forces back into sound synthesis.
