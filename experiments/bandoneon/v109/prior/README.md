# v1.08 - Pressure-conditioned flow perturbations and source-plane diagnostics

Continuation of v1.07, prescribed transverse D5 strip at 582.48 Hz,
148.5018 um bending amplitude, 3 mm width, 220 um thickness, 100 um lateral
clearances, 2.5 mm plate. All new runs at 50 um with conservative
slope-limited transport. No freely moving reed, leather, acoustic radiation
or full axial geometry. This is not a validated instrument model.

## Procedure

`pressure_sweep.py` uses the common archived cycle-7 starting field from
v1.07. Velocity is scaled by sqrt(p/800) and pressure by p/800 before one
complete conditioning period at 0, 200, 500 or 800 Pa. It then symmetrizes
once and compares zero and 1e-4 m/s initial reflection-odd RMS seeds;
compact discrete-curl velocity seed has no reservoir-face velocity.
Conditioned flow is not assumed periodic or spatially converged. The
first complete period is recorded at every pressure. A second period is
recorded at 500 and 800 Pa. Total 12 recorded vibration periods plus four
conditioning periods. The interrupted initial attempt completed the
conditioned checkpoints but saved no measurement histories; subsequent
runs resumed from the conditioned states. Short chunks append history
and save the flow and force-momentum correction state. Reinitializing
pressure factorization may change last-bit numerical roundoff.

`source_planes.py` continues each 500/800 Pa end-of-second-period state
for one more complete period, four additional periods. The control is
symmetrized once again at that boundary, since roundoff had begun to grow
at 800 Pa. Not an untouched three-cycle control. Records rho*sum(v^2)*h
(normal momentum tensor flux, per axial span), left-minus-right flux and
signed rho*sum(v*abs(v))*h separately at fixed y=200,500,1000,2000,2600,
3500 um, referenced to the plate's upstream surface y=0. No pressure or
viscous stress contribution is included in this plane flux. The plane
flux cannot be identified with the net force on the reed or calibrated
far-field pressure. Different plane positions yield different proxies.

`analyze.py` validates monotonic unique finite histories and records
cycle-averaged corrected bending work, torsional generalized force RMS,
relative AC waveform differences and harmonic projections. Differences
are time-weighted RMS differences from control normalized by control AC
RMS. The derivative proxy uses the first 24 complex harmonic projections
of the end-of-step flow increments at the step midpoint, with the exact
initial boundary flux from the conditioned checkpoint (or previous cycle).
It avoids artificially enforcing periodicity across the endpoints.
The periodic Fourier differentiation comparison is included separately.
This is not a stationary spectrum or an acoustic power measurement.
`analyze_planes.py` uses the same derivative projection for normal momentum
flux with exact initial plane values and compares end-of-step phases.

## Results

First-period seed gain (relative to 1e-4 m/s): 0.2081, 17.8903,
346.5264 and 45692.0324 at 0,200,500,800 Pa. Zero-pressure seed decays;
all positive-pressure cases grow during this finite interval. These are
not Floquet multipliers, linear growth rates (800 Pa becomes nonlinear),
or estimates of the actual instrument instability threshold. Initial
conditioned base states differ by pressure and are not settled solutions.
Second-period AC flow differences 11.18% and 47.55% at 500 and 800 Pa.
Third-period differences 23.73% and 46.25%, respectively; bending work
control/seeded 31.50/17.22 and -11.58/-138.01 mW/m. Neither force prediction
nor flow statistics are converged. An increase in flow irregularity does
not imply an increase in upper harmonics: actual derivative h8-24 share
second cycle at 500 Pa 29.34% control versus 27.91% seeded, at 800 Pa
37.55% versus 27.13%.

Third-cycle normal momentum flux derivative h8-24 share at y=200 um:
500 Pa 45.09% control,78.08% seeded; 800 Pa 43.81%,61.12%. At y=1000 um:
500 Pa 81.56%,74.75%; 800 Pa 62.31%,47.06%. Thus local source enrichment
and suppression depend strongly on the plane, and the proxy is not a
radiation model. Left-right imbalance RMS at y=1000 um relative to mean
normal momentum flux: 19.43% and 43.33% for seeded 500/800 Pa. Strongly
asymmetric flow can modify both the volume-flow and momentum-flux proxy,
but no sound candidate is justified by these data alone.

## Reproduction

The archive contains the required solver and archived cycle-7 checkpoint
under prior/prior/work, plus prior/perturbation.py and all new histories
and restart states. Extract; use a clean copy without output folders
for new runs. Set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. From archive root:

```
python pressure_sweep.py 0 --periods 1 --seconds 6
python pressure_sweep.py 200 --periods 1 --seconds 6
python pressure_sweep.py 500 --periods 1 --seconds 6
python pressure_sweep.py 800 --periods 1 --seconds 6
```
Repeat each command until both cases report period 1; then for 500/800
repeat with --periods 2. The explicit intermediate period boundary must be
retained to reproduce the original adaptive step schedule. Conditioning
is done in one uninterrupted period and saved before the paired cases.
For each pressure 500/800 and label control/seeded run
`python source_planes.py 800 seeded --seconds 10` (substitute pressure and
label), repeating until each period reaches 1. Then `python analyze.py`
and `python analyze_planes.py`. Wall-clock chunk boundaries vary and
roundoff effects may affect nonlinear trajectories; saved histories
are the exact results analyzed here. Python requires NumPy, pandas, SciPy.

No new audio, no GitHub commit, existing reference instrument unchanged.
Next: collect matched source-plane histories at 25 um and different
immersed-boundary settings, include local pressure and surface forces
in acoustic source accounting, test pressure/geometry sensitivity and
couple only validated force/source behaviour into freely oscillating
reed model before listening tests.
