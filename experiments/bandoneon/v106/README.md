# v1.06 - Conservative momentum transport and numerical validation

Prescribed D5 strip, 800 Pa supply pressure, 148.5018 um bending amplitude,
582.48 Hz, 3 mm width, 220 um thickness, 100 um side clearance,
2.5 mm plate, 100 um rest offset. Same reference geometry and cycle-7
checkpoint as v1.05. This is not a freely oscillating reed or sound synthesis.

## Implementation and verification

`work/conservative.py`: shared staggered dual-cell momentum fluxes;
conservative donor and minmod-limited variants. Reservoir-normal half cells
use doubled normal flux divergence. Advected velocity is zero at inactive
faces; flux into inactive control volumes is a wall exchange diagnostic, not
an independently resolved surface traction. The inherited viscous stencil,
explicit first-order time integration, pressure reservoirs, and immersed
boundary remain unchanged. `verify_flux.py` verifies the actual nonperiodic
flux telescoping and a separate periodic manufactured scalar transport
stencil. `verify_mac.py` checks the actual initial MAC state: active dual-cell
velocity divergence <9e-11 /s and momentum flux accounting closure <4e-17
in the reported units. This is discrete transport conservation, not a
complete moving-boundary momentum/energy audit.

An initial implementation inadvertently inherited Full.advance's explicit
super().step() call, bypassing the new transport. The pressure reconstruction
caught this (0.057--0.096 N/m closure). Those runs are excluded entirely;
corrected advance calls self.step() and valid maximum closure <4.3e-15 N/m.

Independent lid-driven square cavity benchmark at Re=100, using the same
flux code but a separate Neumann DCT pressure projection and fixed no-slip
walls. Reference centerline values: Ghia, Ghia & Shin, JCP 48 (1982), 387-411,
doi:10.1016/0021-9991(82)90058-4, Table I Re=100, transcribed at
https://gist.github.com/ivan-pi/3e9326d18a366ffe6a8e5bfda6353219.
RMS velocity error relative to lid speed: n32 donor 0.012424, limited
0.002077; n64 donor 0.005669, limited 0.001648. All advance to t=20,
velocity rate <=3.0e-6. This is a fixed-boundary flow benchmark only.

Schur acceleration adapts the v78 exact static exterior elimination. At
50 um, 50 matched steps per scheme agree to <=2.5e-14 m/s, <=2.2e-11 Pa,
<=3.6e-14 N/m; median step time ~0.0077 to 0.0045--0.0047 s. Optional
cached Cholesky preconditioner (PCG and direct fallback) tested over 100
matched 25 um steps: <=2e-12 m/s, 4.75e-10 Pa, 4.52e-13 N/m differences;
full operator relative residual <=9.46e-13; median ~0.0251 to 0.0229 s.
Acceleration does not change governing discrete equations. Early cycle-8
and cycle-9 simulations used full banded projection, cycles 10-11 used
Schur direct, cycles 12 onward used cached Schur with residual checks.
The 25 um cycle used Schur direct then cached. 

## Results

`comparison.csv`: 18 new completed cycles: six conservative donor (50 um,
cycles 8--13), ten conservative limited (50 um, cycles 8--17), one
conservative limited at half time step (50 um cycle 8), one conservative
limited at 25 um (cycle 8). Also three archived v1.05 comparison rows.
Positive work supplies mechanical energy to prescribed reed.
Donor cycle 13 +31.0601 mW/m, change from cycle 12 about 0.020%.
Limited cycle 8 -0.4663, 9 +21.9652, 10 +41.5258, 11 +50.7948,
12 +12.0910, 13 +15.5659, 14 -17.8415, 15 +20.2064, 16 +23.8503,
17 -48.9419 mW/m. Late six cycles mean +0.8217, sample SD 28.5489 mW/m;
not a confidence interval or proof of a statistically stationary flow.
Half dt cycle 8 +2.4195, 25 um cycle 8 -19.1677 mW/m. The latter starts
from interpolated original donor cycle-7 checkpoint; it is a transition
cycle, not a converged fine-grid solution. First-step momentum reset
accounts for the interpolated mask. Pressure and convection decomposition
are proxies; centered rotational split is not exact physical partition.
Enstrophy sampling excludes a 2h region, so no direct cross-grid claim.

Final reflection asymmetry of v (norm(v-v_mirrored)/norm(v)): 50 um
donor 1.10e-4; 50 um limited 1.062; 25 um limited 2.39e-6; half-dt
50 um limited 3.42e-9. Different elapsed periods, so not matched-time
convergence data. The strongly asymmetric late limited result motivates
controlled perturbation growth tests rather than enforced symmetry.

## Reproduction and limitations

Archive contains code, original shared checkpoint, final continuation
checkpoints, full cycle summaries and reduced per-step histories (time,
force, velocity, flow, enstrophy, 100 um pressure budgets). Full original
CSV histories are retained in the working directory but not bundled.
To restart cleanly from the original checkpoint, move the corresponding
output directory outside work first. To continue from final checkpoint,
use the next cycle number; the included reduced histories are not suitable
for resuming an incomplete cycle, but every included new cycle is complete.

From `work/`:
```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python verify_flux.py
python verify_mac.py
python verify_schur.py
python cavity.py 32 0
python cavity.py 32 1
python cavity.py 64 0
python cavity.py 64 1
python run_flux.py 600 fluxlimited 25 9
python run_flux.py 1800 fluxlimited 50 18
```
Repeat chunk command until progress=100%. Cache benchmark reads final
fine checkpoint, so it will be a new test state versus archived numbers.
No free-reed synthesis changes, no audio output, no GitHub commit. No
converged sign or magnitude of excitation; conservative formulation
improves independent benchmark but does not validate immersed-boundary
forces. Further refinement, temporal convergence and controlled symmetry
perturbation tests needed. Do not select or amplify a force based on these
results. Approved performance audio is unchanged.
