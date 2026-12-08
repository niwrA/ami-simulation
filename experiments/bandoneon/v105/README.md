# v1.05 - Advection sensitivity of downstream aerodynamic work

Same prescribed D5 strip, 800 Pa, 148.5018 um bending amplitude, 6407.3/11 Hz, 3 mm width, 220 um thickness, 100 um side clearance, 2.5 mm plate, 100 um rest offset. No freely moving reed, no synthesis changes. Starting state is the v1.04 50 um donor-cell cycle-7 checkpoint. The 25 um trial interpolates the staggered velocities onto the finer mesh and projects them during the first advance; its initial fictitious momentum is reset from the interpolated mask. It is not a converged fine-grid solution.

## Implementation

`transport_comparison.py` extends v1.04 convection budget and computes the exact transport actually applied by the modified solver in `cfd/solver/bandoneon_v22_projection.py`. The donor choice retains the original spatial derivative; the limited choice reconstructs upstream faces with minmod slopes, falling back to zero slope at solid/reservoir boundaries. A 50% blend of donor and centered differences is an additional exploratory control. All remain in the original advective form rather than a conservative momentum flux scheme. The same explicit Euler integration, pressure projections, viscosity and immersed-boundary penalty are retained. The centered kinetic/rotational partition is still approximate; the `upwind_remainder` column is now the transport remainder for whichever scheme is active, not necessarily upwind diffusion. Pressure integration and closure use the original discrete vertical momentum equation. No fitted force coefficients.

`verify_transport.py` compares a single full moving-boundary advance of the donor variant with the archived original solver. All velocity, pressure and returned diagnostic arrays agree exactly in this test. Smooth manufactured sine derivative RMS errors at 64/128/256/512 cells: donor 0.228415/0.111648/0.055169/0.027422; limited 0.058147/0.019925/0.006931/0.002430. This verifies the transport stencil on smooth prescribed data, not overall moving-boundary CFD accuracy or conservation.

## Results

`comparison.csv`: 50 um donor cycle 8 +12.79060 mW/m corrected total force work; limited cycle 8 -19.11884; limited cycle 9 -30.82249. Downstream pressure-work proxy at 100 um: +9.28767, -22.15703, -33.82381 respectively. Local acceleration contribution +21.32026, +22.07828, +22.10040; convection -12.26615, -44.43254, -55.97542. Rotational proxy -8.63199, -31.30756, -33.49554. Kinetic gradient -0.26364, -10.99423, -20.36057; remainder -3.37051, -2.13075, -2.11931. The largest completed-cycle pressure closure residual is 3.33e-15 N/m. Positive work supplies energy to the prescribed reed, negative removes energy. The second limited cycle is more damping and differs substantially from the first, so not periodic or settled. This sign reversal is evidence of scheme sensitivity, not proof the new scheme or either force prediction is correct.

MAC vertex vorticity-squared integral (enstrophy per axial span proxy, 0.5*integral omega^2 dA; m^2/s^2) sampled downstream of the moving reed by at least 2h, y<1 mm, abs(x)<1.6 mm and only vertices surrounded by fluid: cycle averages 4415.02, 8715.27, 8686.58 respectively. Outer transverse regions abs(x)>0.75 mm contribute 95.17%, 95.67%, 96.23%. Mean inlet flow 0.00808, 0.00812, 0.00807 m^2/s. Thus substantially different local rotational fields despite similar mean flow. The region uses a grid-dependent exclusion and is not suitable for direct 25 vs 50 um enstrophy convergence claims. `vorticity_comparison.png` displays phase-zero final saved fields of donor cycle 8 and limited cycle 9 using a common color scale, clipped at +/-200,000 /s; not identical elapsed times or evidence of converged vortices.

Partial checks, not full-cycle work: limited half time step 9.514% of period, blend 9.635%, 25 um donor 2.912%. At 30 degrees full/half time step limited downstream pressure proxy -0.03235/-0.03168 N/m, corrected force -2.43842/-2.43772 N/m, enstrophy 10758.3/10716.9 m^2/s^2. The early-time agreement does not establish full-cycle temporal convergence. Fine grid is an interpolated startup; a full cycle and subsequent settling remain outstanding. Initial concurrent execution was stopped by execution timeout; no completed output from that attempt is included. All retained histories/checkpoints are from subsequent successful sequential chunks.

## Reproduction

Archive includes the modified solver, original solver for verification, start checkpoint and matching histories/checkpoints. Python, numpy, scipy, pandas and matplotlib required. Keep CSV and checkpoint together for chunked continuation. `transport_comparison.py LIMIT SCHEME DX_UM CYCLE [DT_SCALE]` advances at most LIMIT steps to the specified cycle boundary and saves. For reruns from the shared starting state, move the corresponding output directory outside archive first; do not rerun an already completed cycle in place. Example commands (one thread):

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python verify_transport.py
python transport_comparison.py 1500 donor 50 8
python transport_comparison.py 1500 donor 50 8
python transport_comparison.py 1500 donor 50 8
# Limited and other cases can be continued in the same manner.
python transport_comparison.py 1500 limited 50 10
python transport_comparison.py 200 donor 25 8
python analyze_transport.py
python field_plot.py
```

The first three donor commands are for a fresh donor directory only. The limited cycle-10 command resumes the included end-of-cycle-9 state. The fine command resumes the included partial cycle. `setup_comparison.py` is retained as provenance only; it generated the already-modified solver and diagnostic from the v1.04 archive and must not be rerun in place. `analyze_transport.py` summarizes the cases listed in its source; extend the list for subsequent cycles. The plot uses final checkpoints and fixed cycle labels, so update it if the checkpoints advance.

No new audio or GitHub commit. Next: verify a conservative momentum transport method with known manufactured-flow benchmarks, complete temporal and spatial refinement with the pressure diagnostic, then re-evaluate whether the sign and phase of net reed work can be relied upon. Avoid calibrating sound synthesis to either current CFD result until that is resolved.
