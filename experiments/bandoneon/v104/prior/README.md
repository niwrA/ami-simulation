# v1.03 - Two-sided reciprocal airflow and fixed downstream slot

Scope: prescribed D5 transverse strip, 3 mm width, 220 um reed thickness, 100 um side clearance, 2.5 mm plate, 100 um setting, sinusoidal bending amplitude 148.5018 um, frequency 6407.3/11 Hz. References are archived v102 cycle 5 coarse and fine CFD histories (included), not measured instrument data. All forces/powers per axial metre. No freely oscillating reed or audio rendered. No change to playable instrument or remote repository.

## Physics

Retain v100 upstream potential-flow kinetic energy and gap losses. Add a reciprocal downstream kinetic energy quadratic in total gap flow Q and reed velocity v: T=0.5*A*Q^2+B*Q*v+0.5*C*v^2, where the coefficients sum across both regions and the existing overlap contribution. Both upstream and downstream reservoir fluxes are Q-W*v for the prescribed rigid vertical motion. For a fixed downstream boundary, solve Laplace's equation with inlet flux profile Q/(2*g) on two projected side openings, -v on the reed, impermeable lateral walls, and zero potential at the outlet. The quadratic inertance matrix is obtained from the integrated boundary potential work. With velocity-independent coefficients and no independent chamber storage, canonical p=A*Q+B*v evolves as pdot=P-R*Q-K*Q*abs(Q); reciprocal force is 0.5*A_b*Q^2-B*Qdot-C*vdot-0.5*C_b*v^2-W*P. Implicit midpoint for p, analytic prescribed v/acceleration, finite difference coefficient derivative. Energy identity as v100; no fitted force multiplier. Positive-definite matrices checked. Downstream pressure in the fixed potential model is the unsteady pressure term rho*d(negative potential)/dt only. No local Bernoulli pressure recovery, vorticity, convection, jet separation or moving plate entrance in the downstream region. Existing upstream overlap duct term is retained: potential for geometric overlap/double counting has not been resolved. Not an exact Ricot model, not full CFD.

- `none`: v100 upstream only, exact source geometry and integrator retained.
- `wide`: downstream rectangular 4.4 mm width, 3.5 mm depth, effective aperture varies with bending.
- `slot`: 3.2 mm projected fixed gap, depth 2.5 mm; zero mode continued through 1 mm expanded 4.4 mm reservoir, other modes truncated at slot exit.
- `fixed`: 3.2 mm projected fixed gap, 3.5 mm rectangular depth.
- `stepped`: solve actual idealized fixed 3.2-to-4.4 mm step at 2.5 mm, outlet at 3.5 mm. Conservative finite-volume Laplace solver, cell center potential, inlet Neumann face correction, Dirichlet face at outlet. Exact overlap of projected reed/slot with inlet face. 100/50/25/12.5 um grids. Probe pressures integrated by region at 100/200/300 um from the fixed interface, whereas CFD probes follow actual moving reed. Comparison approximate.

## Results

20 analytic model runs (4 topologies x 4 pressures at n=2048, modes=256, plus 4 refinements at 800 Pa with n=4096, modes=512). Four stepped potential grids at 800 Pa with n=4096, plus four pressure runs at 12.5 um (repeats 800 Pa). At 800 Pa work upstream-only 3.916524, wide 14.910810, slot 18.190243, fixed 19.425137 mW/m. Stepped work 18.642241/18.684476/18.697322/18.700830 mW/m; numerical convergence of the potential calculation does not establish accuracy of its physical approximation. 12.5 um potential 79360 unknowns, relative Laplace residual 3.52e-13, work change from 25 um 0.0188%. CFD 19.5030/12.7637 mW/m, two resolutions not spatially converged. At 800 Pa stepped net force H1 phase -31.463 degrees vs fine CFD -32.037 degrees; relative complex H1 error 45.63%, H1-H12 error 80.63%. Inflow H1 error 5.24%, H1-H12 17.17%. Stepped downstream edge share of surface work 56.93%, not identical observable to CFD pressure probes. At 100 um offset, stepped predicted edge/center work 8.060/6.201 mW/m vs fine CFD 6.007/3.249. Predicted share 56.52%, fine 64.90%. Total force work mean energy residual -0.001337 mW/m (0.00715% of mean work magnitude), instantaneous RMS residual .296 mW/m; instantaneous residual does not improve monotonically in analytic controls. Local energy identity not a global synthesis audit.

Pressure control stepped 0/200/500/800 Pa = -2.073/8.974/14.680/18.701 mW/m. Archived coarse CFD -1.921/7.771/13.277/19.503 (0/200/500 from provisional v100 runs; different completed period counts); only 800 Pa has fine CFD. Zero pressure yields damping as expected. No assertion of pressure sweep accuracy.

## Separating pressure and flow errors

`forced_flow.py`: use CFD inlet flow plus W*v as Q input (assuming exact incompressible continuity; immersed boundary/slip may cause error), then evaluate the stepped unsteady potential-pressure map from complex harmonics. No coupling in this diagnostic. Fine 100 um downstream total predicted work 15.081 vs 9.256 mW/m; phase -23.325 vs -46.844 degrees; H1 error 49.73%. Correcting inflow alone does not solve pressure mismatch. In coupled prediction, 100 um edge and center H1 errors 33.79% and 56.79% respectively. Higher harmonics not reproduced. `probe_fit.csv`: diagnostic unconstrained constant coefficients F=c1*dQ/dt+c2*dv/dt fitted to coarse complex harmonics 1-12, using CFD Q as input; no coefficients inserted into the physical model. Coarse total H1-H12 error 12.66%, fine held-out 53.81%, predicted fine downstream work 17.499 vs 9.256. This is cross-resolution transfer on the same motion, not independent validation across pressures/instruments. The poor transfer argues against calibrating the excitation against coarse-grid force proxies.

Next physics candidate: moving downstream geometry plus local unsteady convective pressure and pressure recovery; resolve at finer CFD grid and across amplitudes and pressures before freely oscillating implementation. No arbitrary amplification, audio filtering or reference alteration.

## Reproduction

Python with numpy, scipy, pandas, numba. From archive root:

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python dual.py --reference reference
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python stepped.py --reference reference
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python forced_flow.py --reference reference
```

CSV results, traces, original v100 reciprocal.py, and v102 coarse/fine last-cycle histories included. Also include v100 pressure comparison for context. No raw user recordings. All scripts ran successfully in this environment. No claim of independent execution on other platforms.
