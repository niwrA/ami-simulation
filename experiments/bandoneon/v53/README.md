# v0.53 Conservative advection and passive 3D control

Resumed v0.52's 50 um 3D passive tip checkpoint (3520 Hz, 20 um prescribed displacement, 100 um resting elevation, 100 um slot clearance). The third cycle gives corrected work -0.3771664 nJ, versus -0.3762522 nJ in cycle two (0.243% change). This uses the original upwind and scaled FFT pressure projection, not the new flux method.

New experimental strategy implements flux divergence on staggered momentum dual volumes, with shared fluxes and optional minmod reconstruction. Pressure, viscosity, Brinkman penalty and prescribed geometry unchanged. In a periodic sinusoidal constant-speed derivative benchmark, the limited reconstruction gives RMS errors 0.025448, 0.008862, 0.003103, 0.001091 at 32,64,128,256 cells, vs 0.069281,0.034693,0.017353,0.008677 for first-order upwind. Integrated periodic residual <=7.1e-17. On actual masked extruded velocity checkpoint, max telescoping residual 9.3e-14 in unscaled flux sum (m^2/s^2). This verifies transport flux bookkeeping only, not the complete solver's momentum or energy conservation. The simple benchmark has approximately 1.5 order RMS convergence due to limiting near extrema. The moving-boundary discretization and temporal integrator are unchanged; treatment of irregular dual-volume walls is approximate and needs validation.

Both new strategies complete eight cycles from the identical v0.52 reference state. Excluding first cycle, conservative upwind: mean corrected work 2.505113 nJ, range 2.266912--2.617887, population SD 0.117653; limited: mean 2.003154 nJ, range 1.156516--2.882851, SD 0.611495. Pressure residual <1e-10. No claim of periodic convergence or physical superiority. Limited variation might arise from numerical instability or physical flow unsteadiness; further timestep and mesh refinement required. These are symmetry-reduced extruded controls, NOT free-tip calculations. No new audio, FSI or geometry validation. Bass preserved. No new empirical material parameters.

Run from this directory with OPENBLAS_NUM_THREADS=1, Python, NumPy, SciPy:
```
python conservative.py --verify
python conservative.py --strategy upwind --cycles 8 --seconds 12
python conservative.py --strategy limited --cycles 8 --seconds 12
python moving3d.py --dx 50 --tip --dp 0 --cycles 3 --seconds 12 --pressure fft
```
Runs resume from existing state files; remove copies of strategy state and CSV to start fresh from extruded_reference.npz. To reproduce passive cycle 3 from original state, use v0.52 moving_dx50_tip_p0.npz and CSV. State and history files are retained. The next step is matched temporal refinement of both conservative strategies and a proper conservative cut-cell/locally refined moving-boundary method, before using work estimates for a sound-generation closure.
