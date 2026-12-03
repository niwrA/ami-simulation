# v0.71: simultaneous bending and torsional CFD diagnostic

Extends v0.70 full-width transverse 2D incompressible MAC immersed-boundary solver to prescribed vertical center motion b and edge motion e, z=100 um+b+e*x/(W/2). Includes independent edge flows, no center symmetry. Width 3 mm, thickness 0.22 mm, side gaps 100 um, plate 2.5 mm. Fundamental 6407.3/11=582.48 Hz deliberately phase locked to torsion at 6407.3 Hz; representative D5, not a measured natural frequency pair. Local bending peak 200 um; torsional edge peaks 5 or 20 um. Two fundamental periods, 22 torsion periods, starting from resting fluid; no ramp. This is prescribed-motion CFD, not FSI; ignores axial variation, rotational horizontal velocity and physical contact. Pressure across strip is not necessarily bellows pressure. Retains first-order donor-cell advection and diffuse mask, with implicit mobility projection. Work per unit axial span; corrected force adds time derivative of immersed-fluid momentum. Individual short-cycle work may include reversible energy transfer. See v70 for force conventions. No change to playable reed parameters or audio. The approved v70 supported-run Oblivion recording remains the fixed benchmark.

## Results

11 cases, 242 torsional periods. `summarize.py` reconstructs each cycle from full saved numerical histories and writes `cycles_verified.csv` and `period_summary.csv`. Mean corrected torsional work in second bending period (uJ/m per torsion cycle):

- 100 um, 800 Pa, stationary center, 20 um twist: +5.302819.
- 100 um, 800 Pa, 200 um bending, 20 um twist: +0.413860; phase shifted 90 degrees +0.877950.
- 100 um, same zero-phase configuration, half timestep: +0.438622.
- 50 um, same configuration: +0.540190; individual cycles -0.55971 to +2.94443. Coarse grid phase profile differs; net positive sign survives but spatial convergence not established.
- 100 um, 500 Pa, combined motion: -0.010873; near zero, cannot infer threshold. 0 Pa -0.363680 (50 um -0.387339).
- 100 um, 800 Pa, 5 um twist, stationary +1.265020, combined +0.049901. Work scaling not reliably quadratic; insufficient to infer infinitesimal stability.
- 100 um, 800 Pa, bending only: torque-coordinate rms below 1.5e-13 N/m throughout. Symmetry control passes.

At 800 Pa 50 um, second period torsional work positive in first six cycles, negative in last five. Positive and negative windows are local, not proof of self-excitation or measured reed flutter. Total mean work is only ~1.55% of v70 provisional uniform-strip Q=100 loss (34.95 uJ/m/cycle at 20 um). 50 um has two cells across each gap; 25 um combined-motion test not performed. Half-step check only coarse grid. Need longer steady cycles, axial integration of pressure/traction and a perturbation-growth test about a periodic bending solution, with independently measured damping and geometry. No sound synthesized from prescribed motion or from these unconverged forces.

## Reproduction

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 V71_OUT=/path/to/output V71_CASES='[[100,0,200,20,0,2,1],[100,500,200,20,0,2,1],[100,800,200,20,0,2,1],[100,800,200,20,90,2,1],[100,800,200,0,0,2,1],[100,800,0,20,0,2,1],[50,800,200,20,0,2,1],[50,0,200,20,0,2,1],[100,800,200,5,0,2,1],[100,800,0,5,0,2,1],[100,800,200,20,0,2,0.5]]' python combined.py`

Then `python summarize.py /path/to/output`. Set V71_WORKERS to control parallelism. The raw local NPZ histories are not committed; cycle work and summary are included. No reference recordings or musical scores are included.
