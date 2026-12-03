# v0.78 — Compact pressure assembly and restart verification

CPU-only continuation of v77. The v71 physical discretization is retained: two pressure projections, diffuse immersed mask, first-order donor-cell convection, same pressure boundary conditions, force and immersed-fluid momentum correction. Selected cross-section at s=0.8125, prescribed bending peak 148.5018008733691 um, pressure difference 800 Pa. No torsion or acoustic synthesis. No change to playable model.

compact.py assembles only the interior banded matrix for the second pressure projection, using full diagonal and edge weights, cached static exterior elimination and exterior reconstruction. The original parent initialization briefly allocates the full band before deleting it; repeated full-band assembly is avoided. It checks exterior diagonals and edges for exact equality at every step, rejects fill exceeding the band above tolerance 1e-12, and checks the full algebraic relative residual against 1e-10. No monkey patch. Unlike a physical model reduction, the Schur elimination retains all discrete pressure unknowns.

## Verification

Run from repository root with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1:

    python experiments/bandoneon/v78/verify.py --out verification.json --steps 100

Executed with NumPy 2.3.5 and SciPy 1.17.0. Paired 100-step startup benchmarks (object construction excluded, first-use setup included): 100/50/25 um direct times 1.483/7.827/72.747 ms per step, compact 1.380/5.113/30.289 ms per step, speedups 1.075/1.531/2.402. These compare against original v71, not a simultaneous v77 benchmark. Host-dependent timings and short startup histories only. Band storage at 25 um decreases from 42,280,000 to 5,832,400 bytes (86.2%); not total memory or peak setup usage. Across tested grids, relative L2 force-history, flow-history and final velocity errors <=2.224e-14, 9.061e-16 and 1.815e-15 respectively. Maximum relative full pressure residual 1.821e-13.

restart.py atomically saves a compressed NPZ after flushing and fsync of the temporary file, then replacing the target. Saves velocity, pressure, time, prior immersed momentum, current-period step count, Fourier sums (0–24), period-start velocity, completed-period results, max divergence, residual and model configuration. Reload checks configuration and array shape/finiteness; rebuilds static factors. Same-host, same-library bitwise equivalence verified for 100 um (3000 steps, interrupted at 137, one completed fundamental period) and 25 um (100 steps, interrupted at 37, no full period). Test includes completed rows, partial Fourier sums, velocity/pressure, time and diagnostics other than cached pressure solver factors. Does not establish bitwise cross-platform reproducibility, atomic durability across power loss, or long-run mesh convergence. Do not mix checkpoint versions or solver configurations. Initial verification run had a JSON serialization error for NumPy bool after numerical assertions passed; corrected and reran all tests successfully.

## Fine-grid continuation

    python experiments/bandoneon/v78/restart.py --checkpoint fine.npz --max-steps 1000
    python experiments/bandoneon/v78/restart.py --checkpoint fine.npz --resume --periods 5

The first 1000 fine-grid steps completed from rest, time 0.00024467636768540603 s (14.252% of first fundamental period), maximum pressure residual 1.8202008508095305e-13, max divergence 3.9745984281580604e-9 1/s. Checkpoint v78_fine_checkpoint.npz: 535532 bytes, SHA-256 d788c71b071d333ccebf0d4f7e02ac2d418e2d792fbdfb374d91235e1f0eb581. File is preserved separately, not in Git; successfully loaded and advanced one additional step without altering the saved checkpoint. No complete new 25 um period, no settled spectrum, no grid-phase or fine-grid temporal verification. v77 first-period results remain the latest completed fine-grid spectral evidence.

Next: resume checkpoint through several periods, examine drift and compare complex spectra at equal settling stages, then finer-grid phase and timestep sensitivity. Avoid acoustic integration until verified aerodynamic spectra. GPU not implemented. Preserve Oblivion supported-run reference.
