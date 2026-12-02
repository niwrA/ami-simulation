# v0.33: geometry-aware pressure benchmark

Keep numerical strategies selectable; do not replace the v28 uniform moving-boundary reference. The v32 lagged-factorization experiment is archived separately. v33 is a standalone conservative finite-volume manufactured-solution test on a unit square, not a moving-reed solver. Mobility and exact pressure vary rapidly near x=0.5. A fixed tensor-product graded mesh uses fine horizontal cells in this region and coarser vertical cells because the manufactured solution varies smoothly in y. Shared face fluxes make the discretization conservative. Dirichlet boundaries use the analytical pressure. Both direct sparse and Jacobi-preconditioned CG solve the same assembled system.

Run from the repository root:

```
OPENBLAS_NUM_THREADS=1 python experiments/bandoneon/v33/pressure_benchmark.py --mesh both --solver both --n 64 128 256
```

The script writes pressure_results.csv next to itself. Archived results in results/bandoneon/v33/. At n=256: uniform 65536 cells, graded 6272 cells; interface flux relative RMS errors 0.20458% and 0.20482%; pressure L2 errors 0.000100935 and 0.000136239. Direct solves in this single CPU run took 0.4375 and 0.00967 seconds respectively; timing excludes assembly and is not an end-to-end CFD speedup. CG also tested. No moving boundary, Navier-Stokes time integration, actual slot, force/work calculation, dynamic AMR, multigrid or GPU implemented in v33. Next: port staggered velocity and coupled pressure correction to nonuniform control volumes, verify slit and oscillating wall tests, then compare v28 force loops on identical geometry and boundary conditions. Do not mix checkpoints across discretizations without conservative remapping and projection.
