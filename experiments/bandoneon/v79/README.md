# v0.79 — Locally refined Cartesian grid: pressure and slit-flow verification

Prototype only; not a nonuniform transient CFD solver. Fixed physical side walls at +/-2175 um (v71 uniform 25 um inner wall locations), domain y=-1500..3500 um, 3 mm reed width, 220 um thickness, 100 um lateral clearance, 2.5 mm plate. Rectilinear tensor-product mesh, symmetric about the reed centerline, with aligned fixed plate and clearance boundaries. Grid spacing refined to 25, 12.5 or 6.25 um across both edge bands and the vertical reed movement envelope; distant reservoir cells up to 100 um and most plate-length y cells 50 um. Not AMR or block refinement; abrupt spacing transitions remain. Cell counts exclude fixed solid cells, not immersed reed cells. The uniform 25 um baseline has 30200 pressure unknowns; local 25/12.5/6.25 um meshes have 6284/10992/24344 respectively, with 4/8/16 cells across each lateral clearance. Fewer cells do not establish lower transient runtime: minimum grid spacing constrains explicit time integration, and sparse factorization overhead differs.

## Formulation

Cell-centered pressure and staggered face-normal velocities. Integrated divergence sums oriented face fluxes (velocity times face length per axial span); divide by cell area for physical divergence. Positive face conductance alpha*A/d, where alpha is immersed-boundary mobility, A is face length and d is pressure-node distance, half cell width at an open boundary. Symmetric positive pressure matrix with zero Dirichlet pressure *correction* at both y reservoirs, no normal flux at fixed solid walls. Solve the integrated pressure equation and correct face velocities consistently. Pressure projection is direct sparse SciPy solve; no Schur acceleration yet. Exact axis-aligned rectangle overlap with staggered dual control volumes for vertical reed translation only, no torsion. This is a geometric diffuse mask, not a sharp moving boundary or cut-cell method.

## Reproduction

From repository root:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/bandoneon/v79/verify.py --repo . --out verification.json

Executed with NumPy 2.3.5 / SciPy 1.17.0, using the original v71 code recovered from the bundle at commit 2f931ad. verification.json is the byte-exact executed output.

## Verification

- Stationary fully developed planar slit flow: solve one-dimensional cell-centered viscous diffusion with two-point flux and no-slip walls, gradient 800 Pa/2.5 mm, gap 100 um, dynamic viscosity 1.81e-5 Pa s. Analytical volume flux per axial span 0.00147329650092081 m2/s. Uniform 4/8/16/32 cell numerical flux errors +12.5/+3.125/+0.78125/+0.1953125%, consistent with second-order convergence for this integral quantity on uniform meshes. An illustrative graded 6-cell slit (widths 6.25,12.5,31.25,31.25,12.5,6.25 um) instead gives +13.08594% flux error: near-wall refinement alone is not sufficient. This is a separate stationary 1D benchmark, not verification of the full 2D viscous operator.
- Graded pressure projection: seeded arbitrary provisional velocities, translation mask at b=148.5 um, dt=1e-7 s, eta=12.5e-9 s. All grids conserve inlet/outlet integrated flux to <1e-16 m2/s, pressure residual <=2.046e-15, maximum divergence <=1.054e-8 1/s. Recover a known discrete gradient to relative pressure error <=6.661e-14. This tests discrete algebra and conservation, not continuum spatial accuracy. Single sparse solve timings include assembly; no controlled transient speed comparison.
- Uniform-grid equivalence: eight consecutive steps each on 100/50/25 um, both runs use v71 momentum predictor; replace only the second projection and mask with new operators. Common timesteps, 800 Pa, prescribed 148.5018008733691 um sinusoidal bending. Maximum mask error 9.437e-15, relative velocity error 1.999e-13, relative pressure error 2.596e-13. No force-history or long-run equivalence test.

## Next steps

Implement variable-grid momentum diffusion and conservative advection on staggered dual control volumes, including reservoir and no-slip boundary closures; verify uniform-grid reduction, manufactured solutions and transient viscous benchmarks. Add weighted immersed-boundary force/momentum integration and test moving-boundary work, then full prescribed-motion graded CFD. Compare complete settled spectra against uniform reference at common geometry, pressure and phase; verify spatial and temporal convergence. Consider smooth grid grading and sharper boundary treatment. Reintroduce Schur elimination only after validating the new operator and static exterior envelope; explore implicit diffusion or local stepping if the fine cells dominate runtime. No GPU work. Existing v78 uniform 25 um checkpoint remains separate and unchanged. No acoustic synthesis or playable model change.
