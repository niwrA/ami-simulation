# v0.54: temporal and spatial sensitivity of conservative advection

Restored main at 54fdf2b from the verified v0.53 bundle. Continued the symmetry-reduced extruded moving-reed control with 3520 Hz, 20 um prescribed amplitude, 100 um rest elevation, 500 Pa, 100 um lateral gap, 2 mm full width, 0.2 mm thickness (actual moving3d.py geometry), 2.5 mm plate, 0.8 mm span. No material/geometry changes. Same scaled FFT pressure projection and 0.0125 us penalization eta. The two time-step factors start from the same saved eighth-cycle state for each strategy; the two strategies have different starting states. Phase is reset by an integer number of oscillations. This is not a full-tip simulation or a complete reed.

Five matched limited cycles at 50 um give mean work 1.910400 vs 1.909480 nJ (original and half time step); maximum individual relative difference 2.181%. Population SD 0.52818 vs 0.50320 nJ. Two upwind cycles give means 2.448122 vs 2.460329 nJ; max individual difference 0.547%. This supports temporal repeatability over these short windows only; it is not evidence that the variable flow is physical.

25 um test: interpolated the 50 um eighth-cycle state onto staggered faces, with mask enforcement; first pressure step corrects divergence. 2600 vs 10400 active cells; span scaling 16 vs 32. Four cycles of limited advection: +1.478945, +1.349788, -6.971384, +2.771409 nJ. Peak velocity 28.86, 29.22, 39.24, 35.38 m/s. Third-cycle raw reaction work -6.972151 nJ, momentum correction +0.000768 nJ. Large negative excursion is not caused by the momentum correction. Pressure residuals remain below 1e-10, which does not demonstrate physical or discretization accuracy. Interpolation transients, different wall representation, unresolved unsteady flow and numerical instability remain possible. No spatial convergence. Finer upwind and half-step limited comparison outstanding. No local adaptive mesh implemented, no new audio or FSI. Bass model unchanged.

Reproduce in this directory (NumPy/SciPy, OPENBLAS_NUM_THREADS=1):

```
python temporal.py --strategy limited --dt-factor 1 --cycles 5 --seconds 12
python temporal.py --strategy limited --dt-factor .5 --cycles 5 --seconds 12
python temporal.py --strategy upwind --dt-factor 1 --cycles 2 --seconds 12
python temporal.py --strategy upwind --dt-factor .5 --cycles 2 --seconds 12
python interpolate.py
python spatial.py --strategy limited --dx 25 --dt-factor 1 --cycles 4 --seconds 12
```
Repeat commands until target cycles complete. Existing result-specific checkpoints resume rather than restart. Remove only result-specific CSV/state/history copies to repeat from original saved inputs. All new force histories and initial/final checkpoints included. The spatial driver accepts other dx values but only the 25 um initial files are provided. Next: matched upwind and temporal refinement at 25 um, then conservative cut-cell and locally refined moving-boundary mesh. Do not fit excitation closure to unconverged measurements.
