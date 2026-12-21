# v1.47 — independent review follow-up: reed excitation power audit

**No new acoustic candidate.** An independent reviewer analysed the frozen v1.39 solver and highlighted the dominant empirical excitation and damping terms, non-reciprocal energy terms, numerical damping in the historical outlet integrator, radiation assumptions and parameter identifiability. This experiment independently remeasures the core numerical findings, corrects one parameter-provenance detail and identifies the next falsifiable tests. The external review and recordings are not included.

## Reproduction and method

Exact archived source blobs for v139/coupled_midpoint.mjs and v134/d2_parameters.json are verified before instrumentation. The audit adds two explicit ablation multipliers and accumulates pressure work, jet-force work, threshold drag dissipation, modal damping and structural energy changes **at the accepted midpoint**, separately for each reed. At unit multipliers all six returned waveform arrays, solver diagnostics and whole-run energy object are bitwise identical to the frozen solver, checked at both sample rates. No historical file or parameter is changed. Window 1.0–1.6 s, reservoir command 650 Pa after the original initial ramp, model B (isolated D2), original valve schedule, 1.6 s runs. The pressure is a command, not measured reed pressure. Node 24.24.0.

```sh
node audit.mjs baseline 96000
node audit.mjs baseline 192000
node audit.mjs noJet 96000
node audit.mjs noDrag 96000
# Optional short exact regression (not a settled oscillation):
node audit.mjs baseline 96000 650 .25 .1 .25
# Structural provenance uses NumPy 2.3.5 / SciPy 1.17.0, not Numba:
python geometry_provenance.py
```

All four full cases completed; maximum scaled midpoint residual <=5.54e-12; no fallback. The combined power_results.json records original diagnostic output; B1RmsMm is uncentered RMS, so AC RMS below is sqrt(B1RmsMm² - B1MeanMm²). B1PeakMm is maximum absolute B1 generalized displacement, not independently measured full tip excursion. B1, B2, torsion and static geometry must be combined for actual edge displacement.

## 1. Empirical excitation and loss

Both reeds, accepted midpoint work divided by elapsed time, µW:

| Case | Pressure work | Empirical jet work | Threshold drag loss | Modal damping | Change in reed energy / time |
|---|---:|---:|---:|---:|---:|
| Original 96 kHz | +320.096 | +2083.061 | 1627.952 | 781.147 | -5.942 |
| Original 192 kHz | +319.267 | +2085.356 | 1627.811 | 783.046 | -6.234 |
| No empirical jet force 96 kHz | +170.615 | 0 | 3.905 | 208.846 | -42.136 |
| No threshold drag 96 kHz | +6248.942 | +11465.270 | 0 | 17027.627 | +686.585 |

Approximately 86.7% of positive modeled reed work in the original window is from the empirical jet force. Approximately 67.6% of modeled reed dissipation is threshold drag. Modal energy nearly stationary in the control. These numbers independently reproduce the review's 87%/68% observation; their persistence under time refinement is important. The pressure term and empirical term are net work over the window; this is NOT a partition of measured real-instrument energy.

| Case | Lower B1 AC RMS / peak (mm) | Upper B1 AC RMS / peak (mm) |
|---|---:|---:|
| 96 kHz original | 1.768 / 3.062 | 0.582 / 1.396 |
| 192 kHz original | 1.767 / 3.061 | 0.582 / 1.396 |
| No jet force | 0.982 / 1.877 | 0.271 / 0.750 |
| No drag | 4.591 / 6.954 | 5.116 / 7.755 |

Ablations are diagnostic, NOT replacement physical models. Removing the empirical force changes pressure/flow and the amplitude; the remaining oscillation has nonzero structural energy drift, not demonstrated stable limit-cycle behavior. Removing threshold drag drives large excursions in this model and markedly increases the other work terms. No mechanical contact, material stress or large-deflection solution is established for such excursions.

## 2. Whole-run bookkeeping, not a physical energy closure

| Quantity | Original 96 kHz | Original 192 kHz |
|---|---:|---:|
| Reservoir work (mJ) | 701.7114 | 701.7189 |
| Empirical jet-force work (mJ) | +3.06969 | +3.07337 |
| Variable-inertance geometry term (mJ) | +10.46056 | +10.46565 |
| Cumulative absolute geometry increments (mJ) | 29.44107 | 29.44306 |
| Reed dissipation (mJ) | 3.41681 | 3.41976 |

Sum of the two unresolved positive terms is 3.960 and 3.959 times total reed dissipation respectively (but ~1.93% of reservoir work). The identity closes only with both terms explicitly entered as work in the accounting. This does not demonstrate creation of physical energy: missing moving-boundary work and open-control-volume fluxes could change the interpretation. Chamber pressure and swept volume use identical opposite-sign coupling, and should be preserved. v1.40's canonical momentum surrogate was a negative result, not a proof of the original closure.

The previous v0.99 comparison against prescribed-motion CFD gives **cycle-averaged power per unit axial length**, not energy per cycle, in mW/m. Fixed-path legacy 57.62, 50 µm CFD 12.76, 100 µm CFD 19.50, spread unsteady 4.45. CFD spatial variation and force extraction uncertainty mean that none is ground truth; compare phase, flow, pressure and force across prescribed trajectories rather than tune a scalar multiplier against one unresolved CFD case.

## 3. Provenance clarification

The independent structural comparison inferred ~165 mg point mass by matching the *stored retuned* lower B1 frequency. Replay the original v19b dry beam calculation, used by v69 parameters and inherited by v134, instead. It gives **184.8908 mg** point tip mass (upper: 0), 274.9487/85.3696 mg first modal masses, dry first-mode frequencies 73.41619/146.83235 Hz. All lengths, widths, thicknesses, B1 sampled shapes and B1 modal masses agree exactly with v134 on the tested runtime. The stored effective frequencies 75.99800/151.80606 Hz represent +59.8358/+57.6714 cents relative to those dry frequencies. The original structural calculation fitted the tip mass to nominal pitch; this is model provenance, not a measurement of a physical reed. Document both dry modes and loaded-frequency correction separately in future configurations. The other reviewer's independent FE calculation is encouraging but does not measure the actual geometry.

## 4. Important qualifications and implications

- The older preferred v69 C_reference physical model already used the `-.32 × .25` jet factor (for merged side cells), threshold drag, staggered backward-Euler outlet/chamber solve, and 0.35 outlet observation weight (see v69/loading.py, loading_experiment.py). Historical v110 evolutionary search did run geometry_kernel at 96 kHz, with BE outlet. Thus empirical terms are an important *model validity* issue, not by themselves an explanation for the later perceptual regression. Recover a matched historical D2 test before attributing the sound change to any one component. Chamber and port parameters may have absorbed numerical damping; this is a hypothesis, not a license to refit to the same recording.
- Radiating dipoles cannot simply be declared redundant for free reeds. Ricot, Caussé & Misdariis, [JASA 117 (2005) 2279–2290](https://doi.org/10.1121/1.1852546) ([paper](https://acoustique.ec-lyon.fr/publi/ricot_jasa05.pdf)), found jet-momentum dipolar radiation dominant in their accordion-reed configuration without acoustic coupling. A bandoneon enclosure can change the exterior transfer, shielding and port radiation, but neither a bare-reed source nor an outlet monopole alone is established here. Evaluate source components, their coherent interference, and the actual source-to-observer paths separately. Coefficient 1 is the ideal compact free-field monopole expression, not a measured bandoneon transfer gain. Remove the digital playback gain for any conditional physical SPL calculation. No calibrated SPL prediction is claimed by this experiment.
- Plate thickness is a useful regime-transition diagnostic, not a universal maximum physically permissible excursion. Free reeds can oscillate outside the reed plate; Cottingham's [review of free-reed acoustics](https://physicstoday.aip.org/features/acoustics-of-free-reed-instruments) describes substantial real reed motion. What needs verification is the applicability of the slot/open-orifice flow and mechanical model over the whole cycle, with real displacement, overlap, pressure, clearance, contact and strain. A validity flag should identify the regime being left, not automatically disqualify normal opening.
- v1.41–1.42 already investigated partial Ricot-inspired inertia/pressure replacements; changes in tone and tuning were not convincing, and the force/flow closure was not fully reciprocal. Reassess the exact physical equations and pressure-reference convention before adding more acoustic structures. Do not equate loss of high harmonic output with failure of a physically correct force law.

## 5. Next protocol (ordered by payoff)

1. **Historical acoustic regression:** compare v69 C_reference and frozen v139 A at nominal left D2, equivalent pressure/key trajectory and convergence-checked resolution; keep native observation and use a common offline observation where possible. Separate actual geometry/founder effects from integration, source terms, and later cavity changes. Existing v81/v131 audio can guide listening qualitatively; their pitches/gestures differ from this D2 test. No fitting.
2. **Physical data:** obtain repeated isolated notes, calibrated microphone/distance and synchronized measured bellows pressure. A separate bench (spare reed, not a valuable instrument) would allow unloaded ring-down, static clearance/flow curves at imposed displacement, and pressure, volume flow and optical displacement under self-excitation. These measurements are necessary to identify excitation and damping independently; acoustics alone cannot do it. Document uncertainty and retain independent holdouts; do not tune on held-out data. Compare amplitude, frequency and onset/hysteresis across at least five measured pressure levels. No instrument-specific quantitative tolerance until reproducibility and measurement errors are known.
3. **Force and open-flow energy exchange:** prescribed-motion tests with independently checked force integration and refined CFD/analytic potential-flow controls. Map pressure/velocity phase and work versus displacement, frequency and pressure including reversal; require spatial/time convergence. Derive model for moving open control volume with boundary fluxes and reciprocal reaction, not merely an algebraic correction. Couple reed after prescribed-motion validation; verify amplitude/pressure against bench, not fitted drag alone.
4. **Radiation:** separate observation tests on unchanged mechanics (jet-only, outlet-only, coherent combined, calibrated transfer when available). Measure known-distance pressure vs measured volume velocity and chamber output; test directivity and shielding. Calibrate absolute level only from SI source quantities and measured instrument/mic transfer. Revisit housing topology only with independent geometry/impedance constraints.
5. **Identifiability and reproducibility:** first quantify correlations/sensitivity of fitted and hidden coefficients with known experimental conditions; report uncertainty/profile limits across model forms and validate on frozen unseen notes and pressures. Revisit B/C fits only if independently constrained geometry and losses justify them. Retain all historical results and the public v146 numerical regression.

No new sound, no empirical validation, no CFD or full historical Python solver rerun in v147. The review's independent FE, resonator frequency response and full pressure sweep were not independently repeated here; request exact scripts and patch for future comparison.
