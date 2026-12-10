# v1.23 — Stateful rendering and a longer two-handed listening benchmark

Continuation of v1.22, no retuning or new physical mechanism. Four-bar original D-minor lyrical score, 80 bpm, 34 key events, 13 note chambers (26 octave-paired steel reeds), 12.65 seconds including precharge/release. Not Piazzolla's Oblivion melody or a transcription of the supplied performance. One pull direction, checked against legacy v40 transcribed button layout; seven additional note geometries regenerated from the recovered legacy v69 parameter generator and retained as frozen JSON. Note timing and gesture envelope are identical between cases. The original C/B founders were fitted on D2; applying them to other bass pitches is an exploratory generalization, not independent validation or a measured instrument. All treble notes use the legacy BASE parameters.

## Stateful solver

`make_stateful.py` generates `stateful_kernel.py` from unmodified v122 `poly_kernel.py`. All evolving variables (reed displacement/velocity, clearance/exposed flow, chamber pressures and flows, started flags, bellows pressure, compensation flow, leather gap/velocity/flow) are carried between blocks, with identical equations and precision. Static geometry is recomputed per block. State is for the same chamber layout, settings and simulation rate only; no hot parameter changes or direction switch. `test_stateful.py`: 12 combinations (1/3 chambers, C base/parallel/valve, prescribed/finite compensated pressure) with uneven boundaries including attack/release. All eight arrays match v122 exactly via NumPy equality. No note state resets or tail truncation.

The full-rate acoustic source arrays (summed reed momentum and outlet flow per note) are disk-backed during rendering; gradient and resampling applied to complete continuous arrays, not separately to blocks. Per-note stem sum, original fixed gain and radiation formula retained. First-mode displacement/pressure diagnostic traces are decimated without anti-alias filtering to 12 kHz (pitch screening only); full-rate maximum modal displacement ratio is monitored per chamber over the entire performance. Gate: |cents| <= 35, octave mismatch <= 3 Hz, RMS > -65 dBFS, global per-chamber modal peak/length < .2. This is not a full contact/energy audit or guarantee of short-note perceptual quality. The 96 kHz long renders are screening only, no 192 kHz confirmation. For 0.25 s blocks, maximum returned array storage 73,152,000 bytes vs estimated monolithic 3,701,491,200 bytes (~50.6x reduction for those arrays), retained diagnostic arrays 35,217,600 bytes and temporary source files 252,595,200 bytes per render. Not total RSS or realtime streaming; full-length audio and diagnostic arrays remain. No GPU work.

## Controlled comparison

All use the compensated 20 L effective compliance, 5 ms actuator response, 40 ms slow compensation, identical expressive pressure/keys (see musical_score.py). Four cases: C_D2_only = C original aperture on D2, BASE elsewhere; C_base = original C scaling on all bass; B_parallel = B scaling and parallel apertures on all bass; C_valve = C scaling, parallel apertures and passive valves (200 Pa closing parameter, 80 Hz, Q3) on all bass. The 20 L is an effective unmeasured compliance, not a physical volume measurement. The estimated net inlet air consumption is reported, not a validated bellows excursion. All candidates retained; not a new selected founder.

## Reproduction

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python make_stateful.py
python -m unittest -v test_stateful
python musical_score.py
for case in C_D2_only C_base B_parallel C_valve; do
  python long_render.py --case "$case" --out renders --fs 96000
done
python listening.py renders --out listening
```

Optional `inventory_generate.py LEGACY_ROOT --out inventory` reproduces the seven added geometries if the recovered v69 dependencies and calibration files are available; normal renders require only frozen JSON. Listening copies use common gain and deterministic illustrative stereo room IR (not fitted to a real recording), compared separately to dry instrument. Original fixed gain dry renders and hand stems preserved. No private reference audio or features included in public Git. Full-rate temporary source memmap is deleted after rendering. No new reference fit, actual Oblivion score or validated reversal model.

## Executed musical results

| Case | Gate | Maximum absolute pitch cents | Maximum octave mismatch Hz | Median bass H8-24 peak-square share % | Net inlet litres |
|---|---:|---:|---:|---:|---:|
| C_D2_only | 34/34 | 15.610 | 2.329 | 3.172 | 11.939 |
| C_base | 34/34 | 15.298 | 2.552 | 4.433 | 12.546 |
| B_parallel | 34/34 | 11.951 | 1.780 | 10.263 | 13.336 |
| C_valve | 34/34 | 13.654 | 1.949 | 7.878 | 13.130 |

All four 96 kHz runs finite and unclipped; all 136 event windows pass provisional diagnostics. Bass harmonic statistics compare the same 15 bass events across variants, not measured roughness. D2 late windows still substantially underrepresent the high harmonic peak-share of the real reference. Both whole-phrase and D2-only comparisons are exploratory. Full reservoir mass and discrete storage-energy residual checks and local valve residual/contact-reaction checks pass; not a global energy audit. Listening copies use common 4.3391652x gain (+12.748 dB) for all cases and both dry/room conditions, no individual normalization. Original raw gain retained in renders.
