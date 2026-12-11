# v1.24 — El Choclo: actual tango benchmark and physical reed retuning

User listening preference in v123: example B (`C_base`, not founder B). User reports audible intonation problems and requests an actual tango with staccato and legato measures. Keep this listening preference and the separate objective of characteristic nonlinear bass roughness. No digital pitch correction, no changes to the stateful physics kernel or acoustic radiation. One pull direction. All render and tuning trials at 96 kHz; no higher-resolution confirmation this increment.

## Music

Public-domain composition *El Choclo* by Ángel Villoldo (died 1919). Opening pickup and first four 2/4 bars of the melody as transcribed by John Chambers (2005), https://abcnotation.com/tunePage?a=trillian.mit.edu%2F~jc%2Fmusic%2Fabc%2FArgentina%2FChoclo%2F0000 ; source in A minor, transposed down seven semitones into D minor. Grace notes omitted. Original accompaniment reduction, expressive controls and articulation are newly authored for this test, not an orchestral transcription. Quarter = 92, first two bars and pickup articulated, next two more connected, with sustained bass and chord. 47 key events, 14 note chambers, 28 modeled reeds, 6.3065 s including precharge and release. Ends with the source's upbeat, not a closed cadence. No recording-derived data or copyrighted recording in Git. Three added note parameter files generated using recovered v69 inventory and v40 pull layout; existing frozen parameters reused.

## Physical tuning

Reproduce the preferred v123 case C_base across bass, BASE treble. Compare unchanged C_base with C_tuned. Per-reed first-mode natural frequency is multiplied by 2**(correction_cents/1200), with correction equal to negative median signed mechanical pitch deviation, capped at +/-25 cents. Higher modes, mass, geometry, damping Q and performer gestures retained. This changes first-mode stiffness and damping coefficient through the existing equations; it is an effective mechanical retune, not a validated reed filing geometry. No output pitch shifting. Eleven note calibrations from a separate earlier musical exercise (`calibration_v123.csv`), three missing notes from isolated 550 Pa .9 s holds (measure .6-.85 s) at 96 kHz. Calibration does not use this score's results. D2 lower correction -3.60 cents, octave -19.74 cents. The previous Hz-based octave gate is retained for comparison but interval error in cents is now reported; a fixed Hz threshold is too permissive for bass relative to treble. New provisional strict diagnostic requires both absolute pitches and interval within 10 cents; less strict diagnostic 20/20/15. Pitch is estimated from Hann-windowed FFT interpolation of first-mode displacement decimated to 12 kHz without anti-alias filtering, not measured acoustical pitch. Windows start max(on+.030, off-.20), end off-.010; >=.045 s. Short bass windows contain few cycles and are especially uncertain. Distinguish pitch, amplitude and spectral roughness, do not eliminate physically plausible variation. Neither threshold is perceptually validated.

## Executed results

Both 6.3065 s shared-bellows renders complete, finite, unclipped. 47 scored windows each. Original vs tuned: all-note median |fundamental error| 4.830 vs 1.151 cents; maximum 52.531 vs 24.210; treble median 3.295 vs .329 cents, bass median 7.928 vs 5.390 cents. For ten notes with commanded duration >=.24 s, maximum interval error 47.572 vs .952 cents and strict 10-cent gate 9/10 vs 10/10. Whole-score strict gate unchanged 38/47, less strict gate 41/47 vs 43/47, legacy combined gate 41/47 vs 44/47. Three short bass windows fail legacy gate after tuning (two D2, one F2); worst interval 67.856 cents vs 67.808 before. Bass median octave pitch error worsens (3.395 to 7.948 cents); do not claim universal improvement. Treble max fundamental error 7.863 to 3.568 cents. Room response remains illustrative, same IR as v123 and no individual gain normalization. Both listening copies use 5.6397295x common gain. See summary.csv and per-note results. No new founder selected on this objective alone. Next: isolate transient bass frequency excursions with multiple pressures and key durations, distinguish nonstationary pitch estimates from actual modal competition, then check 192 kHz and compare alternative aperture closures. No new bass roughness breakthrough.

## Reproduction

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python musical_score.py
python tune.py calibration_v123.csv
mkdir -p baseline tuned
python long_render.py --case C_base --out baseline --fs 96000
python long_render.py --case C_tuned --out tuned --fs 96000
python summarize.py
python make_listening.py
```

Optional inventory_generate.py requires recovered v69 dependencies. Normal reproduction uses frozen JSON. Existing v123 stateful solver is unchanged byte-for-byte; no new solver regression tests in this version. All Python source syntax and JSON parsed; waveform sums checked before common gain. Full-rate internal source files temporary; first-mode diagnostics retained in research archive, omitted from public Git with WAVs and logs. See original v123 research for exact-state tests. No independent rerun of both whole scores.
