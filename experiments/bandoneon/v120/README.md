# v1.20 — Compensated common pressure and six-note physical exercise

Continuation of v119, retaining both B/C genomes and prior results. No retuning, digital correction, artificial sound source, private recording fit, flexible-valve integration or change to the preferred listening reference. The v119 shared-bellows kernel is extended with causal low-pass mean-flow compensation. The supplied target p0 is not a measured performer gesture. The command becomes p0 + alpha*tau*qslow/Cb, where Cb=V/(rho*c^2), qslow follows total inlet flow with a 40 ms first-order response, and alpha is in [0,1]. Previous filtered flow is used to compute the command at each step; the same compensated command is used in the discrete mass/energy audit. Full compensation cancels static pressure loss at a stationary operating point, not transient/AC loading. In the continuous linearization of the reservoir alone, pressure/flow transfer is -(1-alpha/(1+s*T))/(Cb*(s+1/tau)). This is not a closed-loop stability analysis of the complete nonlinear reed system. Tau parameterizes pneumatic source impedance, not measured player reaction time. 20 L is an exploratory effective compliance, not a claim about actual bandoneon bellows volume. Physical bellows wall compliance, volume variation, distributed modes, actuator mechanics and actual player compensation remain unvalidated.

## Two-note tests

D2 C and legacy G4, full 4 mm key depth (8/12 ms raised cosine onset/release), bass .08–1.95 s, treble .65–1.35 s, target 650 Pa after initial ramp. 9 cases at 96 kHz, 4 at 192 kHz, plus B confirmation with comp20L at 192 kHz. Identical inherited source rendering and fixed gain. Cases and parameter matrix are in impedance_trial.py. All completed waveforms finite and peak below digital full scale; finite-volume mass residual <1e-10 m3/s and discrete pressure-storage energy residual <1e-12 J. No full-instrument mechanical energy audit. Zero-compensation legacy two-note WAV matches archived v119 coupled_both.wav exactly at both rates. Four test configurations summarized at 192 kHz in 0.85–1.10 s overlap:

| C case | Mean Pa | SD Pa | Bass cents | Octave mismatch Hz | Fundamental RMS tip um |
|---|---:|---:|---:|---:|---:|
| legacy 5 L/5 ms | 540.379 | 13.029 | -49.484 | 7.346 | 548.718 |
| comp5 | 650.052 | 14.209 | -44.533 | 7.309 | 565.195 |
| comp2 | 650.256 | 18.419 | -13.791 | 2.792 | 1498.562 |
| comp20L | 649.902 | 6.659 | -7.906 | 1.367 | 1678.289 |

B comp20L overlap: 649.844 Pa, SD 6.508 Pa, -4.077 cents, octave mismatch 1.236 Hz, 1676.919 um RMS. Both B/C comp20L pass bass checks in all three windows, treble in overlap. comp2 passes overlap but fails bass octave criterion outside overlap. At 96 kHz 2.5 L/5 ms gives ~650 Pa mean yet -124.3 cents diagnostic from very weak (15.5 um RMS) lower reed. Do not equate frequency estimate in a suppressed reed with perceived pitch. 10 L/5 ms passes pitch but fails octave mismatch in overlap. Compensation alone does not repair the acoustic oscillation state. Fluctuation RMS alone does not explain response (comp2 has larger pressure SD than comp5, but better pitch). No new founder selected. New parameters are not physically validated; do not simply use an oversized bellows as a final fix.

## Six-note exercise

Original 4.05 s exercise, not Oblivion or a transcription of the supplied recordings. D2/F2/A2 left and F4/G4/A4 right, 15 note events, repeated notes, two simultaneously held bass buttons plus treble melody in the final passage. All six pitches have pull-direction mappings in the archived v40 layout; no direction reversal, no claim of actual player fingerings. Independent reed/chamber states evolve continuously even when a button is closed; six physical chambers share one reservoir. D2 uses C genome; all other notes use the unmodified legacy baseline genome. Four additional note parameter snapshots generated from archived v69 loading.parameters with the same v119 legacy geometry dependencies. D2 and G4 regenerated parameters match their frozen v119 snapshots exactly. Source extraction script inventory.py expects the original v71 source-transfer plus restored v56 scan_metrics, v34 CFD calibration and v37 tuning files described in v119 README. Spatial renderer stub used only to load geometry; no spatial synthesis. No tuning to the exercise. Full pressure command and note schedule in phrase.py. The per-note gate requires |cents|<=35, octave mismatch <=3 Hz, acoustic RMS > -65 dBFS and peak modal coordinate / length <0.2; individual amplitudes separately reported, not equalized. Short events with <80 ms settled analysis window are excluded and flagged, not counted as passes. Pitch estimator is mechanical and may not reflect perceived pitch. Audio is dry mono, fixed gain, no reverberation. No independent instrument recording validation.

At 96 kHz, prescribed-pressure and comp20L both pass 12/12 evaluable note events, three short events each not scored. Max absolute pitch error 8.177 and 9.620 cents respectively; comp20L mean pressure across windows 549.52–650.53 Pa; minimum lower/octave RMS tip 302.66/98.32 um across all scored events. At 192 kHz the comp20L exercise again passes 12/12, maximum absolute cents 9.495, minimum lower/octave RMS tip 303.86/99.71 um, mean pressure range 549.51–650.54 Pa. Shared pressure actually varies during chords, rather than replaying independent audio samples.

## Verification

Seven unit tests pass: three compensation checks plus the four inherited shared-reservoir tests. The 300 ms zero-compensation finite and prescribed pressure controls match all seven original v119 arrays bit-for-bit. Closed-key compensation has no effect; the compensated pressure-storage residual and mass-balance tests pass. Across the completed experiments, 14 two-note runs and 3 phrase runs were executed, plus the test runs. The 12/12 sustained gate is provisional and not an audio quality or physical validation score.

## Reproduction

Frozen snapshots permit execution without reference recordings or legacy checkout. Python NumPy 2.3.5, Numba 0.65.1, SciPy, pandas (analysis only). Set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. From this directory:

```
python -m unittest -v test_impedance test_shared_bellows
python impedance_trial.py --out screen
python impedance_trial.py --fs 192000 --cases legacy comp5 comp2 comp20L --out confirm
python impedance_trial.py --fs 192000 --cases comp20L --founder B --out confirmB
python phrase.py --out phrase96
python phrase.py --fs 192000 --cases comp20L --out phrase192
```

Next: constrain effective bellows impedance from geometry and pressure/flow measurements rather than optimizing an unphysical volume. Integrate parallel aperture and valve branches with the polyphonic solver using per-note closures, retain B/C and calibrate attacks separately. Expand inventory, then test longer two-handed performance gestures and recording-aware objectives. This iteration does not solve bass roughness or validate real instrument pressure.
