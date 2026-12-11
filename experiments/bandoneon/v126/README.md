# v1.26 — Brightness and acoustic radiation diagnostics

User found v1.25 musically better but missing higher frequencies. Keep its independently calibrated mechanical reed frequencies, instrument configuration, score and performer gestures. Do not treat the desired brightness as evidence of a particular mechanical cause. Compare existing recording reference features from v1.16 (different passages/instruments and recording chain, not paired notes) using the same 250 ms Hann-windowed FFT, 45–10000 Hz normalization, active windows within 25 dB of peak window RMS per channel. The simulated dry mix gives median band shares 6.5991%, 0.7194%, 0.01390% in 1–2, 2–4 and 4–8 kHz, respectively; the recorded two-handed performance reference gives 12.0034%, 2.5953%, 0.30352%. These are aggregate exploratory statistics, not a microphone correction fit or evidence of reed motion at a particular frequency.

## Controlled listening

A = v125 unchanged; B = two smooth high shelves of +6 dB each at 1400 and 3500 Hz; C = +9 dB each. Filters use unity DC gain, causal stable second-order sections, not pitch correction. Common linear playback gain 7.63001 across dry and synthetic-room versions; original relative level differences retained. B median 2–4/4–8 kHz shares 2.7640/0.15008%, C 5.2519/0.46739%. These are deliberately external response sensitivity controls, not proposed physical reed or radiation closures. Listening feedback: user prefers B and reports that C begins to sound artificial in the bass. Retain A as the unmodified physical baseline, B as the preferred brightness target, and C as an excessive-brightness perceptual control. This is a subjective result for the supplied musical comparison, not a measured physical transfer function. Do not select candidates solely by maximum upper-band energy.

## Source separation

One complete 96 kHz rerender, 8.819 s, 11 note chambers, 34 scored events, 33/34 legacy gate. All three raw float32 audio arrays (mix and both hands) match v125 bit-for-bit. Original source formula is the sum of jet-momentum derivative and weighted outlet-flow derivative. Preserve both at full rate until whole-note 48 kHz resampling; separate outputs sum to the original to roundoff. Sweep outlet-flow weight relative to its original coefficient (0, .1, .25, .5, 1, 2, 4, 8, plus flow-only). Jet-only median 4–8 kHz share .53159%, baseline .01390%. However jet-only RMS is -50.80 dBFS vs -35.28 dBFS baseline and absolute whole-performance Hann-windowed 4–8 kHz energy differs by only +0.018 dB. Removing the flow source therefore mainly removes low/mid-band energy; it does not generate additional high frequencies. Outlet-flow-only 4–8 kHz energy is -12.83 dB relative to baseline. This implicates source balance as a useful research direction without proving the original source weight is physically wrong. The raw jet source has a brighter relative spectrum, but changing its weight alone does not establish physical radiation calibration. Separate optional comparison: baseline, jet+0.1*flow, jet-only, dry RMS match gains 1,4.0652,5.9685 before common room and playback gain; not loudness matched and not a predicted absolute level.

## Reproduction

Place v126 beside v125 with its locally reconstructed score and prior dry stems. From v126:

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python radiation_render.py --case C_tuned --out . --fs 96000
OPENBLAS_NUM_THREADS=1 python brightness.py --components radiation_components.npz
# Optional private input: --reference /path/to/reference_spectral_windows.csv
```

The local archive preserves the spectral summary and source-component data plus listening comparisons. Public Git excludes audio, component traces, private reference-derived rows and score-derived event rows. No changes to v125 physical solver, no new higher-resolution runs or tuning, no measured cavity radiation transfer. Next: test independently constrained frequency-dependent radiation paths (case openings, chamber resonances and spatial jet-force radiation), validate source strength and phase and compare across registers before using equalization as anything more than a listening control. Also retain earlier bass roughness and nonlinear-flow objectives.
