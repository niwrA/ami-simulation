# v1.33 — Harmonic-series audit

Listening observation: after hearing live bandoneons again, user specifically misses the numerous upper harmonic bytones, comparing the richness of single violin notes. Keep v131 F as preferred listening baseline; do not infer missing harmonics from broad band shares alone. A harmonic is an integer multiple of an acoustic fundamental, not a separate mechanical eigenmode. For octave-paired reeds the even harmonic families overlap (approximately when tuned), and relative phase, amplitude and activation matter.

## Retrospective test (no new physical render)

Reopen private R01 and R03 videos, v130 archived isolated D2 WAVs at 192 kHz physical rate, and v131 F per-note full-precision jet/flow acoustic components at 48 kHz. Verify component note order against v125 score. Use same-length Hann windows for each note comparison: 250 ms D2; 100 ms A4/G#4. Fit common fundamental using first eight harmonic peaks near nominal; inspect peaks through 8 kHz, tolerance min(.2*f0,max(1.5/window, .003*frequency)). Normalize each window to its own strongest harmonic peak. Detection means >= -40 dB relative to strongest peak and >=10 dB over local median interharmonic bins, in >=half of selected windows. This is a diagnostic threshold, not a hearing threshold; octave mismatch, drift, noise and leakage can bias the estimates, especially high orders. Stereo channels/windows are not independent samples. Medians first across windows, then across harmonic orders. A4/G#4 segments selected from R01 based on dominant frequency comb; exact instrument hand, pressure and playing state unknown. F notes are short musical events rather than sustained matched gestures. D2 earlier/later selections same as v116; not pressure-matched to v130 windows. No measured mic or room correction. No claim that all detected peaks correspond to individual mechanical modes.

| Note/model | H8–16 median dB | H17–24 median dB |
|---|---:|---:|
| Recorded D2 late | -11.1 | -12.0 |
| v130 C base scalar D2 late | -21.8 | -24.3 |
| v130 B steep contraction scalar D2 late | -16.3 | -20.0 |
| v130 B steep contraction directional D2 late | -17.3 | -20.4 |
| Recorded A4 | -33.5 | n/a (8 kHz limit) |
| F A4 | -31.5 | n/a |
| Recorded G#4 | -40.5 | n/a |
| F G#4 | -31.8 | n/a |

Both tested F treble notes have all H1–16 detected by this criterion; recorded A4 also 16/16, recorded G#4 12/16. This does not support a universal missing-harmonic-count claim, nor rule out perceptually important high harmonics in other notes or dynamics. Recorded late D2 H10 is the strongest median normalized peak; H22 is -2.6 dB, versus -26.5 dB in C and -15.6 dB in B steep scalar. H17–24 correspond to approximately 1.25–1.77 kHz for D2, not 4–8 kHz. The relative distribution, spectral formants and temporal evolution are more relevant than simple counts or high shelf boost. Investigate harmonic generation via sharper but physically smooth periodic reed-gap flow, source pressure/momentum phase and octave-pair interference; housing radiation may shape prominent peaks. Test across register and pressure, retain F until listening and tuning validation. Do not select only by higher harmonic levels.

References: Braasch and Cottingham, Acoustics Today, Free Reeds: An Intertwined Tale of Asian and Western Musical Instruments (2023); Ricot et al., JASA (2005), doi:10.1121/1.1852546. Ramos et al., Computer Music Journal 46(1–2), doi/source https://muse.jhu.edu/pub/6/article/901004, pressure-dependent synthesis based on measured bandoneon acoustics.

Run: `python harmonic_audit.py --root /path/to/archives-and-private-inputs --out /path/to/results`. Requires numpy/pandas/scipy and ffmpeg. Results tables are private, no raw recording data or score-derived individual rows published in Git. No new audio, tuning, physics change or perceptual validation in this iteration.
