# v1.46 — retrospective listening-result audit (no physics change)

The A/B/C D2 test of v1.45 did not improve perceived realism: none of
the three was convincing; A was judged closest, with B sounding
overexcited during both attack and sustain. This is a subjective
single-listener observation, not an instrument measurement. Retain A
(v1.39 founder B) as the current isolated D2 listening baseline.
Do not promote B (v1.43) or C (v1.45). The older v1.31 musical F remains
a separate, previously preferred reference; do not conflate it with A.

## Why the harmonic metrics were insufficient

v1.33 identified a weak normalized H10 and H22 in the modeled D2 and
weaker H8–16/H17–24 medians than in the recorded segment. In D2,
H10 is approximately 734 Hz and H22 approximately 1.615 kHz.
These are not 4–8 kHz. A stronger high harmonic or narrower spectral
peak can affect normalized peak metrics even when the entire spectral
energy distribution becomes unrealistic. The earlier recorded windows
were not pressure-matched and have unknown microphone/room response;
do not infer absolute SPL or broadband energy targets from those
normalized peaks.

Audit the already generated A/B/C raw acoustic proxy waveforms, all
at 192 kHz, same B founder, 650 to 350 Pa, without playback gains.
Use mean subtraction and a 250 ms Hann window in each of the same
early (0.50–0.75 s) and late (1.65–1.90 s) intervals. Report
fraction of squared FFT magnitude in 0–8 kHz (omit DC), energy-weighted
spectral centroid over that band, and unwindowed full-band crest
factor in dB. These are relative model-output metrics, not calibrated
sound power/SPL or psychoacoustic measurements. Normalizing the
playback by a constant gain does not alter them.

| Late result | A | B | C |
|---|---:|---:|---:|
| Energy centroid Hz | 340.04 | 1124.58 | 630.03 |
| 0–1 kHz share % | 91.049 | 72.515 | 88.003 |
| 1–2 kHz share % | 7.461 | 8.791 | 6.042 |
| 2–4 kHz share % | 1.397 | 10.520 | 3.408 |
| 4–8 kHz share % | 0.093 | 8.174 | 2.547 |
| Full-band crest factor dB | 10.67 | 13.86 | 11.20 |

B's 4–8 kHz energy fraction is 88.2x A, C's 27.5x A. They also
shift the energy centroid upward by 3.31x and 1.85x, respectively.
The change is substantial even though their per-window harmonic peak
medians move toward the recorded benchmark in part of the spectrum.
Actual recorded broadband fractions cannot be recovered from v1.33
normalized peak summaries. These differences are consistent with
the listening feedback but do not establish its cause.

## Decision and next research

Stop sweeping speculative housing geometries for the purpose of
optimizing isolated harmonic peaks. Keep the passive network and
numerical infrastructure for future physically constrained use.
Before adding another model, re-establish comparison with actual
bandoneon recordings, preferably multiple notes, pressures and hands,
including repeated notes and short phrases. Retain the prior recording
data privately. Inspect matched harmonic amplitudes and phases,
broadband energy distribution, temporal envelope and modulation;
evaluate repeated windows, recording/mic limitations, octave coupling
and source components separately.

Prioritize A's and F's radiation/source observation assumptions:
the coherent proxy adds two jet-momentum derivatives and a terminal
flow derivative using a fixed empirical weighting. Actual source
placement, shielding, interference and radiation were not measured.
Distinguish changes in physical reed excitation from changes in the
sound observed outside the instrument. A frequency-domain diagnostic
may decompose existing output, but it should not be mistaken for a
physically justified filter or a new sound engine.

No new audio or physical simulation is claimed in this audit.
No private recording data is included. The prior listening waveforms
can be reconstructed from their unchanged simulations:
```sh
for x in A B C; do node render_audit.mjs "$x" /tmp/v146; done
python audit.py /tmp/v146/A.f64 /tmp/v146/B.f64 /tmp/v146/C.f64
```
The committed result file was calculated directly from the raw arrays
used to generate the listening comparison, not from lossy audio.
