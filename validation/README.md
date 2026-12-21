# Validation protocol (proposed; empirical dataset not yet collected/frozen)

## Goal

Test whether the physical model predicts measured bandoneon behaviour across unseen conditions rather than only fitting a familiar sound. Keep numerical verification, measured agreement and subjective preference separate. An improvement must not hide a regression in another dimension.

## Capture protocol

For each instrument and reed pair, document instrument ID, nominal note, actual hand and bellows direction, tuning/temperature, key gesture, register and geometry if known. Record multiple repetitions per condition including (where playable) low/middle/high registers, sustained notes at several **measured** pressure levels, pressure ramps, staccato and repeated notes; add polyphonic gestures separately. Pressure commands in simulations are not measurements. Synchronously capture audio and measured bellows pressure when possible; document sensor position, units and calibration, pressure uncertainty, mic positions/angles, sample rate, gain, room, noise floor and instrument motion. Add airflow and optical reed displacement only if feasible; don't infer their values from audio alone.

Keep original recordings, private keys/identifiers, score and consent information in private storage. Version local hashes and capture metadata; publish only permitted derived aggregates with uncertainty and documented transformations. An unknown microphone/room transfer means absolute SPL, phase and cross-recording energy cannot be interpreted as physical targets.

## Freeze split before fitting

Plan calibration and evaluation with independent note/chamber, dynamic, direction and gesture groups. Assign whole repeated trials and all excerpts from a parent recording to a single partition; avoid leakage from adjacent windows. Reserve unseen notes/chambers and unseen pressure and dynamic combinations (and a separate instrument if feasible). Repeated runs from a single recording are not independent instrument-level observations. Record partition seed or explicit assignment, data hashes, protocol version, model revision, parameter ranges, metrics and acceptance thresholds **before** fitting. Only calibration data are used for estimation/development; lock held-out evaluation until a candidate is frozen. If holdout results guide changes, retire that split into development and obtain a fresh holdout. The previously examined D2 H10/H22 values are already development information, not a new held-out test.

## Metric panel

| Group | Planned measures | Controls/limitations |
|---|---|---|
| Pitch / reed dynamics | Fundamental cents, octave interval cents (separate mechanical coordinates if available), beating, onset failure and pitch drift | Acoustic octave band includes lower reed's second harmonic; don't infer reed-specific vibration from it. |
| Attack/release | Delay from known key/pressure trigger, rise/fall envelope, repeat-onset behaviour, transient spectral evolution | Common calibrated or documented gain; report threshold sensitivity, no trigger guessed from sound. |
| Sustain | Harmonic amplitudes in dB relative to specified reference, absolute band energy only if calibrated, energy fractions, spectral centroid, modulation/nonharmonic content, within-note variability | Use stable voiced windows, matching fundamental/FFT method, harmonic validity and noise-floor flags. Unknown source/mic transfer limits interpretation. |
| Dynamics | RMS/SPL versus measured pressure, attack probability, hysteresis, loudness and harmonic changes across conditions | Separate common-gain and matched-level comparisons. No per-note gain manipulation in physical level tests. |
| Source physics | Measured pressure/flow, excursions, phase/force/work where available, model conservation and convergence | Distinguish numerical identity from closure of moving-fluid and reed energy; record uncertainties. |
| Musical perception | Blind repeated comparisons against retained models and private real examples, ratings for attack/sustain/release, timbre and naturalness | Randomize presentation; record listener, confidence, common excerpt/room/gain, and matched-level block separately. |

Compare distributions and quantile/repetition spread, not just point estimates. Establish empirical repeatability and measurement uncertainty before choosing tolerances. Report each metric and failure separately; never hide a non-speaking note or perceptual regression in an aggregate score. Phase comparisons require synchronized signals, known reference phase and appropriate source/room transfer; otherwise mark unavailable.

## First implemented numerical benchmark

The [v1.46 audit](../experiments/bandoneon/v146/README.md) is a public **numerical regression** case. Reconstructs A/B/C and checks 250 ms Hann-windowed energy fractions in four bands (0–1, 1–2, 2–4, 4–8 kHz), centroid and crest factor at early and late windows, compared to the frozen computed output. Fixed tolerances test reproduction, not measurement fit. The shared metric implementation is reusable for future comparable signals and explicitly rejects invalid or zero-energy inputs. See [reproduction](../docs/research/reproduction.md).

No newly collected real-instrument data, empirically justified tolerances, or confirmed holdout split are claimed here.
