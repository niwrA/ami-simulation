# v1.21 — Unified local airflow and flexible valve polyphony; short-note activation

Continues v120. Unchanged B/C genomes, geometry snapshots, common pressure compensation, fixed dry acoustic rendering, no new preferred founder. New per-note closure selector: 0 legacy v120 aperture (including split tip); 1 v119 parallel clearance/exposed slit aggregate-velocity closure, optional v119 pressure-driven inactive-reed check valves. Parallel closure currently rejects split-tip notes (rather than silently changing their geometry). Independent exposed-branch and valve states per chamber; swept-volume term and leakage included in the original staggered chamber equations. Valve model remains a hypothetical inactive-slot geometry, with provisional stiffness/damping and unilateral contact. No direct valve acoustic source, no autonomous flutter, no new impedance fit, no direction reversal. Full moving-boundary energy balance is still not established.

## Verification

Three integration tests passed at 96 kHz: legacy two-note prescribed and finite/compensated cases reproduce all seven v120 arrays bit-for-bit; v119 single-note parallel and dynamic valve finite reservoir controls reproduce all five original mechanical/audio-source arrays, pressure traces and valve traces bit-for-bit; unsupported split-tip parallel closure rejected. Exact single-note regression uses zero compensation, matching v119. The entire C_base six-note WAV also matches archived v120 comp20L.wav bit-for-bit. Completed simulations finite, unclipped, and pass reservoir mass/energy residual checks and, where relevant, local valve contact/mechanical residual checks (mass <1e-10 m3/s, reservoir step energy <1e-12 J, valve reaction >=-1e-9 N, gap nonnegative, valve step residual <1e-12 J). These are numerical checks, not a global energy audit or physical validation.

## Six-note exercise

Same 4.05 s schedule as v120, 20 L effective compliance, 5 ms source impedance, 40 ms slow compensation, alpha=1; 550->650->550 Pa command. Only D2 receives B/C candidate or parallel/valve options; the other five chambers retain the legacy baseline. C_base, C_parallel, C_valve all complete at 96 kHz, 12/12 sustained-note windows pass inherited criteria, three short events each excluded from pitch gate. Max pitch deviation ~9.62 cents in each. D2 window high-harmonic share H8–24: 4.230/4.353% baseline, 4.629/4.116% parallel, 4.520/4.087% valve. This does not resolve bass roughness. Full phrase 192 kHz attempt timed out without a completed render; B full phrase not executed. Instead separate shorter 192 kHz duet tests completed for both B and C. Whole-phrase first_threshold_ms is a 10 ms RMS threshold diagnostic; it includes possible prior-note tails and is not a reed activation measurement.

## Shorter decrescendo duet at 192 kHz

Six 1.65 s renders: B/C each baseline, parallel aggregate aperture, parallel plus valve (B 350 Pa closure/40 Hz; C 200 Pa/80 Hz; Q3, perimeter factor .15). D2 opens .08–1.48 s, G4 .45–1.4 s, pressure 650->350 Pa from .65 to .90 s. Same compensated reservoir; no tuning. First D2 window .22–.42 s fails octave gate for all six variants (5.33–5.90 Hz deviation). In overlap .47–.65 s C baseline fails (8.124 Hz); parallel and valve pass (2.857 and 2.726 Hz); B all pass. In late window 1.1–1.35 s all pass the bass and treble gate. Late bass H8–24 share C 5.256/3.930/3.193%, B 1.494/1.632/1.467%; no breakthrough. No real recording fit performed. Gates are diagnostics, not perceived pitch or physical validation.

## Short-note activation

F4 legacy geometry, isolated one-chamber exercise, same compensated reservoir, precharged targets 350 and 650 Pa. Four events 30,80,140,500 ms, separated by >= 0.37 s rest (near-silent pre-key audio verified), 8/12 ms raised cosine opening/release, 96/192 kHz. Mechanical activation = first 10 ms moving standard deviation (DC removed) reaching half the corresponding reed's RMS in the 1.90–2.08 s sustained reference window; time is window centre relative to commanded key motion, not physical onset. Peak ratios only measured before commanded release. 192 kHz 140 ms at 350 Pa lower 55.43 ms, octave 86.80 ms; at 650 Pa 34.04/42.96 ms. 96 kHz corresponding 55.77/87.69 and 34.21/43.63 ms. At 350 Pa 80 ms lower 72.46%, octave 29.82% of sustained RMS; at 650 Pa 96.11/97.52%. 30 ms never reaches half sustained RMS in either reed at either pressure. The result is a model-level pressure-dependent attack and register-balance effect, not measured historical instrument response. Do not equate any fixed threshold crossing with perceptual onset; not a pitch validation of very short notes. Further compare attack/release behaviour against real recordings and actual finger gestures.

## Reproduction

Python NumPy/SciPy/Numba. Frozen geometry and legacy source dependencies included. From this directory, set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1:

```
python build_kernel.py
python -m unittest -v test_integration
python experiment.py --out phrase96 --cases C_base
python experiment.py --out parallel96 --cases C_parallel
python experiment.py --out valve96 --cases C_valve
python duet.py --out duetC192 --cases C_base C_parallel C_valve
python duet.py --out duetB192 --cases B_base B_parallel B_valve
python attack.py --fs 96000 --out attack96
python attack.py --fs 192000 --out attack192
```

13 completed full experimental renders (3 phrases, 6 duets, 4 attack sequences), 45 phrase rows + 30 duet rows + 16 attack rows. Source snapshots included to reproduce without prior checkout. Copied helper drivers use frozen legacy kernel to preserve their original API. WAVs excluded from public Git. Next: improve runtime/memory for longer performances, complete 192 kHz phrase confirmation, calibrated impedance and pressure/gesture attack model, physical direction-specific inventory and longer two-handed exercise. Bass high-harmonic gap remains unresolved; no Oblivion reproduction yet.
