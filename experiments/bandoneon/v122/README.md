# v1.22 — Exact CPU optimizations and repeated-note articulation

Continues v121. No retuning, no change to physical equations, no new founder selected, no real recording fit. Copy of v121 polyphonic kernel as reference_kernel.py; optimize.py generates poly_kernel.py. Hoist fixed sample geometry (dx, coordinates, rest profile, gap, width, clearance power) and skip only never-opened valve-free chambers, initially at exact rest. Once started, simulate continuously, including all release tails and rests. No approximate sleep threshold, no reduced spatial resolution or fastmath. Valve-active chambers continue to update even before first opening. Full historical output API retained, with memory cost still proportional to total chamber count and duration.

## Verification and performance

`python -m unittest -v test_optimization`: one test with six configurations (C base/parallel/valve x prescribed/finite compensated pressure), three chambers including a never-opened chamber, opening, closure and staggered attack, 96 kHz, .16 s. All eight arrays match reference exactly (NumPy equality, not signed-zero byte identity). Warmed same-process six-chamber 1.65 s benchmark at 96 kHz, C_valve: reference 8.76575 s, optimized 4.15025 s, 2.1121x speedup, all eight arrays exactly equal. Single measured run per kernel; excludes compilation, not a universal performance claim. Returned arrays 225561600 bytes; allocation/memory not optimized. No GPU work.

Full C_valve six-note 4.05 s exercise at 192 kHz completes; 12/12 evaluable windows pass inherited diagnostics; max abs pitch error 9.49544 cents. Three short events unscored. Only D2 receives B/C/parallel/valve parameters; other notes baseline. No claim of measured real-instrument tuning. No new note geometries.

## Repeated-note gesture experiment

F4 (legacy geometry) with held D2 (C parallel and passive valve) in the shared compensated reservoir, .02 m3 effective compliance, 5 ms actuator response, 40 ms slow compensation. Bass key .08–.66 s. Treble two 80 ms commands: first .20–.28 s, second starts .28 + gap, then an isolated reference .82–1.30 s. 4 mm nominal depth; raised cosine opening 4 or 20 ms, release 12 ms; 25/120 ms command gap (release motion occupies part of gap). Baseline 350 Pa command; +300 Pa accent ramp .16–.20, ramp down .55–.65. Pressure accent affects both hands, not an independent treble dynamic control. Fixed gain, dry rendering. 8 complete 96 kHz factorial cases; 4 selected 192 kHz cases with 4 ms openings; slower openings not yet refined. All 12 runs finite/unclipped; mass/pressure discrete storage energy and local valve contact/mechanical residual checks pass, not a global energy audit. 24 rows total. Measurements are peak DC-removed 10 ms moving standard deviations of individual first bending modes before commanded release, not peak displacement; thresholds referenced to the same-run unaccented sustained F4 reference (1.08–1.27 s). Half-reference crossings are window centre times (5 ms floor) and may reflect residual vibration, not fresh onset. Pre-key residual measured over 10 ms before opening. Audio RMS is individual note stem during 80 ms command; no perceptual loudness or short-note pitch guarantee. 

At 192 kHz and 350 Pa target, 4 ms opening: first lower/octave peaks 295.91/45.62 um; 25 ms gap second 350.18/108.43 um; 120 ms gap 317.24/71.96 um. Residual lower/octave before second 243.88/52.19 um vs 55.30/2.92 um. First lower half-reference 45.97 ms; octave does not reach half; second short gap 5.00/6.03 ms, longer gap 37.65/66.44 ms. Do not interpret 5 ms floor as activation latency. Accent first peaks 387.18/142.97 um, half-reference 22.85/26.29 ms. At 96 kHz unaccented first peaks 292.09/43.00 um for 4 ms opening, 66.19/8.16 um for 20 ms; accented 385.73/141.68 vs 242.67/84.93 um. These are specific model results and not measured player timing. Remaining physical validation: actual opening trajectories and flow direction, impedance, contact, bass high-harmonic deficit, recording-aware multi-note benchmark.

## Reproduce

Python NumPy/SciPy/Numba. From this directory:

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python optimize.py
python -m unittest -v test_optimization
python benchmark.py --out benchmark96 --seconds 1.65
python experiment.py --fs 192000 --out phrase192 --cases C_valve
python gestures.py --fs 96000 --out gestures96
python gestures.py --fs 192000 --out gestures192 --quick
```

All WAVs use the archived dry fixed gain; comparison file concatenates .0–.73 s excerpts of 192 kHz physical runs in order 25 ms soft, 120 ms soft, 25 ms accented, 120 ms accented, with .25 s silence between. Public Git excludes WAVs, cache files, private recordings/feature tables. Next: compact diagnostics or stateful streaming for longer performance; direction-specific inventory; parameterize gestures in the evolutionary fitness against actual recorded attacks and bass roughness. No Oblivion reproduction yet.
