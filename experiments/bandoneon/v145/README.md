# v1.45 — distinct reed chamber and expanding housing path

## Question

The v1.43 distributed uniform 160 mm air path improved pitch and harmonic
content but produced a subjective sense of overexcitation even during the
sustained note. v1.44 physically based wall and outlet losses did not
adequately reduce it. The late lower-reed pressure differential AC RMS
in v1.43 B is 280.46 Pa, versus 90.17 Pa in the v1.39 lumped control.
Late peak-to-peak lower-reed modal coordinate is 7.39 vs 4.48 mm.
This experiment tests the localization of the acoustic feedback instead
of attenuating the generated signal.

The bandoneon bass side includes a sound box (cassotto); see
[Writing for Bandoneon, p. 3](https://www.omarcaccia.com/wp-content/uploads/2024/01/Writing-for-Bandoneon-a-Guide-for-Composers-and-Arrangers.pdf).
The [Bandoneon 2.0 research project](https://nime.pubpub.org/pub/31l4lgcd/release/1)
describes synchronous pressure, audio and bellows measurements. Neither
source specifies the geometry used here. All tested dimensions are
hypothetical acoustic equivalents, not measurements of the instrument.

## Model

Keep the earlier founder-specific reed and nonlinear jet equations,
pressure schedule and upstream uniform plenum. Replace the downstream
line by two sections:

* local volume V = inherited chamber volume (18.34549 mL for B), with
  local length 40/80/120/160 mm; area A=V/L;
* housing path length 80/160 mm, area B = areaRatio*A (ratios 2,4,8),
  additional volume B*housingLength. This is an equivalent narrow path,
  **not** a model of the entire broad wooden end box.
* terminal bundle of 1/2/4/8 identical hypothetical apertures in parallel:
  Iout=I_original/ports, Rout=R_original/ports,
  area=ports*rho*0.008/I_original. Retain v1.44 quadratic exit loss
  xi=1 in housing cases, corresponding to the exit velocity head.
* in the alternate topology, the original single I/R neck is placed
  at the local-to-housing junction. The outside aperture bundle then
  represents separate assumed openings, using the original area and
  length as a scale; they are not the same physical aperture counted
  twice. Their number, radius, length, and resistance are unmeasured.

Both sections use v1.44 positive-real rational viscous and thermal
memory terms (the same universal dimensionless fit), with each node's
own compliance, radius and length. At the geometric interface the
internal branch is the series sum of two half-cell impedances, plus
optional original neck impedance. Volume flow is continuous at the
interface and pressure follows the branch equation. All memory elements
are passive. The pressure matrix remains tridiagonal; the terminal
quadratic loss is eliminated by solving a scalar monotone quadratic.
No new nonlinearity is introduced at the expansion itself (localized
expansion and turbulence loss, end/step evanescent modes are omitted).
No output EQ or amplitude clipping is applied.

Track mean, AC RMS and peak absolute pressure at the source, first
housing cell, final cell, lower-reed pressure differential, and terminal
volume flow. These are modeled physical quantities, not mic SPL.
The previous coherent far-field proxy still combines two jet-momentum
derivatives and the total external volume-flow derivative; jet radiation
may in reality be shielded by the housing. The parallel outlets are
acoustically compact/coherent in this approximation, with no directional
radiation or path delay to the observer.

## Independent passive response screen

20 configurations x 3 meshes, 2 Hz steps from 2–8000 Hz. Exact
circular-pipe thermoviscous frequency-domain immittances are used in a
separate finite-volume linear calculation, and compared to continuous
two-section transfer matrices (including any intermediate neck).
The nonlinear exit term vanishes in this zero-mean small-signal test;
it remains fully included in time-domain coupling. Minimum real
driving-point impedance across the sampled cases = 8515.63 SI, positive.

Report peaks and continuum errors below the first non-plane-mode cutoff
of the assumed circular housing (1.84118 c / (2 pi a)); see e.g.
[Designing, building and measuring duct acoustics, p. 17](https://www.diva-portal.org/smash/get/diva2%3A1189558/FULLTEXT01.pdf).
This is a limitation rather than an assertion that the real instrument
is circular. Higher output frequencies remain illustrative even when
the 1D time solver produces them. A sudden junction can introduce
evanescent fields below this cutoff as well.

For selected diagnostic candidate C_test (local 40 mm, housing
80 mm, area ratio 2, four external apertures, original neck at junction):
local area 458.64 mm², housing area 917.27 mm², housing volume 73.38 mL
(91.73 mL combined). Housing plane-wave cutoff ~5882 Hz.
At 20+40 cells, predicted linear small-signal mode peaks below cutoff
714, 1526, 2944, 4596, 5048 Hz; first two near important D2 harmonic
regions, but they are not fitted to them. Flow gain RMS difference to
continuum below cutoff 0.532 dB at that mesh. H10 and H22 transfer gain
22.68 and 12.54 dB, respectively (unit harmonic source, not output SPL).

## Coupled runs

26 full 2.2 s runs, early window 0.50–0.75 s, late 1.65–1.90 s.
First 20 configurations use 96 kHz and ~4 mm cells, then selected cases
have 192 kHz and ~2 mm cells, one at 384 kHz with the same mesh.
The dimensions are a sensitivity screen, not geometric identification.
All spectral levels below are normalized to the strongest analyzed
harmonic per window, except absolute 4–8 kHz model-output bands.

| Local+housing mm | Area ratio | Ports | Junction | Late pitch cents | H10 dB | H22 dB | H25–64 dB | Late p-p mm | Late differential AC Pa |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 40+0 | 1 | 1 | no | +23.03 | -10.09 | -31.46 | -35.68 | 4.93 | 102.62 |
| 40+80 | 2 | 4 | no | +28.80 | -5.74 | -40.71 | -23.35 | 5.63 | 116.43 |
| 40+80 | 4 | 4 | no | +28.26 | 0.00 | -17.64 | -25.81 | 5.31 | 106.44 |
| 40+80 | 8 | 4 | no | +27.83 | -3.40 | -19.91 | -32.26 | 5.14 | 100.85 |
| 40+80 | 4 | 1 | no | +21.19 | -14.35 | -20.97 | -33.73 | 5.07 | 110.33 |
| 40+80 | 4 | 2 | no | +25.97 | -5.02 | -19.79 | -31.71 | 5.27 | 108.97 |
| 40+160 | 4 | 4 | no | +28.70 | -26.35 | -27.71 | -24.51 | 5.65 | 117.63 |
| 40+160 | 2 | 4 | no | +28.76 | -18.18 | -26.55 | -25.70 | 6.22 | 153.31 |
| 80+80 | 4 | 2 | no | +26.08 | -0.11 | -23.28 | -25.94 | 6.89 | 202.12 |
| 80+80 | 4 | 4 | no | +27.85 | 0.00 | -23.04 | -28.12 | 7.02 | 213.76 |
| 120+80 | 4 | 2 | no | +17.27 | -0.61 | -29.18 | -22.09 | 8.04 | 325.98 |
| 120+80 | 4 | 4 | no | +18.95 | -0.27 | -26.10 | -22.76 | 8.26 | 360.73 |
| 120+80 | 8 | 4 | no | +20.16 | 0.00 | -27.26 | -26.83 | 8.14 | 344.88 |
| 160+80 | 4 | 4 | no | +2.05 | -2.07 | -13.86 | -16.62 | 8.75 | 414.92 |
| 120+160 | 4 | 4 | no | +13.01 | -12.11 | -26.58 | -22.96 | 8.38 | 350.85 |
| 40+80 | 4 | 4 | yes | +23.47 | -3.42 | -31.21 | -30.83 | 5.35 | 111.49 |
| 40+80 | 4 | 8 | yes | +24.08 | -8.70 | -28.29 | -32.79 | 5.35 | 111.18 |
| 40+80 | 2 | 4 | yes | +24.00 | -6.10 | -12.35 | -27.22 | 5.63 | 119.69 |
| 80+80 | 4 | 4 | yes | +22.63 | 0.00 | -22.42 | -21.46 | 6.70 | 194.24 |
| 40+160 | 4 | 4 | yes | +23.75 | -21.69 | -12.94 | -33.64 | 5.64 | 120.98 |

Long local chambers reproduce the stronger excitation and better tuning of v1.43; short local chambers reduce excursion and differential pressure, but the pressure-dependent pitch error returns. Relocating the original neck to the junction gives improved H10/H22 balance in one short-chamber configuration.

Refined candidate and comparison cases (all late windows):

| Case | Rate kHz | Pitch cents | H10 | H22 | H8–16 | H17–24 | H25–64 | 4–8 kHz absolute | p-p mm | AC Pa |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C_test B 650→350 | 192 | +24.03 | -5.51 | -12.50 | -12.89 | -16.71 | -28.33 | -52.59 | 5.65 | 120.39 |
| C_test B 650→350 | 384 | +24.03 | -5.53 | -12.49 | -12.90 | -16.71 | -28.14 | -52.35 | 5.65 | 120.38 |
| 40+160 ratio4 junction | 192 | +23.77 | -21.50 | -13.29 | -23.43 | -14.64 | -33.73 | -60.89 | 5.66 | 121.48 |
| 40+80 ratio4 terminal | 192 | +26.02 | -5.41 | -20.68 | -17.18 | -26.74 | -31.23 | -60.32 | 5.29 | 109.50 |
| C_test B 800→200 | 192 | +32.20 | 0.00 | -20.76 | -8.98 | -19.30 | -33.85 | -55.52 | 4.87 | 75.09 |
| C_test founder C 650→350 | 192 | +24.34 | -1.41 | -14.51 | -7.00 | -19.68 | -27.21 | -50.45 | 5.96 | 134.95 |

Candidate C_test (not the same as D2 founder C) reduces late differential
AC RMS from 280.46 Pa to 120.39 Pa (57.1% lower), lower modal coordinate
excursion from 7.39 mm to 5.65 mm (23.5% lower) and early excursion
from 9.72 mm to 6.27 mm. The late high group normalized median is
-28.33 dB vs -20.43 dB (v1.43), -40.36 dB (v1.39), and about -33.4 dB
in the recorded benchmark. Midrange medians are closer than baseline,
but H10 and H22 remain below their recorded relative strengths.
The late absolute 4–8 kHz output is -52.59 dB model units vs -49.95
(v1.43) and -68.81 (v1.39), still above the original by 16.22 dB.
At >5882 Hz the candidate's plane-wave assumption is unreliable.
Late pitch error +24.03 cents vs +3.18 in v1.43 and +21.50 in v1.39:
not a tuned or final candidate. The two mechanical frequencies are
nearly octave-aligned. Alternate pressure and founder changes preserve
the moderate-excursion regime, but the spectral shape and pitch vary.

## Numerical verification and decision

No-housing control agrees with v1.44 to <1.78e-11 dB per harmonic.
All 26 runs passed the solver and energy checks (maximum scaled
equation residual 2.16e-10, maximum duct step energy residual 3.68e-16 J,
maximum whole-run accounting residual 1.10e-12 J).
C_test 96 kHz/4 mm to 192 kHz/2 mm changes late harmonic RMS 2.11 dB,
absolute band -0.39 dB and pitch +0.029 cents. At fixed 2 mm mesh,
192 to 384 kHz changes late harmonic RMS 0.188 dB, absolute band
+0.234 dB and pitch +0.000657 cents. Broad features are robust to this
screen, but the spatial resolution was not fully converged and some
harmonics differ substantially at coarser mesh; see verification.json.
These results verify numerical accounting, not instrument accuracy.
The older changing-inertance work and empirical jet force remain
unresolved. Local dimensions, cavity geometry, actual flow paths,
radiation, and 3D modes are not measured; mechanical modal amplitudes
must not be identified uncritically with true reed tip displacement.

**Decision:** retain the two-section topology as research infrastructure.
C_test is suitable for a diagnostic listening comparison of sustained
overexcitation against earlier A and B, not an adopted engine.
Continue research into physical tuning and localized inlet/exit
impedance, potential nonlinear expansion loss, realistic chamber
geometry and multi-mode radiation. Preferred musical reference F is
unchanged. No private recordings or audio data are included.

## Reproduce

From this directory, Node.js and Python (NumPy/SciPy for independent screen):
```sh
python network_screen.py
python run_screen.py /tmp/v145 --jobs 2
# Collect existing raw runs without repeating:
python run_screen.py /tmp/v145 --collect-only
```

Files: expanding_duct.mjs, coupled.mjs, network_screen.py and
network_results.json, run_screen.py, coupled_results_1.json,
coupled_results_2.json and verification.json. The two result files
retain all 26 numerical runs.
