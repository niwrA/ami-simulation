# v1.43 — distributed downstream acoustic channel (D2 research)

## Hypothesis and implementation

The earlier coupled v1.39 model had one downstream compliance and one outlet
neck, so it could not describe spatial propagation within the air cavity.
Reed-chamber resonance can influence tone and reed excitation; see J. Cottingham,
[Reed chamber resonances in free reed instruments: Problems and possibilities](https://viennatalk2015.mdw.ac.at/index.htmlpage_id%3D13002%26pap%3D80.html)
(Vienna Talk 2015, invited conference abstract, not peer-reviewed) and
[A Survey of Recent Studies on Initial Transients in Free Reed Oscillation](https://pub.dega-akustik.de/ICA2019/data/articles/001430.pdf)
(ICA 2019). These motivate investigating acoustic feedback, not any specific
bandoneon dimensions.

Replace, rather than cascade onto, the v1.39 downstream compliance. Keep
the total founder-specific air volume, existing terminal neck inertance and
resistance, upstream plenum, reed modes, jet model, pressure schedule and
radiation proxy. For B, V=18.34549 mL, C=V/(rho*c^2), I_out=73.1563 SI,
R_out=100000 SI. An assumed uniform channel of length L and cross-section
A=V/L contains N cells of compliance C/N. There are N-1 internal flows
with inertance rho*(L/N)/A, plus the old neck at the last cell.

For each cell j:
  (C/N) dp_j/dt = source_j + q_(j-1) - q_j
  I_j dq_j/dt = p_j - p_(j+1) - R_j q_j
where inlet at the left boundary has no external flow, and pressure beyond
the last neck is ambient. Each reed injects its summed jet flow minus
modal swept-volume flow into a specified cell and experiences its own
local downstream pressure; the upstream pressure remains uniform. The
existing empirical aerodynamic forces are unchanged.

The midpoint branch equations reduce to a pre-factored positive
tridiagonal pressure solve within the common nonlinear midpoint iteration.
Endpoint updates use twice the midpoint minus the old value. Explicit
energy accounting includes each cell and each internal flow:
E = sum(C_cell*p^2/2 + I_j*q_j^2/2);
delta E = dt*(sum(source_j*p_j) - sum(R_j*q_j^2)) at the midpoint.
This network by itself is passive; it is not an output EQ. The older reed/jet
model remains an empirical, not fully reciprocal model.

For a simple damping sensitivity test, internal R_j is constant and equal
to 1/N times the estimate
  R_wall = perimeter*L/A^2 * sqrt(rho*mu*2*pi*1000/2),
using equivalent circular perimeter. This is a linear boundary-layer
scaling frozen at 1 kHz, not a broadband thermoviscous model. No thermal
loss, detailed wall shape or frequency-dependent end radiation is included.
The original terminal neck resistance is unchanged. The end-cell
half-lengths are not additional branch inertances; the discretization
converges toward the continuum, not exactly at finite N. N=1 recovers the
old model algebraically.

## Geometry and independent frequency-domain screen

Predeclared lengths 40, 80, 160, 240 mm are multiples of the 40 mm lower
reed length, not fitted to recorded harmonic frequencies. The volume is
fixed so their areas differ. These are hypothetical elongated local
air paths, **not measured dimensions of the wooden bandoneon housing**.
The 160 mm case is ~114.66 mm² area, equivalent circular diameter ~12.1 mm.
A real instrument is likely more complex; chamber length, section, port,
source location, coupling and upstream volume all need measurement.

The separate Python frequency-domain solver excites unit volume flow
at one cell and solves the actual discrete topology (2 Hz sampling
from 2 to 8000 Hz); reports q_out/q_source, input impedance and peak
frequencies. Compare to the continuum uniform-line result with propagation
constant gamma=sqrt(Z_series*Y_shunt) and characteristic impedance
Zc=Z_series/gamma:
  q_out/q_source = 1/(cosh(gamma)+(Z_out/Zc)*sinh(gamma)).
Z_series and Y_shunt here are the total line parameters (gamma includes L).
The old lumped gain is 1/(1+i*omega*C*Z_out).

Lumped peak 1626 Hz, +17.52 dB (flow gain, not SPL). Fine-mesh first
peaks for 40/80/160/240 mm: approximately 1334/920/514/352 Hz.
For 160 mm at N=160 the first four peaks are 514, 1546, 2578, 3612 Hz.
The new network relocates the old peak and adds distributed modes; no
duplicate 1.6 kHz resonator is added. Minimum real driving-point impedance
across checked configurations and samples was positive (9408 SI); the
one-cell complex transfer error versus analytic lumped reference was
1.04e-14. At 160 mm, magnitude RMS vs continuum decreases from 2.23 to
1.04 to 0.68 dB as N=40,80,160; peaks can be sensitive to mesh.

## Coupled nonlinear results

15 complete 2.2 s pressure/valve simulations; early window 0.50–0.75 s,
late 1.65–1.90 s. B and C are D2 research founders, not preferred listening
reference F. Use v1.39 analysis and v1.40 harmonic-validity checks.
All runs satisfy the nominal harmonic comparison validity test (not proof
of measurement accuracy). Absolute bands are dB relative to one model
unit, NOT calibrated acoustic SPL. Harmonic medians are normalized to the
strongest analyzed harmonic separately for each run/window.

Late B, 650 to 350 Pa, screen at 96 kHz:

| channel L | cells | pitch cents | octave error Hz | H10 dB | H22 dB | H25–64 median dB | 4–8 kHz model dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| lumped control | 1 | +21.50 | +0.55 | -12.20 | -18.05 | -40.40 | -68.94 |
| 40 mm | 10 | +22.68 | -0.09 | -10.98 | -20.89 | -34.13 | -59.20 |
| 80 mm | 20 | +24.51 | ~0 | -7.20 | -22.17 | -27.51 | -51.74 |
| 160 mm | 40 | +3.59 | ~0 | -9.31 | -11.41 | -20.54 | -49.79 |
| 240 mm | 60 | -38.19 | ~0 | -8.31 | -22.04 | -18.02 | -57.44 |

Select 160 mm as a hypothesis for convergence and robustness tests because
it yields comparatively small tuning error AND broad harmonic gains,
not as proven physical geometry.

Late B, 650 to 350 Pa, at 192 kHz:

| metric | original v1.39 | 160 mm N=80 | 160 mm N=160 |
|---|---:|---:|---:|
| pitch cents | +21.50 | +3.18 | +2.97 |
| octave difference Hz | +0.547 | +0.000111 | +0.000120 |
| H10 | -12.19 | -9.37 | -9.37 |
| H22 | -18.09 | -11.35 | -11.31 |
| H8–16 median | -19.30 | -10.23 | -9.98 |
| H17–24 median | -18.22 | -14.12 | -14.10 |
| H25–64 median | -40.36 | -20.43 | -20.36 |
| 4–8 kHz absolute model dB | -68.81 | -49.95 | -50.59 |

At N=80 the 192 vs 384 kHz late harmonic RMS difference is 0.329 dB;
late absolute 4–8 kHz difference 0.039 dB; pitch difference 0.00214
cents. At 192 kHz, N=40 vs 80 late harmonic RMS is 1.80 dB, N=80
vs 160 0.97 dB and absolute band difference 0.64 dB. Broad improvement
is robust, but individual harmonics are not fully spatially converged
(max 3.83 dB for late N80 vs N160). At N80 the alternate B pressure
800 to 200 Pa gives +5.60 cents, H25–64 -21.97, absolute band -58.32 dB;
C 650 to 350 Pa gives -5.60 cents, H25–64 -17.56, band -51.24 dB.
Separating the two source locations to cell 0 and midpoint cell 40
changes the late B pitch to +6.54 cents and band -47.67 dB; the spectral
shape changes significantly. Removing internal wall loss gives late
B +6.81 cents, H25–64 -15.58 and -46.65 dB absolute band. Thus geometry,
source positions and damping need validation.

The mechanical attack proxy (onset of 3 consecutive 20 ms RMS frames at
50% of each run's own early sustained lower-reed RMS, 5 ms hop) shifts
from 0.185 s absolute time (lumped N=1) to 0.120 s (160 mm N=80/160,
all tested rates). The valve ramp begins at 0.080 s, making the proxy
105 vs 40 ms from ramp onset. This is not a measured auditory onset.

## Verification and limits

N=1 reproduces v1.39 harmonic magnitudes to <4.5e-12 dB. All 15 runs
completed without iteration failures. Maximum scaled accepted midpoint
residual 2.46e-10, maximum discrete downstream step energy discrepancy
5.41e-16 J, maximum whole-run energy accounting discrepancy 9.25e-13 J.
These verify equations and numerical bookkeeping, not physical accuracy.
For 160 mm N80 at 192 kHz source work 0.5941 J, wall loss 0.1026 J,
empirical jet-force work +0.01562 J, changing jet-inertance work +0.02473 J.
Those last two terms are unresolved modeling contributions, not evidence
of reciprocal physical energy closure.

The lower reed modal coordinate is large (early 9.72 mm peak-to-peak,
late 7.39 mm, length 40 mm; coordinate is not independently verified
tip displacement). Large-deflection mechanics, stress and slot geometry
are not checked. Output remains the previous coherent proxy of two
jet-momentum derivatives and terminal-flow derivative; phase and far-field
radiation are not calibrated. Strong high harmonic output may overstate
real sound, especially with simple damping. The recorded D2 benchmark
suggests the highest group is too strong while individual H10/H22 are
still too weak. Do not equate normalization with realistic absolute SPL.

**Decision:** retain as promising research candidate, not final sound
engine or replacement for F. Next investigate measured geometry, realistic
frequency-dependent wall and outlet radiation losses, and reed excursions.
A controlled D2 listening comparison is now worthwhile as a diagnostic
if desired, not as confirmation of the model. No recordings or audio
files are included in this experiment.

## Reproduce

From this directory, Node.js and Python (NumPy/SciPy for the independent
network screen):
```sh
python network_screen.py
python run_screen.py /tmp/v143 --jobs 2
# To aggregate existing raw JSON results without rerunning:
python run_screen.py /tmp/v143 --collect-only
```
`duct.mjs`: passive line solve / energy audit. `duct_coupled.mjs`:
same-time integration in inherited v1.39 dynamics. `network_results.json`:
frequency response summary. `coupled_results.json`: all 15 full numerical
runs (spectral metrics, 64 harmonic levels per window, solver/energy/
oscillation diagnostics and verification comparisons; not raw audio).
