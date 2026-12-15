# v1.37 — Coupled outlet midpoint and source audit

An independently transcribed JS port of the v134 unsplit D2 kernel with prescribed reservoir, B/C parameters and edge_narrow contraction (.75,.75,1,.20,.5). Hold total input at the existing lagged value during the outlet substep; change only outlet backward Euler to implicit midpoint, retaining upstream, jet, mechanical updates and endpoint feedback. Thus this is a split first-order coupled method, NOT a fully time-centered solver. No new filter, geometry or tuning. F unchanged.

Ten 2.2 s coupled runs, 20 early/late windows. Analysis uses central differences and coherent FFT sum of the two jet-momentum source derivatives and outlet flow derivative, with original scalar radiation weights, directly at physical rate rather than v134 48 kHz resampling. Baseline B 192k late reproduces archived v134 narrow H22 within .01 dB and H17–24 median within .02 dB; not a bitwise or comprehensive Python parity test. FFT pitch and harmonic estimator follow v134 approximately. No new audio, RMS or peak-digital-output checks; mechanical pitch/peak gates only. Source magnitudes evaluated at the strongest combined harmonic bin, relative to combined peak at that bin (not shares of energy).

| Founder / history / rate | H22 late BE | midpoint | H17–24 late BE | midpoint |
|---|---:|---:|---:|---:|
| B 650–350 96k | -20.20 | -17.86 | -19.96 | -17.91 |
| B 650–350 192k | -19.32 | -17.93 | -18.94 | -17.74 |
| B 650–350 384k | -18.67 | -17.92 | -18.58 | -17.92 |
| C 650–350 96k | -25.90 | -24.53 | -24.31 | -23.92 |
| B 800–200 96k | -21.74 | -18.60 | -20.80 | -19.76 |

B 650–350 late H22 rate spread BE 1.53 dB, midpoint .075 dB. All 20 windows finite, abs fundamental error <35 cents, abs octave mismatch <3 Hz, peak modal displacement/length <.2. Largest late pitch error ~30.54 cents (still too large for music); solver change shifts pitch <.1 cent. Max midpoint isolated outlet energy residual <8e-20 J per step; no full energy conservation claim. H25–64 median slightly declines, not a broadband solution. B 192k late H22 midpoint component levels relative to combined peak: lower reed jet -21.94, upper reed jet -16.87, outlet -0.46 dB. Outlet dominates this bin; not an incoherent contribution percentage. H10 also outlet-dominated. Recorded H22 -2.6 dB, remaining gap ~15.3 dB. Same recording target, no matched pressure or independent reference validation.

Reproduce with Node: node experiments/bandoneon/v137/coupled_screen.mjs (all ten runs), or append B 96000 650 350 for one pair. Exact JS simulation/analyze functions executed in chat against GitHub parameters; CLI wrapper not executed as a Node process. Separate JSON files for C, alternate pressure, and high-rate trials. Initial combined extended run timed out; individual split runs succeeded. Python production kernel not changed.

Next: port outlet change to a separate Python experimental kernel, verify parity and full audio gates; improve upstream nonlinear port and mechanical/jet stepping independently. Compare source spectra, phase and full shape (including higher orders), then introduce geometry-derived additional housing modes without double-counting existing outlet response. E2 cross-note test remains pending.
