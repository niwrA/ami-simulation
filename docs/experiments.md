# Experiment log

| Version | Development | Status |
|---|---|---|
| 0.1 | Self-excited lumped reed; spatial KEMAR renderer | Approximate aerodynamics, fixed poses |
| 0.2 | Unsteady flow inertia | Reduced order |
| 0.3 | Distributed slit flow and viscosity | Independent sections |
| 0.4 | Coupled compressible upstream/downstream volumes | Assumed chamber geometry |
| 0.5 | Momentum and outlet radiation | Diagnostic source mix, unvalidated relative strengths |
| 0.6 | Finite thickness; separate stationary 2D lattice Boltzmann CFD | CFD not coupled to sound |
| 0.7 | Historical plate dimensions, tapered clearance, thicker tongue | Excessive reed excursions |
| 0.8 | Reciprocal pressure coupling and mechanical work | Empirical jet loading remains |
| 0.9 | Geometry-derived one-way waveguide transfer | No chamber feedback; hypothetical dimensions |

## Listening observations

- v0.5 equal-RMS mix C: convincing until harsh upper harmonics at high intensity.
- v0.6 B (plate03): promising tone, but octave reed is largely suppressed and assumed plate thickness is not representative.
- v0.7 C (taper25) and E (thick_tongue): promising; E sounds more bass-like.
- v0.8 B (treble_coupled): promising evolving harmonics, underlying tone lacks richness.
- Spatial prototype: stereo position and reverberation audible, distance less convincing.

## Next research steps

1. Prescribed-motion CFD with moving boundaries, pressure and viscous force integration, cycle work and mesh/time-step convergence.
2. Variable reed thickness profiles, shared pneumatic/acoustic coupling between octave reeds, realistic chambers and enclosure radiation.
3. Compare lower harmonic balance and dynamics against isolated real notes, accounting for unknown recording transfer functions.
4. Independent moving body poses, fan-shaped bellows, valve and knee gestures, configurable room and distance-dependent HRTFs.
5. Validate high-fidelity model before reduction; investigate CUDA acceleration (RTX 2060), then real-time and VR.
