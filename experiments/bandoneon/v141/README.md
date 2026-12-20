# v1.41 — geometry-dependent open-flow inertance

## Question

The v1.40 canonical-momentum surrogate closed an energy-accounting identity, but worsened D2 tuning, octave locking and high-frequency output. v1.41 returns to the coherent v1.39 equations, testing **only the geometry dependence of the air inertance**. The hypothesis is that a freely spreading upstream flow does not behave like a narrow constant-length duct.

Relevant literature: Denis Ricot, René Caussé and Nicolas Misdariis, *Aerodynamic excitation and sound production of blown-closed free reeds without acoustic coupling: The example of the accordion reed*, JASA 117 (2005), 2279–2290, [DOI 10.1121/1.1852546](https://doi.org/10.1121/1.1852546), [full text](https://acoustique.ec-lyon.fr/publi/ricot_jasa05.pdf). Their two-dimensional potential-flow Eq. 5 describes an aperture-dependent coefficient times volume-flow acceleration; Eq. 8 describes the pressure force, and their discussion connects the excitation phase with upstream fluid inertia. The geometry is not the same as a bandoneon reed passage. The following is an isolated screening approximation, not an implementation of their complete excitation or sound model.

## Model variants

The existing local aperture is g, effective cell width W=width/2, effective legacy path L0=path, overlap length l=intersection of the reed thickness and support-plate axial extent, and rho is air density.

    I_legacy = rho*L0/(W*g)
    I_access = rho*log(1 + 2*L/g)/(pi*W)
    I_hybrid = I_access + rho*l/(W*g)

Here L=reach*L0. The log(1+2L/g) is a positive finite-reach regularization of the literature's far-field logarithm log(2L/g); this regularization is a modeling choice, not a quoted law. The conversion from per-width slit flux to cell volume flux is dimensional. The narrow overlap term assumes an approximately uniform slit section through the actual overlap. The terms may overlap spatially; no end-correction calibration, adjacent-cell interaction, or moving-boundary continuity calculation is claimed.

- **legacy**: unchanged v1.39, included as an implementation regression control.
- **access**: use the upstream access term alone.
- **hybrid**: access and actual overlap passage term.
- **rest-matched**: multiply the hybrid coefficient in each cell by its legacy/hybrid ratio at the zero-modal-displacement geometry. This is intentionally not a physical candidate. It distinguishes inertia's geometry dependence from lowering its magnitude at rest. No sound-data fit.
- Hybrid reach sensitivity: compare L=L0 and L=4L0. The inherited effective path is not a measured upstream reference distance.

All keep the v1.39 differential law I(x)*q_dot=dp-R*q-K*q*abs(q), not the rejected v1.40 momentum derivative. Same existing passage loss, edge Cd, chamber/port models, reed forces, modal data, pressure profile and uncalibrated sound-source proxy. No tuning or gain changes. The model still separately accounts for geometry-related inferred stored kinetic energy and empirical force work; it does not assert local physical energy conservation.

## Initial check

At founder B's rest geometry there is no overlap in any cell, so hybrid and access agree at rest. Their inertance ratios relative to the legacy model range from 1.1666% to 14.6378% (cell-by-cell rest matching would require multipliers of roughly 6.8–85.7). The two formulations are therefore materially different rather than a small correction. The actual overlap changes during motion.

An independent short regression test compares every stored waveform sample against v1.39 when using legacy; all six output arrays (two jet momentum signals, outlet, two modal displacements, and pressure) have exactly zero difference. Short tests verify positive inertance, converged midpoint residual, and rest-match agreement to arithmetic precision. See verification.json.

## Main outcome

The pitch is improved by the smaller access inertia, and B's octave relationship becomes much tighter, but the high-frequency content deteriorates. The rest-matched diagnostic also loses high-frequency output, so merely restoring the original rest-state inertia does not recover the waveform. The empirical jet force performs much less net work on the reed. These results argue against simple substitution of the aperture inertance while leaving the old force law fixed.

The acoustic source calculation is unchanged. Normalized harmonic estimates are only interpreted where the nominal D2 and octave alignment checks pass. The 4–8 kHz band proxy is integrated squared modeled pressure relative to one squared model unit, not calibrated dB SPL. The attack diagnostic is a lower-reed displacement RMS envelope threshold, not an audible onset measurement.

### Quantitative comparison

Same 650→350 Pa B profile, 192 kHz (v1.39 reference is the saved run from v139/coupled_results.json). Late window 1.65–1.90 s:

| Model | Lower-reed cents | Upper reed minus 2×lower peak | H22 relative to strongest | Median H25–64 | 4–8 kHz band proxy | Reed force work over full run |
|---|---:|---:|---:|---:|---:|---:|
| v1.39 fixed path | +21.50 | +0.547 Hz | -18.09 dB | -40.36 dB | -68.81 dB | +3.290 mJ |
| Access | +12.01 | +0.047 Hz | -22.11 dB | -55.24 dB | -89.21 dB | +0.331 mJ |
| Hybrid | +12.05 | +0.047 Hz | -22.06 dB | -55.19 dB | -89.23 dB | +0.334 mJ |
| Hybrid, 4× upstream reach | +12.18 | +0.051 Hz | -22.19 dB | -55.08 dB | -89.81 dB | +0.370 mJ |
| Rest-matched diagnostic | +13.76 | +2.415 Hz | not comparable | not comparable | -81.68 dB | +1.576 mJ |

Reed force work in this table is the inherited empirical jet force's net work, not total aerodynamic work. All variants retain measurable modal motion. The late B hybrid loses 20.42 dB of absolute 4–8 kHz pressure-proxy energy relative to v1.39 and H25–64 median is 14.83 dB lower. At 192 kHz the heuristic lower-reed 50% RMS threshold is 0.235 s for access/hybrid versus 0.185 s for the v1.39 control (rest-matched 0.210 s); the threshold is not calibrated to auditory onset.

The accumulated unpaired geometry-energy bookkeeping term declines from +11.103 mJ in v1.39 to about +0.053 mJ in the access/hybrid cases; this is **not** a measurement of physically conserved energy. The different inertia and motion change the stored energy itself, and nonreciprocal empirical force work remains.

Time-step refinement: 13 full runs completed (nine 96/192/384 kHz geometry variants, one legacy 96 kHz, one reach sensitivity, two additional B/C cases). For B access and hybrid the 192→384 kHz normalized 64-harmonic-vector RMS differences are at most 0.057 dB (both windows); the 4–8 kHz band differences are at most 0.025 dB. The smaller access inertance makes the local equation substantially stiffer: max sampled dt*(R+2K|q|)/I about 10.3 at 96 kHz versus 0.32 for legacy. The same-time midpoint solver converged without fallback and the reported spectral metrics converge under refinement; no claim of general stiff stability. Rest-matched late harmonic estimates are flagged invalid because of octave mismatch, although the raw legacy estimator results are retained. The energy identity audit includes all inherited nonconservative terms, and does not demonstrate physical passivity.

Additional screens, at 192 kHz (reference v1.39 at the same pressure and sample rate):

| Case | Model | Late pitch error | Late octave mismatch | Late 4–8 kHz band |
|---|---|---:|---:|---:|
| C, 650→350 Pa | v1.39 | +17.22 cents | +1.973 Hz | -71.81 dB |
| C, 650→350 Pa | Hybrid | +13.08 cents | -0.029 Hz | -90.11 dB |
| B, 800→200 Pa | v1.39 | +30.99 cents | +0.256 Hz | -78.60 dB |
| B, 800→200 Pa | Hybrid | +15.96 cents | +1.647 Hz | -102.56 dB |

C's late relative H22 rises (-25.86 to -20.07 dB), but its absolute 4–8 kHz band is weaker by 18.30 dB. Thus a normalized harmonic gain alone would be misleading. The lower-pressure B variant misses the octave relationship; its harmonic alignment is not valid. These extra cases were screened at one rate, not independently refined.

## Decision and next step

No listening candidate is promoted. The frozen v1.39 model is the numerical research baseline; the musical F reference is unmodified. The next target is the **distributed local pressure force**, not arbitrary scaling of air inertia to boost upper harmonics. In the Ricot potential-flow treatment the aerodynamic pressure includes both a velocity-squared contribution and terms involving time derivatives of velocity/flux; their Eq. 8 must be mapped cautiously to the actual gap/face geometry, pressure reference and existing pressure-load term to avoid double counting. Screen that phase relationship independently and then with a geometrically justified inertance; retain the same-time solver and look for joint improvements in pitch, octave coupling, onset, and absolute high-band output. A 3D local flow solution or measurement may ultimately be required. No recordings or musical sound files are included in this experiment.

## Reproduce

From this directory:

    node verify.mjs
    node open_flow.mjs legacy B 96000 650 350
    node open_flow.mjs access B 192000 650 350
    node open_flow.mjs hybrid B 192000 650 350
    node open_flow.mjs hybrid B 192000 650 350 4
    node open_flow.mjs rest-matched B 192000 650 350
    node open_flow.mjs hybrid C 192000 650 350
    node open_flow.mjs hybrid B 192000 800 200

Full outputs include both spectral windows, oscillator displacement diagnostics, per-cell rest geometry, selected local inertance range, energy terms, and solver checks. Result aggregation (node aggregate.mjs, after recording individual full CLI outputs with the names used in the script) deduplicates common rest geometry maps into geometry_maps.json; each run’s dynamic min/max and actual rest inertance vector remain in results.json.
