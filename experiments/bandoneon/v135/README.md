# v1.35 — Fixed-frequency housing transfer sensitivity

Retain v131 F unchanged. This is a retrospective spectral diagnostic, not a physical re-render. Use all 32 archived v134 confirmation windows, 64 harmonic magnitudes each. Fit only B edge_narrow 650->350 Pa late to two previously published D2 targets: H10=0 dB, H22=-2.6 dB, relative to strongest harmonic. Evaluate fixed absolute resonances 734.16 and 1615.152 Hz, complex pressure transfer H(f)=1+sum(a_j/(1+i Q_j(f/f_j-f_j/f))), with a_j=10^(g_j/20)-1. Normalize predicted peak magnitudes to their own maximum. Search Q in {1,2,4,8}, integer nominal isolated gains 0..cap dB, caps 6,12,18,24. Direct and resonant pressure contributions are coherent in this hypothetical transfer. No claim of calibrated gain, passivity, geometry or source coupling.

| Gain cap | Q1,Q2 | g1,g2 dB | Training two-peak RMSE dB |
|---|---|---|---|
| 0 | n/a | 0,0 | 14.626 |
| 6 | 1,1 | 6,6 | 8.184 |
| 12 | 4,4 | 12,12 | 3.253 |
| 18 | 4,2 | 12,18 | 0.020 |
| 24 | 4,2 | 14,20 | 0.004 |

For cap 18 fixed transfer, B edge_narrow late 800->200 improves two-peak error 16.75 to 1.96 dB; B steep late 650->350 12.45 to 1.91, 800->200 17.27 to 1.62. C edge_narrow late 650->350 20.67 to 5.00; 800->200 18.60 to 6.90. These are synthetic transfer tests against the same real target, not independent validation, and no matched pressure. Early windows have no two-peak target here. This does not measure full harmonic-shape fit, phase coherence within paired reed sources, or audibility. Frequencies were chosen from target peaks, so the close training match is unsurprising. The 18 dB cap was selected as the lower cap achieving near-zero training error, not a measured physical limit. A recording response could explain some of the apparent resonances. The archived spectral peak frequencies are approximated as n times the estimated f0; paired reed detuning complicates this. No private recordings or music included.

Reproduce from repository root with Node.js:
```
node experiments/bandoneon/v135/housing_screen.mjs
```
The equivalent numerical calculation was executed against GitHub CSV contents in the research chat; committed Node wrapper not separately executed there.

Next: derive candidate housing modes independently from measured or literature-supported dimensions (including ports and acoustic loading), test across notes and registers at fixed absolute frequencies, and measure full-spectrum and pressure-contrast error. Compare volume-flow monopole and distributed jet momentum dipole sources with phase. Test F E2 as an independent note before modifying F; preserve tuning and transient gates. Do not adopt a fitted post-filter as an instrument mechanism without geometry/source validation.
