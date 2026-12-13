# v1.32 — F baseline, contraction/tuning ablation, pressure validation

User prefers v131 F. Preserve its frozen parameters and raw stems. Complete 2x2 musical comparison: E = archived original mechanics + directional treble observation; F = archived mild contraction and F tuning; G = mild contraction alone; H = F fixed tuning alone, original contraction; I = mild contraction with alternative fixed tuning. G/H/I are complete 96 kHz physical runs using v125's identical 8.819 s input and v131 stateful kernel. No score or gesture modifications. Directional radiation on treble, scalar on bass throughout. All three new runs 33/34 provisional gate. Strict bass criterion both reeds and octave interval within 10 cents: E 12/16, F 10/16, G 8/16, H 6/16, I 11/16. I worst fundamental 65.614 cents, interval 78.370; do not promote. E note-level harmonic measurements are original scalar-source archived diagnostics, unlike its directional audio; do not compare its treble note harmonic share directly. Whole-performance spectral metrics use the actual directional stems.

Alternative tuning: use v131 original-tuning contraction measurements at 350/550/650 Pa; for each reed take negative midpoint of min/max pitch deviations (linear additive-cents approximation, not an actual nonlinear minimax solve). Independent 450/600 Pa tests: 6 bass chambers, 3 configurations, 2 pressures, 36 runs at 96 kHz. C_mild median/max absolute reed error 5.763/14.609 cents; F 4.205/10.086; I 3.412/16.880. Strict checks 8,11,11 of 12. Max octave interval 5.119,.602,1.587 cents. I worsens E2 at 450 Pa. No musical score tuning. No new preferred candidate.

F 192 kHz confirmation first 4.1 s only (17 note events), both rates pass 17/17 provisional gate; matched mechanical pitch deviations max .249 cents lower/.270 cents octave in bass; .168/.125 cents treble. Compare resolution_matched locally. Not full second-passage or general validation. F192 waveform truncated at 4.1 s, not listening clip. All new renders finite and unclipped; existing local mass/bellows/valve residual checks pass. No physics equations changed from v131. Source-component arrays not archived in new render.py; complete audio and decimated mechanical traces in local archive. Pressure CSV was partially snapshotted during execution; reconstruct complete table from all 36 logged rows (pressure_holdout_complete.csv). 

Listening: F/G/H/I, identical synthetic room IR and v131 common gain 7.595258344, no separate loudness normalization. Compact MP3s for the web; raw float PCM and 16-bit listening WAVs in archive. All numerical comparisons on unencoded data. Original recordings and score-derived event rows excluded from public git.

Reproduce with v125/v126/v131 archives and v129 archive extracted as ../recovered129; v125 needs private source excerpt as documented in its README. Run from v132 with NumPy/SciPy/pandas/Numba and ffmpeg:
```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python pressure.py
python render.py --case C_mild --out contraction
python render.py --case C_retune_only --out tuning
python render.py --case C_robust --out robust
python render.py --case C_mild_tuned --out F192 --fs 192000 --seconds 4.1
python analyze.py
```
Next: transient E2 tuning/activation, pressure-robust correction with nonlinear validation, then instrument timbre 1–4 kHz and longer score. Preserve F pending perceptual evidence.
