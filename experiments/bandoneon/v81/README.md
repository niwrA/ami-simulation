# v0.81 — Fixed-gain register and dynamics listening benchmark

No changes to the playable v69 C_reference physical model or approved v70 Oblivion recording. 21 independent cold-start notes: left MIDI 36/48/60 and right 60/72/74/84, each at commanded 200/500/800 Pa. Pressure raised with cosine ramp 0.02–0.06 s, valve depth 4 mm ramp 0.12–0.132 s, release 1.12–1.138 s, duration 1.35 s plus 0.22 s silence. Same valve model as v70. Internal 192 kHz, output 48 kHz mono float32 WAV. Existing common GAIN=1.4052506140398087, no per-note normalization, no added filtering or secondary oscillators. All finite, peak -24.59 dBFS, no clipping. Commanded pressure is not necessarily local reed pressure. No push/pull geometry mapping; left/right are model hands, not bellows directions.

Reproduce from repository root:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/bandoneon/v81/register_test.py --out /path/to/output --workers 4

metrics.csv: early RMS (standard deviation, 0.25–0.45 s), late RMS (0.72–1.08 s), raw peak, Welch PSD (8192 samples, 48 kHz) nominal fundamental +/-6%, octave +/-6%, centroid, power fraction above 3 kHz, fundamental bending coordinate RMS for each reed, local mean pressure and gain-scaled dBFS. Note that the octave-band power includes the fundamental reed's second harmonic and cannot isolate the octave reed. Frequency centroid and spectral fractions in near-silent windows are not musically meaningful. Bass C2 fundamental band is coarsely resolved. 800 Pa late RMS range -38.11 to -32.14 dBFS. C6 at 200 Pa decays to near numerical zero; at 500 Pa still weak and growing at 1 s; at 800 Pa sustains. Bass C4 and treble D5 have particularly slow weak-pressure attacks. These are finite-time responses, not measured activation thresholds. Treble D5 spectral centroid 625/965/1135 Hz at 200/500/800 Pa. All 800 Pa samples have <0.25% PSD power above 3 kHz. This is a relative source/render diagnostic, not calibrated SPL or a verified real-instrument spectral match. No inference of maximum real bandoneon loudness. No shared-bellows polyphony or absolute radiation calibration yet.

WAVs preserved separately with SHA256:
- v81_register_dynamics.wav 2c80047c306823e109d965a5515a1e7cbde91973ec7f2602adfa279c16a1410d
- v81_200Pa.wav 601cf8eaa43711b214578a1a3203a3851a29d889258ea04d7c5af937b34fc4c1
- v81_500Pa.wav 5fc6ec99e12fd28b0a0807051d7e00f5a9dd9a7ea0067974d09eed4e0ce68292
- v81_800Pa.wav bac0904e5f7a1f1f225cb587bc6616cdae5717dd63ff37243ef3dd88beb57f39

Next: distinguish slow growth from true failure to speak with longer holds and pressure down/up sweeps; investigate register-dependent rest offset, geometry, damping and aerodynamic loading with controls. Preserve C_reference as control and do not compensate activation failures with gain. Evaluate chamber/cover radiation, absolute pneumatic energy and shared pressure polyphony separately. CFD branch remains experimental at v80.
