# v1.13 - Pressure-history pilot with recording-aware scoring

Independent continuation of v1.11, not a merge of v1.12. The remote research/v112-pressure-history branch and main pointed to 57b3d60f77904f56baf7855cd8d621450771f7c1 at inspection. No v1.12 source was available here. The original C genome and its two alternatives were not changed.

30 continuous D2 renders: A/B/C x six gestures at 96 kHz, B/C x four gestures at 192 kHz, B/C x two additional 200 Pa gestures at 192 kHz. Dry audio at 48 kHz, original fixed gain, no recording filter applied to audio. Pressure is prescribed reservoir pressure; button travel is 4 mm. Pressure starts with 40 ms ramp, button opens at .08 s; decrescendo starts .95 s, ends 1.30 s, button release at 2.35 s. Four 250 ms windows at .65, 1.30, 1.55, 2.00 s. All 30 render files finite and peak below digital full scale. Gate is a provisional diagnostic: fundamental within 35 cents of nominal MIDI frequency, octave within 3 Hz of twice fundamental, RMS above -65 dBFS, per-window modal peak / reed length <.2. The score table gate applies to first and last windows only; inspect history_windows.csv for all four. Not a complete mechanical or energy audit.

At 192 kHz, C direct 200 Pa late -50.099 dBFS, H8-24 peak-square share .0501%, pitch +10.96 cents; C 800->200 late -44.179 dBFS, share 2.393%, pitch +32.45 cents. B corresponding levels -49.979 and -44.525 dBFS. These are finite-time history differences, not proof of distinct asymptotic attractors. At 350/500 Pa late RMS differences are under 0.7 dB for each B/C pair. At 500 Pa some late windows fail octave gate. The pressure-dependent level change is better explained by some ramps than constant pressure, but the differential harmonic error generally increases. Neither a recording response nor pressure history uniquely identifies the actual instrument or playing gesture. The scoring fit uses grouped early/late windows from the same D2 recording used in founder selection; the held-out times are not independent instrument validation. Response uses bounded smooth basis functions and per-channel gain, fitted on training windows only, applied to held-out shape and approximate harmonic level. No room impulse response or gain control is fitted. The fixed-weight contrast score does not account for pitch-shift-dependent microphone response.

Reproduce using Python NumPy, pandas, SciPy, Numba, with the original v71 bundle checked out at 2f931ad73cd9388071317ad503794bdb4ed15777. Set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. In this directory:

```
python history_trial.py /path/to/experiments/bandoneon/v69 reference_windows.csv 96000
python history_trial.py /path/to/experiments/bandoneon/v69 reference_windows.csv 192000
python history_trial.py /path/to/experiments/bandoneon/v69 reference_windows.csv 192000 --soft
```

The archived v1.11 source is included for dependencies; V111_README.md explains the earlier calibration. reference_windows.csv contains derived features only, not the original recording. C_pressure_history.wav is direct 200 Pa followed by 800->200 Pa, at identical fixed gain. Individual rendered WAVs and JSON windows are preserved. No new genome selected, no merge or GitHub commit made.
