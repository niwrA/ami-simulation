# AMI Simulation

Acoustic Musical Instrument Simulation: a research project investigating sound generation from instrument geometry, materials, airflow, structural mechanics and acoustics. The first target is the bandoneon, particularly the historical Alfred Arnold 142-tone instrument.

## Approach

Build and experimentally validate an offline high-fidelity reference, then quantify the acoustic error introduced by model-order reduction before pursuing real-time performance. Preserve historical experiments, including failed ones. Separate instrument physics, performance trajectories, acoustic scene and recording/listening apparatus. Long-term targets include moving instrument bodies, binaural/VR performance and integration with [tango-arranger](https://github.com/niwrA/tango-arranger).

## Repository contents

- `experiments/bandoneon/`: original Python prototypes through v0.9, preserved without refactoring.
- `results/bandoneon/`: generated synthetic MP3s, numerical CSVs and stationary CFD field data.
- `docs/experiments.md`: research history and limitations.
- `docs/references.md`: research sources and private reference recording timestamps.

## Running

Install Python dependencies in a virtual environment and install FFmpeg separately (on PATH).

```sh
python -m venv .venv
# Windows PowerShell: .venv/Scripts/Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cd experiments/bandoneon
python bandoneon_v08.py
python bandoneon_v09.py
```

Other scripts can be run individually; v0.5 imports v0.4, and v0.9 requires the WAV produced by v0.8. The spatial prototype imports v0 and requires a separately acquired MIT KEMAR normal-pinna SOFA file; set the environment variable `SOFA` to its path. No external HRTF dataset is bundled. Some historical listening variants were produced by additional ad hoc postprocessing, so the archived scripts do not necessarily reproduce every MP3 byte-for-byte. The archived results are retained for comparison. CPU only so far; full reruns have not been tested as part of this archive preparation.

## Scientific status

Experimental and unvalidated. Most audio comes from reduced-order fluid equations and diagnostic acoustic source mixing, not full CFD. The stationary D2Q9 experiment does not yet generate audio. Assumed dimensions and coefficients, excessive excursions, numerical convergence, energy conservation and microphone effects need investigation. Do not treat digital amplitude as calibrated SPL.

Third-party recordings, extracted reference clips and video frames are excluded. No software license has yet been selected; public visibility alone does not grant reuse rights.

- v0.55: matched fine-grid conservative advection and half-step sensitivity; downstream feedback deferred. See experiments/bandoneon/v55/README.md.

- [v0.57: matched register excitation and loudness audit](experiments/bandoneon/v57/README.md)
