# AMI Simulation

Acoustic Musical Instrument Simulation is a research project investigating how instrument geometry, materials, airflow, structural mechanics and acoustics produce sound. The first target is the bandoneon, particularly the historical Alfred Arnold 142-tone instrument. The long-term goal is a playable physically grounded digital instrument for [Tango Arranger](https://github.com/niwrA/tango-arranger), spatial audio and eventually interactive VR performance, including independently moving instrument bodies and bellows.

## Research approach

Build and experimentally validate an offline high-fidelity reference, quantify the acoustic and performance error introduced by model-order reduction, then pursue real time. Separate instrument physics, performance trajectories, acoustic scene and recording/listening apparatus. Preserve negative results and historical experiments. Numerical verification and perceptual preference are useful but neither establishes empirical physical accuracy.

## Start here

- [Research state](RESEARCH_STATE.md): current decisions, open physical questions and retained baselines.
- [Experiment index](docs/experiments.md): archived notebook directories through v1.47, including earlier prototype history.
- [Historical baselines](validation/baselines.md): musical, articulation and isolated-note candidates; not a single ranking.
- [Validation protocol](validation/README.md): independent measurements, calibration and holdout rules, comparison metrics.
- [Reproduction and tests](docs/research/reproduction.md): first executable, checksum-pinned public benchmark, including Node.js.
- [Research architecture](docs/research/architecture.md): incremental shared implementation and snapshot policy.
- [Sources](docs/references.md) and [listening lab](docs/listening/README.md): retained synthetic listening examples; original recordings are private.

The latest archived experiment is [v1.47](experiments/bandoneon/v147/README.md), an independent-review follow-up verifying the dominant empirical reed excitation and damping work, and recovering the dry structural parameter provenance. [v1.46](experiments/bandoneon/v146/README.md) audited three recent isolated D2 listening samples. None was judged convincingly bandoneon-like. A (v1.39) was preferred only among A/B/C, **not** over all historical results. Earlier sound references include v0.81–0.84 and musical F from v1.31. We will compare historical models under common conditions rather than automatically promote the newest version.

## Repository layout

- `experiments/bandoneon/`: historical executable prototypes and version-specific notebooks, including Python/Numba and Node.js research. Existing paths are retained for reproducibility.
- `results/bandoneon/`: selected synthetic audio, numerical CSVs and CFD results.
- `docs/`: research history, references and listening lab.
- `src/ami/`: new shared research utilities, initially validation metrics only; archived physics kernels have not yet been migrated.
- `validation/`: baseline registry, protocol and pinned public experiment manifests.
- `tools/` and `tests/`: reproduction entrypoint and focused regression checks.

## Reproduce the first public benchmark

Python 3.12 and Node.js 24 are the initial tested runtime families; the exact tested versions and dependency instructions are in [reproduction](docs/research/reproduction.md). From the repository root:

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv/Scripts/Activate.ps1
python -m pip install -r requirements-research.txt
python tools/reproduce.py --check
python -m unittest discover -s tests -v
node --test tests/duct.test.mjs
python tools/reproduce.py --output /tmp/ami-d2-audit
```

The last command reconstructs all three D2 proxy waveforms and compares their metrics against v1.46. It does not alter archived files or require original recordings. It is not physical validation or a full rerun of 146 historical versions.

### Historical scripts

Legacy Python experiments can be run with their individual notebook instructions and the original, unpinned `requirements.txt`; dependencies vary and may include pandas and FFmpeg. For example, from `experiments/bandoneon`, run `python bandoneon_v08.py` and then `python bandoneon_v09.py`. The latter requires the WAV produced by v0.8. The spatial prototype imports v0 and requires a separately acquired MIT KEMAR normal-pinna SOFA file, specified with `SOFA`. No HRTF dataset is bundled. Musical benchmarks can require earlier archives, user score/gestures and private inputs. Some archived audio used ad hoc postprocessing; byte-identical historical reproduction is not presumed. See individual notebooks for commands and limitations.

## Scientific status and data

Experimental and unvalidated as a real instrument model. Most audio comes from reduced-order fluid equations and diagnostic acoustic source mixing, not full CFD. Stationary and prescribed-motion CFD do not yet provide converged, validated coupled audio sources. Actual geometry, pressure, source radiation, excessive excursions and empirical jet work remain important uncertainties. Digital amplitude is not calibrated SPL; improvements in one normalized spectral metric do not demonstrate improved realism.

Third-party recordings, extracted reference clips, video frames and private score/gesture inputs must not be published. Only permitted synthetic audio and non-identifying research results belong here. No software license has yet been selected.
