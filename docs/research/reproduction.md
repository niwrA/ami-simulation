# Reproduction guide

## Public numerical baseline: d2-v146-audit

The manifest [validation/d2-v146-audit.json](../../validation/d2-v146-audit.json) freezes 10 Git blob IDs (renderer, dependent solvers, parameters and expected result) from the last v1.46 research commit. The entrypoint preserves the original 2.2 s, 192 kHz, founder B, 650→350 Pa pressure schedule and A/B/C radiation proxy. No private recordings, score or external geometry datasets are required.

Tested locally with Python 3.12.16, NumPy 2.3.5 and Node.js 24.24.0 on little-endian Linux/x86-64. The dedicated requirements file pins the sole Python package needed by this benchmark. Use a Python 3.12 environment and Node 24, preferably those exact patch versions when available. Other platforms and versions are not certified; the script records exact runtime identity and numerical errors. The archive renderer uses native Float64Array byte ordering, so the runner rejects big-endian machines.

From the repository root:

```sh
python -m venv .venv
# Activate it, then:
python -m pip install -r requirements-research.txt
python tools/reproduce.py --check
python -m unittest discover -s tests -v
node --test tests/duct.test.mjs
# Choose a new output directory outside the clone (must not already exist).
python tools/reproduce.py --output /tmp/ami-d2-audit
```

The check validates exact Git blob hashes; checkout must preserve file bytes (avoid newline conversion). The full command executes the frozen renderer without modifying historical files, then uses the shared `src/ami/validation.py` metric. It checks all six sample/window combinations, matched by label, against the saved v1.46 JSON. It reports per-band absolute fraction errors and centroid/crest errors, failing with a nonzero exit status for a mismatch or failed run. Output contains raw float64 model proxy arrays, logs and `reproduction.json` with source and output hashes, manifest hash, exact runtime, commands, timings, metrics and deltas. Reproduction tolerances are numerical, not criteria for physical realism.

The first reconstruction on the above environment reproduced the historical metric JSON exactly using the v1.46 audit. The new runner independently completed all three renders in 77.84 s on the same environment; all 36 scalar metrics (six windows × centroid, crest and four band fractions) matched with zero observed absolute error. All seven Python and three Node quick tests passed locally. The new runner is a read-only alternative: unlike the old audit CLI, it does not overwrite the committed result. All three sequential full renders can take minutes depending on machine. Use quick tests routinely and the full runner on demand. No output is uploaded.

The focused automated tests exercise one-cell analytic equivalence, passive energy balance and unforced decay of both current acoustic network topologies, plus metric validity, gain invariance, archive hash verification and comparator failure behaviour. These are narrowly scoped regression tests, not comprehensive solver verification. A GitHub Actions workflow runs the quick suite only when configured and enabled; full archived experiments are not part of CI.

## Earlier candidates

See [baseline registry](../../validation/baselines.md) and each archived notebook for dependencies and commands. v0.81 and v0.83 use v0.69's physical model; v0.84 adds diagnostic spectral comparisons, not a new preferred detuning model. The preferred musical F is available as permitted [lossy listening copies](../../docs/listening/README.md), but a full physical rerun requires locally archived inputs and several earlier versions.

The legacy `requirements.txt` is intentionally unchanged until the heterogeneous Python/Numba dependencies can be tested and locked; it is not the environment for this benchmark. Historical scripts may require pandas, SciPy, Numba, FFmpeg or additional private inputs. Full reruns and bitwise recovery of older audio are not currently claimed. Preserve original paths, source, parameters and recorded output hashes when recovering them.
