# v1.02 - Matched-distance downstream pressure and phase analysis

Continuation of v1.01, same prescribed D5 strip, 800 Pa, 148.5018 um peak bending at 6407.3/11 Hz, 3 mm width, 220 um thickness, 100 um side clearance, 2.5 mm plate, 100 um rest offset. Unchanged v71 immersed-boundary solver from bundle commit 2f931ad73cd9388071317ad503794bdb4ed15777. Added probe offsets 4 and 6 cells to previous 1,2,3 cell offsets. No change to physical or numerical solver. Coarse data reused from v1.01 probe experiment. Fine first cycle had to be replayed because v1.01 fine archive lacked a checkpoint. Fine cycle 1 reproduces the old force result exactly. Cycles 2-5 resumed from new checkpoints. Latest history plus summaries of all 5 cycles and fine checkpoint included. No raw user recordings.

## Results

At cycle 5, coarse/fine total excitation 19.502996/12.763669 mW/m; the fine result reproduces the archived v0.75 force. Fine period 4-to-5 work change 0.1484%, full-field relative drift 0.004952. Force budget closes at RMS 1.2035e-15 N/m (algebraic identity, not proof of continuum accuracy). Pressure contribution 15.206105/11.416339 mW/m; fractional penalty term 4.075170/1.242088 mW/m. The latter is not necessarily a spurious force. Fine total 34.55% lower than coarse; two resolutions do not establish spatial convergence.

At matched 100 um distance, coarse/fine downstream-to-upstream probe work ratios 10.122/4.238; outer quarters of reed width account for 64.35/64.90% of downstream pressure-work proxy. At 200 and 300 um the downstream dominance remains (fine ratios 3.987 and 3.911). Probe pressure estimates are not independent surface tractions and cannot be added to the discrete force budget. Phase analysis subtracts the cycle mean for each component before integrating each 45 degree bin; phase 0 is zero displacement with positive velocity. Complex H1 uses exp(-i*phase), so the argument is the cosine phase relative to reed velocity. Fine downstream edge phase -40.316 deg vs center -55.764 deg; coarse -17.716 and -59.501 deg. The edge contribution remains stronger and closer in phase to velocity than center, but phase is not converged. The largest positive bin of downstream work is 0-45 degrees on both grids; damping bins exist as well. This is one prescribed motion at one pressure, not a demonstration of self-excitation or a general result across the keyboard. No audio generated or changes to playable instrument; no remote commit made in this turn.

## Reproduction

Requires Python, numpy, scipy, pandas. Included solver files are exact copies from the bundle. To continue fine case to e.g. cycle 6, from extracted archive root:

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -c 'from pathlib import Path; from force_budget import run; run((Path("solver").resolve(),Path("fine").resolve(),50,800,6,1.))'
python analyze.py
```

To start fresh use an empty output directory (create it first). Existing checkpoint and CSV summaries are kept together for restart. The script's CLI defaults to running four cases; individual run is preferable for bounded time. Coarse history has only 1,2,3 cell probes, sufficient for matched 100,200,300 um analysis. No independent bitwise checkpoint-restart verification performed here. Full spatial convergence at 25 um and finer, time step/penalty regularization, and actual coupled reed dynamics remain open. No downstream empirical force coefficient fitted from this limited dataset.
