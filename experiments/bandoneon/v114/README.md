# v1.14 — Extended pressure-history stability experiment

This experiment preserves the v1.13 geometry kernel and A/B/C founder genomes. It deliberately does not require the real recording or fit a microphone response. It isolates reed/flow/chamber memory under prescribed reservoir pressure; it does not yet couple the v1.12 bellows compliance.

## Reproduce

From repository root, with Python 3.11, numpy, scipy, pandas and numba:

    python experiments/bandoneon/v114/memory_trial.py --out /tmp/v114-c --founders C --rates 192000 --hold 10

For refinement and alternative founder:

    python experiments/bandoneon/v114/memory_trial.py --out /tmp/v114-refine --founders B C --rates 96000 192000 384000 --hold 10

For a common brief pressure perturbation, use a separate output directory and add --pulse 50 (Pa); repeat with -50. To check alternative final pressures, use --target 350 or --target 500 in separate output directories.

Both histories are identical after 1.30 s except for an optional common perturbation. Opening is the same in both runs. The 200 Pa trial repeats the earlier gesture through 2.25 s; longer sustain is the only intentional change. Each run retains internal states continuously. Outputs include fixed-gain WAV files, windowed spectral and mechanical diagnostics, and matched differences. No automatic attractor classification is made.

Compare the v1.13 192 kHz early and late metrics before interpreting longer results. A persistent separation in finite-time windows at multiple resolutions would support, not prove, multiple stable regimes. A vanishing separation would support slow transient relaxation. Oscillation frequency and modal amplitudes must remain valid; transient windows during a pressure pulse must not be interpreted as stationary. The existing pitch and activity gate is only provisional; clipping, mechanical contact, complete work/energy balance and independent experimental validation remain separate concerns. Neither the pressure-command pulse nor the prescribed reservoir is a calibrated player model.

No real recording data, new optimized genome or recording response is included. Report actual executed rates, durations, numerical failures and invalid windows before selecting any new listening candidate.
