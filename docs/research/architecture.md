# Incremental research architecture

Existing version folders are immutable historical implementations. Git's content-addressed storage avoids storing identical blobs repeatedly, but duplicated paths and positional APIs still hurt maintenance and auditing. Do not retroactively edit every copy or remove nested prior trees: historical imports and exact reproduction could break.

## Boundaries for future shared code

- `src/ami/`: actively maintained model/validation code with explicit versioned APIs. Separate geometry, reed structure, airflow, valves, acoustic networks, radiation/observation and performance inputs. Keep experimental variants pluggable and layer coupling explicit.
- `experiments/`: hypotheses, compact configs and notebooks/results; existing version subtrees are historical snapshots at their current paths.
- `validation/`: independent protocol, immutable source/parameter hashes and benchmark manifests. Private measurements remain outside Git.
- `tools/` and `tests/`: reproducible invocations, pinned runtime requirements and inexpensive deterministic regression checks; longer runs explicitly opt in.

## Migration lifecycle

1. Inventory source blobs and dependencies at a pinned commit. Choose a stable kernel only after recovering a reference output, relevant dimensions/units and known limitations.
2. Expose a structured, validated configuration: physical SI units, expected ranges, shape and provenance, and explicit parameter names. Keep a thin adapter around existing Numba positional kernels; avoid silently changing JIT arithmetic, iteration order or defaults.
3. Extract one implementation to the shared package, preserving frozen originals. Implement tests against the archive at identical states/parameters (waveforms, forces, flows, residuals and intermediate state where appropriate). Include bypass, passivity/conservation, mesh/time refinement when meaningful and invalid input tests.
4. Admit new experiments using a manifest with exact code revision, dependency versions, parameter file/hash, input identities, sampling/time-step, output hashes, commands and run outcome. A documented code or config change is a new revision. Record expected numerical differences and avoid treating the latest revision as more physically valid by default.
5. Tag known reproducible historical revisions once independently reconstructed and verified; do not invent full reproduction status, or repoint historical tags. Existing archive copies remain until a separate reviewed migration demonstrates their removal is safe.

The first extraction is the shared *analysis* utility used by the frozen public D2 audit. Physics kernels remain unchanged. Future extraction should start with the passive acoustic network and narrow interfaces, followed by physical coupling after independent equation review. Consider asking an independent reviewer to audit variable inertance work, empirical reed forces, acoustic loading/source radiation and parameter identifiability. Preserve failed hypotheses.

CI should cover fast deterministic tests, never run every archived simulation automatically. Full reconstruction is opt-in and timed. Pin new runnable environments based on verified runs; the heterogeneous legacy dependencies still need inventory. License selection requires the repository owner's decision.
