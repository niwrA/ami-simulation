# Research state — 2026-12-21

This supersedes the v0.85-era navigation note without changing the historical experiment notebooks. Latest archived experiment: [v1.47](experiments/bandoneon/v147/README.md) (independent review power audit; no physics change). Last listening decision: all recent isolated D2 A/B/C variants are far from a real bandoneon; A is comparatively closest, and earlier experiments sounded better according to the listener. Neither A nor musical F is established as the global best model.

## Retained references, not successive replacements

- **v0.70**: approved earlier extended performance; retain v0.69 C_reference mechanics. Separate CFD results not used as sound sources.
- **v0.81 / v0.83**: fixed-gain register and articulation work, promising bass; weak upper-register activation remains.
- **v0.84**: pressure-dependent listening test liked; regular detuning/co-vibration effect not liked. Prefer investigating organic pressure/airflow/valve effects rather than imposed regular modulation.
- **v1.31 F / v1.32**: earlier preferred musical comparison; F preserved despite strict bass octave/pitch issues. v1.32 tested isolated pressures and the first 4.1 s at 192 kHz, not full-passage or real-instrument validation.
- **v1.39 A**: numerical coherent-midpoint candidate; isolated D2 comparison only. v1.43 B and v1.45 C distributed models are rejected as adopted listening baselines, retained as research infrastructure.

See [baseline registry](validation/baselines.md) for precise distinctions, input availability and recovery priorities.

## Independent physics review follow-up

[v1.47](experiments/bandoneon/v147/README.md) independently reproduced the review on frozen v139, B at commanded 650 Pa, 1.0–1.6 s. At 96 kHz ~86.7% of net modeled reed input work comes from the empirical jet force and ~67.6% of dissipation is threshold drag; at 192 kHz nearly identical. Across the 1.6 s runs the sum of empirical jet work and changing-inertance work is ~3.96 times combined reed dissipation, despite numerical identity closure. Removing either term alone changes amplitude substantially; these are not validated replacements. Preserve the reciprocal pressure/swept-volume pair and coherent integration. The dry beam provenance yields 184.89 mg lower-reed tip mass, with first-mode nominal unloaded frequencies 73.416/146.832 Hz distinct from the stored effective +59.84/+57.67-cent retunes.

Historical v69 already uses similar empirical force/drag and radiation terms, so their presence does not uniquely explain the later sound regression. Prioritize a matched older/newer comparison and independent physical measurement. Do not remove dipolar radiation solely because outlet flow also radiates, or use plate thickness as a universal excursion cutoff. See v147 for the qualifications, literature and controlled measurement plan. No external review text or private data published.

## Listening finding (v1.46)

[v1.46](experiments/bandoneon/v146/README.md) audits early and late windows of 192 kHz raw A/B/C proxies, founder B and commanded 650→350 Pa. Late 4–8 kHz energy fractions (within 0–8 kHz) are 0.093%, 8.174%, 2.547%; centroids 340, 1125, 630 Hz respectively. B oversteers during attack **and sustain**; C does not solve the perceptual regression. Earlier [recorded D2](experiments/bandoneon/v133/README.md) had important harmonics H10 (~734 Hz) and H22 (~1615 Hz). Its recorded broadband energy fractions, pressure, transfer function and absolute SPL are not established. Do not equate higher harmonic medians with improved sound or infer the cause of the perceptual differences from spectral summaries alone.

## Open scientific questions

1. Re-establish matched historical listening baselines and add new, privately retained isolated notes at diverse pressures, hands, register and direction. Keep calibration and holdout partitions frozen before tuning.
2. Review aerodynamic and acoustic energy coupling: v1.39 converges numerically but changing jet inertance and empirical force work remain unresolved. v1.40's conservative surrogate is a hypothesis, not a derived open-jet law.
3. Distinguish radiation/observation from excitation. Existing jet-momentum and terminal-flow source weights, shielding and interference are uncertain. Measure geometry and radiation or constrain uncertainty before further speculative housing sweeps.
4. Check mode shapes, actual reed excursion/large-deflection assumptions, octave locking, high-register activation, valve topology/contact and dynamic response. Distinguish commanded pressure from measured local pressure. Direction-specific geometry, shared bellows and calibrated SPL remain open.
5. Keep CFD work separate until spatial and time convergence, independent force/flow checks and reciprocal FSI justification. v0.80 was a documented earlier nonuniform transient CFD state, not the latest overall model; its startup comparison did not establish periodic nonuniform spectra. See individual later CFD notebooks in the [index](docs/experiments.md).

## Current engineering milestone

Consolidate without rewriting research history: current docs, explicitly retained baselines, a frozen public D2 numerical reproduction case, small automated tests, and a shared validation module. Next extract stable physics kernels *only* after parity tests with frozen snapshots. Document units, ranges, input provenance, dependency and code revisions in every new experiment. No new purportedly improved acoustic model until we can test it against independent measurements and the retained perceptual baselines.

See [validation protocol](validation/README.md), [reproduction](docs/research/reproduction.md), [architecture](docs/research/architecture.md) and [experiment index](docs/experiments.md).
