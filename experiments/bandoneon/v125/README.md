# v1.25 — La Melodia de Nuestros Adios: Tango Arranger benchmark

User prefers listening example B from v123 (C geometry across bass, base treble), reports tuning issues, and explicitly prefers this Tango Arranger arrangement over El Choclo. This is a new musical benchmark, not a new physics closure. The original source is `niwrA/tango-arranger`, commit `bd659fbbf754d276e61d2922e357944ffaa86569`, file `src/presets/la-melodia-de-nuestros-adios.json`, blob `962d9b050c5d7ac17ac46a86a04edb4bc5126bdc`. Actual generatedScore Bandoneon I and Contrabass events in measures 1–2 and 17–18 were selected, and copied from the connector output to the local source excerpt. The former goes to right hand and latter to left. One B1 is raised to B2 to stay in modeled keyboard range. No claimed original solo bandoneon arrangement. Original tempo 126 quarter-notes/minute and source event onsets retained within each excerpt. Articulated opening gates .68 (right) and .72 (left), connected passage .98 and .92, with pressure accents and independent opening ramps. These are exploratory performance gestures, not original recorded playing or a transcription of gestures. No direct Bandoneon II part in this reduction. One pull direction. 34 key events, 11 note chambers, 22 reeds. Total 8.819 seconds including precharge, a 550 ms inter-excerpt gap and release.

Use the v124 stateful kernel unchanged. Eight new frozen note geometries from recovered v69 inventory, three previous tuning corrections retained, new notes calibrated on separate isolated 550 Pa holds. First-mode natural frequency adjustments only; no digital pitch shifting. Retain v124 20 L effective compliance, 5 ms actuator response and slow flow compensation. Dry and room listening copies share one linear playback gain, same illustrative room impulse response as v123. No recording-derived data or music excerpt committed to public Git (source is accessible in the user's Tango Arranger repo). The local research archive retains the exact excerpt used.

## Reproduction

Fetch the exact preset as a local file from the pinned commit, then in this directory:

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python import_excerpt.py /path/to/la-melodia-de-nuestros-adios.json
python musical_score.py
python long_render.py --case C_tuned --out tuned --fs 96000
python summarize.py
python make_listening.py
```

The importer verifies the original Git blob hash. Local archive includes the already extracted `source_excerpt.json`; skip import in that case. Optional independent tuning: `python tune.py calibration_v123.csv`; optional legacy note geometry generation: `python inventory_generate.py /path/to/legacy/experiments/bandoneon --out inventory`.

## Executed result

Single complete 96 kHz physical render, 34/34 scored events, 33/34 legacy gate, 30/34 strict both reeds and octave interval within 10 cents. All 18 treble events meet strict gate; 12/16 bass. Median absolute fundamental deviation bass 2.332 cents, treble 0.128 cents; maxima 15.053 and 1.460 cents respectively. Maximum octave interval error 35.923 cents on short E2. Peak raw waveform .098385, finite and unclipped. 77.08 s render, max full-rate block arrays 62.016 MB. No new model selection or 192 kHz confirmation; no fresh A/B against untuned model for this score. Pitch estimates are mechanical and short bass windows remain uncertain. Room is synthetic, not calibrated. No changes made to Tango Arranger.
