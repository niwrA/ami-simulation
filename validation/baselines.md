# Historical baseline registry

Distinct listening tasks are not a single league table. These references should not be superseded simply because version numbers increase. The listener's December 21 feedback explicitly states that earlier results were better than current isolated D2 A. Specific historical ranking must be recovered via matched listening tests, not inferred.

| ID | Frozen notebook | What to preserve | Recovery status |
|---|---|---|---|
| musical-v70 | [v0.70](../experiments/bandoneon/v70/README.md) | Original approved extended performance; shared prescribed pressure, v69 C_reference. | Private score/gesture/audio archive required; public code and numerical CFD summary. Not rerun. |
| register-v81 | [v0.81](../experiments/bandoneon/v81/README.md) | Fixed common gain, 21 independent notes, 200/500/800 Pa; musical bass. | Code, metrics and WAV hashes public. Original combined register WAV recovered privately; SHA-256 matches the notebook. Not rerun. |
| keyboard-v83 | [v0.83](../experiments/bandoneon/v83/README.md) | Articulated register checks with documented weak activation. | Code and metrics public; separate audio. Not rerun. |
| pressure-v84 | [v0.84](../experiments/bandoneon/v84/README.md) | Pressure-dependent feedback liked; regular detuning/co-vibration disfavored. | Code/diagnostics public, original clip(s) and WAVs separate. Not rerun. |
| musical-F | [v1.31](../experiments/bandoneon/v131/README.md), [v1.32](../experiments/bandoneon/v132/README.md) | F preferred in historical musical B/E/F comparison; not uniformly mechanically better. | [F dry](../docs/listening/audio/v131/F-dry.mp3) / [F room](../docs/listening/audio/v131/F-room.mp3) (lossy listening copies); original stereo comparison WAV located privately; full physical reproduction requires v125/v126/v129 archives and private input. Not rerun. |
| d2-A | [v1.39](../experiments/bandoneon/v139/README.md) | Lumped D2 acoustic model, founder B. Closest of recent three only. | Public checksum-pinned v146 reconstruction case. |
| d2-B | [v1.43](../experiments/bandoneon/v143/README.md) | Distributed uniform 160 mm air path; oversteered attack and sustain, not preferred. | Same public case. |
| d2-C | [v1.45](../experiments/bandoneon/v145/README.md) | Hypothetical 40+80 mm two-section path; not a perceptual improvement. | Same public case. |

Here A/B/C refer to the **listening labels** in v1.46, all using D2 founder B. They are different from original D2 founder names and from letters in the musical F comparison. v1.46 reconstructed 2.2 s, 192 kHz, 650→350 Pa; its audit compares uncalibrated pressure proxies, not audio rendered through a measured room.

## Matched recovery

1. Recover original raw synthetic WAVs/stems and input trajectories from private archives; verify available checksums. Avoid using lossy MP3 for quantitative analysis.
2. For each older physical model, construct the same public synthetic isolated D2 protocol at the same pressure commands, duration, nominal pitch, hand and aperture trajectory **where the model supports these**. Record any missing capability rather than silently inventing geometry or altering the performance. Match numerical resolution after checking convergence, and use identical listening observation and common gain where applicable. Keep an unmodified native-source rendition too: different observation laws are a potentially important explanation of timbre.
3. Recover musical references on their own identical excerpts and compare later models with equivalent polyphony/bellows support; do not compare a solo note directly with a polyphonic phrase.
4. Produce blind random-order comparisons with real instrument references privately retained. Separate fixed-gain dynamics and level-matched timbre blocks. Store ratings for attack, sustain, release, dynamics and naturalness separately, plus listener confidence and repeatability.
5. Establish a frozen multi-note calibration and held-out measurement protocol before choosing a new acoustic reference. Keep original results and record replacements as new entries, never overwrite.

The initial public reproduction is deliberately limited to v1.46 and passed all six metric rows on the tested runtime. v0.81 original combined WAV was checksum-verified; the v1.31 stereo comparison was retrieved (not independently checksum-verified). Both remain private. Matched reruns of earlier candidate solvers and new recorded holdouts remain open. No recording paths, waveforms or score excerpts are published by this registry.
