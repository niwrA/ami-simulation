# v1.38 — Frozen-geometry nonlinear gap-flow integration

Keep F and v137 unchanged. Extend the v137 JS diagnostic with local flow integration options only; all cases use the v137 outlet midpoint and v134 edge_narrow geometry. At each local substep, freeze I, R, K and pressure P in I dq/dt=P-Rq-Kq|q|. Existing backward Euler (BE), implicit midpoint (MID), and two-stage L-stable SDIRK2 (gamma=1-1/sqrt(2)) use the stable signed quadratic root. Other pressure, geometry, modal updates and lagged coupling remain identical; the entire coupled scheme is not second order. MID preserves the frozen-I local discrete balance d(Iq²/2)=dt*(P*qmid-R*qmid²-K*|qmid|³). Geometry changes introduce additional work terms not accounted for here. SDIRK residual is not measured; zero stored residual for BE/SDIRK means not evaluated.

13 new 2.2 s runs, 26 windows; v137 384k BE-jet result reused as a comparison. All finite, provisional mechanical pitch and octave and displacement gates passed, no full audio gate. Maximum measured midpoint local energy residual <2.1e-20 J per step. Maximum sampled dt*(R+2K|q|)/I <.38 across tests; no evidence of strongly stiff local jet substeps in these specific conditions. No acoustic output normalization changes or new filters.

| Founder / pressure / rate | H22 late BE | MID | SDIRK2 |
|---|---:|---:|---:|
| B 650–350 96k | -17.86 | -15.28 | -15.29 |
| B 650–350 192k | -17.93 | -18.24 | -18.24 |
| B 650–350 384k | -17.92 (v137) | -18.75 | not run |
| C 650–350 96k | -24.53 | -21.21 | -21.21 |
| B 800–200 96k | -18.60 | -18.23 | -18.24 |

At B 96k 650–350, midpoint late H17–24 median worsens -17.91 -> -19.15 dB despite stronger H22. At 192k that median changes -17.74 -> -17.66; at 384k -17.92 -> -18.24. At 96k alternate pressure, midpoint late pitch error improves 30.45 -> 23.86 cents but H17–24 declines -19.76 -> -21.13 dB. C 96k midpoint and SDIRK H22 agree within .004 dB, but H17–24 medians differ ~.63 dB: do not claim agreement for every metric. B late H22 with both higher-order methods at 96k is not a converged gain; rate dependence is worse than v137. Do not select on brighter low-rate render or replace production solver based on this screen. The current v137 apparently rate-stable H22 may involve cancellation of errors. Need finer coupled convergence, not isolated order alone.

Run: node experiments/bandoneon/v138/jet_screen.mjs B 96000 650 350
Optional method args be mid sdirk. Repeat B 192000 650 350; B 384000 650 350 mid; C 96000 650 350; B 96000 800 200. Exact JS simulation/analyze functions executed in chat against GitHub parameters; Node CLI wrapper not independently run. JSON outputs archived. No audio or new recorded reference data.

Next: introduce coherent pressure/flow/geometry time centering using a predictor-corrector or implicit midpoint fixed point, with convergence residual and fallback step subdivision, including modal midpoint and nonlinear inlet port. Retain the same force/clearance laws initially; diagnose moving-inertance work and port/plate energy before adding physics. Compare full harmonic vectors and absolute band levels, source phase, pressure/pitch and attack against higher-rate reference. Do not mistake an isolated energy identity for full energy conservation. E2 cross-note validation and housing modes remain pending.
