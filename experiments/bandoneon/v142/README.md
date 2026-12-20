# v1.42 — integrated local reed-face pressure

## Question

v1.41 found that a geometry-based open-flow inertance reduces the D2 pitch error but also strongly reduces high-frequency output when the old empirical force is held fixed. This experiment asks whether a spatial pressure distribution derived from the same kind of upstream potential flow can restore a more realistic excitation phase. No acoustic filter, new resonator, parameter fit, or tuning correction is introduced.

Source: D. Ricot, R. Caussé, N. Misdariis, *Aerodynamic excitation and sound production of blown-closed free reeds without acoustic coupling: The example of the accordion reed*, JASA 117 (2005) 2279–2290, [DOI 10.1121/1.1852546](https://doi.org/10.1121/1.1852546), [full paper](https://acoustique.ec-lyon.fr/publi/ricot_jasa05.pdf). In their simplified 2D model the upstream face pressure (Eq. 6) contains a quadratic velocity contribution, a derivative-of-velocity contribution, and a derivative-of-per-width-flux contribution. Integrating over the face yields their Eq. 8. This is a reduced model of a blown-closed accordion reed; neither the geometry nor the full excitation condition has been validated for our two-reed bandoneon chamber.

## Integrated face model

In our screen the inherited local effective aperture is g, per-cell effective slit width W=width/2, per-width flux q2D=q/W, U=q2D/g. For each of the two lateral half-faces take a=w/2 and patch area a*dx. This approximates the tip cell and half-face mapping: the independent 2D edge flows are not a complete 3D solution, and neighboring edge flows can interact.

Let r=g/a and y=s/a, with s the distance from the edge over the face. Define

    l(y) = ln(y/(r+y))/pi
    A1 = integral_0^1 l(y)^2 dy
    A2 = integral_0^1 (r+y)*l(y) dy
    A3 = [ln(2/r)-1]/pi
    Psteady = rho/2 * U*abs(U) * (1-A1)
    Pface = Psteady - rho*a*A2*U_dot + rho*A3*q2D_dot

The paper assumes forward flow and a free jet pressure reference; signed U*abs(U) extends that formula heuristically through local reversal (not a derivation of the reverse-flow field). The derivative terms are evaluated at the same accepted midpoint using q_dot=(q_mid-q_old)/(dt/2), g_dot from the analytical derivative of the v1.34 clearance function and the local modal velocity, and U_dot=(q2D_dot-U*g_dot)/g. We do not assume empirical contraction Cd in the pressure-potential velocity itself; Cd is still used in the unchanged loss equation and source proxy.

A1 and A2 are integrated numerically on y=u^4 to resolve the integrable logarithmic edge singularity. Fast linear interpolation on a logarithmic ratio table is used for 1e-5≤r<100 (direct integration outside). A3 is elementary. Verification covers 257 log-spaced ratios 0.001–10 and also checks A2 against an independent closed form:

    A2 = [-r/2 + r²/2*ln(r) - (1+r)²/2*ln(1+r)]/pi

Maximum absolute interpolation errors versus 8192-subinterval integration: A1 1.59e-6, A2 1.28e-4; maximum relative errors 7.33e-6 and 1.24e-5. A3 is exact to arithmetic precision. All six short simulations converge, and the legacy branch reproduces all six original waveform arrays exactly.

## Pressure-reference variants

The existing chamber load -area*dp is kept in the solver algebra so pressure-volume coupling does not change accidentally. Each replacement explicitly contributes the difference -patch*(P_trial-dp) to the modal force, with the inherited half-face torsion projection; it does NOT add the entire face pressure on top of that bulk load. The previous empirical jet force is removed in the trial branches.

- **steady:** P_trial=Psteady (omit both derivative terms as a control).
- **full:** P_trial=Pface (replace the entire uniform chamber and empirical force by the potential-flow face pressure).
- **relative:** P_trial=dp+Pface-Pfar, where Pfar=rho/2*U*abs(U)+I_access*q_dot. This uses the predicted pressure far upstream in the regularized v1.41 slit approximation, and only its difference from the face pressure is added to the actual chamber pressure. This convention is a hypothesis; it does not establish a matched 3D upstream field, especially with legacy inertia.
- **legacy:** original uniform chamber force plus original empirical jet force.

Each of the three trial face laws is tested with both fixed-path `legacy` inertia and v1.41 `hybrid` inertia. The port/chamber system, losses, gap smoothing, mechanics, radiating source summation, and pressure history are unchanged. The reciprocal fluid work from this new force distribution is not derived; the energy audit records its pressure correction work as the existing `jetForceWork` field, rather than claiming physical conservation. This is an isolated force-law test. Adding an artificial scale to recover nominal tuning would undermine the comparison and is not done.

## Results at 192 kHz

Founder B, reservoir pressure 650→350 Pa, two windows at 0.50–0.75 s and 1.65–1.90 s. The v1.39 control is the saved matched B 192k run. The same source proxy and frequency estimator are used throughout.

| Face law / inertia | Early pitch error | Late pitch error | Late octave mismatch | Early 4–8 kHz band | Late 4–8 kHz band | Pressure correction work |
|---|---:|---:|---:|---:|---:|---:|
| v1.39 reference | -5.11 c | +21.50 c | +0.547 Hz | -64.57 dB | -68.81 dB | +3.290 mJ |
| steady / fixed path | +46.02 c | +53.50 c | +0.217 Hz | -62.44 dB | -68.54 dB | +7.952 mJ |
| full / fixed path | +44.20 c | +53.03 c | +0.596 Hz | -60.21 dB | -70.10 dB | +7.978 mJ |
| relative / fixed path | -46.41 c | -5.78 c | +0.962 Hz | -80.26 dB | -93.56 dB | +0.033 mJ |
| steady / hybrid | -8.37 c | +22.33 c | +3.838 Hz | -84.72 dB | -108.68 dB | -0.036 mJ |
| full / hybrid | -10.19 c | +22.66 c | +2.702 Hz | -211.76 dB | -220.37 dB | -0.047 mJ |
| relative / hybrid | -25.45 c | +9.76 c | +0.228 Hz | -80.90 dB | -90.73 dB | +0.166 mJ |

'c' denotes cents relative to D2 73.416 Hz, octave mismatch upper mechanical peak minus twice lower. The measured pressure-proxy band is integrated squared modeled pressure relative to one squared model unit, not calibrated dB SPL, and is meaningful as a magnitude comparison even when pitch differs (not a matched-pitch timbre test).

No variant meets all criteria. Full and steady fixed-path models have somewhat more early high-frequency proxy output but substantial sharp pitch across the note, and the late band does not materially improve. Their heuristic 50% lower-reed RMS onset is ~0.38 s compared to 0.185 s for the v1.39 control, so the apparent brighter part of the note does not indicate better attack. Relative variants improve late pitch, but high band falls ~22–25 dB relative to v1.39. The full/hybrid case still has measurable reed oscillation (late lower/upper RMS 0.204/0.161 mm), but output above 4 kHz is at a very low numerical/spectral floor; do not treat the exact floor as physical sound or call the case completely silent. The weak excitation is accompanied by reduced pressure-correction work. This work term is not the total aerodynamic work.

The legacy harmonic estimator searches close to nominal D2; when mechanical frequency or octave alignment fails, raw harmonic estimates are retained for numerical provenance but not interpreted as pitch-aligned harmonics. The displacement-envelope onset is not a calibrated audible attack and can register initial deflection. Local reverse samples are recorded for every run: roughly 4–7% of cell-time samples in the main trials, so the unvalidated signed extension is not entirely negligible.

## Numerical refinement and limits

17 full runs completed: six combinations at 96 and 192 kHz, one exact legacy regression at 96 kHz, and four selected combinations at 384 kHz. Between 192 and 384 kHz, the early/late dominant lower mechanical peak differs by at most 0.027 cents for all four refined variants, and the 4–8 kHz band difference is at most 0.052 dB for the non-floor cases. The full/hybrid case remains near the numerical/spectral floor, with its late band changing about 0.30 dB. The max scaled accepted equation residual over all full runs is 1.07e-11, max fixed-point iteration count 7, and max whole-run energy-accounting residual 3.20e-12 J. No fallback or omitted failed run. These checks support the negative result as a property of the specified equations, not correctness of the physical assumptions.

Only D2 founder B 650→350 Pa is screened; the other geometry, other notes, and pressure histories remain untested. The signed-flow extension, independent mirrored half-faces, effective gap, and inconsistent pressure reference versus contracted dissipative flow are all open uncertainties. No listening validation.

## Decision

Reject these pressure substitutions as replacements for the v1.39 research baseline. They demonstrate that the arbitrary separation between bulk chamber force, simplified local pressure and jet-loss law materially affects the excitation. A flat-face 2D potential flow stitched to the inherited slit's geometry, Cd, pressure and downstream losses is not a closed physically derived bandoneon model.

Next direction: distinguish deficiencies of the reed/jet motion from acoustic propagation/radiation. Revisit the source decomposition and physically constrained housing/cavity modes, avoiding fitted cascaded filters and double-counting the existing outlet branch. A genuinely distributed local flow solution (including moving-boundary continuity, pressure-reference and finite reed thickness) may be required to improve the force law. No new audio or changes to the musical F reference.

## Reproduce

    node verify.mjs
    node face_pressure.mjs legacy legacy B 96000 650 350
    node face_pressure.mjs steady legacy B 192000 650 350
    node face_pressure.mjs full legacy B 192000 650 350
    node face_pressure.mjs relative legacy B 192000 650 350
    node face_pressure.mjs steady hybrid B 192000 650 350
    node face_pressure.mjs full hybrid B 192000 650 350
    node face_pressure.mjs relative hybrid B 192000 650 350

Save individual runs with the names used in aggregate.mjs; node aggregate.mjs > results.json reproduces the combined output. All files use Node.js v24 and existing v1.34/v1.39–v1.41 research data and analysis helpers. No private recordings, audio, or musical samples are included.
