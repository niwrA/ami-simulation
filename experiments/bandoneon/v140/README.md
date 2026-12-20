# v1.40 — reciprocal variable-inertance surrogate: a negative physical result

## Objective

v1.39 exposed a persistent moving-inertance contribution in the accounting of the local jet kinetic energy. This experiment distinguishes mathematically reciprocal coupling from physically valid free-reed flow. It tests a **hypothesis**, not a new theoretically established jet law.

The most relevant literature is D. Ricot, R. Caussé and N. Misdariis, “Aerodynamic excitation and sound production of blown-closed free reeds without acoustic coupling: The example of the accordion reed,” JASA 117, 2279–2290 (2005), DOI [10.1121/1.1852546](https://doi.org/10.1121/1.1852546), [author-hosted full text](https://acoustique.ec-lyon.fr/publi/ricot_jasa05.pdf). Their two-dimensional unsteady potential-flow calculation yields a geometry-dependent inertance multiplying the time derivative of volume flux (Eq. 5), plus an aerodynamic pressure distribution (Eq. 8). Their analysis motivates testing the phase of upstream inertia and the reed pressure, not replacing the local law with a momentum derivative by fiat. It also distinguishes reciprocal flow from reed motion and the apparent mass entrained by the moving reed. Neither the particular bandoneon gap geometry nor our calibrated effective path is established by that accordion model.

## Three explicit hypotheses

Let x be the vector of reed mode displacements, z the local linear geometric coordinate, q the local volume flux, I(z)=rho*path/A(z), b=1/I, and phi=I*q the generalized fluid momentum. Suppose the air kinetic energy is represented by H_j=b(z)*phi²/2. If through-volume is a generalized coordinate in a lumped Lagrangian model, its conjugate momentum is phi and the associated mechanical force is -∇_x H_j at fixed phi. With the existing nonconservative pressure losses, the equations are:

    phi_dot = dp - R*q - K*q*abs(q)
    q = b*phi
    F_geom = -0.5*phi²*db/dz*dz/dx
           = +0.5*q²*dI/dx

These give a reciprocal exchange between stored fluid kinetic energy and reed motion. They are NOT asserted to describe the actual open, moving fluid control volume: they omit spatial velocity gradients, inflow/outflow momentum transport and possible cross terms in the fluid kinetic energy. In particular, Ricot's aperture law uses I*q_dot rather than (I*q)_dot, so the two approaches are materially different.

Variants:

- `paired`: this canonical kinetic-energy surrogate plus the existing empirical jet force.
- `paired-no-empirical`: remove the empirical jet force, retaining pressure loading, reciprocal geometry force, modal damping and the inherited nonlinear drag.
- `paired-balanced-empirical`: retain the empirical jet force and introduce a purely algebraic reciprocal pressure term in the local flow equation. If the existing force is F_j=-a*q*abs(q), then P_j=-a*abs(q)*v_local exactly satisfies P_j*q=F_j*v_local. This is nonsingular at zero flow and closes the modeled energy exchange but is **not** a derivation of physical pressure losses. It is an intentionally diagnostic construction, not a proposal for release.

All variants retain the frozen v1.34 B geometry, pressure profile, loss coefficients, source summation, chamber system and coherent v1.39 coupling; no parameter fit or tuning correction. Geometry force uses the full derivative of local aperture geometry including signed torsion, while the inherited empirical force and drag retain the old half-torsion projection.

## Discrete energy identity

For old/new momentum and geometry endpoints (phi0,b0) and (phi1,b1), use:

    q_mid = ((b0+b1)/2) * ((phi0+phi1)/2)
    F_geom,z = -0.25*(phi0²+phi1²)*(b1-b0)/(z1-z0)
    H1-H0 = q_mid*(phi1-phi0) - F_geom,z*(z1-z0)

The identity follows from the difference-of-products identity and is exact to arithmetic precision. The secant of b(z) is used except at |z1-z0| ≤ 1e-11 m, where the analytic derivative avoids cancellation. The port/chamber midpoint and reed mechanical midpoint are solved in the same fixed-point iteration. Residuals are evaluated at the accepted state and the discrete energy audit independently accumulates all the terms. The geometry work is now internal and must not be added as an external source. The `paired` variant still counts nonreciprocal empirical jet work separately; `paired-no-empirical` and `paired-balanced-empirical` have no net empirical work source. Valve closure removal is unchanged and audited separately.

Independent verification: 10,000 deterministic algebraic endpoint/empirical exchange tests, maximum absolute discrete kinetic-energy identity residual 3.18e-22 J in the tested range; all three 0.15 s coupled smoke tests pass. See `verification.json` and `verify.mjs`.

## Main findings at 192 kHz

Same 2.2 s reservoir profile (650→350 Pa), same founder B, two analysis windows 0.50–0.75 s and 1.65–1.90 s. The lower reed remains active in all variants, so these are not silent simulations.

| Model | Early lower-reed pitch error | Late lower-reed pitch error | Late octave mismatch | Late 4–8 kHz band proxy | Lower/upper RMS displacement late |
|---|---:|---:|---:|---:|---:|
| v1.39 | -5.11 cents | +21.50 cents | +0.547 Hz | -68.81 dB | 1.567 / 0.650 mm |
| paired | +92.04 cents | +59.90 cents | +12.221 Hz | -78.59 dB | 1.443 / 0.477 mm |
| paired-no-empirical | +89.69 cents | +60.35 cents | +11.458 Hz | -78.78 dB | 1.384 / 0.455 mm |
| paired-balanced-empirical | +186.63 cents | +72.85 cents | +0.003 Hz | -81.33 dB | 1.150 / 0.190 mm |

Nominal lower reed D2 73.416 Hz, octave mismatch upper peak minus twice lower peak. These are dominant mechanical spectral peaks in the inherited fixed frequency search window, not necessarily a perceptual pitch. Upper peaks in the paired and paired-no-empirical early windows fall at the upper search boundary; exact early octave mismatch is not interpretable. Pitch is estimated from mode displacement. The acoustic harmonic estimator is retained unchanged for provenance and **not interpreted** for detuned or octave-unlocked variants: it searches only ±2.5% around nominal D2. JSON has an explicit quality flag for nominal harmonic comparison, plus boundary flags. The band-integrated 4–8 kHz pressure proxy does not require a valid harmonic alignment; it uses the inherited uncalibrated source scale and Hann window, not calibrated dB SPL. Absolute band proxy declines by ~9.8–12.5 dB in the late window, though the models no longer produce equivalent-pitch notes, so not a same-note timbre comparison.

The additional displacement diagnostic reports mean, AC RMS and peak-to-peak in both windows. The attack times are *heuristic lower-mode displacement envelope* thresholds (20 ms windows, 5 ms hop, three consecutive qualifying frames, first frame center). They may register startup deflection rather than audible onset and are not used to select a variant.

## Time-refinement checks

Nine new full runs (three variants at 96, 192, 384 kHz) and two v1.39 baseline repeats completed. From 192 to 384 kHz, the early/late lower-reed pitch errors change by less than 0.025 cents in each new variant. The late octave mismatch changes by at most 0.006 Hz, and the 4–8 kHz band proxy changes by at most 0.22 dB. All of these differences are much smaller than the changes from v1.39, confirming the rejection is not based on a coarse time step. No claim is made about transfer across notes or founder geometries: these trials are restricted to B, 650→350 Pa.

## Full-run energy audit at 192 kHz

| Model | Reservoir work | Geometry term | Jet force work on reed | Empirical reciprocal flow work | Whole-run identity residual |
|---|---:|---:|---:|---:|---:|
| v1.39 | 636.397 mJ | +11.103 mJ (unpaired) | +3.290 mJ | 0 | -4.61e-13 J |
| paired | 560.425 mJ | +1.602 mJ (internal reed work) | +0.474 mJ | 0 | -1.40e-12 J |
| paired-no-empirical | 576.551 mJ | +1.596 mJ (internal reed work) | 0 | 0 | -1.33e-12 J |
| paired-balanced-empirical | 435.675 mJ | +0.267 mJ (internal reed work) | -0.236 mJ | -0.236 mJ | -6.27e-13 J |

The geometry columns are conceptually different: legacy accounting of changing inferred jet energy versus actual modeled reciprocal reed work. They must not be interpreted as reductions of a measured physical energy loss. The near-zero residual verifies the discrete equations and bookkeeping only, not the physical hypothesis.

## Decision and next step

Reject all three variants as replacements for v1.39 or the musical reference. Making this lumped system energetically reciprocal does not establish that it represents an open jet; indeed the modified pressure and mechanical phase relationship produces strong tuning/locking errors and less high-frequency pressure-proxy energy. Preserve the negative result, avoid applying an artificial tuning offset, and leave the prior listening reference untouched.

For the next phase, derive a reduced open-flow model from spatial continuity and unsteady Bernoulli/potential flow. In the Ricot 2D idealization the dimensionless upstream inertance coefficient is approximately log(2L/e)/pi, where e is aperture and L an upstream reference distance. Converted to a per-cell volume flow under a slit-width approximation, the corresponding coefficient is rho*log(2L/e)/(pi*w_eff), rather than the inherited constant-path rho*path/(w_eff*e). A finite passage may additionally have an axial inertance depending on the actual overlap/length; the two effects must not be double counted. Compare geometry dependence and pressure phase, then derive the local pressure force from the same flow field. Boundary geometry, separation and moving-wall continuity require validation; the instrument's two reeds and cavity make the accordion results a useful starting point, not directly transferable.

## Reproduce

    node verify.mjs
    node baseline_diagnostics.mjs B 192000 650 350
    node reciprocal_inertance.mjs paired B 192000 650 350
    node reciprocal_inertance.mjs paired-no-empirical B 192000 650 350
    node reciprocal_inertance.mjs paired-balanced-empirical B 192000 650 350

All three variants run independently of one another. Only the local model formulation changes, not the v1.39 source. No recordings, external audio, retuned geometry or new listening files are included.
