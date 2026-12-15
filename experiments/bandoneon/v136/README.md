# v1.36 — Existing chamber resonance and time integration audit

Keep F and v134 physical renders unchanged. The v134 edge kernel already contains the outlet chamber C=V/(rho*c^2), inertance I=rho*0.008/A and R=1e5 Pa s/m^3. For prescribed total volume flow u the isolated branch obeys C p'=u-q, I q'=p-Rq. Transfer q/u=1/(1+sRC+s^2 IC). In the full coupled system u also depends on reed motion and previous flow, and acoustic output is a coherent mixture of jet momentum derivative and outlet flow derivative. Do not cascade this transfer onto the existing mixed signal; that would double-count the outlet chamber. No new empirical filter.

B: V=18.345 cm^3, A=131.226 mm^2, f0=1632.35 Hz, Q=7.503; C: 14.619 cm^3, 128.530 mm^2, f0=1809.72 Hz, Q=8.493. These are existing effective founder parameters, not measured historical dimensions. At 1615.152 Hz, B continuous gain 17.489 dB, C 12.803 dB. The response is sensitive to port end correction: adding 0/.61/1.22 equivalent circular radii to the nominal 8 mm length shifts B f0 to 1632/1336/1158 Hz and C to 1810/1484/1288 Hz. Effective-length parameter may already incorporate such effects; not a recommendation to add them.

Backward Euler evaluates the continuous transfer at s=(1-exp(-i*w*dt))/dt. Test a prescribed sinusoidal input (10^-5 m^3/s amplitude), 0.6 s duration, project final 0.3 s onto drive frequency. Compare implicit midpoint, with input evaluated at the middle of the step.

| Physical rate | B BE dB | B midpoint dB | C BE dB | C midpoint dB |
|---|---:|---:|---:|---:|
| 48 kHz | 9.346 | 17.567 | 8.906 | 13.048 |
| 96 kHz | 12.493 | 17.510 | 10.887 | 12.865 |
| 192 kHz | 14.639 | 17.494 | 11.891 | 12.819 |
| 384 kHz | 15.949 | 17.490 | 12.366 | 12.808 |

Midpoint discrete energy identity E_new-E_old=dt*(p_mid*u_mid-R*q_mid^2), E=(C*p^2+I*q^2)/2. Max absolute residual across isolated tests <2e-22 J. This is not an energy audit of the full reed/airflow system. Midpoint time stepping can alter feedback phase and coupled stability; no production change without convergence and energy tests. Equivalent numerical calculations executed in chat; committed Node wrapper not separately executed there.

Independent literature: Friedrich Schetelich, Musicon Valley Report 2006, printed p.12, https://www.ifm-zwota.de/mvr06.pdf : reed chamber first modes start around 1.2 kHz in great octave and 3.3 kHz in one-line octave; surface roughness matters. Baltrusch et al. 2008 https://www.ifm-zwota.de/bandonio.pdf. Horniman M499a-1996 https://www.horniman.ac.uk/object/M499a-1996/ gives exterior 252 x 248 mm cross-section of a different Alfred Arnold instrument (79 buttons). Ideal rigid closed cavity half-wave for assumed internal span 180-240 mm gives 715-953 Hz, so 734 Hz is geometrically plausible but not a prediction of actual housing response. Internal dimensions, openings, loading, source position and mode shapes unknown. At fixed 734/1615 Hz nearest harmonic orders are D2 10/22, E2 9/20, F2 8/18, G2 7/16, A2 7/15. Test across independently recorded notes; not yet performed.

Next: controlled full coupled solver branch with outlet-only midpoint and consistent staggered input sampling, then upstream chamber/port midpoint (including quadratic loss) and reed/modal and local jet integration. Compare BE vs midpoint vs higher-rate BE at 96/192/384 kHz; record per-reed complex source spectra and outlet contribution, check energy, pitch, onset, stability, full harmonic shape and contrast. Revisit housing only after numerical error is controlled. No listening validation or audio in this increment.

Run: node experiments/bandoneon/v136/chamber_audit.mjs
