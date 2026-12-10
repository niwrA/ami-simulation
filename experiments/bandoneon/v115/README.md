# v1.15: pressure feedback, reed activation, and competition

Continuation of v1.14 using its unchanged frozen D2 parameter arrays (B/C), geometry and fixed acoustic gain. 111 completed render entries (including repeated controls), each with 11 diagnostic windows, 1221 rows across nine suites. No new genome, measured pressure, recording fit, or validated production replacement. All simulation arrays were finite. The inherited gate is a limited pitch/overall amplitude/displacement diagnostic, and can pass when one reed is nearly inactive. Some forte windows fail the old gate. No full energy audit.

## Findings
* C at 96 kHz: full replay late -50.389 dBFS, 30 Hz lowpass -44.178. At 192 kHz: -50.364, -44.148. Both rates: selected time ablations (attack, ramp, late; 20 ms raised-cosine transitions) reproduce the louder state. All six intervals at 96 kHz, tested both only and omit, return to that state. Removing fluctuations only after 1.35 s leads to gradual transition, not immediate switch. Constant late pressures 199.55 and 200 Pa reproduce the louder state at both rates; direct 199.55 Pa stays relatively quiet. Late pressure shifts of .5, 1, 3, 6 ms at 96 kHz produce -49.700, -49.378, -44.129, -44.253 dBFS respectively. These open-loop interventions change the subsequent relation between the pressure and the reed motion; no exact causal phase at the reed is inferred.
* Lowpass cutoff sweep 30, 60, 100, 150, 300, 600, 1200 Hz at 96 kHz; louder through 150 Hz, quieter from 300 Hz upward. 150/300/600 repeated at 192 kHz. Filtering is acausal and affects the entire history. These are cutoff values, not a localized causal frequency band. Single tested difference-of-lowpass bands did not preserve the quiet state; residual scaling at 0.125, .25, .5, .75, 1.5 also did not. Late source pressure peak near 150 Hz in the coupled case.
* Closed feedback with volume 2.5, 4, 4.5, 5, 5.5, 6 L and time constant equal to the numeric volume in ms gives a quiet late state for C at 96 kHz; 2.5, 4.5, 5, 5.5 repeated at 192 kHz. At 10 L, 10 ms a different intermediate, time-dependent response appears. Changing both parameters preserves static actuator resistance tau/Cb, not dynamic impedance. No physical values inferred for a real instrument.
* The quiet state's fundamental reed is nearly inactive. C at 192 kHz, 4.0-4.2 s, coupled: lower 6.919 um RMS, upper 455.830 um; lowpass 30 Hz replay: lower 1390.615 um, upper 500.944 um. F0/octave acoustic peak ratio -50.28 vs +2.30 dB. B reproduces suppression: 8.893/475.610 um vs 1356.638/518.771 um. Direct 199.55 Pa: C 63.852/473.252 um, B 25.373/491.355 um. Second bending and torsion oscillatory displacement are also recorded, but the main change is first bending of the lower reed. Oscillatory mechanical energy proxy subtracts mean modal displacement and uses finite-difference velocity; not exact stored energy or power balance.
* Reed isolation: diagnostic kernel removes both flow and moving surface of one reed while retaining all other geometry and chamber parameters. Both-enabled path bitwise equal to unchanged kernel over 0.25 s at both rates. At 192 kHz with the same full pressure replay, lower reed RMS rises from 6.919 um (both) to 1336.527 um (lower only). With constant 199.55 Pa direct excitation, lower only 1350.196 um vs both 63.852 um. This indicates dependence on the octave reed in the shared-chamber model. However, with live feedback, lower-only late RMS falls to 4.183 um, audio -92.441 dBFS, mean reservoir pressure 211.652 Pa (different from both-enabled case). 96 kHz confirms. Suppression can also occur without a competing reed; this is not proof of an exclusively octave-competition mechanism or a real instrument defect. Need pressure-matched feedback and separate chamber/impedance studies. Single-reed pitch gate not applicable.
* activation_audit.py adds exploratory normalized per-reed RMS, min/max ratio, acoustic fundamental/octave peak ratio. Example thresholds: 0.001 RMS/length each, ratio >=0.1, F0/2F0 >=-20 dB. These flag coupled B/C but are NOT calibrated acceptance criteria; C direct barely passes. A measured pressure-dependent reference target is needed before using as fitness. Harmonic peaks do not directly separate the two physical reed contributions. No new listener preference evaluation required.

## Reproduction
Python NumPy/SciPy/Numba; Linux fork multiprocessing, four workers. All source and parameters are standalone (from v114). Set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. From this directory:
```
python ablate.py --suite time --out time96
python ablate.py --suite freq --out freq96
python ablate.py --fs 192000 --suite confirm --out time192
python ablate.py --suite robust --out robust96
python ablate.py --fs 192000 --suite freqconfirm --out confirm192
python ablate.py --fs 192000 --suite modal --out modalC192
python ablate.py --fs 192000 --founder B --suite modal --out modalB192
python isolate.py --out isolateC96
python isolate.py --fs 192000 --out isolateC192
python activation_audit.py modalC192
python activation_audit.py modalB192
python activation_audit.py isolateC96
python activation_audit.py isolateC192
```
Older time/freq/robust/confirm CSVs predate the added modal columns; rerunning current ablate.py adds them without changing its numerical kernel. All metrics and logs retained; complete modal/isolation WAVs included for activation audit, selected controls from other suites, full-rate pressure traces for C at both rates and B at 192 kHz (duplicate traces omitted). All audio 48 kHz float, same gain as v114. Comparison audio contains 1 s excerpts from 3.2-4.2 s, short fades and 0.35 s silence; C coupled, filtered replay, lower-only same replay, upper-only same replay. No gain matching. No GitHub writes this turn; previous authorization declined. Branch/main unchanged by this experiment. Prior v114 documentation included for source provenance.
