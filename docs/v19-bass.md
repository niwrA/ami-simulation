# v0.19: Bass geometry, voicing and realistic musical pressure

Research motivation: Baltrusch, Schetelich and Ziegenhals (2008), https://www.ifm-zwota.de/bandonio.pdf ; Ramos et al., https://doi.org/10.1162/COMJ_a_00636 ; Ramos and Rizza, https://www.scielo.cl/scielo.php?pid=S0718-71812025000200166&script=sci_arttext ; Smithsonian Folkways instrument notes, https://folkways-media.si.edu/docs/folkways/artwork/SFW40431.pdf ; Cottingham, https://doi.org/10.1121/1.4799611 . Literature motivated the range of 200, 500 and 800 Pa and exploration of pitch-dependent geometry, not exact numerical dimensions. No source-specific raw data used for fitting.

## Reproduction

Install requirements.txt, FFmpeg (optional for MP3s), and a separate MIT KEMAR normal-pinna SOFA file (set SOFA). In experiments/bandoneon, run bandoneon_v19.py, bandoneon_v19b.py, bandoneon_v19c.py, bandoneon_v19_music.py in that order. Each script can also run independently, given its imported modules and the retained v18 score CSV. The v19 geometry sweep reads solver source from v18/v16; v19b is a standalone beam and pneumatic solver; v19c replaces scalar resting elevation with per-reed elevation; v19_music uses v19c and the historical spatial renderer. Outputs appear beside scripts; reference result CSVs and three generated MP3s are in results/bandoneon. No third-party recordings or HRTFs are included. Each comparison group uses one common gain, but gains differ across groups.

## Results

27 uniform geometry tests: three pitches, three pressures, three widths/clearances. Increasing width from 3 to 4.5 mm generally reduced sustained acoustic output. Increasing nominal lateral clearance at the tip from 100 to 135 micrometres reduced output further, while often increasing the fraction of spectral energy below 1 kHz. At D2/800 Pa the wider configurations nearly lost oscillation.

36 profile/chamber/port tests: 48-element Euler-Bernoulli beam, varying ground thickness, point tip mass tuned to pitch if required by assumed 40 mm length cap. D2 modeled length fell from 74.64 to 40 mm, calculated tip mass 184.89 mg. Larger port and chamber did not fix the deepest reed activation problem.

48 voicing tests: four pitches, three pressures, four resting elevation rules. At D3/500 Pa, changing the elevation from fixed 0.25 mm to 1% of reed length changed lower reed displacement SD from 0.027 to 2.080 mm; octave-band/fundamental-band energy ratio from +75.85 to +1.33 dB; mean net reed flow from 0.367 to 0.588 L/s. The octave band also contains harmonics of the fundamental reed. At G2/800 Pa the 1% case still shows dominant octave activity; 2% is better at some higher pressures but often gives a weak attack/sustain at low pressure.

Re-rendered v18 score with three bass geometry/voicing variants and identical treble, room, source positions and gain across variants. Prescribed pressure 212-800 Pa. Whole-performance dry bass/treble RMS: -9.37, -9.18, -8.96 dB. Overall bass gains +0.19 and +0.41 dB. Bass peak grows but RMS does not improve materially. Ratio depends on score density; not an intrinsic bass/treble SPL measurement. The score is unchanged; pressure differs from original v18, so cross-version comparison is not controlled.

## Limitations

Exploratory profile, cap on reed length, point tip mass without rotary inertia/flow obstruction, assumed elevation scaling, chamber/port dimensions, and empirical jet coefficient. Uses only first bending mode in flow model; mechanical eigenfrequency in vacuum is targeted, not actual in-flow pitch. Excessive reed displacement remains. Spectral ratios are fixed frequency windows and may be influenced by detuning; separate displacement spectra are in v19c. No energy/convergence or calibrated SPL validation. Pressure is prescribed independently of simultaneous note airflow. Spatial model uses stationary sources and approximate near-field correction, not measured distance-dependent HRTFs or measured instrument directivity. No structural radiation. Next: aerodynamic work and energy budget, higher bending/torsion, measured bass-specific chamber/valve geometry and radiation transfer. Do not select a global voicing solely for loudness.
