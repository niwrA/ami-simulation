# v0.28: full-width prescribed-motion CFD

Continue the v0.27 half-width symmetric transverse geometry (4.5 mm full tongue width, 0.4 mm thickness, 100 um side clearance, 2.5 mm plate). Use the v0.26 pressure correction and 50 um grid, 147 Hz, 500 Pa, 0.25 mm amplitude, 0.0125 us penalization. The saved v0.27 startup state provides the first 0.5 ms; thereafter v0.28 supports mid-cycle checkpoints. Both force and flow are doubled to report the mirrored full section. All work is per metre of longitudinal span, not whole-reed work.

Corrected work for cycles 1-3: 8.4336355, 11.1341624, 11.1481566 uJ/m. Last two differ by 0.126%; cycle 3 is about 3.03 times the two-edge v0.26 value, 3.683413 uJ/m. Full-section mean flow 0.00563066 m^2/s, AC RMS 0.00261243 m^2/s, mean slip 0.01364088 m/s. Startup force increase does not imply a proportional increase in work. This is repeatability at one discretization, not grid convergence. Central loading cannot be isolated by merely subtracting force results, because the whole flow solution changes.

No new audio. Do not extrapolate the full-width work to other amplitudes or use it as a calibrated whole-reed force. Geometry excludes longitudinal flow, tip mass obstruction and nonzero resting elevation. Spatial and penalization convergence, other local amplitudes, actual longitudinal integration, and mechanical damping measurements remain necessary.

Run `python bandoneon_v28.py --seconds 12` repeatedly in the experiment directory, or use `--startup` only if the matching v27 startup state is present. Existing state files resume automatically. The archive includes the final state and cycle histories.
