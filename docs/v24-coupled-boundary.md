# v0.24: coupled implicit Brinkman pressure correction

Ten startup benchmarks at 50 um, 147 Hz, 0.25 mm amplitude, 0 or 500 Pa, duration 0.25 ms. At 500 Pa the split scheme (eta=0.2 us) has late mean slip 0.846 m/s; coupled scheme (eta=0.0125 us) has 0.01549 m/s. The comparison varies both method and eta; at equal eta=0.05 us the slip changes from 0.661 to 0.06184 m/s. Max divergence below 1e-9 /s for these runs.

One zero-pressure startup cycle completed: reaction work -0.48684 uJ/m, approximate fictitious-momentum-corrected work -0.48677 uJ/m. The 500 Pa full-cycle attempt timed out. No periodic or spatial convergence, sharp-interface traction validation, or instrument solver change. The diffuse solid momentum correction lacks an independently verified transport term. Next: optimize the weighted pressure solve and verify force against a moving-wall benchmark.
