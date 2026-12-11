from pathlib import Path
p=Path(__file__).parent
s=(p/'moving_kernel.py').read_text().replace('momentum_fraction,reciprocal):','momentum_fraction,reciprocal,local_fraction,reference_gap):')
s=s.replace('inert=rho*path/A; resistance=', 'local_inert=local_fraction*rho*path/A; inert=local_inert+(1.-local_fraction)*rho*path/(width*.5*reference_gap); resistance=')
s=s.replace('dz=-.5*reciprocal*inert*q', 'dz=-.5*reciprocal*local_inert*q')
(p/'partition_kernel.py').write_text(s)
