from pathlib import Path
p=Path(__file__).parent
s=(p/'geometry_kernel.py').read_text()
s=s.replace('@njit\ndef run_geometry','@njit(cache=True)\ndef run_geometry').replace('bellows_volume,actuator_tau):','bellows_volume,actuator_tau,momentum_fraction,reciprocal):')
s=s.replace('q=np.zeros((2,n+1,2));','if split:raise ValueError("merged tip only")\n    old_inert=np.zeros((2,n+1,2)); q=np.zeros((2,n+1,2));')
s=s.replace('zz=q[r,j,side]+dt*pressure/inert;','''# Lagrangian variable-inertance correction: d(I*q)/dt = dp - losses.
                    # At frozen geometry use backward Euler for signed dissipative losses.
                    prior=q[r,j,side]
                    if old_inert[r,j,side]>0. and momentum_fraction!=0.:
                        prior*=1.+momentum_fraction*(old_inert[r,j,side]/inert-1.)
                    old_inert[r,j,side]=inert
                    zz=prior+dt*pressure/inert;''')
s=s.replace('localv=phi*v[r,0]', '''# dI/dz = -I/g * dg/dz, reciprocal generalized load from 1/2 I q^2.
                    # Staggered coupling: continuous identity, not discrete global conservation.
                    dz=0.
                    if sep>0. and reciprocal!=0.:
                        slope=1. if z>0. else -1.
                        dz=-.5*reciprocal*inert*q[r,j,side]**2/g*(sep/g)**(edge_power-1.)*slope
                    localv=phi*v[r,0]''')
s=s.replace('force[mode]+=P[r,mode,j]*(jf*(sign*load_center if mode==2 else 1.)+drag*(sign*.5 if mode==2 else 1.))','force[mode]+=P[r,mode,j]*(jf*(sign*load_center if mode==2 else 1.)+drag*(sign*.5 if mode==2 else 1.))\n                        if reciprocal!=0.:force[mode]+=P[r,mode,j]*dz*(sign if mode==2 else 1.)')
(p/'moving_kernel.py').write_text(s)
