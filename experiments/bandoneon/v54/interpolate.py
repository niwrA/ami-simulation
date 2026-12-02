"""Transfer symmetry-reduced 50 um velocity/pressure to a 25 um mesh.
The first subsequent pressure projection corrects interpolation divergence.
"""
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from conservative import Conservative
ROOT=Path(__file__).parent
old=Conservative(50e-6,False,500,pressure='fft',extruded_span_cells=1)
new=Conservative(25e-6,False,500,pressure='fft',extruded_span_cells=1)
def coords(s,comp):
    z,y,x=s.coords
    if comp==0:z=z[0]-s.h/2+np.arange(len(z)+1)*s.h
    if comp==2:x=x[0]-s.h/2+np.arange(len(x)+1)*s.h
    return z,x
for strategy in ('limited','upwind'):
    with np.load(ROOT/f'{strategy}_state.npz') as f:
        out={}
        for k,comp in [('v0',0),('v2',2),('p',None)]:
            v=f[k][:,0,:];interp=RegularGridInterpolator(coords(old,comp),v,bounds_error=False,fill_value=None)
            z,x=coords(new,comp);Z,X=np.meshgrid(z,x,indexing='ij');a=interp(np.stack([Z,X],axis=-1))[:,None,:]
            out[k]=np.where(new.fluid if comp is None else new.masks[comp],a,0.)
        out['v1']=np.zeros_like(new.vel[1]);np.savez_compressed(ROOT/f'{strategy}_dx25_initial.npz',**out)
print('fluid cells',old.n,new.n)
