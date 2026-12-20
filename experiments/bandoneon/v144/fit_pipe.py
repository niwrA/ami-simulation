"""Fit passive rational approximation of exact linear circular-duct viscothermal immittances.
Dimensionless x = s a² / diffusivity. Independent of musical recordings/notes.
"""
import numpy as np
from scipy.special import ive,jn_zeros
from scipy.optimize import nnls
from pathlib import Path
import json
p=Path(__file__).parent
def exact(x,typ):
 z=np.sqrt(x)
 if typ=='viscous':return x*(ive(0,z)/ive(2,z)-1)-8
 return x*2*ive(1,z)/(z*ive(0,z))
def fit(typ):
 f=np.geomspace(.01,2e7,1500); x=1j*f
 poles=np.r_[jn_zeros(2 if typ=='viscous' else 0,3)**2,np.geomspace(150,4e8,12)]
 poles=np.unique(np.sort(poles))
 a=x[:,None]/(x[:,None]+poles)
 y=exact(x,typ); w=1/np.maximum(np.abs(y),1e-10)
 aa=a*w[:,None]; b=y*w
 coeff,_=nnls(np.r_[aa.real,aa.imag],np.r_[b.real,b.imag],maxiter=5000)
 good=coeff>1e-8; poles=poles[good];coeff=coeff[good]
 f2=np.geomspace(.01,2e7,2531);x2=1j*f2
 ref=exact(x2,typ); app=x2[:,None]/(x2[:,None]+poles)@coeff
 err=np.abs(app-ref)/abs(ref)
 return {'rates':poles.tolist(),'weights':coeff.tolist(),'maxRelativeComplexError':float(max(err)),
 'rmsRelativeComplexError':float(np.sqrt(np.mean(err**2))),'dcSlope':float(sum(coeff/poles))}
r={t:fit(t) for t in ('viscous','thermal')}
for t,v in r.items():print(t,len(v['rates']),v['maxRelativeComplexError'],v['rmsRelativeComplexError'],v['dcSlope'])
(p/'pipe_fit.json').write_text(json.dumps(r,indent=2)+'\n')
