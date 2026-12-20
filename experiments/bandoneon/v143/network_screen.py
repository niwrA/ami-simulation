"""Independent frequency-domain test of the v143 passive duct.
Uses the actual finite-volume topology and the continuum uniform-line limit.
Units SI; input is unit harmonic volume flow rather than a calibrated source.
"""
import json
from pathlib import Path
import numpy as np
from scipy.linalg import solve_banded
from scipy.signal import find_peaks
P=Path(__file__).parent
D=json.loads((P.parent/'v134/d2_parameters.json').read_text())
rho,c,mu=1.2,343,1.81e-5
cham,port=D['founders']['B'][-2:]
V=D['chamber']*cham; C=V/(rho*c*c); I=rho*.008/(D['port']*port); R=1e5
def response(f,L,N,loss,site=0):
    w=2*np.pi*f; A=V/L; dx=L/N
    wall=2*np.sqrt(np.pi*A)*L/A**2*np.sqrt(rho*mu*2*np.pi*1000/2) if loss else 0
    z=np.full(N,wall/N+1j*w*rho*dx/A); z[-1]=R+1j*w*I
    y=1/z; ab=np.zeros((3,N),complex)
    ab[1]=1j*w*C/N+y;ab[1,1:]+=y[:-1]
    ab[0,1:]=-y[:-1];ab[2,:-1]=-y[:-1]
    rhs=np.zeros(N,complex);rhs[site]=1
    p=solve_banded((1,1),ab,rhs)
    return p[-1]*y[-1],p[site]
def continuum(f,L,loss):
    w=2*np.pi*f; A=V/L
    wall=2*np.sqrt(np.pi*A)*L/A**2*np.sqrt(rho*mu*2*np.pi*1000/2) if loss else 0
    zs=wall+1j*w*rho*L/A; yp=1j*w*C
    g=np.sqrt(zs*yp); zc=zs/g
    return 1/(np.cosh(g)+(R+1j*w*I)/zc*np.sinh(g))
def db(z):return 20*np.log10(np.maximum(abs(z),1e-30))
f=np.arange(2.,8000.1,2.); baseline=1/(1+1j*2*np.pi*f*C*(R+1j*2*np.pi*f*I))
def peaks(z):
    ids=find_peaks(db(z))[0]
    return [{'Hz':float(f[i]),'gainDb':float(db(z[i]))} for i in ids]
def detail(L,N,loss,site=0):
    vals=np.array([response(x,L,N,loss,site) for x in f])
    z=vals[:,0]; cont=continuum(f,L,loss)
    hd={}
    for k in (10,22,32,48,64):
        ff=k*73.416; v,_=response(ff,L,N,loss,site); bv=1/(1+1j*2*np.pi*ff*C*(R+1j*2*np.pi*ff*I))
        hd[str(k)]={'Hz':ff,'gainDb':float(db(v)),'relativeLumpedDb':float(db(v/bv))}
    return {'L':L,'N':N,'loss':loss,'site':site,'areaMm2':V/L*1e6,
            'peaks':peaks(z),'harmonics':hd,'minimumRealInputImpedance':float(min(vals[:,1].real)),
            'continuumPeaks':peaks(cont) if site==0 else None,
            'continuumMagnitudeRmsDb':float(np.sqrt(np.mean((db(z)-db(cont))**2))) if site==0 else None}
rows=[detail(L,N,True) for L in (.04,.08,.16,.24) for N in (round(L/.004),round(L/.002),round(L/.001))]
rows.extend([detail(.08,20,False),detail(.16,40,True,20)])
control=np.array([response(x,.04,1,False)[0] for x in f])
out={'V':V,'C':C,'I':I,'R':R,'baselinePeaks':peaks(baseline),'oneCellMaxComplexError':float(max(abs(control-baseline))),'rows':rows}
assert out['oneCellMaxComplexError']<1e-10
assert all(r['minimumRealInputImpedance']>0 for r in rows)
(P/'network_results.json').write_text(json.dumps(out,indent=2)+'\n')
for r in rows:
    print(r['L'],r['N'],r['site'],r['loss'],[(p['Hz'],round(p['gainDb'],1)) for p in r['peaks']],round(r['harmonics']['10']['relativeLumpedDb'],1),round(r['harmonics']['22']['relativeLumpedDb'],1),r['continuumMagnitudeRmsDb'])
