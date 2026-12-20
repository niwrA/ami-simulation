"""Independent continuous-frequency check of finite-volume line versus exact circular-duct immittances."""
import json
from pathlib import Path
import numpy as np
from scipy.special import ive
from scipy.linalg import solve_banded
from scipy.signal import find_peaks
P=Path(__file__).parent
D=json.loads((P.parent/'v134/d2_parameters.json').read_text())
fit=json.loads((P/'pipe_fit.json').read_text())
rho,c,mu,alpha,gamma=1.2,343,1.81e-5,2.15e-5,1.4
cham,port=D['founders']['B'][-2:]
V=D['chamber']*cham; C=V/(rho*c*c); I=rho*.008/(D['port']*port); R=1e5
def rational(x,t):
    v=fit[t]
    return np.sum(np.array(v['weights'])*x/(x+np.array(v['rates'])))
def coeff(f,L,N,mode):
    s=2j*np.pi*f; A=V/L; dx=L/N; a2=A/np.pi
    zv=s*rho*dx/A; yt=s*C/N
    if mode=='v143':
        zv+=2*np.sqrt(np.pi*A)*dx/A**2*np.sqrt(rho*mu*2*np.pi*1000/2)
    else:
        xv=s*a2/(mu/rho); xt=s*a2/alpha
        vs=mu*dx/(A*a2); ts=C/N*(gamma-1)*alpha/a2
        if mode=='exact':
            zv=vs*xv*ive(0,np.sqrt(xv))/ive(2,np.sqrt(xv))
            yt+=ts*xt*2*ive(1,np.sqrt(xt))/(np.sqrt(xt)*ive(0,np.sqrt(xt)))
        else:
            zv+=vs*(8+rational(xv,'viscous'))
            yt+=ts*rational(xt,'thermal')
    return zv,yt
def response(f,L,N,mode):
    s=2j*np.pi*f; z,ysh=coeff(f,L,N,mode)
    z=np.r_[np.full(N-1,z),R+s*I]
    y=1/z; ab=np.zeros((3,N),complex)
    ab[1]=ysh+y;ab[1,1:]+=y[:-1];ab[0,1:]=-y[:-1];ab[2,:-1]=-y[:-1]
    src=np.zeros(N,complex);src[0]=1
    p=solve_banded((1,1),ab,src)
    return p[-1]*y[-1],p[0]
def db(a):return 20*np.log10(abs(a))
f=np.arange(2.,8000.1,2.); rows=[]
for L,N in ((.04,10),(.08,20),(.12,30),(.16,40),(.16,80)):
    row={'length':L,'cells':N,'modes':{}}
    traces={}
    for mode in ('v143','rational','exact'):
        z=np.array([response(ff,L,N,mode) for ff in f])
        traces[mode]=z
        peaks=find_peaks(db(z[:,0]))[0]
        row['modes'][mode]={'peaks':[[float(f[i]),float(db(z[i,0]))] for i in peaks],
           'minimumRealInputImpedance':float(min(z[:,1].real))}
    ref=traces['exact']; app=traces['rational']
    row['gainRmsErrorDb']=float(np.sqrt(np.mean((db(app[:,0])-db(ref[:,0]))**2)))
    row['gainMaximumErrorDb']=float(max(abs(db(app[:,0])-db(ref[:,0]))))
    row['lossAtHz']={str(ff):{mode:{'seriesRealPerCell':float(coeff(ff,L,N,mode)[0].real),'shuntRealPerCell':float(coeff(ff,L,N,mode)[1].real)} for mode in ('v143','rational','exact')} for ff in (73.416,734.16,1615.152,4000,8000)}
    assert all(v['minimumRealInputImpedance']>0 for v in row['modes'].values())
    rows.append(row)
    print(L,N,row['gainRmsErrorDb'],row['gainMaximumErrorDb'],row['modes']['v143']['peaks'][:3],row['modes']['rational']['peaks'][:3])
(P/'network_results.json').write_text(json.dumps(rows,indent=2)+'\n')
