"""Small-signal independent two-section plane-wave screen (zero mean flow).
Exact circular duct immittances from v144; no quadratic exit contribution at DC=0.
"""
import json
from pathlib import Path
import numpy as np
from scipy.special import ive
from scipy.signal import find_peaks
from scipy.linalg import solve_banded
P=Path(__file__).parent
D=json.loads((P.parent/'v134/d2_parameters.json').read_text())
rho,c,mu,alpha,gamma=1.2,343,1.81e-5,2.15e-5,1.4
cham,port=D['founders']['B'][-2:]
V=D['chamber']*cham;C=V/(rho*c*c);I=rho*.008/(D['port']*port);R=1e5
def z_y(f,A):
    s=2j*np.pi*f;a2=A/np.pi
    xv=s*a2/(mu/rho);xt=s*a2/alpha;v=np.sqrt(xv);t=np.sqrt(xt)
    Z=s*rho/A*ive(0,v)/ive(2,v)
    Y=s*A/(rho*c*c)*(1+(gamma-1)*2*ive(1,t)/(t*ive(0,t)))
    return Z,Y
def line(f,A,L):
    Z,Y=z_y(f,A);g=np.sqrt(Z*Y)*L;zc=np.sqrt(Z/Y)
    return np.array([[np.cosh(g),zc*np.sinh(g)],[np.sinh(g)/zc,np.cosh(g)]])
def responses(f,L,H,ratio,ports,n1,n2,junction):
    A=V/L;B=A*ratio;s=2j*np.pi*f
    Z1,Y1=z_y(f,A);Z2,Y2=z_y(f,B)
    d1=L/n1;d2=H/n2 if n2 else 0
    zpers=np.r_[np.full(n1,Z1*d1),np.full(n2,Z2*d2)]
    ysh=np.r_[np.full(n1,Y1*d1),np.full(n2,Y2*d2)]
    zexit=(R+s*I)/ports
    z=np.r_[(zpers[:-1]+zpers[1:])/2,zexit];
    if junction:z[n1-1]+=R+s*I
    y=1/z;N=len(y);ab=np.zeros((3,N),complex)
    ab[1]=ysh+y;ab[1,1:]+=y[:-1];ab[0,1:]=-y[:-1];ab[2,:-1]=-y[:-1]
    src=np.zeros(N,complex);src[0]=1;p=solve_banded((1,1),ab,src)
    T=line(f,A,L)@np.array([[1,(R+s*I) if junction else 0],[0,1]])@line(f,B,H)
    return p[-1]*y[-1],p[0],1/(T[1,0]*zexit+T[1,1])
def db(a):return 20*np.log10(abs(a))
f=np.arange(2.,8000.1,2.); rows=[]
geometries=[
(.04,0,1,1,False),(.04,.08,2,4,False),(.04,.08,4,4,False),(.04,.08,8,4,False),(.04,.08,4,1,False),(.04,.08,4,2,False),(.04,.16,4,4,False),(.04,.16,2,4,False),
(.08,.08,4,2,False),(.08,.08,4,4,False),(.12,.08,4,2,False),(.12,.08,4,4,False),(.12,.08,8,4,False),(.16,.08,4,4,False),(.12,.16,4,4,False),
(.04,.08,4,4,True),(.04,.08,4,8,True),(.04,.08,2,4,True),(.08,.08,4,4,True),(.04,.16,4,4,True)]
for L,H,ratio,ports,junction in geometries:
  for mesh in (1,2,4):
    n1=round(L/.004)*mesh;n2=round(H/.004)*mesh
    res=np.array([responses(ff,L,H,ratio,ports,n1,n2,junction) for ff in f])
    cut=1.84118*c/(2*np.pi*np.sqrt(V/L*ratio/np.pi));valid=f<min(cut,8000)
    peaks=find_peaks(db(res[:,0]))[0]
    row={'L':L,'H':H,'ratio':ratio,'ports':ports,'junctionNeck':junction,'n1':n1,'n2':n2,'housingCutoffHz':float(cut),'minimumRealInputImpedance':float(min(res[:,1].real)),
     'peaks':[[float(f[i]),float(db(res[i,0]))] for i in peaks if valid[i]],
     'continuumGainRmsDbBelowCutoff':float(np.sqrt(np.mean((db(res[valid,0])-db(res[valid,2]))**2))),
     'h10TransferDb':float(db(responses(10*73.416,L,H,ratio,ports,n1,n2,junction)[0])),
     'h22TransferDb':float(db(responses(22*73.416,L,H,ratio,ports,n1,n2,junction)[0]))}
    assert row['minimumRealInputImpedance']>0
    rows.append(row)
    if mesh==2:print(L,H,ratio,ports,junction,'peaks',row['peaks'],'error',row['continuumGainRmsDbBelowCutoff'],flush=True)
(P/'network_results.json').write_text(json.dumps(rows,indent=2)+'\n')
