"""Dry structural eigenmodes; no aerodynamic excitation or acoustic synthesis.
SI units. Torsion: Saint-Venant rectangle, no warping restraint, illustrative tip inertia.
"""
from pathlib import Path
import sys,csv
import numpy as np
from scipy.linalg import eigh
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
import bandoneon_v19b as bass
import bandoneon_v19_music as treble
E=200e9; RHO=7800.; NU=.30; G=E/(2*(1+NU))

def modes(L,w,hfun,mt,ne,tip_inertia):
    le=L/ne; K=np.zeros((2*ne+2,2*ne+2)); M=K.copy()
    T=np.zeros((ne+1,ne+1)); Jm=T.copy()
    ke=np.array([[12,6*le,-12,6*le],[6*le,4*le**2,-6*le,2*le**2],[-12,-6*le,12,-6*le],[6*le,2*le**2,-6*le,4*le**2]])
    me=np.array([[156,22*le,54,-13*le],[22*le,4*le**2,13*le,-3*le**2],[54,13*le,156,-22*le],[-13*le,-3*le**2,-22*le,4*le**2]])
    for i in range(ne):
        h=hfun((i+.5)/ne); sl=slice(2*i,2*i+4); st=slice(i,i+2)
        K[sl,sl]+=E*w*h**3/(12*le**3)*ke; M[sl,sl]+=RHO*w*h*le/420*me
        j=w*h**3*(1/3-.21*h/w*(1-h**4/(12*w**4)))
        polar=w*h*(w*w+h*h)/12
        T[st,st]+=G*j/le*np.array([[1.,-1.],[-1.,1.]])
        Jm[st,st]+=RHO*polar*le/6*np.array([[2.,1.],[1.,2.]])
    M[-2,-2]+=mt; Jm[-1,-1]+=tip_inertia
    K=K[2:,2:]; M=M[2:,2:]; T=T[1:,1:]; Jm=Jm[1:,1:]
    a,v=eigh(K,M,subset_by_index=[0,2]); t,z=eigh(T,Jm,subset_by_index=[0,1]);
    # tip-normalized modal shapes; torsion coordinate is tip-edge displacement
    v=v/v[-2,:]; z=z/z[-1,:];
    bv=np.vstack((np.zeros((2,3)),v)); tz=np.vstack((np.zeros((1,2)),z))
    s=(np.arange(1000)+.5)/1000; i=np.minimum((s*ne).astype(int),ne-1); u=s*ne-i
    phi=(1-3*u*u+2*u**3)[:,None]*bv[2*i]+(le*(u-2*u*u+u**3))[:,None]*bv[2*i+1]+(3*u*u-2*u**3)[:,None]*bv[2*i+2]+(le*(-u*u+u**3))[:,None]*bv[2*i+3]
    theta=(1-u[:,None])*tz[i]+u[:,None]*tz[i+1]
    # Generalized loads per Pa: uniform normal pressure for bending;
    # pressure right half +0.5 Pa, left half -0.5 Pa for torsion (1 Pa difference).
    F=w*L*phi.mean(axis=0); Ft=w*L/4*theta.mean(axis=0)
    mb=np.einsum('ij,ij->j',v,M@v); mtor=np.einsum('ij,ij->j',z,Jm@z)*4/w**2
    return np.sqrt(a)/(2*np.pi),np.sqrt(t)/(2*np.pi),mb,mtor,F,Ft,bv,tz

def main(out):
    rows=[]; shapes=[]; conv=[]
    for hand,n in [('left',36),('left',48),('left',60),('right',60),('right',67),('right',74),('right',75),('right',79),('right',84),('right',90)]:
        f=440*2**((n-69)/12)
        if hand=='left': L,W,H,P,M,tip=bass.geometry(f,'profile'); hfun=bass.thickness
        else: L,W,H,P,M=treble.uniform(f,.00022); tip=np.zeros(2); hfun=lambda s:.00022
        for r in range(2):
            target=f*(r+1); mt=tip[r]; w=W[r]; length=L[r]; results=[]
            for ne in (24,48,96):
                b,t,mb,tm,F,Ft,bv,tz=modes(length,w,hfun,mt,ne,mt*w*w/12); results.append(np.r_[b,t]);
            delta=np.max(abs(results[-1]/results[-2]-1)); conv.append([hand,n,r,delta]);
            b0,t0,*_=modes(length,w,hfun,mt,96,0.)
            assert abs(b[0]/target-1)<.002
            for typ,ff,mm,force in [('B1',b[0],mb[0],F[0]),('B2',b[1],mb[1],F[1]),('B3',b[2],mb[2],F[2]),('T1',t[0],tm[0],Ft[0]),('T2',t[1],tm[1],Ft[1])]:
                rows.append(dict(hand=hand,midi=n,reed=r,nominal_Hz=target,mode=typ,frequency_Hz=ff,ratio_to_B1=ff/b[0],modal_mass_mg=mm*1e6,load_area_mm2=force*1e6,tip_compliance_um_per_Pa=force/(mm*(2*np.pi*ff)**2)*1e6,tip_mass_mg=mt*1e6,T1_zero_tip_inertia_Hz=t0[0]))
            for i,s in enumerate(np.linspace(0,1,97)):
                shapes.append([hand,n,r,s,*bv[2*i],*tz[i]])
    def save(name,head,rows):
        with open(out/name,'w') as f: w=csv.writer(f);w.writerow(head);w.writerows(rows)
    with open(out/'modes.csv','w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    save('convergence.csv',['hand','midi','reed','max_relative_change_48_to_96'],conv)
    save('shapes.csv',['hand','midi','reed','s','B1','B2','B3','T1','T2'],shapes)
    print('max convergence delta',max(x[-1] for x in conv));print('rows',len(rows))
if __name__=='__main__':main(Path(sys.argv[1]))
