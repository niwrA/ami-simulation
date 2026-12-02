from pathlib import Path
import sys,csv
import numpy as np
ROOT=Path(__file__).parent
sys.path.insert(0,str(ROOT.parent/'v41'))
import probe
c=probe.c
src=(ROOT.parent/'v37/tuned_kernel.py').read_text().replace('shape,tuning):','shape,tuning,center,amplitude,active):')
src=src.replace('pu=0.; pd=0.;','work=np.zeros((2,3,len(p))); pu=0.; pd=0.;')
src=src.replace('total=flow-np.dot(area,v)','''for r in range(2):
            x[r]=center[r]; v[r]=0.
            if r==active:
                x[r]+=amplitude*np.sin(2*np.pi*f[r]*i*dt); v[r]=amplitude*2*np.pi*f[r]*np.cos(2*np.pi*f[r]*i*dt)
        total=flow-np.dot(area,v)''')
a=src.index('            v[r]=(v[r]+dt*');b=src.index('\n        out[i]',a)
src=src[:a]+'''            work[r,0,i]=force*v[r]*dt;work[r,1,i]=-area[r]*pressure*v[r]*dt;work[r,2,i]=-c[r]*v[r]**2*dt
            mom[r,i]=momentum;xx[r,i]=x[r];flows[r,i]=fr;flow+=fr'''+src[b:]
src=src.replace('return mom,xx,out,dp,flows','return mom,xx,out,dp,flows,work');exec(src)
if __name__=='__main__':
 rows=[];fs=384000
 for n in [69,81,84,88,95]:
  f=440*2**((n-69)/12);L,W,H,P,M=c.a.music.uniform(f,.00022);base=(120e-6,10e-6,100e-6,np.full(2,.00025),np.zeros(2),np.zeros(2),c.a.no_extra_loss,np.ones(2),np.ones(2));p=np.full(int(.18*fs),500.);u=np.ones_like(p)
  _,x,*_=c.solve_with_strategy(p,u,fs,f,L,W,H,P,M,*base);center=x[:,-int(.03*fs):].mean(axis=1)
  for r in [0,1]:
   for amp in [1e-6,20e-6]:
    p=np.full(int(.12*fs),500.);u=np.ones_like(p);*_,work=solve_with_strategy(p,u,fs,f,L,W,H,P,M,*base,center,amp,r);period=fs/(f*(r+1));end=len(p);start=end-int(round(period*30));w=work[r,:,start:end].sum(axis=1);rows.append([n,r,f*(r+1),center[r],amp,*w,*(w[:2]/abs(w[2]))]);print(rows[-1],flush=True)
 with open(ROOT/'forced.csv','w') as f:w=csv.writer(f);w.writerow(['midi','reed','hz','center_m','amplitude_m','jet_J','pressure_J','damping_J','jet_over_loss','pressure_over_loss']);w.writerows(rows)
