from pathlib import Path
import sys,csv
import numpy as np
ROOT=Path(__file__).parent
sys.path.insert(0,str(ROOT.parent/'v41'))
import probe
c=probe.c
src=(ROOT.parent/'v37/tuned_kernel.py').read_text()
src=src.replace('pu=0.; pd=0.;','work=np.zeros((2,5,len(p))); pu=0.; pd=0.;')
src=src.replace('v[r]=(v[r]+dt*','oldv=v[r]; oldx=x[r]; v[r]=(v[r]+dt*')
src=src.replace('x[r]+=dt*v[r];mom', '''x[r]+=dt*v[r]
            vm=.5*(oldv+v[r]); work[r,0,i]=dt*force*vm; work[r,1,i]=-dt*area[r]*pressure*vm; work[r,2,i]=-dt*c[r]*v[r]*vm
            work[r,3,i]=.5*M[r]*(v[r]**2-oldv**2)+.5*k[r]*(x[r]**2-oldx**2)
            work[r,4,i]=work[r,3,i]-work[r,0,i]-work[r,1,i]-work[r,2,i]
            mom''')
src=src.replace('return mom,xx,out,dp,flows','return mom,xx,out,dp,flows,work')
exec(src)
if __name__=='__main__':
 rows=[]
 for n in [69,81,84,88,95]:
  for fs in [96000,384000]:
   f=440*2**((n-69)/12); t=np.arange(int(.86*fs))/fs;u=c.a.valve(t,[(.03,.13),(.36,.86)]);p=np.full_like(t,500.);L,W,H,P,M=c.a.music.uniform(f,.00022)
   mom,x,qo,dp,flows,work=solve_with_strategy(p,u,fs,f,L,W,H,P,M,120e-6,10e-6,100e-6,np.full(2,.00025),np.zeros(2),np.zeros(2),c.a.no_extra_loss,np.ones(2),np.ones(2))
   for r in range(2):
    for a,b in [(.40,.45),(.62,.83)]:
     sl=slice(int(a*fs),int(b*fs)); w=work[r,:,sl].sum(axis=1); rows.append([n,fs,r,a,b,np.std(x[r,sl]),*w,*(w[:2]/max(abs(w[2]),1e-300))]);
   print(n,fs,rows[-2:],flush=True)
 with open(ROOT/'energy.csv','w') as f:w=csv.writer(f);w.writerow(['midi','fs','reed','start','end','displacement_sd_m','jet_J','pressure_J','mechanical_damping_J','energy_change_J','discrete_residual_J','jet_over_loss','pressure_over_loss']);w.writerows(rows)
