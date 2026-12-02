"""Independent sectional quadrature, not 3-D CFD. SI except explicit units.
Run from an archive containing v46/section.py and its original dependencies.
"""
import sys,argparse,csv
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT.parent/'v46'),str(ROOT.parent)]
import section
section.ROOT=ROOT
F=3520.; RHO=7800.; E=200e9; B=.002; H=.00022; A=20e-6; OFFSET=75e-6; BETA=1.875104068711961
L=np.sqrt(BETA**2*H*np.sqrt(E/(12*RHO))/(2*np.pi*F))
def stations(n=3):
 x,w=np.polynomial.legendre.leggauss(n);s=(x+1)/2;w=w/2
 sig=(np.cosh(BETA)+np.cos(BETA))/(np.sinh(BETA)+np.sin(BETA));u=BETA*s
 phi=(np.cosh(u)-np.cos(u)-sig*(np.sinh(u)-np.sin(u)))/2
 return zip(s,w,phi)
def run(i,seconds,pressure=500):
 s,w,phi=list(stations())[i]
 section.run(F,25,100,2,.22,75*phi,20*phi,pressure,3,seconds)
def report():
 rows=[]
 for i,(s,w,phi) in enumerate(stations()):
  off=75*phi;amp=20*phi
  path=ROOT/f'f3520_dx25_g100_w2_t0.22_o{off:g}_a{amp:g}_p500.csv'
  data=list(csv.DictReader(path.open())) if path.exists() else []
  row=dict(station=i+1,span_fraction=s,quadrature_weight=w,mode=phi,offset_um=off,amplitude_um=amp,cycles=len(data),local_work_uJ_m=float(data[-1]['corrected_work_uJ_m']) if data else None,local_previous_uJ_m=float(data[-2]['corrected_work_uJ_m']) if len(data)>1 else None)
  if data:row['weighted_work_uJ']=row['local_work_uJ_m']*w*L
  else:row['weighted_work_uJ']=None
  rows.append(row)
 with (ROOT/'stations.csv').open('w') as f:
  cw=csv.DictWriter(f,fieldnames=rows[0]);cw.writeheader();cw.writerows(rows)
 if all(r['cycles']>=3 for r in rows):
  W=sum(r['weighted_work_uJ'] for r in rows);M=RHO*B*H*L*sum(r['quadrature_weight']*r['mode']**2 for r in rows);loss=1e6*np.pi*M*(2*np.pi*F*A)**2/100
  summary=dict(length_mm=L*1e3,modal_mass_mg=M*1e6,work_uJ=W,Q100_loss_uJ=loss,ratio=W/loss,conditional_Q_threshold=100*loss/W if W>0 else None)
  with (ROOT/'integral.csv').open('w') as f:
   cw=csv.DictWriter(f,fieldnames=summary);cw.writeheader();cw.writerow(summary)
  print(summary)
 else: print('Incomplete stations: no full-reed result')
 print(rows)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--station',type=int,choices=[0,1,2]);p.add_argument('--seconds',type=float,default=16);p.add_argument('--pressure',type=float,default=500);a=p.parse_args();run(a.station,a.seconds,a.pressure) if a.station is not None else report()
