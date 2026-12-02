"""Diagnostic strip integration, not a validated full-reed CFD closure.
Uses two symmetric copies of the v26 edge strip; excludes central tongue
pressure, tip, longitudinal flow, nonzero resting elevation, and chamber coupling.
"""
from pathlib import Path
import numpy as np
import csv
from scipy.interpolate import PchipInterpolator
from bandoneon_v19b import geometry
ROOT=Path(__file__).parent

def main():
 d=np.genfromtxt(ROOT/'bandoneon_v26_summary.csv',delimiter=',',names=True)
 a=np.r_[0,d['amplitude_mm']]; w=np.r_[0,d['local_work_uJ_per_m']]
 # Two interpolation assumptions below the first nonzero datum.
 def work(x,method):
  if method=='pchip':
   y=PchipInterpolator(a,w)(x)
  else:y=np.interp(x,a,w)
  return np.where(x<a[1],w[1]*(x/a[1])**2,y)
 L,B,H,phi,M,tip=geometry(146.832,'profile',n=128)
 rows=[]
 for A in [.05,.1,.25,.5,.75,1.]:
  loss=np.pi*M[0]*(2*np.pi*146.832)**2*(A*1e-3)**2/100*1e6
  for method in ['pchip','linear']:
   local=work(A*phi[0],method)
   edge=2*L[0]*np.mean(local)
   rows.append([A,method,L[0]*1e3,B[0]*1e3,M[0]*1e6,edge,loss,edge/loss,loss/edge])
 with open(ROOT/'bandoneon_v27_modal.csv','w') as f:
  c=csv.writer(f);c.writerow(['tip_amplitude_mm','interpolation','length_mm','width_mm','modal_mass_mg','two_edge_work_uJ','mechanical_loss_uJ','work_loss_ratio','required_work_multiplier']);c.writerows(rows)
 print(*rows,sep='\n')
if __name__=='__main__':main()
