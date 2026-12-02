"""Frequency-domain Stokes second-problem benchmark for Brinkman reaction.
An infinite slab oscillates tangentially in otherwise quiescent fluid.
This tests force accounting in 1D, not the 2D translating reed geometry.
"""
import numpy as np
from scipy.linalg import solve_banded
from pathlib import Path
import csv
RHO=1.2;MU=1.81e-5;NU=MU/RHO;FREQ=147.;OMEGA=2*np.pi*FREQ;U=.00025*OMEGA
K=(1+1j)*np.sqrt(OMEGA/(2*NU));T=1/FREQ;EXACT=-2*MU*K*U
# The slab has two sides. Half-domain length 2.4 mm, thickness 0.4 mm.
# At the external walls, the analytic Stokes layer is negligible.
with open(Path(__file__).parent/'v25_stokes_benchmark.csv','w') as f:
 w=csv.writer(f);w.writerow(['dx_um','eta_us','exact_work_uJ_m2','uncorrected_work_uJ_m2','corrected_work_uJ_m2','complex_force_error_percent','work_error_percent'])
 for h in [50e-6,25e-6,12.5e-6,6.25e-6]:
  x=(np.arange(round(.0048/h))+.5)*h-.0024;mask=(abs(x)<.0002).astype(float);n=len(x)
  for eta in [0.05e-6,0.0125e-6]:
   ab=np.zeros((3,n),complex);ab[0,1:]=-NU/h**2;ab[2,:-1]=-NU/h**2;ab[1]=1j*OMEGA+2*NU/h**2+mask/eta;ab[1,[0,-1]]+=NU/h**2
   v=solve_banded((1,1),ab,mask*U/eta)
   reaction=-RHO*h*np.sum(mask*(U-v))/eta
   corrected=reaction+1j*OMEGA*RHO*h*np.sum(mask*v)
   work=lambda a: .5*T*np.real(a*np.conj(U))*1e6
   row=[h*1e6,eta*1e6,work(EXACT),work(reaction),work(corrected),abs(corrected-EXACT)/abs(EXACT)*100,abs(work(corrected)/work(EXACT)-1)*100];w.writerow(row);print(row)
