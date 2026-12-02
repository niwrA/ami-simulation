"""Local energy audit, with explicitly conditional uniform beam extrapolation.
No assumed excitation law is used for sound synthesis. A quadratic amplitude
law is used only to illustrate what a whole uniform reed would require.
"""
from pathlib import Path
import csv,math,numpy as np
ROOT=Path(__file__).resolve().parent
F=3520.; A=20e-6; WIDTH=.002; H=.00022; RHO=7800.; E=200e9; BETA=1.875104068711961; omega=2*math.pi*F
L=math.sqrt(BETA**2*H*math.sqrt(E/(12*RHO))/omega)
s=np.linspace(0,1,10001); sigma=(np.cosh(BETA)+np.cos(BETA))/(np.sinh(BETA)+np.sin(BETA));phi=np.cosh(BETA*s)-np.cos(BETA*s)-sigma*(np.sinh(BETA*s)-np.sin(BETA*s));phi/=phi[-1];I=float(np.trapezoid(phi**2,s))*L
m_per_m=RHO*WIDTH*H; modal_mass=m_per_m*I; loss_Q1=math.pi*m_per_m*omega**2*A*A
with (ROOT.parent/'v47/dx12.5_dt1_p500_banded.csv').open() as fp: rows=list(csv.DictReader(fp))
work=float(rows[-1]['corrected_work_uJ_m'])*1e-6
with (ROOT/'energy_budget.csv').open('w') as fp:
 w=csv.writer(fp);w.writerow(['Q_assumed','local_mechanical_loss_uJ_m','local_aero_work_uJ_m','local_ratio','uniform_beam_length_mm','modal_mass_mg','conditional_whole_reed_loss_uJ','conditional_whole_reed_work_uJ','conditional_Q_threshold','amplitude_ringdown_ms']);
 for Q in (50,100,200,500,1000,loss_Q1/work):
  row=[Q,loss_Q1/Q*1e6,work*1e6,work/(loss_Q1/Q),L*1000,modal_mass*1e6,loss_Q1/Q*I*1e6,work*I*1e6,loss_Q1/work,2*Q/omega*1000];w.writerow(row);print(row)
