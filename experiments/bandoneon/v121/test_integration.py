import unittest
import numpy as np
from poly_trial import geometry,args,single_args,D,G,area_fraction
from impedance_trial import BASE
from legacy_poly_kernel import run_poly as old
from legacy_valve_kernel import run_geometry as valve
from poly_kernel import run_poly
from experiment import options
class Tests(unittest.TestCase):
 def test_baseline(self):
  fs=96000;t=np.arange(round(.3*fs))/fs;p=650*np.clip(t/.04,0,1);u=np.array([area_fraction(.004*np.clip((t-.05)/.008,0,1)),area_fraction(.004*np.clip((t-.12)/.008,0,1))]);g=args([geometry(D,D['founders']['C']),geometry(G,BASE)])
  for vol in [0.,.02]:
   a=old(p,u,fs,*g,vol,.005,1.,.04);b=run_poly(p,u,fs,*g,vol,.005,1.,.04,*options(2,'C_base'))
   for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
 def test_valve_and_parallel(self):
  fs=96000;t=np.arange(round(.3*fs))/fs;p=650*np.clip(t/.04,0,1);u=area_fraction(.004*np.clip((t-.05)/.008,0,1));g=geometry(D,D['founders']['C'])
  for mode in ['C_parallel','C_valve']:
   opt=options(1,mode);a=valve(p,u,fs,*single_args(g),.005,.005,*(x[0] for x in opt[1:]),np.zeros((2,2,1)));b=run_poly(p,u[None,:],fs,*args([g]),.005,.005,0.,.04,*opt)
   for x,y in zip(a[:5],b[:5]):np.testing.assert_array_equal(x,y[0])
   np.testing.assert_array_equal(a[5],b[5]);np.testing.assert_array_equal(a[6],b[7][0])
 def test_reject_split(self):
  p=np.zeros(2);u=np.zeros((1,2));g=geometry(G,BASE)
  with self.assertRaises(ValueError):run_poly(p,u,96000,*args([g]),.02,.005,1.,.04,*options(1,'C_parallel'))
if __name__=='__main__':unittest.main()
