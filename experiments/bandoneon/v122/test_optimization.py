import unittest
import numpy as np
from poly_trial import geometry,args,D,G,area_fraction
from impedance_trial import BASE
from reference_kernel import run_poly as old
from poly_kernel import run_poly as new
from experiment import options
class Tests(unittest.TestCase):
 def test_exact(self):
  fs=96000;t=np.arange(round(.16*fs))/fs;p=650*np.clip(t/.04,0,1);u=np.array([area_fraction(.004*np.clip((t-.05)/.008,0,1)*(1-np.clip((t-.11)/.008,0,1))),area_fraction(.004*np.clip((t-.12)/.008,0,1)),np.zeros_like(t)]);g=args([geometry(D,D['founders']['C']),geometry(G,BASE),geometry(G,BASE)])
  for case in ['C_base','C_parallel','C_valve']:
   for vol in [0.,.02]:
    a=old(p,u,fs,*g,vol,.005,1.,.04,*options(3,case));b=new(p,u,fs,*g,vol,.005,1.,.04,*options(3,case))
    for i,(x,y) in enumerate(zip(a,b)):
     np.testing.assert_array_equal(x,y,err_msg=f'{case} {vol} array {i}')
if __name__=='__main__':unittest.main()
