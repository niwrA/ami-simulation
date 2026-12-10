import unittest
import numpy as np
from poly_trial import geometry,args,D,G,area_fraction
from impedance_trial import BASE
from poly_kernel import run_poly as old
from stateful_kernel import run_block
from experiment import options

class StateTests(unittest.TestCase):
 def test_chunks(self):
  fs=96000;t=np.arange(round(.16*fs))/fs;p=650*np.clip(t/.04,0,1)
  u=np.array([area_fraction(.004*np.clip((t-.05)/.008,0,1)*(1-np.clip((t-.11)/.008,0,1))),area_fraction(.004*np.clip((t-.12)/.008,0,1)),np.zeros_like(t)])
  for nn in (1,3):
   g=args([geometry(D,D['founders']['C']),geometry(G,BASE),geometry(G,BASE)][:nn])
   for case in ('C_base','C_parallel','C_valve'):
    for vol in (0.,.02):
     settings=(*g,vol,.005,1.,.04,*options(nn,case))
     a=old(p,u[:nn].copy(),fs,*settings)
     state=None;parts=[];boundaries=[0,333,5101,10777,len(p)]
     for lo,hi in zip(boundaries,boundaries[1:]):
      block,state=run_block(p[lo:hi],u[:nn,lo:hi].copy(),fs,*settings,state)
      parts.append(block)
     for i,arr in enumerate(a):
      np.testing.assert_array_equal(arr,np.concatenate([part[i] for part in parts],axis=-1),err_msg=f'{nn} {case} {vol} array {i}')
if __name__=='__main__':unittest.main()
