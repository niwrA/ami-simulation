"""Regression and conservation checks for the flow compensation extension."""
import unittest
import numpy as np
from poly_trial import geometry,args,D,G,area_fraction
from poly_kernel import run_poly
from legacy_poly_kernel import run_poly as legacy
from impedance_trial import BASE

class ImpedanceTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.fs=96000;cls.t=np.arange(round(.3*cls.fs))/cls.fs
  cls.p=650*(.5-.5*np.cos(np.pi*np.clip((cls.t-.005)/.04,0,1)))
  cls.u=np.array([area_fraction(.004*np.clip((cls.t-.08)/.008,0,1)),area_fraction(.004*np.clip((cls.t-.15)/.008,0,1))])
  cls.g=args([geometry(D,D['founders']['C']),geometry(G,BASE)])
 def test_zero_compensation(self):
  for vol in [0.,.005]:
   old=legacy(self.p,self.u,self.fs,*self.g,vol,.005)
   new=run_poly(self.p,self.u,self.fs,*self.g,vol,.005,0.,.04)
   for a,b in zip(old,new):np.testing.assert_array_equal(a,b)
 def test_compensated_mass_and_energy(self):
  vol=.005;cb=vol/(1.2*343**2);r=run_poly(self.p,self.u,self.fs,*self.g,vol,.005,1.,.04);tr,inlet=r[-2:]
  self.assertLess(np.max(abs(cb*(tr[0]-np.r_[0.,tr[0,:-1]])*self.fs-(tr[2]-inlet.sum(axis=0)))),1e-10)
  self.assertLess(np.max(abs(tr[3])),1e-12)
 def test_closed_keys_compensation_inactive(self):
  a=run_poly(self.p,np.zeros_like(self.u),self.fs,*self.g,.005,.005,0.,.04)
  b=run_poly(self.p,np.zeros_like(self.u),self.fs,*self.g,.005,.005,1.,.04)
  for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
if __name__=='__main__':unittest.main()
