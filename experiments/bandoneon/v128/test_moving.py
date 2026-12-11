import unittest
import numpy as np
class MovingInertanceTests(unittest.TestCase):
 def test_gradient(self):
  rng=np.random.default_rng(128)
  for i in range(1000):
   g0=rng.uniform(30e-6,150e-6); z=rng.uniform(-.005,.005);plate=.0025;h=.0002;power=rng.uniform(2,5);width=.004;path=.004
   def evaluate(z):
    sep=max(0.,z,-plate-z-h);g=(g0**power+sep**power)**(1/power);I=1.2*path/(width*.5*g);d=0. if sep==0 else -I/g*(sep/g)**(power-1)*(1 if z>0 else -1)
    return I,d
   I,d=evaluate(z);eps=1e-10;numeric=(evaluate(z+eps)[0]-evaluate(z-eps)[0])/(2*eps)
   self.assertAlmostEqual(d,numeric,delta=max(1.,abs(d))*1e-5)
 def test_frozen_momentum_energy(self):
  rng=np.random.default_rng(129)
  for i in range(1000):
   I0,I1=rng.uniform(100,10000,2);q0=rng.uniform(-.0001,.0001);dt=1/192000;R=rng.uniform(1e4,1e6);K=rng.uniform(1e6,1e10);dp=rng.uniform(-800,800)
   qstar=I0/I1*q0;self.assertAlmostEqual(I0*q0,I1*qstar,places=12)
   zz=qstar+dt*dp/I1;lin=1+dt*R/I1;quad=dt*K/I1;q1=2*zz/(lin+np.sqrt(lin*lin+4*quad*abs(zz)))
   # Energy split: geometry change at constant generalized momentum, then dissipative BE.
   E0=.5*I0*q0*q0;Es=.5*I1*qstar*qstar;E1=.5*I1*q1*q1
   balance=E1-E0-(Es-E0)-dt*(dp*q1-R*q1*q1-K*abs(q1)**3)+.5*I1*(q1-qstar)**2
   self.assertLess(abs(balance),1e-16)
if __name__=='__main__':unittest.main()
