import unittest
import numpy as np
from scipy.signal import freqz
from radiation_network import network,digital,apply,X0

class NetworkTests(unittest.TestCase):
    def test_nodal_solution_and_power(self):
        rng=np.random.default_rng(42)
        for _ in range(100):
            p=X0+rng.uniform(-1,1,6);r1,r2,r12,t1,t2=np.exp(p[:5]);b,a=network(p)
            for w in [0,100,1000,10000,100000]:
                z1=r1*(1+1j*w*t1);z2=r2*(1+1j*w*t2)
                v1,v2=np.linalg.solve([[1/z1+1/r12,-1/r12],[-1/r12,1/r12+1/z2+1]], [1,0])
                np.testing.assert_allclose(v2,np.polyval(b,1j*w)/np.polyval(a,1j*w),atol=1e-12)
                # Normalized RMS phasors; inertances store but do not dissipate average power.
                loss=r1*abs(v1/z1)**2+r2*abs(v2/z2)**2+abs(v1-v2)**2/r12+abs(v2)**2
                self.assertAlmostEqual(v1.real,loss,places=11)
                self.assertLessEqual(abs(v2),1+1e-12)
    def test_dc_and_stability(self):
        b,a,dc=digital(X0);self.assertGreater(dc,0);self.assertLess(dc,1)
        self.assertAlmostEqual(b.sum()/a.sum(),1,places=12)
        self.assertLess(abs(np.roots(a)).max(),1)
    def test_superposition(self):
        rng=np.random.default_rng(11);j=rng.normal(size=1000);q=rng.normal(size=1000)
        np.testing.assert_allclose(apply(X0,j,q),apply(X0,j,q*0)+apply(X0,j*0,q),atol=1e-12)
if __name__=='__main__':unittest.main()
