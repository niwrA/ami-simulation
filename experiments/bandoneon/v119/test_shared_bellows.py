import unittest
import numpy as np
from shared_bellows import solve_shared

class SharedTests(unittest.TestCase):
    def test_closed(self):
        p,q=solve_shared(500.,1e6,np.zeros(2),np.ones(2),np.ones(2),np.ones(2),np.zeros(2,dtype=np.bool_))
        self.assertEqual(p,500.); np.testing.assert_array_equal(q,0.)
    def test_zero_compliance(self):
        p,q=solve_shared(500.,0.,np.zeros(2),np.ones(2),np.ones(2),np.ones(2),np.ones(2,dtype=np.bool_))
        self.assertEqual(p,500.);np.testing.assert_allclose(q+q*abs(q),500.)
    def test_single_equivalence_and_mass(self):
        rng=np.random.default_rng(119)
        for _ in range(1000):
            n=int(rng.integers(1,8));pf=rng.uniform(-1500,1500);lam=10**rng.uniform(1,7);beta=10**rng.uniform(-10,-5,n);lin=rng.uniform(1,5,n);quad=10**rng.uniform(3,10,n);offset=rng.uniform(-1e-3,1e-3,n);opened=rng.random(n)>.25
            p,q=solve_shared(pf,lam,offset,beta,lin,quad,opened)
            self.assertLess(abs(p-pf+lam*q.sum()),2e-10)
            np.testing.assert_allclose((lin*q+quad*q*abs(q))[opened],(offset+beta*p)[opened],rtol=1e-11,atol=1e-13)
            np.testing.assert_array_equal(q[~opened],0.)
            if n==1 and opened[0]:
                rhs=offset[0]+beta[0]*pf;linear=lin[0]+beta[0]*lam;expected=2*rhs/(linear+np.sqrt(linear**2+4*quad[0]*abs(rhs)))
                np.testing.assert_allclose(q[0],expected,atol=1e-15,rtol=1e-8)
    def test_permutation(self):
        a=np.array([.0001,-.0002,.0003]);b=np.array([1e-7,1e-6,1e-8]);c=np.array([1.,2.,3.]);d=np.array([1e6,1e7,1e8]);o=np.array([True,False,True]);p,q=solve_shared(600,1e5,a,b,c,d,o);ix=np.array([2,0,1]);pp,qq=solve_shared(600,1e5,a[ix],b[ix],c[ix],d[ix],o[ix]);self.assertAlmostEqual(p,pp);np.testing.assert_allclose(q[ix],qq)
if __name__=='__main__':unittest.main()
