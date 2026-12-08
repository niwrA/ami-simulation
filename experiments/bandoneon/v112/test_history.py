import unittest
import numpy as np
from history import simulate
class HistoryTests(unittest.TestCase):
    def setUp(self): self.t=np.linspace(0,.5,501); self.u=np.ones_like(self.t);self.c=650*self.u
    def test_closed_analytic(self):
        p=simulate(self.t,self.c,0*self.u)['p'];np.testing.assert_allclose(p,650*(1-np.exp(-self.t/.04)),atol=1e-5)
    def test_sign_symmetry(self):
        a=simulate(self.t,self.c,self.u);b=simulate(self.t,-self.c,self.u);np.testing.assert_allclose(a['p'],-b['p'],atol=1e-8)
    def test_passive_loss(self):
        r=simulate(self.t,self.c,self.u);self.assertTrue(np.all(np.diff(r['loss'])>=-1e-10));self.assertLess(np.max(np.abs(r['residual'])),1e-9)
    def test_open_lowers_pressure(self):
        self.assertLess(simulate(self.t,self.c,self.u)['p'][-1],simulate(self.t,self.c,0*self.u)['p'][-1])
    def test_convergence(self):
        a=simulate(self.t,self.c,self.u,max_step=.001)['p'];b=simulate(self.t,self.c,self.u,max_step=.0005)['p'];np.testing.assert_allclose(a,b,atol=.001)
    def test_history(self):
        a=simulate(self.t,self.c,self.u,initial=0)['p'];b=simulate(self.t,self.c,self.u,initial=400)['p'];self.assertGreater(b[20]-a[20],100);self.assertLess(b[-1]-a[-1],.01)
    def test_invalid_opening(self):
        with self.assertRaises(ValueError): simulate(self.t,self.c,2*self.u)
if __name__=='__main__':unittest.main()
