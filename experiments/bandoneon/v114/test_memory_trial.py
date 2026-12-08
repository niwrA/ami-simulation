import unittest
import numpy as np
from memory_trial import inputs, measure, SR, TARGET

class MemoryTests(unittest.TestCase):
    def test_equal_final_inputs(self):
        for fs in (96000,192000,384000):
            t,a,u=inputs(fs,1.1,200)
            s,b,v=inputs(fs,1.1,800)
            np.testing.assert_array_equal(t,s)
            np.testing.assert_array_equal(u,v)
            np.testing.assert_array_equal(a[t>=1.30],b[t>=1.30])
            self.assertGreater(np.max(b-a),599)
            self.assertAlmostEqual(u.max(),.004)
    def test_pulse(self):
        t,a,u=inputs(96000,2,200,pulse=50)
        _,b,v=inputs(96000,2,800,pulse=50)
        np.testing.assert_array_equal(a[t>=1.3],b[t>=1.3])
        self.assertAlmostEqual(a[t>=1.3].max(),250)
    def test_measure(self):
        fs=96000
        t=np.arange(fs)/fs
        s=np.arange(SR)/SR
        x=np.zeros((2,3,fs))
        x[0,0]=1e-4*np.sin(2*np.pi*TARGET*t)
        x[1,0]=1e-4*np.sin(4*np.pi*TARGET*t)
        y=.01*np.sin(2*np.pi*TARGET*s)
        a=measure(y,x,np.zeros(fs),np.zeros(fs),np.full(fs,200.),
                  fs,np.array([.03,.02]),np.array([[TARGET,0,0],[2*TARGET,0,0]]),.5,.75)
        self.assertTrue(a['gate'])
        self.assertLess(abs(a['cents']),.1)
        self.assertLess(a['high_pct'],.01)
        self.assertAlmostEqual(a['rms'],-43.01,places=1)
        self.assertEqual(a['pressure'],200.)
    def test_silence_fails(self):
        fs=96000
        a=measure(np.zeros(SR),np.zeros((2,3,fs)),np.zeros(fs),np.zeros(fs),
                  np.full(fs,200.),fs,np.array([.03,.02]),
                  np.array([[TARGET,0,0],[2*TARGET,0,0]]),.5,.75)
        self.assertFalse(a['gate'])

if __name__=='__main__':
    unittest.main()
