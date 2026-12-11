"""Check disabled contraction/direction and hand-specific observation."""
import sys
from pathlib import Path
import unittest
import numpy as np
from render import setup,NOTES,run_block,controls,area_fraction
from stateful_kernel import run_block as base
root=Path(__file__).parent.parent
sys.path.insert(0,str(root/('v129full' if (root/'v129full').exists() else 'v129')))
from direction_stateful import run_block as directional

class Regression(unittest.TestCase):
 def test_baseline_and_direction(self):
  _,s=setup('C_tuned');fs=96000;t=np.arange(round(.5*fs))/fs;p,u=controls(t,area_fraction)
  b,_=base(p,u,fs,*s[:-4],None)
  d,_=directional(p,u,fs,*s[:-4],None)
  mixed,_=run_block(p,u,fs,*s,None)
  for i in range(1,8):np.testing.assert_array_equal(b[i],mixed[i])
  for j,(h,n) in enumerate(NOTES):np.testing.assert_array_equal(mixed[0][j],(b if h=='left' else d)[0][j])
  print('All non-radiation arrays and individual hand radiation arrays exact',flush=True)
if __name__=='__main__':unittest.main()
