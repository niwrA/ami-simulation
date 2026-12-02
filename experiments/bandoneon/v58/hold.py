"""Matched high-register pressure-history test."""
import benchmark as b
import numpy as np
from scipy.io.wavfile import write

def main():
 t=b.tvec(9.8);u=b.A.a.valve(t,[(.15,9.55)]);rows=[]
 for n in [84,90]:
  for name,points in [('direct',[(0,0),(.3,0),(1.3,500),(9.3,500),(9.8,0)]),('primed',[(0,0),(.3,0),(1.3,800),(3.3,800),(3.8,500),(9.3,500),(9.8,0)])]:
   p=np.interp(t,*zip(*points));y,x,dp=b.sim('right',n,p,u);write(b.OUT/f'hold_{n}_{name}.wav',b.SR,(b.GAIN*y).astype('float32'))
   for s in [2,3,4,5,6,7,8,9]:
    sl=slice(round((s-.2)*b.SR),round(s*b.SR));sx=slice(round((s-.2)*b.FS),round(s*b.FS));rows.append(dict(midi=n,case=name,time_s=s,pressure_Pa=float(p[round((s-.1)*b.FS)]),rms=b.rms(y[sl]),reed0_sd_mm=float(np.std(x[0,sx])*1000)))
   b.save_csv('holds.csv',rows);print('hold',n,name,rows[-1],flush=True)
if __name__=='__main__':main()
