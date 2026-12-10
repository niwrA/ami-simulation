import sys, types, pathlib, numpy as np
sys.modules['bandoneon_spatial']=types.ModuleType('bandoneon_spatial')
sys.path.insert(0,'v37'); import calibrate as c
print(c.a.calibration())
f=73.416;t=np.arange(2*c.FS)/c.FS;u=c.a.valve(t,[(.15,.23),(.5,1.5)]);target=np.array([f,2*f]); tune=np.ones(2)
for i in range(4):
 y,s,x,q=c.simulate(f,np.full_like(t,500),u,tune); measured=c.pitch(x,f); cents=1200*np.log2(measured/target); print(i,tune,cents,flush=True)
 if np.max(abs(cents))<1:break
 tune=np.clip(tune*(target/measured),.9,1.15)
np.savetxt('v37/tuning.csv',np.array([[f,*tune]]),delimiter=',',header='target_hz,lower_scale,upper_scale',comments='')
