from scan import *
rows=[]
for n in [81,84,88,92,95]:
 f=440*2**((n-69)/12); t=np.arange(int(.65*FS))/FS; u=c.a.valve(t,[(.03,.60)]);p=np.full_like(t,500.);L,W,H,P,M=c.a.music.uniform(f,.00022)
 for volume in [2,5,10,20,40]:
  mom,x,qo,dp,flows=c.solve_with_strategy(p,u,FS,f,L,W,H,P,M,120e-6,volume*1e-6,100e-6,np.full(2,.00025),np.zeros(2),np.zeros(2),c.a.no_extra_loss,np.ones(2),np.ones(2));sl=slice(int(.45*FS),int(.58*FS));y=c.b.sound(mom,qo);rows.append([n,f,volume,np.std(x[0,sl]),np.std(x[1,sl]),r.rms(y[int(.45*SR):int(.58*SR)]),np.std(dp[sl])]);print(rows[-1],flush=True)
with open(ROOT/'pressure_probe.csv','w') as f:w=csv.writer(f);w.writerow(['midi','hz','chamber_cm3','lower_motion_sd_m','upper_motion_sd_m','sound_rms','pressure_sd_pa']);w.writerows(rows)
