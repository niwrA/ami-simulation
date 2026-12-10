"""Remove one reed's flow and motion without changing the other geometry. Not an intervention on the real instrument."""
import argparse,csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.io.wavfile import write
from trial import D,area_fraction,run_geometry
from ablate import metrics,low
from isolation_kernel import run_geometry as isolate

def task(item):
 name,kind,mask=item;fs,t,u,cmd,geom,L,f,pb,out=G
 ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1))
 if kind=='direct':p=199.55*ramp(.005,.04);vol=0.
 elif kind=='strong':p=800*ramp(.005,.04)+(199.55-800)*ramp(.95,.35);vol=0.
 elif kind=='replay':p=pb;vol=0.
 elif kind=='closed':p=cmd;vol=.005
 else:raise ValueError(kind)
 res=isolate(p,u,*geom,vol,.005,np.array(mask,dtype=np.int64));rows,y=metrics(res,res[5][0],fs,L,f)
 write(out/(name+'.wav'),48000,y.astype('float32'))
 for row in rows:row.update(case=name,kind=kind,lower_enabled=mask[0],upper_enabled=mask[1],fs=fs,gate_applicable=bool(all(mask)))
 return rows

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--fs',type=int,default=96000);ap.add_argument('--founder',default='C');ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();fs=a.fs;out=a.out;out.mkdir(parents=True,exist_ok=True)
 L,W,H,P,m,f,rest,shape,drag,threshold=[np.array(D[k]) for k in ['length','width','thickness','shape_modes','mass','frequencies','rest','rest_shape','drag','threshold']];plate,root,tip,end,setting,path,edge,Q,cham,port=D['founders'][a.founder];geom=(fs,L,W,H,P,m,f,rest*setting,shape,D['gap_root']*root,D['gap_tip']*tip,D['gap_end']*end,D['split'],D['port']*port,D['chamber']*cham,drag,threshold,np.ones(3,dtype=np.int64),5e-6,.5,np.full((2,3),Q),False,plate*.001,path*.001,edge)
 t=np.arange(round(4.5*fs))/fs;ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1));u=area_fraction(.004*ramp(.08,.008)*(1-ramp(4.3,.012)));cmd=900*ramp(.005,.04)+(257-900)*ramp(.95,.35)
 # Both-enabled path must reproduce the baseline exactly.
 n=int(.25*fs);old=run_geometry(cmd[:n],u[:n],*geom,.005,.005);new=isolate(cmd[:n],u[:n],*geom,.005,.005,np.ones(2,dtype=np.int64))
 for x,y in zip(old,new):np.testing.assert_array_equal(x,y)
 del old,new
 res=run_geometry(cmd,u,*geom,.005,.005);pb=res[5][0].copy();del res
 global G;G=(fs,t,u,cmd,geom,L,f,pb,out)
 tasks=[(kind+'_'+name,kind,mask) for kind in ['direct','strong','replay','closed'] for name,mask in [('both',(1,1)),('lower',(1,0)),('upper',(0,1))]]
 rows=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for rr in pool.map(task,tasks):
   rows.extend(rr);print(rr[-1]['case'],round(rr[-1]['rms_dbfs'],3),round(rr[-1]['r0_m0_rms_um'],3),round(rr[-1]['r1_m0_rms_um'],3),flush=True)
   with (out/'metrics.csv').open('w',newline='') as file:w=csv.DictWriter(file,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
