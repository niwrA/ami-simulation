"""Freeze additional v69 geometries for a single-direction keyboard exercise."""
import argparse,json,os,sys,types
from pathlib import Path
import numpy as np
ap=argparse.ArgumentParser();ap.add_argument('legacy',type=Path);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();root=a.legacy.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
os.environ['BANDONEON_LEGACY']=str(root);os.environ['V66_OUT']=str(out);sys.argv=[sys.argv[0]];sys.path.insert(0,str(root/'v69'));sys.modules['bandoneon_spatial']=types.ModuleType('bandoneon_spatial')
from loading import parameters,ga
from scan import layout
available={(h,d,n) for h,d,_,n in layout()}
for h,n in [('left',43),('left',46),('right',62),('right',64),('right',70),('right',73),('right',74)]:
 assert (h,'pull',n) in available,(h,n)
 pp,P,m,f=parameters(h,n)
 d=dict(length=pp[1],width=pp[2],thickness=pp[3],shape_modes=P,mass=m,frequencies=f,rest=pp[9],rest_shape=pp[13],drag=pp[10],threshold=pp[11],midi=n,hand=h,gap_root=pp[15],gap_tip=pp[8],gap_end=pp[16],split=pp[19],port=pp[6],chamber=pp[7],gain=ga.b.GAIN)
 (out/f'{h}_{n}.json').write_text(json.dumps(d,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v,indent=2));print(h,n,pp[1],f[:,0],flush=True)
