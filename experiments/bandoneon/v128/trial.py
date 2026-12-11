"""D2 pressure-history trial using archived B/C geometry and implicit bellows feedback."""
import argparse, csv, sys, types, json, os
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write
from geometry_kernel import run_geometry
HERE=Path(__file__).resolve().parent
D=json.loads((HERE/'d2_parameters.json').read_text())
FOUNDERS=D['founders']

def area_fraction(x):
    x=np.clip(np.asarray(x),0,.004);slope=x/.032
    h0=(.024-.012/2)*slope-.00015;h1=(.024+.012/2)*slope-.00015
    a=np.maximum(h0,0);b=np.maximum(h1,0)
    frac=np.divide(b*b-a*a,2*(h1-h0),out=np.zeros_like(x),where=(h1>h0))
    return np.minimum(1,(.010*(a+b)+2*.012*frac)/(.012*.010))


def pitch(a,fs,expected):
    a=a-a.mean();N=2**int(np.ceil(np.log2(len(a)*4)));z=abs(np.fft.rfft(a*np.hanning(len(a)),N));hz=np.fft.rfftfreq(N,1/fs);idx=np.flatnonzero(abs(hz-expected)<.15*expected);j=idx[np.argmax(z[idx])];l=np.log(np.maximum(z[j-1:j+2],1e-30));den=l[0]-2*l[1]+l[2];return (j+np.clip(.5*(l[0]-l[2])/den,-.5,.5) if den else j)*fs/N

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--fs',type=int,choices=[96000,192000],default=96000);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--volume-l',type=float,nargs='+',default=[0.,5.]);ap.add_argument('--tau-ms',type=float,default=40.);ap.add_argument('--duration',type=float,default=4.5);ap.add_argument('--founder',choices=['B','C'],nargs='+',default=['B','C']);ap.add_argument('--target',type=float,default=200.);ap.add_argument('--high',type=float,default=800.);args=ap.parse_args()
    if args.duration<2.55 or min(args.volume_l)<0 or args.tau_ms<=0 or args.target<=0:ap.error('invalid experiment parameters')
    fs=args.fs;sr=48000;L,W,H,P,m,f,rest,shape,drag,threshold=[np.array(D[k]) for k in ['length','width','thickness','shape_modes','mass','frequencies','rest','rest_shape','drag','threshold']];t=np.arange(round(args.duration*fs))/fs;out=args.out;out.mkdir(parents=True,exist_ok=True);target=440*2**((38-69)/12)
    ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1));u=area_fraction(.004*ramp(.08,.008)*(1-ramp(args.duration-.2,.012)));rows=[]
    for name in args.founder:
        plate,root,tip,end,setting,path,edge,Q,cham,port=FOUNDERS[name]
        geom=(fs,L,W,H,P,m,f,rest*setting,shape,D['gap_root']*root,D['gap_tip']*tip,D['gap_end']*end,D['split'],D['port']*port,D['chamber']*cham,drag,threshold,np.ones(3,dtype=np.int64),5e-6,.5,np.full((2,3),Q),False,plate*.001,path*.001,edge)
        for vol in args.volume_l:
            for initial in [args.target,args.high]:
                cmd_end=args.target;cmd_initial=initial; tau=args.tau_ms*.001;cb=vol*.001/(1.2*343**2)
                command=cmd_initial*ramp(.005,.04)+(cmd_end-cmd_initial)*ramp(.95,.35)
                mom,x,q,dp,power,tr=run_geometry(command,u,*geom,vol*.001,tau)
                assert all(np.isfinite(a).all() for a in (mom,x,q,dp,power,tr))
                pb,qi,qa,residual=tr
                if vol>0:
                    prev=np.r_[0.,pb[:-1]]; mass=cb*(pb-prev)*fs-(qa-qi)
                    assert np.max(abs(mass))<1e-10 and np.max(abs(residual))<1e-12
                y=D['gain']*resample_poly(np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343)+.35*1.2*np.gradient(q)*fs/(4*np.pi),1,fs//sr)
                tag=f'{name}_{vol:g}L_{initial:g}to{args.target:g}_{fs}';write(out/f'{tag}.wav',sr,y.astype('float32'))
                np.savez_compressed(out/f'{tag}_trace.npz',time=t[::fs//1000],command=command[::fs//1000],pressure=pb[::fs//1000],inlet=qi[::fs//1000],chamber=dp[::fs//1000])
                for start in [.65,1.3,1.55,2.0]+list(np.arange(2.5,args.duration-.45,.5)):
                    stop=start+.25;sl=slice(round(start*fs),round(stop*fs));a=y[round(start*sr):round(stop*sr)];f0=pitch(x[0,0,sl],fs,f[0,0]);f1=pitch(x[1,0,sl],fs,f[1,0]);cents=1200*np.log2(f0/target);rms=20*np.log10(max(a.std(),1e-15));hz=np.fft.rfftfreq(65536,1/sr);z=abs(np.fft.rfft((a-a.mean())*np.hanning(len(a)),65536));h=np.array([np.max(z[abs(hz-k*f0)<max(4,.003*k*f0)],initial=1e-30) for k in range(1,25)]);peak=float(np.max(abs(x[:,:,sl])/L[:,None,None]));gate=bool(abs(cents)<=35 and abs(f1-2*f0)<=3 and rms>-65 and peak<.2 and abs(y).max()<1)
                    rows.append(dict(founder=name,volume_l=vol,initial_command=initial,final_command=args.target,tau_ms=args.tau_ms,fs=fs,start_s=start,command_initial=cmd_initial,command_final=cmd_end,mean_bellows_pa=float(pb[sl].mean()),std_bellows_pa=float(pb[sl].std()),mean_chamber_pa=float(dp[sl].mean()),mean_inlet_l_s=float(qi[sl].mean()*1000),rms_dbfs=rms,cents=cents,octave_mismatch_hz=f1-2*f0,high_pct=100*np.sum(h[7:]**2)/max(np.sum(h*h),1e-30),peak_over_length=peak,gate=gate))
                with (out/'windows.csv').open('w',newline='') as file:
                    writer=csv.DictWriter(file,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
                print(tag, {k:rows[-1][k] for k in ['mean_bellows_pa','mean_chamber_pa','rms_dbfs','cents','high_pct','gate']},flush=True)
if __name__=='__main__':main()
