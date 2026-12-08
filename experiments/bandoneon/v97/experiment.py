"""Coupled passive downstream acoustic ladder. Args: V69 directory, v95 archive, output directory."""
import os,sys,zipfile
from pathlib import Path
import numpy as np,pandas as pd
from scipy.signal import resample_poly,bilinear,tf2sos,sosfilt
from scipy.io.wavfile import write
from coupled import run_coupled
FS=192000; SR=48000; rho=1.2; c=343.
def network(q,fs,port,chamber):
    if q==0:return np.zeros(6),np.eye(6)
    C1=5e-6/(rho*c*c); C2=20e-6/(rho*c*c); I1=rho*.016/40e-6; I2=rho*.004/40e-6
    R1=np.sqrt(I1/C1)/q;R2=np.sqrt(I2/C2)/q
    C=chamber/(rho*c*c);I=rho*.008/port;R=1e5
    A=np.array([[0,0,0,-1/C,0,0],[0,0,0,1/C1,-1/C1,0],[0,0,0,0,1/C2,-1/C2],[1/I,-1/I,0,-R/I,0,0],[0,1/I1,-1/I1,0,-R1/I1,0],[0,0,1/I2,0,0,-R2/I2]])
    assert max(np.linalg.eigvals(A).real)<0
    return np.array([C1,I1,R1,C2,I2,R2]),np.linalg.inv(np.eye(6)-A/fs)
def filter_sos(net,fs):
    c1,l1,r1,c2,l2,r2=net
    D=[1,(c1+c2)*r2+c1*r1,(c1+c2)*l2+c1*l1+c1*c2*r1*r2,c1*c2*(r1*l2+r2*l1),c1*c2*l1*l2]
    return tf2sos(*bilinear([1],D[::-1],fs=fs))
def case(hand,n,pres,q,fs=FS,duration=1.5,opening=.008):
    pp,P,m,f=parameters(hand,n);t=np.arange(round(duration*fs))/fs
    ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1))
    p=pres*ramp(.005,.04);u=ga.area_fraction(.004*ramp(.10,opening)*(1-ramp(duration-.18,.012)),ga.Keyboard())
    args=(p,u,fs,pp[1],pp[2],pp[3],P,m,f,pp[9],pp[13],pp[15],pp[8],pp[16],pp[19],pp[6],pp[7],pp[10],pp[11],np.ones(3,dtype=np.int64),5e-6,.5,np.full((2,3),100.),False,.0025,.004,8)
    net,inv=network(q,fs,pp[6],pp[7]);r=run_coupled(*args,net,inv);mom,x,qo,dp,power,hist,audit=r
    a=np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343);b=.35*rho*np.gradient(qo)*fs/(4*np.pi)
    a2=sosfilt(filter_sos(net,fs),a) if q else a
    y=GAIN*resample_poly(a+b,1,fs//SR);y2=GAIN*resample_poly(a2+b,1,fs//SR)
    sl=slice(round((duration-.65)*fs),round((duration-.22)*fs));sy=slice(round((duration-.65)*SR),round((duration-.22)*SR));f0=estimate(x[0,0,sl],fs,f[0,0]);f1=estimate(x[1,0,sl],fs,f[1,0])
    row=dict(hand=hand,midi=n,pressure_Pa=pres,Q=q,fs=fs,opening_ms=opening*1000,f0_Hz=f0,octave_mismatch_Hz=f1-2*f0,mean_dp_Pa=dp[sl].mean(),dp_rms_Pa=dp[sl].std(),mean_flow_L_s=qo[sl].mean()*1000,added_pressure_mean_Pa=hist[1,sl].mean(),added_pressure_rms_Pa=hist[1,sl].std(),reed_peak_over_length=np.max(np.max(abs(x[:,0,sl]),axis=1)/pp[1]),energy_residual_J=np.max(abs(audit[0])),energy_relative_residual=np.sum(abs(audit[0]))/max(np.sum(abs(audit[1])),1e-30),dissipation_J=np.sum(audit[2]),numerical_loss_J=np.sum(audit[3]))
    for label,z in [('direct',y),('transmitted',y2)]:
        sig=z[sy];rms=20*np.log10(max(sig.std(),1e-30));row[label+'_rms_dBFS']=rms
        if np.isfinite(f0) and rms>-80:
            h,e=spectrum(sig,SR,f0);row[label+'_high_pct']=sum(e[7:]);row[label+'_H10_dB']=h[9];row[label+'_H22_dB']=h[21]
            for k,v in enumerate(h):row[f'{label}_H{k+1}_dB']=v
    assert all(np.isfinite(v).all() for v in r) and np.isfinite(y).all() and np.isfinite(y2).all() and max(abs(y).max(),abs(y2).max())<1
    return row,y.astype('float32'),y2.astype('float32'),r,args
if __name__=='__main__':
    root=Path(sys.argv[1]);archive=Path(sys.argv[2]);out=Path(sys.argv[3]);out.mkdir(exist_ok=True,parents=True)
    os.environ['V69_OUT']=str(out);sys.path.insert(0,str(root))
    from loading import parameters,ga
    GAIN=ga.b.GAIN
    with zipfile.ZipFile(archive) as z: src=z.read('experiment.py').decode(); ref=z.read('geometry_kernel.py').decode()
    exec(src[src.index('def spectrum('):src.index('def case(')],globals());exec(ref,globals())
    row,y,y2,r,args=case('left',38,800,0,duration=.8)
    original=run_geometry(*args)
    print('disabled exact', [np.max(abs(a-b)) for a,b in zip(r[:5],original)],flush=True)
    rows=[]; clips={}
    cases=[('left',38,p,q,FS) for p in (200,500,800) for q in (0,3,5,10)]+[('left',48,p,q,FS) for p in (500,800) for q in (0,10)]+[('right',84,p,q,FS) for p in (500,800) for q in (0,10)]+[('left',38,800,q,384000) for q in (0,10)]
    for hand,n,p,q,fs in cases:
        row,y,y2,r,_=case(hand,n,p,q,fs);rows.append(row);pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
        if fs==FS:clips[hand,n,p,q]=(y,y2)
        print(hand,n,p,q,fs, {k:round(row.get(k,float('nan')),4) for k in ['direct_rms_dBFS','direct_high_pct','transmitted_high_pct','mean_dp_Pa','added_pressure_mean_Pa','added_pressure_rms_Pa','energy_relative_residual']},flush=True)
    for hand,n,pressures in [('left',38,[200,500,800]),('left',48,[500,800]),('right',84,[500,800])]:
        parts=[]
        for p in pressures:
            a=clips[hand,n,p,0][0];b=clips[hand,n,p,10][0];c0=clips[hand,n,p,10][1];net,_=network(10,SR,1,1)
            post=sosfilt(filter_sos(net,SR),a)
            for z in [a,post,b,c0]:parts.extend([z,np.zeros(SR//4)])
            parts.append(np.zeros(SR//2))
        write(out/f'{hand}_{n}_comparison.wav',SR,np.concatenate(parts).astype('float32'))
