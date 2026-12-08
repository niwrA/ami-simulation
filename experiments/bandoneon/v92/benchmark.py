"""v92 matched musical benchmarks and narrow-opening diagnostics.
No change to v69 playable reference. SI units; not a calibrated acoustic model.
"""
import os,sys,argparse,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io.wavfile import read,write
from scipy.signal import find_peaks
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/v) for v in ['v91','v87','v86','v85','v69']]
os.environ.setdefault('V69_OUT','.')
argv=sys.argv.copy()
from button_experiment import distributed_args
from experiment import sound,local_frequency,cycle_stats
from contact import run_contact
from prescribed import run_prescribed
from loading_experiment import sim,GAIN
from loading import ga
import acoustic_experiment as ae
sys.argv=argv
FS=192000; SR=48000

def motion_target(t,depth,ref,ext,freq,hand,voice=1):
    # Explicit exploratory geometric extrapolation of the v90 G4 motion.
    # No claim of autonomous flutter or pressure law. Envelope follows commanded key opening.
    f=fitf*freq[voice,0]/reffreq[1,0]
    D=design(f,t)
    osc=(D@np.vstack([np.zeros((1,2)),fitco[1:]])).T*(ext[0][voice]/refext[0][1])
    target=ref[5].copy()
    target[voice]+=osc*np.clip(depth/.004,0,1)
    # No clipping of geometry; reject a run if prescribed motion penetrates the seat.
    return target

def render_segment(hand,n,t,pr,depth,with_forced=True):
    args,ext,freq=distributed_args(hand,n,.0005 if hand=='left' else .0003)
    u=ga.area_fraction(depth,ga.Keyboard());rest=np.full(2,.0002)
    a=sim(hand,n,pr,u,FS,'C_reference')[0]*GAIN
    ref=run_contact(pr,u,FS,*args,2,*ext,True,rest)
    b=sound(ref,FS)
    if not with_forced:return a,b,None,dict(contact_min_gap=float(ref[15].min()),max_gap_over_L=float(np.max(ref[10]/ext[0][:,None])))
    target=motion_target(t,depth,ref,ext,freq,hand)
    # Check all sampled geometry in the prescribed boundary before solving.
    delta=target.transpose(0,2,1)
    # constraints are extrema of phi2/phi1, plus tip.
    rr=ext[6][:,:,1]/ext[6][:,:,0]
    g=rest[:,None]+target[:,0,:]
    min_gap=min(np.min(g+np.minimum(rr.min(axis=1),1)[:,None]*target[:,1,:]),np.min(g+np.maximum(rr.max(axis=1),1)[:,None]*target[:,1,:]))
    # If geometry invalid, retain natural motion, never silently clip.
    if min_gap<-1e-10:
        return a,b,b.copy(),dict(contact_min_gap=float(ref[15].min()),forced_min_gap=float(min_gap),forced_rejected=True,max_gap_over_L=float(np.max(ref[10]/ext[0][:,None])))
    forced=run_prescribed(pr,u,FS,*args,2,*ext,False,rest,target)
    c=sound(forced,FS)
    return a,b,c,dict(contact_min_gap=float(ref[15].min()),forced_min_gap=float(forced[15].min()),forced_rejected=False,max_gap_over_L=float(np.max(forced[10]/ext[0][:,None])))

def render_music_group(n,rows):
    N=26*SR; outputs=np.zeros((3,N)); diagnostics=[]
    chunks=[]
    for e in rows:
        if chunks and e['start']-chunks[-1][-1]['end']<.35:chunks[-1].append(e)
        else:chunks.append([e])
    for ch in chunks:
        lo=max(0,round((ch[0]['start']-ch[0]['advance_ms']/1000-.08)*SR))
        hi=min(N,round((ch[-1]['end']+.35)*SR))
        t=lo/SR+np.arange((hi-lo)*4)/FS;depth=np.zeros_like(t)
        for i,e in enumerate(ch):
            a=e['start']-e['advance_ms']/1000;z=e['end']-.012;o=e['opening_ms']/1000;r=e['release_ms']/1000
            if i+1<len(ch):z=min(z,ch[i+1]['start']-ch[i+1]['advance_ms']/1000-r-.012)
            u=.004*(.5-.5*np.cos(np.pi*np.clip((t-a)/o,0,1)))*(.5+.5*np.cos(np.pi*np.clip((t-z)/r,0,1)))
            depth=np.maximum(depth,u)
        pr=np.interp(t,pressure.time,pressure.supported)
        a,b,c,d=render_segment('right',n,t,pr,depth)
        outputs[:,lo:hi]+=np.stack([a,b,c])
        diagnostics.append(dict(midi=n,start_s=lo/SR,end_s=hi/SR,**d))
    return outputs,diagnostics

def spectral_metrics(y,r,fs,n,sl,sy):
    a=y[sy];nom=440*2**((n-69)/12);f0=local_frequency(r[1][0,0,sl],fs,nom)
    f1=local_frequency(r[1][1,0,sl],fs,2*nom)
    res,cv=cycle_stats(a,SR,f0)
    z=np.abs(np.fft.rfft((a-a.mean())*np.hanning(len(a))))**2
    hz=np.fft.rfftfreq(len(a),1/SR)
    # Integrated energy away from fundamental harmonics; includes sidebands, beating and drift, not measured noise.
    mask=np.zeros(len(z),bool)
    if np.isfinite(f0) and f0>0:
        k=np.round(hz/f0)
        mask=(k>=1)&(abs(hz-k*f0)<=max(12,2*SR/len(a)))
    band=(hz>=20)
    nonharm=100*z[band&~mask].sum()/max(z[band].sum(),1e-30) if np.isfinite(f0) and np.std(a)>1e-6 else np.nan
    return dict(rms_dBFS=20*np.log10(max(np.std(a),1e-30)),fundamental_Hz=f0,octave_Hz=f1,octave_mismatch_Hz=f1-2*f0,cycle_cv_pct=cv,cycle_residual_pct=res,nonharmonic_energy_pct=nonharm,highband_pct=100*z[hz>=3000].sum()/max(z[band].sum(),1e-30))

def scale_note(hand,n,pres):
    t=np.arange(round(.82*FS))/FS
    ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1))
    pr=pres*ramp(.005,.035);depth=.004*ramp(.08,.008)*(1-ramp(.66,.012))
    args,ext,freq=distributed_args(hand,n,.0005 if hand=='left' else .0003)
    u=ga.area_fraction(depth,ga.Keyboard());rest=np.full(2,.0002)
    a,x,dp,power,f=sim(hand,n,pr,u,FS,'C_reference');a=a*GAIN
    r=run_contact(pr,u,FS,*args,2,*ext,True,rest);b=sound(r,FS)
    sl=slice(round(.35*FS),round(.65*FS));sy=slice(round(.35*SR),round(.65*SR))
    data=[]
    for label,y,z in [('legacy',a,(None,x)),('flexible',b,r)]:
        row=dict(hand=hand,midi=n,pressure_Pa=pres,case=label,**spectral_metrics(y,z,FS,n,sl,sy))
        if label=='flexible':
            row.update(flap_B1_rms_um=float(np.std(r[5][0,0,sl])*1e6),flap_B2_rms_um=float(np.std(r[5][0,1,sl])*1e6),flow_rms_L_s=float(np.std(r[2][sl])*1000),local_dp_rms_Pa=float(np.std(r[3][sl])),contact_pct=float(100*np.mean(r[12][:,sl]>0)),max_gap_over_L=float(np.max(r[10]/ext[0][:,None])))
        data.append(row)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    return data,a[round(.08*SR):].astype(np.float32),b[round(.08*SR):].astype(np.float32)

def aperture_trial(hand,n,pres,depth_mm,fs=192000):
    t=np.arange(round(1.25*fs))/fs
    ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1))
    pr=pres*ramp(.005,.04);depth=depth_mm*1e-3*ramp(.10,.012)*(1-ramp(1.10,.012))
    args,ext,freq=distributed_args(hand,n,.0005 if hand=='left' else .0003)
    u=ga.area_fraction(depth,ga.Keyboard());rest=np.full(2,.0002)
    r=run_contact(pr,u,fs,*args,2,*ext,True,rest);y=sound(r,fs)
    sl=slice(round(.72*fs),round(1.08*fs));sy=slice(round(.72*SR),round(1.08*SR))
    q=r[2][sl];pd=r[3][sl];pm=r[7][:,:,sl];A=r[8][:,:,sl];l=r[5][:,:,sl]
    ymet=spectral_metrics(y,r,fs,n,sl,sy)
    # periodicity diagnostic applied to flow, pressure and both flap modes
    f0=ymet['fundamental_Hz']; f1=ymet['octave_Hz']
    flow_res,flow_cv=cycle_stats(q,fs,f0)
    # geometry-resolved local aperture ratio, not simply key position.
    frac=A/(ext[0]*ext[1]/2)[:,None,None]
    row=dict(hand=hand,midi=n,pressure_Pa=pres,key_depth_mm=depth_mm,fs=fs,key_area_fraction=float(u[sl].mean()),
             **ymet,flow_mean_L_s=float(q.mean()*1000),flow_rms_L_s=float(q.std()*1000),
             flow_cycle_residual_pct=float(flow_res),flow_cycle_cv_pct=float(flow_cv),
             overall_pressure_mean_Pa=float(pd.mean()),overall_pressure_rms_Pa=float(pd.std()),
             flap_pressure_rms_Pa=float(np.sqrt(np.mean(np.var(pm,axis=-1)))),flap_B1_rms_um=float(l[0,0].std()*1e6),
             flap_B2_rms_um=float(l[0,1].std()*1e6),flap_octave_B1_rms_um=float(l[1,0].std()*1e6),
             aperture_min_fraction=float(frac.min()),aperture_mean_fraction=float(frac.mean()),
             aperture_rms_fraction=float(np.sqrt(np.mean(np.var(frac,axis=-1)))),
             contact_pct=float(100*np.mean(r[12][:,sl]>0)),
             max_gap_over_L=float(np.max(r[10]/ext[0][:,None])),
             pressure_residual_Pa=float(np.max(r[11])),mechanical_residual_J=float(np.max(abs(r[14]))))
    assert np.isfinite(y).all() and abs(y).max()<1 and r[15].min()>=-1.1e-12
    return row,y.astype(np.float32)

def long_aperture_trial(hand,n,pres,depth_mm,fs=192000):
    t=np.arange(round(2.5*fs))/fs
    ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1))
    pr=pres*ramp(.005,.04);depth=depth_mm*1e-3*ramp(.10,.012)*(1-ramp(2.30,.012))
    args,ext,freq=distributed_args(hand,n,.0005 if hand=='left' else .0003)
    u=ga.area_fraction(depth,ga.Keyboard());rest=np.full(2,.0002)
    r=run_contact(pr,u,fs,*args,2,*ext,True,rest);y=sound(r,fs)
    rows=[]
    for phase,a,b in [('early',.72,1.08),('late',1.80,2.24)]:
        sl=slice(round(a*fs),round(b*fs));sy=slice(round(a*SR),round(b*SR))
        row=dict(hand=hand,midi=n,pressure_Pa=pres,key_depth_mm=depth_mm,fs=fs,phase=phase,**spectral_metrics(y,r,fs,n,sl,sy))
        q=r[2][sl];pm=r[7][:,:,sl];l=r[5][:,:,sl]
        flow_res,flow_cv=cycle_stats(q,fs,row['fundamental_Hz'])
        row.update(flow_rms_L_s=float(q.std()*1000),flow_cycle_residual_pct=float(flow_res),flap_B1_rms_um=float(l[0,0].std()*1e6),flap_B2_rms_um=float(l[0,1].std()*1e6),flap_pressure_rms_Pa=float(np.sqrt(np.mean(np.var(pm,axis=-1)))),contact_pct=float(100*np.mean(r[12][:,sl]>0)))
        rows.append(row)
    assert np.isfinite(y).all() and abs(y).max()<1 and r[15].min()>=-1.1e-12
    return rows,y.astype(np.float32)

def frozen_aperture_trial(hand,n,pres,depth_mm,fs=192000):
    t=np.arange(round(2.5*fs))/fs
    ramp=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/b,0,1))
    pr=pres*ramp(.005,.04);depth=depth_mm*1e-3*ramp(.10,.012)*(1-ramp(2.30,.012))
    args,ext,freq=distributed_args(hand,n,.0005 if hand=='left' else .0003)
    u=ga.area_fraction(depth,ga.Keyboard());rest=np.full(2,.0002)
    ref=run_contact(pr,u,fs,*args,2,*ext,True,rest)
    sl=slice(round(1.8*fs),round(2.24*fs));sy=slice(round(1.8*SR),round(2.24*SR))
    mean=ref[5][:,:,sl].mean(axis=-1,keepdims=True)
    env=ramp(.6,.15)*(1-ramp(2.24,.05))
    target=ref[5]*(1-env)+mean*env
    frozen=run_prescribed(pr,u,fs,*args,2,*ext,False,rest,target)
    rows=[];ys=[]
    for label,r in [('flexible',ref),('frozen_mean_shape',frozen)]:
        y=sound(r,fs);ys.append(y.astype(np.float32))
        rows.append(dict(hand=hand,midi=n,pressure_Pa=pres,key_depth_mm=depth_mm,fs=fs,case=label,
                         **spectral_metrics(y,r,fs,n,sl,sy),
                         flow_rms_L_s=float(np.std(r[2][sl])*1000),
                         flap_B1_rms_um=float(np.std(r[5][0,0,sl])*1e6),
                         flap_B2_rms_um=float(np.std(r[5][0,1,sl])*1e6),
                         min_normalized_gap_um=float(r[15].min()*1e6),
                         mean_aperture_fraction=float(np.mean(r[8][:,:,sl]/(ext[0]*ext[1]/2)[:,None,None]))))
        assert np.isfinite(y).all() and abs(y).max()<1 and r[15].min()>=-1.1e-12
    return rows,ys

def off_harmonic_peaks(y,f0,a=1.2,b=2.24):
    z=y[round(a*SR):round(b*SR)].astype(float);z-=z.mean()
    N=2**int(np.ceil(np.log2(8*len(z))))
    hz=np.fft.rfftfreq(N,1/SR);s=np.abs(np.fft.rfft(z*np.hanning(len(z)),N))
    peaks=find_peaks(s)[0];j=peaks[(hz[peaks]>=30)&(hz[peaks]<=5000)]
    fund=s[abs(hz-f0)<5].max()
    jj=j[abs(hz[j]-np.round(hz[j]/f0)*f0)>4]
    jj=jj[np.argsort(s[jj])[-8:][::-1]]
    return [(round(float(hz[i]),2),round(float(20*np.log10(max(s[i],1e-30)/max(fund,1e-30))),2),round(float(hz[i]/f0),4)) for i in jj]

def main(out,events_path,pressure_path):
    global pressure,fitf,fitco,fiterr,design,refext,reffreq
    out.mkdir(parents=True,exist_ok=True)
    ae.tr=pd.read_csv(ROOT/'v91/nonlinear_traces.csv')
    fitf,fitco,fiterr,design=ae.fit_motion('right:67')
    _,refext,reffreq=distributed_args('right',67,.0003)
    events=pd.read_csv(events_path)
    pressure=pd.read_csv(pressure_path)
    groups={n:g.to_dict('records') for n,g in events.groupby('midi')}
    mus=np.zeros((3,26*SR));md=[]
    for n in sorted(groups):
        q,dd=render_music_group(n,groups[n]);mus+=q;md+=dd
        print('music',n,flush=True)
    for label,a in zip(['legacy','flexible','prescribed'],mus):
        assert np.isfinite(a).all() and abs(a).max()<1
        write(out/f'oblivion_{label}.wav',SR,a.astype(np.float32))
    pd.DataFrame(md).to_csv(out/'oblivion_geometry_checks.csv',index=False)
    scale_rows=[];scale_clips={}
    for hand,ns in [('left',range(48,61)),('right',range(72,85))]:
        for pres in [200,800]:
            for n in ns:
                rr,a,b=scale_note(hand,n,pres);scale_rows+=rr;scale_clips[hand,n,pres]=(a,b)
            seq=[]
            for i in [0,1]:
                seq.append(np.concatenate([np.r_[scale_clips[hand,n,pres][i],np.zeros(4800,np.float32)] for n in ns]))
                seq.append(np.zeros(48000,np.float32))
            y=np.concatenate(seq);assert np.max(abs(y))<1
            write(out/f'{hand}_{pres}_ladder_AB.wav',SR,y)
            print('scale',hand,pres,flush=True)
    pd.DataFrame(scale_rows).to_csv(out/'scale_metrics.csv',index=False)
    arows=[]
    for hand,n in [('left',48),('right',67),('right',84)]:
        for pres in [200,500,800]:
            for depth in [.65,1.25,2.,4.]:
                r,_=aperture_trial(hand,n,pres,depth);arows.append(r)
        print('aperture',hand,n,flush=True)
    pd.DataFrame(arows).to_csv(out/'aperture_metrics.csv',index=False)
    lr=[];lc={}
    for depth,fs in [(1.25,192000),(2.,192000),(4.,192000),(1.25,384000),(2.,384000)]:
        a,y=long_aperture_trial('left',48,800,depth,fs);lr+=a
        if fs==192000:lc[depth]=y
    pd.DataFrame(lr).to_csv(out/'long_aperture_metrics.csv',index=False)
    peak_rows=[]
    for depth in [1.25,2.,4.]:
        q=next(x for x in lr if x['key_depth_mm']==depth and x['fs']==192000 and x['phase']=='late')
        for f,level,order in off_harmonic_peaks(lc[depth],q['fundamental_Hz']):
            peak_rows.append(dict(key_depth_mm=depth,fundamental_Hz=q['fundamental_Hz'],peak_Hz=f,relative_peak_dB=level,harmonic_order=order))
    pd.DataFrame(peak_rows).to_csv(out/'nonharmonic_peaks.csv',index=False)
    write(out/'bass_narrow_opening.wav',SR,np.concatenate([np.r_[lc[d],np.zeros(SR//2,np.float32)] for d in [1.25,2.,4.]]))
    fr=[]
    for depth in [1.25,2.]:
        a,ys=frozen_aperture_trial('left',48,800,depth);fr+=a
        write(out/f'bass_{depth:.2f}mm_flexible_frozen.wav',SR,np.concatenate([ys[0],np.zeros(SR//2,np.float32),ys[1]]))
    pd.DataFrame(fr).to_csv(out/'frozen_aperture_metrics.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--events',type=Path,required=True)
    p.add_argument('--pressure',type=Path,required=True)
    a=p.parse_args()
    main(a.out,a.events,a.pressure)
