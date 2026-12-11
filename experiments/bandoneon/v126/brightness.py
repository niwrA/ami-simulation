"""Diagnostic source/radiation comparison, not a physical reed-model fit.
Requires v125 and its local/private score to rerender. No pitch shifting.
"""
from pathlib import Path
import sys,json,csv,argparse
import numpy as np
from scipy.signal import sosfilt,fftconvolve
from scipy.io.wavfile import read,write
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v125'))
from listening import response,SR

def shelf(db,hz,fs=SR):
    # RBJ high shelf, slope S=1. DC unity, high-frequency gain 10**(db/20).
    A=10**(db/40); w=2*np.pi*hz/fs; c=np.cos(w); a=np.sin(w)/np.sqrt(2); k=2*np.sqrt(A)*a
    b=np.array([A*((A+1)+(A-1)*c+k),-2*A*((A-1)+(A+1)*c),A*((A+1)+(A-1)*c-k)])
    d=np.array([(A+1)-(A-1)*c+k,2*((A-1)-(A+1)*c),(A+1)-(A-1)*c-k])
    return np.r_[b/d[0],d/d[0]]

def brighten(x,db):
    return sosfilt(np.array([shelf(db,1400),shelf(db,3500)]),x,axis=-1)

def metrics(x,fs):
    n=round(.25*fs); rows=[]
    for i in range(0,len(x)-n+1,n):
        a=x[i:i+n]; a=a-a.mean(); rms=20*np.log10(max(a.std(),1e-15)); hz=np.fft.rfftfreq(65536,1/fs); p=abs(np.fft.rfft(a*np.hanning(n),65536))**2; mask=(hz>=45)&(hz<=10000); tot=max(p[mask].sum(),1e-30)
        rows.append([rms,(hz[mask]*p[mask]).sum()/tot,*[100*p[(hz>=lo)&(hz<hi)].sum()/tot for lo,hi in [(1000,2000),(2000,4000),(4000,8000),(8000,10000)]]])
    a=np.array(rows); a=a[a[:,0]>=a[:,0].max()-25]; return dict(windows=len(a),**dict(zip(['centroid_hz','band_1000_2000_pct','band_2000_4000_pct','band_4000_8000_pct','band_8000_10000_pct'],np.median(a[:,1:],axis=0))))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--components',type=Path);ap.add_argument('--reference',type=Path);ap.add_argument('--out',type=Path,default=HERE);a=ap.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    base=np.array([read(HERE.parent/'v125'/'tuned'/f'C_tuned_{h}.wav')[1] for h in ('left','right')],float)
    cases={'A_original':base,'B_moderate':brighten(base,6),'C_stronger':brighten(base,9)}
    sourcecases={}
    if a.components:
        z=np.load(a.components); hands=z['notes'][:,0]; jet=np.array([z['jet'][hands==h].sum(axis=0) for h in ('left','right')]); flow=np.array([z['flow'][hands==h].sum(axis=0) for h in ('left','right')]);np.testing.assert_allclose(jet+flow,base,rtol=0,atol=2e-8)
        for g in [0,.1,.25,.5,1,2,4,8]:sourcecases[f'flow_weight_{g:g}']=jet+g*flow
        sourcecases['flow_only']=flow
        # Optional RMS-matched source-only listening control. This explicitly changes playback gain, not the physical state.
        sourceclips=[base,jet+.1*flow,jet]; sourcegains=[base.sum(axis=0).std()/max(1e-30,y.sum(axis=0).std()) for y in sourceclips]
        wetclips=[np.column_stack([sum(fftconvolve(y[side]*g,response(side,ch)) for side in range(2)) for ch in range(2)]) for y,g in zip(sourceclips,sourcegains)]
        playback=.9/max(abs(y).max() for y in wetclips); gap=np.zeros((round(.65*SR),2));joined=np.concatenate([x for i,y in enumerate(wetclips) for x in ([gap,y] if i else [y])]);write(a.out/'source_comparison_room.wav',SR,np.rint(joined*playback*32767).astype(np.int16))
        (a.out/'source_listening.json').write_text(json.dumps(dict(order=['baseline','jet+0.1*flow','jet only'],dry_rms_match_gains=sourcegains,common_gain=playback,room='same synthetic IR',warning='RMS matching is not perceived loudness matching or a physical radiation calibration'),indent=2))
        # Absolute band levels (whole performance, Hann FFT), no gain matching here.
        bands=[]
        for name,y in sourcecases.items():
            sig=y.sum(axis=0); f=np.fft.rfftfreq(len(sig),1/SR); p=abs(np.fft.rfft(sig*np.hanning(len(sig))))**2; b=base.sum(axis=0); bp=abs(np.fft.rfft(b*np.hanning(len(b))))**2
            bands.append(dict(case=name,rms_dbfs=20*np.log10(max(sig.std(),1e-15)),**{f'band_{lo}_{hi}_relative_db':10*np.log10(max(p[(f>=lo)&(f<hi)].sum(),1e-30)/max(bp[(f>=lo)&(f<hi)].sum(),1e-30)) for lo,hi in [(45,1000),(1000,2000),(2000,4000),(4000,8000),(8000,10000)]}))
        with (a.out/'source_absolute_bands.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=bands[0].keys());w.writeheader();w.writerows(bands)
    rows=[]
    for name,y in {**cases,**sourcecases}.items():
        for hand,xx in [('both',y.sum(axis=0)),('left',y[0]),('right',y[1])]:rows.append(dict(case=name,hand=hand,**metrics(xx,SR)))
    if a.reference:
        import pandas as pd
        df=pd.read_csv(a.reference)
        for id,d in df.groupby('id'):
            # Same relative activity gate as simulated windows, separately per channel.
            sel=d[d.rms_dbfs>=d.groupby('channel').rms_dbfs.transform('max')-25]
            rows.append(dict(case=id,hand='recorded_mix',windows=len(sel),**{k:float(sel[k].median()) for k in ['centroid_hz','band_1000_2000_pct','band_2000_4000_pct','band_4000_8000_pct','band_8000_10000_pct']}))
    with (a.out/'spectral_summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    dry=[np.column_stack([y.sum(axis=0)]*2) for y in cases.values()];wet=[np.column_stack([sum(fftconvolve(y[side],response(side,ch)) for side in range(2)) for ch in range(2)]) for y in cases.values()]
    gain=min(20.,.90/max(abs(x).max() for x in dry+wet)); print('gain',gain)
    for mode,clips in [('dry',dry),('room',wet)]:
        def pcm(x):return np.rint(x*gain*32767).astype(np.int16)
        for name,x in zip(cases,clips):write(a.out/f'{name}_{mode}.wav',SR,pcm(x))
        gap=np.zeros((round(.65*SR),2));joined=np.concatenate([x for i,y in enumerate(clips) for x in ([gap,y] if i else [y])]);write(a.out/f'{mode}_comparison.wav',SR,pcm(joined))
    (a.out/'listening.json').write_text(json.dumps(dict(gain=gain,cases=list(cases),dry_seconds=len(dry[0])/SR,room_seconds=len(wet[0])/SR,gap_seconds=.65,filters='two high shelves at 1400/3500 Hz; each +6 dB for B, +9 dB for C; no physical state changes or pitch processing'),indent=2))
    for row in rows:
        if row['hand'] in ('both','recorded_mix'):print(row)
if __name__=='__main__':main()
