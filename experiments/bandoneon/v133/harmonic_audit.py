"""Compare note-matched harmonic peaks, not broadband brightness. Private source audio is never exported."""
import argparse, io, subprocess, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io.wavfile import read


def wav(z,p):
    with zipfile.ZipFile(z) as f: return read(io.BytesIO(f.read(p)))
def video(p):
    b=subprocess.check_output(['ffmpeg','-v','error','-i',str(p),'-f','f32le','-acodec','pcm_f32le','-ar','44100','-ac','2','-'])
    return 44100,np.frombuffer(b,dtype='<f4').reshape(-1,2)
def spectrum(x,fs,start,duration,nominal,limit=8000):
    a=x[round(start*fs):round((start+duration)*fs)].astype(float); assert len(a)>=round(duration*fs)-1
    n=2**int(np.ceil(np.log2(len(a)*16))); hz=np.fft.rfftfreq(n,1/fs); z=abs(np.fft.rfft((a-a.mean())*np.hanning(len(a)),n));
    # fit common fundamental to the lower harmonic comb; avoid tuning to high-frequency noise.
    candidates=np.linspace(nominal*.975,nominal*1.025,401); hs=np.arange(1,9); scores=np.sum(np.log1p(np.interp(candidates[:,None]*hs,hz,z)/max(z.max()*1e-4,1e-30)),axis=1); f0=candidates[scores.argmax()]
    h=np.arange(1,int(limit/f0)+1); centers=h*f0; widths=np.maximum(1.5/duration,centers*.003); peaks=[]; prominence=[]
    for c,w in zip(centers,widths):
        w=min(w,.20*f0); pk=z[abs(hz-c)<=w].max(initial=0); flank=z[(abs(hz-c)>=.28*f0)&(abs(hz-c)<=.46*f0)]; bg=np.median(flank) if len(flank) else np.nan
        peaks.append(pk);prominence.append(20*np.log10(max(pk,1e-30)/max(bg,1e-30)))
    peaks=np.array(peaks); rel=20*np.log10(np.maximum(peaks,1e-30)/max(peaks.max(),1e-30)); prom=np.array(prominence)
    return f0,h,rel,prom

def run(root,out):
    rows=[]
    def add(kind,note,x,fs,start,dur,nominal,channel=0,tag=''):
        f0,h,db,pr=spectrum(x,fs,start,dur,nominal)
        rows.extend(dict(kind=kind,note=note,tag=tag,channel=channel,start_s=start,duration_s=dur,f0_hz=f0,harmonic=int(k),freq_hz=k*f0,relative_db=v,prominence_db=p,detected=bool(v>=-40 and p>=10)) for k,v,p in zip(h,db,pr))
    fs,a=video(root/'IMG_5612(1).mp4');
    for c in range(2):
        for s in [2.75,3.,3.25,7.5,7.75,8.,8.25,8.5,8.75,9.,9.25,9.5]:add('recorded','D2',a[:,c],fs,s,.25,73.416,c,'early' if s<4 else 'late')
    z=root/'ami_v130_research.zip'
    for founder,case,rad in [('C','base','scalar'),('B','steep_rise','scalar'),('B','steep_rise','normal_125')]:
        fs,x=wav(z,f'v130/result192/{founder}_{case}_650_350_192000_{rad}.wav')
        for s in [.5,1.65]:add('v130 '+founder+' '+case+' '+rad,'D2',x,fs,s,.25,73.416,0,'early' if s<1 else 'late')
    fs,a=video(root/'IMG_5610.mp4')
    for c in range(2):
        for note,nom,starts in [('A4',440,[10.03,10.15,10.27,10.39]),('G#4',415.3047,[22.05,22.30,22.55,22.80,23.05,23.30])]:
            for s in starts:add('recorded',note,a[:,c],fs,s,.10,nom,c,'selected steady segment')
    # Isolate F's per-note acoustic stems from full-precision archived components.
    with zipfile.ZipFile(root/'v131_research.zip') as f:
        arr=np.load(io.BytesIO(f.read('v131/tuned/radiation_components.npz')));print('component keys:',[(k,arr[k].shape) for k in arr.files]);
        # inspect archive schema; explicitly identify note-order from the score as used by renderer
        comps=np.stack([arr["jet"],arr["flow"]]); archived_notes=[(str(h),int(n)) for h,n in arr["notes"]]
    score=pd.read_csv(root/'v125/score.csv');notes=sorted(set(zip(score.hand,score.midi)))
    assert notes==archived_notes and len(notes)==comps.shape[1]
    for note,n,nom in [('A4',69,440),('G#4',68,415.3047)]:
        j=notes.index(('right',n)); x=comps[:,j,:].sum(axis=0)
        for _,e in score[(score.hand=='right')&(score.midi==n)].iterrows():
            if e.off_s-e.on_s>=.15:add('F musical',note,x,48000,e.off_s-.11,.10,nom,0,'late in note')
    df=pd.DataFrame(rows);out.mkdir(exist_ok=True,parents=True);df.to_csv(out/'harmonic_peaks_private.csv',index=False)
    # Strongest peak normalized independently per window; combine median harmonic levels across windows.
    agg=df.groupby(['kind','note','tag','harmonic']).agg(relative_db=('relative_db','median'),prominence_db=('prominence_db','median'),frequency_hz=('freq_hz','median'),fraction_detected=('detected','mean')).reset_index();agg.to_csv(out/'harmonic_medians_private.csv',index=False)
    for (kind,note,tag),g in agg.groupby(['kind','note','tag']):
        print(kind,note,tag,'H>=8 detected',g[(g.harmonic>=8)&(g.fraction_detected>=.5)].harmonic.tolist(),'H8-16 median dB',round(g[g.harmonic.between(8,16)].relative_db.median(),1),'f0',round(g.iloc[0].frequency_hz,2))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,required=True);a.add_argument('--out',type=Path,required=True);v=a.parse_args();run(v.root,v.out)
