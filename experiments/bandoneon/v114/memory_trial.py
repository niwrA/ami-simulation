"""v1.14: matched continuous pressure-history tests, no recording fit."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import numpy as np
from scipy.signal import resample_poly
from scipy.io.wavfile import write

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SR = 48000
TARGET = 440 * 2**((38-69)/12)

def ramp(t, start, duration):
    return .5 - .5*np.cos(np.pi*np.clip((t-start)/duration, 0, 1))

def inputs(fs, hold, initial, target=200, pulse=0):
    end = 1.30 + hold
    t = np.arange(round((end+.2)*fs))/fs
    p = initial*ramp(t,.005,.04)+(target-initial)*ramp(t,.95,.35)
    if pulse:
        at = 1.30 + hold/2
        p += pulse*(ramp(t,at,.02)-ramp(t,at+.07,.02))
    depth = .004*ramp(t,.08,.008)*(1-ramp(t,end,.012))
    return t,p,depth

def pitch(a, fs, expected):
    a = a - a.mean()
    if np.std(a) < 1e-10:
        return float('nan')
    N = 2**int(np.ceil(np.log2(len(a)*4)))
    z = np.abs(np.fft.rfft(a*np.hanning(len(a)),N))
    hz = np.fft.rfftfreq(N,1/fs)
    idx = np.flatnonzero(abs(hz-expected)<.15*expected)
    j = idx[np.argmax(z[idx])]
    l = np.log(np.maximum(z[j-1:j+2],1e-30))
    den = l[0]-2*l[1]+l[2]
    return (j+(np.clip(.5*(l[0]-l[2])/den,-.5,.5) if den else 0))*fs/N

def measure(y,x,dp,q,p,fs,L,f,start,stop):
    sl = slice(round(start*fs),round(stop*fs))
    a = y[round(start*SR):round(stop*SR)]
    f0,f1 = (pitch(x[r,0,sl],fs,f[r,0]) for r in range(2))
    cents = 1200*np.log2(f0/TARGET)
    rms = 20*np.log10(max(a.std(),1e-15))
    peak = float(np.max(np.abs(x[:,:,sl])/L[:,None,None]))
    hz = np.fft.rfftfreq(65536,1/SR)
    z = np.abs(np.fft.rfft((a-a.mean())*np.hanning(len(a)),65536))
    h = np.array([np.max(z[abs(hz-k*f0)<max(4,.003*k*f0)],initial=0) for k in range(1,25)])
    high = 100*np.sum(h[7:]**2)/max(np.sum(h*h),1e-30)
    modal = np.std(x[:,:,sl],axis=2)*1000
    return dict(start=start,stop=stop,pressure=float(p[sl].mean()),
                rms=float(rms),cents=float(cents),octave_mismatch=float(f1-2*f0),
                high_pct=float(high),peak_over_length=peak,
                chamber_dp=float(dp[sl].mean()),outflow_l_s=float(q[sl].mean()*1000),
                fundamental_mm=float(modal[0,0]),bending2_mm=float(modal[0,1]),
                torsion_mm=float(modal[0,2]),octave_mm=float(modal[1,0]),
                gate=bool(abs(cents)<=35 and abs(f1-2*f0)<=3 and rms>-65 and peak<.2))

def run(args):
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    os.environ['V69_OUT'] = str(out)
    os.environ['V66_OUT'] = str(out)
    os.environ['BANDONEON_LEGACY'] = str(ROOT)
    sys.path.insert(0,str(ROOT/'v69'))
    from loading import parameters,ga
    sys.path.insert(0,str(ROOT/'v113'))
    from geometry_kernel import run_geometry
    selected = json.loads((ROOT/'v113'/'selected.json').read_text())['selected']
    founders = dict(zip('ABC',selected[:3]))
    pp,P,m,f = parameters('left',38)
    rows = []
    for fs in args.rates:
        for name in args.founders:
            founder = founders[name]
            for first in (args.target,800):
                t,p,depth = inputs(fs,args.hold,first,args.target,args.pulse)
                u = ga.area_fraction(depth,ga.Keyboard())
                plate,root,tip,end,setting,path,edge,Q,cham,port = founder['g']
                mom,x,q,dp,power = run_geometry(
                    p,u,fs,pp[1],pp[2],pp[3],P,m,f,pp[9]*setting,pp[13],
                    pp[15]*root,pp[8]*tip,pp[16]*end,pp[19],pp[6]*port,
                    pp[7]*cham,pp[10],pp[11],np.ones(3,dtype=np.int64),
                    5e-6,.5,np.full((2,3),Q),False,plate*.001,path*.001,edge)
                if not all(np.isfinite(a).all() for a in (mom,x,q,dp,power)):
                    raise RuntimeError(f'nonfinite: {name}/{first}/{fs}')
                y = ga.b.GAIN*resample_poly(
                    np.gradient(mom.sum(axis=0))*fs/(4*np.pi*343)
                    +.35*1.2*np.gradient(q)*fs/(4*np.pi),1,fs//SR)
                tag = f'{name}_{first}to{args.target}_{fs}'
                write(out/f'{tag}.wav',SR,y.astype('float32'))
                # Preserve v1.13 windows, then sample the rest of the final plateau.
                starts = sorted(set([.65,1.3,1.55,2.0]+
                    list(np.arange(2.5,1.3+args.hold-.25,.5))+
                    [1.3+args.hold-.25]))
                for start in starts:
                    if start+.25 > 1.3+args.hold+1e-8:
                        continue
                    row = measure(y,x,dp,q,p,fs,pp[1],f,start,start+.25)
                    rows.append(dict(founder=name,founder_id=founder['id'],
                        initial=first,target=args.target,fs=fs,pulse=args.pulse,
                        audio_peak=float(np.max(abs(y))),**row))
                with (out/'windows.csv').open('w',newline='') as fp:
                    w = csv.DictWriter(fp,fieldnames=rows[0].keys())
                    w.writeheader();w.writerows(rows)
                print(tag,rows[-1],flush=True)
                del mom,x,q,dp,power,y
    # Matched observations, not an automated proof of attractor identity.
    by = {(r['founder'],r['fs'],r['initial'],r['start']):r for r in rows}
    pairs = []
    for a in rows:
        if a['initial']!=args.target:
            continue
        b=by.get((a['founder'],a['fs'],800,a['start']))
        if b is None:
            continue
        pairs.append(dict(founder=a['founder'],fs=a['fs'],start=a['start'],
            stop=a['stop'],delta_rms_dB=b['rms']-a['rms'],
            delta_high_pct=b['high_pct']-a['high_pct'],
            delta_cents=b['cents']-a['cents'],
            delta_fundamental_mm=b['fundamental_mm']-a['fundamental_mm'],
            delta_torsion_mm=b['torsion_mm']-a['torsion_mm'],
            both_gate=a['gate'] and b['gate']))
    with (out/'matched.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=pairs[0].keys());w.writeheader();w.writerows(pairs)

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--rates',type=int,nargs='+',choices=[96000,192000,384000],default=[192000])
    parser.add_argument('--founders',nargs='+',choices=list('ABC'),default=['C'])
    parser.add_argument('--hold',type=float,default=10)
    parser.add_argument('--target',type=int,choices=[200,350,500],default=200)
    parser.add_argument('--pulse',type=float,default=0)
    args=parser.parse_args()
    if not np.isfinite(args.hold) or args.hold<1 or not np.isfinite(args.pulse) or abs(args.pulse)>100:
        parser.error('hold must be finite >=1 s, pulse finite within +/-100 Pa')
    # Legacy loading.py resets argv. Do so explicitly before importing it.
    sys.argv=[sys.argv[0]]
    run(args)
