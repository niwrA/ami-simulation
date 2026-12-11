"""One-way, passive acoustic current-divider sensitivity model. Not a measured housing.
Source waveforms are archived v126 pressure proxies, not calibrated acoustic volume velocities.
Rrad=1 defines impedance scale; all R ratios dimensionless, L/R in seconds.
"""
from pathlib import Path
import sys,json,csv,argparse
import numpy as np
from scipy.signal import bilinear,lfilter,freqz,fftconvolve
from scipy.optimize import least_squares
from scipy.io.wavfile import write
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'v126'))
from brightness import brighten,metrics,response,SR

# Two nodes: shunt R1+sL1, series R12, shunt R2+sL2, Rrad=1.
# Conservation at both nodes gives Qrad/Qin = Z1 Z2 / (Z2+R12*(Z2+1)+Z1*(Z2+1)).
def network(p):
    r1,r2,r12,t1,t2=np.exp(p[:5]); z1=np.array([r1*t1,r1]);z2=np.array([r2*t2,r2]);
    num=np.polymul(z1,z2); den=np.polyadd(np.polyadd(z2,r12*np.polyadd(z2,[1.])),np.polymul(z1,np.polyadd(z2,[1.])))
    return num,den

def digital(p):
    b,a=network(p); dc=b[-1]/a[-1];return (*bilinear(b/dc,a,fs=SR),dc)

def apply(p,j,f):
    b,a,_=digital(p);return np.exp(p[5])*j+lfilter(b,a,f)

EDGES=np.array([80,160,315,500,800,1250,1800,2500,3500,5000,7100,10000.])
NFFT=8192; F=np.fft.rfftfreq(NFFT,1/SR)
MASK=np.array([(F>=lo)&(F<hi) for lo,hi in zip(EDGES[:-1],EDGES[1:])],float)

def spectra(j,f,target,lo,hi):
    # Separate windows, then aggregate cross spectra. Identical windows for all variants.
    starts=range(round(lo*SR),round(hi*SR)-NFFT+1,NFFT//2);win=np.hanning(NFFT)
    arr=np.array([np.fft.rfft(np.array([j[s:s+NFFT],f[s:s+NFFT],target[s:s+NFFT]])*win,axis=-1) for s in starts]);J,Q,T=arr.transpose(1,0,2)
    return (np.mean(abs(J)**2,axis=0),np.mean(abs(Q)**2,axis=0),np.mean(J*np.conj(Q),axis=0),MASK@np.mean(abs(T)**2,axis=0))

def errors(p,d):
    b,a,_=digital(p);_,h=freqz(b,a,worN=2*np.pi*F/SR);g=np.exp(p[5]);jj,qq,jq,target=d
    power=np.maximum(g*g*jj+abs(h)**2*qq+2*g*np.real(jq*np.conj(h)),0)
    pred=MASK@power; floor=target.max()*1e-10
    return 10*np.log10((pred+floor)/(target+floor))

# Broad exploratory bounds; not measured. One absolute resistance scale is unidentified.
LOW=np.log([.08,.08,.03,8e-6,8e-6,.5]); HIGH=np.log([8,8,2,8e-4,8e-4,6.]); X0=np.log([.4,.4,.2,1.3e-4,7e-5,2.])

def fit(data,freejet):
    best=None
    for scale in [.5,1,2]:
        x=X0.copy();x[3:5]+=np.log(scale)
        if freejet: fun=lambda p:np.concatenate([errors(p,d) for d in data]);lo,hi=LOW,HIGH
        else:
            x=x[:5];lo,hi=LOW[:5],HIGH[:5];fun=lambda p:np.concatenate([errors(np.r_[p,0.],d) for d in data])
        r=least_squares(fun,x,bounds=(lo,hi),max_nfev=160,ftol=1e-8)
        if best is None or r.cost<best.cost:best=r
    return best.x if freejet else np.r_[best.x,0.]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--components',type=Path,default=HERE.parent/'v126'/'radiation_components.npz');ap.add_argument('--out',type=Path,default=HERE);a=ap.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    z=np.load(a.components);hands=z['notes'][:,0];j=np.array([z['jet'][hands==h].sum(axis=0) for h in ('left','right')]);f=np.array([z['flow'][hands==h].sum(axis=0) for h in ('left','right')]);base=j+f;target=brighten(base,6)
    train=[spectra(j[i],f[i],target[i],.2,3.8) for i in range(2)];hold=[spectra(j[i],f[i],target[i],4.65,8.35) for i in range(2)]
    config={};rows=[];cases={'A_baseline':base,'B_EQ_reference':target};
    for name,ind,free in [('C_common_flow_only',False,False),('D_common_network',False,True),('E_register_network',True,True)]:
        ps=[fit([d],free) for d in train] if ind else [fit(train,free)]*2
        cases[name]=np.array([apply(p,j[i],f[i]) for i,p in enumerate(ps)])
        config[name]={}
        for i,p in enumerate(ps):
            b,d,dc=digital(p);assert np.max(abs(np.roots(d)))<1
            bb,aa=network(p);w=np.geomspace(.01,1e8,2000);h=np.polyval(bb,1j*w)/np.polyval(aa,1j*w);assert abs(h).max()<=1+1e-12
            config[name][('left','right')[i]]=dict(zip(['R1','R2','R12','tau1_s','tau2_s','jet_gain'],np.exp(p)))|{'unscaled_dc_fraction':dc,'max_unscaled_transfer':float(abs(h).max()),'max_digital_pole':float(max(abs(np.roots(d))))}
            for seg,data in [('train',train),('holdout',hold)]:
                e=errors(p,data[i]);rows.append(dict(case=name,hand=('left','right')[i],segment=seg,band_rmse_db=float(np.sqrt(np.mean(e**2))),max_abs_db=float(abs(e).max())))
    # A conservative bass variant of E, using half the normalized radiation correction.
    # This is a listening control, not a new network fit: two linear paths mixed coherently.
    cases['F_gentler_bass']=cases['E_register_network'].copy();cases['F_gentler_bass'][0]=.5*base[0]+.5*cases['E_register_network'][0]
    for name,y in cases.items():
        if name in config:continue
        for i in range(2):
            for seg,lo,hi in [('train',.2,3.8),('holdout',4.65,8.35)]:
                d=spectra(y[i],np.zeros_like(y[i]),target[i],lo,hi);e=10*np.log10((MASK@d[0]+d[3].max()*1e-10)/(d[3]+d[3].max()*1e-10));rows.append(dict(case=name,hand=('left','right')[i],segment=seg,band_rmse_db=float(np.sqrt(np.mean(e**2))),max_abs_db=float(abs(e).max())))
    for row in rows:
        y=cases[row['case']];i=('left','right').index(row['hand']);lo,hi=(.2,3.8) if row['segment']=='train' else (4.65,8.35)
        d=spectra(y[i],np.zeros_like(y[i]),target[i],lo,hi);e=10*np.log10((MASK@d[0]+d[3].max()*1e-10)/(d[3]+d[3].max()*1e-10))
        row['time_domain_rmse_db']=float(np.sqrt(np.mean(e**2)))
    def save(name,rows):
        with (a.out/name).open('w',newline='') as fp:w=csv.DictWriter(fp,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    save('fit.csv',rows);save('spectral.csv',[dict(case=k,hand=h,**metrics(x,SR)) for k,y in cases.items() for h,x in [('both',y.sum(axis=0)),('left',y[0]),('right',y[1])]])
    (a.out/'network_parameters.json').write_text(json.dumps(config,indent=2))
    order=['B_EQ_reference','D_common_network','E_register_network','F_gentler_bass'];dry=[np.column_stack([cases[k].sum(axis=0)]*2) for k in order];wet=[np.column_stack([sum(fftconvolve(cases[k][i],response(i,ch)) for i in range(2)) for ch in range(2)]) for k in order];gain=.9/max(abs(x).max() for x in dry+wet)
    for mode,xs in [('dry',dry),('room',wet)]:
        joined=np.concatenate([x for i,y in enumerate(xs) for x in ([np.zeros((round(.65*SR),2)),y] if i else [y])]);write(a.out/f'{mode}_comparison.wav',SR,np.rint(joined*gain*32767).astype(np.int16))
    (a.out/'listening.json').write_text(json.dumps(dict(order=order,gain=gain,room_seconds=len(wet[0])/SR,dry_seconds=len(dry[0])/SR,gap_seconds=.65),indent=2))
    print(*rows,sep='\n')
if __name__=='__main__':main()
