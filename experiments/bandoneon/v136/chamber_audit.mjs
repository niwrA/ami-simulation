// v1.36: independently audit existing linear outlet chamber, not a full reed render.
// node experiments/bandoneon/v136/chamber_audit.mjs
import {readFileSync} from 'node:fs';
const D=JSON.parse(readFileSync(new URL('../v134/d2_parameters.json',import.meta.url),'utf8'));
const rho=1.2,c=343,R=1e5;
const rows=[],tests=[];
function gain(I,C,hz,fs=0){
  const w=2*Math.PI*hz;
  const sr=fs?fs*(1-Math.cos(w/fs)):0,si=fs?fs*Math.sin(w/fs):w;
  const re=1+R*C*sr+I*C*(sr*sr-si*si),im=R*C*si+2*I*C*sr*si;
  return -10*Math.log10(re*re+im*im);
}
function run(I,C,fs,hz,method){
  let p=0,q=0,dt=1/fs,s=0,z=0,err=0,n=0;
  for(let i=0;i<Math.round(fs*.6);i++){
    const t=(i+1)*dt,mid=t-dt/2,u=1e-5*Math.cos(2*Math.PI*hz*(method==='mid'?mid:t));
    let pn,qn;
    if(method==='mid'){
      const k=dt*R/(2*I)+dt*dt/(4*I*C);
      qn=((1-k)*q+dt/I*p+dt*dt/(2*I*C)*u)/(1+k);
      pn=p+dt/C*(u-(q+qn)/2);
      const energy=.5*C*(pn*pn-p*p)+.5*I*(qn*qn-q*q);
      const pm=(pn+p)/2,qm=(qn+q)/2;
      err=Math.max(err,Math.abs(energy-dt*(pm*u-R*qm*qm)));
    }else{
      qn=(q+dt/I*(p+dt/C*u))/(1+dt*R/I+dt*dt/(I*C));
      pn=p+dt/C*(u-qn);
    }
    p=pn;q=qn;
    if(t>.3){s+=q*Math.cos(2*Math.PI*hz*t);z+=q*Math.sin(2*Math.PI*hz*t);n++;}
  }
  return {fs,hz,method,db:20*Math.log10(2*Math.hypot(s,z)/n/1e-5),energyResidualJ:method==='mid'?err:null};
}
for(const [founder,x] of Object.entries(D.founders)){
  const V=D.chamber*x[8],A=D.port*x[9],C=V/(rho*c*c),a=Math.sqrt(A/Math.PI);
  for(const end of [0,.61,1.22]){
    const L=.008+end*a,I=rho*L/A,f=1/(2*Math.PI*Math.sqrt(I*C)),Q=Math.sqrt(I/C)/R;
    rows.push({founder,end,Vcm3:V*1e6,Amm2:A*1e6,Lmm:L*1000,f,Q,
      at1615:gain(I,C,1615.152),at1615_96:gain(I,C,1615.152,96000),at1615_192:gain(I,C,1615.152,192000),at734:gain(I,C,734.16)});
    if(end===0){
      for(const fs of [48000,96000,192000,384000]){
        for(const m of ['be','mid']){
          const t=run(I,C,fs,1615.152,m);
          if(m==='be' && Math.abs(t.db-gain(I,C,t.hz,fs))>.03)throw Error('BE mismatch');
          if(m==='mid' && t.energyResidualJ>1e-18)throw Error('midpoint energy mismatch');
          tests.push({founder,...t});
        }
      }
    }
  }
}
// External width bounds from Horniman M499a-1996 (not a 142-tone reference).
// Ideal rigid closed cavity half-wave; internal 180-240 mm is a scenario, not measured.
const housing={externalMm:[252,248],internalScenarioMm:[180,240],
  halfWaveHz:[c/(2*.24),c/(2*.18)]};
const crossNote=[38,40,41,43,45,69].map(midi=>{
  const f=440*2**((midi-69)/12);
  return {midi,f,harmonicNear734:Math.round(734.16/f),harmonicNear1615:Math.round(1615.152/f)};
});
console.log(JSON.stringify({rows,tests,housing,crossNote},null,2));
