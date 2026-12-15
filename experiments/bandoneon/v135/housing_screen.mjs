// v1.35: Diagnostic two-resonance housing transfer sensitivity, NOT a calibrated housing.
// Run from repository root: node experiments/bandoneon/v135/housing_screen.mjs
// Training: v134 B narrow edge loss, 650->350 Pa late. Only two published target peaks.
// Held-out pressure trajectory is synthetic, not an independent recording.
// No physical re-render or modification of F. No private reference data required.
import { readFileSync } from 'node:fs';
const dir = new URL('../v134/confirm/', import.meta.url);
function parse(s) {
  const ls = s.trim().split(/\r?\n/), h = ls.shift().split(',');
  return ls.map(l => Object.fromEntries(l.split(',').map((v,i)=>[h[i],v])));
}
const H = parse(readFileSync(new URL('harmonics.csv', dir), 'utf8'));
const S = parse(readFileSync(new URL('summary.csv', dir), 'utf8'));
const key = r => [r.founder,r.case,r.hi,r.lo,r.phase].join('/');
const groups = S.map(s => ({
  key:key(s), f0:+s.acoustic_f0,
  d:H.filter(h=>key(h)===key(s)).sort((a,b)=>+a.harmonic-+b.harmonic).map(h=>+h.relative_db),
  gate:s.gate
}));
if (groups.length!==32 || groups.some(g=>g.d.length!==64 || g.d.some(v=>!Number.isFinite(v)))) throw Error('Unexpected input');
const training = groups.find(g=>g.key==='B/edge_narrow/650/350/late');
const target = [0,-2.6], fc = [734.16,1615.152];
function predict(g,p) {
  const d=g.d.map((v,i)=>{
    const f=(i+1)*g.f0;
    let re=1,im=0;
    for(let j=0;j<2;j++){
      const x=p.q[j]*(f/fc[j]-fc[j]/f),a=10**(p.gain[j]/20)-1;
      re+=a/(1+x*x); im-=a*x/(1+x*x);
    }
    return v+10*Math.log10(re*re+im*im);
  });
  const max=Math.max(...d);
  return d.map(v=>v-max);
}
function score(d){return Math.sqrt(((d[9]-target[0])**2+(d[21]-target[1])**2)/2);}
const Q=[1,2,4,8], results=[];
for(const cap of [6,12,18,24]){
  let best=null;
  for(const q1 of Q)for(const q2 of Q)for(let a=0;a<=cap;a++)for(let b=0;b<=cap;b++){
    const p={q:[q1,q2],gain:[a,b]},d=predict(training,p),e=score(d);
    if(!best||e<best.e)best={p,e,h10:d[9],h22:d[21],maxH:d.indexOf(0)+1};
  }
  results.push({cap,...best,check:groups.map(g=>{
    const d=predict(g,best.p);
    return {key:g.key,gate:g.gate,h10:d[9],h22:d[21],maxH:d.indexOf(0)+1,
      err:g.key.endsWith('late')?score(d):null,base:g.key.endsWith('late')?score(g.d):null};
  })});
}
console.log(JSON.stringify({n:groups.length,baseline:score(training.d),results},null,2));
