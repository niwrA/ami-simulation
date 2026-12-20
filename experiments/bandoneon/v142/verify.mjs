import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
import {lookup,direct} from './face_integrals.mjs';
import {simulate} from './face_pressure.mjs';
import {simulate as legacy} from '../v139/coupled_midpoint.mjs';
let maxError=[0,0,0],maxRelative=[0,0,0];
for(let i=0;i<257;i++){
 const r=Math.exp(Math.log(.001)+i/256*Math.log(10000));
 const x=lookup(r),ref=direct(r,8192);
 for(let j=0;j<3;j++){maxError[j]=Math.max(maxError[j],Math.abs(x[j]-ref[j]));maxRelative[j]=Math.max(maxRelative[j],Math.abs(x[j]-ref[j])/Math.max(1e-9,Math.abs(ref[j])));}
 assert(x[0]>=0 && x[1]<0);
 // A2 is the analytical integral of (r+y)*ln(y/(r+y))/pi.
 const closed=((-.5*r+.5*r*r*Math.log(r)-.5*(1+r)**2*Math.log1p(r))/Math.PI);
 assert(Math.abs(ref[1]-closed)<1e-9);
}
assert(maxError[0]<1e-4 && maxError[1]<2e-4 && maxRelative[1]<2e-5 && maxError[2]===0);
const D=JSON.parse(readFileSync(new URL('../v134/d2_parameters.json',import.meta.url),'utf8'));
const fs=96000,opts={duration:.15};
const a=legacy(D,'B',fs,650,350,opts),b=simulate(D,'B',fs,650,350,{...opts,variant:'legacy',face:'legacy'});
const errors={};for(const key of ['mom0','mom1','out','xx0','xx1','pressure']){
 errors[key]=0;for(let i=0;i<a[key].length;i++)errors[key]=Math.max(errors[key],Math.abs(a[key][i]-b[key][i]));
 assert(errors[key]<1e-12);
}
const runs=[];
for(const variant of ['legacy','hybrid'])for(const face of ['steady','full','relative']){
 const s=simulate(D,'B',fs,650,350,{...opts,variant,face});
 assert(s.solver.maxUpdate<s.solver.tol);assert(Math.abs(s.energy.wholeRunResidual)<1e-9);
 runs.push({variant,face,solver:s.solver,energyResidual:s.energy.wholeRunResidual,faceDiagnostics:s.faceDiagnostics});
}
console.log(JSON.stringify({quadratureCases:257,maxError,maxRelative,legacyWaveformMaxAbsoluteDifference:errors,shortRuns:runs},null,2));
