import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
import {simulate} from './open_flow.mjs';
import {simulate as legacy} from '../v139/coupled_midpoint.mjs';
const D=JSON.parse(readFileSync(new URL('../v134/d2_parameters.json',import.meta.url),'utf8'));
const fs=96000,opts={duration:.15};
const a=legacy(D,'B',fs,650,350,opts),b=simulate(D,'B',fs,650,350,{...opts,variant:'legacy'});
const errors={};for(const key of ['mom0','mom1','out','xx0','xx1','pressure']){
 errors[key]=0;for(let i=0;i<a[key].length;i++)errors[key]=Math.max(errors[key],Math.abs(a[key][i]-b[key][i]));
 assert(errors[key]<1e-12);
}
const runs=[];for(const variant of ['access','hybrid','rest-matched']){
 const s=simulate(D,'B',fs,650,350,{...opts,variant});
 assert(s.geometry.minInertance>0);
 assert(s.solver.maxUpdate<s.solver.tol);assert(Math.abs(s.energy.wholeRunResidual)<1e-9);
 const ratios=s.geometry.restInertance.map((x,j)=>x/b.geometry.restInertance[j]);
 if(variant==='rest-matched')for(const v of ratios)assert(Math.abs(v-1)<1e-12);
 runs.push({variant,minRestRatio:Math.min(...ratios),maxRestRatio:Math.max(...ratios),solver:s.solver,energyResidual:s.energy.wholeRunResidual});
}
console.log(JSON.stringify({legacyShortWaveformMaxAbsoluteDifference:errors,shortRuns:runs},null,2));
