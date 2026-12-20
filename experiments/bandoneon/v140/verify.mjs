import {readFileSync} from 'node:fs';
import {simulate} from './reciprocal_inertance.mjs';
import assert from 'node:assert/strict';
// Independent algebraic test of the discrete kinetic energy identity.
let worst=0,seed=15443;
const rand=()=>((seed=(1664525*seed+1013904223)>>>0)/2**32);
for(let i=0;i<10000;i++){
 const z0=(rand()-.5)*.004,z1=(rand()-.5)*.004,p0=(rand()-.5)*.2,p1=(rand()-.5)*.2;
 const b=z=>1e-5*(1+Math.sqrt(1+(z/.0001)**2));
 const b0=b(z0),b1=b(z1),q=.25*(b0+b1)*(p0+p1),F=-.25*(p0*p0+p1*p1)*(b1-b0)/(z1-z0);
 const dH=.5*(b1*p1*p1-b0*p0*p0),expected=q*(p1-p0)-F*(z1-z0);
 worst=Math.max(worst,Math.abs(dH-expected));assert(Math.abs(dH-expected)<1e-17);
 // The explicitly algebraic legacy force exchange is an identity, not fluid validation.
 const coef=1e7,vol=(rand()-.5)*1e-4,v=(rand()-.5)*2,
 jf=-coef*vol*Math.abs(vol),pEmp=-coef*Math.abs(vol)*v;
 assert(Math.abs(jf*v-pEmp*vol)<1e-15);
}
const D=JSON.parse(readFileSync(new URL('../v134/d2_parameters.json',import.meta.url),'utf8'));
const rows=[];
for(const variant of ['paired','paired-no-empirical','paired-balanced-empirical']){
 const s=simulate(D,'B',96000,650,350,{variant,duration:.15});
 assert(s.solver.maxUpdate<s.solver.tol);assert(s.solver.maxEq<1e-8);
 assert(Math.abs(s.energy.wholeRunResidual)<1e-9);
 rows.push({variant,maxEq:s.solver.maxEq,energyResidual:s.energy.wholeRunResidual,geometryWork:s.energy.geometryWork,empiricalWork:s.energy.jetForceWork,reciprocalEmpiricalWork:s.energy.reciprocalEmpiricalWork});
}
console.log(JSON.stringify({algebraicTests:10000,worstAbsoluteIdentityResidual:worst,shortCoupledRuns:rows},null,2));
