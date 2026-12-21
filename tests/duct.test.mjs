import test from 'node:test';
import assert from 'node:assert/strict';
import {makeDuct as uniform} from '../experiments/bandoneon/v143/duct.mjs';
import {makeDuct as housing} from '../experiments/bandoneon/v145/expanding_duct.mjs';

const dt=1/192000,H=dt/2,C=18.34549e-6/(1.2*343**2),I=73.1563,R=100000;
const close=(a,b,tol)=>assert.ok(Math.abs(a-b)<=tol, `${a} vs ${b}, tolerance ${tol}`);

test('one-cell uniform duct equals the analytical midpoint lumped equations',()=>{
  const d=uniform({C,I,R,L:.16,N:1,H});
  let p=0,q=0;
  for(let k=0;k<200;k++){
    const s=1e-4*Math.sin(2*Math.PI*734*k*dt);
    const pm=(p+H/C*(s-q/(1+H*R/I)))/(1+H*H/(C*I*(1+H*R/I)));
    const qm=(q+H/I*pm)/(1+H*R/I);
    d.solve(s,0);
    close(d.pm[0],pm,1e-9); close(d.qm[0],qm,1e-13);
    const budget=d.advance(s,0,dt);
    assert.ok(budget.error < 1e-12 && budget.eq < 1e-10);
    p=2*pm-p; q=2*qm-q;
  }
});

for(const [name,duct] of [
  ['uniform',()=>uniform({C,I,R,L:.16,N:12,H,sites:[0,6]})],
  ['housing',()=>housing({C,I,R,L:.04,N:8,H,sites:[0,4],housingLength:.08,housingCells:16,areaRatio:2,ports:4,exitLossCoefficient:1,junctionNeck:true})]
]) {
  test(`${name} passive network energy and free decay`,()=>{
    const d=duct();
    let lastEnergy=0,work=0,loss=0;
    for(let k=0;k<2000;k++){
      const s=k<500?1e-4*Math.sin(2*Math.PI*734*k*dt):0;
      // The expanding model's midpoint nonlinear outlet solve converges
      // via repeated pressure solves (the coupled solver does the same).
      let change=Infinity;
      for(let j=0;j<100 && change>1e-12;j++) change=d.solve(s,0);
      assert.ok(change<=1e-12);
      const delivered=dt*d.pm[0]*s;
      const b=d.advance(s,0,dt);
      assert.ok(Number.isFinite(b.energy) && b.energy>=0 && b.loss>=0);
      assert.ok(b.error<1e-12 && b.eq<1e-9);
      if(k>=500) assert.ok(b.energy<=lastEnergy+1e-12);
      work+=delivered;loss+=b.loss;lastEnergy=b.energy;
    }
    assert.ok(work>0 && loss>0);
    close(work,loss+lastEnergy,1e-10);
  });
}
