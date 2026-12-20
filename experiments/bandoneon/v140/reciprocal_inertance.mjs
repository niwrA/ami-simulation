// v1.40: test a conservative generalized-coordinate inertance surrogate, NOT a derived open-jet law.
// Discrete gradient of H_j = b(z)*phi^2/2 (b=1/I, phi=I*q).
// Existing aerodynamic coefficients and chamber coupling are unchanged.
import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {resolve} from 'node:path';
import {analyze} from '../v139/coupled_midpoint.mjs';
function simulate(D,name,fs,hi,lo,{tol=1e-9,limit=40,duration=2.2,variant="paired"}={}){
 if(!["paired","paired-no-empirical","paired-balanced-empirical"].includes(variant))throw Error("unknown variant");
 const empirical=variant!=="paired-no-empirical", balanced=variant==="paired-balanced-empirical";
 const rho=1.2,mu=1.81e-5,dt=1/fs,H=dt/2,N=Math.round(duration*fs),n=16;
 const [plate0,root,tip,end,setting,path0,ep,Q,cham,port0]=D.founders[name],
 plate=plate0*.001,path=path0*.001,port=D.port*port0,C=D.chamber*cham/(rho*343**2),I=rho*.008/port,R=1e5,
 portLin=1+H*R/I+H*H/(I*C);
 const arr=n=>new Float64Array(n),x=arr(6),v=arr(6),k=arr(6),c=arr(6),area=arr(6),m=D.mass.flat(),
 q=arr(64),xm=arr(6),vm=arr(6),qm=arr(64),force=arr(6),jI=arr(64),jR=arr(64),jK=arr(64),jA=arr(64),oldI=arr(64),bavg=arr(64),b1=arr(64),bslope=arr(64),
 mom0=arr(N),mom1=arr(N),out=arr(N),xx0=arr(N),xx1=arr(N),pressure=arr(N),cells=[];
 for(let r=0;r<2;r++){const dx=D.length[r]/n,w=D.width[r];for(let j=0;j<n;j++){
  const P=D.shape_modes[r].map(z=>z[j]),s=(j+.5)/n;let gap=D.gap_root*root+(D.gap_tip*tip-D.gap_root*root)*s,width=2*dx;
  if(j===n-1){gap=(width*gap+w*D.gap_end*end)/(width+w);width+=w;}
  for(let side=0;side<2;side++){const sign=2*side-1,gbase=gap+sign*5e-6;cells.push({r,o:3*r,P,h:D.thickness[r][j],gbase,gpow:gbase**ep,width,sign,z0:D.rest[r]*setting*(D.rest_shape[r]===1?P[0]:s**D.rest_shape[r]),dx,w});}
 }for(let j=0;j<3;j++){const z=r*3+j;k[z]=m[z]*(2*Math.PI*D.frequencies[r][j])**2;c[z]=m[z]*2*Math.PI*D.frequencies[r][j]/Q;area[z]=j<2?w*dx*D.shape_modes[r][j].reduce((a,b)=>a+b,0):0;}}
 const ramp=(t,a,b)=>.5-.5*Math.cos(Math.PI*Math.min(1,Math.max(0,(t-a)/b)));
 const rootQ=(rhs,lin,quad)=>2*rhs/(lin+Math.sqrt(lin*lin+4*quad*Math.abs(rhs)));
 const scalar=(cell,X)=>cell.z0+cell.P[0]*X[cell.o]+cell.P[1]*X[cell.o+1]+cell.sign*cell.P[2]*X[cell.o+2];
 function inverseAt(cell,z){
  const sep=Math.max(0,z,-plate-z-cell.h),g=Math.pow(cell.gpow+Math.pow(sep,ep),1/ep);
  return cell.width*.5*g/(rho*path);
 }
 function inverseSlopeAt(cell,z){
  const sep=Math.max(0,z,-plate-z-cell.h),sgn=z>0?1:(-plate-z-cell.h>0?-1:0);
  const g=Math.pow(cell.gpow+Math.pow(sep,ep),1/ep);
  return cell.width*.5/(rho*path)*sgn*Math.pow(sep/g,ep-1);
 }
 function geometry(j,X,all=true){
  const cell=cells[j],{h,gbase,gpow,width}=cell,z=scalar(cell,X);
  const sep=Math.max(0,z,-plate-z-h),g=Math.pow(gpow+Math.pow(sep,ep),1/ep),A=width*.5*g,inert=rho*path/A;
  if(all){const overlap=Math.max(0,Math.min(0,z+h)-Math.max(-plate,z)),e=sep/(.5*gbase),cd=.75-.2*e*Math.exp(1-e);
   jI[j]=inert;jR[j]=12*mu*Math.max(gbase,overlap)/(width*.5*g**3);jA[j]=cd*A;jK[j]=rho/(2*jA[j]**2);}
  return inert;
 }
 function coefficients(j) {
  geometry(j,xm);
  const cell=cells[j],z0=scalar(cell,x),zm=scalar(cell,xm),dz=2*(zm-z0);
  const b0=1/oldI[j];b1[j]=inverseAt(cell,z0+dz);bavg[j]=.5*(b0+b1[j]);
  // use the analytical derivative near zero to avoid subtractive cancellation.
  bslope[j]=Math.abs(dz)>1e-11?(b1[j]-b0)/dz:inverseSlopeAt(cell,zm);
 }
 function geometryForce(j,flow){
  const phi0=oldI[j]*q[j],phi1=2*flow/bavg[j]-phi0;
  return -.25*(phi0*phi0+phi1*phi1)*bslope[j];
 }
 const empiricalCoefficient=(j,w,dx)=>empirical ? .32*w*dx*.25*rho/(jA[j]*jA[j]):0;
 let pu=0,pd=0,qi=0,qo=0,peak=0,energyErr=0,jetResidual=0,jetMax=0,stiffness=0,reverseSteps=0,
 iterations=0,maxIterations=0,maxUpdate=0,maxFixedEnergy=0,maxEq=0,geometryWork=0,geometryAbs=0,
 jetForceWork=0,reciprocalEmpiricalWork=0,sourceWork=0,inletLoss=0,outletLoss=0,jetLoss=0,reedLoss=0,closureLoss=0,energyResidualSum=0;
 for(let j=0;j<64;j++)oldI[j]=geometry(j,x,false);
 let finalEnergy=0;
 for(let i=0;i<N;i++){
  const t=(i+.5)*dt,p=hi*ramp(t,.005,.04)+(lo-hi)*ramp(t,.95,.35),
   lift=.004*ramp(t,.08,.008)*(1-ramp(t,1.95,.012)),slope=lift/.032,h0=.018*slope-.00015,h1=.030*slope-.00015,
   aa=Math.max(h0,0),bb=Math.max(h1,0),frac=h1>h0?(bb*bb-aa*aa)/(2*(h1-h0)):0,
   u=Math.min(1,(.010*(aa+bb)+2*.012*frac)/(.012*.010)),Ki=u>0?rho/(2*(.75*port*u)**2):0;
  if(u<=0){closureLoss+=.5*I*qi*qi;qi=0;}
  qm.set(q);vm.set(v);for(let j=0;j<6;j++)xm[j]=x[j]+H*v[j];
  let pum=pu,pdm=pd,qim=qi,qom=qo,dp=0,err=Infinity,iter=0,mm0=0,mm1=0;
  // Block Gauss-Seidel fixed-point iteration. On failure throw rather than silently accepting a lagged step.
  for(;iter<limit;iter++){
   let total=0;for(let j=0;j<64;j++)total+=qm[j];for(let j=0;j<6;j++)total-=area[j]*vm[j];
   const pUn=pum,pDn=pdm,qIn=qim,qOn=qom;
   qim=u>0?rootQ(qi+H/I*(p-pu+H/C*total),portLin,H*Ki/I):0;
   qom=(qo+H/I*(pd+H/C*total))/portLin;
   pum=pu+H/C*(qim-total);pdm=pd+H/C*(total-qom);dp=pum-pdm;
   err=Math.max(Math.abs(pum-pUn)/1000,Math.abs(pdm-pDn)/1000,Math.abs(qim-qIn)/.001,Math.abs(qom-qOn)/.001);
   force.fill(0);mm0=0;mm1=0;
   for(let j=0;j<64;j++){
    const {r,o,P,sign,dx,w}=cells[j];
    coefficients(j);
    const localv=P[0]*vm[o]+P[1]*vm[o+1]+sign*.5*P[2]*vm[o+2],coef=empiricalCoefficient(j,w,dx),
     old=qm[j],h=H*bavg[j],rhs=oldI[j]*q[j]*bavg[j]+h*dp;
    // Optional algebraic reciprocal pressure for the existing empirical force:
    // P_emp=-coef*abs(q)*localv, so P_emp*q == jf*localv.
    const lin=1+h*(jR[j]-(balanced?coef*localv*Math.sign(rhs):0));
    if(lin<=0)throw Error("nonmonotone local flow root");
    qm[j]=rootQ(rhs,lin,h*jK[j]);
    err=Math.max(err,Math.abs(qm[j]-old)/.00001);
    const jet=qm[j]/jA[j],jf=-coef*qm[j]*Math.abs(qm[j]),
     drag=-Math.sign(localv)*D.drag[r]*Math.max(0,Math.abs(localv)-D.threshold[r])**2*dx*.5;
    const f=jf+drag,gf=geometryForce(j,qm[j]);force[o]+=P[0]*(f+gf);force[o+1]+=P[1]*(f+gf);force[o+2]+=P[2]*sign*(.5*f+gf);
    const momentum=rho*qm[j]*Math.abs(jet);if(r===0)mm0+=momentum;else mm1+=momentum;
   }
   for(let j=0;j<6;j++){
    const old=vm[j],ox=xm[j],F=force[j]-area[j]*dp;
    vm[j]=(v[j]+H*(F-k[j]*x[j])/m[j])/(1+H*c[j]/m[j]+H*H*k[j]/m[j]);xm[j]=x[j]+H*vm[j];
    err=Math.max(err,Math.abs(vm[j]-old),Math.abs(xm[j]-ox)/.001);
   }
   if(err<tol)break;
  }
  if(!(err<tol))throw Error('midpoint iteration failed at step '+i+' t='+t+' error='+err);
  iterations+=iter+1;maxIterations=Math.max(maxIterations,iter+1);maxUpdate=Math.max(maxUpdate,err);
  // Re-evaluate the residual at the actual accepted midpoint, including updated geometry and force.
  let total=0;for(let j=0;j<64;j++)total+=qm[j];for(let j=0;j<6;j++)total-=area[j]*vm[j];
  let eq=Math.max(Math.abs(pum-pu-H/C*(qim-total))/1000,Math.abs(pdm-pd-H/C*(total-qom))/1000,
   Math.abs(qom-qo-H/I*(pdm-R*qom))/.001,u>0?Math.abs(qim-qi-H/I*(p-pum-R*qim-Ki*qim*Math.abs(qim)))/.001:Math.abs(qim)/.001);
  force.fill(0);mm0=0;mm1=0;
  let jwork=0,dragwork=0,loss=0,jdelta=0,gdelta=0,rdelt=0,damp=0,jend=0,rend=0;
  for(let j=0;j<64;j++){
   const {r,o,P,sign,dx,w}=cells[j];
   coefficients(j);
   const flow=qm[j],jet=flow/jA[j],coef=empiricalCoefficient(j,w,dx),jf=-coef*flow*Math.abs(flow),
    localv=P[0]*vm[o]+P[1]*vm[o+1]+sign*.5*P[2]*vm[o+2],
    geomv=P[0]*vm[o]+P[1]*vm[o+1]+sign*P[2]*vm[o+2],
    pEmp=balanced?-coef*Math.abs(flow)*localv:0,
    drag=-Math.sign(localv)*D.drag[r]*Math.max(0,Math.abs(localv)-D.threshold[r])**2*dx*.5;
   const phi0=oldI[j]*q[j],phi1=2*flow/bavg[j]-phi0;
   eq=Math.max(eq,Math.abs(flow-bavg[j]*(phi0+H*(dp-jR[j]*flow-jK[j]*flow*Math.abs(flow)-pEmp)))/.00001);
   const f=jf+drag,gf=geometryForce(j,flow);force[o]+=P[0]*(f+gf);force[o+1]+=P[1]*(f+gf);force[o+2]+=P[2]*sign*(.5*f+gf);
   const gw=dt*gf*geomv,ew=dt*pEmp*flow;
   jwork+=dt*jf*localv;reciprocalEmpiricalWork+=ew;gdelta+=gw;geometryAbs+=Math.abs(gw);
   dragwork-=dt*drag*localv;loss+=dt*(jR[j]*flow**2+jK[j]*Math.abs(flow)**3);
   const q1=b1[j]*phi1,de=.5*(b1[j]*phi1*phi1-phi0*phi0/oldI[j]);
   jetResidual=Math.max(jetResidual,Math.abs(de-dt*(dp*flow-jR[j]*flow**2-jK[j]*Math.abs(flow)**3-pEmp*flow)+gw));jdelta+=de;
   if(q1*q[j]<0)reverseSteps++;q[j]=q1;oldI[j]=1/b1[j];jend+=.5*oldI[j]*q1*q1;
   jetMax=Math.max(jetMax,Math.abs(q1));stiffness=Math.max(stiffness,dt*(jR[j]+2*jK[j]*Math.abs(flow))*bavg[j]);
   const momentum=rho*flow*Math.abs(jet);if(r===0)mm0+=momentum;else mm1+=momentum;
  }
  for(let j=0;j<6;j++){
   const F=force[j]-area[j]*dp;
   eq=Math.max(eq,Math.abs(vm[j]-v[j]-H*(F-k[j]*xm[j]-c[j]*vm[j])/m[j]),Math.abs(xm[j]-x[j]-H*vm[j])/.001);
   const v1=2*vm[j]-v[j],x1=2*xm[j]-x[j];
   rdelt+=.5*m[j]*(v1*v1-v[j]*v[j])+.5*k[j]*(x1*x1-x[j]*x[j]);damp+=dt*c[j]*vm[j]**2;
   x[j]=x1;v[j]=v1;rend+=.5*m[j]*v1*v1+.5*k[j]*x1*x1;peak=Math.max(peak,Math.abs(x1)/D.length[Math.floor(j/3)]);
  }
  maxEq=Math.max(maxEq,eq);
  const pu1=2*pum-pu,pd1=2*pdm-pd,qi1=2*qim-qi,qo1=2*qom-qo,
   dC=.5*C*(pu1**2-pu**2+pd1**2-pd**2),dI=.5*I*(qi1**2-qi**2+qo1**2-qo**2),
   s=dt*p*qim,il=dt*(R*qim**2+Ki*Math.abs(qim)**3),ol=dt*R*qom**2;
  energyErr=Math.max(energyErr,Math.abs(.5*C*(pd1**2-pd**2)+.5*I*(qo1**2-qo**2)-dt*(pdm*total-R*qom**2)));
  const residual=dC+dI+jdelta+rdelt-(s-il-ol-loss-damp-dragwork+(balanced?0:jwork));
  maxFixedEnergy=Math.max(maxFixedEnergy,Math.abs(residual));energyResidualSum+=residual;
  geometryWork+=gdelta;jetForceWork+=jwork;sourceWork+=s;inletLoss+=il;outletLoss+=ol;jetLoss+=loss;reedLoss+=damp+dragwork;
  pu=pu1;pd=pd1;qi=qi1;qo=qo1;
  finalEnergy=.5*C*(pu**2+pd**2)+.5*I*(qi**2+qo**2)+jend+rend;
  mom0[i]=mm0;mom1[i]=mm1;out[i]=qom;xx0[i]=xm[0];xx1[i]=xm[3];pressure[i]=dp;
  if(!Number.isFinite(peak+finalEnergy))throw Error('nonfinite');
 }
 const energy={sourceWork,inletLoss,outletLoss,jetLoss,reedLoss,jetForceWork,reciprocalEmpiricalWork,closureLoss,geometryWork,geometryAbs,finalEnergy,energyResidualSum,
  maxFixedEnergy,wholeRunResidual:finalEnergy-(sourceWork-inletLoss-outletLoss-jetLoss-reedLoss+jetForceWork-reciprocalEmpiricalWork-closureLoss)};
 return {fs,peak,energyErr,jetResidual,jetMax,stiffness,reverseSteps,mom0,mom1,out,xx0,xx1,pressure,solver:{tol,maxIterations,meanIterations:iterations/N,maxUpdate,maxEq,N},energy};
}

function oscillationDiagnostics(D,s){
 const fs=s.fs, windows=[[.50,.75],[1.65,1.90]];
 function stats(a,t0,t1){let n=0,sum=0,sq=0,mi=Infinity,ma=-Infinity;for(let i=Math.round(t0*fs);i<Math.round(t1*fs);i++){
  const z=a[i];n++;sum+=z;sq+=z*z;mi=Math.min(mi,z);ma=Math.max(ma,z);}
  return {meanMm:1000*sum/n,rmsACMm:1000*Math.sqrt(Math.max(0,sq/n-(sum/n)**2)),peakToPeakMm:1000*(ma-mi)};
 }
 const rows=windows.map(([a,b])=>({lower:stats(s.xx0,a,b),upper:stats(s.xx1,a,b)}));
 // 20ms window, 5ms hop. Lower-reed RMS, 3 consecutive frames above 10%/50% early sustained level.
 const early=rows[0].lower.rmsACMm,attack={earlyRmsMm:early};
 for(const frac of [.1,.5]){let run=0,time=null;for(let t=.08;t<.5;t+=.005){
  const rms=stats(s.xx0,t,t+.02).rmsACMm;
  if(rms>early*frac && early>.01)run++;else run=0;
  if(run===3){time=t;break;}
 }attack[frac===.1?"threshold10TimeS":"threshold50TimeS"]=time;}
 return {rows,attack};
}
function annotateRows(D,rows){
 return rows.map(r=>{
  const lowerHz=73.416*2**(r.mechanicalCents/1200),upperHz=2*lowerHz+r.octaveHz;
  const bounds=(freq,nom)=>freq<.85*nom+.5||freq>1.15*nom-.5;
  const lowerNearSearchBoundary=bounds(lowerHz,D.frequencies[0][0]),upperNearSearchBoundary=bounds(upperHz,D.frequencies[1][0]);
  const nominalHarmonicComparisonValid=!lowerNearSearchBoundary&&!upperNearSearchBoundary&&Math.abs(lowerHz/73.416-1)<=.025&&Math.abs(r.octaveHz)<1;
  return {...r,lowerHz,upperHz,lowerNearSearchBoundary,upperNearSearchBoundary,nominalHarmonicComparisonValid};
 });
}
export {simulate,oscillationDiagnostics,annotateRows};
if(process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url)){
 const D=JSON.parse(readFileSync(new URL('../v134/d2_parameters.json',import.meta.url),'utf8'));
 const [variant='paired',name='B',rate='96000',high='650',low='350',duration='2.2']=process.argv.slice(2);
 const fs=Number(rate),hi=Number(high),lo=Number(low),s=simulate(D,name,fs,hi,lo,{variant,duration:Number(duration)});
 const full=Number(duration)>=1.91;
 console.log(JSON.stringify({variant,name,fs,hi,lo,solver:s.solver,energy:s.energy,rows:full?annotateRows(D,analyze(D,s)):[],oscillation:full?oscillationDiagnostics(D,s):null},null,2));
}
