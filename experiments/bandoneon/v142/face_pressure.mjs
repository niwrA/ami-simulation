// v1.42: local integrated face pressure screening with same-time force and flow.
// Isolated from v1.39: same coherent solver, pressure force, acoustic proxy and loss laws.
// Upstream slit potential-flow approximation inspired by Ricot et al. (2005), Eq. 5.
import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {resolve} from 'node:path';
import {lookup} from './face_integrals.mjs';
import {analyze} from '../v139/coupled_midpoint.mjs';
import {oscillationDiagnostics,annotateRows} from '../v140/reciprocal_inertance.mjs';
function simulate(D,name,fs,hi,lo,{tol=1e-9,limit=40,duration=2.2,variant="legacy",reach=1,face="full"}={}){
 if(!["legacy","access","hybrid","rest-matched"].includes(variant)||!(reach>0))throw Error("invalid variant/reach");
 if(!["legacy","steady","full","relative"].includes(face))throw Error("invalid face law");
 const rho=1.2,mu=1.81e-5,dt=1/fs,H=dt/2,N=Math.round(duration*fs),n=16;
 const [plate0,root,tip,end,setting,path0,ep,Q,cham,port0]=D.founders[name],
 plate=plate0*.001,path=path0*.001,port=D.port*port0,C=D.chamber*cham/(rho*343**2),I=rho*.008/port,R=1e5,
 portLin=1+H*R/I+H*H/(I*C);
 const arr=n=>new Float64Array(n),x=arr(6),v=arr(6),k=arr(6),c=arr(6),area=arr(6),m=D.mass.flat(),
 q=arr(64),xm=arr(6),vm=arr(6),qm=arr(64),force=arr(6),jI=arr(64),jR=arr(64),jK=arr(64),jA=arr(64),oldI=arr(64),restScale=arr(64),jG=arr(64),jDG=arr(64),jF1=arr(64),jF2=arr(64),jF3=arr(64),
 mom0=arr(N),mom1=arr(N),out=arr(N),xx0=arr(N),xx1=arr(N),pressure=arr(N),cells=[];
 for(let r=0;r<2;r++){const dx=D.length[r]/n,w=D.width[r];for(let j=0;j<n;j++){
  const P=D.shape_modes[r].map(z=>z[j]),s=(j+.5)/n;let gap=D.gap_root*root+(D.gap_tip*tip-D.gap_root*root)*s,width=2*dx;
  if(j===n-1){gap=(width*gap+w*D.gap_end*end)/(width+w);width+=w;}
  for(let side=0;side<2;side++){const sign=2*side-1,gbase=gap+sign*5e-6;cells.push({r,o:3*r,P,h:D.thickness[r][j],gbase,gpow:gbase**ep,width,sign,z0:D.rest[r]*setting*(D.rest_shape[r]===1?P[0]:s**D.rest_shape[r]),dx,w});}
 }for(let j=0;j<3;j++){const z=r*3+j;k[z]=m[z]*(2*Math.PI*D.frequencies[r][j])**2;c[z]=m[z]*2*Math.PI*D.frequencies[r][j]/Q;area[z]=j<2?w*dx*D.shape_modes[r][j].reduce((a,b)=>a+b,0):0;}}
 const ramp=(t,a,b)=>.5-.5*Math.cos(Math.PI*Math.min(1,Math.max(0,(t-a)/b)));
 const rootQ=(rhs,lin,quad)=>2*rhs/(lin+Math.sqrt(lin*lin+4*quad*Math.abs(rhs)));
 // Finite-reach regularization log1p(2L/g) is a positive surrogate for the far-field
 // logarithm ln(2L/g). Effective width = half cell width from the inherited geometry.
 const L=reach*path;
 function apertureInertance(g,overlap,width,scale=1){
  const legacy=rho*path/(width*.5*g),access=rho*Math.log1p(2*L/g)/(Math.PI*width*.5),
   hybrid=access+rho*overlap/(width*.5*g);
  return variant==="legacy"?legacy:variant==="access"?access:variant==="hybrid"?hybrid:scale*hybrid;
 }
 function geometry(j,X,all=true){
  const {P,h,gbase,gpow,width,sign,z0,o}=cells[j],z=z0+P[0]*X[o]+P[1]*X[o+1]+sign*P[2]*X[o+2],
  sep=Math.max(0,z,-plate-z-h),g=Math.pow(gpow+Math.pow(sep,ep),1/ep),A=width*.5*g,
  overlap=Math.max(0,Math.min(0,z+h)-Math.max(-plate,z)),inert=apertureInertance(g,overlap,width,restScale[j]);
  if(all){const e=sep/(.5*gbase),cd=.75-.2*e*Math.exp(1-e);
   jG[j]=g;jDG[j]=Math.pow(sep/g,ep-1)*(z>0?1:(-plate-z-h>0?-1:0));
   if(face!=="legacy"){const a=lookup(g/(cells[j].w*.5));jF1[j]=a[0];jF2[j]=a[1];jF3[j]=a[2];}
   jI[j]=inert;jR[j]=12*mu*Math.max(gbase,overlap)/(width*.5*g**3);jA[j]=cd*A;jK[j]=rho/(2*jA[j]**2);}
  return inert;
 }
 // The original bulk pressure force -area*dp remains in the integrator.
 // Express the trial total face force as a correction to that bulk load.
 // Each side represents a half-width face patch; mode torsion uses its center.
 function faceForce(j,flow,dp,gspeed,dtHalf,oldFlow){
  const cell=cells[j],{w,dx,width}=cell,W=width*.5,a=w*.5,patch=w*dx*.5,g=jG[j],
   qd=(flow-oldFlow)/dtHalf,U=flow/(W*g),Ud=(qd/W-U*gspeed)/g;
  if(face==="legacy"){const jet=flow/jA[j];return -.32*w*dx*.25*rho*jet*Math.abs(jet);}
  const dyn=.5*rho*U*Math.abs(U),steady=dyn*(1-jF1[j]),
   vterm=-rho*a*jF2[j]*Ud,qterm=rho*jF3[j]*qd/W;
  // "relative": compare to the predicted upstream pressure at the same slit,
  // then add just the local difference to actual bulk dp. This is a hypothesis.
  const ref=dyn+rho*Math.log1p(2*L/g)/(Math.PI*W)*qd;
  const P=face==="steady"?steady:face==="full"?steady+vterm+qterm:dp+steady+vterm+qterm-ref;
  return patch*(dp-P);
 }
 const staticRatios=[],restInertance=[];
 for(let j=0;j<64;j++){
  const {z0:z,h,gpow,width}=cells[j],sep=Math.max(0,z,-plate-z-h),g=Math.pow(gpow+sep**ep,1/ep),overlap=Math.max(0,Math.min(0,z+h)-Math.max(-plate,z));
  const legacy=rho*path/(width*.5*g),access=rho*Math.log1p(2*L/g)/(Math.PI*width*.5),
   hybrid=access+rho*overlap/(width*.5*g);
  restScale[j]=legacy/hybrid;
  staticRatios.push({cell:j,gapMm:g*1000,overlapMm:overlap*1000,accessToLegacy:access/legacy,hybridToLegacy:hybrid/legacy,restMatchScale:restScale[j]});
  restInertance.push(apertureInertance(g,overlap,width,restScale[j]));
 }
 let minInertance=Infinity,maxInertance=0,reverseSamples=0,minRatio=Infinity,maxRatio=0,maxFaceCorrection=0;
 let pu=0,pd=0,qi=0,qo=0,peak=0,energyErr=0,jetResidual=0,jetMax=0,stiffness=0,reverseSteps=0,
 iterations=0,maxIterations=0,maxUpdate=0,maxFixedEnergy=0,maxEq=0,geometryWork=0,geometryAbs=0,
 jetForceWork=0,sourceWork=0,inletLoss=0,outletLoss=0,jetLoss=0,reedLoss=0,closureLoss=0,energyResidualSum=0;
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
    geometry(j,xm);
    const old=qm[j],h=H/jI[j];qm[j]=rootQ(q[j]+h*dp,1+h*jR[j],h*jK[j]);
    err=Math.max(err,Math.abs(qm[j]-old)/.00001);
    const jet=qm[j]/jA[j],gspeed=jDG[j]*(P[0]*vm[o]+P[1]*vm[o+1]+sign*P[2]*vm[o+2]),
     jf=faceForce(j,qm[j],dp,gspeed,H,q[j]),
     localv=P[0]*vm[o]+P[1]*vm[o+1]+sign*.5*P[2]*vm[o+2],
     drag=-Math.sign(localv)*D.drag[r]*Math.max(0,Math.abs(localv)-D.threshold[r])**2*dx*.5;
    const f=jf+drag;force[o]+=P[0]*f;force[o+1]+=P[1]*f;force[o+2]+=P[2]*f*sign*.5;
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
   geometry(j,xm);
   minInertance=Math.min(minInertance,jI[j]);maxInertance=Math.max(maxInertance,jI[j]);
   const flow=qm[j],jet=flow/jA[j],gspeed=jDG[j]*(P[0]*vm[o]+P[1]*vm[o+1]+sign*P[2]*vm[o+2]),
    jf=faceForce(j,flow,dp,gspeed,H,q[j]),
    localv=P[0]*vm[o]+P[1]*vm[o+1]+sign*.5*P[2]*vm[o+2],
    drag=-Math.sign(localv)*D.drag[r]*Math.max(0,Math.abs(localv)-D.threshold[r])**2*dx*.5;
   if(flow<0)reverseSamples++;
   minRatio=Math.min(minRatio,jG[j]/(w*.5));maxRatio=Math.max(maxRatio,jG[j]/(w*.5));maxFaceCorrection=Math.max(maxFaceCorrection,Math.abs(jf/(w*dx*.5)));
   eq=Math.max(eq,Math.abs(flow-q[j]-H/jI[j]*(dp-jR[j]*flow-jK[j]*flow*Math.abs(flow)))/.00001);
   const f=jf+drag;force[o]+=P[0]*f;force[o+1]+=P[1]*f;force[o+2]+=P[2]*f*sign*.5;
   jwork+=dt*jf*localv;dragwork-=dt*drag*localv;loss+=dt*(jR[j]*flow**2+jK[j]*Math.abs(flow)**3);
   const q1=2*flow-q[j],de=.5*jI[j]*(q1*q1-q[j]*q[j]);
   jetResidual=Math.max(jetResidual,Math.abs(de-dt*(dp*flow-jR[j]*flow**2-jK[j]*Math.abs(flow)**3)));jdelta+=de;
   if(q1*q[j]<0)reverseSteps++;q[j]=q1;jetMax=Math.max(jetMax,Math.abs(q1));stiffness=Math.max(stiffness,dt*(jR[j]+2*jK[j]*Math.abs(flow))/jI[j]);
   const momentum=rho*flow*Math.abs(jet);if(r===0)mm0+=momentum;else mm1+=momentum;
  }
  for(let j=0;j<6;j++){
   const F=force[j]-area[j]*dp;
   eq=Math.max(eq,Math.abs(vm[j]-v[j]-H*(F-k[j]*xm[j]-c[j]*vm[j])/m[j]),Math.abs(xm[j]-x[j]-H*vm[j])/.001);
   const v1=2*vm[j]-v[j],x1=2*xm[j]-x[j];
   rdelt+=.5*m[j]*(v1*v1-v[j]*v[j])+.5*k[j]*(x1*x1-x[j]*x[j]);damp+=dt*c[j]*vm[j]**2;
   x[j]=x1;v[j]=v1;rend+=.5*m[j]*v1*v1+.5*k[j]*x1*x1;peak=Math.max(peak,Math.abs(x1)/D.length[Math.floor(j/3)]);
  }
  // Recover old flow from midpoint and new endpoint; audit changing local inertance explicitly.
  for(let j=0;j<64;j++){const I1=geometry(j,x,false),q0=2*qm[j]-q[j];gdelta+=.5*((I1-jI[j])*q[j]**2-(oldI[j]-jI[j])*q0**2);oldI[j]=I1;jend+=.5*I1*q[j]**2;}
  maxEq=Math.max(maxEq,eq);
  const pu1=2*pum-pu,pd1=2*pdm-pd,qi1=2*qim-qi,qo1=2*qom-qo,
   dC=.5*C*(pu1**2-pu**2+pd1**2-pd**2),dI=.5*I*(qi1**2-qi**2+qo1**2-qo**2),
   s=dt*p*qim,il=dt*(R*qim**2+Ki*Math.abs(qim)**3),ol=dt*R*qom**2;
  energyErr=Math.max(energyErr,Math.abs(.5*C*(pd1**2-pd**2)+.5*I*(qo1**2-qo**2)-dt*(pdm*total-R*qom**2)));
  const residual=dC+dI+jdelta+rdelt-(s-il-ol-loss-damp-dragwork+jwork);
  maxFixedEnergy=Math.max(maxFixedEnergy,Math.abs(residual));energyResidualSum+=residual;
  geometryWork+=gdelta;geometryAbs+=Math.abs(gdelta);jetForceWork+=jwork;sourceWork+=s;inletLoss+=il;outletLoss+=ol;jetLoss+=loss;reedLoss+=damp+dragwork;
  pu=pu1;pd=pd1;qi=qi1;qo=qo1;
  finalEnergy=.5*C*(pu**2+pd**2)+.5*I*(qi**2+qo**2)+jend+rend;
  mom0[i]=mm0;mom1[i]=mm1;out[i]=qom;xx0[i]=xm[0];xx1[i]=xm[3];pressure[i]=dp;
  if(!Number.isFinite(peak+finalEnergy))throw Error('nonfinite');
 }
 const energy={sourceWork,inletLoss,outletLoss,jetLoss,reedLoss,jetForceWork,closureLoss,geometryWork,geometryAbs,finalEnergy,energyResidualSum,
  maxFixedEnergy,wholeRunResidual:finalEnergy-(sourceWork-inletLoss-outletLoss-jetLoss-reedLoss+jetForceWork-closureLoss+geometryWork)};
 return {fs,peak,energyErr,jetResidual,jetMax,stiffness,reverseSteps,mom0,mom1,out,xx0,xx1,pressure,solver:{tol,maxIterations,meanIterations:iterations/N,maxUpdate,maxEq,N},energy,geometry:{L,staticRatios,restInertance,minInertance,maxInertance},faceDiagnostics:{face,reverseFraction:reverseSamples/(64*N),minRatio,maxRatio,maxFaceCorrectionPa:maxFaceCorrection}};
}

export {simulate};
if(process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url)){
 const D=JSON.parse(readFileSync(new URL('../v134/d2_parameters.json',import.meta.url),'utf8'));
 const [face='full',variant='legacy',name='B',rate='192000',high='650',low='350',duration='2.2']=process.argv.slice(2);
 const fs=Number(rate),hi=Number(high),lo=Number(low),s=simulate(D,name,fs,hi,lo,{variant,face,duration:Number(duration)});
 const full=Number(duration)>=1.91;
 console.log(JSON.stringify({face,variant,name,fs,hi,lo,solver:s.solver,energy:s.energy,faceDiagnostics:s.faceDiagnostics,rows:full?annotateRows(D,analyze(D,s)):[],oscillation:full?oscillationDiagnostics(D,s):null},null,2));
}
