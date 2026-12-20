// Positive-real series viscous impedance and shunt thermal admittance of a
// circular local air path, discretized with the same midpoint topology as v143.
import {readFileSync} from "node:fs";
const fit=JSON.parse(readFileSync(new URL("./pipe_fit.json",import.meta.url),"utf8"));
import {makeDuct as oldDuct} from "../v143/duct.mjs";
export function makeDuct(opts){
 const {C,I,R,rho=1.2,c=343,mu=1.81e-5,L,N,H,loss='thermal',sites=[0,0],exitLossCoefficient=0}=opts;
 if(['viscous','none'].includes(loss)) {if(exitLossCoefficient)throw Error('quadratic exit requires new line model');return oldDuct(opts);}
 if(!['thermal','dynamic-viscous'].includes(loss)) throw Error('bad loss');
 if(N<2||!Number.isInteger(N)||!(L>0)||sites.some(s=>!Number.isInteger(s)||s<0||s>=N))throw Error('bad geometry');
 if(!(exitLossCoefficient>=0))throw Error('bad exit loss coefficient');
 const outletArea=rho*.008/I,Kexit=exitLossCoefficient*rho/(2*outletArea**2);
 const gamma=1.4,alpha=2.15e-5,V=C*rho*c*c,A=V/L,dx=L/N,cc=C/N,rad2=A/Math.PI,nu=mu/rho;
 const viscScale=mu*dx/(A*rad2),thermScale=cc*(gamma-1)*alpha/rad2,Rdc=8*viscScale;
 function memory(spec,scale,diff,cells){
  const rates=spec.rates.map(x=>x*diff/rad2),w=spec.weights.map(x=>x*scale),m=w.length;
  const frac=rates.map(x=>1/(1+H*x)),coef=w.map((x,k)=>x*frac[k]),step=rates.map((x,k)=>2*H*x*frac[k]),
   storage=w.map((x,k)=>x/(2*rates[k])),z=new Float64Array(cells*m);
  const sum=coef.reduce((x,y)=>x+y,0);
  function history(j){let b=0;for(let k=0,o=j*m;k<m;k++)b+=coef[k]*z[o+k];return b;}
  function advance(j,x,dt){
   let loss=0,delta=0,energy=0,flow=0;
   for(let k=0,o=j*m;k<m;k++){
    const i=o+k,old=z[i],d=x-old,f=frac[k]*d,now=old+step[k]*d;
    flow+=w[k]*f;loss+=dt*w[k]*f*f;
    delta+=storage[k]*(now-old)*(now+old);energy+=storage[k]*now*now;z[i]=now;
   }
   return {loss,delta,energy,flow};
  }
  return {sum,history,advance,m};
 }
 const visc=memory(fit.viscous,viscScale,nu,N-1),
 therm=memory(loss==='thermal'?fit.thermal:{rates:[],weights:[]},thermScale,alpha,N);
 const vec=()=>new Float64Array(N),p=vec(),q=vec(),pm=vec(),qm=vec(),prev=vec(),a=vec(),b=vec(),inv=vec(),up=vec(),inert=vec(),resist=vec(),histV=vec(),histT=vec();
 for(let j=0;j<N;j++){
  inert[j]=j===N-1?I:rho*dx/A;resist[j]=j===N-1?R:Rdc;
  inv[j]=1/(1+H*(resist[j]+(j===N-1?0:visc.sum))/inert[j]);a[j]=H/inert[j]*inv[j];
 }
 if(Kexit)a[N-1]=0; // eliminate nonlinear outlet from pressure matrix
 const h=H/cc,diag=vec(),upper=vec(),response=vec();
 for(let j=0;j<N;j++){
  const lower=j?-h*a[j-1]:0;diag[j]=1/(1+h*(therm.sum+a[j]+(j?a[j-1]:0))-(j?lower*upper[j-1]:0));
  upper[j]=j<N-1?-h*a[j]*diag[j]:0;
 }
 if(Kexit){response[N-1]=h*diag[N-1];for(let j=N-2;j>=0;j--)response[j]=-upper[j]*response[j+1];}
 let prepared=false;
 function solve(s0,s1){
  if(!prepared){
   for(let j=0;j<N;j++){
    histV[j]=j===N-1?0:visc.history(j);histT[j]=therm.history(j);
    b[j]=Kexit&&j===N-1?0:(q[j]+H/inert[j]*histV[j])*inv[j];
   }
   prepared=true;
  }
  for(let j=0;j<N;j++){
   const src=(j===sites[0]?s0:0)+(j===sites[1]?s1:0);
   const v=p[j]+h*(src+(j?b[j-1]:0)-b[j]+histT[j]);
   up[j]=(v+(j?h*a[j-1]*up[j-1]:0))*diag[j];
  }
  let err=0,exit=0;
  if(Kexit){
   const rhs=q[N-1]+H/I*up[N-1],lin=1+H/I*(R+response[N-1]),quad=H/I*Kexit;
   exit=2*rhs/(lin+Math.sqrt(lin*lin+4*quad*Math.abs(rhs)));
  }
  for(let j=N-1;j>=0;j--){
   pm[j]=up[j]-(j<N-1?upper[j]*(pm[j+1]+response[j+1]*exit):0)-response[j]*exit;
   err=Math.max(err,Math.abs(pm[j]-prev[j])/1000);prev[j]=pm[j];
   const flow=Kexit&&j===N-1?exit:b[j]+a[j]*(pm[j]-(j<N-1?pm[j+1]:0));
   err=Math.max(err,Math.abs(flow-qm[j])/.001);qm[j]=flow;
  }
  return err;
 }
 function advance(s0,s1,dt){
  let delta=0,energy=0,loss=0,neckLoss=0,eq=0,thermalLoss=0,viscousLoss=0;
  const work=dt*(pm[sites[0]]*s0+pm[sites[1]]*s1);
  for(let j=0;j<N;j++){
   const src=(j===sites[0]?s0:0)+(j===sites[1]?s1:0),
    tv=therm.advance(j,pm[j],dt),vv=j<N-1?visc.advance(j,qm[j],dt):{loss:0,delta:0,energy:0,flow:0};
   eq=Math.max(eq,Math.abs(pm[j]-p[j]-h*(src+(j?qm[j-1]:0)-qm[j]-tv.flow))/1000,
    Math.abs(qm[j]-q[j]-H/inert[j]*(pm[j]-(j<N-1?pm[j+1]:0)-resist[j]*qm[j]-vv.flow-(j===N-1?Kexit*qm[j]*Math.abs(qm[j]):0)))/.001);
   const p1=2*pm[j]-p[j],q1=2*qm[j]-q[j];
   delta+=.5*cc*(p1*p1-p[j]*p[j])+.5*inert[j]*(q1*q1-q[j]*q[j])+tv.delta+vv.delta;
   energy+=.5*cc*p1*p1+.5*inert[j]*q1*q1+tv.energy+vv.energy;
   const dissip=dt*(resist[j]*qm[j]**2+(j===N-1?Kexit*Math.abs(qm[j])**3:0));loss+=dissip+tv.loss+vv.loss;
   if(j===N-1)neckLoss=dissip;else viscousLoss+=dissip+vv.loss;
   thermalLoss+=tv.loss;p[j]=p1;q[j]=q1;
  }
  prepared=false;
  return {delta,energy,loss,neckLoss,lineLoss:loss-neckLoss,error:Math.abs(delta-work+loss),eq,thermalLoss,viscousLoss};
 }
 return {pm,qm,solve,advance,meta:{L,N,loss,sites,V,A,dx,cc,internalInertance:rho*dx/A,I,R,Rdc,gamma,alpha,Kexit,exitLossCoefficient,outletArea,viscousModes:visc.m,thermalModes:therm.m}};
}
