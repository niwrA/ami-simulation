// Two-section passive, thermoviscous finite-volume air path.
// v144 loss fit; distinct local chamber and wider housing, geometric junction.
import {readFileSync} from "node:fs";
const fit=JSON.parse(readFileSync(new URL("../v144/pipe_fit.json",import.meta.url),"utf8"));
export function makeDuct({C,I,R,rho=1.2,c=343,mu=1.81e-5,L=.04,N=10,H,sites=[0,0],housingLength=.08,housingCells=20,areaRatio=4,ports=4,exitLossCoefficient=1,junctionNeck=false}){
 if(!Number.isInteger(N)||N<1||!Number.isInteger(housingCells)||housingCells<0||!(L>0)||!(areaRatio>=1)||!(ports>=1)||!(exitLossCoefficient>=0)||((housingCells===0)!==(housingLength===0)))throw Error('bad geometry');
 const localCells=N;N+=housingCells;
 if(junctionNeck&&!housingCells)throw Error('junction neck requires housing');
 if(sites.some(s=>!Number.isInteger(s)||s<0||s>=localCells))throw Error('source outside local chamber');
 const gamma=1.4,alpha=2.15e-5,V=C*rho*c*c,A=V/L,A2=A*areaRatio,nu=mu/rho,dx=L/localCells,dx2=housingCells?housingLength/housingCells:0;
 const Iout=I/ports,Rout=R/ports,outletArea=rho*.008/I*ports,Kexit=exitLossCoefficient*rho/(2*outletArea**2);
 const vec=()=>new Float64Array(N),p=vec(),q=vec(),pm=vec(),qm=vec(),prev=vec(),a=vec(),b=vec(),inv=vec(),up=vec(),inert=vec(),resist=vec(),histV=vec(),histT=vec(),Ccells=vec(),h=vec(),areas=vec(),lengths=vec();
 function memory(spec,scale,diff,rad2){
  const rates=spec.rates.map(x=>x*diff/rad2),w=spec.weights.map(x=>x*scale),m=w.length;
  const frac=rates.map(x=>1/(1+H*x)),coef=w.map((x,k)=>x*frac[k]),step=rates.map((x,k)=>2*H*x*frac[k]),
   storage=w.map((x,k)=>x/(2*rates[k])),z=new Float64Array(m);
  const sum=coef.reduce((x,y)=>x+y,0);
  function history(){let b=0;for(let k=0;k<m;k++)b+=coef[k]*z[k];return b;}
  function advance(x,dt){
   let loss=0,delta=0,energy=0,flow=0;
   for(let k=0;k<m;k++){
    const old=z[k],d=x-old,f=frac[k]*d,now=old+step[k]*d;
    flow+=w[k]*f;loss+=dt*w[k]*f*f;
    delta+=storage[k]*(now-old)*(now+old);energy+=storage[k]*now*now;z[k]=now;
   }
   return {loss,delta,energy,flow};
  }
  return {sum,history,advance};
 }
 const visc=[],therm=[];
 for(let j=0;j<N;j++){
  areas[j]=j<localCells?A:A2;lengths[j]=j<localCells?dx:dx2;
  Ccells[j]=areas[j]*lengths[j]/(rho*c*c);h[j]=H/Ccells[j];
  therm[j]=memory(fit.thermal,Ccells[j]*(gamma-1)*alpha/(areas[j]/Math.PI),alpha,areas[j]/Math.PI);
 }
 for(let j=0;j<N;j++){
  visc[j]=[];
  if(j===N-1){inert[j]=Iout;resist[j]=Rout;}
  else {
   // Integrate half of the two neighboring cells in series. Combine identical sections.
   const parts=areas[j]===areas[j+1]?[[areas[j],(lengths[j]+lengths[j+1])/2]]:[[areas[j],lengths[j]/2],[areas[j+1],lengths[j+1]/2]];
   for(const [aa,ll] of parts){
    const rad2=aa/Math.PI,scale=mu*ll/(aa*rad2);
    inert[j]+=rho*ll/aa;resist[j]+=8*scale;visc[j].push(memory(fit.viscous,scale,nu,rad2));
   }
  }
  if(junctionNeck&&j===localCells-1){inert[j]+=I;resist[j]+=R;}
  const vSum=visc[j].reduce((s,v)=>s+v.sum,0);
  inv[j]=1/(1+H*(resist[j]+vSum)/inert[j]);a[j]=H/inert[j]*inv[j];
 }
 if(Kexit)a[N-1]=0;
 const diag=vec(),upper=vec(),response=vec();
 for(let j=0;j<N;j++){
  const lower=j?-h[j]*a[j-1]:0;diag[j]=1/(1+h[j]*(therm[j].sum+a[j]+(j?a[j-1]:0))-(j?lower*upper[j-1]:0));
  upper[j]=j<N-1?-h[j]*a[j]*diag[j]:0;
 }
 if(Kexit){response[N-1]=h[N-1]*diag[N-1];for(let j=N-2;j>=0;j--)response[j]=-upper[j]*response[j+1];}
 let prepared=false;
 function solve(s0,s1){
  if(!prepared){
   for(let j=0;j<N;j++){
    histV[j]=0;for(const m of visc[j])histV[j]+=m.history();
    histT[j]=therm[j].history();
    b[j]=Kexit&&j===N-1?0:(q[j]+H/inert[j]*histV[j])*inv[j];
   }
   prepared=true;
  }
  for(let j=0;j<N;j++){
   const src=(j===sites[0]?s0:0)+(j===sites[1]?s1:0);
   const v=p[j]+h[j]*(src+(j?b[j-1]:0)-b[j]+histT[j]);
   up[j]=(v+(j?h[j]*a[j-1]*up[j-1]:0))*diag[j];
  }
  let err=0,exit=0;
  if(Kexit){const rhs=q[N-1]+H/Iout*up[N-1],lin=1+H/Iout*(Rout+response[N-1]),quad=H/Iout*Kexit;exit=2*rhs/(lin+Math.sqrt(lin*lin+4*quad*Math.abs(rhs)));}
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
   const src=(j===sites[0]?s0:0)+(j===sites[1]?s1:0),tv=therm[j].advance(pm[j],dt);
   let vloss=0,vdelta=0,venergy=0,vflow=0;
   for(const m of visc[j]){const v=m.advance(qm[j],dt);vloss+=v.loss;vdelta+=v.delta;venergy+=v.energy;vflow+=v.flow;}
   eq=Math.max(eq,Math.abs(pm[j]-p[j]-h[j]*(src+(j?qm[j-1]:0)-qm[j]-tv.flow))/1000,
    Math.abs(qm[j]-q[j]-H/inert[j]*(pm[j]-(j<N-1?pm[j+1]:0)-resist[j]*qm[j]-vflow-(j===N-1?Kexit*qm[j]*Math.abs(qm[j]):0)))/.001);
   const p1=2*pm[j]-p[j],q1=2*qm[j]-q[j],cc=Ccells[j];
   delta+=.5*cc*(p1*p1-p[j]*p[j])+.5*inert[j]*(q1*q1-q[j]*q[j])+tv.delta+vdelta;
   energy+=.5*cc*p1*p1+.5*inert[j]*q1*q1+tv.energy+venergy;
   const dissip=dt*(resist[j]*qm[j]**2+(j===N-1?Kexit*Math.abs(qm[j])**3:0));loss+=dissip+tv.loss+vloss;
   if(j===N-1)neckLoss=dissip;else viscousLoss+=dissip+vloss;thermalLoss+=tv.loss;p[j]=p1;q[j]=q1;
  }
  prepared=false;return {delta,energy,loss,neckLoss,lineLoss:loss-neckLoss,error:Math.abs(delta-work+loss),eq,thermalLoss,viscousLoss};
 }
 const cutoff=aa=>1.84118*c/(2*Math.PI*Math.sqrt(aa/Math.PI)); // first nonplane circular-duct mode (rigid wall)
 return {pm,qm,solve,advance,meta:{L,N:localCells+housingCells,localCells,housingCells,V,A,housingLength,housingArea:A2,housingVolume:A2*housingLength,areaRatio,ports,junctionNeck,outletArea,Iout,Rout,Kexit,exitLossCoefficient,sites,localCutoffHz:cutoff(A),housingCutoffHz:housingCells?cutoff(A2):null}};
}
