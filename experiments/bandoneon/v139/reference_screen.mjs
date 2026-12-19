// v1.38 simulator copied unchanged; v1.39 measurement code applied for matched comparison.
import {readFileSync} from 'node:fs';
import {analyze} from './coupled_midpoint.mjs';
function simulate(D,name,fs,hi,lo,mid,edge=.2,jetMethod='be'){
 const rho=1.2,mu=1.81e-5,dt=1/fs,N=Math.round(2.2*fs),n=16;
 const [plate0,root,tip,end,setting,path0,ep,Q,cham,port0]=D.founders[name],plate=plate0*.001,path=path0*.001,port=D.port*port0,C=D.chamber*cham/(rho*343**2),I=rho*.008/port,R=1e5,a=dt/C,beta=dt/I,den=1+dt*R/I+a*beta,km=dt*R/(2*I)+dt*dt/(4*I*C);
 const x=new Float64Array(6),v=new Float64Array(6),k=new Float64Array(6),c=new Float64Array(6),area=new Float64Array(6),m=D.mass.flat(),q=new Float64Array(64),force=new Float64Array(6),mom0=new Float64Array(N),mom1=new Float64Array(N),out=new Float64Array(N),xx0=new Float64Array(N),xx1=new Float64Array(N),cells=[];
 for(let r=0;r<2;r++){const dx=D.length[r]/n,w=D.width[r];for(let j=0;j<n;j++){const P=D.shape_modes[r].map(z=>z[j]),s=(j+.5)/n;let gap=D.gap_root*root+(D.gap_tip*tip-D.gap_root*root)*s,width=2*dx;if(j===n-1){gap=(width*gap+w*D.gap_end*end)/(width+w);width+=w;}for(let side=0;side<2;side++){const sign=2*side-1;cells.push({r,P,h:D.thickness[r][j],gbase:gap+sign*5e-6,width,sign,z0:D.rest[r]*setting*(D.rest_shape[r]===1?P[0]:s**D.rest_shape[r]),dx,w});}}for(let j=0;j<3;j++){const z=r*3+j;k[z]=m[z]*(2*Math.PI*D.frequencies[r][j])**2;c[z]=m[z]*2*Math.PI*D.frequencies[r][j]/Q;area[z]=j<2?w*dx*D.shape_modes[r][j].reduce((a,b)=>a+b,0):0;}}
 const ramp=(t,a,b)=>.5-.5*Math.cos(Math.PI*Math.min(1,Math.max(0,(t-a)/b)));
 let pu=0,pd=0,qi=0,qo=0,flow=0,peak=0,energyErr=0,jetResidual=0,jetMax=0,stiffness=0,reverseSteps=0;
 for(let i=0;i<N;i++){const t=i*dt,p=hi*ramp(t,.005,.04)+(lo-hi)*ramp(t,.95,.35),lift=.004*ramp(t,.08,.008)*(1-ramp(t,1.95,.012)),slope=lift/.032,h0=.018*slope-.00015,h1=.030*slope-.00015,aa=Math.max(h0,0),bb=Math.max(h1,0),frac=h1>h0?(bb*bb-aa*aa)/(2*(h1-h0)):0,u=Math.min(1,(.010*(aa+bb)+2*.012*frac)/(.012*.010));let total=flow;for(let j=0;j<6;j++)total-=area[j]*v[j];
 if(u<=0)qi=0;else{const rhs=qi+beta*(p-pu+a*total),quad=beta*rho/(2*(.75*port*u)**2);qi=2*rhs/(den+Math.sqrt(den*den+4*quad*Math.abs(rhs)));}
 if(mid){const oldp=pd,oldq=qo;qo=((1-km)*qo+beta*pd+dt*dt/(2*I*C)*total)/(1+km);pd+=a*(total-(oldq+qo)/2);const pm=(pd+oldp)/2,qm=(qo+oldq)/2;energyErr=Math.max(energyErr,Math.abs(.5*C*(pd*pd-oldp*oldp)+.5*I*(qo*qo-oldq*oldq)-dt*(pm*total-R*qm*qm)));}else{qo=(qo+beta*(pd+a*total))/den;pd+=a*(total-qo);}
 pu+=a*(qi-total);const pressure=pu-pd;flow=0;force.fill(0);let mm0=0,mm1=0;
 for(let j=0;j<64;j++){const {r,P,h,gbase,width,sign,z0,dx,w}=cells[j],o=r*3,z=z0+P[0]*x[o]+P[1]*x[o+1]+sign*P[2]*x[o+2],overlap=Math.max(0,Math.min(0,z+h)-Math.max(-plate,z)),sep=Math.max(0,z,-plate-z-h),g=(gbase**ep+sep**ep)**(1/ep),visc=Math.max(gbase,overlap),A=width*.5*g;let cd=.75;if(edge){const e=sep/(.5*gbase);cd-=edge*e*Math.exp(1-e);}
 const inert=rho*path/A,res=12*mu*visc/(width*.5*g**3),loss=rho/(2*(cd*A)**2),oldq=q[j],zz=oldq+dt*pressure/inert,lin=1+dt*res/inert,quad=dt*loss/inert;
 if(jetMethod==='be'){q[j]=2*zz/(lin+Math.sqrt(lin*lin+4*quad*Math.abs(zz)));}
 else if(jetMethod==='mid'){const rhs=oldq+.5*dt*pressure/inert,l=1+.5*dt*res/inert,k=.5*dt*loss/inert,qm=2*rhs/(l+Math.sqrt(l*l+4*k*Math.abs(rhs)));q[j]=2*qm-oldq;jetResidual=Math.max(jetResidual,Math.abs(.5*inert*(q[j]*q[j]-oldq*oldq)-dt*(pressure*qm-res*qm*qm-loss*Math.abs(qm)**3)));}
 else if(jetMethod==='sdirk'){const g=1-1/Math.sqrt(2),l=1+g*dt*res/inert,k=g*dt*loss/inert,r1=oldq+g*dt*pressure/inert,q1=2*r1/(l+Math.sqrt(l*l+4*k*Math.abs(r1))),r2=oldq+(1-g)/g*(q1-oldq)+g*dt*pressure/inert;q[j]=2*r2/(l+Math.sqrt(l*l+4*k*Math.abs(r2)));}
 else throw Error('jetMethod');
 jetMax=Math.max(jetMax,Math.abs(q[j]));stiffness=Math.max(stiffness,dt*(res+2*loss*Math.abs(q[j]))/inert);if(oldq*q[j]<0)reverseSteps++;
const jet=q[j]/(cd*A),jf=-.32*w*dx*.25*rho*jet*Math.abs(jet),localv=P[0]*v[o]+P[1]*v[o+1]+sign*.5*P[2]*v[o+2],drag=-Math.sign(localv)*D.drag[r]*Math.max(0,Math.abs(localv)-D.threshold[r])**2*dx*.5;for(let mode=0;mode<3;mode++)force[o+mode]+=P[mode]*(jf*(mode===2?sign*.5:1)+drag*(mode===2?sign*.5:1));const momentum=rho*q[j]*Math.abs(jet);if(r===0)mm0+=momentum;else mm1+=momentum;flow+=q[j];}
 for(let j=0;j<6;j++){const F=force[j]-area[j]*pressure;v[j]=(v[j]+dt*(F-k[j]*x[j])/m[j])/(1+dt*c[j]/m[j]);x[j]+=dt*v[j];peak=Math.max(peak,Math.abs(x[j])/D.length[Math.floor(j/3)]);}
 mom0[i]=mm0;mom1[i]=mm1;out[i]=qo;xx0[i]=x[0];xx1[i]=x[3];if(!Number.isFinite(peak))throw Error("nonfinite");
 }
 return {fs,peak,energyErr,jetResidual,jetMax,stiffness,reverseSteps,mom0,mom1,out,xx0,xx1};
}
const D=JSON.parse(readFileSync(new URL('../v134/d2_parameters.json',import.meta.url),'utf8'));
const [name='B',rate='96000',high='650',low='350',method='mid']=process.argv.slice(2);
const fs=Number(rate),hi=Number(high),lo=Number(low),s=simulate(D,name,fs,hi,lo,true,.2,method);
console.log(JSON.stringify({name,fs,hi,lo,method,rows:analyze(D,s)},null,2));
