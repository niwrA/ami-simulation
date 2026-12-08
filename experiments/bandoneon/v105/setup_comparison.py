from pathlib import Path
p=Path(__file__).parent
src=p/'cfd/solver/bandoneon_v22_projection.py'
s=src.read_text()
s=s.replace('    def step(self,dt):','''    def transport(self,a,mask,axis,c,component):
        tangent=(component=='v' if axis==1 else component=='u');reservoir=axis==0
        lo=self.neighbor(a,mask,axis,-1,tangent,reservoir);hi=self.neighbor(a,mask,axis,1,tangent,reservoir)
        d0=a-lo;d1=hi-a
        donor=np.where(c>=0,d0,d1)
        scheme=getattr(self,'scheme','donor')
        if scheme=='donor':return c*donor/self.h
        if scheme=='blend':return c*(.5*donor+.25*(d0+d1))/self.h
        sl=np.where(d0*d1>0,np.sign(d0)*np.minimum(abs(d0),abs(d1)),0.)*mask
        ml=np.roll(mask,1,axis=axis);mh=np.roll(mask,-1,axis=axis)
        ix=[slice(None)]*2;ix[axis]=0;ml[tuple(ix)]=False;ix[axis]=-1;mh[tuple(ix)]=False
        sl*=ml&mh
        corr=np.where(c>=0,.5*(sl-np.roll(sl,1,axis=axis))*ml,-.5*(np.roll(sl,-1,axis=axis)-sl)*mh)
        return c*(donor+corr)/self.h

    def step(self,dt):''')
s=s.replace('            adv=advx*np.where(advx>=0,a-w,e-a)/h+advy*np.where(advy>=0,a-n,s-a)/h','            adv=self.transport(a,mask,1,advx,component)+self.transport(a,mask,0,advy,component)')
(p/'cfd/solver/bandoneon_v22_projection.py').write_text(s)
s=(p/'convection_budget.py').read_text()
s=s.replace('def run(limit=600):\n s=Full(50e-6,800.);h=s.h;T=1/FB;B=148.5018e-6\n chk=ROOT/\'cycle7_checkpoint.npz\'; csv=ROOT/\'cycle7_budget.csv\'\n source=chk if chk.exists() else ROOT/\'cycle6_checkpoint.npz\'', '''def run(limit=600):
 scheme=sys.argv[2] if len(sys.argv)>2 else 'limited';dx=float(sys.argv[3]) if len(sys.argv)>3 else 50.;cycle=int(sys.argv[4]) if len(sys.argv)>4 else 8;scale=float(sys.argv[5]) if len(sys.argv)>5 else 1.
 s=Full(dx*1e-6,800.);s.scheme=scheme;h=s.h;T=1/FB;B=148.5018e-6
 folder=ROOT/f'dx{dx:g}_{scheme}_s{scale:g}';folder.mkdir(exist_ok=True)
 chk=folder/'checkpoint.npz';csv=folder/f'cycle{cycle}.csv'
 source=chk if chk.exists() else ROOT/'cycle7_checkpoint.npz' ''')
s=s.replace("  s.u=z['u'];s.v=z['v'];s.p=z['p'];M=float(z['M']);t=float(z['t'])",'''  u=z['u'];v=z['v'];p=z['p'];M=float(z['M']);t=float(z['t'])
 if u.shape==s.u.shape:s.u=u;s.v=v;s.p=p
 else:
  from scipy.interpolate import RegularGridInterpolator
  old=Full(50e-6,800.)
  def interp(a,X,Y,xx,yy):return RegularGridInterpolator((Y[:,0],X[0]),a,bounds_error=False,fill_value=None)(np.stack([yy,xx],axis=-1))
  s.u=interp(u,old.Xu,old.Yu,s.Xu,s.Yu)*s.iu;s.v=interp(v,old.Xv,old.Yv,s.Xv,s.Yv)*s.iv
  s.p=interp(p,*np.meshgrid(old.x,old.y),*np.meshgrid(s.x,s.y))*s.fluid
  M=-RHO*h*h*np.sum(s.masks(0,B*np.sin(WB*t))[1]*s.v)''')
s=s.replace(' end=7*T;',' end=cycle*T;').replace('dt=min(.25*h/max(abs(s.u).max(),abs(s.v).max(),1),.14*h*h/NU,1/FT/256,end-t)','dt=min(scale*min(.25*h/max(abs(s.u).max(),abs(s.v).max(),1),.14*h*h/NU,1/FT/256),end-t)')
s=s.replace('adv=-(uv*np.where(uv>=0,v0-w,e-v0)+v0*np.where(v0>=0,v0-nn,ss-v0))/h*s.iv','adv=-(s.transport(v0,s.iv,1,uv,\'v\')+s.transport(v0,s.iv,0,v0,\'v\'))*s.iv')
s=s.replace("columns=['t','dt','bend','velocity','force','inflow','div']", "columns=['t','dt','bend','velocity','force','inflow','div','vmax','enstrophy','edge_enstrophy']")
s=s.replace('  rows.append([tm,dt,b,vel,F+(Mnew-M)/dt,q,div]+vals);M=Mnew;t+=dt','''  om=(s.v[1:-1,1:]-s.v[1:-1,:-1]-s.u[1:,1:-1]+s.u[:-1,1:-1])/h
  good=s.fluid[1:,1:]&s.fluid[:-1,1:]&s.fluid[1:,:-1]&s.fluid[:-1,:-1]
  X,Y=np.meshgrid((s.x[1:]+s.x[:-1])/2,(s.y[1:]+s.y[:-1])/2)
  region=good&(Y>-.0001-b+2*h)&(Y<.001)&(abs(X)<.0016)
  en=.5*h*h*np.sum(om[region]**2);edge=.5*h*h*np.sum(om[region&(abs(X)>.00075)]**2)
  vmax=max(abs(s.u).max(),abs(s.v).max())
  if not np.isfinite(vmax) or vmax>200:raise RuntimeError('unstable')
  rows.append([tm,dt,b,vel,F+(Mnew-M)/dt,q,div,vmax,en,edge]+vals);M=Mnew;t+=dt''')
s=s.replace('100*(t-6*T)/T','100*(t-(cycle-1)*T)/T').replace("ROOT/'convection_summary.csv'","folder/f'cycle{cycle}_summary.csv'")
(p/'transport_comparison.py').write_text(s)
