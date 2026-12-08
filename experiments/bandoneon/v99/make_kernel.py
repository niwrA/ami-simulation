from pathlib import Path
s=Path(__file__).with_name('local_kernel.py').read_text()
s=s.replace('def run_local(', 'def run_pressure(').replace('model,outer):','model,outer,force_model,table,log_min,log_step):')
s=s.replace('    for i in range(len(p)):', '''    lastV=np.zeros((2,n,2)); work=np.zeros((2,3,4,len(p))); forces=np.zeros((2,3,4,len(p)))
    for i in range(len(p)):''',1)
s=s.replace('force=np.zeros(3);momentum','force=np.zeros(3);parts=np.zeros((3,4));momentum')
s=s.replace('                    zz=q[r,j,side]+dt*pressure/inert;', '                    oldq=q[r,j,side];zz=q[r,j,side]+dt*pressure/inert;')
needle='''                    for mode in range(3):
                        force[mode]+=P[r,mode,j]*(jf*(sign*load_center if mode==2 else 1.)+drag*(sign*.5 if mode==2 else 1.))'''
assert needle in s
s=s.replace(needle,'''                    # Pressure relative to the upstream far-field node, inspired by
                    # Ricot et al. Eq. 6 minus Eq. 5. Effective g is a proxy for the ideal gap.
                    if force_model!=0:
                        half=w*.5
                        idx=(np.log(g/half)-log_min)/log_step
                        idx=max(0.,min(idx,table.shape[0]-1.000001))
                        ii=int(idx);frac=idx-ii
                        vals=table[ii]*(1-frac)+table[ii+1]*frac
                        V=q[r,j,side]/A
                        Vdot=(V-lastV[r,j,side])/dt
                        qdot=(q[r,j,side]-oldq)/(dt*width*.5)
                        K0=np.log1p(2*outer/g)/np.pi
                        lastV[r,j,side]=V
                        # Integrated pressure correction: zeroth and first lateral moments.
                        steady=rho*.5*V*V*vals[0]/np.pi**2*half*dx[r]
                        unsteady=rho*(Vdot*half*vals[1]/np.pi-qdot*(vals[2]/np.pi-K0))*half*dx[r]
                        steadyT=rho*.5*V*V*vals[3]/np.pi**2*half*dx[r]
                        unsteadyT=rho*(Vdot*half*vals[4]/np.pi-qdot*(vals[5]/np.pi-.5*K0))*half*dx[r]
                        for mode in range(3):
                            a0=steady if mode!=2 else sign*steadyT
                            a1=unsteady if mode!=2 else sign*unsteadyT
                            dr=drag*(sign*.5 if mode==2 else 1.)
                            parts[mode,1]+=P[r,mode,j]*a0
                            if force_model==2:parts[mode,2]+=P[r,mode,j]*a1
                            parts[mode,3]+=P[r,mode,j]*dr
                            force[mode]+=P[r,mode,j]*(a0+(a1 if force_model==2 else 0.)+dr)
                    else:
                        for mode in range(3):
                            a0=P[r,mode,j]*jf*(sign*load_center if mode==2 else 1.)
                            dr=P[r,mode,j]*drag*(sign*.5 if mode==2 else 1.)
                            parts[mode,1]+=a0;parts[mode,3]+=dr
                            force[mode]+=P[r,mode,j]*(jf*(sign*load_center if mode==2 else 1.)+drag*(sign*.5 if mode==2 else 1.))''')
s=s.replace('for mode in range(3):force[mode]+=ft*(1. if tip_exact else P[r,mode,j])*(sign*.5 if mode==2 else 1.)','''for mode in range(3):
                            tf=ft*(1. if tip_exact else P[r,mode,j])*(sign*.5 if mode==2 else 1.)
                            force[mode]+=tf;parts[mode,1]+=tf''')
s=s.replace('                xx[r,mode,i]=x[r,mode]','''                xx[r,mode,i]=x[r,mode]
                parts[mode,0]=-area[r,mode]*pressure
                for term in range(4):
                    forces[r,mode,term,i]=parts[mode,term]
                    work[r,mode,term,i]=parts[mode,term]*v[r,mode]''')
s=s.replace('return mom,xx,out,dp,power','return mom,xx,out,dp,power,work,forces')
Path(__file__).with_name('pressure_kernel.py').write_text(s)
