"""Check discrete conservation and passivity of the chamber network."""
from pressure import *
rows=[]
for fs in [96000,192000,384000]:
 for length in [.02,.04]:
    volume=10e-6;port=120e-6;dt=1/fs;A,a,beta=matrix(fs,volume,port,length)
    C=volume/2/(rho*sound**2);I=rho*length**2/(2*volume);Io=rho*.008/port
    weights=np.array([C]*4+[I,I,Io,Io]);state=np.zeros(8);energy_in=0.;loss=0.;err=0.;masserr=0.
    for i in range(int(.02*fs)):
        t=i*dt;total=1e-4*np.sin(2*np.pi*1319*t)+1.2e-4;u=.8;p=500.
        new,dp,qo=distributed(state,total,p,u,dt,port,A,a,beta)
        qi=new[7];Q=new-state
        work=dt*(p*qi-dp*total);res=dt*(1e5*(qi**2+qo**2)+rho*abs(qi)**3/(2*(.75*port*u)**2));num=.5*np.dot(weights,Q**2);de=.5*np.dot(weights,new**2-state**2)
        err+=abs(de+res+num-work);energy_in+=abs(work);loss+=num
        masserr=max(masserr,abs(C*sum(Q[:4])-dt*(qi-qo)))
        state=new
    rows.append([fs,length,err/energy_in,masserr,loss]);print(rows[-1])
with open(ROOT/'verification.csv','w') as f:w=csv.writer(f);w.writerow(['fs','length_m','relative_discrete_energy_residual','max_volume_balance_residual_m3','numerical_dissipation_J']);w.writerows(rows)
