import csv
from pathlib import Path
import numpy as np
from history import simulate
root=Path(__file__).parent

def run():
    t=np.linspace(0,0.65,1301)
    # Same command/opening after 200 ms; deliberately different initial history.
    u=np.interp(t,[0,.15,.17,.43,.45,.5,.52,.57,.59,.65],[0,0,1,1,0,0,1,1,0,0])
    scenarios={'precharged':np.interp(t,[0,.04,.65],[0,650,650]),'late_pressure':np.interp(t,[0,.15,.20,.65],[0,0,650,650])}
    rows=[]; traces=[]
    for area in [0,1e-6,5e-6]:
        for name,c in scenarios.items():
            r=simulate(t,c,u,area=area)
            p=r['p']
            rows.append(dict(scenario=name,area_mm2=area*1e6,pressure_at_200ms=np.interp(.2,t,p),pressure_at_250ms=np.interp(.25,t,p),pressure_at_400ms=np.interp(.4,t,p),pressure_before_second_open=np.interp(.5,t,p),pressure_at_550ms=np.interp(.55,t,p),max_energy_residual_J=np.max(np.abs(r['residual']))))
            traces.extend(zip([name]*len(t),[area*1e6]*len(t),t,c,u,p))
    for filename,data in [('metrics.csv',rows),('traces.csv',traces)]:
        with open(root/filename,'w',newline='') as f:
            if filename=='metrics.csv':
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            else:
                w=csv.writer(f);w.writerow(['scenario','area_mm2','time_s','command_pa','opening','pressure_pa']);w.writerows(data)
    for row in rows: print(row)
if __name__=='__main__': run()
