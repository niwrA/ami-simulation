from sweep import *
with open(ROOT/'thickness.csv','w') as file:
 w=csv.writer(file);w.writerow(HEADER)
 for n in [84,88,92,95]:
  for h in [0.00015,0.00022,0.00030,0.00040]:
   y,row=run(n,1,1,1,h);w.writerow(row);file.flush();print(row,flush=True)
