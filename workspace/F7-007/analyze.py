import sys, zipfile, hashlib
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import t
p=Path(sys.argv[1]); out=Path(__file__).parent
with zipfile.ZipFile(p) as z:
 assert z.testzip() is None
 d=pd.read_csv(z.open('figure7_statistical_analysis/condition_uncertainty_summary.csv'))
assert len(d)==1000 and not d.duplicated(['pcf','cr','exc']).any()
assert (d.n_valid==100).all() and (d.n==100).all()
assert set(d.pcf)=={i/2 for i in range(1,11)} and set(d.cr)=={i/10 for i in range(1,11)} and set(d.exc)=={i/100 for i in range(1,11)}
half=t.ppf(1-.05/(2*1000),99)*d.mcse_pp
d["sim_lower_pp"]=d.mean_pp-half
d["sim_upper_pp"]=d.mean_pp+half
rows=[]; boundaries=[]
for h in (20,40,60,80):
 for pcf,g in d.groupby('pcf'):
  a=g.pivot(index='cr',columns='exc',values='mean_pp')>=h
  rows.append(dict(threshold=h,pcf=pcf,count=int(a.sum().sum()),lower_count=int((g.t_lower_pp>=h).sum()),upper_count=int((g.t_upper_pp>=h).sum()),sim_lower_count=int((g.sim_lower_pp>=h).sum()),sim_upper_count=int((g.sim_upper_pp>=h).sum()),cr_reversals=int((a.astype(int).diff(axis=0)<0).sum().sum()),exc_reversals=int((a.astype(int).diff(axis=1)>0).sum().sum())))
  for fixed,var,kind,func in [('exc','cr','minimum_cr',min),('cr','exc','maximum_exc',max)]:
   for v,s in g.groupby(fixed):
    for metric in ['mean_pp','t_lower_pp','t_upper_pp','sim_lower_pp','sim_upper_pp']:
     hit=s.loc[s[metric]>=h,var]
     boundaries.append(dict(threshold=h,pcf=pcf,fixed_parameter=fixed,fixed_value=v,kind=kind,criterion=metric,boundary=func(hit) if len(hit) else float('nan'),n_qualifying=len(hit)))
r=pd.DataFrame(rows);r.to_csv(out/'threshold_counts.csv',index=False)
pd.DataFrame(boundaries).to_csv(out/'grid_boundaries.csv',index=False)
fig,ax=plt.subplots(figsize=(6.5,4))
for (h,g),style,col in zip(r.groupby('threshold'),['-','--','-.',':'],['#0072B2','#009E73','#D55E00','#CC79A7']):
 x=g.pcf.to_numpy();ax.plot(x,g['count'].to_numpy(),style,marker='o',color=col,label=f'{h}%');ax.fill_between(x,g.sim_lower_count.to_numpy(),g.sim_upper_count.to_numpy(),color=col,alpha=.14)
ax.set(xlabel='Per capita fuel demand (pcf)',ylabel='Qualifying grid points (%)',xticks=sorted(d.pcf.unique()),ylim=(0,60));ax.legend(title='Coal-share threshold',frameon=False);fig.tight_layout()
for ext in ['pdf','png']:fig.savefig(out/f'qualifying_grid_points.{ext}',dpi=300)
print('source SHA256',hashlib.sha256(p.read_bytes()).hexdigest())
print(r.to_string(index=False))
