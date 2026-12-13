"""Create candidate figures from hash-verified D02a official aggregate CSVs; no model run."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent
w=pd.read_csv(D/'inputs/official/group_summary.csv'); p=pd.read_csv(D/'inputs/official/primary_results.csv')
ind=pd.read_csv(D/'inputs/official/individual_paired.csv')
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
colors=['#176287','#BD5B24','#4B5965']; markers=['o','s','^']
fig,axs=plt.subplots(1,2,figsize=(10,4),sharey=True,layout='constrained')
for ax,cond in zip(axs,['HYS-01','HYS-02']):
 for g,c,m in zip('ABC',colors,markers):
  rows=w[(w.condition==cond)&(w.group==g)].sort_values('period_start')
  x=(rows.period_start+rows.period_end)/2
  y=rows.mean_valid_share_pct;err=t.ppf(.975,99)*rows.sd_valid_share_pct/np.sqrt(rows.n_trajectories)
  ax.errorbar(x,y,yerr=err,color=c,marker=m,label=f'Group {g}',linestyle='--' if g=='C' else '-',lw=1.5,ms=5,capsize=2)
 ax.axvline(1599.5,color='black',ls=':',lw=1)
 ax.set(title=cond,xlabel='Step (window midpoint)',xlim=(1350,6500),ylim=(-2,103),xticks=[1500,2300,3100,4700,6300]);ax.grid(axis='y',alpha=.24)
axs[0].set_ylabel('Mean valid coal share (%)')
axs[1].legend(loc='upper right',frameon=False)
fig.savefig(D/'figures/hys_window_means.pdf');plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(11,3.4),gridspec_kw={'width_ratios':[1.05,1.05,1.55]},layout='constrained')
for ax,lim,title in zip(axs[:2],[(-5.4,5.4),(-1.05,1.05)],['A. Practical tolerance','B. Magnified intervals']):
 ax.axvspan(-5,5,color='#E3EEE7');ax.axvline(0,color='black',lw=.8,ls=':')
 for j,r in p.iterrows():
  m,l,h=r.mean_difference,r.ci_lower,r.ci_upper
  ax.errorbar(m,1-j,xerr=[[m-l],[h-m]],fmt='o',color=colors[j],capsize=4)
 ax.set(xlim=lim,ylim=(-.55,1.55),yticks=[1,0],yticklabels=['HYS-01','HYS-02'],xlabel='A − B (pp)',title=title);ax.grid(axis='x',alpha=.22)
 if lim==(-5.4,5.4):ax.set_xticks([-5,-2.5,0,2.5,5])
ax=axs[2];ax.axvspan(-5,5,color='#E3EEE7');ax.axvline(0,color='black',ls=':',lw=.8)
for i,c in enumerate(['HYS-01','HYS-02']):
 q=ind[(ind.condition==c)&(ind.period_start==6200)&(ind.contrast=='A-B')].sort_values('seed')
 assert len(q)==100 and q.seed.nunique()==100
 z=q.valid_share_pct.to_numpy()
 # deterministic vertical offset only; x is exact stored paired difference.
 y=1-i+.18*((np.arange(100)*37%101)/50-1)
 ax.scatter(z,y,s=12,c=np.where(np.abs(z)>5,'#BD5B24','#176287'),alpha=.75,edgecolors='none')
 ax.text(8.8,1-i+.29,f'{sum(np.abs(z)>5)}/100 >5 pp',ha='right',fontsize=8)
ax.set(xlim=(-10,10),ylim=(-.5,1.55),yticks=[1,0],yticklabels=['HYS-01','HYS-02'],xlabel='Individual signed A − B (pp)',title='C. Matched differences');ax.grid(axis='x',alpha=.22)
fig.savefig(D/'figures/hys_primary_and_individual.pdf');plt.close(fig)
