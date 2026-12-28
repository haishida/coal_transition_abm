"""Generate vector figures from the validated summary tables."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from validate_production import rows

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('analysis',type=Path)
d=p.parse_args().analysis
grid=rows(d/'Experiment_II_Grid_Summary.csv')
for suffix,column,label,cmap,bounds in (
    ('Chebyshev','A_mean','Coal share (%)','viridis',(0,100)),
    ('Euclidean','B_mean','Coal share (%)','viridis',(0,100)),
    ('Difference','B_minus_A_mean','Euclidean − Chebyshev (pp)','RdBu_r',(-100,100)),
):
    fig,axes=plt.subplots(2,5,figsize=(13,5.6),sharex=True,sharey=True,layout='constrained')
    for i,ax in enumerate(axes.flat,1):
        values=np.full((10,10),np.nan)
        for r in grid:
            if float(r['pcf'])==i/2 and r[column]!='':
                values[round(float(r['cr'])*10)-1,round(float(r['exc'])*100)-1]=float(r[column])
        im=ax.imshow(values,origin='lower',extent=(.005,.105,.05,1.05),aspect='auto',
                     cmap=cmap,vmin=bounds[0],vmax=bounds[1],interpolation='nearest')
        ax.set_title(f'pcf = {i/2:g}')
    fig.colorbar(im,ax=axes,label=label)
    fig.supxlabel('Coal extraction cost, exc (MEU/FU)')
    fig.supylabel('Cultivable fraction, cr')
    fig.suptitle(f'{suffix} · 20 designated seeds · updates 600–799')
    fig.savefig(d/f'Experiment_II_Grid_{suffix}.pdf'); plt.close(fig)
levels=rows(d/'Threshold_Counts_by_PCF.csv')
fig,axes=plt.subplots(2,2,figsize=(9,6),sharex=True,sharey=True,layout='constrained')
for minimum,ax in zip((20,40,60,80),axes.flat):
    sub=[r for r in levels if int(r['threshold_percent'])==minimum]
    x=[float(r['pcf']) for r in sub]
    for key,color,label in [('A','#256d85','Chebyshev'),('B','#c25337','Euclidean')]:
        ax.plot(x,[int(r[f'{key}_qualifying']) for r in sub],color=color,marker='o',label=label)
        ax.fill_between(x,[int(r[f'{key}_lower_count']) for r in sub],
                        [int(r[f'{key}_upper_count']) for r in sub],color=color,alpha=.16)
    ax.set_title(f'Coal share ≥ {minimum}%')
    ax.set_ylim(0,100)
axes.flat[0].legend()
fig.supxlabel('Per-capita fuel requirement, pcf (FU/person/update)')
fig.supylabel('Qualifying conditions of 100')
fig.suptitle('20 designated seeds · updates 600–799 · 95% Bonferroni count ranges')
fig.savefig(d/'Experiment_II_Threshold_Counts.pdf'); plt.close(fig)
rep=[r for r in rows(d/'Experiment_I_Summary.csv') if r['outcome']=='coal_share']
valid=[r for r in rep if r['B_minus_A_lower']!='']
fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
for y,r in enumerate(valid):
    x,lo,hi=map(float,[r['B_minus_A_mean'],r['B_minus_A_lower'],r['B_minus_A_upper']])
    ax.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt='o',color='#256d85')
ax.set_yticks(range(len(valid)),[f"pcf {r['pcf']}, cr {r['cr']}, exc {r['exc']}" for r in valid])
ax.set_xlabel('Euclidean − Chebyshev coal share (pp), paired 95% t intervals')
ax.axvline(0,color='0.45',lw=1)
ax.set_title('100 designated seeds per condition · updates 600–799')
fig.savefig(d/'Experiment_I_Paired_Coal_Share.pdf'); plt.close(fig)
spatial=[r for r in rows(d/'Spatial_Band_Summary.csv') if r['outcome']=='P_mean']
keys=sorted({(r['pcf'],r['cr'],r['exc']) for r in spatial})
fig,axes=plt.subplots(2,3,figsize=(11,6),sharex=True,sharey=True,layout='constrained')
for k,ax in zip(keys,axes.flat):
    group=[r for r in spatial if (r['pcf'],r['cr'],r['exc'])==k]
    radii=[int(r['radius']) for r in group]
    for m,c,label in [('A','#256d85','Chebyshev'),('B','#c25337','Euclidean')]:
        y=[float(r[f'{m}_mean']) if r[f'{m}_mean'] else np.nan for r in group]
        ax.plot(radii,y,marker='o',label=label,color=c)
    ax.set_title(f'pcf {k[0]}, cr {k[1]}, exc {k[2]}')
axes.flat[0].legend()
fig.supxlabel('Chebyshev distance band from the central mine (cells)')
fig.supylabel('Coal-using share of occupied cells (%)')
fig.suptitle('100 designated seeds per condition · updates 600–799')
fig.savefig(d/'Experiment_I_Spatial_Bands.pdf'); plt.close(fig)
