"""Build English-language diagnostic plots from saved data."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.interpolate import RegularGridInterpolator

from analyze import OUT, INPUT, MAIN, KEY, save

FIG=OUT/'figures'
FIG.mkdir(exist_ok=True)
plt.rcParams.update({'figure.dpi':110,'savefig.dpi':175,'font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'pdf.fonttype':42,'figure.constrained_layout.use':True})
COLORS=plt.cm.viridis(np.linspace(.08,.89,10))
PCF=np.arange(1,11)/2
CR=np.arange(1,11)/10
EXC=np.arange(1,11)/100
N=[20,40,60,80,100]

def read(name):
    return pd.read_csv(OUT/(name+'.csv'))

def finish(fig,name):
    for ext in ('pdf','png'):
        fig.savefig(FIG/(name+'.'+ext))
    plt.close(fig)

def curves(ax,x,y,**kwargs):
    ax.plot(x,y,marker='o',ms=4,**kwargs)

def panel_map(df,value,name,label,cmap='viridis',vmin=None,vmax=None):
    fig,axs=plt.subplots(2,5,figsize=(12,5.2),sharex=True,sharey=True)
    vmin=df[value].min() if vmin is None else vmin
    vmax=df[value].max() if vmax is None else vmax
    for i,(p,ax) in enumerate(zip(PCF,axs.flat)):
        z=df[df.pcf==p].pivot(index='cr',columns='exc',values=value)
        mesh=ax.pcolormesh(EXC,CR,z,shading='nearest',cmap=cmap,vmin=vmin,vmax=vmax)
        ax.set_title(f'pcf = {p:g}')
        ax.set_xticks([.01,.05,.10])
        ax.set_yticks([.1,.5,1])
    fig.supxlabel('Marginal coal extraction cost (exc)')
    fig.supylabel('Convertible forest rate (cr)')
    fig.colorbar(mesh,ax=axs.ravel().tolist(),label=label,shrink=.83)
    finish(fig,name)

def contour_axes(ax):
    ax.set(xlim=(.01,.1),ylim=(.1,1),xticks=[.01,.03,.05,.07,.09],
           xlabel='Marginal coal extraction cost (exc)',ylabel='Convertible forest rate (cr)')

def zfield(df,pcf,value):
    return df[df.pcf==pcf].pivot(index='cr',columns='exc',values=value).to_numpy()

def draw_contour(ax,xc,yc,z,lev,**style):
    if np.min(z)<lev<np.max(z):
        ax.contour(xc,yc,z,levels=[lev],**style)

def contours(prefix,spatial):
    fig,axs=plt.subplots(1,2,figsize=(12,5.3),sharey=True)
    styles=[':', '--', '-.', (0,(5,2,1,2,1,2)), '-']
    for level,ax in zip([50,10],axs):
        for p,color in zip(PCF,COLORS):
            for n,ls in zip(N,styles):
                z=zfield(prefix,p,f'n{n}_pp')
                draw_contour(ax,EXC,CR,z,level,colors=[color],linestyles=[ls],
                             linewidths=1.9 if n==100 else .85,alpha=1 if n==100 else .68)
        ax.set_title(f'{level}% mean coal share')
        contour_axes(ax)
    handles=[Line2D([],[],color=color,label=f'{p:g}') for p,color in zip(PCF,COLORS)]
    axs[0].legend(handles=handles,title='pcf',ncols=2,loc='lower right',fontsize=8)
    axs[1].legend(handles=[Line2D([],[],color='black',ls=ls,label=str(n)) for n,ls in zip(N,styles)],
                  title='Replicates',loc='lower right')
    finish(fig,'08_replication_contours')
    for level in MAIN:
        part=spatial[spatial.threshold_pp==level]
        fig,axs=plt.subplots(2,5,figsize=(12,5.2),sharex=True,sharey=True)
        for p,ax in zip(PCF,axs.flat):
            z=zfield(part,p,'bootstrap_ge')
            im=ax.pcolormesh(EXC,CR,z,shading='nearest',vmin=0,vmax=1,cmap='coolwarm')
            draw_contour(ax,EXC,CR,zfield(part,p,'mean_pp'),level,colors=['black'])
            mid=(z>.025)&(z<.975)
            ii,jj=np.where(mid)
            ax.scatter(EXC[jj],CR[ii],facecolors='none',edgecolors='black',s=25,lw=.8)
            ax.set(title=f'pcf = {p:g}',xlim=(.006,.104),ylim=(.06,1.04),xticks=[.01,.05,.1])
        fig.supxlabel('Marginal coal extraction cost (exc)')
        fig.supylabel('Convertible forest rate (cr)')
        fig.colorbar(im,ax=axs.ravel().tolist(),label=f'Bootstrap fraction at or above {level}%',shrink=.83)
        finish(fig,f'09_bootstrap_threshold_{level}')
    dense_cr=np.linspace(.1,1,181)
    dense_exc=np.linspace(.01,.1,181)
    points=np.stack(np.meshgrid(dense_cr,dense_exc,indexing='ij'),axis=-1)
    fig,axs=plt.subplots(1,2,figsize=(12,5.1),sharey=True)
    comparisons=[]
    for level,ax in zip([50,10],axs):
        for p,color in zip(PCF,COLORS):
            z=zfield(prefix,p,'n100_pp')
            dense=RegularGridInterpolator((CR,EXC),z)(points)
            draw_contour(ax,EXC,CR,z,level,colors=[color],linestyles=['-'])
            draw_contour(ax,dense_exc,dense_cr,dense,level,colors=[color],linestyles=[':'])
            comparisons.append(dict(pcf=p,threshold_pp=level,grid_fraction=(z>=level).mean(),
                                    dense_grid_fraction=(dense>=level).mean()))
        ax.set_title(f'{level}% mean coal share')
        contour_axes(ax)
    axs[0].legend(handles=[Line2D([],[],color=color,label=f'{p:g}') for p,color in zip(PCF,COLORS)],
                  title='pcf',ncols=2,loc='lower right',fontsize=8)
    axs[1].legend(handles=[Line2D([],[],color='black',ls=ls,label=label)
                  for ls,label in [('-','Direct grid contour'),(':','Dense bilinear contour')]],loc='lower right')
    save('contour_interpolation_sensitivity',comparisons)
    finish(fig,'08b_interpolation_sensitivity')

def main():
    unc=read('condition_uncertainty_summary')
    co=read('condition_diagnostics')
    prefix=read('prefix_means')
    spatial=read('contour_uncertainty_summary')
    d=read('replication_count_diagnostics')
    fig,ax=plt.subplots()
    for col,label in [('mae_pp','Mean'),('p95_pp','95th percentile'),('max_pp','Maximum')]:
        curves(ax,d.n,d[col],label=label)
    ax.set(xlabel='Prefix replicates',ylabel='Absolute difference from 100-run mean (pp)')
    ax.legend()
    finish(fig,'01_prefix_absolute_difference')
    d=read('subsampling_pooled')
    fig,ax=plt.subplots()
    ax.fill_between(d.n,d.median_pp,d.p95_pp,alpha=.2,label='Median to 95th percentile')
    curves(ax,d.n,d.mae_pp,label='Mean absolute difference')
    curves(ax,d.n,d.p99_pp,label='99th percentile')
    ax.set(xlabel='Replicates sampled without replacement',ylabel='Absolute difference (pp)')
    ax.legend()
    finish(fig,'02_subsampling')
    blocks=read('independent_seed_block_comparison')
    fig,axs=plt.subplots(1,2,figsize=(10,4.5),sharey=True)
    for n,ax in zip([20,50],axs):
        data=blocks[blocks.n==n].merge(unc[KEY+['mean_pp']],on=KEY,suffixes=('_block','_all'))
        ax.boxplot([z.mean_pp_block-z.mean_pp_all for _,z in data.groupby('start_seed')],
                   tick_labels=[f'{lo}–{hi}' for lo,hi in data.groupby(['start_seed','end_seed']).groups],
                   showfliers=False)
        ax.axhline(0,color='gray',lw=1)
        ax.set(xlabel='Disjoint seed blocks',title=f'{n} runs per block')
    axs[0].set_ylabel('Block mean minus full mean (pp)')
    finish(fig,'03_seed_blocks')
    for col,name,x in [('mcse_pp','04_mcse','Monte Carlo standard error (pp)'),
                       ('t_halfwidth_pp','05_ci_halfwidth','Pointwise 95% CI half-width (pp)')]:
        fig,ax=plt.subplots()
        ax.hist(unc[col],bins=32,alpha=.75,label='t-based' if col.startswith('t_') else None)
        if col.startswith('t_'):
            ax.hist(unc.boot_halfwidth_pp,bins=32,histtype='step',lw=1.5,label='Percentile bootstrap')
            ax.legend()
        ax.set(xlabel=x,ylabel='Grid conditions')
        finish(fig,name)
    panel_map(unc,'t_halfwidth_pp','06_precision_map','Pointwise 95% t CI half-width (pp)')
    fig,ax=plt.subplots()
    thresholds=read('threshold_classification_summary')
    random=read('subsampling_pooled')
    for level,c in zip(MAIN,['#2166ac','#b2182b']):
        s=thresholds[thresholds.threshold_pp==level]
        curves(ax,s.n,100*s.agreement/1000,color=c,label=f'{level}% prefix')
        ax.plot(random.n,100*random[f'agree_{level}'],ls=':',color=c,label=f'{level}% random')
    ax.set(xlabel='Replicates',ylabel='Agreement with 100-run classification (%)')
    ax.legend()
    finish(fig,'07_threshold_agreement')
    contours(prefix,spatial)
    reps=read('representative_conditions')
    raw=pd.read_csv(INPUT/'figure7_replicate_summary.csv',usecols=['condition_id','coal_share_late_mean'])
    # Export only the representative observations needed to reproduce the plotted empirical distributions.
    raw=raw[raw.condition_id.isin(reps.condition_id)].copy()
    save('representative_distribution_plot_data',raw)
    fig,axs=plt.subplots(2,len(reps),figsize=(max(12,2.05*len(reps)),5.5),sharex='col')
    for row,ax,ec in zip(reps.itertuples(),axs[0],axs[1]):
        v=np.sort(raw.loc[raw.condition_id==row.condition_id,'coal_share_late_mean'].values*100)
        ax.hist(v,bins=np.arange(0,101,5),color='#3b729f')
        ec.step(v,np.arange(1,101)/100,where='post',color='#3b729f')
        for level in MAIN:
            for a in [ax,ec]:
                a.axvline(level,color='gray',ls=':',lw=.8)
        ax.set_title(f'{row.role}\n{row.pcf:g}, {row.cr:g}, {row.exc:g}',fontsize=8)
        ec.set_xlim(0,100)
    axs[0,0].set_ylabel('Replicates')
    axs[1,0].set_ylabel('Empirical CDF')
    fig.supxlabel('Mean coal share, steps 600–799 (%)')
    finish(fig,'10_replicate_distributions')
    prob=read('coal_dependence_probability')
    for level in [10,50,80]:
        panel_map(prob[prob.threshold_pp==level],'fraction',f'11_frequency_{level}',
                  f'Fraction of runs at or above {level}%',vmin=0,vmax=1)
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    axs[0].hist(co.signed_mean,bins=35,color='#3b729f')
    axs[1].hist(co.abs_mean,bins=35,color='#3b729f')
    axs[0].set(xlabel='Mean signed difference (pp)',ylabel='Grid conditions')
    axs[1].set(xlabel='Mean absolute difference (pp)')
    finish(fig,'12_late_windows')
    fig,ax=plt.subplots()
    pt=ax.scatter(co.population_mean,co.abs_mean,c=co.cr,cmap='viridis',s=14,alpha=.7)
    fig.colorbar(pt,ax=ax,label='Convertible forest rate (cr)')
    ax.set(xlabel='Mean population, steps 600–799',ylabel='Mean absolute late-window difference (pp)')
    finish(fig,'13_variation_population')
    panel_map(co,'abs_mean','14_temporal_stability','Mean absolute late-window difference (pp)')
    cand=read('long_horizon_experiment_candidates')
    fig,axs=plt.subplots(2,5,figsize=(12,5.1),sharex=True,sharey=True)
    for p,ax in zip(PCF,axs.flat):
        ax.scatter(np.tile(EXC,10),np.repeat(CR,10),s=4,color='.79')
        for group,pt in cand[cand.pcf==p].groupby('group'):
            ax.scatter(pt.exc,pt.cr,s={'A':100,'B':82,'C':64,'D':48,'E':28,'A-pop':14}[group],
                       facecolors='none',edgecolors=f'C{["A","B","C","D","E","A-pop"].index(group)}',lw=1.4)
        ax.set(title=f'pcf = {p:g}',xticks=[.01,.05,.10])
    fig.supxlabel('Marginal coal extraction cost (exc)')
    fig.supylabel('Convertible forest rate (cr)')
    axs[-1,-1].legend(handles=[Line2D([],[],marker='o',ls='',mfc='none',
        mec=f'C{["A","B","C","D","E","A-pop"].index(k)}',label=k) for k in cand.group.unique()],fontsize=8)
    finish(fig,'15_long_horizon_candidates')
    main_effect=read('sensitivity_main')
    interactions=read('sensitivity_interaction')
    fig,axs=plt.subplots(2,3,figsize=(12,7))
    for i,factor in enumerate(['pcf','cr','exc']):
        d=main_effect[main_effect.factors==factor]
        curves(axs[0,i],d[factor],d.mean_pp_mean)
        axs[0,i].set(xlabel=factor,ylabel='Marginal mean coal share (%)' if i==0 else '')
    for i,(a,b) in enumerate([('pcf','cr'),('pcf','exc'),('cr','exc')]):
        z=interactions[interactions.factors==f'{a}/{b}'].pivot(index=a,columns=b,values='mean_pp_mean')
        im=axs[1,i].pcolormesh(z.columns,z.index,z,cmap='viridis',vmin=0,vmax=100)
        axs[1,i].set(xlabel=b,ylabel=a)
    fig.colorbar(im,ax=axs[1,:].tolist(),label='Marginal mean coal share (%)')
    finish(fig,'16_factor_effects')
    series=read('selected_timeseries_rolling')
    representatives=cand.drop_duplicates('group').condition_id.tolist()
    fig,axs=plt.subplots(3,len(representatives),figsize=(2.6*len(representatives),7.8),sharex=True)
    for j,cid in enumerate(representatives):
        for i,(metric,label) in enumerate([('coal_share_pp','Coal share (%)'),('population','Population'),
                                           ('coal_procured','Coal procured (FU)')]):
            d=series[(series.condition_id==cid)&(series.metric==metric)]
            ax=axs[i,j]
            ax.fill_between(d.step,d.p10,d.p90,color='#3b729f',alpha=.2)
            ax.plot(d.step,d.rolling_mean,color='#3b729f')
            ax.axvline(600,color='gray',ls=':')
            if j==0:
                ax.set_ylabel(label)
            if i==0:
                ax.set_title(cid.replace('_',' '),fontsize=8)
    fig.supxlabel('Update step (50-step trailing windows)')
    finish(fig,'17_selected_trajectories')
    print(f'Matplotlib {matplotlib.__version__}, {len(list(FIG.glob("*.pdf")))} figures',flush=True)

if __name__=='__main__':
    main()
