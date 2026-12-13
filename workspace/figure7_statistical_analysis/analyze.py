"""F7-002 statistical analysis, version 1.0."""
from pathlib import Path
from hashlib import file_digest
import json
import platform
import resource
import time

import contourpy
import numpy as np
import pandas as pd
from scipy import stats, ndimage
from scipy.interpolate import RegularGridInterpolator
import scipy

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
INPUT = ROOT / 'figure7_data_integration'
SIZES = [5,10,20,30,40,50,60,70,80,90,100]
LEVELS = [10,20,40,50,60,80,90]
MAIN = [10,50]
KEY = ['condition_id','pcf','cr','exc']
SUB_SEED, BOOT_SEED = 700201, 700202
Q = [.05,.25,.5,.75,.95]

def save(name, data):
    dest = OUT / (name + '.csv')
    tmp = dest.with_suffix('.tmp')
    pd.DataFrame(data).to_csv(tmp,index=False)
    tmp.replace(dest)

def digest(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()

def load():
    checks, tables, dictionary = [], [], []
    definitions = pd.read_csv(INPUT/'data_dictionary.csv')
    expected = {name: h for h,name in (line.split() for line in (INPUT/'SHA256SUMS.txt').read_text().splitlines())}
    for name in ['figure7_replicate_summary.csv','figure7_condition_summary.csv','replicate_manifest.csv']:
        path = INPUT/name
        h = digest(path)
        assert h == expected[name], name
        df = pd.read_csv(path, dtype={'batch':str})
        checks.append(dict(file=name,sha256=h,rows=len(df),columns=len(df.columns)))
        for col in df:
            dictionary.append(dict(file=name,column=col,dtype=str(df[col].dtype),available=df[col].count()))
        tables.append(df)
    r,c,m = tables
    r = r.sort_values(['pcf','cr','exc','seed']).reset_index(drop=True)
    c = c.sort_values(['pcf','cr','exc']).reset_index(drop=True)
    m = m.sort_values(['pcf','cr','exc','seed']).reset_index(drop=True)
    assert (len(r),len(c),len(m)) == (100000,1000,100000)
    columns = KEY + ['seed','filename_seed','result_sha256','source','member','machine','batch','model_version','validation']
    pd.testing.assert_frame_equal(r[columns],m[columns])
    assert (r.seed == r.filename_seed).all() and (r.model_version == 'v0.2').all()
    assert (c.model_version == 'v0.2').all() and (r.validation == 'valid').all()
    assert (r.data_rows == 801).all() and (r.late_rows == 200).all()
    assert not r.duplicated(['condition_id','seed']).any()
    assert np.array_equal(r.seed.to_numpy().reshape(-1,100), np.tile(np.arange(1,101),(1000,1)))
    grid = r[KEY].iloc[::100].reset_index(drop=True)
    pd.testing.assert_frame_equal(grid,c[KEY])
    expected_grid = (np.array(list(np.ndindex(10,10,10))) + 1) * [.5,.1,.01]
    assert np.allclose(grid[KEY[1:]],expected_grid,atol=1e-12,rtol=0)
    x = r.coal_share_late_mean.to_numpy().reshape(1000,100)*100
    assert np.isfinite(x).all() and ((x>=0)&(x<=100)).all()
    assert np.allclose(x.mean(1),c.coal_share_mean*100,atol=1e-10,rtol=0)
    save('input_hashes',checks)
    save('input_column_inventory',dictionary)
    save('input_column_definitions_F7_001',definitions)
    return r,c,grid,x

def keyed(grid, **values):
    return grid.assign(**values)

def intervals(x):
    n = np.isfinite(x).sum(1)
    mean = np.nanmean(x,axis=1)
    sd = np.nanstd(x,axis=1,ddof=1)
    se = sd / np.sqrt(n)
    hw = stats.t.ppf(.975,n-1)*se
    return n,mean,sd,se,hw

def error_summary(err):
    flat = np.abs(err).ravel()
    return dict(mae_pp=flat.mean(), median_pp=np.median(flat),rmse_pp=np.sqrt(np.mean(flat**2)),
                **{f'p{q}_pp':np.percentile(flat,q) for q in [90,95,99]},max_pp=flat.max(),
                **{f'gt_{t}_count':int((flat>t).sum()) for t in [.5,1,2,5]})

def replication(r,g,x,mu):
    prefix={n:x[:,:n].mean(1) for n in SIZES}
    save('prefix_means',keyed(g,**{f'n{n}_pp':v for n,v in prefix.items()}))
    save('replication_count_diagnostics',[dict(n=n,**error_summary(v-mu)) for n,v in prefix.items()])
    rng=np.random.default_rng(SUB_SEED)
    subs, pooled, classified = [],[],[]
    for n in SIZES:
        weights=np.zeros((100,1000))
        for j in range(1000):
            weights[rng.choice(100,size=n,replace=False),j]=1/n
        v=x @ weights if n<100 else np.broadcast_to(mu[:,None],(1000,1000))
        a=np.abs(v-mu[:,None])
        row=dict(n=n, mae_pp=a.mean(1),p95_pp=np.quantile(a,.95,axis=1),max_pp=a.max(1))
        row.update({f'within_{t}_fraction':(a<=t).mean(1) for t in [.5,1,2]})
        overall=error_summary(a)
        overall.update({f'within_{t}_fraction':(a<=t).mean() for t in [.5,1,2]})
        for level in LEVELS:
            flags=v>=level
            base=mu[:,None]>=level
            agree=flags==base
            row[f'agree_{level}']=agree.mean(1)
            overall[f'agree_{level}']=agree.mean()
            if n in [20,40,60,80,100]:
                classified.append(keyed(g,n=n,threshold_pp=level,distance_pp=mu-level,
                    agreement_fraction=agree.mean(1),below_to_above=(flags & ~base).mean(1),
                    above_to_below=(~flags & base).mean(1)))
        subs.append(keyed(g,**row))
        pooled.append(dict(n=n,**overall))
    save('subsampling_summary',pd.concat(subs))
    save('subsampling_pooled',pooled)
    save('subsampling_classification',pd.concat(classified))
    blocks, provenance, pairs=[],[],[]
    for size in [20,50]:
        means=x.reshape(1000,-1,size).mean(2)
        for i,start in enumerate(range(0,100,size)):
            end=start+size
            blocks.append(keyed(g,n=size,start_seed=start+1,end_seed=end,mean_pp=means[:,i],
                                sd_pp=x[:,start:end].std(1,ddof=1)))
            block=r[r.seed.between(start+1,end)]
            for (machine,batch), grp in block.groupby(['machine','batch'],dropna=False):
                provenance.append(dict(n=size,start_seed=start+1,end_seed=end,machine=machine,batch=batch,
                                       replicates=len(grp),conditions=grp.condition_id.nunique()))
            for j in range(i):
                pairs.append(dict(n=size,start_a=j*size+1,start_b=start+1,
                                  **error_summary(means[:,i]-means[:,j])))
    save('independent_seed_block_comparison',pd.concat(blocks))
    save('independent_seed_block_pairs',pairs)
    save('seed_block_provenance',provenance)
    condition_provenance = pd.concat([
        r.assign(n=size,start_seed=((r.seed-1)//size)*size+1)
        .groupby(['condition_id','n','start_seed','machine','batch'],dropna=False).size().reset_index(name='replicates')
        for size in [20,50]])
    save('seed_block_condition_provenance',condition_provenance)
    d=pd.concat(blocks).query('n==20').pivot(index='condition_id',columns='start_seed',values='mean_pp')
    mapping=r.query('seed==1').set_index('condition_id')
    d=d.join(mapping[['machine','batch']]).reset_index()
    source_rows=[]
    for (machine,batch),group in d.groupby(['machine','batch'],dropna=False):
        for a,b in [(1,21),(1,41),(21,41),(41,61),(61,81)]:
            delta=group[b]-group[a]
            source_rows.append(dict(first_machine=machine,first_batch=batch,seed_a=a,seed_b=b,
                                    conditions=len(group),signed_mean_pp=delta.mean(),
                                    mean_abs_pp=delta.abs().mean()))
    save('seed_block_source_stratified',source_rows)
    return prefix

def bootstrap(x):
    rng=np.random.default_rng(BOOT_SEED)
    weights=rng.multinomial(100,np.full(100,.01),size=2000).T / 100
    return x @ weights

def geometry(v,level):
    lines=contourpy.contour_generator(x=np.arange(1,11)/100,y=np.arange(1,11)/10,z=v).lines(level)
    return len(lines),sum(len(line)>2 and np.array_equal(line[0],line[-1]) for line in lines)

def thresholds(g,prefix,boot,mu,hw,lo,hi):
    summaries, disagree, spatial, topo, edges, draws = [],[],[],[],[],[]
    for level in LEVELS:
        base=mu>=level
        for n in [20,40,60,80,100]:
            v=prefix[n]
            flag=v>=level
            change=flag!=base
            summaries.append(dict(n=n,threshold_pp=level,above=flag.sum(),fraction=flag.mean(),
                                  agreement=(~change).sum(),disagreement=change.sum(),
                                  t_ci_contains=((mu-hw<=level)&(mu+hw>=level)).sum(),
                                  boot_ci_contains=((lo<=level)&(hi>=level)).sum()))
            disagree.append(keyed(g,n=n,threshold_pp=level,n_mean_pp=v,distance_pp=mu-level,
                                  direction=np.where(flag,'below_to_above','above_to_below'))[change])
        if level not in MAIN:
            continue
        flags=boot>=level
        spatial.append(keyed(g,threshold_pp=level,mean_pp=mu,bootstrap_ge=flags.mean(1),
            t_ci_class=np.where(mu+hw<level,'below',np.where(mu-hw>level,'above','contains')),
            bootstrap_ci_class=np.where(hi<level,'below',np.where(lo>level,'above','contains'))))
        for k,pcf in enumerate(np.arange(1,11)/2):
            field=boot[100*k:100*(k+1)].T.reshape(-1,10,10)
            ref=mu[100*k:100*(k+1)].reshape(10,10)
            counts=np.array([geometry(v,level) for v in field])
            areas=(field>=level).mean((1,2))
            # Cell-midpoint integration on a dense grid within the observed rectangle.
            dense=(np.arange(72)+.5)/72
            points=np.stack(np.meshgrid(.1+.9*dense,.01+.09*dense,indexing='ij'),axis=-1)
            axes=(np.arange(1,11)/10,np.arange(1,11)/100)
            spatial_area=np.concatenate([
                (RegularGridInterpolator(axes,chunk.transpose(1,2,0))(points)>=level).mean((0,1))
                for chunk in np.array_split(field,32)])
            ref_area=(RegularGridInterpolator(axes,ref)(points)>=level).mean()
            area05,area50,area95=np.quantile(spatial_area,[.05,.5,.95])
            topo.append(dict(pcf=pcf,threshold_pp=level,metric='bilinear_area_fraction',
                             p05=area05,median=area50,p95=area95,reference=ref_area))
            comps=np.array([ndimage.label(v>=level)[1] for v in field])
            for label,count in [('segments',counts[:,0]),('closed_loops',counts[:,1]),('grid_regions',comps)]:
                for value in np.unique(count):
                    topo.append(dict(pcf=pcf,threshold_pp=level,metric=label,count=value,draws=(count==value).sum()))
            draws.append(pd.DataFrame(dict(pcf=pcf,threshold_pp=level,draw=np.arange(1,len(field)+1),
                                          grid_fraction=areas,bilinear_area_fraction=spatial_area,segments=counts[:,0],loops=counts[:,1],regions=comps)))
            a05,a50,a95=np.quantile(areas,[.05,.5,.95])
            topo.append(dict(pcf=pcf,threshold_pp=level,metric='grid_classified_fraction',p05=a05,median=a50,p95=a95,
                             reference=(ref>=level).mean(),reference_segments=geometry(ref,level)[0]))
            for axis in [0,1]:
                a,b=(field[:,:-1,:],field[:,1:,:]) if axis==0 else (field[:,:,:-1],field[:,:,1:])
                cross=(a>=level)!=(b>=level)
                for i,j in np.ndindex(cross.shape[1:]):
                    ok=cross[:,i,j]
                    if not ok.any():
                        continue
                    frac=(level-a[ok,i,j])/(b[ok,i,j]-a[ok,i,j])
                    p05,p50,p95=np.quantile(frac,[.05,.5,.95])
                    edges.append(dict(pcf=pcf,threshold_pp=level,cr_start=(i+1)/10,exc_start=(j+1)/100,
                                      varying_axis=['cr','exc'][axis],p_cross=ok.mean(),fraction_p05=p05,
                                      fraction_p50=p50,fraction_p95=p95))
    save('threshold_classification_summary',summaries)
    save('threshold_classification_disagreement',pd.concat(disagree))
    save('contour_uncertainty_summary',pd.concat(spatial))
    save('contour_topology',topo)
    save('contour_edge_crossing',edges)
    save('contour_bootstrap_panel_draws',pd.concat(draws))

def distributions(g,x,mu,sd,hw,boot,r):
    lo,hi=np.quantile(boot,[.025,.975],axis=1)
    q=np.quantile(x,Q,axis=1)
    uncertainty=keyed(g,n=100,n_valid=100,mean_pp=mu,sd_pp=sd,mcse_pp=sd/10,t_halfwidth_pp=hw,
        t_lower_pp=mu-hw,t_upper_pp=mu+hw,boot_lower_pp=lo,boot_upper_pp=hi,
        boot_halfwidth_pp=(hi-lo)/2,minimum_pp=x.min(1),maximum_pp=x.max(1),
        p05_pp=q[0],p25_pp=q[1],median_pp=q[2],p75_pp=q[3],p95_pp=q[4],iqr_pp=q[3]-q[1])
    save('condition_uncertainty_summary',uncertainty)
    targets=[.25,.5,1,2]
    required={}
    for t in targets:
        # Exact integer solution to the plug-in t half-width inequality.
        high=np.maximum(2,np.ceil((stats.t.ppf(.975,1)*sd/t)**2).astype(int))
        low=np.full(len(sd),2)
        while (low<high).any():
            mid=(low+high)//2
            ok=stats.t.ppf(.975,mid-1)*sd/np.sqrt(mid)<=t
            high=np.where(ok,mid,high)
            low=np.where(ok,low,mid+1)
        required[f'n_target_{t}_pp']=low
    save('required_replication_estimates',keyed(g,**required))
    iqr=q[3]-q[1]
    skew=np.full(len(g),np.nan)
    kurt=skew.copy()
    variable=sd>1e-12
    skew[variable]=stats.skew(x[variable],axis=1,bias=False)
    kurt[variable]=stats.kurtosis(x[variable],axis=1,bias=False)
    # Sensitivity to histogram resolution and origin. Screen, not a dip test.
    def separated(edges):
        hist=np.array([np.histogram(row,bins=edges)[0] for row in x])
        result=[]
        for h in hist:
            j=np.flatnonzero((h>=5)&(h>=np.r_[0,h[:-1]])&(h>=np.r_[h[1:],0]))
            result.append(any(h[a+1:b].min() <= min(h[a],h[b])/2 for a in j for b in j if b-a>=2))
        return np.array(result)
    peaks=separated(np.arange(0,101,5))
    narrow=separated(np.arange(0,101,2.5))
    shifted=separated(np.r_[0,np.arange(2.5,100,5),100])
    low,mid,high=(x<10).sum(1),((x>=10)&(x<50)).sum(1),(x>=50).sum(1)
    strict_low,strict_high=(x<20).sum(1),(x>=80).sum(1)
    dist=keyed(g,mean_pp=mu,sd_pp=sd,skewness=skew,excess_kurtosis=kurt,
        tukey_outliers=((x<q[1,:,None]-1.5*iqr[:,None])|(x>q[3,:,None]+1.5*iqr[:,None])).sum(1),
        histogram_separated_peaks=peaks,peak_screen_2_5pp=narrow,peak_screen_shifted_5pp=shifted,low_count=low,mid_count=mid,high_count=high,
        strict_low_count=strict_low,strict_high_count=strict_high,mixed=(low>0)&(high>0),
        strict_mixed=(strict_low>0)&(strict_high>0),minimum_pp=x.min(1),maximum_pp=x.max(1),
        final_zero_population=r.final_zero_population.to_numpy().reshape(-1,100).sum(1),
        ever_zero_population=(r.zero_population_pre_coal.astype(bool)|r.zero_population_post_coal.astype(bool))
                             .to_numpy().reshape(-1,100).sum(1))
    save('replicate_distribution_summary',dist)
    z=stats.norm.ppf(.975)
    rows=[]
    for level in LEVELS:
        hits=(x>=level).sum(1)
        p=hits/100
        center=(p+z*z/200)/(1+z*z/100)
        width=z*np.sqrt(p*(1-p)/100+z*z/40000)/(1+z*z/100)
        rows.append(keyed(g,threshold_pp=level,hits=hits,n=100,fraction=p,
                          wilson_lower=np.clip(center-width,0,1),wilson_upper=np.clip(center+width,0,1)))
    save('coal_dependence_probability',pd.concat(rows))
    return lo,hi,dist

def temporal(r,g,mu,sd,hw):
    results=[]
    for metric,scale in [('coal_share',100),('population',1),('coal_procured',1),
                         ('cropland_cells',1),('forest_cells',1),('wood_stock',1),
                         ('degraded_cells',1),('food_production',1)]:
        col=f'{metric}_600_699'
        if col not in r or not r[col].notna().any():
            results.append(keyed(g,metric=metric,n=0))
            continue
        early=r[col].to_numpy().reshape(-1,100)*scale
        late=r[f'{metric}_700_799'].to_numpy().reshape(-1,100)*scale
        d=late-early
        n,mean,s,mcse,h=intervals(d)
        a=np.abs(d)
        p=np.ones(len(g))
        np.divide(mean,mcse,out=p,where=mcse>0)
        p=np.where(mcse>0,2*stats.t.sf(np.abs(p),n-1),np.where(mean==0,1,0))
        rel=np.full_like(a,np.nan)
        np.divide(a*100,early,out=rel,where=early>1e-12)
        rel_count=np.isfinite(rel).sum(1)
        rel_mean=np.full(len(g),np.nan)
        np.divide(np.nansum(rel,axis=1),rel_count,out=rel_mean,where=rel_count>0)
        row=keyed(g,metric=metric,n=n,early_mean=early.mean(1),late_mean=late.mean(1),
            signed_mean=mean,signed_sd=s,t_lower=mean-h,t_upper=mean+h,p=p,
            bh_q=stats.false_discovery_control(p,method='bh'),
            abs_mean=a.mean(1),abs_median=np.median(a,axis=1),abs_max=a.max(1),
            relative_abs_mean_pct=rel_mean,n_relative=rel_count)
        for q in [90,95,99]:
            row[f'abs_p{q}']=np.percentile(a,q,axis=1)
        if metric=='coal_share':
            for t in [.5,1,2,5]:
                row[f'abs_gt_{t}_fraction']=(a>t).mean(1)
        results.append(row)
    combined=pd.concat(results,ignore_index=True)
    save('temporal_stability_summary',combined)
    coal=results[0].copy()
    pop=results[1]
    coal['population_abs_change']=pop.abs_mean
    coal['population_rel_abs_pct']=pop.relative_abs_mean_pct
    coal['population_mean']=r.population_late_mean.to_numpy().reshape(-1,100).mean(1)
    coal['within_run_step_sd_pp']=r.coal_share_late_sd.to_numpy().reshape(-1,100).mean(1)*100
    coal['mean_pp']=mu
    coal['replicate_sd_pp']=sd
    coal['t_halfwidth_pp']=hw
    coal['threshold_distance_pp']=np.min(np.abs(mu[:,None]-MAIN),axis=1)
    coal['population_flag']=(coal.abs_mean<=1)&(coal.population_rel_abs_pct>=10)
    save('temporal_instability_candidates',coal[(coal.abs_mean>2)|(coal.signed_mean.abs()>1)|coal.population_flag])
    save('condition_diagnostics',coal)
    cols=['pcf','cr','exc','population_mean','mean_pp','replicate_sd_pp','within_run_step_sd_pp','t_halfwidth_pp','abs_mean']
    associations=[]
    for response,predictors in [('t_halfwidth_pp',cols[:6]),('t_halfwidth_pp',['within_run_step_sd_pp','abs_mean']),
                                ('abs_mean',cols[:7])]:
        for predictor in predictors:
            coef=stats.spearmanr(coal[predictor],coal[response]).statistic
            associations.append(dict(response=response,predictor=predictor,spearman_rho=coef))
    save('associations',associations)
    save('temporal_by_cr',coal.groupby('cr').agg(mean_abs_pp=('abs_mean','mean'),
        conditions_gt2=('abs_mean',lambda v:(v>2).sum()),median_population=('population_mean','median')).reset_index())
    return coal

def select(g,coal,dist,hw):
    t=coal.copy()
    t['strict_mixed']=dist.strict_mixed
    t['mixed']=dist.mixed
    t['mixed_balance']=dist[['low_count','high_count']].min(axis=1)
    t['stable_score']=t.abs_mean+t.population_rel_abs_pct.fillna(np.inf)/10
    t['directional_magnitude']=t.signed_mean.abs()
    selection=[
        ('A','終盤の反復内絶対差が大きい',t.nlargest(4,'abs_mean')),
        ('B','終盤の符号付き平均差が大きい、またはFDR調整後のq値が小さい',
         pd.concat([t.nlargest(4,'directional_magnitude'),t.nsmallest(2,'bh_q')]).drop_duplicates('condition_id')),
        ('C','10%または50%から2 pp以内で終盤絶対差が大きい',t[t.threshold_distance_pp<=2].nlargest(4,'abs_mean')),
        ('D','低・高依存の両端のうち少ない側の反復数が多い',t[t.mixed].nlargest(4,'mixed_balance')),
        ('E','石炭依存率と人口の終盤変化が小さい対照',pd.concat([
            t[t.mean_pp<10].nsmallest(1,'stable_score'),
            t[t.mean_pp.between(10,50,inclusive='left')].nsmallest(1,'stable_score'),
            t[t.mean_pp>=50].nsmallest(1,'stable_score')])),
        ('A-pop','石炭依存率の絶対差1 pp以下で人口の相対変化が上位',t[t.abs_mean<=1].nlargest(2,'population_rel_abs_pct')),
    ]
    candidates=pd.concat([subset.assign(group=group,reason=reason) for group,reason,subset in selection])
    keep=KEY+['group','reason','mean_pp','abs_mean','signed_mean','population_mean','population_rel_abs_pct',
              'threshold_distance_pp','t_halfwidth_pp','mixed','strict_mixed']
    save('long_horizon_experiment_candidates',candidates[keep])
    reps=pd.concat([
        dist[dist.mean_pp<10].nsmallest(1,'sd_pp').assign(role='Stable low'),
        dist[dist.mean_pp.between(10,50,inclusive='left')].nsmallest(1,'sd_pp').assign(role='Stable intermediate'),
        dist[dist.mean_pp.between(10,50,inclusive='left')].nlargest(1,'sd_pp').assign(role='Variable intermediate'),
        dist[dist.mean_pp>=50].nsmallest(1,'sd_pp').assign(role='Stable high'),
        dist.loc[t[t.mixed].nlargest(2,'mixed_balance').index].assign(role='Mixed'),
        dist.loc[(t.threshold_distance_pp/hw.clip(min=1e-15)).nsmallest(2).index].assign(role='Threshold'),
        dist[dist.peak_screen_2_5pp | dist.peak_screen_shifted_5pp].nlargest(2,'sd_pp').assign(role='Histogram screen')])
    save('representative_conditions',reps)
    additional=keyed(g,mean_pp=t.mean_pp,t_halfwidth_pp=hw,threshold_distance_pp=t.threshold_distance_pp,
                     mixed=t.mixed)
    additional['priority']=np.select([t.threshold_distance_pp<=hw,hw>1,t.mixed],
        ['threshold_ci','precision','distribution_frequency'],default='retain_100')
    save('additional_replication_candidates',additional)
    return candidates

def crosscheck(x,mu,hw,coal,r):
    d=(r.coal_share_700_799-r.coal_share_600_699).abs()*100
    assert np.allclose(d,r.coal_share_absolute_difference*100,atol=1e-10,rtol=0)
    rows=[]
    def record(metric,value,expected,decimals):
        tol=0 if decimals==0 else .5*10**(-decimals)
        rows.append(dict(metric=metric,recalculated=value,preliminary=expected,difference=value-expected,
                         status='match' if abs(value-expected)<=tol+1e-12 else 'review'))
    for n,v in zip([20,40,60,80],[.276,.166,.095,.074]):
        record(f'prefix_{n}_mae_pp',np.abs(x[:,:n].mean(1)-mu).mean(),v,3)
    for label,v,ref,decimals in [('mean',hw.mean(),.398,3),('median',np.median(hw),.226,3),
                                 ('max',hw.max(),1.573,3),('le_1',(hw<=1).sum(),873,0)]:
        record('halfwidth_'+label,v,ref,decimals)
    for lev,v,k in [(10,442,6),(50,270,9)]:
        record(f'mean_ge_{lev}',(mu>=lev).sum(),v,0)
        record(f'ci_contains_{lev}',((mu-hw<=lev)&(mu+hw>=lev)).sum(),k,0)
    for label,v,ref,decimals in [('mean',d.mean(),.700,3),('median',d.median(),.326,3),
        ('max',d.max(),21.002,3),('conditions_gt2',(coal.abs_mean>2).sum(),43,0)]:
        record('temporal_'+label,v,ref,decimals)
    save('preliminary_results_crosscheck',rows)

def sensitivity(coal):
    measures=['mean_pp','replicate_sd_pp','population_mean','abs_mean','t_halfwidth_pp']
    for name,keys in [('main',['pcf','cr','exc']),('interaction',[('pcf','cr'),('pcf','exc'),('cr','exc')])]:
        frames=[]
        for key in keys:
            columns=[key] if isinstance(key,str) else list(key)
            part=coal.groupby(columns)[measures].agg(['mean','std','count'])
            part.columns=['_'.join(col) for col in part.columns]
            frames.append(part.reset_index().assign(factors='/'.join(columns)))
        save('sensitivity_'+name,pd.concat(frames,ignore_index=True))

def main():
    start=time.monotonic()
    r,c,g,x=load()
    _,mu,sd,_,hw=intervals(x)
    prefix=replication(r,g,x,mu)
    print('A complete',flush=True)
    boot=bootstrap(x)
    lo,hi,dist=distributions(g,x,mu,sd,hw,boot,r)
    thresholds(g,prefix,boot,mu,hw,lo,hi)
    print('B–D complete',flush=True)
    coal=temporal(r,g,mu,sd,hw)
    select(g,coal,dist,hw)
    crosscheck(x,mu,hw,coal,r)
    sensitivity(coal)
    meta=dict(version='1.0',python=platform.python_version(),platform=platform.platform(),
        numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,contourpy=contourpy.__version__,
        subsample_seed=SUB_SEED,subsample_draws=1000,bootstrap_seed=BOOT_SEED,bootstrap_draws=2000,
        duration_seconds=time.monotonic()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    (OUT/'analysis_environment.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('E–F complete',flush=True)

if __name__=='__main__':
    main()
