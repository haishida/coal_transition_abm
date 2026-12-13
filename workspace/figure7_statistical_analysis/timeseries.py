"""Read selected members directly and keep only derived statistics."""
from collections import defaultdict
from hashlib import sha256
from zipfile import ZipFile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import OUT, ROOT, INPUT, save

def main():
    start=time.monotonic()
    candidates=pd.read_csv(OUT/'long_horizon_experiment_candidates.csv')
    reps=pd.read_csv(OUT/'representative_conditions.csv')
    spread=pd.read_csv(OUT/'replicate_distribution_summary.csv').nlargest(2,'sd_pp')
    selected=pd.concat([candidates,reps,spread]).drop_duplicates('condition_id').condition_id
    assert len(selected)<=30
    cols=['source','member','condition_id','seed','result_sha256']
    manifest=pd.read_csv(INPUT/'replicate_manifest.csv',usecols=cols)
    rows=manifest[manifest.condition_id.isin(selected)]
    assert len(rows)==len(selected)*100
    paths=defaultdict(dict)
    by_run=[]
    for source, group in rows.groupby('source'):
        with ZipFile(ROOT/source) as archive:
            for row in group.itertuples(index=False):
                raw=archive.read(row.member)
                assert sha256(raw).hexdigest()==row.result_sha256
                header,body=raw.split(b'\n',1)
                names=header.decode().strip().split(',')
                full=np.fromstring(body.replace(b'\n',b',').rstrip(b','),sep=',').reshape(801,-1)
                assert np.array_equal(full[:,0],np.r_[0,np.arange(800)])
                step=full[1:]
                pop,coal,share,wood=[step[:,names.index(col)].copy() for col in
                                    ['Population','Annual_coal_production','Coal_share','Average_wood_cost']]
                share[(coal==0)&(wood==0)]=np.nan
                metrics=np.array([share*100,pop,coal])
                paths[row.condition_id][row.seed]=metrics
                for name,v in zip(['coal_share_pp','population','coal_procured'],metrics):
                    late=v[600:]
                    a,b=late[:-1],late[1:]
                    ok=np.isfinite(a)&np.isfinite(b)
                    rho=np.corrcoef(a[ok],b[ok])[0,1] if ok.sum()>2 and np.ptp(a[ok])>0 and np.ptp(b[ok])>0 else np.nan
                    windows={f'mean_{i}_{j-1}':np.nanmean(v[i:j]) for i,j in
                             [(400,500),(500,600),(600,700),(700,800),(400,600),(600,800)]}
                    change=windows['mean_700_799']-windows['mean_600_699']
                    prev=windows['mean_600_699']-windows['mean_500_599']
                    by_run.append(dict(condition_id=row.condition_id,seed=row.seed,metric=name,lag1_600_799=rho,
                                       same_direction_last_two=bool(change*prev>0),**windows))
    run=pd.DataFrame(by_run).sort_values(['condition_id','seed','metric'])
    save('selected_timeseries_windows',run)
    ag=run.drop(columns='seed').groupby(['condition_id','metric']).mean().reset_index()
    save('selected_timeseries_window_summary',ag)
    trajectories=[]
    for cid in sorted(paths):
        a=np.array([paths[cid][s] for s in range(1,101)])
        for k,metric in enumerate(['coal_share_pp','population','coal_procured']):
            # Fifty-update trailing rolling means, then across-replicate percentiles.
            for step in range(49,800,10):
                w=a[:,k,step-49:step+1]
                good=np.isfinite(w).sum(1)>0
                values=np.nanmean(w[good],axis=1)
                if not len(values):
                    continue
                p10,p90=np.quantile(values,[.1,.9])
                trajectories.append(dict(condition_id=cid,metric=metric,step=step,n=len(values),
                                         rolling_mean=values.mean(),p10=p10,p90=p90))
    save('selected_timeseries_rolling',trajectories)
    print(f'{len(selected)} conditions, {len(rows)} matched ZIP members, {time.monotonic()-start:.2f} s',flush=True)

if __name__=='__main__':
    main()
