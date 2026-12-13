"""Compare legacy summaries and define auditable, inactive experiment plans."""
import numpy as np
import pandas as pd
from analyze import OUT, ROOT, KEY, digest, save

MODEL=ROOT/'Coal_Transition_ABM_Revision_v0_2'
REFERENCE={
    'integrated_800':MODEL/'figure7_integrated_analysis_800'/'condition_summary.csv',
    'public_figure7':MODEL/'coal_transition_abm-main'/'data'/'Figure7_data.csv',
}

def main():
    prefix=pd.read_csv(OUT/'prefix_means.csv')
    summaries=[]
    merged=prefix.copy()
    for name,path in REFERENCE.items():
        data=pd.read_csv(path).rename(columns=dict(fuel_needs_pc='pcf',Fuel_needs_pc='pcf',
                                                   cultivable_rate='cr',ex_cost_Coal='exc'))
        value='mean_600_799_mean' if name=='integrated_800' else 'Coal_share'
        for col in KEY[1:]:
            data[col]=data[col].round(6)
        data['old_'+name]=data[value]*100
        cols=KEY[1:]+['old_'+name]
        if 'n_runs' in data:
            cols+=['n_runs']
        merged=merged.merge(data[cols],on=KEY[1:],validate='one_to_one')
        assert len(merged)==1000
        options=[('all',merged)]
        if 'n_runs' in data:
            options+=list(merged.groupby('n_runs'))
        for subset,part in options:
            for base in ['n20_pp','n100_pp']:
                old=part['old_'+name]
                d=part[base]-old
                summaries.append(dict(reference=name,sha256=digest(path),old_n=subset,new_column=base,
                    conditions=len(part),mae_pp=d.abs().mean(),max_pp=d.abs().max(),
                    discordant_10=((old>=10)!=(part[base]>=10)).sum(),
                    discordant_50=((old>=50)!=(part[base]>=50)).sum()))
    save('legacy_comparison_conditions',merged)
    save('legacy_comparison_summary',summaries)
    cand=pd.read_csv(OUT/'long_horizon_experiment_candidates.csv')
    baseline=pd.read_csv(OUT/'condition_diagnostics.csv')
    uc=pd.read_csv(OUT/'condition_uncertainty_summary.csv')
    priorities=pd.read_csv(OUT/'additional_replication_candidates.csv')
    min_ids=[]
    for group in ['A','B','C','E','A-pop']:
        avail=cand[(cand.group==group)&~cand.condition_id.isin(min_ids)]
        if group=='C':
            for threshold in [10,50]:
                min_ids.extend(avail[(avail.mean_pp-threshold).abs()<=2].condition_id.head(1))
        else:
            min_ids.extend(avail.condition_id.head(1))
    standard=list(dict.fromkeys(cand.condition_id))
    comprehensive=list(dict.fromkeys(standard+
        priorities.query("priority=='threshold_ci'").condition_id.tolist()+
        baseline.nlargest(20,'abs_mean').condition_id.tolist()))
    # Each non-overlapping phase is a fresh run unless a validated checkpoint exists.
    designs=[
        ('minimal','long',min_ids,20,1600,1,'A・B・両閾値の候補・安定対照・人口変動を先行確認'),
        ('standard','long',standard,30,3200,1,'主要候補で中期軌跡と400–800更新の区間差を比較'),
        ('standard','extra',priorities.query("priority=='threshold_ci'").condition_id.tolist(),100,800,101,
         '点別閾値区間を含む全条件で平均の精度を再評価'),
        ('comprehensive','long',comprehensive,50,3200,1,'閾値区間と絶対変動上位も長期比較に含める'),
        ('comprehensive','extended',baseline.nlargest(6,'abs_mean').condition_id.tolist(),20,6400,1,
         '3200更新でも時間差が残った場合の上限枠'),
        ('comprehensive','extra',list(dict.fromkeys(priorities.query("priority=='threshold_ci'").condition_id.tolist()+
            uc.nlargest(20,'t_halfwidth_pp').condition_id.tolist())),200,800,101,'点別閾値帯と精度の下位20条件を再評価'),
    ]
    phases,items=[],[]
    for plan,phase,ids,n,steps,seed,why in designs:
        total=len(ids)*n
        updates=total*steps
        # F7-001 records: 7520 runs × 800 updates in 97m19.510s for batch 01.
        hours=updates/(7520*800)*(97*60+19.510)/3600
        phases.append(dict(plan=plan,phase=phase,conditions=len(ids),replicates=n,steps=steps,
            simulations=total,updates=updates,reference_batch_hours=hours,selection=why,
            value='800更新からの持続・減衰を区別' if phase!='extra' else '反復間不確実性を縮小',
            environment='OCTOPUS（承認後）',limitation='800更新実績に更新数を比例させた参考値。時刻・規模・条件で実効速度は変わる'))
        items.extend(dict(plan=plan,phase=phase,condition_id=cid,seed_start=seed,seed_end=seed+n-1,steps=steps)
                     for cid in ids)
    phases_df=pd.DataFrame(phases)
    summary=phases_df.groupby('plan')[['simulations','updates','reference_batch_hours']].sum().reset_index()
    summary['unique_conditions']=[len({i['condition_id'] for i in items if i['plan']==p}) for p in summary.plan]
    save('proposed_additional_experiment_designs',phases_df)
    save('proposed_additional_experiment_totals',summary)
    save('proposed_experiment_conditions',items)

if __name__=='__main__':
    main()
