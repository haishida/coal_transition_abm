"""Analyze T5-A1 outputs without rerunning the agent-based model."""
from pathlib import Path
import math

import numpy as np
import pandas as pd
from scipy.stats import t

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
SCOPES = ("all_activity", "non_doll_activity", "non_doll_end")
THRESHOLDS = (.2,.5,.8)
PAIR_KEYS = ["condition","seed"]
GROUP_KEYS = ["condition","mode"]
END_METRICS = [f"{s}_{m}" for s in SCOPES for m in ("share","coal","wood","fuel")] + [
    "population_all","population_non_doll","population_doll","farm","forest","waste",
    "convertible_forest","nonconvertible_forest","K","wood_stock"]


def output(frame, name):
    frame.to_csv(OUT/f"{name}.csv", index=False)


def summary(v):
    v = np.asarray(pd.Series(v).dropna(), dtype=float)
    n = len(v)
    if not n:
        return dict(n=0,mean=np.nan,sd=np.nan,se=np.nan,ci_low=np.nan,ci_high=np.nan,
                    median=np.nan,minimum=np.nan,maximum=np.nan)
    mean = v.mean()
    sd = v.std(ddof=1) if n>1 else np.nan
    se = sd/math.sqrt(n)
    half = t.ppf(.975,n-1)*se if n>1 else np.nan
    return dict(n=n,mean=mean,sd=sd,se=se,ci_low=mean-half,ci_high=mean+half,
                median=np.median(v),minimum=v.min(),maximum=v.max())


def first(series):
    return int(series.index[np.flatnonzero(series.to_numpy())[0]]) if series.any() else np.nan


def sustained(series, limit):
    flag = series.ge(limit)
    end = first(flag.rolling(20).sum().eq(20))
    return (end-19,end) if pd.notna(end) else (np.nan,np.nan)


def legacy_step(path, k):
    f=pd.read_csv(path/"forest.csv")
    d=f.rename(columns={"population_with_doll":"population_all","population":"population_non_doll","stock":"wood_stock"})
    d=d[["Step","population_all","population_non_doll","farm","forest","waste","mine","desert","wood_stock"]].copy()
    d["population_doll"]=d.population_all-d.population_non_doll
    for s,p in zip(SCOPES,("activity_all_","activity_non_doll_","")):
        for fuel in ("wood","coal"):
            d[f"{s}_{fuel}"]=f[p+fuel] if p else f[f"{fuel}_end_non_doll"]
        d[f"{s}_fuel"]=d[f"{s}_coal"]+d[f"{s}_wood"]
        d[f"{s}_share"]=d[f"{s}_coal"]/d[f"{s}_fuel"].replace(0,np.nan)
    assert np.array_equal(k.Step.to_numpy(),d.Step.to_numpy())
    for target,source in (("convertible_forest","convertible_forest"),("nonconvertible_forest","nonconvertible_forest"),
                          ("K","potential_farm_cells")):
        d[target]=k[source].to_numpy()
    return d


def event_rows(path, run, d, k_flags):
    keys={k:run[k] for k in ("condition","mode","seed")}
    if run["mode"]=="coal_only":
        event=pd.read_csv(path/"t5_event.csv")
        ring=pd.read_csv(path/"t5_event_cells.csv").query("center == 0")
        core=pd.read_csv(path/"t5_event_cells.csv").query("center == 1").iloc[0]
        metrics=dict(new_dolls=int(ring.new_dolls.sum()), removed_ring=int(ring.removed_at_event.sum()),
                     forced_resident_adoptions=int(ring.resident_preference_changes.sum()),
                     new_forced_coal=int(ring.new_forced_coal.sum()),
                     ring_type_changes=int((ring.type_before!=ring.type_after).sum()),
                     ring_cultivable_changes=int((ring.cultivable_before!=ring.cultivable_after).sum()),
                     center_old_humans=int(core.old_humans),center_removed_at_event=int(core.removed_at_event),
                     center_exited_after_event=int(core.old_exited_after_event), center_type_before=core.type_before,
                     center_type_after=core.type_after)
        return [{**keys,**r,**(metrics if r["phase"]=="after_event" else {})} for r in event.to_dict("records")]
    intro=pd.read_csv(path/"introduction.csv")
    before=d.loc[29]
    end=d.loc[30]
    assert intro.pre_population.nunique()==1 and intro.pre_population.iloc[0]==before.population_non_doll
    assert len(intro)==8 and int(intro.new_doll.sum())==8
    old_types=intro.before_type.value_counts()
    # A reconstructed center flag says whether the center was nonconvertible Forest.
    # If the flag is True, the center's prior land use is otherwise unrecorded.
    false_center=bool(k_flags["false_removed_from_forest_at_mine"])
    possible=("Forest",) if false_center else ("Forest","Farm","Waste")
    metrics=("population_all","population_non_doll","population_doll","farm","forest","waste","mine","desert",
             "convertible_forest","nonconvertible_forest","K")
    event=[dict(keys,Step=30,phase=phase) | {m:float(row[m]) for m in metrics}
           for phase,row in (("before",before),("end_step",end))]
    after=dict(keys,Step=30,phase="after_event",K=int(end.K),mine=1,desert=int(before.desert),
               new_dolls=int(intro.new_doll.sum()),removed_ring=int(intro.old_residents.sum()),
               forced_resident_adoptions=0,new_forced_coal=int(intro.new_doll.sum()),
               ring_type_changes=int((intro.before_type!="Farm").sum()),
               ring_cultivable_changes=int(k_flags["false_to_true_at_ring"]),
               center_removed_at_event=0,center_type_before="Forest" if false_center else None,
               center_type_after="Mine")
    adjusted={land:int(before[land.lower()])-int(old_types.get(land,0))+(8 if land=="Farm" else 0)
              for land in ("Forest","Farm","Waste")}
    for land, count in adjusted.items():
        valid=[count-int(land==center_type) for center_type in possible if adjusted[center_type]>0]
        if len(set(valid))==1:
            after[land.lower()]=valid[0]
        if valid:
            after[f"{land.lower()}_min"]=min(valid)
            after[f"{land.lower()}_max"]=max(valid)
    return [event[0],after,event[1]]


def main():
    runs=pd.read_csv(OUT/"replicate_provenance.csv")
    assert len(runs)==240 and not runs.duplicated(["condition","mode","seed"]).any()
    t4=ROOT/"forest_convertibility_audit"
    k=pd.read_csv(t4/"realized_convertibility_time_series.csv")
    k_groups=k.groupby(["experiment","seed"])
    flags=pd.read_csv(t4/"realized_convertibility_by_run.csv").set_index(["experiment","seed"])
    steps, events, endpoints, convergence = [],[],[],[]
    for run in runs.to_dict("records"):
        condition,mode,seed=(run[x] for x in ("condition","mode","seed"))
        keys=dict(condition=condition,mode=mode,seed=seed)
        path=ROOT/run["path"]
        if mode=="legacy":
            d=legacy_step(path,k_groups.get_group((condition,seed)))
        else:
            d=pd.read_csv(path/"t5_step.csv")
            assert d.dolls.eq(0).all()
            # Source-of-record quantities permit a deterministic correction of derived ratios.
            # The executed observer divided by wood; neither quantity nor the trajectory depends on it.
            for scope in SCOPES:
                coal,wood=(d[f"{scope}_{fuel}"] for fuel in ("coal","wood"))
                assert np.allclose(coal+wood,d[f"{scope}_fuel"],rtol=1e-14,atol=1e-14)
                d[f"{scope}_share"]=coal.div((coal+wood).replace(0,np.nan))
            assert (d.all_activity_share.fillna(-1)==d.non_doll_activity_share.fillna(-1)).all()
        assert np.array_equal(d.Step.to_numpy(),np.arange(800))
        assert all(d[f"{scope}_share"].dropna().between(0,1).all() for scope in SCOPES)
        d=d.set_index("Step",drop=False)
        events.extend(event_rows(path,run,d,flags.loc[(condition,seed)]))
        row=dict(keys,source="reused_v04" if mode=="legacy" else "new_v05")
        for metric in END_METRICS:
            row[metric]=d[metric].loc[600:799].mean()
        for s in SCOPES:
            coal=d[f"{s}_coal"].loc[30:]
            share=d[f"{s}_share"].loc[30:]
            onset=first(coal.gt(0))
            row[f"{s}_onset"]=onset
            row[f"{s}_loss_after_onset"]=bool(pd.notna(onset) and coal.loc[int(onset):].eq(0).any())
            row[f"{s}_zero_final_after_onset"]=bool(pd.notna(onset) and coal.loc[799]==0)
            row[f"{s}_last_positive"]=coal[coal.gt(0)].index.max()
            for p in THRESHOLDS:
                prefix=f"{s}_{round(100*p)}"
                row[prefix+"_first"]=first(share.ge(p))
                row[prefix+"_sustained_start"],row[prefix+"_sustained_confirm"]=sustained(share,p)
        p=d.population_all
        row.update(pre30_zero_num=bool(p.loc[:29].eq(0).any()), pre_event_zero_num=bool(p.loc[29]==0),
                   end30_positive_after_pre_zero=bool(p.loc[29]==0 and p.loc[30]>0),
                   post30_zero_num=bool(p.loc[30:].eq(0).any()), first_post30_zero_num=first(p.loc[30:].eq(0)),
                   final_all_zero_num=bool(p.iloc[-1]==0),final_non_doll_zero_num=bool(d.population_non_doll.iloc[-1]==0),
                   first_true_extinction=first(d.humans.eq(0)) if "humans" in d else np.nan,
                   true_extinction_status_observed="humans" in d)
        for metric in ("all_activity_share","non_doll_activity_share","non_doll_end_share","population_all","farm","forest","wood_stock"):
            a,b=(d[metric].loc[i:i+99].mean() for i in (600,700))
            convergence.append(dict(keys,metric=metric,mean600_699=a,mean700_799=b,late_minus_early=b-a))
        endpoints.append(row)
        steps.append(d.assign(**keys,source=row["source"]))
    e=pd.DataFrame(endpoints)
    v=pd.concat(steps,ignore_index=True)
    output(v,"replicate_time_series")
    output(pd.DataFrame(events),"introduction_event_summary")
    output(e,"replicate_level_summary")
    output(pd.DataFrame(convergence),"convergence_by_run")

    summaries=[]
    onset_rows=[]
    thresholds=[]
    sustained_rows=[]
    fuel_comparison=[]
    extinct=[]
    crossings=[]
    effects=[]
    differences=[]
    cumulative=[]
    conv_report=[]
    c=pd.DataFrame(convergence)
    for (condition,mode),group in e.groupby(GROUP_KEYS):
        keys=dict(condition=condition,mode=mode,source=group.source.iloc[0])
        for metric in END_METRICS:
            summaries.append(dict(keys,metric=metric,**summary(group[metric])))
        for scope in SCOPES:
            onset=group[f"{scope}_onset"]
            timing=summary(onset)
            observed_extinction=group["true_extinction_status_observed"].all()
            extinct_without_onset=int((onset.isna() & group.first_true_extinction.notna()).sum())
            onset_rows.append(dict(keys,scope=scope,n_total=len(group),started=timing["n"],not_started=len(group)-timing["n"],
                at_step30=int(onset.eq(30).sum()),
                competitor_extinction_without_onset=extinct_without_onset if observed_extinction else np.nan,
                median_step_among_started=timing["median"],
                min_step=timing["minimum"],max_step=timing["maximum"],
                any_zero_after_onset=int(group[f"{scope}_loss_after_onset"].sum()),
                zero_step799_after_onset=int(group[f"{scope}_zero_final_after_onset"].sum())))
            curves=[("onset",0,onset)]
            for p in THRESHOLDS:
                percent=round(p*100)
                prefix=f"{scope}_{percent}"
                for endpoint,gather in (("first",thresholds),("sustained_confirm",sustained_rows)):
                    times=group[prefix+"_"+endpoint]
                    stats=summary(times)
                    extra=dict(median_start_among_reached=group[prefix+"_sustained_start"].median()) if endpoint!="first" else {}
                    gather.append(dict(keys,scope=scope,threshold_pp=percent,n_total=len(group),reached=stats["n"],
                        not_reached=len(group)-stats["n"],rate=stats["n"]/len(group),
                        competitor_extinction_without_attainment=int((times.isna() & group.first_true_extinction.notna()).sum())
                            if observed_extinction else np.nan,
                        median_step_among_reached=stats["median"],
                        min_step=stats["minimum"],max_step=stats["maximum"],**extra))
                    curves.append((endpoint,percent,times))
            for endpoint,p,times in curves:
                for step in range(30,800):
                    count=int(times.le(step).sum())
                    cumulative.append(dict(keys,scope=scope,endpoint=endpoint,threshold_pp=p,Step=step,
                                           n_total=len(group),reached=count,fraction=count/len(group)))
        for a,b in (("all_activity","non_doll_activity"),("non_doll_activity","non_doll_end"),("all_activity","non_doll_end")):
            for metric in ("share","wood","coal","fuel"):
                fuel_comparison.append(dict(keys,a=a,b=b,metric=metric,**summary(group[f"{a}_{metric}"]-group[f"{b}_{metric}"])))
        extinct.append(dict(keys,n=len(group),**{k:int(group[k].sum()) for k in (
            "pre30_zero_num","pre_event_zero_num","end30_positive_after_pre_zero","post30_zero_num",
            "final_all_zero_num","final_non_doll_zero_num")},
            true_extinct=int(group.first_true_extinction.notna().sum()) if mode=="coal_only" else np.nan))
    for (condition,mode,metric),group in c.groupby([*GROUP_KEYS,"metric"]):
        conv_report.append(dict(condition=condition,mode=mode,metric=metric,
            mean_absolute_within_run_change=group.late_minus_early.abs().mean(),**summary(group.late_minus_early)))
    for condition,pair in e.groupby("condition"):
        modes={m:g.set_index("seed") for m,g in pair.groupby("mode")}
        diff=modes["coal_only"][END_METRICS]-modes["legacy"][END_METRICS]
        differences.extend(diff.assign(condition=condition).reset_index().to_dict("records"))
        for metric in END_METRICS:
            stats=summary(diff[metric])
            row=dict(condition=condition,metric=metric,**stats)
            if metric.endswith("_share"):
                for band in (2,5):
                    lo,hi=stats["ci_low"],stats["ci_high"]
                    delta=band/100
                    row[f"exploratory_CI_vs_{band}pp"]=(
                        "undefined" if pd.isna(lo) else "inside" if lo>=-delta and hi<=delta
                        else "above" if lo>delta else "below" if hi<-delta else "overlap")
                for p in (20,40,60,80):
                    a,b=(modes[m][metric].mean() for m in ("legacy","coal_only"))
                    crossing="up" if a<p/100<=b else "down" if b<p/100<=a else ""
                    crossings.append(dict(condition=condition,metric=metric,threshold_pp=p,legacy=a,coal_only=b,direction=crossing))
            effects.append(row)
    for data,name in (
        (summaries,"pilot_results_summary"),(differences,"paired_differences"),
        (effects,"paired_effect_summary"),(onset_rows,"adoption_onset_summary"),
        (thresholds,"threshold_attainment_summary"),(sustained_rows,"sustained_attainment_summary"),
        (fuel_comparison,"fuel_accounting_comparison"),(extinct,"extinction_summary"),
        (crossings,"threshold_crossings"),(conv_report,"convergence_diagnostics"),(cumulative,"cumulative_attainment"),
    ):
        output(pd.DataFrame(data),name)
    mean=(v.groupby([*GROUP_KEYS,"Step"])[END_METRICS].mean().reset_index())
    output(mean,"mean_time_series")
    print("Analysis complete:",len(e),"runs,",len(v),"steps",flush=True)


if __name__=="__main__":
    main()
