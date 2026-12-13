"""Analyze complete fixed-seed repetitions without rerunning the ABM."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

HERE=Path(__file__).resolve().parents[1]
RATES=(1.,.90,.75,.50,.25)
METRICS={
    "coal_share_pct":"coal_share",
    "population":"population", "coal":"activity_all_coal", "wood":"activity_all_wood",
    "coal_end_non_doll":"coal_end_non_doll", "wood_end_non_doll":"wood_end_non_doll",
    "coal_favor_share":"coal_favor_share", "forest":"forest", "farm":"farm",
    "stock":"stock", "forest_capacity_mean":"forest_capacity_mean",
    "satisfaction":"activity_all_satisfaction", "cost_per_fu":"activity_all_cost_per_fu",
    "forest_to_farm":"forest_to_farm", "harvest":"harvest", "excess_harvest":"excess_harvest",
    "regrowth":"regrowth", "first_fill":"first_fill", "activity_all_demand":"activity_all_demand",
}
REPRESENTATIVES=("food_02","food_06","food_09")


def read_experiment():
    conditions=pd.read_csv(HERE/"pilot_conditions.csv")
    meta=json.loads((HERE/"pilot_experiment_metadata.json").read_text())
    assert meta["status"]=="complete" and meta["total"]==600
    runs, decomp, extinction, convergence, introduction, audits, trajectories = ([] for _ in range(7))
    for cond in conditions.itertuples():
        name=cond.experiment
        for seed in range(1,21):
            baseline=None
            for rho in RATES:
                identifiers=dict(experiment=name,rho=rho,seed=seed)
                path=HERE/"replicates"/name/f"{rho:.2f}"/f"{seed:02d}"
                info=json.loads((path/"run.json").read_text())
                assert info["manifest"]==meta["manifest"] and info["status"]=="complete"
                assert info["seed"]==info["python_seed"]==info["numpy_seed"]==info["mesa_seed"]==seed
                assert info["parameters"]["forest_recovery_rate"]==rho and info["parameters"]["fix_initial_food_supply"]
                assert all(info["parameters"][k]==getattr(cond,k) for k in
                           ("fuel_needs_pc","cultivable_rate","ex_cost_Coal"))
                frame=pd.read_csv(path/"forest.csv")
                assert frame.Step.tolist()==list(range(800))
                assert (frame[["forest","farm","waste","mine","desert"]].sum(axis=1)==
                        info["parameters"]["width"]*info["parameters"]["height"]).all()
                assert (frame.residual.abs()<=frame.tolerance).all()
                nonempty=frame.forest>0
                assert np.allclose((frame.forest*frame.forest_capacity_mean)[nonempty],frame.stock[nonempty])
                assert (frame.stock[~nonempty]==0).all()
                diagnostics=pd.read_csv(path/"introduction.csv")
                assert len(diagnostics)==8 and diagnostics.first_food.gt(0).all()
                introduction.append(diagnostics.assign(**identifiers))
                late=frame.iloc[600:800]
                earlier=frame.iloc[400:600]
                row=dict(identifiers)
                for metric,column in METRICS.items():
                    scale=100 if metric=="coal_share_pct" else 1
                    row[metric]=late[column].mean()*scale
                    row[metric+"_undefined_steps"]=int(late[column].isna().sum())
                runs.append(row)
                if baseline is None:
                    baseline=late
                if rho!=1:
                    valid=(late.forest>0)&(baseline.forest>0)
                    area=((late.forest_capacity_mean+baseline.forest_capacity_mean)/2*
                          (late.forest-baseline.forest))[valid]
                    capacity=((late.forest+baseline.forest)/2*
                              (late.forest_capacity_mean-baseline.forest_capacity_mean))[valid]
                    change=late.stock-baseline.stock
                    assert np.allclose((area+capacity).to_numpy(),change[valid].to_numpy(),atol=1e-11)
                    decomp.append(dict(**identifiers,usable_steps=int(valid.sum()),omitted_steps=int((~valid).sum()),
                                       area_effect=area.mean(),capacity_effect=capacity.mean(),
                                       stock_difference_valid=change[valid].mean(),stock_difference_all=change.mean()))
                for label in ("population","population_with_doll"):
                    values=frame[label].to_numpy()
                    zeros=np.flatnonzero(values==0)
                    extinction.append(dict(**identifiers,population_definition=label,
                                           first_zero=int(zeros[0]) if zeros.size else None,
                                           before_mine=bool((values[:30]==0).any()),
                                           after_mine=bool((values[30:]==0).any()),last_zero=bool(values[-1]==0),
                                           reappeared=bool(zeros.size and (values[zeros[0]+1:]>0).any())))
                for name_metric in ("population","coal_share","stock"):
                    scale=100 if name_metric=="coal_share" else 1
                    convergence.append(dict(**identifiers,variable=name_metric,
                                            earlier=earlier[name_metric].mean()*scale,
                                            late=late[name_metric].mean()*scale,
                                            change=(late[name_metric].mean()-earlier[name_metric].mean())*scale,
                                            valid_earlier=int(earlier[name_metric].notna().sum()),
                                            valid_late=int(late[name_metric].notna().sum())))
                audits.append(dict(**identifiers,max_abs_residual=frame.residual.abs().max(),
                                   max_relative_residual=(frame.residual.abs()/frame.tolerance).max(),
                                   seconds=info["seconds"],rss_bytes=info["peak_rss_bytes"],
                                   output_bytes=sum((path/f).stat().st_size for f in info["output_sha256"])))
                if cond.experiment in REPRESENTATIVES:
                    trajectories.append(frame[["Step","population","coal_share","stock"]].assign(**identifiers))
    return conditions,meta,[pd.DataFrame(x) for x in (runs,decomp,extinction,convergence,audits)],pd.concat(introduction),pd.concat(trajectories)


def ci(values):
    x=pd.Series(values).dropna()
    n=len(x); mean=x.mean(); sd=x.std()
    half=t.ppf(.975,n-1)*sd/np.sqrt(n) if n>=2 else np.nan
    return dict(n=n,mean=mean,sd=sd,low=mean-half,high=mean+half)


def aggregate(runs):
    summaries,pairs,effects,threshold=[],[],[],[]
    for name,cases in runs.groupby("experiment"):
        control=cases[cases.rho==1].set_index("seed")
        for rho,level in cases.groupby("rho"):
            treatment=level.set_index("seed")
            assert treatment.index.equals(control.index)
            for metric in METRICS:
                values=treatment[metric]
                summaries.append(dict(experiment=name,rho=rho,variable=metric,**ci(values),
                                      undefined_runs=int(values.isna().sum()),
                                      partially_undefined_runs=int(((treatment[metric+"_undefined_steps"]>0)&values.notna()).sum()),
                                      undefined_steps=int(treatment[metric+"_undefined_steps"].sum())))
                if rho!=1:
                    diff=values-control[metric]
                    effect=dict(experiment=name,rho=rho,variable=metric,**ci(diff))
                    effects.append(effect)
                    for seed,result in diff.items():
                        pairs.append(dict(experiment=name,rho=rho,seed=seed,variable=metric,
                                          base=control.loc[seed,metric],treatment=values.loc[seed],difference=result,
                                          paired_mean=effect["mean"],paired_low=effect["low"],paired_high=effect["high"],
                                          n_paired=effect["n"]))
                    if metric=="coal_share_pct":
                        a,b=ci(control[metric]),ci(values)
                        for value in (20,40,60,80):
                            threshold.append(dict(experiment=name,rho=rho,threshold_pct=value,
                                control=a["mean"],treatment=b["mean"],
                                crosses=bool(pd.notna(a["mean"]) and pd.notna(b["mean"]) and
                                             ((a["mean"]>=value)!=(b["mean"]>=value))),
                                uncertain=bool(pd.isna(a["low"]) or pd.isna(b["low"]) or
                                               a["low"]<=value<=a["high"] or b["low"]<=value<=b["high"])))
    return [pd.DataFrame(x) for x in (summaries,pairs,effects,threshold)]


def save(name,frame):
    frame.to_csv(HERE/(name+".csv"),index=False)


def main():
    cond,meta,parts,init,traj=read_experiment()
    runs,dec,ext,conv,audits=parts
    summary,pair,effects,threshold=aggregate(runs)
    ext_group=ext.groupby(["experiment","rho","population_definition"],as_index=False).agg(
        n=("seed","size"), before_mine=("before_mine","sum"), after_mine=("after_mine","sum"),
        last_zero=("last_zero","sum"), reappeared=("reappeared","sum"),
        first_zero_min=("first_zero","min"),first_zero_median=("first_zero","median"))
    for name,frame in (("replicate_level_summary",runs),("pilot_results_summary",summary),
                       ("paired_differences",pair),("paired_effect_summary",effects),
                       ("threshold_crossings",threshold),("forest_resource_decomposition",dec),
                       ("extinction_summary",ext_group),("extinction_replicates",ext),
                       ("convergence_diagnostics",conv),("initial_state_diagnostics",init),
                       ("resource_audit",audits),("representative_time_series",traj)):
        save(name,frame)


if __name__=="__main__":
    main()
