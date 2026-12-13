"""Aggregate 800-step runs using paired seeds and replicate-level inference."""
from pathlib import Path
import math

import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parents[1]
AUDIT = HERE.parent / "forest_convertibility_audit"
KEY = ["experiment", "seed", "mode"]
METRICS = [
    "coal_share", "coal_share_actual", "population_non_doll", "population_doll", "population_all",
    "farm", "forest", "waste", "convertible_forest", "nonconvertible_forest", "realized_cr", "K",
    "wood_actual", "coal_actual", "fuel_actual", "wood_stock", "regenerations",
    "cumulative_regenerations", "cultivability_loss", "cumulative_cultivability_loss",
    "mine_cultivability_changes",
]
CONVERGENCE = ["coal_share", "population_non_doll", "population_all", "wood_stock", "K"]


def save(name, df):
    df.to_csv(HERE / f"{name}.csv", index=False)


def statistics(values):
    v = pd.Series(values).dropna()
    n = len(v)
    mean = v.mean()
    sd = v.std(ddof=1)
    se = sd / math.sqrt(n) if n else np.nan
    margin = se * t.ppf(.975, n - 1) if n > 1 else np.nan
    return dict(n=n, mean=mean, sd=sd, se=se, ci_low=mean-margin, ci_high=mean+margin,
                median=v.median(), minimum=v.min(), maximum=v.max())


def baseline_series(path, cached, initialization):
    old = pd.read_csv(path / "forest.csv")
    assert old.Step.equals(cached.Step.reset_index(drop=True))
    for key in ["forest", "farm", "waste"]:
        assert (old[key].to_numpy() == cached[key].to_numpy()).all()
    s = old[["Step","forest","farm","waste"]].copy()
    s["convertible_forest"] = cached.convertible_forest.to_numpy()
    s["nonconvertible_forest"] = cached.nonconvertible_forest.to_numpy()
    s["realized_cr"] = cached.cr_realized.to_numpy()
    s["K"] = cached.potential_farm_cells.to_numpy()
    s["viable_waste"] = s.waste
    s["regenerations"] = old.waste_to_forest
    s["cumulative_regenerations"] = s.regenerations.cumsum()
    s["cultivability_loss"] = s["cumulative_cultivability_loss"] = 0
    s["population_non_doll"] = old.population
    s["population_all"] = old.population_with_doll
    s["population_doll"] = s.population_all - s.population_non_doll
    s["coal_share"] = old.coal_share
    s["wood_actual"] = old.activity_all_wood
    s["coal_actual"] = old.activity_all_coal
    s["fuel_actual"] = s.wood_actual + s.coal_actual
    s["coal_share_actual"] = s.coal_actual / s.fuel_actual.replace(0,np.nan)
    s["wood_stock"] = old.stock
    start_k = 441 - initialization.initial_nonconvertible
    changed = initialization.false_to_true_at_ring
    mine_delta = changed - (1-initialization.false_removed_from_forest_at_mine)
    s["mine_K_delta"] = np.where(s.Step == 30,mine_delta,0)
    s["mine_cultivability_changes"] = np.where(s.Step == 30,changed,0)
    s["K_after_mine"] = np.where(s.Step == 30,start_k + mine_delta,np.nan)
    return s, start_k


def main():
    provenance = pd.read_csv(HERE / "replicate_provenance.csv")
    conditions = pd.read_csv(HERE / "experiment_conditions.csv").set_index("experiment")
    cached = pd.read_csv(AUDIT / "realized_convertibility_time_series.csv").groupby(KEY[:2])
    initial = pd.read_csv(AUDIT / "realized_convertibility_by_run.csv").set_index(KEY[:2])
    series = []
    details = []
    balances = []
    extinctions = []
    convergence = []
    for r in provenance.itertuples(index=False):
        identity = {key:getattr(r,key) for key in KEY}
        path = HERE / r.directory
        if r.source == "new_v05":
            s = pd.read_csv(path / "convertibility.csv")
            start_k = pd.read_csv(path / "initial_land.csv").K.iloc[0]
        else:
            key = (r.experiment,r.seed)
            s,start_k = baseline_series(path,cached.get_group(key),initial.loc[key])
        assert s.Step.tolist() == list(range(800))
        assert np.array_equal(s.K.to_numpy(),(s.K.shift(fill_value=start_k) + s.mine_K_delta - s.cultivability_loss).to_numpy())
        assert np.array_equal(s.regenerations.cumsum(),s.cumulative_regenerations)
        assert np.array_equal(s.cultivability_loss.cumsum(),s.cumulative_cultivability_loss)
        assert np.all((s.population_all - s.population_non_doll - s.population_doll).abs() < 1e-8)
        assert np.array_equal(s.convertible_forest + s.nonconvertible_forest,s.forest)
        assert (s.loc[s.forest.eq(0),"realized_cr"].isna()).all()
        assert (s.loc[s.fuel_actual.eq(0),"coal_share_actual"].isna()).all()
        s = s.assign(**identity, source=r.source, cr=conditions.loc[r.experiment,"cultivable_rate"])
        series.append(s)
        end = s.iloc[-1]
        late = s.iloc[600:]
        details.append(dict(**identity,source=r.source,**late[METRICS].mean().to_dict(),
                            coal_share_defined_steps=late.coal_share.count(),
                            coal_share_actual_defined_steps=late.coal_share_actual.count(),
                            realized_cr_defined_steps=late.realized_cr.count()))
        k_before = s.K.iloc[29]
        k_after = s.K_after_mine.iloc[30]
        balances.append(dict(**identity, source=r.source,K_initial=start_k,K_pre_mine=k_before,
            K_immediately_after_mine=k_after,K_step30_end=s.K.iloc[30],K_step799=end.K,
            initial_to_end_loss=start_k-end.K,initial_to_end_loss_fraction=(start_k-end.K)/start_k if start_k else np.nan,
            after_mine_loss=k_after-end.K,after_mine_loss_fraction=(k_after-end.K)/k_after if k_after else np.nan,
            mine_K_delta=s.mine_K_delta.iloc[30],mine_cultivability_changes=s.mine_cultivability_changes.iloc[30],
            regeneration_cultivability_loss=end.cumulative_cultivability_loss,
            pre_mine_regeneration_loss=s.cumulative_cultivability_loss.iloc[29],
            post_mine_regeneration_loss=end.cumulative_cultivability_loss-s.cumulative_cultivability_loss.iloc[29],
            regenerations=end.cumulative_regenerations,balance_ok=True))
        pre_zero=s.population_all.iloc[:30].eq(0)
        post_zero=s.population_all.iloc[30:].eq(0)
        extinctions.append(dict(**identity,source=r.source,any_zero_pre_mine=pre_zero.any(),
             first_zero_pre_mine=next(iter(s.Step.iloc[:30][pre_zero]),None),
             reappearance_at_introduction=bool(pre_zero.iloc[-1] and s.population_doll.iloc[30]>0),
             any_zero_post_mine=post_zero.any(),first_zero_post_mine=next(iter(s.Step.iloc[30:][post_zero]),None),
             zero_all_799=end.population_all==0,zero_non_doll_799=end.population_non_doll==0))
        for metric in CONVERGENCE:
            early=s[metric].iloc[600:700].mean()
            final=s[metric].iloc[700:800].mean()
            convergence.append(dict(**identity,metric=metric,mean_600_699=early,mean_700_799=final,
                                    difference=final-early))
    time = pd.concat(series,ignore_index=True)
    save("replicate_time_series",time)
    detail = pd.DataFrame(details)
    save("replicate_level_summary",detail)
    summary = [dict(experiment=c,mode=m,source=g.source.iloc[0],metric=metric,**statistics(g[metric]))
               for (c,m),g in detail.groupby(["experiment","mode"]) for metric in METRICS]
    save("pilot_results_summary",pd.DataFrame(summary))
    wide=detail.pivot(index=KEY[:2],columns="mode",values=METRICS)
    deltas=(wide.xs("probabilistic",axis=1,level="mode")-wide.xs("legacy",axis=1,level="mode"))
    paired=[dict(experiment=c,metric=metric,probabilistic_source=g.source.iloc[0],**statistics(deltas.loc[c,metric]))
            for c,g in detail[detail["mode"]=="probabilistic"].groupby("experiment") for metric in METRICS]
    save("paired_differences",pd.DataFrame(paired))
    save("paired_differences_by_seed",deltas.reset_index())
    balance=pd.DataFrame(balances)
    save("cultivability_balance_summary",balance)
    balance_columns = [key for key in balance.select_dtypes(include="number") if key != "seed"]
    save("cultivability_balance_by_condition",balance.groupby(["experiment","mode","source"],as_index=False)
         [balance_columns].mean())
    save("regeneration_events_summary",balance.groupby(["experiment","mode","source"],as_index=False)
         [["regenerations","regeneration_cultivability_loss","pre_mine_regeneration_loss","post_mine_regeneration_loss"]].mean())
    mean_series=time.groupby(["experiment","mode","source","Step","cr"],as_index=False)[METRICS].mean()
    realized = mean_series[["experiment","mode","source","Step","cr","realized_cr","convertible_forest","nonconvertible_forest"]].copy()
    realized["delta_from_setting"]=realized.realized_cr-realized.cr
    save("realized_convertibility_summary",realized)
    save("mean_time_series",mean_series)
    e=pd.DataFrame(extinctions)
    save("extinction_by_run",e)
    counts=["any_zero_pre_mine","reappearance_at_introduction","any_zero_post_mine","zero_all_799","zero_non_doll_799"]
    save("extinction_summary",e.groupby(["experiment","mode","source"],as_index=False)[counts].sum())
    c=pd.DataFrame(convergence)
    save("convergence_by_run",c)
    save("convergence_diagnostics",pd.DataFrame([
        dict(experiment=name,mode=mode,metric=metric,mean_600_699=g.mean_600_699.mean(),
             mean_700_799=g.mean_700_799.mean(),**statistics(g.difference))
        for (name,mode,metric),g in c.groupby(["experiment","mode","metric"])]))
    coal=detail.groupby(["experiment","mode"]).coal_share.mean().unstack("mode")
    crossings=[]
    for name,r in coal.iterrows():
        for threshold in (.2,.4,.6,.8):
            direction = ("undefined" if pd.isna(r.legacy) or pd.isna(r.probabilistic)
                         else "up" if r.legacy<threshold<=r.probabilistic
                         else "down" if r.probabilistic<threshold<=r.legacy else "none")
            crossings.append(dict(experiment=name,threshold=threshold,legacy=r.legacy,
                                  probabilistic=r.probabilistic,direction=direction))
    save("threshold_crossings",pd.DataFrame(crossings))


if __name__=="__main__":
    main()
