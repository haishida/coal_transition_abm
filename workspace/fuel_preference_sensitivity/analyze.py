"""Analyze archived A and new B/C at the repetition level."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
KEY = ["condition", "group", "seed"]
CORE = ["coal_share_pp", "all_activity_coal_share_pp", "non_doll_activity_coal_share_pp",
        "population_all", "population_non_doll", "population_doll", "farm", "forest",
        "waste", "stock", "wood", "coal", "total", "unmet", "wood_end_non_doll", "coal_end_non_doll"]
PREF = ["wood_only", "coal_only", "mixed", "coal_eligible", "coal_buyers",
        "mean_eligible_ratio", "ratio_bin_0_25", "ratio_bin_25_50", "ratio_bin_50_75",
        "ratio_bin_75_100", "mixed_fraction"]
BUDGET = ["budget_before", "budget_after", "wood_cost", "coal_cost", "wood_target",
          "coal_target", "mixed_budget_before", "mixed_budget_after", "mixed_wood",
          "mixed_coal", "mixed_unmet", "mixed_later_budget_limited", "mixed_later_supply_limited",
          "mixed_later_first_cost_and_budget_limited", "mixed_later_unmet"]
EVENTS = ["births", "mutations", "attribute_changes", "effective_preference_changes"]
CONV = ["coal_share_pp", "population_all", "population_non_doll", "farm", "forest", "stock"]


def save(frame, label):
    frame.to_csv(OUT / (label + ".csv"), index=False)


def stats(values):
    x = np.asarray(pd.Series(values).dropna(), dtype=float)
    n = x.size
    mean = x.mean() if n else np.nan
    sd = x.std(ddof=1) if n > 1 else np.nan
    se = sd / np.sqrt(n) if n else np.nan
    half = t.ppf(.975, n-1) * se if n > 1 else np.nan
    return dict(n=n, mean=mean, sd=sd, se=se, lo=mean-half, hi=mean+half,
                median=np.median(x) if n else np.nan, min=x.min() if n else np.nan, max=x.max() if n else np.nan)


def normalize(path):
    raw = pd.read_csv(path / "forest.csv", float_precision="round_trip")
    assert list(raw.Step) == list(range(800))
    assert (raw[["population", "population_with_doll", "activity_all_coal", "activity_all_wood"]]
            .ge(-1e-10).all().all())
    assert raw.coal_share.dropna().between(0,1).all()
    end_fuel = raw.wood_end_non_doll + raw.coal_end_non_doll
    assert raw.coal_share.isna().equals(end_fuel.eq(0))
    assert np.allclose(raw.coal_share, raw.coal_end_non_doll / end_fuel.where(end_fuel > 0),
                       rtol=1e-12, atol=1e-12, equal_nan=True)
    f = raw.rename(columns=dict(population="population_non_doll",
        population_with_doll="population_all", activity_all_wood="wood",
        activity_all_coal="coal", activity_all_unmet="unmet"))
    f["population_doll"] = f.population_all - f.population_non_doll
    f["total"] = f.wood + f.coal
    f["coal_share_pp"] = f.coal_share * 100
    f["all_activity_coal_share_pp"] = 100 * f.coal / f.total.where(f.total > 0)
    denominator = f.activity_non_doll_coal + f.activity_non_doll_wood
    f["non_doll_activity_coal_share_pp"] = 100 * f.activity_non_doll_coal / denominator.where(denominator > 0)
    f["wood_cost"] = f.activity_all_extract_wood + f.activity_all_transport_wood
    f["coal_cost"] = f.activity_all_extract_coal + f.activity_all_transport_coal
    pref = path / "preference.csv"
    if pref.exists():
        p = pd.read_csv(pref)
        assert list(p.Step) == list(f.Step)
        cols = [c for c in p.columns if c not in f and c != "Step"]
        f = f.join(p[cols])
        count = f.wood_only + f.coal_only + f.mixed
        f["mixed_fraction"] = f.mixed / count.where(count > 0)
    return f.reindex(columns=["Step", *CORE, *PREF, *BUDGET, *EVENTS])


def population_events(f):
    p = f.population_all
    zero = p.eq(0)
    previous = p.shift()
    return dict(pre_intro_zero=bool(zero.iloc[:30].any()),
                pre_intro_extinction=bool((zero & previous.gt(0)).iloc[:30].any()),
                introduction_reappearance=bool(zero.iloc[29] and not zero.iloc[30]),
                after_intro_zero=bool(zero.iloc[30:].any()),
                after_intro_extinction=bool((zero & previous.gt(0)).iloc[30:].any()),
                after_intro_reappearance=bool((~zero & previous.eq(0)).iloc[31:].any()),
                step799_all_zero=bool(zero.iloc[-1]),
                step799_non_doll_zero=bool(f.population_non_doll.iloc[-1]==0),
                step799_coal_undefined=bool(pd.isna(f.coal_share_pp.iloc[-1])),
                step799_coal_defined_zero=bool(f.coal_share_pp.iloc[-1]==0))


def run():
    source = pd.read_csv(OUT/"replicate_provenance.csv")
    assert len(source)==180 and not source.duplicated(KEY).any()
    trajectories, summary, extinction, convergence, events = [], [], [], [], []
    cols = [*CORE,*PREF,*BUDGET]
    for row in source.itertuples(index=False):
        keys = dict(condition=row.condition, group=row.group, seed=row.seed)
        f = normalize(ROOT / row.path)
        late = f.iloc[600:800]
        means = late[cols].mean().to_dict()
        summary.append(dict(**keys, **means, coal_share_defined_steps=int(late.coal_share_pp.count()),
                            all_activity_defined_steps=int(late.all_activity_coal_share_pp.count()),
                            non_doll_activity_defined_steps=int(late.non_doll_activity_coal_share_pp.count()),
                            reached_90pct=bool(f.coal_share_pp.ge(90).any()),
                            late_mean_ge_90pct=bool(means["coal_share_pp"]>=90)))
        extinction.append(dict(**keys, **population_events(f)))
        for prefix, window in (("all",f),("late",late)):
            for metric in EVENTS:
                events.append(dict(**keys, window=prefix, metric=metric,
                                   count=window[metric].sum(min_count=1)))
        for metric in CONV:
            former, latter = late[metric].iloc[:100].mean(),late[metric].iloc[100:].mean()
            convergence.append(dict(**keys,metric=metric,first=former,last=latter,difference=latter-former))
        trajectories.append(f.assign(**keys))
    rep = pd.DataFrame(summary)
    save(rep,"replicate_level_summary")
    save(pd.DataFrame(events),"mutation_event_summary")
    ext = pd.DataFrame(extinction)
    save(ext,"extinction_replicates")
    save(ext.drop(columns="seed").groupby(["condition","group"]).sum().reset_index(),"extinction_summary")
    conv = pd.DataFrame(convergence)
    rows=[]
    for k,g in conv.groupby(["condition","group","metric"]):
        rows.append(dict(zip(["condition","group","metric"],k), **stats(g.difference),
                         mean_abs_difference=g.difference.abs().mean(), first=g["first"].mean(),last=g["last"].mean()))
    save(pd.DataFrame(rows),"convergence_diagnostics")
    agg = []
    diffs = []
    effects = []
    crossings = []
    for (c,g), part in rep.groupby(["condition","group"]):
        for metric in cols:
            agg.append(dict(condition=c, group=g, metric=metric, **stats(part[metric])))
    agg = pd.DataFrame(agg)
    save(agg,"pilot_results_summary")
    for name, metrics in [("fuel_preference_summary",PREF),("fuel_procurement_summary",CORE[9:]),("energy_budget_summary",BUDGET)]:
        save(agg[agg.metric.isin(metrics)],name)
    for c, part in rep.groupby("condition"):
        a = part[part.group=="A"].set_index("seed")
        for group in ["B","C"]:
            b = part[part.group==group].set_index("seed")
            assert list(a.index)==list(b.index)==list(range(1,21))
            for metric in cols:
                diff = b[metric]-a[metric]
                for seed,value in diff.items():
                    diffs.append(dict(condition=c,group=group,seed=seed,metric=metric,base=a[metric][seed],
                                      treatment=b[metric][seed],difference=value))
                x=stats(diff)
                effects.append(dict(condition=c,group=group,metric=metric, **x,
                    within_2pp=bool(x["lo"]>=-2 and x["hi"]<=2) if metric=="coal_share_pp" else "",
                    within_5pp=bool(x["lo"]>=-5 and x["hi"]<=5) if metric=="coal_share_pp" else ""))
            for level in (20,40,60,80):
                aa,bb=a.coal_share_pp.mean(), b.coal_share_pp.mean()
                crossings.append(dict(condition=c,group=group,threshold_pp=level,base=aa,treatment=bb,
                    crossing="up" if aa<level<=bb else "down" if bb<level<=aa else "none"))
    save(pd.DataFrame(diffs),"paired_differences")
    save(pd.DataFrame(effects),"paired_effect_summary")
    save(pd.DataFrame(crossings),"threshold_crossings")
    times=pd.concat(trajectories,ignore_index=True)
    grouped=times.groupby(["condition","group","Step"])[cols]
    agg_time=grouped.mean().reset_index()
    save(agg_time,"mean_timeseries")
    from figures import plot
    plot(agg_time,rep,pd.DataFrame(effects),pd.DataFrame(rows))


if __name__=="__main__":
    run()
