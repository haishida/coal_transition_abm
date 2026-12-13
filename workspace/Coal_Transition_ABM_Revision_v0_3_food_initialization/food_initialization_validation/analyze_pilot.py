"""Summarize completed pilot units, with the repetition as the sampling unit."""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
METRICS = ["coal_share_pct", "population", "coal", "wood", "coal_user_share_pct",
           "coal_favor_share_pct", "early_coal_share_pct", "onset_step",
           "onset_by_99", "survives_step", "extinction_after_introduction"]
THRESHOLDS = (20, 40, 60, 80)


def read_runs(conditions):
    summaries = []
    details = []
    timings = []
    for cond in conditions.to_dict("records"):
        name = cond["experiment"]
        for seed in range(1, 21):
            for fix in (False, True):
                path = HERE/"pilot_runs"/name/f"{seed:02d}"/str(fix).lower()
                record = json.loads((path/"run.json").read_text())
                assert record["python_seed"] == record["numpy_seed"] == record["mesa_seed"] == seed
                assert record["parameters"]["fix_initial_food_supply"] is fix and record["steps"] == 800
                assert all(record["parameters"][k] == cond[k] for k in ("fuel_needs_pc", "cultivable_rate", "ex_cost_Coal"))
                raw = pd.read_csv(path/"model.csv")
                long = pd.read_csv(path/"fuel.csv")
                diag = pd.read_csv(path/"initial.csv")
                assert raw.Step.tolist() == [0, *range(800)] and long.Step.tolist() == list(range(800))
                assert len(diag) == 8 and not diag[["x", "y"]].duplicated().any()
                assert diag.new_doll.sum() == 8 and diag.first_food.notna().all()
                if fix:
                    assert (diag.first_food == 1).all()
                tags = dict(experiment=name, seed=seed, fix_initial_food_supply=fix)
                details.append(diag.assign(**tags))
                timings.append(dict(**tags, seconds=record["seconds"], peak_rss_bytes=record["peak_rss_bytes"]))
                data = raw.iloc[1:].merge(long, on="Step", validate="one_to_one")
                assert np.allclose(data.coal, data.Annual_coal_production, rtol=1e-12, atol=1e-12)
                data["coal"] = data.Annual_coal_production
                data["share_pct"] = (data.Coal_share * 100).where(data.coal_share_defined == 1)
                late = data[data.Step >= 600]
                early = data[data.Step.between(30, 99)]
                post = data[data.Step >= 30]
                onset = post.loc[post.coal_users > 0, "Step"]
                summaries.append(dict(**tags, coal_share_pct=late.share_pct.mean(),
                                      undefined_late_steps=int(late.share_pct.isna().sum()),
                                      coal_share_legacy_pct=late.Coal_share.mean()*100,
                                      population=late.Population.mean(), coal=late.coal.mean(), wood=late.wood.mean(),
                                      coal_user_share_pct=late.coal_user_share.mean()*100,
                                      coal_favor_share_pct=late.Coal_favor_share.mean()*100,
                                      early_coal_share_pct=early.share_pct.mean(),
                                      onset_step=onset.iloc[0] if len(onset) else np.nan,
                                      onset_by_99=int(len(onset) > 0 and onset.iloc[0] <= 99),
                                      extinction_after_introduction=int((post.Population == 0).any()),
                                      zero_population_at_799=int(post.Population.iloc[-1] == 0),
                                      food_zero=int((diag.first_food == 0).any()),
                                      zero_removed=int(diag.removed_zero_food.sum()),
                                      death_fuel_shortage=int(diag.death_fuel_shortage.sum()),
                                      reached_reproduction=int(diag.reached_reproduction.sum()),
                                      attempted_reproduction=int(diag.attempted_reproduction.sum()),
                                      survives_step=int(diag.survives_step.sum())))
    return pd.DataFrame(summaries), pd.concat(details, ignore_index=True), pd.DataFrame(timings)


def interval(values, confidence=.95):
    data = pd.Series(values).dropna()
    n = len(data)
    if n < 2:
        return n, data.mean(), np.nan, np.nan, np.nan
    mean, sd = data.mean(), data.std()
    half = t.ppf((1+confidence)/2, n-1)*sd/np.sqrt(n)
    return n, mean, sd, mean-half, mean+half


def welch(a, b):
    na, ma, sa, _, _ = interval(a)
    nb, mb, sb, _, _ = interval(b)
    if min(na, nb) < 2:
        return np.nan, np.nan
    va, vb = sa**2/na, sb**2/nb
    if va+vb == 0:
        return mb-ma, mb-ma
    df = (va+vb)**2/(va**2/(na-1)+vb**2/(nb-1))
    half = t.ppf(.975, df)*np.sqrt(va+vb)
    return mb-ma-half, mb-ma+half


def equivalence(low, high, margin):
    if low >= -margin and high <= margin:
        return "within"
    if low > margin or high < -margin:
        return "outside"
    return "inconclusive"


def aggregate(runs, conditions):
    stats, pairs, frequency = [], [], []
    for name, data in list(runs.groupby("experiment", sort=True)) + [("ALL", runs)]:
        keys = ["experiment", "seed"]
        a = data.loc[~data.fix_initial_food_supply].set_index(keys)
        b = data.loc[data.fix_initial_food_supply].set_index(keys)
        assert a.index.equals(b.index)
        for fix, frame in [(False, a), (True, b)]:
            counts = Counter(frame.zero_removed)
            frequency.append(dict(experiment=name, fix_initial_food_supply=fix, n=len(frame),
                                  zero_runs=int(frame.food_zero.sum()), zero_fraction=frame.food_zero.mean(),
                                  zero_removed_total=int(frame.zero_removed.sum()), zero_removed_mean=frame.zero_removed.mean(),
                                  mean_survival=frame.survives_step.mean(),
                                  mean_survival_delta=(b.survives_step-a.survives_step).mean(),
                                  zero_population_at_799=int(frame.zero_population_at_799.sum()),
                                  undefined_late_runs=int((frame.undefined_late_steps>0).sum()),
                                  undefined_late_steps=int(frame.undefined_late_steps.sum()),
                                  **{f"removed_{i}": counts[i] for i in range(9)}))
        if name == "ALL":
            continue
        for metric in METRICS:
            na, ma, sa, la, ua = interval(a[metric])
            nb, mb, sb, lb, ub = interval(b[metric])
            n, delta, sd, lo, hi = interval(b[metric]-a[metric])
            wl, wh = welch(a[metric], b[metric])
            stats.append(dict(experiment=name, variable=metric, n_false=na, mean_false=ma, sd_false=sa,
                              low_false=la, high_false=ua, n_true=nb, mean_true=mb, sd_true=sb,
                              low_true=lb, high_true=ub, n_paired=n, delta=delta,
                              paired_ci95_low=lo, paired_ci95_high=hi, welch_ci95_low=wl, welch_ci95_high=wh,
                              eq2_pp=equivalence(lo, hi, 2) if metric=="coal_share_pct" else "",
                              eq5_pp=equivalence(lo, hi, 5) if metric=="coal_share_pct" else ""))
        for key, false in a.iterrows():
            true = b.loc[key]
            pairs.append(dict(experiment=name, seed=key[1], food_zero_false=false.food_zero,
                              coal_share_false_pct=false.coal_share_pct, coal_share_true_pct=true.coal_share_pct,
                              **{f"delta_{metric}": true[metric]-false[metric] for metric in METRICS}))
    return pd.DataFrame(stats), pd.DataFrame(pairs), pd.DataFrame(frequency)


def main():
    conditions = pd.read_csv(HERE/"pilot_conditions.csv")
    runs, details, timing = read_runs(conditions)
    stats, pairs, frequency = aggregate(runs, conditions)
    changes = stats[stats.variable=="coal_share_pct"].merge(conditions, on="experiment")
    threshold_rows = []
    for row in changes.itertuples():
        for threshold in THRESHOLDS:
            threshold_rows.append(dict(experiment=row.experiment, threshold_pct=threshold,
                                       reference_pct=100*row.reference_mean, false_pct=row.mean_false,
                                       true_pct=row.mean_true,
                                       crosses=bool((row.mean_false >= threshold) != (row.mean_true >= threshold))))
    for name, df in [("pilot_results_summary", stats), ("paired_differences", pairs),
                     ("initial_food_diagnostics", details), ("initial_food_frequency", frequency),
                     ("pilot_run_summary", runs), ("pilot_timing", timing),
                     ("threshold_comparison", pd.DataFrame(threshold_rows))]:
        df.to_csv(HERE/f"{name}.csv", index=False, mode="x")


if __name__ == "__main__":
    main()
