"""Summarize 240 authorized trajectories while preserving pairing and censoring."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, t

from run import CONDITIONS
from worker import HERE, REFERENCE, ROOT, sha

THRESHOLDS = (10, 20, 40, 50, 60, 80)
KEYS = ["condition", "group", "seed"]
LATE = [
    "coal_share", "non_doll_end_share", "non_doll_activity_share", "population", "population_all",
    "humans", "farm", "forest", "waste", "wood_stock", "coal", "wood", "coal_per_person",
    "wood_per_person", "fuel_per_person", "demand", "unmet", "satisfaction", "wood_cost",
    "coal_cost", "transport", "extraction", "total_cost", "unit_cost", "energy_before",
    "energy_after", "births", "fuel_phase_removals", "competition_removals",
    "coal_candidates", "wood_candidates", "lowest_unit_cost_mean", "selected_unit_cost_weighted",
    "stock_shortfall", "budget_shortfall",
]


def save(name, rows):
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(HERE / name, index=False)


def ratio(numerator, denominator):
    return numerator / denominator.where(denominator > 0)


def stats(values):
    x = pd.Series(values, dtype=float).dropna()
    n = len(x)
    mean, sd = x.mean(), x.std()
    se = sd / math.sqrt(n) if n else np.nan
    radius = t.ppf(.975, n - 1) * se if n > 1 else np.nan
    return dict(n=n, mean=mean, sd=sd, mcse=se, lower=mean-radius, upper=mean+radius,
                median=x.median(), p025=x.quantile(.025), p975=x.quantile(.975))


def first(series):
    points = series.index[series]
    return int(points[0]) if len(points) else None


def read_replicate(condition, group, seed, signature):
    parent = REFERENCE if group == "A" else HERE / "replicates"
    p = parent / condition / f"{seed:02d}"
    run = json.loads((p / "run.json").read_text())
    hashes = run["output_sha256"]
    assert run["status"] == "complete" and run["steps"] == 800
    assert all(run[k] == seed for k in ("python_seed", "numpy_seed", "mesa_seed", "seed"))
    assert all(sha(p / name) == value for name, value in hashes.items())
    if group == "B":
        assert signature == run["signature"] and run["parameters"]["fuel_choice_mode"] == "cost_based"
    steps = pd.read_csv(p / "t5_step.csv").set_index("Step")
    forest = pd.read_csv(p / "forest.csv").set_index("Step")
    standard = pd.read_csv(p / "model.csv")
    assert standard.Step.tolist() == [0, *range(800)]
    assert steps.index.tolist() == forest.index.tolist() == list(range(800))
    assert (forest.residual.abs() <= forest.tolerance).all()
    event = pd.read_csv(p / "t5_event.csv").query("phase == 'before'").iloc[0]
    f = pd.DataFrame(index=steps.index)
    for target, source in {
        "coal":"all_activity_coal", "wood":"all_activity_wood", "population":"population_non_doll",
        "population_all":"population_all", "humans":"humans", "farm":"farm", "forest":"forest",
        "waste":"waste", "wood_stock":"wood_stock", "coal_end":"non_doll_end_coal",
        "wood_end":"non_doll_end_wood", "coal_non_doll_activity":"non_doll_activity_coal",
        "wood_non_doll_activity":"non_doll_activity_wood", "actual_coal_users":"all_activity_coal_users",
    }.items():
        f[target] = steps[source]
    for target, source in {
        "demand":"demand", "unmet":"unmet", "satisfaction":"satisfaction", "unit_cost":"cost_per_fu",
        "wood_extract":"extract_wood", "coal_extract":"extract_coal", "wood_transport":"transport_wood",
        "coal_transport":"transport_coal",
    }.items():
        f[target] = forest[f"activity_all_{source}"]
    f["coal_share"] = ratio(f.coal, f.coal + f.wood)
    f["non_doll_end_share"] = ratio(f.coal_end, f.coal_end + f.wood_end)
    f["non_doll_activity_share"] = ratio(f.coal_non_doll_activity, f.coal_non_doll_activity + f.wood_non_doll_activity)
    f["wood_cost"] = f.wood_extract + f.wood_transport
    f["coal_cost"] = f.coal_extract + f.coal_transport
    f["transport"] = f.wood_transport + f.coal_transport
    f["extraction"] = f.wood_extract + f.coal_extract
    f["total_cost"] = f.transport + f.extraction
    f["coal_per_person"] = ratio(f.coal, f.population)
    f["wood_per_person"] = ratio(f.wood, f.population)
    f["fuel_per_person"] = f.coal_per_person + f.wood_per_person
    f["mine_debit_cumulative"] = standard.Cumulative_coal_production.iloc[1:].to_numpy()
    f["mine_debit"] = f.mine_debit_cumulative.diff().fillna(f.mine_debit_cumulative.iloc[0])
    assert np.allclose(f.coal_end, standard.Annual_coal_production.iloc[1:])
    assert np.allclose(f.satisfaction, ratio(f.demand-f.unmet, f.demand), equal_nan=True)
    assert np.allclose(f.unit_cost, ratio(f.total_cost, f.coal+f.wood), equal_nan=True)
    f["coal_independent"] = np.nan
    f["mine_theoretical_remaining"] = np.nan
    resource_row = dict(condition=condition, group=group, seed=seed,
                        forest_max_abs_residual=forest.residual.abs().max(),
                        forest_harvest_max_discrepancy=(forest.harvest-f.wood).abs().max(),
                        initial_stock=run["parameters"]["init_stock_Coal"],
                        mining_coefficient=run["parameters"]["a_1"])
    for key in LATE:
        if key not in f:
            f[key] = np.nan
    if group == "B":
        d = pd.read_csv(p / "diagnostics.csv").set_index("Step")
        assert d.index.equals(f.index) and (f.mine_debit == d.mine_stock_debit).all()
        assert np.allclose(f.coal, d.independent_coal, atol=1e-9, rtol=1e-12)
        assert np.allclose(f.wood, d.independent_wood, atol=1e-9, rtol=1e-12)
        assert (d.coal_stock_binding == 0).all() and (d.coal_rounded_zero == d.coal_transactions).all()
        assert (d.cost_calls.loc[30:] == d.activations.loc[30:]).all() and (d.cost_calls.loc[:29] == 0).all()
        for key in d:
            f[key] = d[key]
        f["coal_independent"] = d.independent_coal
        # Decimal subtraction uses the independently summed floating-point quantities.
        from decimal import Decimal, localcontext
        with localcontext() as ctx:
            ctx.prec = 60
            total = sum((Decimal(float(q)) for q in d.independent_coal), Decimal(0))
            accumulated = Decimal(0)
            remaining = []
            for q in d.independent_coal:
                accumulated += Decimal(float(q))
                remaining.append(str(Decimal(resource_row["initial_stock"]) - accumulated))
            f["mine_theoretical_remaining"] = remaining
        denom = int(d.with_candidates.sum())
        resource_row.update(coal_stock_binding=int(d.coal_stock_binding.sum()),
                            coal_transactions=int(d.coal_transactions.sum()),
                            mine_zero_debit_transactions=int(d.coal_rounded_zero.sum()),
                            max_coal_transaction=d.coal_max_transaction.max(),
                            max_transaction_over_ulp=d.coal_max_transaction.max()/math.ulp(resource_row["initial_stock"]),
                            cost_based_activations=int(d.cost_calls.sum()), candidate_activations=denom,
                            any_tie_activations=int(d.any_tie.sum()), mixed_tie_activations=int(d.mixed_tie.sum()),
                            any_tie_rate=d.any_tie.sum()/denom if denom else np.nan,
                            mixed_tie_rate=d.mixed_tie.sum()/denom if denom else np.nan)
        assert total <= 441 * 770 * run["parameters"]["fuel_needs_pc"] + 1e-8
        resource_row["coal_actual_independent"] = float(total)
        resource_row["theoretical_remaining"] = remaining[-1]
    else:
        from decimal import Decimal
        resource_row["theoretical_remaining"] = str(
            Decimal(resource_row["initial_stock"]) - Decimal(math.fsum(f.coal)))
    resource_row.update(actual_all_human_coal=math.fsum(f.coal),
                        actual_end_non_doll_coal=math.fsum(f.coal_end),
                        mine_stock_debit_total=f.mine_debit_cumulative.iloc[-1],
                        ratio_actual_initial=math.fsum(f.coal)/resource_row["initial_stock"],
                        theoretical_total_upper=441*770*run["parameters"]["fuel_needs_pc"],
                        extraction_cost_min=standard.Coal_extraction_cost.iloc[31:].min(),
                        extraction_cost_max=standard.Coal_extraction_cost.iloc[31:].max())
    manifest = dict(condition=condition, group=group, seed=seed, status="reused" if group == "A" else "new_complete",
                    path=str(p.relative_to(ROOT)), model_sha256=hashes["model.csv"],
                    source_manifest=run.get("manifest", run.get("signature")),
                    pre_state_sha256=event["state_sha256"], seconds=run["seconds"],
                    peak_rss_bytes=run["peak_rss_bytes"])
    return f, manifest, resource_row


def threshold_rows(f, identifiers, extinction):
    rows = []
    post = f.loc[30:]
    for threshold in (0, *THRESHOLDS):
        if threshold == 0:
            date = first(post.coal > 0)
            criteria = [("onset", date, date)]
        else:
            meets = post.coal_share.ge(threshold / 100)
            one = first(meets)
            confirmed = first(meets.rolling(20).sum().eq(20))
            criteria = [("first", one, one),
                        ("sustained20", confirmed, confirmed-19 if confirmed is not None else None)]
        for kind, event, beginning in criteria:
            rows.append(identifiers | dict(threshold_percent=threshold, kind=kind, event_step=event,
                                           start_step=beginning, reached=event is not None,
                                           restricted_wait=event-30 if event is not None else 770,
                                           competitor_extinction=event is None and extinction is not None,
                                           censor_step=799 if event is None else None))
    return rows


def analyze():
    signature = json.loads((HERE / "execution_environment.json").read_text())["signature"]
    summaries, manifests, resources, stability, timings, frames = [], [], [], [], [], []
    for condition in CONDITIONS:
        for seed in range(1, 21):
            pair = []
            for group in "AB":
                f, man, res = read_replicate(condition, group, seed, signature)
                ids = dict(condition=condition, group=group, seed=seed)
                pair.append(man["pre_state_sha256"])
                manifests.append(man)
                resources.append(res)
                frames.append(f.assign(**ids).reset_index())
                late = f.loc[600:799]
                extinct, zero = first(f.humans.eq(0)), first(f.population.eq(0))
                if extinct is not None:
                    assert f.humans.loc[extinct:].eq(0).all()
                result = ids | {key: late[key].mean() for key in LATE}
                result.update(valid_coal_share_steps=late.coal_share.count(),
                              coal_share_ratio_of_totals=late.coal.sum()/(late.coal+late.wood).sum() if (late.coal+late.wood).sum() else np.nan,
                              end_share_ratio_of_totals=late.coal_end.sum()/(late.coal_end+late.wood_end).sum() if (late.coal_end+late.wood_end).sum() else np.nan,
                              population_zero_step=zero, human_extinction_step=extinct,
                              zero_population_ever=zero is not None, extinct_ever=extinct is not None,
                              end_population_zero=f.population.iloc[-1] == 0,
                              end_human_extinct=f.humans.iloc[-1] == 0)
                summaries.append(result)
                timings.extend(threshold_rows(f, ids, extinct))
                for key in ("coal_share","non_doll_end_share","population","humans","coal","wood","forest","farm","satisfaction","total_cost"):
                    a, b = f.loc[600:699,key].mean(), f.loc[700:799,key].mean()
                    stability.append(ids | dict(metric=key, early=a, late=b, difference=b-a, absolute_difference=abs(b-a)))
            assert pair[0] == pair[1], (condition, seed, "pre-event state")

    reps, timing, stab = (pd.DataFrame(x) for x in (summaries, timings, stability))
    data = pd.concat(frames, ignore_index=True)
    steps_file = HERE / "replicate_time_series.csv.gz"
    data.to_csv(steps_file, index=False, compression={"method":"gzip","mtime":0})
    shared = [*LATE, "coal_share_ratio_of_totals","end_share_ratio_of_totals",
              "zero_population_ever","extinct_ever","end_population_zero","end_human_extinct"]
    save("replicate_manifest.csv", manifests)
    save("replicate_summary.csv", reps)
    save("resource_and_budget_validation.csv", resources)
    save("late_window_stability.csv", stab)
    save("adoption_timing_by_run.csv", timing)
    save("condition_summary.csv", [dict(condition=c, group=g, metric=k) | stats(x[k]) for (c,g),x in
                                   reps.groupby(["condition","group"]) for k in shared])
    change, deltas = [], []
    pp = {"coal_share","non_doll_end_share","non_doll_activity_share","coal_share_ratio_of_totals",
          "end_share_ratio_of_totals","satisfaction","zero_population_ever","extinct_ever","end_population_zero","end_human_extinct"}
    for c, block in reps.groupby("condition"):
        for k in shared:
            pivot = block.pivot(index="seed", columns="group", values=k).astype(float)
            unit = "pp" if k in pp else "model_unit"
            d = (pivot.B - pivot.A) * (100 if k in pp else 1)
            change.append(dict(condition=c, metric=k, unit=unit) | stats(d))
            for seed, value in d.items():
                deltas.append(dict(condition=c, seed=seed, metric=k, unit=unit, difference=value))
    save("paired_contrasts.csv", change)
    save("paired_differences.csv", deltas)
    save("stability_summary.csv", [dict(condition=c, group=g, metric=k) |
                                  {f"signed_{q}": v for q,v in stats(x.difference).items()} |
                                  {f"absolute_{q}": v for q,v in stats(x.absolute_difference).items()}
                                  for (c,g,k),x in stab.groupby(["condition","group","metric"])])
    adoption = []
    cumulative = []
    for (c,g,k,h), x in timing.groupby(["condition","group","kind","threshold_percent"]):
        ident = dict(condition=c, group=g, kind=k, threshold_percent=h)
        adoption.append(ident | dict(n_total=len(x), reached=int(x.reached.sum()),
                         right_censored=int((~x.reached).sum()), attained_rate=x.reached.mean(),
                         competitor_extinction=int(x.competitor_extinction.sum()),
                         median_among_reached=x.event_step.median(), p25_among_reached=x.event_step.quantile(.25),
                         p75_among_reached=x.event_step.quantile(.75),
                         median_start_among_reached=x.start_step.median(),
                         restricted_mean_wait=x.restricted_wait.mean()))
        for step in range(30, 800):
            cumulative.append(ident | dict(Step=step, proportion=x.event_step.le(step).mean()))
    save("adoption_timing_summary.csv", adoption)
    save("cumulative_attainment.csv", cumulative)
    save("paired_adoption_wait.csv", [dict(condition=c, kind=k, threshold_percent=h) |
         stats(pivot.B-pivot.A) for (c,k,h),x in timing.groupby(["condition","kind","threshold_percent"])
         for pivot in [x.pivot(index="seed",columns="group",values="restricted_wait")]])
    classes = []
    for c, x in reps.groupby("condition"):
        pivot = x.pivot(index="seed", columns="group", values="coal_share")
        for h in THRESHOLDS:
            valid = pivot.dropna()
            a, b = valid.A.ge(h/100), valid.B.ge(h/100)
            classes.append(dict(condition=c, threshold_percent=h,
                                n_A=pivot.A.count(), n_B=pivot.B.count(),
                                count_A=pivot.A.ge(h/100).sum(), count_B=pivot.B.ge(h/100).sum(),
                                rate_A=pivot.A.ge(h/100).sum()/pivot.A.count(), rate_B=pivot.B.ge(h/100).sum()/pivot.B.count(),
                                n_paired=len(valid), crossed_up=(~a & b).sum(), crossed_down=(a & ~b).sum(),
                                mean_A=pivot.A.mean(), mean_B=pivot.B.mean(),
                                mean_class_A=pivot.A.mean()>=h/100,mean_class_B=pivot.B.mean()>=h/100))
    save("threshold_classification_summary.csv", classes)
    m = reps.groupby(["condition","group"]).coal_share.mean().unstack()
    m["rank_A"] = rankdata(-m.A, method="min")
    m["rank_B"] = rankdata(-m.B, method="min")
    m["spearman_rho"] = spearmanr(m.A,m.B).statistic
    save("condition_ranking.csv", m.reset_index())
    mean = data.groupby(["condition","group","Step"])[["coal_share","population","farm","forest","coal","wood",
            "satisfaction","total_cost"]].agg(["mean","count"])
    mean.columns = ["_".join(c) for c in mean.columns]
    save("mean_time_series.csv",mean.reset_index())
    tie = []
    for c,x in pd.DataFrame(resources).query("group == 'B'").groupby("condition"):
        n = x.candidate_activations.sum()
        tie.append(dict(condition=c, candidate_activations=int(n),
                        mixed_tie_activations=int(x.mixed_tie_activations.sum()),
                        any_tie_activations=int(x.any_tie_activations.sum()),
                        mixed_tie_frequency=x.mixed_tie_activations.sum()/n,
                        any_tie_frequency=x.any_tie_activations.sum()/n) |
                   {f"replicate_mixed_tie_{k}":v for k,v in stats(x.mixed_tie_rate).items()})
    save("tie_frequency.csv",tie)
    print("240 trajectories verified; 120 paired onset-state digests match", flush=True)


if __name__ == "__main__":
    analyze()
