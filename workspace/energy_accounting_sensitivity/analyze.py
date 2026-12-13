"""Build seed-level and paired summaries from completed immutable checkpoints."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import norm, t

HERE = Path(__file__).resolve().parent
CONTROL = "bmr0.75_food0.02"
GROUP = ["condition", "group", "level", "bmr", "ex_cost_Food", "Rf", "beta"]
METRICS = {
    "coal_share_pct": ("coal_share_pct", "%", "期末非dollの石炭FU÷総燃料FU。分母ゼロは欠測"),
    "coal_share_step799": ("coal_share_pct", "%", "Step 799の期末非doll石炭依存率。分母ゼロは欠測"),
    "population": ("population", "人口相当値", "期末非doll"),
    "population_with_doll": ("population_with_doll", "人口相当値", "期末全個体"),
    "coal": ("activity_all_coal", "FU", "採取時点の全個体。後で除去された個体も含む"),
    "wood": ("activity_all_wood", "FU", "採取時点の全個体"),
    "total_fuel": ("total_fuel", "FU", "採取時点の石炭＋薪"),
    "demand": ("activity_all_demand", "FU", "採取時点の総需要"),
    "unmet": ("activity_all_unmet", "FU", "採取時点の未充足需要"),
    "satisfaction": ("activity_all_satisfaction", "割合", "(需要−未充足)/需要、需要ゼロは欠測"),
    "fuel_cost": ("fuel_cost", "MEU", "全個体の薪・石炭の採取・輸送4項の和"),
    "cost_per_fu": ("activity_all_cost_per_fu", "MEU/FU", "全個体の総支出÷総採取。分母ゼロは欠測"),
    "coal_end_non_doll": ("coal_end_non_doll", "FU", "期末非dollの石炭取得量"),
    "wood_end_non_doll": ("wood_end_non_doll", "FU", "期末非dollの薪取得量"),
    "coal_favor_share": ("coal_favor_share", "割合", "期末非doll中の石炭選好者比率"),
    "forest": ("forest", "セル", "期末森林"),
    "farm": ("farm", "セル", "期末耕地"),
    "waste": ("waste", "セル", "期末荒廃地"),
    "stock": ("stock", "FU", "期末森林の薪在庫"),
    "forest_capacity_mean": ("forest_capacity_mean", "FU/セル", "期末薪在庫÷森林セル数"),
    "forest_to_farm": ("forest_to_farm", "件", "森林から耕地への転換"),
    "harvest": ("harvest", "FU", "森林の採取前後の薪在庫差"),
    "excess_harvest": ("excess_harvest", "FU", "回復枠を超えた薪収穫"),
    "regrowth": ("regrowth", "FU", "通常回復による薪増分"),
    "first_fill": ("first_fill", "FU", "復帰森林の初回充填"),
}
EXTINCTION = ("before_mine", "intro_zero", "after_mine", "reappeared", "last_zero")

def save(name, data):
    pd.DataFrame(data).to_csv(HERE / f"{name}.csv", index=False)

def stats(values):
    data = pd.Series(values, dtype=float).dropna()
    n = len(data)
    mean, sd = data.mean(), data.std()
    se = sd / np.sqrt(n) if n else np.nan
    half = t.ppf(.975, n-1) * se if n > 1 else np.nan
    return dict(n=n, mean=mean, sd=sd, se=se, low=mean-half, high=mean+half,
                median=data.median(), minimum=data.min(), maximum=data.max())

def wilson(events, n):
    z = norm.ppf(.975)
    p = events/n
    center = (p+z*z/(2*n))/(1+z*z/n)
    half = z*np.sqrt((p*(1-p)+z*z/(4*n))/n)/(1+z*z/n)
    return max(0., center-half), min(1., center+half)

def summarize_run(path, identifiers):
    model = pd.read_csv(path / "model.csv").iloc[1:].reset_index(drop=True)
    f = pd.read_csv(path / "forest.csv")
    intro = pd.read_csv(path / "introduction.csv")
    assert f.Step.tolist() == model.Step.tolist() == list(range(800)), path
    assert (f[["farm","forest","waste","mine","desert"]].sum(axis=1) == 441).all(), path
    assert (f.residual.abs() <= f.tolerance).all(), path
    assert len(intro) == 8 and intro.first_food.eq(1).all(), path
    denominator = f.wood_end_non_doll + f.coal_end_non_doll
    valid = denominator.gt(0)
    assert valid.equals(f.coal_share.notna()), path
    assert np.allclose(f.coal_share[valid], model.Coal_share[valid]), path
    f["coal_share_pct"] = (100 * model.Coal_share).where(valid)
    f["total_fuel"] = f.activity_all_coal + f.activity_all_wood
    f["fuel_cost"] = f[["activity_all_extract_wood","activity_all_transport_wood",
                        "activity_all_extract_coal","activity_all_transport_coal"]].sum(axis=1)
    late = f.iloc[600:800]
    run = dict(identifiers, coal_share_valid=bool(valid.iloc[600:].any()),
               coal_share_step799_valid=bool(valid.iloc[-1]),
               zero_fuel_positive_population_steps=int(((~valid) & (f.population > 0)).iloc[600:].sum()))
    for name, (column, _, _) in METRICS.items():
        selected = late[column].iloc[-1:] if name == "coal_share_step799" else late[column]
        run[name] = selected.mean()
        run[name+"_undefined_steps"] = int(selected.isna().sum())
    ext = []
    for label in ("population", "population_with_doll"):
        values = f[label].to_numpy()
        zeros = np.flatnonzero(values == 0)
        ext.append(dict(**identifiers, population_definition=label,
                        first_zero=int(zeros[0]) if zeros.size else None,
                        before_mine=bool((values[:30] == 0).any()),
                        intro_zero=bool(values[30] == 0),
                        after_mine=bool((values[31:] == 0).any()),
                        reappeared=bool(zeros.size and (values[zeros[0]+1:] > 0).any()),
                        last_zero=bool(values[-1] == 0)))
    run["last_zero_all"] = ext[1]["last_zero"]
    run["last_zero_non_doll"] = ext[0]["last_zero"]
    site = intro.iloc[0]
    state = dict(**identifiers, pre_population=site.pre_population, pre_population_with_doll=f.population_with_doll.iloc[29],
                 pre_forests=site.pre_forests, pre_farms=site.pre_farms, pre_waste=site.pre_waste,
                 introduction_added=int(intro.new_doll.sum()), introduction_survived=int(intro.survives_step.sum()),
                 introduction_old_residents=int(intro.old_residents.sum()), introduction_zero_food=int(intro.removed_zero_food.sum()),
                 population_with_doll_after_introduction=f.population_with_doll.iloc[30])
    changes = []
    for metric in ("coal_share_pct","population","stock"):
        first, last = f[metric].iloc[600:700], f[metric].iloc[700:800]
        changes.append(dict(**identifiers, metric=metric, mean_600_699=first.mean(), mean_700_799=last.mean(),
                            difference=last.mean()-first.mean(), n_600_699=first.count(), n_700_799=last.count()))
    return run, ext, state, changes

def factorial(runs):
    effects = []
    # Each simple effect holds the other input and site fixed; seeds form paired blocks.
    for condition, group in runs.groupby("condition"):
        for factor, fixed, reference in (("bmr", "ex_cost_Food", .75), ("ex_cost_Food", "bmr", .02)):
            for fixed_value, block in group.groupby(fixed):
                base = block[block[factor] == reference].set_index("seed")
                for value, cell in block.groupby(factor):
                    if value == reference:
                        continue
                    for metric in ("coal_share_pct","population","coal","total_fuel","last_zero_all"):
                        data = cell.set_index("seed")[metric].astype(float)-base[metric].astype(float)
                        effects.append(dict(condition=condition, factor=factor, fixed_factor=fixed,
                                            fixed_value=fixed_value, value=value, reference=reference,
                                            metric=metric, **stats(data)))
    return effects

def main():
    metadata = json.loads((HERE/"execution_metadata.json").read_text())
    assert metadata["status"] == "complete" and metadata["new_total"] == 1920
    design = pd.read_csv(HERE / "experiment_conditions.csv")
    reused = pd.read_csv(HERE / "reused_replicates.csv").set_index(["condition","seed"])
    runs, extinctions, introductions, convergence = [], [], [], []
    for condition in design.to_dict("records"):
        identifiers = {key: condition[key] for key in GROUP}
        for seed in range(1,21):
            name, level = condition["condition"], condition["level"]
            path = (HERE.parent / reused.loc[(name,seed),"path"] if condition["baseline"]
                    else HERE/"replicates"/name/level/f"{seed:02}")
            run, ext, state, changes = summarize_run(path, dict(identifiers, seed=seed, reused=condition["baseline"]))
            runs.append(run)
            extinctions.extend(ext)
            introductions.append(state)
            convergence.extend(changes)
    runs = pd.DataFrame(runs)
    assert len(runs) == 2160
    summaries, pairs, paired_stats, crossings = [], [], [], []
    for group_key, trial in runs.groupby(GROUP, sort=True):
        labels = dict(zip(GROUP,group_key))
        control = runs[(runs.condition == labels["condition"]) & (runs.level == CONTROL)].set_index("seed")
        trial = trial.set_index("seed")
        assert len(control) == len(trial) == 20 and control.index.equals(trial.index)
        for metric in METRICS:
            observed = trial[metric]
            result = stats(observed)
            summaries.append(dict(**labels, metric=metric, **result, undefined_runs=20-result["n"],
                                  undefined_steps=int(trial[metric+"_undefined_steps"].sum())))
            if labels["level"] == CONTROL:
                continue
            difference = observed - control[metric]
            paired = stats(difference)
            paired_stats.append(dict(**labels, metric=metric, **paired))
            for seed in trial.index:
                pairs.append(dict(**labels, seed=seed, metric=metric, control=control.loc[seed,metric],
                                  treatment=observed[seed], difference=difference[seed], paired_n=paired["n"],
                                  paired_mean=paired["mean"], paired_low=paired["low"], paired_high=paired["high"]))
            if metric == "coal_share_pct":
                a, b = stats(control[metric]), result
                for threshold in (20,40,60,80):
                    valid = a["n"] > 0 and b["n"] > 0
                    crosses = ((a["mean"] >= threshold) != (b["mean"] >= threshold)) if valid else None
                    uncertain = (a["n"] <= 1 or b["n"] <= 1 or a["low"] <= threshold <= a["high"]
                                 or b["low"] <= threshold <= b["high"]) if valid else None
                    crossings.append(dict(**labels, threshold=threshold, baseline_n=a["n"], treatment_n=b["n"],
                                          baseline_mean=a["mean"], treatment_mean=b["mean"], comparable=valid,
                                          crosses=crosses, uncertain=uncertain))
    ext_summary = []
    for keys, group in pd.DataFrame(extinctions).groupby(GROUP+["population_definition"]):
        for metric in EXTINCTION:
            n, events = len(group), int(group[metric].sum())
            low, high = wilson(events,n)
            ext_summary.append(dict(**dict(zip(GROUP+["population_definition"],keys)), event=metric,
                                    n=n, events=events, rate=events/n, low=low, high=high))
    conv = pd.DataFrame(convergence)
    conv_group = []
    for keys, group in conv.groupby(GROUP+["metric"]):
        stat = stats(group.difference)
        shift = stat["n"] >= 2 and (stat["low"] > 0 or stat["high"] < 0)
        conv_group.append(dict(**dict(zip(GROUP+["metric"],keys)), **stat, detectable_shift=shift,
                               insufficient_data=stat["n"] < 2, extension_candidate=shift))
    beta_relationship = runs.groupby(GROUP, as_index=False).agg(
        coal_share_pct=("coal_share_pct","mean"), valid_coal=("coal_share_pct","count"),
        population=("population","mean"), extinction_rate=("last_zero_all","mean"),
        coal=("coal","mean"), total_fuel=("total_fuel","mean"))
    definitions = [dict(metric=name, source=column, unit=unit, definition=definition, window="Step 799" if name == "coal_share_step799" else "600–799のStep平均")
                   for name,(column,unit,definition) in METRICS.items()]
    definitions.extend([
        dict(metric="remaining_metabolic_energy",source="取得不能",unit="MEU",definition="既存観測に残高なし",window="該当なし"),
        dict(metric="cumulative_coal",source="model.Cumulative_coal_production",unit="FU",
             definition="在庫差による累積値。10^17 FUの丸めのため実調達の代理に使わない",window="各Step"),
        dict(metric="extinction",source="forest.population / population_with_doll",unit="二項比率",
             definition="Step末ゼロの有無。導入前0–29、導入時30、導入後31–799、終点799。全人口と非dollを別集計",
             window="該当区間"),
    ])
    for name, rows in (("replicate_level_summary",runs),("pilot_results_summary",summaries),
                       ("paired_differences",pairs),("paired_effect_summary",paired_stats),
                       ("extinction_summary",ext_summary),("extinction_replicates",extinctions),
                       ("threshold_crossings",crossings),("convergence_diagnostics",conv_group),
                       ("convergence_replicates",conv),("initial_state_diagnostics",introductions),
                       ("statistics_definition",definitions),("factorial_simple_effects",factorial(runs)),
                       ("beta_relationships",beta_relationship)):
        save(name, rows)
    print("2160 replicates; 108 conditions; statistics committed")

if __name__ == "__main__":
    main()
