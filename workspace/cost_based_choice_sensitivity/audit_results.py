"""Verify existing A results and summarize the evidence for the production stop."""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from validate import HERE, REFERENCE, REPRESENTATIVE, digest


def reference_inventory():
    rows = []
    summaries = []
    design = pd.read_csv(HERE / "experiment_conditions.csv").set_index("condition")
    for condition, settings in design.iterrows():
        for seed in range(1, 21):
            path = REFERENCE / condition / f"{seed:02d}"
            run = json.loads((path / "run.json").read_text())
            assert run["status"] == "complete" and run["steps"] == 800
            assert all(run[k] == seed for k in ("seed", "python_seed", "numpy_seed", "mesa_seed"))
            for k in ("fuel_needs_pc", "cultivable_rate", "ex_cost_Coal", "bmr", "ex_cost_Food",
                      "metabo", "eta_Human", "mutant_rate", "width", "height", "fix_initial_food_supply"):
                assert run["parameters"][k] == settings[k], (condition, k)
            assert run["parameters"]["coal_introduction_mode"] == "coal_only"
            assert run["parameters"]["neighbor_radius"] == 10
            assert run["parameters"]["mine_position"] == [10, 10]
            assert run["parameters"]["timing_put_mine"] == 30
            assert run["parameters"]["forest_recovery_rate"] == 1
            assert run["output_sha256"] and all(digest(path / f) == sha
                                                 for f, sha in run["output_sha256"].items())
            frame = pd.read_csv(path / "t5_step.csv")
            standard = pd.read_csv(path / "model.csv")
            assert len(standard) == 801 and frame.Step.tolist() == list(range(800))
            rows.append(dict(group="A", condition=condition, seed=seed, status="verified_reference",
                             path=str(path.relative_to(HERE.parent)), source_manifest=run["manifest"],
                             model_csv_sha256=run["output_sha256"]["model.csv"],
                             observation_sha256=run["output_sha256"]["t5_step.csv"]))
            rows.append(dict(group="B", condition=condition, seed=seed, status="blocked_by_validation"))
            late = frame.query("600 <= Step <= 799")
            summary = dict(group="A", condition=condition, seed=seed)
            for label in ("all_activity", "non_doll_end"):
                coal = late[f"{label}_coal"]
                total = coal + late[f"{label}_wood"]
                summary[f"{label}_mean_share"] = (coal / total.where(total > 0)).mean()
                summary[f"{label}_ratio_of_totals"] = coal.sum() / total.sum() if total.sum() > 0 else np.nan
            summaries.append(summary)
    pd.DataFrame(rows).to_csv(HERE / "replicate_manifest.csv", index=False)
    df = pd.DataFrame(summaries)
    df.to_csv(HERE / "replicate_summary.csv", index=False)
    results = []
    for condition, frame in df.groupby("condition"):
        for metric in df.columns[3:]:
            x = frame[metric].dropna()
            n = len(x)
            mean = x.mean()
            sd = x.std()
            se = sd / np.sqrt(n) if n else np.nan
            radius = t.ppf(0.975, n - 1) * se if n > 1 else np.nan
            results.append(dict(group="A", condition=condition, metric=metric, n=n, mean=mean,
                                sd=sd, mcse=se, lower=mean-radius, upper=mean+radius,
                                median=x.median(), p025=x.quantile(.025), p975=x.quantile(.975)))
    pd.DataFrame(results).to_csv(HERE / "condition_summary.csv", index=False)


def gate_evidence():
    rows = []
    for condition in sorted(REPRESENTATIVE):
        for group in "AB":
            path = HERE / "validation" / condition / "01" / f"{group}_on"
            frame = pd.read_csv(path / "t5_step.csv")
            stock = pd.read_csv(path / "model.csv").Cumulative_coal_production
            booked = stock.diff().iloc[1:].to_numpy()
            actual = frame.all_activity_coal.to_numpy()
            for step in np.flatnonzero((actual > 0) & (booked == 0)):
                rows.append(dict(condition=condition, seed=1, group=group, step=step,
                                 actual_coal=actual[step], mine_stock_debit=booked[step]))
    pd.DataFrame(rows, columns=["condition", "seed", "group", "step", "actual_coal",
                                "mine_stock_debit"]).to_csv(HERE / "coal_stock_rounding.csv", index=False)


if __name__ == "__main__":
    reference_inventory()
    gate_evidence()
