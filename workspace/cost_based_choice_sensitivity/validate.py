"""T2-002 mandatory trajectory checks using independent worker processes."""
import csv
import hashlib
import json
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "Coal_Transition_ABM_Revision_v0_6_cost_based_choice"
REFERENCE = HERE.parent / "coal_introduction_sensitivity" / "replicates" / "coal_only"
REPRESENTATIVE = {"food_01", "food_06", "food_12"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_case(job, signature):
    condition, seed, mode, observed = job
    reference = REFERENCE / condition / f"{seed:02d}"
    overrides = json.loads((reference / "run.json").read_text())["overrides"]
    if mode == "B":
        overrides["fuel_choice_mode"] = "cost_based"
    output = HERE / "validation" / condition / f"{seed:02d}" / f"{mode}_{observed}"
    command = [sys.executable, str(HERE / "worker.py"), json.dumps(overrides),
               str(seed), "800", str(output), observed, signature]
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        try:
            old = json.loads((output / "run.json").read_text())
            valid = (old["manifest"] == signature and old["status"] == "complete"
                     and old["overrides"] == overrides and old["seed"] == seed
                     and old["steps"] == 800 and old["observed"] == (observed == "on")
                     and "model.csv" in old["output_sha256"]
                     and all(digest(output / name) == sha for name, sha in old["output_sha256"].items()))
        except (OSError, ValueError, KeyError):
            valid = False
        if not valid:
            from time import time_ns
            output.rename(output.with_name(f"{output.name}.quarantine-{time_ns()}"))
    if not output.exists():
        with output.with_suffix(".log").open("w") as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    print(condition, seed, mode, observed, flush=True)
    return job, output


def main():
    conditions = [row["condition"] for row in csv.DictReader((HERE / "experiment_conditions.csv").open())]
    jobs = [(c, 1, mode, observation)
            for c in conditions
            for mode, observation in ([("A", "on"), ("B", "on"), ("A", "off"), ("B", "off")]
                                      if c in REPRESENTATIVE else [("A", "on")])]
    jobs += [(c, s, "A", "on") for c in sorted(REPRESENTATIVE) for s in (2, 3)]
    sources = {str(p.relative_to(HERE.parent)): digest(p)
               for p in sorted([*SOURCE.glob("*.py"), HERE / "worker.py"])}
    from importlib.metadata import version
    metadata = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                    packages={p: version(p) for p in ("mesa", "numpy", "pandas", "scipy")},
                    sha256=sources)
    signature = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    (HERE / "validation_environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with ThreadPoolExecutor(max_workers=3) as pool:
        output = dict(pool.map(lambda job: run_case(job, signature), jobs))
    rows = []
    pre = []

    def record(check, c, s, mode, file, equal):
        rows.append(dict(check=check, condition=c, seed=s, group=mode,
                         file=file, passed=bool(equal)))

    for (c, s, mode, observation), path in output.items():
        if mode == "A" and observation == "on":
            ref = REFERENCE / c / f"{s:02d}"
            record("compatibility", c, s, mode, "model.csv",
                   digest(path / "model.csv") == digest(ref / "model.csv")
                   and len(pd.read_csv(path / "model.csv")) == 801)
            for file in ("forest.csv", "t5_step.csv", "t5_event.csv", "t5_event_cells.csv"):
                a, b = (pd.read_csv(root / file) for root in (path, ref))
                if file == "t5_step.csv":
                    import numpy as np
                    for prefix in ("all_activity", "non_doll_activity", "non_doll_end"):
                        coal = a[f"{prefix}_coal"]
                        total = coal + a[f"{prefix}_wood"]
                        valid = total > 0
                        record("corrected_share", c, s, mode, prefix,
                               np.allclose(a.loc[valid, f"{prefix}_share"],
                                           (coal / total)[valid], atol=1e-15, rtol=1e-12))
                    a = a.drop(columns=[k for k in a.columns if k.endswith("_share")])
                    b = b[a.columns]
                record("compatibility", c, s, mode, file, a.equals(b))
            record("compatibility", c, s, mode, "introduction.csv",
                   digest(path / "introduction.csv") == digest(ref / "introduction.csv"))
        if observation == "off":
            record("observation", c, s, mode, "model.csv",
                   digest(path / "model.csv") == digest(output[c, s, mode, "on"] / "model.csv"))
    for c in sorted(REPRESENTATIVE):
        a, b = [pd.read_csv(output[c, 1, g, "on"] / "t5_step.csv").query("Step < 30")
                for g in "AB"]
        record("pre_intervention", c, 1, "A/B", "t5_step.csv", a.equals(b))
        b_run = output[c, 1, "B", "on"]
        fuel = pd.read_csv(b_run / "t5_step.csv")
        mine = pd.read_csv(b_run / "model.csv").Cumulative_coal_production
        unbooked = (fuel.all_activity_coal.to_numpy() > 0) & (mine.diff().iloc[1:].to_numpy() == 0)
        record("mine_stock_debit", c, 1, "B", "t5_step.csv+model.csv", not unbooked.any())
        for key in ("population_non_doll", "humans", "farm", "forest", "all_activity_wood"):
            dif = b[key] - a[key]
            pre.append(dict(condition=c, metric=key, mean_B_minus_A=dif.mean(),
                            max_absolute=dif.abs().max(), step_29_A=a[key].iloc[-1],
                            step_29_B=b[key].iloc[-1]))
    pd.DataFrame(rows).to_csv(HERE / "validation_results.csv", index=False)
    pd.DataFrame(pre).to_csv(HERE / "pre_intervention_differences.csv", index=False)
    if not all(row["passed"] for row in rows):
        raise SystemExit("Mandatory validation failed. Production runs are blocked.")


if __name__ == "__main__":
    import fcntl

    with (HERE / ".validation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
