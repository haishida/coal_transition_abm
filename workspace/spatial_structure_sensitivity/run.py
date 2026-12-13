"""Validate and resume the T7-003 experiment."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT/"Coal_Transition_ABM_Revision_v0_5_coal_introduction"
MODEL = ROOT/"Coal_Transition_ABM_Revision_v0_6_spatial_structure"
T5 = ROOT/"coal_introduction_sensitivity"
GROUPS = {
    "A": (21, [(10,10)]),
    "B": (21, [(5,5),(15,5),(5,15),(15,15)]),
    "C": (41, [(20,20)]),
    "D": (41, [(10,10),(30,10),(10,30),(30,30)]),
}
CONDITIONS = ("food_03","food_06","food_09")


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(name, rows):
    with (HERE/name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_a():
    rows = []
    with (T5/"replicate_provenance.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["condition"] not in CONDITIONS or row["mode"] != "coal_only":
                continue
            path = ROOT/row["path"]
            run = load(path/"run.json")
            assert run["status"]=="complete" and run["steps"]==800
            assert run["manifest"]==row["manifest"]==load(T5/"execution_metadata.json")["manifest"]
            assert all(run[key]==int(row["seed"]) for key in ("seed","python_seed","numpy_seed","mesa_seed"))
            expected = load(T5/"replicates"/"coal_only"/row["condition"]/"01"/"run.json")["parameters"]
            assert run["parameters"]==expected
            assert all(sha(path/name)==checksum==row[name] for name,checksum in run["output_sha256"].items())
            rows.append(dict(group="A",condition=row["condition"],seed=int(row["seed"]),
                             path=row["path"],status="complete",origin="T5-A1",
                             hashes=json.dumps(run["output_sha256"],sort_keys=True)))
    assert {(r["condition"],r["seed"]) for r in rows} == {(c,s) for c in CONDITIONS for s in range(1,21)}
    assert len(rows)==60
    return rows


def runtime():
    import mesa
    import numpy
    import pandas
    return dict(python=sys.version,platform=platform.platform(),mesa=mesa.__version__,
        numpy=numpy.__version__,pandas=pandas.__version__,
        sources={str(p.relative_to(ROOT)):sha(p) for directory in (BASE,MODEL)
            for p in sorted(directory.glob("*.py"))} |
            {f"{HERE.name}/{name}":sha(HERE/name) for name in ("worker.py","run.py")})


def parameters(g,c):
    expected = load(T5/"replicates"/"coal_only"/c/"01"/"run.json")["parameters"].copy()
    size, positions = GROUPS[g]
    expected.update(width=size,height=size,mine_position=list(positions[0]))
    return expected


def execute(g,c,s,observed=True,base=False,legacy=False,trial=""):
    size, positions = GROUPS[g]
    params = parameters(g,c)
    if legacy:
        params["coal_introduction_mode"]="legacy"
    if not base:
        params.update(mine_positions=[list(p) for p in positions],mine_count=len(positions))
    task = dict(group=g,condition=c,seed=s,observed=observed,positions=[list(p) for p in positions],
                parameters=params,model=str(BASE if base else MODEL),
                fingerprint=s==1 and not legacy)
    provenance = runtime()
    task["provenance"] = provenance
    suffix = "base" if base else "on" if observed else "off"
    if legacy:
        suffix += "_legacy"
    if trial:
        suffix += "_"+trial
    path = HERE/"replicates"/g/c/f"{s:02}"/suffix
    if path.exists():
        run = load(path/"run.json")
        stored = run["task"]
        # Analysis and scheduling changes preserve valid completed simulations.
        same = all(stored[key] == value for key, value in task.items() if key != "provenance")
        prior_env = stored["provenance"]
        same &= all(prior_env[key] == value for key, value in provenance.items() if key != "sources")
        same &= all(prior_env["sources"].get(name) == checksum
                    for name, checksum in provenance["sources"].items() if name != f"{HERE.name}/run.py")
        if (not same or run["status"] != "complete"
                or not all(sha(path/name)==value for name,value in run["hashes"].items())):
            raise ValueError(f"Saved run differs from the requested run: {path}")
        print(f"reuse {g} {c} {s} {suffix}",flush=True)
        return path
    print(f"start {g} {c} {s} {suffix}",flush=True)
    subprocess.run([sys.executable,"-B",str(HERE/"worker.py"),json.dumps(task),str(path)],check=True)
    print(f"complete {g} {c} {s} {suffix}",flush=True)
    return path


def verify_gates(pool):
    import numpy as np
    import pandas as pd
    tasks = [(g,c,1,flag) for g in GROUPS for c in CONDITIONS for flag in (True,False)]
    tasks += [("A",c,s,True) for c in CONDITIONS for s in (2,3)]
    tasks += [("A","food_06",1,False,True,True),("A","food_06",1,False,False,True)]
    list(pool.map(lambda args:execute(*args),tasks))
    rows = []
    def equal(left,right):
        assert sha(left/"model.csv")==sha(right/"model.csv"),(left,right)
    for g in GROUPS:
        for c in CONDITIONS:
            on, off = execute(g,c,1),execute(g,c,1,False)
            equal(on,off)
            rows.append(dict(check="observation_invariance",group=g,condition=c,seed=1,status="pass"))
            if g in "BD":
                reference = execute("A" if g=="B" else "C",c,1)
                assert load(reference/"run.json")["checks"]==load(on/"run.json")["checks"]
                rows.append(dict(check="pre_intervention_state_and_rng",group=g,condition=c,seed=1,status="pass"))
    for c in CONDITIONS:
        for s in (1,2,3):
            on = execute("A",c,s)
            old = T5/"replicates"/"coal_only"/c/f"{s:02}"
            equal(on,old)
            columns = {"activity_all_coal":"all_activity_coal","activity_all_wood":"all_activity_wood",
                       "activity_share":"all_activity_share","coal_share":"non_doll_end_share",
                       "population":"population_non_doll","humans":"humans","dolls":"dolls",
                       "forest":"forest","farm":"farm","waste":"waste","mine":"mine",
                       "wood_end_non_doll":"non_doll_end_wood","coal_end_non_doll":"non_doll_end_coal"}
            new_rows = pd.read_csv(on/"series.csv",float_precision="round_trip")
            old_rows = pd.read_csv(old/"t5_step.csv",float_precision="round_trip")
            for a,b in columns.items():
                if a in ("activity_share","coal_share"):
                    prefix = "all_activity" if a == "activity_share" else "non_doll_end"
                    values = old_rows[prefix+"_coal"]/old_rows[prefix+"_fuel"].replace(0,np.nan)
                else:
                    values = old_rows[b]
                if a=="coal_share":
                    # The archived corrected ratio uses fsum wood, as opposed to the
                    # standard model reporter's ordinary accumulation order.
                    wood,coal = new_rows.wood_end_non_doll,new_rows.coal_end_non_doll
                    actual = coal/(coal+wood).replace(0,np.nan)
                else:
                    actual = new_rows[a]
                assert np.array_equal(actual,values,equal_nan=True),(c,s,a)
            rows.append(dict(check="coal_only_compatibility",group="A",condition=c,seed=s,status="pass"))
    equal(execute("A","food_06",1,False,True,True),execute("A","food_06",1,False,False,True))
    rows.append(dict(check="legacy_compatibility",group="A",condition="food_06",seed=1,status="pass"))
    table("validation_inventory.csv",rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,choices=(1,2,3),default=1)
    parser.add_argument("--pilot",action="store_true")
    options = parser.parse_args()
    with (HERE/".run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        archived = verify_a()
        table("replicate_manifest.csv",archived)
        with ThreadPoolExecutor(max_workers=options.workers) as pool:
            verify_gates(pool)
            if options.pilot:
                from performance import verify_and_report
                subprocess.run([sys.executable,"-B",str(HERE/"test_mechanisms.py")], check=True)
                subprocess.run([sys.executable,"-B",str(HERE/"resource_gate.py")], check=True)
                verify_and_report(options.workers)
                import pandas as pd
                import numpy as np
                for group in "BCD":
                    jobs = [(group,c,s) for c in CONDITIONS for s in range(1,21)]
                    for path in pool.map(lambda args:execute(*args),jobs):
                        obs = pd.read_csv(path/"series.csv")
                        assert len(obs) == 800 and obs.Step.tolist() == list(range(800))
                        assert obs.dolls.eq(0).all()
                        assert obs.mine.eq(0).iloc[:30].all() and obs.mine.eq(len(GROUPS[group][1])).iloc[30:].all()
                        m = pd.read_csv(path/"mines.csv")
                        direct = m.groupby("Step").coal.sum().reindex(obs.Step,fill_value=0)
                        assert np.allclose(direct,obs.activity_all_coal,atol=1e-9,rtol=0)
                        assert m.stock.ge(0).all()
                        assert obs.residual.abs().le(obs.tolerance).all()
                        initial = pd.read_csv(path/"initial.csv")
                        assert np.array_equal(obs.humans.diff().fillna(obs.humans.iloc[0]-initial.humans.sum()),
                                              obs.births-obs.deaths)
                        expected = obs.activity_all_coal/(obs.activity_all_coal+obs.activity_all_wood).replace(0,np.nan)
                        assert np.allclose(expected,obs.activity_share,equal_nan=True)
                        record = load(path/"run.json")
                        task = record["task"]
                        archived.append(dict(group=group,condition=task["condition"],seed=task["seed"],
                            path=str(path.relative_to(ROOT)),status="complete",origin="T7-003",
                            hashes=json.dumps(record["hashes"],sort_keys=True)))
                        table("replicate_manifest.csv",archived)


if __name__=="__main__":
    main()
