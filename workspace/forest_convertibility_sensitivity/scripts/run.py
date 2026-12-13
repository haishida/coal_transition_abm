"""Validate v0.4 provenance, run mandatory gates, then resume the T4 pilot."""
import argparse
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
BASE = ROOT / "Coal_Transition_ABM_Revision_v0_4_forest_regeneration"
MODEL = ROOT / "Coal_Transition_ABM_Revision_v0_5_forest_convertibility"
ARCHIVE = BASE / "forest_regeneration_validation"
SETTINGS = dict(forest_recovery_rate=1.0, fix_initial_food_supply=True, mutant_rate=.05,
                bmr=.75, ex_cost_Food=.02, metabo=1.0, eta_Human=1.0, timing_put_mine=30)
MODES = "legacy", "probabilistic"


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(newline="") as file:
        yield from csv.DictReader(file)


def write_csv(name, data):
    path = HERE / name
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    temp.replace(path)


def verify(folder, info, expected_files):
    assert info["status"] == "complete" and info["steps"] == 800, folder
    assert set(info["output_sha256"]) == expected_files, folder
    for name, hashed in info["output_sha256"].items():
        assert digest(folder / name) == hashed, folder / name


def load_baselines(conditions):
    old_manifest = read_json(ARCHIVE / "pilot_experiment_metadata.json")
    for name, hashed in old_manifest["sources_sha256"].items():
        assert digest(BASE / name) == hashed, name
    baselines = {}
    for condition, params in conditions.items():
        for seed in range(1, 21):
            folder = ARCHIVE / "replicates" / condition / "1.00" / f"{seed:02d}"
            info = read_json(folder / "run.json")
            verify(folder, info, {"forest.csv", "model.csv", "introduction.csv"})
            assert info["manifest"] == old_manifest["manifest"] and info["observed"] is True
            assert all(info[k] == seed for k in ("python_seed", "numpy_seed", "mesa_seed"))
            assert all(info["parameters"][k] == v for k, v in params.items())
            baselines[condition, seed] = (folder, info)
    return baselines


def configuration():
    conditions = {r["experiment"]: dict(SETTINGS, **{
        key: float(r[key]) for key in ("fuel_needs_pc", "cultivable_rate", "ex_cost_Coal")})
        for r in rows(ARCHIVE / "pilot_conditions.csv")}
    assert len(conditions) == 12
    return conditions


def run(args):
    conditions = configuration()
    baseline = load_baselines(conditions)
    runtime = dict(os=platform.platform(), hostname=platform.node(), python=sys.version,
                   libraries={k: importlib.metadata.version(k) for k in ("mesa","numpy","pandas","scipy","matplotlib")})
    sources = {p.relative_to(ROOT).as_posix(): digest(p)
               for p in sorted([*MODEL.glob("*.py"), HERE/"scripts"/"worker.py", HERE/"scripts"/"unit.py", Path(__file__)])}
    identity = dict(runtime=runtime, sources_sha256=sources, conditions=conditions, steps=800,
                    seeds=list(range(1,21)), regeneration_seed_rule="big-endian SHA-256 of ASCII forest-convertibility:v1:<seed>")
    manifest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    meta = HERE / "execution_metadata.json"
    if meta.exists():
        assert read_json(meta)["manifest"] == manifest, "実行端末・環境・コードが既存マニフェストと相違"
    else:
        meta.write_text(json.dumps(dict(identity, manifest=manifest, workers=args.workers,
            hardware_check=args.hardware, started=datetime.now().astimezone().isoformat()), indent=2))

    def execute(job):
        phase, condition, seed, mode, observed = job
        branch = "observed" if observed else "unobserved"
        target = HERE / phase / mode / condition / f"{seed:02d}" / branch
        params = dict(conditions[condition], forest_convertibility_on_regeneration=mode)
        old_params = baseline[condition,seed][1]["parameters"]
        if not target.exists():
            command = [sys.executable, "-B", str(HERE / "scripts" / "worker.py"), str(MODEL),
                       json.dumps(params), str(seed), str(target), "on" if observed else "off", manifest]
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.with_suffix(".log").open("w") as log:
                subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        info = read_json(target / "run.json")
        files = {"convertibility.csv","forest.csv","initial_land.csv","model.csv"} if observed else {"model.csv"}
        verify(target, info, files)
        assert info["manifest"] == manifest and info["observed"] == observed and info["overrides"] == params
        assert all(info["parameters"][k] == v for k,v in old_params.items())
        assert all(info[key] == seed for key in ("python_seed","numpy_seed","mesa_seed"))
        rate = params["cultivable_rate"]
        expected_seed = (int.from_bytes(hashlib.sha256(f"forest-convertibility:v1:{seed}".encode()).digest(),"big")
                         if mode=="probabilistic" and 0<rate<1 else None)
        assert info["regeneration_seed"] == expected_seed
        print("complete", *job, flush=True)
        return target, info

    def execute_all(jobs, workers):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return dict(zip(jobs, pool.map(execute, jobs)))

    unit = subprocess.run([sys.executable, "-B", str(HERE / "scripts" / "unit.py")], cwd=MODEL,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (HERE / "unit_validation.log").write_text(unit.stdout)
    unit.check_returncode()

    validation=[]
    def check(name, condition, seed, left, right, files):
        passed=all(digest(left / p) == digest(right / p) for p in files)
        validation.append(dict(test=name,experiment=condition,seed=seed,status="PASS" if passed else "FAIL",
                               files=" ".join(files), left=os.path.relpath(left,HERE),right=os.path.relpath(right,HERE)))
        write_csv("validation_results.csv", validation)
        if not passed:
            raise ValueError(validation[-1])

    representative=("food_02","food_06","food_09")
    jobs={("gates",c,s,"legacy",True) for c in (*representative,"food_03") for s in (1,2,3)}
    jobs.update(("gates",c,s,"probabilistic",True) for c in ("food_02","food_03","food_06","food_09") for s in (1,2,3))
    jobs.update(("gates",c,s,m,False) for c in ("food_06","food_09") for s in (1,2) for m in MODES)
    results=execute_all(sorted(jobs),args.workers)
    validation.append(dict(test="unit",experiment="",seed="",status="PASS",files="unit_validation.log",left="",right=""))
    def gate(c,s,m,observed=True):
        return results["gates",c,s,m,observed][0]
    for c in representative:
        for s in (1,2,3):
            check("legacy_v04",c,s,baseline[c,s][0],gate(c,s,"legacy"),("model.csv","forest.csv"))
    for c in ("food_02","food_03"):
        for s in (1,2,3):
            check("cr1_equivalence",c,s,gate(c,s,"legacy"),gate(c,s,"probabilistic"),
                  ("model.csv","forest.csv","convertibility.csv","initial_land.csv"))
    for c in ("food_06","food_09"):
        for s in (1,2):
            for m in MODES:
                check(f"observation_{m}",c,s,gate(c,s,m),gate(c,s,m,False),("model.csv",))
    for c,s in (("food_06",1),("food_09",2)):
        m="probabilistic"
        serial,_=execute(("serial_check",c,s,m,True))
        check("serial_repeat",c,s,gate(c,s,m),serial,("model.csv","forest.csv","convertibility.csv","initial_land.csv"))
    if args.gates_only:
        return
    jobs=[("replicates", c, s, "probabilistic", True)
          for c,params in conditions.items() if params["cultivable_rate"]<1 for s in range(1,21)]
    assert len(jobs)==200
    new=execute_all(jobs,args.workers)
    provenance=[]
    for c,params in conditions.items():
        for s in range(1,21):
            old,_=baseline[c,s]
            for m in MODES:
                if m=="legacy":
                    path,info=baseline[c,s]
                    source="reused_v04"
                elif params["cultivable_rate"]==1:
                    path,info=baseline[c,s]
                    source="cr1_equivalent_v04"
                else:
                    path,info=new["replicates",c,s,m,True]
                    source="new_v05"
                provenance.append(dict(experiment=c,seed=s,mode=m,source=source,
                    directory=os.path.relpath(path,HERE),manifest=info["manifest"],
                    model_sha256=info["output_sha256"]["model.csv"],regeneration_seed=info.get("regeneration_seed")))
    write_csv("replicate_provenance.csv", provenance)
    write_csv("reused_replicates.csv", [r for r in provenance if r["source"]=="reused_v04"])
    write_csv("equivalent_replicates.csv", [r for r in provenance if r["source"]=="cr1_equivalent_v04"])
    write_csv("effective_parameters.csv", [
        dict(experiment=r["experiment"],seed=r["seed"],mode=r["mode"],source=r["source"],
             python_seed=r["seed"],numpy_seed=r["seed"],mesa_seed=r["seed"],regeneration_seed=r["regeneration_seed"],
             **{k:v for k,v in baseline[r["experiment"],r["seed"]][1]["parameters"].items()})
        for r in provenance])


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,required=True)
    parser.add_argument("--hardware",required=True,help="端末、CPU、メモリ、作業負荷の確認結果")
    parser.add_argument("--gates-only",action="store_true")
    args=parser.parse_args()
    if not 1<=args.workers<=(os.cpu_count() or 1):
        parser.error("invalid worker count")
    with (HERE / ".run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)
