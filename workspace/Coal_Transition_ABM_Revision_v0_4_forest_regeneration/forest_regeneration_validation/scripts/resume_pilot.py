"""Resume the approved 1,200-repetition matrix using the original execution manifest."""
import argparse
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
CONDITIONS = HERE/"pilot_conditions.csv"
RATES = (1.0,.90,.75,.50,.25)
COMPARE = {"food_02","food_06","food_09"}
THREADS = ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(path, params, seed, observed, manifest):
    info = json.loads((path/"run.json").read_text())
    if (info["status"]!="complete" or info["overrides"]!=params or info["steps"]!=800
            or info["manifest"]!=manifest or info["observed"]!=observed
            or any(info[key]!=seed for key in ("seed","python_seed","numpy_seed","mesa_seed"))):
        raise ValueError(f"Checkpoint metadata differs: {path}")
    expected = {"model.csv","forest.csv","introduction.csv"} if observed else {"model.csv"}
    assert set(info["output_sha256"]) == expected
    assert all(sha(path/file)==digest for file,digest in info["output_sha256"].items())
    return info


def execute(job):
    path, params, seed, mode, manifest = job
    baseline = mode in {"v02","v03"}
    observed = mode=="on"
    if path.exists():
        if baseline:
            info=json.loads((path/"baseline.json").read_text())
            assert info==dict(manifest=manifest,params=params,seed=seed,sha256=sha(path/"model.csv"))
        else:
            validate(path,params,seed,observed,manifest)
        return
    if baseline:
        path.mkdir(parents=True)
        worker=ROOT/f"baseline_{mode}/run_worker.py"
        command=[sys.executable,"-B",str(worker),"--parameters",json.dumps(params),
                 "--jobs",json.dumps([dict(seed=seed,output=str(path/"model.csv"))]),"--steps","800"]
    else:
        command=[sys.executable,"-B",str(HERE/"scripts/forest_worker.py"),json.dumps(params),
                 str(seed),"800",str(path),mode,manifest]
    subprocess.run(command,check=True,cwd=ROOT,stdout=subprocess.DEVNULL)
    if baseline:
        (path/"baseline.json").write_text(json.dumps(dict(manifest=manifest,params=params,seed=seed,
                                                         sha256=sha(path/"model.csv"))))
    else:
        validate(path,params,seed,observed,manifest)


def run(stage, workers):
    files = [*ROOT.glob("*.py"),*ROOT.glob("baseline_*/*.py"),HERE/"scripts/forest_worker.py",
             HERE/"scripts/drive.py",CONDITIONS,ROOT/"requirements.txt"]
    sources={str(p.relative_to(ROOT)):sha(p) for p in sorted(files)}
    runtime=dict(python=platform.python_version(),platform=platform.platform(),
                 libraries={name:importlib.metadata.version(name) for name in ("mesa","numpy","pandas","scipy","matplotlib")})
    manifest=hashlib.sha256(json.dumps([sources,runtime],sort_keys=True).encode()).hexdigest()
    stamp=datetime.now(timezone.utc).isoformat()
    start=time.monotonic()
    with CONDITIONS.open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==12
    jobs,checks,reused=[],[],[]
    prior_complete=0
    for row in rows:
        name=row["experiment"]
        base={k:float(row[k]) for k in ("fuel_needs_pc","cultivable_rate","ex_cost_Coal")}
        base["mutant_rate"]=.05
        if stage=="gates":
            if name not in COMPARE:
                continue
            for seed in (1,2,3):
                place=HERE/"gates"/name/str(seed)
                for rho in (1.,.50,.25):
                    p=dict(base,forest_recovery_rate=rho,fix_initial_food_supply=True)
                    on,off=(place/f"{rho:.2f}"/mode for mode in ("on","off"))
                    jobs.extend([(on,p,seed,"on",manifest),(off,p,seed,"off",manifest)])
                    checks.append((name,seed,rho,"observation",on,off))
                p=dict(base,forest_recovery_rate=1.,fix_initial_food_supply=False)
                false=place/"false"
                jobs.extend([(false,p,seed,"off",manifest),(place/"v02",base,seed,"v02",manifest),
                             (place/"v03",dict(base,fix_initial_food_supply=True),seed,"v03",manifest)])
                checks.extend([(name,seed,1.,"v02",false,place/"v02"),
                               (name,seed,1.,"v03",place/"1.00"/"off",place/"v03")])
        else:
            assert json.loads((HERE/"gate_results.json").read_text())["manifest"]==manifest
            assert (HERE/"unit_results.json").exists()
            for rho in RATES:
                for seed in range(1,21):
                    p=dict(base,forest_recovery_rate=rho,fix_initial_food_supply=True)
                    dest=HERE/"replicates"/name/f"{rho:.2f}"/f"{seed:02d}"
                    gate=HERE/"gates"/name/str(seed)/f"{rho:.2f}"/"on"
                    if not dest.exists() and gate.exists() and name in COMPARE:
                        validate(gate,p,seed,True,manifest)
                        dest.parent.mkdir(parents=True,exist_ok=True)
                        shutil.copytree(gate,dest)
                    if dest.exists():
                        prior_complete += 1
                        if gate.exists() and sha(gate/"run.json")==sha(dest/"run.json"):
                            reused.append(str(dest.relative_to(HERE)))
                    jobs.append((dest,p,seed,"on",manifest))
    if stage != "pilot" or len(jobs)!=1200 or len({j[0] for j in jobs})!=1200:
        raise ValueError("Expected the approved 12 × 5 × 20 pilot matrix")
    print(f"Verified matrix: {len(jobs)} checkpoints, {prior_complete} ready before resume",flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,_ in enumerate(pool.map(execute,jobs),1):
            print(f"{stage} {i}/{len(jobs)}",flush=True)
    assert sources=={name:sha(ROOT/name) for name in sources}
    meta=dict(manifest=manifest, sources_sha256=sources, runtime=runtime, cpu_count=os.cpu_count(),
              parallel=workers, started_utc=stamp, ended_utc=datetime.now(timezone.utc).isoformat(),
              elapsed_seconds=time.monotonic()-start, steps=800)
    if stage=="gates":
        outcomes=[]
        for name,seed,rho,test,a,b in checks:
            assert sha(a/"model.csv")==sha(b/"model.csv"),(name,seed,rho,test,a,b)
            assert len((a/"model.csv").read_bytes().splitlines())==802
            outcomes.append(dict(condition=name,seed=seed,rho=rho,test=test,
                                 sha256=sha(a/"model.csv"),first=str(a.relative_to(HERE)),
                                 second=str(b.relative_to(HERE))))
        serial = HERE/"parallel_check"
        first=HERE/"gates"/"food_06"/"1"/"0.50"/"on"
        actual=json.loads((first/"run.json").read_text())["overrides"]
        execute((serial,actual,1,"on",manifest))
        assert all(sha(serial/f)==sha(first/f) for f in ("model.csv","forest.csv","introduction.csv"))
        meta.update(checks=outcomes,serial_parallel_equal=True)
        target=HERE/"gate_results.json"
    else:
        assert len(jobs)==1200 and len(list((HERE/"replicates").glob("*/*/*/run.json")))==1200
        meta.update(total=1200, prior_complete=prior_complete, resumed_new=len(jobs)-prior_complete,
                    resume_driver_sha256=sha(Path(__file__)), rates=RATES,seeds=list(range(1,21)),fix_initial_food_supply=True,
                    mutant_rate=.05, legacy_initial_step_zero=True, observed=True,
                    reference_window=[600,799], reused_new_v04_gate_runs=reused,status="complete")
        target=HERE/"pilot_experiment_metadata.json"
    tmp=target.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta,indent=2))
    os.replace(tmp,target)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["gates","pilot"])
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    for name in THREADS:
        os.environ[name]="1"
    with (HERE/".experiment.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a.stage,a.workers)
