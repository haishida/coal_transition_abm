"""T2 preflight and resumable pilot. Run with Python and the pinned Mesa version."""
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
from datetime import datetime, timezone
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
V04 = ROOT / "Coal_Transition_ABM_Revision_v0_4_forest_regeneration"
V05 = ROOT / "Coal_Transition_ABM_Revision_v0_5_fuel_preference"
BASE = V04 / "forest_regeneration_validation"
NEW_WORKER = OUT / "worker.py"
OLD_WORKER = BASE / "scripts/forest_worker.py"
SELECTED = ("food_03", "food_06", "food_09")
GATES = SELECTED
STEPS = 800
WORKERS = 2
GROUPS = {"A": (.05, "wood_first"), "B": (0, "wood_first"),
          "C": (.05, "coal_first"), "D": (0, "coal_first")}

def group_params(config, group):
    rate, order = GROUPS[group]
    return dict(config, mutant_rate=rate, fuel_collection_order=order)


def read(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def load_conditions():
    original = json.loads((BASE / "pilot_experiment_metadata.json").read_text())
    for file in ("agents.py", "model.py", "params.py", "stats.py", "forest_observation.py",
                 "forest_regeneration_validation/scripts/forest_worker.py",
                 "forest_regeneration_validation/pilot_conditions.csv"):
        assert sha(V04 / file) == original["sources_sha256"][file], file
    reuse, configs, effective = [], {}, []
    for row in read(BASE / "pilot_conditions.csv"):
        condition = row["experiment"]
        if condition not in SELECTED:
            continue
        values = {k: float(row[k]) for k in ("fuel_needs_pc","cultivable_rate","ex_cost_Coal")}
        for seed in range(1, 21):
            path = BASE / "replicates" / condition / "1.00" / f"{seed:02d}"
            meta = json.loads((path/"run.json").read_text())
            expected = dict(values, forest_recovery_rate=1., fix_initial_food_supply=True,
                            mutant_rate=.05, bmr=.75, ex_cost_Food=.02, metabo=1., eta_Human=1.,
                            timing_put_mine=30, exist_mine=True, mine_position=[10,10], width=21, height=21)
            assert all(meta["parameters"][k] == v for k,v in expected.items()), path
            assert meta["manifest"] == original["manifest"] and meta["observed"] and meta["status"]=="complete"
            assert meta["steps"] == STEPS and all(meta[k] == seed for k in ("seed","python_seed","numpy_seed","mesa_seed"))
            assert all(sha(path/name)==h for name,h in meta["output_sha256"].items())
            assert set(meta["output_sha256"]) == {"model.csv","forest.csv","introduction.csv"}
            if condition in configs:
                assert configs[condition]==meta["parameters"]
            configs[condition] = meta["parameters"]
            reuse.append(dict(condition=condition, group="A", seed=seed,
                              path=str(path.relative_to(ROOT)), manifest=meta["manifest"], **meta["output_sha256"]))
        for group in ("A", "B", "C"):
            effective.append(dict(condition=condition, group=group, source="reused_v04" if group=="A" else "new_v05",
                                  **group_params(configs[condition],group), introduction="legacy"))
    assert set(configs)==set(SELECTED) and len(reuse)==60
    write(OUT/"effective_parameters.csv",effective)
    write(OUT/"reused_replicates.csv",reuse)
    write(OUT/"experiment_conditions.csv",[
        dict(condition=r["condition"],group=r["group"],source=r["source"],fuel_needs_pc=r["fuel_needs_pc"],
             cultivable_rate=r["cultivable_rate"],ex_cost_Coal=r["ex_cost_Coal"],rho=1,fix_initial_food_supply=True,
             mutant_rate=r["mutant_rate"],fuel_collection_order=r["fuel_collection_order"],bmr=.75,ex_cost_Food=.02,metabo=1.,eta_Human=1.,width=21,height=21,mine_x=10,mine_y=10,
             introduction_step=30,steps=STEPS,evaluation_start=600,evaluation_end=799,seed_start=1,seed_end=20,n=20)
        for r in effective])
    return configs, reuse


def provenance():
    files = sorted(V05.glob("*.py"))+[NEW_WORKER, Path(__file__), OUT/"validate.py", OUT/"test_procurement.py", V05/"requirements.txt"]
    hashes = {str(p.relative_to(ROOT)):sha(p) for p in files}
    manifest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return manifest, hashes


def execute(configs, manifest, job):
    label, condition, seed, observed, path = job
    old = label=="v04"
    params = dict(configs[condition])
    if not old:
        params = group_params(params, label.split("_")[0])
    if path.exists():
        record=json.loads((path/"run.json").read_text())
        assert record["manifest"]==manifest and record["parameters"]==params and record["seed"]==seed
        assert record["observed"]==observed and record["steps"]==STEPS and record["status"]=="complete"
        expected_files = {"model.csv"}
        if observed:
            expected_files |= {"forest.csv", "introduction.csv"}
            if not old:
                expected_files |= {"preference.csv"}
        assert set(record["output_sha256"])==expected_files
        assert all(sha(path/f)==h for f,h in record["output_sha256"].items())
        print(f"verified {label} {condition} {seed:02d}", flush=True)
        return
    worker = OLD_WORKER if old else NEW_WORKER
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    subprocess.run([sys.executable,str(worker),json.dumps(params),str(seed),str(STEPS),
                    str(path),"on" if observed else "off",manifest],check=True,env=env)
    print(f"complete {label} {condition} {seed:02d}",flush=True)


def job(label,condition,seed,observed,phase):
    return label,condition,seed,observed,OUT/phase/label/condition/f"{seed:02d}"


def run():
    from validate import validate
    if importlib.metadata.version("mesa") != "3.2.0":
        raise RuntimeError("Mesa 3.2.0 is required")
    configs,reuse=load_conditions()
    manifest,hashes=provenance()
    meta = dict(manifest=manifest, sources_sha256=hashes, python=sys.version, executable=sys.executable,
                os=platform.platform(), hardware="MacBook Pro Mac16,8 / Apple M4 Pro / 14 cores / 48 GB",
                reported_cpu_count=os.cpu_count(), parallel_workflows="Process list unavailable in sandbox",
                versions={p:importlib.metadata.version(p) for p in ("mesa","numpy","pandas","scipy","matplotlib")},
                workers=WORKERS, started_utc=now(), steps=STEPS)
    (OUT/"execution_metadata.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(meta,ensure_ascii=False),flush=True)
    from validate import unit
    unit()
    tasks=[job(label,c,s,True,"preflight") for label in ("v04","A","B","C","D")
           for c in GATES for s in (1,2,3)]
    tasks.extend(job(label,c,s,False,"preflight") for label in ("A_off","C_off")
                 for c,s in zip(GATES,(1,2,3)))
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(lambda task:execute(configs,manifest,task),tasks))
    serial_tasks = [job(label,"food_06",1,True,"preflight") for label in ("A_serial","C_serial")]
    for task in serial_tasks:
        execute(configs,manifest,task)
    validate(configs, reuse)
    meta["preflight_completed_utc"]=now()
    print("GATES PASS",flush=True)
    meta["pilot_started_utc"]=now()
    pilot=[job(group,c,s,True,"replicates") for group in ("B","C") for c in SELECTED for s in range(1,21)]
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(lambda task:execute(configs,manifest,task),pilot))
    combined=reuse.copy()
    for label,c,s,_,path in pilot:
        rec=json.loads((path/"run.json").read_text())
        combined.append(dict(condition=c,group=label,seed=s,path=str(path.relative_to(ROOT)),manifest=manifest,
                             **rec["output_sha256"]))
    keys = sorted(set().union(*(r.keys() for r in combined)) - {"condition","group","seed","path","manifest"})
    write(OUT/"replicate_provenance.csv",[
        {**{k:r[k] for k in ("condition","group","seed","path","manifest")}, **{k:r.get(k,"") for k in keys}}
        for r in combined])
    meta.update(pilot_completed_utc=now(), validation_replicates=len(tasks)+len(serial_tasks),
                new_pilot_complete=len(pilot), legacy_reused=len(reuse), status="complete")
    (OUT/"execution_metadata.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2)+"\n")
    print("PILOT COMPLETE",flush=True)


if __name__=="__main__":
    with (OUT/".run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
