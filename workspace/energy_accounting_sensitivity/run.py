"""Prepare verified matrix and run isolated existing forest workers."""
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
from importlib.metadata import version
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "Coal_Transition_ABM_Revision_v0_4_forest_regeneration"
PILOT = ROOT / "forest_regeneration_validation"
WORKER = PILOT / "scripts/forest_worker.py"
OUTPUTS = ("model.csv", "forest.csv", "introduction.csv")
SEED_NAMES = ("seed", "python_seed", "numpy_seed", "mesa_seed")
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
WORKERS = 8

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_json(path):
    return json.loads(path.read_text())

def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def verify(path, configuration, seed, manifest, check_columns=False):
    meta = read_json(path / "run.json")
    assert meta["status"] == "complete" and meta["manifest"] == manifest, path
    assert meta["observed"] and meta["steps"] == 800, path
    assert all(meta[name] == seed for name in SEED_NAMES), path
    assert meta["parameters"] == configuration, path
    assert set(meta["output_sha256"]) == set(OUTPUTS), path
    for name in OUTPUTS:
        assert digest(path / name) == meta["output_sha256"][name], (path, name)
    if check_columns:
        for name, expected, required in (
            ("model.csv", [0, *range(800)], {"Population", "Coal_share", "Annual_coal_production"}),
            ("forest.csv", list(range(800)), {"wood_end_non_doll", "coal_end_non_doll", "farm", "forest",
             "waste", "population_with_doll", "activity_all_coal", "activity_all_wood",
             "activity_all_demand", "activity_all_satisfaction"}),
        ):
            with (path / name).open() as stream:
                reader = csv.DictReader(stream)
                assert required <= set(reader.fieldnames), path
                assert [int(row["Step"]) for row in reader] == expected, path
        with (path / "introduction.csv").open() as stream:
            rows = list(csv.DictReader(stream))
            assert len(rows) == 8 and all("pre_population" in row for row in rows), path
    return meta

def main(prepare_only):
    for name in THREAD_VARIABLES:
        os.environ[name] = "1"
    compat = read_json(HERE / "preflight/compatibility.json")
    assert len(compat) == 9 and all(all(row["equality"].values()) for row in compat)
    verified_parameters = read_json(HERE / "preflight/parameters.json")
    assert len(verified_parameters) == 9
    prior = read_json(PILOT / "pilot_experiment_metadata.json")
    for name, value in prior["sources_sha256"].items():
        assert digest(ROOT / name) == value, name
    core = ("agents.py", "model.py", "params.py", "stats.py", "forest_observation.py")
    hashes = {name: digest(ROOT / name) for name in core}
    hashes[str(WORKER.relative_to(ROOT))] = digest(WORKER)
    hashes["run.py"] = digest(Path(__file__))
    runtime = dict(python=platform.python_version(), platform=platform.platform(),
                   libraries={name: version(name) for name in ("mesa","numpy","pandas","scipy","matplotlib")})
    fingerprints = dict(sources_sha256=hashes, runtime=runtime)
    manifest = hashlib.sha256(json.dumps(fingerprints, sort_keys=True).encode()).hexdigest()
    with (PILOT / "pilot_conditions.csv").open() as stream:
        sites = list(csv.DictReader(stream))
    assert len(sites) == 12 and len({row["experiment"] for row in sites}) == 12
    jobs, reused, matrix, effective = [], [], [], []
    for row, level in itertools.product(sites, verified_parameters):
        params = level["parameters"]
        overrides = {key: params[key] for key in ("bmr", "ex_cost_Food", "metabo", "eta_Human",
                     "forest_recovery_rate", "fix_initial_food_supply", "mutant_rate", "timing_put_mine")}
        overrides.update({key: float(row[key]) for key in ("fuel_needs_pc","cultivable_rate","ex_cost_Coal")})
        config = dict(params, **overrides)
        config["a_0"] = config["ex_cost_Coal"]
        assert config["a_1"] == 0
        condition = row["experiment"]
        label = f"bmr{params['bmr']:.2f}_food{params['ex_cost_Food']:.2f}"
        baseline = (params["bmr"], params["ex_cost_Food"]) == (.75, .02)
        for seed in range(1, 21):
            if baseline:
                old = PILOT / "replicates" / condition / "1.00" / f"{seed:02}"
                old_meta = verify(old, config, seed, prior["manifest"], check_columns=True)
                reused.append(dict(condition=condition, level=label, seed=seed,
                                   path=str(old.relative_to(HERE.parent)), manifest=prior["manifest"],
                                   **{f"{name}_sha256": old_meta["output_sha256"][name] for name in OUTPUTS}))
            else:
                target = HERE / "replicates" / condition / label / f"{seed:02}"
                jobs.append((target, overrides, config, seed))
        matrix.append(dict(condition=condition, group=row["group"], level=label, Rf=round(1/params["ex_cost_Food"]),
                           beta=round(level["theoretical"], 12), baseline=baseline,
                           steps=800, seed_first=1, seed_last=20, **overrides))
        effective.append(dict(condition=condition, level=label, **config))
    assert (len(jobs), len(reused), len(matrix)) == (1920, 240, 108)
    write_csv(HERE / "experiment_conditions.csv", matrix)
    write_csv(HERE / "effective_parameters.csv", effective)
    write_csv(HERE / "reused_replicates.csv", reused)
    print("Verified 240 reference replicates and 108 effective settings, a_1=0 throughout", flush=True)
    if prepare_only:
        return

    # Resume only with identical manifest, effective parameters, seeds and output hashes.
    pending = []
    for job in jobs:
        target, _, config, seed = job
        if target.exists():
            verify(target, config, seed, manifest)
        else:
            pending.append(job)
    record = dict(**fingerprints, manifest=manifest, machine=platform.node(), cpu=os.cpu_count(),
                  memory_gb=48, workers=WORKERS, seeds=list(range(1,21)),
                  steps=800, started=datetime.now().astimezone().isoformat(),
                  output=str(HERE / "replicates"), reused=240,
                  preexisting_new=len(jobs)-len(pending), pending=len(pending))
    (HERE / "execution_metadata.json").write_text(json.dumps(record, indent=2) + "\n")

    def execute(job):
        target, overrides, config, seed = job
        subprocess.run([sys.executable, "-B", str(WORKER), json.dumps(overrides), str(seed),
                        "800", str(target), "on", manifest], check=True)
        return verify(target, config, seed, manifest)

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(execute, job): job[0] for job in pending}
        try:
            for i, future in enumerate(as_completed(futures), 1):
                future.result()
                if i == 1 or i % 20 == 0 or i == len(pending):
                    print(f"complete {i}/{len(pending)} {futures[future]}", flush=True)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    for name in core:
        assert digest(ROOT / name) == hashes[name]
    record.update(status="complete", ended=datetime.now().astimezone().isoformat(), new_total=len(jobs))
    (HERE / "execution_metadata.json").write_text(json.dumps(record, indent=2) + "\n")

if __name__ == "__main__":
    with (HERE / ".execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main("--prepare" in sys.argv)
