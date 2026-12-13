"""Resume T6 by validated, atomic repetition checkpoints."""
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
MODEL = ROOT / "Coal_Transition_ABM_Revision_v0_6_feedback_ablation"
T5 = ROOT / "coal_introduction_sensitivity"
AUDIT = ROOT / "feedback_ablation_audit"


def rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def settings():
    reference = {r["condition"]:r for r in rows(T5/"effective_parameters.csv") if r["mode"] == "coal_only"}
    for row in rows(AUDIT/"proposed_experiment_conditions.csv"):
        if row["design"] != "main":
            continue
        params = {}
        for key, value in reference[row["condition"]].items():
            if key in ("condition", "mode", "source", "coal_introduction_mode"):
                continue
            try:
                params[key] = json.loads(value)
            except ValueError:
                params[key] = {"True":True, "False":False}[value]
        params.update(coal_introduction_mode=row["mode"], farmland_cap_mode=row["cap"])
        for key in ("fuel_needs_pc", "cultivable_rate", "ex_cost_Coal", "bmr", "ex_cost_Food"):
            assert float(row[key]) == params[key]
        yield row["arm"], row["condition"], params


def provenance():
    import importlib.metadata as metadata
    files = sorted(MODEL.glob("*.py")) + [MODEL/"requirements.txt", HERE/"worker.py", HERE/"run.py"]
    return dict(sources={str(f.relative_to(ROOT)):sha(f) for f in files}, executable=sys.executable,
                python=sys.version, platform=platform.platform(), cpu=os.cpu_count(),
                versions={n:metadata.version(n) for n in ("mesa","numpy","pandas","scipy","matplotlib")})


def manifest():
    return hashlib.sha256(json.dumps(provenance(), sort_keys=True).encode()).hexdigest()


def verify_checkpoint(path, params, seed, observed, fingerprint, trace=False):
    meta = json.loads((path/"run.json").read_text())
    assert meta["manifest"] == fingerprint and meta["steps"] == 800 and meta["status"] == "complete", path
    assert meta["overrides"] == params and meta["observed"] == observed, path
    assert all(meta[k] == seed for k in ("seed","python_seed","numpy_seed","mesa_seed")), path
    assert ("pre_state.csv" in meta["output_sha256"]) == trace, path
    for file, expected in meta["output_sha256"].items():
        assert sha(path/file) == expected, path/file
    return meta


def run_job(job):
    path, params, seed, observed, fingerprint, trace = job
    if path.exists():
        verify_checkpoint(*job)
        return str(path.relative_to(HERE)), "reused checkpoint"
    path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ | dict(T6_TRACE=str(int(trace)), PYTHONDONTWRITEBYTECODE="1",
                            OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    cmd = [sys.executable, str(HERE/"worker.py"), json.dumps(params), str(seed), "800", str(path),
           "on" if observed else "off", fingerprint]
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if result.returncode:
        logfile = path.with_name(path.name + ".failure.log")
        with logfile.open("a") as output:
            output.write(result.stdout+result.stderr)
        raise RuntimeError(f"{path}: {result.stderr}")
    verify_checkpoint(*job)
    return str(path.relative_to(HERE)), "complete"


def execute(jobs, workers):
    with ThreadPoolExecutor(workers) as pool:
        for path, status in pool.map(run_job, jobs):
            print(path, status, flush=True)
            with (HERE/"execution.log").open("a") as log:
                log.write(f"{path},{status}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["gate","pilot","finish"])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    with (HERE/".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from validate import gate
        current = manifest()
        if args.stage == "gate":
            gate(args.workers, current)
        else:
            decision = json.loads((HERE/"gate_decision.json").read_text())
            if decision != {"status":"PASS", "manifest":current}:
                raise RuntimeError("Current mandatory gate has not passed")
            execute([(HERE/"replicates"/arm/condition/f"{seed:02}", params, seed, True, current, False)
                     for arm,condition,params in settings() if arm != "A" for seed in range(1,21)], args.workers)
            if args.stage == "finish":
                from analyze import finish
                finish(current)


if __name__ == "__main__":
    sys.modules["run"] = sys.modules[__name__]
    main()
