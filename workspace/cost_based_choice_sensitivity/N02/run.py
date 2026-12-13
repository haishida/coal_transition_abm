"""Verify source and archives, gate observation, then run the approved cases."""
import csv
import fcntl
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from importlib.metadata import version

from worker import HERE, REFERENCE, ROOT, SOURCE, sha

N01 = HERE.parent / "N01"
GATE = ("food_01", "food_06", "food_12")
CONDITIONS = ("food_01", "food_03", "food_06", "food_07", "food_09", "food_12")


def preflight():
    n01 = json.loads((N01 / "environment.json").read_text())
    actual = {str(p.relative_to(ROOT)): sha(p) for p in SOURCE.glob("*.py")}
    expected = {k: v for k, v in n01["sha256"].items() if k.startswith(SOURCE.name + "/")}
    assert actual == expected
    packages = {p: version(p) for p in n01["packages"]}
    assert packages == n01["packages"] and sys.version == n01["python"]
    existing = HERE.parent / "replicate_manifest.csv"
    rows = {(r["condition"], int(r["seed"])): r for r in csv.DictReader(existing.open()) if r["group"] == "A"}
    checks = {}
    for condition in CONDITIONS:
        for seed in range(1, 21):
            ref = REFERENCE / condition / f"{seed:02d}"
            run = json.loads((ref / "run.json").read_text())
            assert run["status"] == "complete" and run["steps"] == 800
            assert all(run[k] == seed for k in ("seed", "python_seed", "numpy_seed", "mesa_seed"))
            assert sha(ref / "model.csv") == rows[condition, seed]["model_csv_sha256"]
            assert all(sha(ref / n) == h for n, h in run["output_sha256"].items())
            params = run["parameters"]
            assert (params["width"], params["height"], params["neighbor_radius"], params["timing_put_mine"]) == (21,21,10,30)
            assert params["coal_introduction_mode"] == "coal_only" and params["a_1"] == 0
            assert params["init_stock_Coal"] == 10**17
            checks[f"{condition}/{seed:02d}"] = sha(ref / "run.json")
    execution = dict(python=sys.version, executable=sys.executable, host=socket.gethostname(),
                     platform=platform.platform(), packages=packages, model_sources_sha256=actual,
                     worker_sha256=sha(HERE / "worker.py"), reference_metadata_sha256=checks,
                     conditions_sha256=sha(HERE / "experiment_conditions.csv"))
    signature = hashlib.sha256(json.dumps(execution, sort_keys=True).encode()).hexdigest()
    (HERE / "execution_environment.json").write_text(json.dumps(execution | {"signature": signature}, indent=2)+"\n")
    return signature


def run_one(job, signature):
    condition, seed = job
    output = HERE / "replicates" / condition / f"{seed:02d}"
    if output.exists():
        try:
            m = json.loads((output / "run.json").read_text())
            valid = (m["signature"] == signature and m["status"] == "complete" and m["condition"] == condition
                     and m["seed"] == seed and m["steps"] == 800
                     and set(m["output_sha256"]) == {"model.csv","forest.csv","t5_step.csv","t5_event.csv","diagnostics.csv"}
                     and all(sha(output / n) == h for n, h in m["output_sha256"].items()))
        except (OSError, KeyError, ValueError):
            valid = False
        if valid:
            print(condition, seed, "reused", flush=True)
            return output
        if (output / "run.json").exists() and 'm' in locals() and m.get("signature") != signature:
            raise RuntimeError(f"Completed output has a different execution signature: {output}")
        quarantine = HERE / "quarantine"
        quarantine.mkdir(exist_ok=True)
        output.rename(quarantine / f"{condition}-{seed:02d}-{time.time_ns()}")
    logs = HERE / "worker_logs"
    logs.mkdir(exist_ok=True)
    with (logs / f"{condition}-{seed:02d}.log").open("a") as log:
        subprocess.run([sys.executable, str(HERE / "worker.py"), condition, str(seed), signature],
                       check=True, stdout=log, stderr=subprocess.STDOUT)
    print(condition, seed, "complete", flush=True)
    return output


def dispatch(jobs, signature, workers):
    queued = iter(jobs)
    outputs = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        inflight = {pool.submit(run_one, job, signature) for job in (next(queued, None) for _ in range(workers)) if job}
        while inflight:
            ready, inflight = wait(inflight, return_when=FIRST_COMPLETED)
            outputs.extend(f.result() for f in ready)
            for _ in ready:
                job = next(queued, None)
                if job:
                    inflight.add(pool.submit(run_one, job, signature))
    return outputs


def main():
    workers = min(8, max(1, int(os.getenv("T2_WORKERS", "6"))))
    signature = preflight()
    print("v0.6.1 SHA-256 and 120 A references checked", "workers", workers, flush=True)
    gates = [(c, 1) for c in GATE]
    for path in dispatch(gates, signature, workers):
        assert sha(path / "model.csv") == sha(N01 / "runs" / path.parent.name / "B_off" / "model.csv")
        assert sha(path / "t5_event.csv") == sha(N01 / "runs" / path.parent.name / "B_on" / "t5_event.csv")
    print("Production observer: 3/3 standard outputs reproduce N01 OFF; event CSVs match N01 ON", flush=True)
    import pandas as pd
    for c, s in gates:
        now = pd.read_csv(HERE / "replicates" / c / f"{s:02d}" / "diagnostics.csv").query("Step >= 30")
        prior = pd.read_csv(N01 / "runs" / c / "B_on" / "diagnostics.csv")
        for a,b in (("cost_calls","cost_activations"),("with_candidates","with_candidates"),
                    ("mixed_tie","mixed_fuel_tie"),("coal_transactions","coal_transactions")):
            assert now[a].tolist() == prior[b].tolist(), (c,a)
    print("Production diagnostics: exact stepwise counts reproduce N01", flush=True)
    jobs = [(c, s) for s in range(1, 21) for c in CONDITIONS if (c,s) not in gates]
    dispatch(jobs, signature, workers)
    print("120/120 production B cases completed and verified", flush=True)


if __name__ == "__main__":
    with (HERE / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
