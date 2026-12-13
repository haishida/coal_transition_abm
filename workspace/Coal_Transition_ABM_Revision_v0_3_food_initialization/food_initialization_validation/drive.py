"""Execute fixed validation and pilot matrices in isolated worker processes."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import importlib.metadata
import platform

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def execute(job):
    name, seed, params, version, output = job
    if version == "baseline":
        output.mkdir(parents=True)
        command = [sys.executable, "-B", str(ROOT / "baseline/run_worker.py"), "--parameters",
                   json.dumps(params), "--jobs", json.dumps([{"seed": seed, "output": str(output/"model.csv")}]),
                   "--steps", "800"]
    else:
        command = [sys.executable, "-B", str(HERE/"food_worker.py"), json.dumps(params),
                   str(seed), "800", str(output)]
        if version == "observed":
            command.append("--observe")
    start = time.monotonic()
    subprocess.run(command, check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return name, seed, version, output, time.monotonic()-start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["gates", "pilot"])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    with (HERE/"pilot_conditions.csv").open() as file:
        selected = list(csv.DictReader(file))
    jobs = []
    checks = []
    reused = []
    if args.stage == "pilot":
        required = [HERE / f"unit_{mode}.csv" for mode in ("v02", "false", "true")]
        required.append(HERE / "gates.json")
        assert all(path.is_file() for path in required)
        inputs = [*ROOT.glob("*.py"), *HERE.glob("*.py"), HERE/"pilot_conditions.csv",
                  ROOT/"figure7_source.csv", ROOT/"requirements.txt"]
        manifest = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in sorted(inputs)}
        pilot_started = time.monotonic()
    for row in selected:
        name = row["experiment"]
        params = {key: float(row[key]) for key in ("fuel_needs_pc", "cultivable_rate", "ex_cost_Coal")}
        params["mutant_rate"] = .05
        if args.stage == "gates" and name in {"food_02", "food_06", "food_09"}:
            for seed in range(1, 4):
                base = HERE/"gate_runs"/name/str(seed)
                for version in ("baseline", "candidate", "observed"):
                    overrides = params if version == "baseline" else dict(params, fix_initial_food_supply=False)
                    if not (base/version/"model.csv").exists():
                        jobs.append((name, seed, overrides, version, base/version))
                checks.append((name, seed, base))
        if args.stage == "pilot":
            assert (HERE/"gates.json").exists()
            for seed in range(1, 21):
                for fix in (False, True):
                    output = HERE/"pilot_runs"/name/f"{seed:02d}"/str(fix).lower()
                    control = HERE/"gate_runs"/name/str(seed)/"observed"
                    if not fix and control.is_dir():
                        info = json.loads((control/"run.json").read_text())
                        assert info["parameters"] == dict(params, fix_initial_food_supply=False)
                        assert info["python_seed"] == info["numpy_seed"] == info["mesa_seed"] == seed
                        shutil.copytree(control, output)
                        reused.append({"condition": name, "seed": seed,
                                       "gate_source": str(control.relative_to(HERE))})
                    else:
                        jobs.append((name, seed, dict(params, fix_initial_food_supply=fix), "observed", output))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, (name, seed, version, output, seconds) in enumerate(pool.map(execute, jobs), 1):
            print(f"{index}/{len(jobs)} {name} {seed} {version} {seconds:.2f}s {output.name}", flush=True)
    if args.stage == "pilot":
        assert all(hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == digest
                   for path, digest in manifest.items())
        records = sorted((HERE/"pilot_runs").glob("*/*/*/run.json"))
        assert len(records) == 480
        with (HERE/"pilot_experiment_metadata.json").open("x") as file:
            json.dump(dict(conditions=12, arms=[False,True], runs_per_arm=20, total=len(records),
                           seeds=list(range(1,21)), steps=800, mutant_rate=.05, workers=args.workers,
                           cpu_count=os.cpu_count(), python=platform.python_version(),
                           libraries={name:importlib.metadata.version(name) for name in ("mesa","numpy","pandas","scipy")},
                           platform=platform.platform(), code_and_input_sha256=manifest,
                           seed_fields=["python_seed","numpy_seed","mesa_seed"],
                           per_run_records="pilot_runs/<condition>/<seed>/<arm>/run.json",
                           reused_controls_from_this_validation=reused,
                           pilot_wall_seconds=time.monotonic()-pilot_started), file, indent=2)
    if checks:
        results = []
        for name, seed, base in checks:
            blobs = [(base / version / "model.csv").read_bytes() for version in ("baseline", "candidate", "observed")]
            assert blobs[0] == blobs[1] == blobs[2], (name, seed)
            assert len(blobs[0].splitlines()) == 802
            observed = json.loads((base/"observed/run.json").read_text())
            results.append(dict(condition=name, seed=seed, sha256=hashlib.sha256(blobs[0]).hexdigest(),
                                seconds=observed["seconds"], peak_rss_bytes=observed["peak_rss_bytes"]))
        with (HERE/"gates.json").open("x") as file:
            json.dump(results, file, indent=2)


if __name__ == "__main__":
    main()
