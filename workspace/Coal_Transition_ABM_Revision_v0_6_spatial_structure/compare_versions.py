"""Compare baseline and candidate worker trajectories with fixed seeds.

Usage: python compare_versions.py --baseline PATH_TO_V01 --seeds 1 2 3 --steps 200
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal


def run_case(folder, seed, steps, params, path):
    command = [sys.executable, str(folder / "run_worker.py"),
               "--parameters", json.dumps(params),
               "--jobs", json.dumps([{"seed": seed, "output": str(path)}]),
               "--steps", str(steps)]
    subprocess.run(command, cwd=folder, check=True)
    return pd.read_csv(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--parameters", default='{"cultivable_rate":1.0,"fuel_needs_pc":1.0,"ex_cost_Coal":0.01}')
    a = p.parse_args()
    baseline = a.baseline.expanduser().resolve()
    candidate = Path(__file__).resolve().parent
    if not (baseline / "run_worker.py").exists():
        p.error("--baseline must point to the v0.1 folder containing run_worker.py")
    if baseline == candidate:
        p.error("baseline and candidate must be different folders")
    params = json.loads(a.parameters)
    with tempfile.TemporaryDirectory(prefix="coal_abm_compare_") as d:
        for seed in a.seeds:
            baseline_df = run_case(baseline, seed, a.steps, params, Path(d)/f"base_{seed}.csv")
            candidate_df = run_case(candidate, seed, a.steps, params, Path(d)/f"fast_{seed}.csv")
            try:
                assert_frame_equal(baseline_df, candidate_df, check_exact=True)
            except AssertionError as e:
                print(f"MISMATCH seed={seed}: {e}")
                sys.exit(1)
            print(f"MATCH seed={seed}: all {len(candidate_df)} rows and {len(candidate_df.columns)} columns identical")
    print("PASS: all tested trajectories match exactly")


if __name__ == "__main__":
    main()
