import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "Coal_Transition_ABM_Revision_v0_4_forest_regeneration"
PILOT = SOURCE / "forest_regeneration_validation"
WORKER = PILOT / "scripts" / "forest_worker.py"
FILES = ("model.csv", "forest.csv", "introduction.csv")

def run(task):
    condition, seed = task
    old = PILOT / "replicates" / condition / "1.00" / f"{seed:02}"
    meta = json.loads((old / "run.json").read_text())
    settings = dict(meta["overrides"], bmr=.75, ex_cost_Food=.02, metabo=1.,
                    eta_Human=1., timing_put_mine=30)
    dest = HERE / "compatibility" / condition / f"{seed:02}"
    if not dest.exists():
        subprocess.run([sys.executable, "-B", str(WORKER), json.dumps(settings), str(seed),
                        "800", str(dest), "on", "energy-preflight"], check=True)
    eq = {name: hashlib.sha256((dest / name).read_bytes()).hexdigest() ==
          meta["output_sha256"][name] for name in FILES}
    return dict(condition=condition, seed=seed, equality=eq)

if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run, [(condition, seed)
                       for condition in ("food_02", "food_06", "food_09")
                       for seed in (1, 2, 3)]))
    (HERE / "compatibility.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results), flush=True)
