"""Compare the complete rho=1 arm with the stored v0.3 True arm."""
import csv
import hashlib
import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parents[1]
older = Path(sys.argv[1]).resolve()
older_meta = json.loads((older / "pilot_experiment_metadata.json").read_text())
newer_meta = json.loads((here / "pilot_experiment_metadata.json").read_text())
assert older_meta["python"] == newer_meta["runtime"]["python"]
assert all(newer_meta["runtime"]["libraries"][key] == value
           for key, value in older_meta["libraries"].items())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


for name in ("agents.py", "params.py", "model.py", "stats.py"):
    assert older_meta["code_and_input_sha256"][name] == sha(here.parent / "baseline_v03" / name)

rows = []
for marker in sorted((here / "replicates").glob("*/1.00/*/run.json")):
    condition, _, seed = marker.parts[-4:-1]
    previous = older / "pilot_runs" / condition / seed / "true"
    old_run = json.loads((previous / "run.json").read_text())
    new_run = json.loads(marker.read_text())
    for key in ("python_seed", "numpy_seed", "mesa_seed", "steps"):
        assert old_run[key] == new_run[key]
    assert all(new_run["overrides"][key] == val for key, val in old_run["parameters"].items())
    a = sha(previous / "model.csv")
    b = sha(marker.parent / "model.csv")
    rows.append(dict(condition=condition, seed=seed, v03_hash=a, v04_hash=b, byte_equal=a == b))
assert len(rows) == 240 and all(row["byte_equal"] for row in rows)
with (here / "v03_archive_compatibility.csv").open("x", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print("240/240 v0.3 True archive trajectories identical to v0.4 rho 1.0 True")
