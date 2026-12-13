"""Check the final allocation, production-node counts and local model comparison."""
import csv
import difflib
import io
import json
from pathlib import Path
import sys
import zipfile

from verify import ARCH, ROOT, digest

with zipfile.ZipFile(next(ARCH.glob("*validation*"))) as z, zipfile.ZipFile(next(ARCH.glob("*raw*"))) as raw:
    def table(name):
        return list(csv.DictReader(io.StringIO(z.read(name).decode())))

    primary = "plans/allocation_v2/master_allocation.csv"
    c3 = sorted(n for n in z.namelist() if n.startswith("plans/c3_v1/") and n.endswith("_expected_runs.csv"))
    master = table(primary)
    listed = [r for nm in c3 for r in table(nm)]
    assert len(c3) == 4 and len(master) == 7200 and len(listed) == 5216
    key = lambda row: (row["condition_id"], int(row["seed"]))
    assert {key(r) for r in master if r["batch_id"] == "C3_PENDING"} == {key(r) for r in listed}
    plan = {key(r): r for r in [*listed, *(r for r in master if r["batch_id"] != "C3_PENDING")]}
    actual = {}
    for name in raw.namelist():
        if name.endswith("/standard.csv"):
            _, batch, cid, run, _ = name.split("/")
            actual[cid, int(run[4:])] = batch
    assert actual == {k: row["batch_id"] for k, row in plan.items()}
    conditions = {r["condition_id"]: r for r in csv.DictReader((ROOT/"F7-005_D3-005_conditions_72.csv").open())}
    for (cid, _), row in plan.items():
        assert row["steps"] == "6400" and row["experiment_id"] == "D3-005"
        assert all(float(row[k]) == float(conditions[cid][k]) for k in ("pcf", "cr", "exc"))

    planned_counts = {}
    for batch in sorted(set(actual.values())):
        planned_counts[batch] = sum(b == batch for b in actual.values())
    model_diff = {}
    source_names = ("model.py", "agents.py", "params.py", "stats.py")
    for name in source_names:
        current = z.read("source/"+name)
        previous = (ROOT/"Coal_Transition_ABM_Revision_v0_2"/name).read_bytes()
        fixed = (ROOT/"Coal_Transition_ABM_Revision_v0_2_attribute_update_fix"/name).read_bytes()
        model_diff[name] = dict(d3_sha256=digest(current), local_v02_sha256=digest(previous),
                               local_fixed_sha256=digest(fixed), matches_fixed=current == fixed,
                               diff=list(difflib.unified_diff(previous.decode().splitlines(), current.decode().splitlines(),
                                                            fromfile="local v0.2", tofile="D3-005", lineterm="")))
    result = dict(result="PASS", planned_trajectories=len(plan), actual_trajectory_paths=len(actual),
                  plan_members={n:digest(z.read(n)) for n in [primary,*c3]},
                  planned_batch_counts=planned_counts, models=model_diff)
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2)+"\n")
