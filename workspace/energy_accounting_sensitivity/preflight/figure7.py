"""Check a_1 coverage of the seven condition sets linked to integrated Figure 7."""
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
V02 = HERE.parents[1] / "Coal_Transition_ABM_Revision_v0_2"
KEYS = ("fuel_needs_pc", "cultivable_rate", "ex_cost_Coal")

def rows(text):
    return list(csv.DictReader(io.StringIO(text)))

def lookup(row):
    return tuple(float(row[k]) for k in KEYS)

def main():
    assert "a_1: float = 0.0" in (V02/"params.py").read_text()
    direct = ("main_grid_60.csv","figure7_adjacent_new_286.csv","figure7_transition_new_278.csv")
    archived = ("figure7_bench_64.csv","figure7_bench_128.csv","figure7_bench_256.csv","figure7_after_bench_280.csv")
    sources = {name:(V02/name).read_bytes() for name in direct}
    with ZipFile(V02/"OCTOPUS_results/OCTOPUS_experiment_records.zip") as archive:
        sources.update({name:archive.read(name) for name in archived})
    record = []
    unique = set()
    for name, content in sources.items():
        conditions = rows(content.decode("utf-8-sig"))
        assert all(row.get("a_1","") in ("","0","0.0") for row in conditions)
        unique.update(lookup(row) for row in conditions)
        record.append(dict(file=name, rows=len(conditions), a_1_override_nonzero=0,
                           sha256=hashlib.sha256(content).hexdigest()))
    integrated = {lookup(row) for row in rows((V02/"figure7_integrated_analysis_800/run_summary.csv").read_text())}
    assert len(unique) == 1000 and unique == integrated
    (HERE/"figure7_a1.json").write_text(json.dumps(record,indent=2)+"\n")
    print("1000 Figure 7 parameter combinations matched; no nonzero a_1 override in these tables.")

if __name__ == "__main__":
    main()
