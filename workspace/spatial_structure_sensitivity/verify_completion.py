"""Confirm coverage of all approved baseline and pilot replicates."""
import csv
import json

from run import CONDITIONS, GROUPS, HERE, ROOT, load, sha

with (HERE/"replicate_manifest.csv").open() as stream:
    rows=list(csv.DictReader(stream))
expected={(g,c,str(seed)) for g in GROUPS for c in CONDITIONS for seed in range(1,21)}
found={(r["group"],r["condition"],r["seed"]) for r in rows if r["status"]=="complete"}
if found != expected or len(rows) != len(expected):
    raise SystemExit(f"Completed {len(found)}/{len(expected)}; missing {len(expected-found)}")


for row in rows:
    path=ROOT/row["path"]
    record=load(path/"run.json")
    assert record["status"]=="complete" and record["seed"]==int(row["seed"])
    expected=json.loads(row["hashes"])
    assert expected==record.get("output_sha256",record.get("hashes"))
    for relative,checksum in expected.items():
        if sha(path/relative)!=checksum:
            raise SystemExit(f"SHA-256 mismatch: {path/relative}")
print(f"PASS: all {len(rows)} replicate records and raw outputs")
