"""Verify the production result set and source/output hashes without simulation."""
import csv
import hashlib
import json
from pathlib import Path

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    meta=json.loads((OUT/"execution_metadata.json").read_text())
    assert meta["status"]=="complete" and meta["new_pilot_complete"]==meta["legacy_reused"]==120
    correction=OUT/"observation_correction.json"
    fix=json.loads(correction.read_text()) if correction.exists() else {}
    for name,digest in meta["sources_sha256"].items():
        if name==fix.get("file"):
            assert sha(ROOT/fix["archived_executed_source"])==digest==fix["executed_sha256"]
            assert sha(ROOT/name)==fix["final_sha256"]
        else:
            assert sha(ROOT/name)==digest, name
    runs=read(OUT/"replicate_provenance.csv")
    configs=read(OUT/"experiment_conditions.csv")
    expected={(r["condition"],r["mode"],seed) for r in configs for seed in range(1,21)}
    assert len(runs)==240 and {(r["condition"],r["mode"],int(r["seed"])) for r in runs}==expected
    reuse_rows=read(OUT/"reused_replicates.csv")
    reused={r["path"] for r in reuse_rows}
    baseline={(r["condition"],r["seed"]):ROOT/r["path"] for r in reuse_rows}
    for r in runs:
        path=ROOT/r["path"]
        manifest=json.loads((path/"run.json").read_text())
        assert all(manifest[k]==int(r["seed"]) for k in ("python_seed","numpy_seed","mesa_seed"))
        assert manifest["status"]=="complete" and manifest["steps"]==800 and manifest["observed"]
        assert r["manifest"]==manifest["manifest"]
        assert all(sha(path/f)==d==r[f] for f,d in manifest["output_sha256"].items())
        if r["mode"]=="legacy":
            assert r["path"] in reused
            continue
        assert manifest["manifest"]==meta["manifest"]
        assert manifest["parameters"]["coal_introduction_mode"]=="coal_only"
        reference=baseline[r["condition"],r["seed"]]
        original=json.loads((reference/"run.json").read_text())["parameters"]
        assert {k:v for k,v in manifest["parameters"].items() if k!="coal_introduction_mode"}==original
        for file in ("model.csv","forest.csv"):
            a,b=[(p/file).read_bytes().splitlines() for p in (path,reference)]
            length=32 if file=="model.csv" else 31
            assert a[:length]==b[:length], (path,file,"pre-event")
        steps=read(path/"t5_step.csv")
        forest=read(path/"forest.csv")
        events=read(path/"t5_event.csv")
        ring=[x for x in read(path/"t5_event_cells.csv") if x["center"]=="0"]
        assert [int(s["Step"]) for s in steps]==list(range(800))
        assert [event["phase"] for event in events]==["before","after_event","end_step"]
        assert all(x["removed_at_event"]==x["new_dolls"]==x["new_forced_coal"]==x["resident_preference_changes"]=="0"
                   and x["type_before"]==x["type_after"] and x["cultivable_before"]==x["cultivable_after"] for x in ring)
        for i,(step,f) in enumerate(zip(steps,forest,strict=True)):
            assert step["dolls"]=="0" and step["K"]==events[int(i>=30)]["K"]
            assert sum(int(step[k]) for k in ("farm","forest","waste","mine","desert"))==441
            assert abs(float(f["residual"]))<=float(f["tolerance"])
            assert abs(float(f["harvest"])-float(step["all_activity_wood"]))<=float(f["tolerance"])
            assert step["all_activity_coal"]==step["non_doll_activity_coal"]==f["activity_all_coal"]
            assert step["all_activity_wood"]==step["non_doll_activity_wood"]==f["activity_all_wood"]
    print("Verified 240 run identities and hashes; 96,000 new update records; all 120 pre-event series match; zero dolls and no forced ring changes.")


if __name__=="__main__":
    verify()
