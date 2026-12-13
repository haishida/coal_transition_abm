"""Pin the executed observer and correct the denominator in the reusable branch."""
import csv
from concurrent.futures import ThreadPoolExecutor
import difflib
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
NAME="introduction_observation.py"
MODEL=ROOT/"Coal_Transition_ABM_Revision_v0_5_coal_introduction"/NAME
OLD=OUT/"executed_introduction_observation.py"
RECORD=OUT/"observation_correction.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    meta=json.loads((OUT/"execution_metadata.json").read_text())
    expected=meta["sources_sha256"][str(MODEL.relative_to(ROOT))]
    assert meta["status"]=="complete"
    assert sha(MODEL)==expected and not any(p.exists() for p in (OLD,RECORD))
    original=MODEL.read_bytes()
    assert original.count(b"ratio(coal, wood)")==1
    corrected=original.replace(b"ratio(coal, wood)",b"ratio(coal, coal+wood)")
    OLD.write_bytes(original)
    MODEL.write_bytes(corrected)
    diff=diff_bytes(original,corrected)
    (OUT/"observation_correction.diff").write_text(diff)
    details=dict(
        file=str(MODEL.relative_to(ROOT)),executed_sha256=expected,final_sha256=sha(MODEL),
        archived_executed_source=str(OLD.relative_to(ROOT)),
        corrected_columns=["all_activity_share","non_doll_activity_share","non_doll_end_share"],
        raw_outputs="Preserved. Discard affected derived t5_step.csv share columns.",
        analysis="analyze.py recomputes all three ratios from acquired coal and wood.",
        production_reruns=0
    )
    assert sha(OLD)==expected
    assert MODEL.read_bytes().replace(b"ratio(coal, coal+wood)",b"ratio(coal, wood)")==OLD.read_bytes()
    RECORD.write_text(json.dumps(details,indent=2)+"\n")
    with ThreadPoolExecutor(2) as pool:
        details["post_correction_validation"]=list(pool.map(validate,("legacy","coal_only")))
    RECORD.write_text(json.dumps(details,indent=2)+"\n")


def validate(mode):
    reference=OUT/"preflight"/mode/"food_01/01"
    disabled=OUT/"preflight"/(mode+"_off")/"food_01/01"
    output=OUT/"preflight"/(mode+"_share_fix")/"food_01/01"
    params=json.loads((reference/"run.json").read_text())["parameters"]
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PYTHONHASHSEED="0",OMP_NUM_THREADS="1",
             OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
    subprocess.run([sys.executable,str(OUT/"worker.py"),json.dumps(params),"1","800",
                    str(output),"on","share-fix:"+sha(MODEL)],check=True,env=env)
    for filename in ("model.csv","forest.csv","introduction.csv","t5_event.csv","t5_event_cells.csv"):
        assert sha(output/filename)==sha(reference/filename)
    assert sha(output/"model.csv")==sha(disabled/"model.csv")
    affected={"all_activity_share","non_doll_activity_share","non_doll_end_share"}
    with (output/"t5_step.csv").open(newline="") as f,(reference/"t5_step.csv").open(newline="") as prior:
        for row,old in zip(csv.DictReader(f),csv.DictReader(prior),strict=True):
            assert all(row[k]==old[k] for k in row.keys()-affected)
            for column in affected:
                scope=column.removesuffix("_share")
                coal,wood=(float(row[f"{scope}_{fuel}"]) for fuel in ("coal","wood"))
                ratio=row[column]
                if coal+wood:
                    assert 0<=float(ratio)<=1 and math.isclose(float(ratio),coal/(coal+wood),rel_tol=1e-14)
                else:
                    assert ratio==""
    return dict(mode=mode,condition="food_01",seed=1,steps=800,status="PASS",
                output=str(output.relative_to(ROOT)),model_sha256=sha(output/"model.csv"))


def diff_bytes(a,b):
    return "".join(difflib.unified_diff(a.decode().splitlines(keepends=True),b.decode().splitlines(keepends=True),
                                        fromfile="executed/"+NAME,tofile="final/"+NAME))


if __name__=="__main__":
    main()
