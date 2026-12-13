"""Mandatory pre-pilot gates and archived evidence."""
import csv
import json
import os
import subprocess
import sys
import traceback

from run import AUDIT, HERE, MODEL, ROOT, T5, execute, provenance, rows, settings, sha, verify_checkpoint


def save(name, records):
    with (HERE/name).open("w",newline="") as handle:
        writer = csv.DictWriter(handle,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def reuse():
    effective = {(arm,cond):p for arm,cond,p in settings()}
    base = json.loads((HERE/"base_sources_sha256.json").read_text())
    assert all(sha(ROOT/name)==value for name,value in base.items())
    execution = json.loads((T5/"execution_metadata.json").read_text())
    correction = json.loads((T5/"observation_correction.json").read_text())
    for name in ("agents.py","model.py","params.py","stats.py","forest_observation.py"):
        path = next(p for p in base if p.endswith("/"+name))
        assert base[path] == execution["sources_sha256"][path]
    assert sha(ROOT/correction["file"]) == correction["final_sha256"]
    assert sha(ROOT/correction["archived_executed_source"]) == correction["executed_sha256"]
    index = {}
    for record in rows(AUDIT/"existing_results_reuse_inventory.csv"):
        if record["mode"] != "coal_only":
            continue
        cond, seed = record["condition"], int(record["seed"])
        path = ROOT/record["path"]
        meta = json.loads((path/"run.json").read_text())
        assert meta["status"] == "complete" and meta["steps"] == 800
        assert meta["manifest"] == record["manifest"] == execution["manifest"]
        assert all(meta[key] == seed for key in ("seed","python_seed","numpy_seed","mesa_seed"))
        params = dict(effective["A",cond])
        del params["farmland_cap_mode"]
        assert meta["parameters"] == params
        for file,digest in meta["output_sha256"].items():
            assert sha(path/file)==digest,(path,file)
        assert meta["output_sha256"]["model.csv"] == record["model_sha256"]
        assert meta["output_sha256"]["forest.csv"] == record["forest_sha256"]
        assert (cond,seed) not in index
        index[cond,seed] = path
    assert set(index) == {(cond,seed) for key,cond in effective if key=="A" for seed in range(1,21)}
    return index


def same(first, second, filename):
    assert sha(first/filename)==sha(second/filename), (first, second, filename)


def compare_common(first, second):
    for file in ("model.csv","forest.csv","introduction.csv","t5_event.csv","t5_event_cells.csv"):
        same(first,second,file)
    a,b = rows(first/"t5_step.csv"),rows(second/"t5_step.csv")
    assert len(a) == len(b) == 800
    for x,y in zip(a,b):
        for k in x:
            if k.endswith("_share"):
                prefix = k.removesuffix("_share")
                coal,wood = float(x[prefix+"_coal"]),float(x[prefix+"_wood"])
                expected = coal/(coal+wood) if coal+wood else None
                assert (float(y[k]) if y[k] else None)==expected,(first,k,x["Step"])
            else:
                assert x[k]==y[k],(first,k,x["Step"],x[k],y[k])


def gate(workers, fingerprint):
    inventory, ledger, balances = [], [], []
    def record(test, detail):
        inventory.append(dict(test=test,status="PASS",detail=detail))
        save("validation_inventory.csv",inventory)

    try:
        process = subprocess.run([sys.executable,str(HERE/"unit_checks.py")],capture_output=True,text=True,
                                 env=os.environ|{"PYTHONDONTWRITEBYTECODE":"1"})
        assert process.returncode == 0,process.stderr
        record("Controlled beta cases and invalid parameters",process.stdout.strip())
        baseline = reuse()
        record("Existing A provenance", "120/120 configuration, manifest, Python/NumPy/Mesa seed, hashes")
        effective = {(arm,cond):p for arm,cond,p in settings()}
        reps = ["food_03","food_06","food_09"]
        def job(kind, arm, cond, seed, observed=True, trace=True):
            params = effective["A" if arm=="L" else arm,cond]
            if arm in ("L","BASE_L"):
                params = effective["A",cond] | {"coal_introduction_mode":"legacy"}
            return (HERE/"validation_runs"/kind/arm/cond/f"{seed:02}",params,seed,observed,fingerprint,trace)
        jobs = [job("on","A",c,s) for c in reps for s in range(1,4)]
        jobs += [job("on",a,c,1) for a in "BCD" for c in reps]
        jobs += [job("off",a,c,1,False) for a in "ABCD" for c in reps]
        jobs += [job("on","L",c,s,False,False) for c in reps for s in range(1,4)]
        execute(jobs,workers)
        for c in reps:
            for s in range(1,4):
                compare_common(baseline[c,s],job("on","A",c,s)[0])
                legacy = T5/"preflight"/"legacy"/c/f"{s:02}"/"model.csv"
                if not legacy.exists():
                    v5 = str(MODEL).replace("v0_6_feedback_ablation","v0_5_coal_introduction")
                    params = effective["A",c] | {"coal_introduction_mode":"legacy"}
                    params.pop("farmland_cap_mode")
                    output = HERE/"validation_runs"/"base_legacy"/c/f"{s:02}"
                    if not output.exists():
                        subprocess.run([sys.executable,str(T5/"worker.py"),json.dumps(params),str(s),"800",
                                        str(output),"off",fingerprint],check=True,
                                       env=os.environ | {"PYTHONDONTWRITEBYTECODE":"1"})
                    legacy = output/"model.csv"
                    ledger.append(dict(path=str(output.relative_to(HERE)),sha256=sha(legacy),seconds=json.loads((output/"run.json").read_text())["seconds"],source="v0.5 base"))
                same(legacy.parent,job("on","L",c,s,False,False)[0],"model.csv")
        record("Compatibility v0.5 legacy/off and coal_only/off", "9 each, full 800 updates; coal_only common outputs and corrected ratios")
        for c in reps:
            anchor = job("on","A",c,1)[0]
            for a in "ABCD":
                on,off=job("on",a,c,1)[0],job("off",a,c,1,False)[0]
                same(on,off,"model.csv")
                same(on,off,"pre_state.csv")
                same(anchor,on,"pre_state.csv")
                before = rows(on/"pre_state.csv")
                assert [r["phase"] for r in before]==["initial"]+["after_update"]*30+["pre_intervention"]
                detail, common, steps = (rows(on/f) for f in ("t6_step.csv","forest.csv","t5_step.csv"))
                cap = int(before[-1]["farm"])
                assert int(detail[29]["farm_close"]) == cap
                for i,(d,f,t) in enumerate(zip(detail,common,steps,strict=True)):
                    assert int(d["Step"]) == int(f["Step"]) == int(t["Step"]) == i
                    if a in "CD" and i>=30:
                        assert int(d["A_cap"]) == cap and int(d["farm_max"]) <= cap
                    else:
                        assert d["A_cap"] == ""
                    if a in "BD":
                        assert all(float(t[k])==0 for k in ("mine","dolls","all_activity_coal"))
                    assert sum(int(t[k]) for k in ("farm","forest","waste","mine","desert"))==441
                    assert abs(float(f["residual"])) <= float(f["tolerance"])
                    assert float(t["wood_stock"])>=0
                    assert float(t["all_activity_coal"])+float(t["all_activity_wood"]) == float(t["all_activity_fuel"])
                    total=float(t["all_activity_fuel"])
                    assert (float(t["all_activity_share"]) if t["all_activity_share"] else None)==(float(t["all_activity_coal"])/total if total else None)
                balances.append(dict(arm=a,condition=c,seed=1,steps=len(detail),status="PASS",
                                     max_abs_residual=max(abs(float(f["residual"])) for f in common),
                                     excluded=sum(int(d["forest_excluded"]) for d in detail)))
        save("resource_balance_validation.csv",balances)
        record("Pre-intervention and observation ON/OFF", "A–D × 3 conditions × seed 1; initial, all updates 0–29, Step 30 pre-event and RNG")
        assert any(int(r["excluded"]) > 0 for r in balances)
        record("Cap, land, stock, no_coal and activity shares", "All traced updates with live transition assertions; at least one genuinely binding case")
        serial = [job("serial","C","food_03",1)]
        execute(serial,1)
        parallel_path=job("on","C","food_03",1)[0]
        for file in verify_checkpoint(*serial[0])["output_sha256"]:
            same(serial[0][0],parallel_path,file)
        checkpoint_time = (serial[0][0]/"run.json").stat().st_mtime_ns
        execute(serial,1)
        assert checkpoint_time == (serial[0][0]/"run.json").stat().st_mtime_ns
        record("Independent rerun, serial/parallel, and resume", "Deterministic outputs identical; completed checkpoint re-verified without rewrite")
        for j in jobs+serial:
            meta=verify_checkpoint(*j)
            ledger.append(dict(path=str(j[0].relative_to(HERE)),sha256=meta["output_sha256"]["model.csv"],
                               seconds=meta["seconds"],source="v0.6 gate"))
        save("validation_runs_manifest.csv",ledger)
    except Exception:
        inventory.append(dict(test="Mandatory gate",status="FAIL",detail=traceback.format_exc()))
        save("validation_inventory.csv",inventory)
        raise
    (HERE/"environment.json").write_text(json.dumps(provenance(),indent=2)+"\n")
    (HERE/"gate_decision.json").write_text(json.dumps(dict(status="PASS",manifest=fingerprint))+"\n")
