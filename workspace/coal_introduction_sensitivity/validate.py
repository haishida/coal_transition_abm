"""Preflight acceptance checks. Failure prevents the production pilot."""
import csv
import os
import subprocess
import sys
from pathlib import Path

from run import OUT, V05, GATES, ROOT, read, write


def before(rows):
    return [r for r in rows if int(r["Step"]) < 30]


def validate(configs, reuse):
    checks = []
    path = OUT/"preflight"

    def check(name, condition, seed, test):
        checks.append(dict(check=name,condition=condition,seed=seed,result="PASS" if test else "FAIL"))
        write(OUT/"validation_results.csv",checks)
        if not test:
            raise ValueError((name,condition,seed))

    tracked_changes = {"agents.py","model.py","params.py"}
    initial = read(OUT/"initial_source_hashes.csv")
    from run import sha
    actual = {r["file"] for r in initial if sha(V05/r["file"]) != r["initial_v05_sha256"]}
    check("code_changes", "", "", actual==tracked_changes and
          {p.name for p in V05.iterdir() if p.is_file()}-{r["file"] for r in initial}=={"introduction_observation.py"})
    for c in GATES:
        for seed in (1,2,3):
            def run(label):
                return path/label/c/f"{seed:02d}"
            old, legacy, only = (run(m) for m in ("v04","legacy","coal_only"))
            check("v04_legacy_exact_three_CSV",c,seed,
                  all((old/n).read_bytes()==(legacy/n).read_bytes()
                      for n in ("model.csv","forest.csv","introduction.csv")))
            baseline = next(r for r in reuse if r["condition"]==c and int(r["seed"])==seed)
            check("saved_legacy_model_and_forest_values",c,seed,
                  all(read(ROOT/baseline["path"]/n)==read(old/n) for n in ("model.csv","forest.csv","introduction.csv")))
            check("pre_event_existing_series_exact",c,seed,
                  all(before(read(legacy/n))==before(read(only/n)) for n in ("model.csv","forest.csv","t5_step.csv")))
            ref_event, new_event = (read(p/"t5_event.csv") for p in (legacy,only))
            check("pre_event_state_and_rng_sha256",c,seed,ref_event[0]==new_event[0] and bool(new_event[0]["state_sha256"]))
            check("event_timing",c,seed,[r["phase"] for r in new_event]==["before","after_event","end_step"] and
                  all(int(r["Step"])==30 for r in new_event))
            ref, new = (read(p/"t5_event_cells.csv") for p in (legacy,only))
            core, base_core = (next(r for r in cells if r["center"]=="1") for cells in (new,ref))
            core_fields=("x","y","type_before","type_after","cultivable_after","coal_stock_at_event",
                         "old_humans","humans_after","removed_at_event","old_exited_after_event")
            check("center_procedure_exact",c,seed,all(core[k]==base_core[k] for k in core_fields)
                  and core["type_after"]=="Mine" and float(core["coal_stock_at_event"])==configs[c]["init_stock_Coal"]
                  and float(read(only/"model.csv")[31]["Coal_extraction_cost"])==configs[c]["ex_cost_Coal"])
            ring=[r for r in new if r["center"]=="0"]
            check("coal_only_event_no_ring_intervention",c,seed,len(ring)==8 and all(
                r["type_before"]==r["type_after"] and r["cultivable_before"]==r["cultivable_after"] and
                r["old_humans"]==r["humans_after"] and
                all(r[k]=="0" for k in ("removed_at_event","new_dolls","new_forced_coal","resident_preference_changes")) for r in ring))
            check("legacy_eight_and_retag_exclusion",c,seed,sum(int(r["new_dolls"]) for r in ref)==8 and
                  any(int(r["dolls"])>0 and float(r["population_doll"])>0 for r in read(legacy/"t5_step.csv")))
            steps = read(only/"t5_step.csv")
            forest = read(only/"forest.csv")
            check("zero_dolls_all_800",c,seed,len(steps)==800 and all(r["dolls"]=="0" for r in steps))
            check("resource_and_K_balance",c,seed,all(
                sum(int(r[k]) for k in ("forest","farm","waste","mine","desert"))==441 and
                abs(float(f["residual"]))<=float(f["tolerance"]) and
                abs(float(r["all_activity_wood"])-float(f["harvest"]))<=float(f["tolerance"]) and
                r["all_activity_coal"]==r["non_doll_activity_coal"] and
                r["all_activity_coal"]==f["activity_all_coal"] and
                int(r["K"])==int(new_event[int(i>=30)]["K"])
                for i,(r,f) in enumerate(zip(steps,forest))))
            check("no_pre_mine_coal_and_normal_land_dynamics",c,seed,
                  all(float(r["all_activity_coal"])==0 for r in steps[:30]) and
                  any(r["farm"]!=steps[30]["farm"] for r in steps[31:]))
    for mode in ("legacy","coal_only"):
        for c,s in (("food_01",1),("food_06",2),("food_09",3)):
            a,b=(path/label/c/f"{s:02d}"/"model.csv" for label in (mode,mode+"_off"))
            check("observation_on_off_exact_"+mode,c,s,a.read_bytes()==b.read_bytes())
        a,b=(path/label/"food_06/01" for label in (mode,mode+"_serial"))
        check("serial_parallel_rerun_exact_"+mode,"food_06",1,
              all((a/p.name).read_bytes()==p.read_bytes() for p in b.glob("*.csv")))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(V05))
    result = subprocess.run([sys.executable,str(OUT/"test_mechanisms.py")],env=env)
    check("controlled_coal_collection_and_retag","fixture","",result.returncode==0)
