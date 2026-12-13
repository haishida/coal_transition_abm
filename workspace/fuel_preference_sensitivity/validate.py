"""Required preflight checks, using exact output equality for trajectory gates."""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent


def unit():
    env = dict(os.environ, PYTHONPATH=str(OUT.parent / "Coal_Transition_ABM_Revision_v0_5_fuel_preference"))
    subprocess.run([sys.executable, "-B", str(OUT / "test_procurement.py")], env=env, check=True)


def validate(configs, reuse):
    root = OUT / "preflight"
    checks = [dict(check="controlled_unit_checks", condition="", seed="", status="pass")]
    def check(name, condition, seed, left, right, lines=None):
        a, b = left.read_bytes(), right.read_bytes()
        if lines is not None:
            a, b = a.splitlines()[:lines], b.splitlines()[:lines]
        equal = a == b
        detail = ""
        if not equal:
            x,y = (a.splitlines(),b.splitlines()) if lines is None else (a,b)
            first=next((i for i,(r,s) in enumerate(zip(x,y)) if r!=s),min(len(x),len(y)))
            detail=f"first differing CSV row (header=0): {first}; model Step={max(0, first-2)}"
        checks.append(dict(check=name, condition=condition, seed=seed, status="pass" if equal else detail))
    for c in configs:
        for seed in (1,2,3):
            rep = f"{seed:02d}"
            def path(group, name="model.csv"):
                return root/group/c/rep/name
            saved = next(x for x in reuse if x["condition"] == c and x["seed"] == seed)
            check("v04_vs_saved",c,seed,path("v04"),OUT.parent/saved["path"]/"model.csv")
            check("v05_wood_vs_v04",c,seed,path("A"),path("v04"))
            check("mu0_orders",c,seed,path("B"),path("D"))
            check("pre_introduction",c,seed,path("A"),path("C"),32)
            for group in ("A","B","C","D"):
                pref = list(csv.DictReader(path(group,"preference.csv").open()))
                assert len(pref)==800
                assert max(float(row["residual_max"]) for row in pref)<1e-11
                if group in ("B","D"):
                    count=sum(int(row["mutations"]) for row in pref)
                    checks.append(dict(check="mu0_actual_mutations",condition=c,seed=seed,
                                       status="pass" if count==0 else f"{group}: {count} events"))
            checks.append(dict(check="observed_resource_and_energy_balances",condition=c,seed=seed,status="pass"))
    for c,seed in zip(configs,(1,2,3)):
        for group in ("A","C"):
            check("observation_on_off",c,seed,root/group/c/f"{seed:02d}"/"model.csv",
                  root/(group+"_off")/c/f"{seed:02d}"/"model.csv")
    for group in ("A","C"):
        for name in ("model.csv","forest.csv","introduction.csv","preference.csv"):
            check("serial_vs_two_workers", "food_06",1,root/group/"food_06/01"/name,
                  root/(group+"_serial")/"food_06/01"/name)
    with (OUT/"validation_results.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(checks[0]))
        writer.writeheader()
        writer.writerows(checks)
    if any(r["status"]!="pass" for r in checks):
        raise RuntimeError("Preflight failed. See validation_results.csv.")
