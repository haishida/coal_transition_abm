"""Summarize published auxiliary outputs by experiment and arm."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import ROOT, csv, read, save, hashes

rows=[]
def add(task,model,change,arm,n,sites,new,reused,source,**stats):
    rows.append(dict(experiment=task,model=model,intervention=change,arm=arm,sites=sites,settings=sites,
                     comparisons=n,new=new,reused=reused,source=str(source),**stats))

def total(g,k):
    return int(g[k].sum())

p=Path("fuel_preference_sensitivity/extinction_replicates.csv")
for arm,g in csv(p).groupby("group"):
    n=len(g)
    add("T2","v0.5 fuel preference / v0.4 baseline","fuel order and mutation",arm,n,g.condition.nunique(),
        n if arm!="A" else 0,n if arm=="A" else 0,p,terminal_all_zero=total(g,"step799_all_zero"),
        terminal_non_doll_zero=total(g,"step799_non_doll_zero"),revival_at_intro=total(g,"introduction_reappearance"),
        terminal_fuel_zero=total(g,"step799_coal_undefined"))

p=Path("Coal_Transition_ABM_Revision_v0_4_forest_regeneration/forest_regeneration_validation/extinction_replicates.csv")
for rho,g in csv(p).groupby("rho"):
    a=g[g.population_definition=="population_with_doll"]
    b=g[g.population_definition=="population"]
    add("T3","v0.4","forest regeneration",str(rho),len(a),a.experiment.nunique(),len(a),0,p,
        terminal_all_zero=total(a,"last_zero"),terminal_non_doll_zero=total(b,"last_zero"),
        ever_all_zero=int(a.first_zero.notna().sum()),ever_non_doll_zero=int(b.first_zero.notna().sum()),
        any_all_reappearance=total(a,"reappeared"),any_non_doll_reappearance=total(b,"reappeared"),
        notes="Within-experiment origin; 609 existing pilot results and 591 resumed, 27 prior gate runs included.")

p=Path("forest_convertibility_sensitivity/extinction_by_run.csv")
for (mode,source),g in csv(p).groupby(["mode","source"]):
    n=len(g)
    add("T4","v0.5 forest convertibility / v0.4 baseline","reassign forest cultivability",mode+"/"+source,n,
        g.experiment.nunique(),n if source=="new_v05" else 0,n if source!="new_v05" else 0,p,
        terminal_all_zero=total(g,"zero_all_799"),terminal_non_doll_zero=total(g,"zero_non_doll_799"),
        revival_at_intro=total(g,"reappearance_at_introduction"))

p=Path("coal_introduction_sensitivity/extinction_summary.csv")
for arm,g in csv(p).groupby("mode"):
    n=total(g,"n")
    add("T5","v0.5 coal introduction / v0.4 baseline","legacy versus coal only",arm,n,len(g),
        n if arm=="coal_only" else 0,n if arm=="legacy" else 0,p,
        terminal_all_zero=total(g,"final_all_zero_num"),terminal_non_doll_zero=total(g,"final_non_doll_zero_num"),
        terminal_all_Human_zero=total(g,"true_extinct") if g.true_extinct.notna().all() else None,
        revival_at_intro=total(g,"end30_positive_after_pre_zero"),notes="Intro revival defined using recorded pre-event zero.")

t6 = Path("feedback_ablation_sensitivity")
read(t6/"analysis_data_dictionary.md")
gate=json.loads(read(t6/"gate_decision.json"))
p=Path("feedback_ablation_audit/proposed_experiment_conditions.csv")
design=csv(p)
t6_runs=[]
t6_blocks=[]
for setting in design[(design.design=="main")&(design.arm!="A")].itertuples():
    seed_set=range(setting.seed_start,setting.seed_end+1)
    paths=[t6/"replicates"/setting.arm/setting.condition/f"{seed:02}" for seed in seed_set]
    present=sum((ROOT/path/"run.json").is_file() for path in paths)
    block=dict(arm=setting.arm,condition=setting.condition,planned=setting.n,present_completion_records=present)
    if present!=setting.n:
        t6_blocks.append(dict(**block,status="incomplete",verified=0))
        continue
    data=[]
    try:
        for seed,path in zip(seed_set,paths):
            m=json.loads(read(path/"run.json"))
            f=csv(path/"t5_step.csv")
            assert all(m[k]==seed for k in ("seed","python_seed","numpy_seed","mesa_seed")) and m["status"]=="complete"
            assert m["manifest"]==gate["manifest"] and hashes[str(path/"t5_step.csv")]==m["output_sha256"]["t5_step.csv"]
            assert np.array_equal(f.Step,np.arange(800))
            assert m["parameters"]["coal_introduction_mode"]==setting.mode
            assert m["parameters"]["farmland_cap_mode"]==setting.cap
            assert all(float(m["parameters"][field])==getattr(setting,field) for field in
                       ("bmr","ex_cost_Food","metabo","eta_Human","fuel_needs_pc","cultivable_rate","ex_cost_Coal"))
            late=f.iloc[600:]
            pop=f.population_all
            zeros=np.flatnonzero(pop==0)
            data.append(dict(condition=setting.condition,arm=setting.arm,seed=seed,source=str(path),
                terminal_all_zero=pop.iloc[-1]==0,terminal_non_doll_zero=f.population_non_doll.iloc[-1]==0,
                terminal_all_Human_zero=f.humans.iloc[-1]==0,ever_all_zero=(pop==0).any(),
                ever_non_doll_zero=(f.population_non_doll==0).any(),ever_Human_zero=(f.humans==0).any(),
                any_all_reappearance=bool(zeros.size and (pop.iloc[zeros[0]+1:]>0).any()),
                terminal_fuel_zero=f.non_doll_end_fuel.iloc[-1]==0,
                late_population=late.population_all.mean(),late_coal=late.all_activity_coal.mean(),
                late_wood=late.all_activity_wood.mean()))
    except OSError as exc:
        t6_blocks.append(dict(**block,status="source_unreadable",verified=0,error=str(exc)))
        print(f"T6 block excluded {setting.arm}/{setting.condition}: {exc}")
        continue
    t6_blocks.append(dict(**block,status="verified",verified=len(data)))
    t6_runs.extend(data)
    g=pd.DataFrame(data)
    stats={k:total(g,k) for k in ("terminal_all_zero","terminal_non_doll_zero","terminal_all_Human_zero",
                                  "ever_all_zero","ever_non_doll_zero","ever_Human_zero",
                                  "any_all_reappearance","terminal_fuel_zero")}
    add("T6","v0.6 feedback ablation","coal access and farmland cap",
        setting.arm+"/"+setting.condition,len(g),1,len(g),0,t6/"replicates"/setting.arm/setting.condition,
        **stats,notes="Completed setting block only; not the full planned pilot.")
save("t6_completed_block_replicates",t6_runs)
save("t6_block_inventory",t6_blocks)
p=Path("spatial_robustness_phase1/extinction_replicates.csv")
for arm,g in csv(p).groupby("group"):
    a=g[g.population_metric=="population_with_doll"]
    b=g[g.population_metric=="population"]
    n=len(a)
    add("T7","v0.4","mine position and radius",arm,n,a.condition.nunique(),n if arm!="baseline" else 0,
        n if arm=="baseline" else 0,p,terminal_all_zero=total(a,"final_zero"),terminal_non_doll_zero=total(b,"final_zero"),
        ever_all_zero=total(a,"ever_zero"),ever_non_doll_zero=total(b,"ever_zero"),
        any_all_reappearance=total(a,"reappearance"),any_non_doll_reappearance=total(b,"reappearance"),
        late_replicates_any_non_doll_fuel_zero=int((b.undefined_coal_end_late>0).sum()))

p=Path("figure7_data_integration/audit_totals.json")
f=json.loads(read(p))
add("F7-001","v0.2","standard model grid","standard",f["admitted_replicates"],f["distinct_conditions"],None,None,p,
    terminal_non_doll_zero=f["population"]["final_zero_population"],ever_non_doll_zero=0,any_non_doll_reappearance=0,
    notes="Post-update observations; structural validation, heterogeneous grid, total-fuel zero proxy only.")
save("cross_experiment_extinction_summary",rows)
save("experiment_inventory",[dict(experiment="T1",model="v0.4",intervention="bmr × ex_cost_Food",
    arm="T1",sites=12,comparisons=2160,new=1920,reused=240,source="energy_accounting_sensitivity/experiment_conditions.csv",
    settings=108,steps=800), *[{k:r.get(k) for k in ("experiment","model","intervention","arm","sites","settings","comparisons","new","reused","source","notes")} for r in rows]])
save("auxiliary_input_hashes",[dict(path=p,sha256=h) for p,h in sorted(hashes.items())])
