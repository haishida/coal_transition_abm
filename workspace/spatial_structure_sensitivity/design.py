"""Tables and figures for the fixed geometry."""
import csv
import subprocess
import json
import statistics
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run import BASE, CONDITIONS, GROUPS, HERE, MODEL, T5, runtime, table

FIGURES = HERE/"figures"


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    for suffix in ("pdf","png"):
        fig.savefig(FIGURES/f"{name}.{suffix}",bbox_inches="tight",dpi=160)
    plt.close(fig)


def main():
    with (T5/"experiment_conditions.csv").open() as stream:
        conditions = {r["condition"]:r for r in csv.DictReader(stream)
                      if r["mode"]=="coal_only" and r["condition"] in CONDITIONS}
    layouts, geometry, cells, experiment = [],[],[],[]
    fig_mine, ax_mine = plt.subplots(1,4,figsize=(11,3),layout="constrained")
    fig_access, ax_access = plt.subplots(1,4,figsize=(12,3),layout="constrained")
    fig_dist, ax_dist = plt.subplots(figsize=(8,4),layout="constrained")
    for index,(group,(size,positions)) in enumerate(GROUPS.items()):
        for order,(x,y) in enumerate(positions,1):
            layouts.append(dict(group=group,size=size,order=order,x=x,y=y,step=30,
                                stock=10**17//len(positions),total_stock=10**17))
        counts, distances = [],[]
        reach = np.zeros((size,size),dtype=int)
        for y in range(size):
            for x in range(size):
                ds = [max(abs(x-i),abs(y-j)) for i,j in positions]
                nearest = min(ds)
                reachable = sum(0<d<=10 for d in ds)
                mine = (x,y) in positions
                cells.append(dict(group=group,x=x,y=y,mine=mine,nearest=nearest,reachable=reachable))
                reach[y,x] = reachable
                if not mine:
                    counts.append(reachable)
                    distances.append(nearest)
        hist = Counter(counts)
        by_distance = Counter(distances)
        geometry.append(dict(group=group,grid_cells=size**2,non_mine_cells=len(counts),
            accessible=len(counts)-hist[0],access_rate=1-hist[0]/len(counts),
            distance_mean=statistics.mean(distances),distance_median=statistics.median(distances),
            distance_max=max(distances),mine_density=len(positions)/size**2,
            reachable_0=hist[0],reachable_1=hist[1],reachable_2=hist[2],reachable_3=hist[3],reachable_4=hist[4],
            overlap=sum(hist[k] for k in (2,3,4))))
        ax = ax_mine[index]
        ax.scatter(*zip(*positions),marker="s",color="#252525")
        ax.set(xlim=(-.5,size-.5),ylim=(-.5,size-.5),aspect="equal",title=f"{group} · {size} × {size}",xlabel="x",ylabel="y")
        ax = ax_access[index]
        im=ax.imshow(reach,origin="lower",vmin=0,vmax=4,cmap="Blues")
        ax.scatter(*zip(*positions),marker="x",color="#e36b17",s=24)
        ax.set(title=group,xlabel="x",ylabel="y")
        ax_dist.plot(range(1,21),[by_distance[d]/len(counts)*100 for d in range(1,21)],marker=".",label=group)
        for c in CONDITIONS:
            r=conditions[c]
            experiment.append(dict(group=group,condition=c,grid_size=size,mine_count=len(positions),
                positions=json.dumps(positions),radius=10,mode=r["mode"],pcf=r["fuel_needs_pc"],
                cr=r["cultivable_rate"],exc=r["ex_cost_Coal"],rho=r["rho"],steps=800,
                seed_start=1,seed_end=20,n=20,evaluation_start=600,evaluation_end=799,
                bmr=r["bmr"],food_cost=r["ex_cost_Food"],metabo=r["metabo"],eta_human=r["eta_Human"],
                mutant_rate=r["mutant_rate"],fix_initial_food_supply=True))
    fig_access.colorbar(im,ax=ax_access,label="Reachable mines",ticks=range(5),shrink=.7)
    ax_dist.set(xlabel="Chebyshev distance to nearest mine (cells)",ylabel="Non-mine cells (%)")
    ax_dist.legend(title="Group")
    save(fig_mine,"01_mine_layout")
    save(fig_access,"02_accessibility")
    save(fig_dist,"03_distance_distribution")
    table("mine_configuration.csv",layouts)
    table("spatial_accessibility_summary.csv",geometry)
    table("spatial_accessibility_cells.csv",cells)
    table("experiment_conditions.csv",experiment)
    provenance = runtime()
    (HERE/"environment.json").write_text(json.dumps(provenance,indent=2)+"\n")
    diff = []
    for name in ("params.py","model.py","agents.py"):
        old = str(Path(BASE.name)/name)
        new = str(Path(MODEL.name)/name)
        result = subprocess.run(["diff","-u",old,new],cwd=HERE.parent,text=True,
                                stdout=subprocess.PIPE)
        if result.returncode not in (0,1):
            result.check_returncode()
        diff.append(result.stdout)
    (HERE/"model_changes.diff").write_text("".join(diff))



if __name__=="__main__":
    main()
