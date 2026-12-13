"""Publication figures for replicate means and paired comparisons."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run import CONDITIONS
from worker import HERE

OUT = HERE / "figures"
COLORS = {"A":"#21606c", "B":"#ac4c2c"}
LABELS = {"A":"Inherited preference", "B":"Cost-based procurement"}


def save(fig, name):
    for ext in ("pdf","png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def ci(ax, df, metric, ylabel, scale=1, interval=None):
    x = np.arange(len(CONDITIONS))
    for g, shift in (("A",-.14),("B",.14)):
        d = df.query("metric == @metric and group == @g").set_index("condition").loc[list(CONDITIONS)]
        ax.errorbar(x+shift,d["mean"]*scale,
                    yerr=[(d["mean"]-d.lower)*scale,(d.upper-d["mean"])*scale],
                    fmt="o",capsize=3,color=COLORS[g],label=LABELS[g],ms=4)
    ax.set(xticks=x,xticklabels=[c.replace("food_","") for c in CONDITIONS],
           xlabel="Condition",ylabel=ylabel,ylim=interval)
    ax.grid(axis="y",alpha=.2)


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    estimates = pd.read_csv(HERE/"condition_summary.csv")
    delta = pd.read_csv(HERE/"paired_contrasts.csv").query("metric == 'coal_share'").set_index("condition").loc[list(CONDITIONS)]
    fig,ax = plt.subplots(figsize=(6.5,3.65),layout="constrained")
    ci(ax,estimates,"coal_share","Activity-based coal share (%)",100,(-3,105))
    ax.legend(frameon=False,loc="lower left")
    save(fig,"coal_share_late")
    fig,ax = plt.subplots(figsize=(6.5,3.65),layout="constrained")
    y=np.arange(len(delta))
    ax.axvline(0,color="#888888",lw=1)
    ax.errorbar(delta["mean"],y,xerr=[delta["mean"]-delta.lower,delta.upper-delta["mean"]],
                fmt="o",color="#433855",capsize=4,ms=5)
    ax.set(xlabel="Paired change in coal share (percentage points)",yticks=y,yticklabels=delta.index)
    ax.invert_yaxis()
    save(fig,"coal_share_paired_change")

    steps = pd.read_csv(HERE/"mean_time_series.csv")
    fig,axs=plt.subplots(2,3,figsize=(10,4.9),sharex=True,sharey=True,layout="constrained")
    for ax,c in zip(axs.flat,CONDITIONS):
        for g in "AB":
            d=steps.query("condition == @c and group == @g")
            ax.plot(d.Step,d.coal_share_mean*100,color=COLORS[g],label=LABELS[g],lw=1.2)
        ax.axvline(30,color="#777777",ls=":",lw=1)
        ax.set(title=c,ylim=(-3,103))
    for ax in axs[:,0]:
        ax.set_ylabel("Coal share (%)")
    for ax in axs[-1,:]:
        ax.set_xlabel("Step")
    axs[0,0].legend(frameon=False,fontsize=8)
    save(fig,"coal_share_trajectories")

    for name, columns, nr in (
        ("population_land", [("population","Non-doll population",1,None),
         ("farm","Farmland cells",1,None),("forest","Forest cells",1,None),
         ("waste","Waste cells",1,None)],2),
        ("fuel_cost_demand", [("coal","Coal procured per step",1,None),("wood","Fuelwood procured per step",1,None),
         ("total_cost","Procurement energy per step",1,None),("unit_cost","Energy per unit of fuel",1,None),
         ("transport","Transport energy per step",1,None),("satisfaction","Demand satisfied (%)",100,(-3,103))],3),
    ):
        fig, axs = plt.subplots(nr,2,figsize=(8.2,2.25*nr+0.4),layout="constrained")
        for ax,(key,label,scale,lims) in zip(axs.flat,columns):
            ci(ax,estimates,key,label,scale,lims)
        axs.flat[0].legend(frameon=False,fontsize=8)
        save(fig,name)

    reach = pd.read_csv(HERE/"cumulative_attainment.csv")
    fig,axs=plt.subplots(3,3,figsize=(10,6.7),sharex=True,sharey=True,layout="constrained")
    for row,(kind,h,lab) in enumerate((("onset",0,"Any coal use"),("first",50,"First 50%"),
                                      ("sustained20",50,"50% for 20 steps"))):
        for col,c in enumerate(("food_01","food_06","food_12")):
            ax=axs[row,col]
            for g in "AB":
                d=reach.query("condition == @c and group == @g and kind == @kind and threshold_percent == @h")
                ax.step(d.Step,100*d.proportion,where="post",color=COLORS[g],label=LABELS[g])
            if row == 0:
                ax.set_title(c)
            if col == 0:
                ax.set_ylabel(lab+" (%)")
            if row == 2:
                ax.set_xlabel("Step")
    axs[0,0].legend(frameon=False,fontsize=8)
    save(fig,"adoption_and_thresholds")


if __name__ == "__main__":
    main()
