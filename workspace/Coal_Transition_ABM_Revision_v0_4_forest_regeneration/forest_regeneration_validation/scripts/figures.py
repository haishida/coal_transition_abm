"""Render the ten pilot diagnostic figures."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze import ci

HERE=Path(__file__).resolve().parents[1]
FIG=HERE/"figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":10})
cond=pd.read_csv(HERE/"pilot_conditions.csv")
summary=pd.read_csv(HERE/"pilot_results_summary.csv")
effects=pd.read_csv(HERE/"paired_effect_summary.csv")
dec=pd.read_csv(HERE/"forest_resource_decomposition.csv")
ts=pd.read_csv(HERE/"representative_time_series.csv")
audit=pd.read_csv(HERE/"resource_audit.csv")
colors=["#285A7D","#BB5734","#51785D","#C39632","#7A528B"]


def init(title,subtitle):
    fig,axs=plt.subplots(3,4,figsize=(13,8),sharex=True)
    fig.subplots_adjust(top=.865,bottom=.1,left=.075,right=.98,hspace=.43,wspace=.34)
    fig.suptitle(title,x=.075,ha="left",fontsize=18,y=.97)
    fig.text(.075,.917,subtitle)
    fig.supxlabel("Forest recovery rate (rho)",y=.035)
    for c,ax in zip(cond.itertuples(),axs.flat):
        ax.set_title(f"{c.experiment}   {c.group}",loc="left",fontsize=10)
        ax.set_xlim(1.06,.19)
        ax.set_xticks([1,.90,.75,.50,.25])
        ax.grid(axis="y",alpha=.22)
    return fig,axs.flat


def finish(fig,ax,name,legend=False):
    if legend:
        handles,labels=ax.get_legend_handles_labels()
        fig.legend(handles,labels,loc="upper right",bbox_to_anchor=(.985,.92),frameon=False,ncols=2)
    fig.savefig(FIG/f"{name}.png",dpi=175)
    plt.close(fig)


def series(title,name,metrics):
    fig,axs=init(title,"Step 600–799 · mean of 20 repetitions and 95% t intervals")
    for c,ax in zip(cond.itertuples(),axs):
        for i,(metric,label) in enumerate(metrics):
            d=summary[(summary.experiment==c.experiment)&(summary.variable==metric)].sort_values("rho")
            ax.errorbar(d.rho,d["mean"],yerr=[d["mean"]-d.low,d.high-d["mean"]],
                        fmt="o-",capsize=2,markersize=3,color=colors[i],label=label)
    finish(fig,ax,name,len(metrics)>1)


series("Coal dependence (%)","01_coal_dependence",[("coal_share_pct","Coal share")])
series("Population excluding dolls","02_population",[("population","Population")])
series("Fuel collected during the step (FU)","03_fuel_use",[("coal","Coal"),("wood","Fuelwood")])
series("Land use (cells)","04_land_use",[("forest","Forest"),("farm","Farmland")])
series("Fuelwood stock per forest cell (FU)","05_stock_per_forest",[("forest_capacity_mean","Stock per cell")])
series("Total available fuelwood stock (FU)","06_total_wood_stock",[("stock","Stock")])

fig,axs=init("Change in coal dependence from rho = 1 (percentage points)",
             "Paired mean and 95% t intervals across the same seeds")
for c,ax in zip(cond.itertuples(),axs):
    d=effects[(effects.experiment==c.experiment)&(effects.variable=="coal_share_pct")].sort_values("rho")
    ax.axhline(0,color=".35",linewidth=.8)
    ax.errorbar(d.rho,d["mean"],yerr=[d["mean"]-d.low,d.high-d["mean"]],
                fmt="o-",capsize=2,color=colors[0])
finish(fig,ax,"07_paired_coal_changes")

fig,axs=init("Forest stock change decomposition (FU)",
             "Matched steps and seeds · steps with zero forest cells omitted")
for c,ax in zip(cond.itertuples(),axs):
    d=dec[dec.experiment==c.experiment].groupby("rho").mean(numeric_only=True)
    ax.axhline(0,color=".35",linewidth=.8)
    for i,(key,label) in enumerate([("area_effect","Forest cell count"),("capacity_effect","Stock per cell")]):
        ax.plot(d.index,d[key],"o-",ms=4,color=colors[i],label=label)
finish(fig,ax,"08_stock_decomposition",True)

fig,axs=plt.subplots(3,3,figsize=(12,8),sharex=True)
fig.subplots_adjust(top=.84,bottom=.09,hspace=.30,wspace=.27)
fig.suptitle("Representative trajectories across recovery rates",x=.11,ha="left",fontsize=18)
for col,name in enumerate(("food_02","food_06","food_09")):
    for row,(key,label) in enumerate([("population","Population"),("coal_share","Coal share (%)"),("stock","Wood stock (FU)")]):
        ax=axs[row,col]
        ax.axvspan(600,799,color="#ECECEC")
        for i,(rho,d) in enumerate(ts[ts.experiment==name].groupby("rho",sort=True)):
            means=d.groupby("Step")[key].mean()*(100 if key=="coal_share" else 1)
            ax.plot(means.index,means,color=colors[i],label=f"{rho:.2f}",linewidth=1)
        ax.set_title(name if row==0 else "",loc="left")
        if col==0:
            ax.set_ylabel(label)
        ax.set_xlim(0,799)
        ax.grid(axis="y",alpha=.20)
        if row==2:
            ax.set_xlabel("Step")
handles,labels=axs[0,0].get_legend_handles_labels()
fig.legend(handles,labels,title="rho",loc="upper center",bbox_to_anchor=(.53,.93),ncols=5,frameon=False)
finish(fig,ax,"09_time_series")

fig,axs=init("Maximum absolute forest balance residual / tolerance",
             "One point per repetition · all values must be at or below 1")
for c,ax in zip(cond.itertuples(),axs):
    d=audit[audit.experiment==c.experiment]
    ax.axhline(1,color=".35",linewidth=.7,linestyle="--")
    ax.scatter(d.rho,d.max_relative_residual,s=8,color=colors[0],alpha=.55)
    ax.set_ylim(-.03,1.07)
finish(fig,ax,"10_resource_balance")
