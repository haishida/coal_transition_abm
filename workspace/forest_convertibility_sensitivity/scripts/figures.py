"""Publication-readable pilot figures. Dashed gray denotes substituted results."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
ts = pd.read_csv(HERE / "mean_time_series.csv")
pair = pd.read_csv(HERE / "paired_differences.csv")
conditions = list(ts.experiment.unique())
labels = {"K":"Potential cropland K","forest":"Forest","farm":"Farm","waste":"Waste",
          "convertible_forest":"Convertible forest","nonconvertible_forest":"Nonconvertible forest",
          "realized_cr":"Realized convertible share","coal_share":"Non-doll coal share",
          "population_all":"All population","population_non_doll":"Non-doll population",
          "wood_actual":"Wood","coal_actual":"Coal","fuel_actual":"Total fuel",
          "cumulative_regenerations":"Cumulative regeneration","cumulative_cultivability_loss":"Suitability losses"}
colors = ["#147d70", "#97441b", "#4e6ca0"]
mode_style = [Line2D([],[],color="#334155",label="Legacy (v0.4 reused)"),
              Line2D([],[],color="#334155",linestyle="--",label="Probabilistic (new unless cr=1)"),
              Line2D([],[],color="#80858c",linestyle=":",label="Probabilistic cr=1 (substituted)")]


def output(fig, name):
    fig.savefig(FIG / f"{name}.png",dpi=160,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def grid_plot(name, title, metrics, unit, decimal=False, show_cr=False):
    fig, axes = plt.subplots(3,4,figsize=(13,7.5),sharex=True,sharey=True)
    for ax,c in zip(axes.flat,conditions):
        g=ts[ts.experiment==c]
        cr=g.cr.iloc[0]
        ax.set_title(f"{c} · cr={cr:g}",fontsize=10)
        for mode,s in g.groupby("mode"):
            substitute=s.source.iat[0]=="cr1_equivalent_v04"
            style=":" if substitute else "--" if mode=="probabilistic" else "-"
            for i,key in enumerate(metrics):
                ax.plot(s.Step,s[key],linestyle=style,color="#80858c" if substitute else colors[i],lw=1.15)
        if show_cr:
            ax.axhline(cr,color="#a3a3a3",lw=.85)
        if decimal:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_ylim(0,1.03)
        ax.axvline(30,color="#d1d5db",lw=.8,zorder=0)
        ax.grid(axis="y",alpha=.2)
    handles=mode_style+[Line2D([],[],color=colors[i],label=labels[key]) for i,key in enumerate(metrics)]
    if show_cr:
        handles.append(Line2D([],[],color="#a3a3a3",label="Configured cr"))
    fig.suptitle(title,fontsize=16)
    fig.supxlabel("Step",y=.09)
    fig.supylabel(unit)
    fig.legend(handles=handles,loc="lower center",ncol=3,frameon=False)
    fig.tight_layout(rect=(.035,.13,1,.96))
    output(fig,name)


def interval_plot(name, metrics, title, multiplier=1, unit=""):
    fig, axes=plt.subplots(1,len(metrics),figsize=(5.8*len(metrics),5.7),squeeze=False)
    for ax,key in zip(axes.flat,metrics):
        g=pair[pair.metric==key].set_index("experiment").reindex(conditions)
        for i,r in enumerate(g.itertuples()):
            if not np.isfinite(r.mean):
                continue
            if r.probabilistic_source=="cr1_equivalent_v04":
                ax.plot(r.mean*multiplier,i,marker="s",mfc="white",mec="#80858c")
            elif np.isfinite(r.ci_low) and np.isfinite(r.ci_high):
                ax.errorbar(r.mean*multiplier,i,xerr=[[max(0,r.mean-r.ci_low)*multiplier],
                    [max(0,r.ci_high-r.mean)*multiplier]],fmt="o",color=colors[0],capsize=3)
            else:
                ax.plot(r.mean*multiplier,i,marker="o",color=colors[0])
        ax.axvline(0,color="#6b7280",lw=.8)
        ax.set(yticks=range(len(conditions)),yticklabels=conditions,title=labels[key],
               xlabel=unit)
        ax.invert_yaxis()
        ax.grid(axis="x",alpha=.2)
    fig.suptitle(title)
    fig.text(.5,.015,"Open square: cr=1 substituted.  Filled circle: paired estimate and 95% t interval.",ha="center")
    fig.tight_layout(rect=(0,.06,1,.94))
    output(fig,name)


grid_plot("01_K","Potential cropland over time",["K"],"Cells")
grid_plot("02_forest_classes","Forest by suitability",["convertible_forest","nonconvertible_forest"],"Cells")
grid_plot("03_realized_cr","Realized and configured convertible share",["realized_cr"],"Share",True,True)
grid_plot("04_coal_share","Coal dependence over time",["coal_share"],"Share",True)
grid_plot("05_population","Population over time",["population_all","population_non_doll"],"Population")
grid_plot("06_land_use","Land use over time",["farm","forest","waste"],"Cells")
interval_plot("07_coal_paired",["coal_share"],"Paired difference in late coal dependence",100,"Percentage points")
interval_plot("08_population_paired",["population_all","population_non_doll"],"Paired differences in late population",1,"Probabilistic − legacy")
grid_plot("09_actual_fuel","Actual fuel procurement",["wood_actual","coal_actual","fuel_actual"],"Fuel units")
grid_plot("10_events","Cumulative regeneration and suitability loss",
          ["cumulative_regenerations","cumulative_cultivability_loss"],"Events")

detail=pd.read_csv(HERE/"replicate_level_summary.csv")
g=detail.groupby(["experiment","mode"],as_index=False)[["K","coal_share"]].mean()
fig,ax=plt.subplots(figsize=(8,5.5))
for c, s in g.groupby("experiment"):
    old=s[s["mode"]=="legacy"].iloc[0]
    new=s[s["mode"]=="probabilistic"].iloc[0]
    ax.plot([old.K,new.K],[old.coal_share,new.coal_share],color="#c4cbd2",lw=1)
    ax.scatter(old.K,old.coal_share,color=colors[0],marker="o",s=32)
    ax.scatter(new.K,new.coal_share,color=colors[1],marker="x",s=40)
    ax.annotate(c,(old.K,old.coal_share),xytext=(4,3),textcoords="offset points",fontsize=8)
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.set(xlabel="Mean potential cropland K (cells)",ylabel="Mean non-doll coal share",
       title="Potential cropland and coal dependence, Step 600–799")
ax.legend(handles=[Line2D([],[],linestyle="",marker="o",color=colors[0],label="Legacy reused"),
                   Line2D([],[],linestyle="",marker="x",color=colors[1],label="Probabilistic (coincident at cr=1)")])
output(fig,"11_K_vs_coal")

conv=pd.read_csv(HERE/"convergence_diagnostics.csv")
fig,axes=plt.subplots(2,3,figsize=(12,7.5),sharey=True)
for ax,key in zip(axes.flat,conv.metric.unique()):
    for i,c in enumerate(conditions):
        for m,offset,color in [("legacy",-.16,colors[0]),("probabilistic",.16,colors[1])]:
            r=conv[(conv.experiment==c)&(conv["mode"]==m)&(conv.metric==key)].iloc[0]
            if not np.isfinite(r["mean"]):
                continue
            substituted=m=="probabilistic" and c in {"food_02","food_03"}
            ax.errorbar(r["mean"],i+offset,xerr=[[max(0,r["mean"]-r.ci_low)],[max(0,r.ci_high-r["mean"])]],
                        fmt="s" if substituted else "o",mfc="white" if substituted else color,
                        ms=3,capsize=2,color=color)
    ax.set_title(labels.get(key,"Forest wood stock"))
    ax.axvline(0,color="#6b7280",lw=.8)
    ax.set(yticks=range(len(conditions)),yticklabels=conditions)
axes.flat[0].invert_yaxis()
axes.flat[-1].set_visible(False)
fig.suptitle("Late-period change: Step 700–799 minus Step 600–699")
fig.text(.5,.025,"Legacy in green; probabilistic in orange. Open squares: cr=1 substituted.",ha="center")
fig.tight_layout(rect=(0,.05,1,.94))
output(fig,"12_convergence")
