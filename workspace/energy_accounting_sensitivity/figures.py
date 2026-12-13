"""Render nine publication figures with shared scales and explicit missing values."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE/"figures"
BMRS = [.60,.75,.90]
COSTS = [.05,.02,.01]

def read(name):
    return pd.read_csv(HERE/f"{name}.csv")

def save(fig, name):
    for extension in ("png","pdf"):
        fig.savefig(OUT/f"{name}.{extension}", dpi=210, bbox_inches="tight")
    plt.close(fig)

def panels(sites, height=8):
    fig, axes = plt.subplots(3,4,figsize=(14,height),layout="constrained")
    for site, axis in zip(sites, axes.flat):
        axis.set_title(site, loc="left")
    return fig, list(axes.flat)

def heatmap(data, sites, column, maximum, name, label):
    fig, axes = panels(sites)
    palette = matplotlib.colormaps["viridis"].with_extremes(bad="#bfc3c9")
    for site, ax in zip(sites,axes):
        cell = data[data.condition == site].pivot(index="bmr",columns="ex_cost_Food",values=column)
        grid = cell.reindex(index=BMRS,columns=COSTS).to_numpy()
        im = ax.imshow(grid, vmin=0, vmax=maximum, cmap=palette, aspect="auto")
        for row, col in np.ndindex(grid.shape):
            value = grid[row,col]
            ax.text(col,row,"NA" if not np.isfinite(value) else f"{value:.1f}",
                    ha="center",va="center",fontsize=9,
                    color="black" if not np.isfinite(value) or value > .48*maximum else "white")
        ax.set_xticks(range(3),["20","50","100"])
        ax.set_yticks(range(3),["0.60","0.75","0.90"])
    fig.supxlabel("Food energy return")
    fig.supylabel("Maintenance share")
    fig.colorbar(im, ax=axes, label=label, shrink=.8)
    if data[column].isna().any():
        axes[0].legend(handles=[Patch(color="#bfc3c9",label="Undefined")], loc="upper center", fontsize=7)
    save(fig,name)

def trend(beta, sites, metric, label, name, maximum):
    fig, axes = panels(sites)
    for site, ax in zip(sites,axes):
        data = beta[beta.condition == site].sort_values("beta")
        for bmr, line in data.groupby("bmr"):
            ax.plot(line.beta,line[metric],marker="o",label=f"{bmr:.2f}",lw=1.1)
        missing = data[data[metric].isna()]
        if not missing.empty:
            ax.scatter(missing.beta, np.full(len(missing),.04), transform=ax.get_xaxis_transform(),
                       marker="x",color="#767d86",label="Undefined")
        ax.set(xlim=(.03,.41),ylim=(0,maximum))
        ax.grid(alpha=.16)
    legend = {}
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        legend.update(zip(labels, handles))
    fig.legend(legend.values(),legend.keys(),title="Maintenance share",loc="outside upper center",ncols=4)
    fig.supxlabel("β")
    fig.supylabel(label)
    save(fig,name)

def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False})
    base = read("pilot_results_summary")
    beta = read("beta_relationships")
    ext = read("extinction_summary")
    sites = sorted(beta.condition.unique())
    population = max(1,beta.population.max()*1.04)
    ext = ext[(ext.population_definition == "population_with_doll") & (ext.event == "last_zero")].copy()
    ext["pct"] = ext.rate*100
    heatmap(beta,sites,"coal_share_pct",100,"01_coal_share_heatmaps","Coal share (%)")
    heatmap(beta,sites,"population",population,"02_population_heatmaps","Population")
    heatmap(ext,sites,"pct",100,"03_extinction_heatmaps","Step 799 zero population (%)")
    trend(beta,sites,"coal_share_pct","Coal share (%)","04_beta_coal_share",100)
    trend(beta,sites,"population","Population","05_beta_population",population)

    paired = read("paired_effect_summary")
    paired = paired[paired.metric == "coal_share_pct"]
    maximum = max(5, paired[["mean","low","high"]].abs().max().max()*1.06)
    fig, axes = panels(sites,9)
    for site,ax in zip(sites,axes):
        values = paired[paired.condition == site].sort_values(["bmr","Rf"])
        for idx, row in enumerate(values.itertuples()):
            if row.n == 0:
                ax.text(.03,idx,"NA", transform=ax.get_yaxis_transform(),color="#767d86",fontsize=8)
            elif row.n == 1:
                ax.plot(row.mean,idx,"o",color="#244861",ms=3)
            else:
                ax.plot([row.low,row.high],[idx,idx],color="#244861",lw=1)
                ax.plot(row.mean,idx,"o",color="#244861",ms=3)
        ax.set_yticks(range(8),[f"{x.bmr:.2f} / {x.Rf}" for x in values.itertuples()],fontsize=7)
        ax.set(xlim=(-maximum,maximum),ylim=(7.5,-.5))
        ax.axvline(0,color="0.7",lw=.8)
    fig.supxlabel("Coal share difference (percentage points), paired 95% CI")
    fig.supylabel("Maintenance share / food energy return")
    save(fig,"06_coal_share_paired")

    fuels = base[base.metric.isin(["coal","wood","total_fuel"])]
    fig, axes = panels(sites)
    fuel_max = max(1,fuels["mean"].max()*1.04)
    for site, ax in zip(sites,axes):
        for metric, label, color in (("coal","Coal","#47445c"),("wood","Wood","#876139"),("total_fuel","Total","#007783")):
            subset = fuels[(fuels.condition == site) & (fuels.metric == metric)].sort_values("beta")
            ax.plot(subset.beta,subset["mean"],marker="o",lw=1.1,label=label,color=color,ms=3)
        ax.set(xlim=(.03,.41),ylim=(0,fuel_max))
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncols=3)
    fig.supxlabel("β")
    fig.supylabel("Procurement (FU per step, all agents)")
    save(fig,"07_fuel_procurement")

    state = read("initial_state_diagnostics")
    keys = ["pre_population","pre_farms","pre_forests","pre_waste"]
    init = state.groupby(["condition","beta"],as_index=False)[keys].mean()
    fig, axes = panels(sites)
    for site, ax in zip(sites,axes):
        frame = init[init.condition == site].sort_values("beta")
        for key, label, color in zip(keys,["Population","Farm","Forest","Waste"],["#2b4164","#c17a24","#25816a","#86838d"]):
            ax.plot(frame.beta,frame[key],label=label,color=color,lw=1.1,marker="o",ms=3)
        ax.set(xlim=(.03,.41),ylim=(0,441))
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncols=4)
    fig.supxlabel("β")
    fig.supylabel("Population or cells at the start of Step 30")
    save(fig,"08_pre_introduction")

    conv = read("convergence_diagnostics")
    fig, axes = plt.subplots(3,1,figsize=(12,8),layout="constrained")
    for ax, (metric,label) in zip(axes,[("coal_share_pct","Coal share (pp)"),("population","Population"),("stock","Wood stock (FU)")]):
        subset = conv[conv.metric == metric]
        for idx, site in enumerate(sites):
            data = subset[subset.condition == site].sort_values("beta")
            x = idx + np.linspace(-.32,.32,9)
            mask = data["mean"].notna()
            ax.scatter(x[mask],data.loc[mask,"mean"],c=data.loc[mask,"beta"],vmin=.05,vmax=.39,cmap="viridis",s=18)
            ax.vlines(x,data.low,data.high,color=".65",linewidth=.7,zorder=0)
            ax.scatter(x[~mask],np.full(sum(~mask),.08),transform=ax.get_xaxis_transform(),
                       marker="x",color=".55",s=18)
        ax.axhline(0,color=".5",lw=.8)
        ax.set_xticks(range(len(sites)),sites)
        ax.set_ylabel(label)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(.05,.39),cmap="viridis"),ax=axes,label="β")
    fig.suptitle("Difference between Steps 700–799 and 600–699 (paired 95% CI)")
    save(fig,"09_convergence")

if __name__ == "__main__":
    main()
