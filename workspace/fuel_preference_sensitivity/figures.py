"""Publication-style pilot diagnostic figures from repetition-level summaries."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent / "figures"
COLORS = {"A":"#303845","B":"#197b75","C":"#a74b33"}
CONDITIONS = ("food_03","food_06","food_09")


def finish(fig,name):
    fig.savefig(OUT/(name+".png"),dpi=180,bbox_inches="tight")
    plt.close(fig)


def series(data, name, specs, groups=("A","B","C")):
    fig, axes = plt.subplots(len(specs),3,figsize=(10.2,2.55*len(specs)),squeeze=False)
    for col,c in enumerate(CONDITIONS):
        axes[0,col].set_title(c)
        for row,(metric,label) in enumerate(specs):
            ax=axes[row,col]
            for group in groups:
                g=data[(data.condition==c)&(data.group==group)]
                ax.plot(g.Step,g[metric],label=group,color=COLORS[group],lw=1)
            ax.axvspan(600,799,color="#f3e9da",alpha=.6,zorder=0)
            ax.axvline(30,color="0.65",lw=.6,ls=":")
            ax.set(xlim=(0,799),xlabel="Step" if row==len(specs)-1 else "",
                   ylabel=label if col==0 else "")
            ax.spines[["top","right"]].set_visible(False)
    axes[0,0].legend(frameon=False,ncol=len(groups),fontsize=8)
    fig.tight_layout()
    finish(fig,name)


def plot(data,rep,effects,conv):
    OUT.mkdir(exist_ok=True)
    series(data,"01_coal_share",[("coal_share_pp","End-step non-doll (%)"),("all_activity_coal_share_pp","All activity (%)"),
                                ("non_doll_activity_coal_share_pp","Non-doll activity (%)")])
    series(data,"02_population",[("population_all","All population"),("population_non_doll","Non-doll population"),
                                ("population_doll","Doll population")])
    series(data,"03_preferences",[("wood_only","Wood only (agents)"),("coal_only","Coal only (agents)"),("mixed","Mixed (agents)"),
                                 ("coal_eligible","Coal eligible (agents)"),("coal_buyers","Coal buyers (agents)")],("B","C"))
    series(data,"04_fuel",[("wood","Wood (FU)"),("coal","Coal (FU)"),("total","Total (FU)")])
    series(data,"05_land",[("farm","Farmland cells"),("forest","Forest cells"),("stock","Wood stock (FU)")])
    for group,name in [("B","06_mutation_difference"),("C","07_order_difference")]:
        f=effects[(effects.group==group)&(effects.metric=="coal_share_pp")].set_index("condition").loc[list(CONDITIONS)]
        fig,ax=plt.subplots(figsize=(6,2.8))
        ax.axvspan(-5,5,color="#f3e9da")
        ax.axvspan(-2,2,color="#ead9b9")
        ax.axvline(0,color="0.3",lw=.8)
        ax.errorbar(f["mean"],range(3),xerr=np.maximum(0,[f["mean"]-f.lo,f.hi-f["mean"]]),fmt="o",capsize=4,color=COLORS[group])
        ax.set(yticks=range(3),yticklabels=CONDITIONS,xlabel=f"{group} − A (percentage points), paired 95% CI")
        ax.invert_yaxis()
        finish(fig,name)
    fig,axes=plt.subplots(1,3,figsize=(10.2,3))
    for ax,c in zip(axes,CONDITIONS):
        r=rep[(rep.condition==c)&(rep.group=="C")]
        ax.scatter(100*r.mixed_fraction,r.mixed_later_first_cost_and_budget_limited,color=COLORS["C"],s=18)
        ax.set(title=c,xlabel="Mixed agents (%)")
    axes[0].set_ylabel("Cases per step: first cost and exhausted budget")
    fig.tight_layout()
    finish(fig,"08_mixed_and_constraint")
    series(data,"09_unmet",[("unmet","Unmet demand (FU)")])
    series(data,"10_energy",[("budget_before","Before (MEU)"),("budget_after","After (MEU)")],("B","C"))
    fig,axes=plt.subplots(1,3,figsize=(9,3),sharey=True)
    for ax,c in zip(axes,CONDITIONS):
        values=rep[(rep.condition==c)&rep.group.isin(["A","B"])].groupby("group").coal_share_pp.mean()
        ax.bar([0,1],values,color=[COLORS["A"],COLORS["B"]])
        ax.set(title=f"v0.4 lineage · {c}",xticks=[0,1],xticklabels=["0.05","0"],ylim=(0,105),xlabel="Mutation rate")
        if c=="food_03":
            ax.scatter([0,1],[99.1969,100],facecolors="white",edgecolors="black",zorder=3,label="v0.2, cost 0.01")
            ax.legend(frameon=False,fontsize=8,loc="lower left")
    axes[0].set_ylabel("Coal share (%)")
    fig.tight_layout()
    finish(fig,"11_v02_context")
    measures=list(conv.metric.unique())
    fig,axes=plt.subplots(2,3,figsize=(10,6))
    for ax,metric in zip(axes.flat,measures):
        for i,c in enumerate(CONDITIONS):
            for off,(group,color) in zip((-.18,0,.18),COLORS.items()):
                r=conv[(conv.condition==c)&(conv.group==group)&(conv.metric==metric)].iloc[0]
                ax.errorbar(i+off,r["mean"],yerr=max(0,r.hi-r["mean"]),fmt="o",color=color,capsize=2,label=group if i==0 else None)
        ax.axhline(0,color="0.6",lw=.7)
        ax.set(title=metric,xticks=range(3),xticklabels=CONDITIONS)
    axes[0,0].legend(frameon=False,ncol=3)
    fig.supylabel("Step 700–799 minus Step 600–699")
    fig.tight_layout()
    finish(fig,"12_convergence")
