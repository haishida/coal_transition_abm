"""Create English-labelled scientific plots from the T9-001 CSV outputs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
out=here/"figures"
out.mkdir(exist_ok=True)
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "svg.fonttype":"none","svg.hashsalt":"T9-001"})
def read(name):
    return pd.read_csv(here/(name+".csv"))
def save(fig,name):
    fig.savefig(out/(name+".svg"),bbox_inches="tight",metadata={"Date":None})
    fig.savefig(out/(name+".png"),dpi=170,bbox_inches="tight")
    plt.close(fig)

r=read("extinction_replicate_summary")
c=read("extinction_condition_summary")
c=c[c.metric=="all_terminal_zero"].merge(
    read("energy_accounting_conditions")[["condition","level","bmr","ex_cost_Food","beta"]])
fig,ax=plt.subplots(figsize=(10,4))
for i, (site,g) in enumerate(c.groupby("condition")):
    g=g.sort_values("beta")
    x=np.arange(len(g))*.077+i-.31
    ax.errorbar(x,g.rate,yerr=[g.rate-g.wilson_low,g.wilson_high-g.rate],fmt=".",capsize=1.4,color="#345a80")
ax.set_xticks(range(12),sorted(c.condition.unique()),rotation=40)
ax.set(ylabel="Terminal all-population zero fraction",ylim=(-.03,1.04),
       title="T1 raw series by site (ascending β within site)")
save(fig,"01_terminal_zero_by_setting")

fig,axes=plt.subplots(3,4,figsize=(11,7),sharex=True,sharey=True,layout="constrained")
for ax,(site,g) in zip(axes.flat,c.groupby("condition")):
    mat=g.pivot(index="bmr",columns="ex_cost_Food",values="rate").sort_index(ascending=False)
    img=ax.imshow(mat,cmap="YlOrRd",vmin=0,vmax=1)
    ax.set(title=site,xticks=range(3),xticklabels=mat.columns,yticks=range(3),yticklabels=mat.index)
    for (i,j),v in np.ndenumerate(mat.to_numpy()):
        ax.text(j,i,f"{v:.0%}",ha="center",va="center",color="white" if v>.7 else "black")
fig.supxlabel("Food procurement cost");fig.supylabel("Basal metabolism")
fig.suptitle("Terminal all-population zero · T1 raw series")
fig.colorbar(img,ax=axes,label="Terminal all-population zero fraction",shrink=.7)
save(fig,"02_energy_heatmap")

fig,ax=plt.subplots(figsize=(7,4))
for metric,label,color in [
        ("all_terminal_zero","All population · terminal","#842f49"),
        ("all_ever_zero","All population · any update","#315b81"),
        ("non_doll_ever_zero","Non-doll population · any update","#238473")]:
    g=r.groupby("beta")[metric].mean()
    ax.plot(g.index,g.values,"o-",label=label,color=color)
ax.set(xlabel="Available-energy coefficient β",ylabel="Fraction across 12 selected sites",title="T1 raw series")
ax.legend(frameon=False)
save(fig,"03_beta_zero_frequency")

p=read("population_trajectories")
fig,axes=plt.subplots(2,1,figsize=(8,6),sharex=True,layout="constrained")
for ax,site,level in zip(axes,["food_02","food_01"],["bmr0.90_food0.05"]*2):
    g=p[(p.condition==site)&(p.level==level)]
    for end,h in g.groupby("terminal_zero"):
        ax.plot(h.Step,h.population_with_doll,label=f"All · terminal zero = {end}")
        ax.plot(h.Step,h.population,"--",label=f"Non-doll · terminal zero = {end}")
    ax.axvline(30,color="0.5",ls=":")
    ax.set(title=f"{site} · β = 0.05 · raw series",ylabel="Mean population")
    ax.legend(frameon=False,loc="upper right")
axes[-1].set_xlabel("Post-update step")
save(fig,"04_example_population_trajectories")

v=read("population_revival_summary")
fig,ax=plt.subplots(figsize=(7,4))
g=v[v.all_29==0]
labels=["All population","Non-doll population"]
for col,label in zip(["all","non_doll"],labels):
    ax.plot([29,30,31],[(g[f"{col}_{t}"]>0).sum() for t in [29,30,31]],"o-",label=label)
ax.set(xticks=[29,30,31],xlabel="Post-update step",ylabel=f"Positive-population replicates (of {len(g)})")
ax.axvline(30,color="0.5",ls=":")
ax.legend(frameon=False)
save(fig,"05_introduction_revival")

a=read("pre_extinction_trajectory_summary")
fig,axes=plt.subplots(2,3,figsize=(11,6),sharex=True,layout="constrained")
for ax,col,label in zip(axes.flat,["population_with_doll","farm","stock","activity_all_demand","activity_all_unmet","activity_all_wood"],
                       ["All population","Farm cells","Wood stock","Fuel demand","Unmet fuel demand","Wood procurement"]):
    for (phase,cohort),g in a[a.indicator=="all"].groupby(["phase","cohort"]):
        ax.plot(g.tau,g[col+"_mean"],"--" if cohort!="first_zero" else "-",label=f"{phase} · {cohort.replace('_',' ')}")
    ax.set(title=label,xlabel="Updates relative to first zero")
axes[0,0].legend(frameon=False,fontsize=7)
save(fig,"06_event_aligned_trajectories")

fig,axes=plt.subplots(1,2,figsize=(9,4),layout="constrained")
for ax,col,title in zip(axes,["all_first_zero","non_doll_first_zero"],labels):
    ax.hist(r[col].dropna(),bins=np.arange(0,105,5),color="#345a80")
    ax.axvline(30,color="#9b423b",ls="--")
    ax.set(title=title,xlabel="Step of first population zero",ylabel="Replicates",xlim=(0,100))
save(fig,"07_first_zero_timing")

f=read("fuel_share_replicate_summary")
g=f[f.window=="late_600_799"]
fig,ax=plt.subplots(figsize=(7,4))
summary=g.groupby("terminal_positive")[["mean_wood","mean_coal"]].mean().reindex([False,True])
x=np.arange(len(summary))
for pos,col,label in [(-.18,"mean_wood","Wood"),(.18,"mean_coal","Coal")]:
    ax.bar(x+pos,summary[col],width=.34,label=label)
ax.set(xticks=x,xticklabels=["Terminal zero","Terminal positive"],ylabel="Mean non-doll fuel (FU/update)")
ax.legend(frameon=False)
save(fig,"08_fuel_procurement_by_terminal_population")

fig,ax=plt.subplots(figsize=(7,4))
x=g.zero_fuel_updates/200
ax.scatter(x,g.saved_share,s=10,alpha=.3,label="Stored (zero convention)")
ax.scatter(x,g.defined_share,s=8,alpha=.4,label="Positive denominator")
ax.set(xlabel="Fraction of late updates with zero non-doll fuel",ylabel="Mean non-doll coal share")
ax.legend(frameon=False)
save(fig,"09_coal_share_denominator")

cross=read("cross_experiment_extinction_summary")
cross=cross.groupby("experiment")[["terminal_all_zero","terminal_non_doll_zero","comparisons"]].sum(min_count=1)
cross.loc["T1"]=[r.all_terminal_zero.sum(),r.non_doll_terminal_zero.sum(),len(r)]
cross=cross.sort_index()
fig,ax=plt.subplots(figsize=(9,4))
for j,(metric,label) in enumerate(zip(["terminal_all_zero","terminal_non_doll_zero"],labels)):
    for i,(task,h) in enumerate(cross.iterrows()):
        k=h[metric]; n=h.comparisons
        ax.scatter(i+(j-.5)*.24,k/n if pd.notna(k) else -.014,color=["#345a80","#a4494c"][j],
                   marker="o" if pd.notna(k) else "x",label=label if i==0 else None)
ax.set(xticks=range(len(cross)),xticklabels=[f"{t} (partial)" if t=="T6" else t for t in cross.index],ylabel="Terminal population zero fraction",
       ylim=(-.025,.08),title="Experiment-specific comparisons (× = unavailable)")
ax.legend(frameon=False)
save(fig,"10_cross_experiment_comparison")
