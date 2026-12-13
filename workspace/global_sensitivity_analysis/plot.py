"""T8-001 manuscript candidates and diagnostic figures from exported data."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis import FACTORS, RESPONSES, TERMS, OUT

LABELS = ["Coal share", "Population", "Coal procured", "Share ≥ 10%", "Share ≥ 50%", "Share ≥ 80%"]
COLORS = ["#2b6086", "#367d64", "#c47623", "#8765a1", "#a74051", "#54a1aa", "#495364", "#aeb7bf"]
NAMES = dict(zip(RESPONSES, LABELS))
FRACTIONS = ["coal_share","ge10","ge50","ge80"]
CANDIDATES = {1,2,3,4,5,6,7,8,15,16}
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"savefig.bbox":"tight"})


def read(name):
    return pd.read_csv(OUT / f"{name}.csv")


def finish(fig, number, name):
    path = OUT / "figures" / ("manuscript_candidates" if number in CANDIDATES else "diagnostics")
    path.mkdir(parents=True,exist_ok=True)
    for ext in ("pdf","png"):
        fig.savefig(path / f"{number:02}_{name}.{ext}",dpi=145)
    plt.close(fig)


def grouped(ax,labels,data,legend):
    x=np.arange(len(labels))
    width=.8/len(data)
    for i,(values,name) in enumerate(zip(data,legend)):
        ax.bar(x+(i-(len(data)-1)/2)*width,values,width,label=name,color=COLORS[i])
    ax.set_xticks(x,labels)
    ax.set_ylim(0,1)


def index_panels(number,name,table,responses):
    fig,axes=plt.subplots(1,len(responses),figsize=(3.8*len(responses),3),sharey=True,layout="constrained")
    for ax,r in zip(axes,responses):
        row=table.loc[r]
        grouped(ax,FACTORS,[row[["S_"+p for p in FACTORS]], row[["ST_"+p for p in FACTORS]]],["First order","Total effect"])
        ax.set_title(NAMES[r])
    axes[0].set_ylabel("Sobol-type index")
    axes[-1].legend(frameon=False)
    finish(fig,number,name)


def scenario_panels(number,name,table,regions):
    fig,axes=plt.subplots(2,3,figsize=(12,6.7),sharey=True,layout="constrained")
    for ax,r in zip(axes.flat,RESPONSES):
        part=table[table.response==r].set_index("distribution").loc[regions]
        x=np.arange(len(regions))
        for i,p in enumerate(FACTORS):
            ax.plot(x,part[f"ST_{p}"],"o-",color=COLORS[i],label=p+" total")
            ax.plot(x,part[f"S_{p}"],".--",color=COLORS[i],label=p+" first")
        ax.plot(x,part.interaction_share,":",color=COLORS[6],label="Interaction share")
        ax.plot(x,part.stochastic_share,"x-",color=COLORS[7],label="Stochastic share of total")
        ax.set_xticks(x,[s.replace("_"," ") for s in regions],rotation=25,ha="right")
        ax.set_ylim(0,1)
        ax.set_title(NAMES[r])
    axes[0,2].legend(ncol=2,fontsize=6,frameon=False)
    finish(fig,number,name)


def main():
    tab=read("response_variable_comparison").set_index("response")
    fig,ax=plt.subplots(figsize=(8,3))
    ax.barh(LABELS,tab.parameter_share,color=COLORS[0],label="Parameter variation")
    ax.barh(LABELS,tab.stochastic_share,left=tab.parameter_share,color=COLORS[7],label="Within-condition variation")
    ax.set(xlim=(0,1),xlabel="Share of total variance")
    ax.legend(frameon=False,loc="lower center",bbox_to_anchor=(.5,1),ncol=2)
    finish(fig,1,"total_variance")
    for i,r in enumerate(RESPONSES[:3],2):
        fig,ax=plt.subplots(figsize=(7,3.2))
        bars=ax.barh([*TERMS,"Stochastic"],tab.loc[r,[*["total_share_"+u for u in TERMS],"stochastic_share"]],color=COLORS)
        ax.bar_label(bars,fmt="%.3f",padding=3)
        ax.set(xlim=(0,.55),xlabel="Share of total variance",title=NAMES[r])
        ax.invert_yaxis()
        finish(fig,i,"components_"+r)
    index_panels(5,"first_and_total",tab,RESPONSES[:3])
    fig,ax=plt.subplots(figsize=(9,3.5))
    grouped(ax,LABELS,[tab["S_"+u] for u in TERMS[3:]],TERMS[3:])
    ax.set_ylabel("Share of parameter variance")
    ax.legend(frameon=False,ncol=4)
    finish(fig,6,"interaction_shares")
    ci=read("bootstrap_confidence_intervals")
    fig,axes=plt.subplots(2,3,figsize=(11,7.3),sharex=True,layout="constrained")
    metrics=[f"S_{u}" for u in TERMS]+[f"ST_{p}" for p in FACTORS]
    for ax,r in zip(axes.flat,RESPONSES):
        s=ci[ci.response==r].set_index("metric").loc[metrics]
        y=np.arange(len(s))
        ax.hlines(y,s.lower,s.upper,color=COLORS[0])
        ax.plot(s.point,y,"o",ms=3,color=COLORS[4])
        ax.set(yticks=y,yticklabels=metrics,title=NAMES[r],xlim=(0,1))
        ax.set_ylim(len(y)-.5,-.5)
        ax.set_xlabel("Index and paired bootstrap 95% interval")
    finish(fig,7,"bootstrap_intervals")

    curves=read("main_effect_curves")
    pair=read("two_way_interaction_surfaces")
    conditional=read("conditional_effect_curves")
    triple=read("three_way_interaction_summary")
    for i,r in enumerate(RESPONSES):
        s=curves[curves.response==r]
        fig,axes=plt.subplots(1,3,figsize=(10,2.8),sharey=True,layout="constrained")
        for ax,p in zip(axes,FACTORS):
            a=s[s.factor==p]
            ax.fill_between(a.level,a.bootstrap_lower,a.bootstrap_upper,color=COLORS[4],alpha=.4,label="Pointwise 95% interval")
            ax.plot(a.level,a["mean"],"o-",color=COLORS[0],ms=3)
            ax.set_xlabel(p)
        axes[0].set_ylabel(NAMES[r])
        if r in FRACTIONS:
            axes[0].set_ylim(0, 1)
        axes[2].legend(frameon=False,fontsize=7)
        finish(fig,8,"marginal_"+r)

        s=pair[pair.response==r]
        for n,col in [(9,"mean"),(10,"interaction")]:
            fig,axes=plt.subplots(1,3,figsize=(10,3.3),layout="constrained")
            v=s[col].abs().max()
            if r in FRACTIONS:
                v=pair.loc[pair.response.isin(FRACTIONS), col].abs().max()
            bounds=((0,1) if r in FRACTIONS else (s[col].min(),s[col].max())) if n==9 else (-v,v)
            for ax,((p,q),a) in zip(axes,s.groupby(["first","second"],sort=False)):
                matrix=a.pivot(index="second_level",columns="first_level",values=col)
                im=ax.imshow(matrix,origin="lower",aspect="equal",vmin=bounds[0],vmax=bounds[1],
                             cmap="viridis" if n==9 else "RdBu_r")
                ax.set(xlabel=p,ylabel=q,xticks=[0,4,9],yticks=[0,4,9],
                       xticklabels=matrix.columns[[0,4,9]],yticklabels=matrix.index[[0,4,9]])
            fig.colorbar(im,ax=list(axes),shrink=.76,label=NAMES[r])
            fig.suptitle("Pairwise marginal mean" if n==9 else "Pure second-order interaction")
            finish(fig,n,col+"_"+r)

        s=conditional[conditional.response==r]
        fig,axes=plt.subplots(2,3,figsize=(11,6),sharey=True,layout="constrained")
        for ax,((p,q),a) in zip(axes.flat,s.groupby(["factor","given"],sort=False)):
            levels=sorted(a.given_level.unique())
            for j,level in enumerate(levels):
                b=a[a.given_level==level].sort_values("level")
                ax.plot(b.level,b["mean"],color=plt.cm.viridis(j/9),label=f"{level:g}")
            ax.set(xlabel=p,ylabel=NAMES[r],title=f"Given {q}")
            ax.legend(ncol=2,fontsize=6,frameon=False)
        if r in FRACTIONS:
            axes[0,0].set_ylim(0,1)
        finish(fig,11,"conditional_"+r)

        s=triple[triple.response==r]
        peaks=s.loc[s.groupby("pcf").interaction.apply(lambda x:x.abs().idxmax()),["pcf","interaction"]]
        strongest=peaks.loc[peaks.interaction.abs().idxmax(),"pcf"]
        fig,axes=plt.subplots(1,3,figsize=(10,3.3),layout="constrained")
        limit=(triple[triple.response.isin(FRACTIONS)] if r in FRACTIONS else s).interaction.abs().max()
        choices=[.5,5.,strongest]
        if strongest in (.5,5.):
            choices[-1]=2.5
        for ax,val in zip(axes,sorted(choices)):
            a=s[s.pcf==val].pivot(index="exc",columns="cr",values="interaction")
            im=ax.imshow(a,origin="lower",vmin=-limit,vmax=limit,cmap="RdBu_r")
            ax.set(xlabel="cr",ylabel="exc",title=f"pcf = {val:g}",xticks=[0,4,9],yticks=[0,4,9],
                   xticklabels=a.columns[[0,4,9]],yticklabels=a.index[[0,4,9]])
        fig.colorbar(im,ax=list(axes),shrink=.76,label=NAMES[r])
        fig.suptitle("Pure third-order interaction")
        finish(fig,17,"third_order_"+r)

    sub=read("replication_count_sensitivity")
    fig,axes=plt.subplots(2,3,figsize=(11,6),sharex=True,sharey=True,layout="constrained")
    for ax,r in zip(axes.flat,RESPONSES):
        s=sub[sub.response==r]
        for i,p in enumerate(FACTORS):
            ax.plot(s.n,s["ST_"+p],"o-",color=COLORS[i],label=p+" total")
            ax.plot(s.n,s["S_"+p],".--",color=COLORS[i],label=p+" first")
        ax.set(title=NAMES[r],xlabel="Replicates per condition",ylim=(0,1),xticks=[20,40,60,80,100])
    axes[0,2].legend(frameon=False,fontsize=7,ncol=2)
    finish(fig,12,"replication_count")
    dist=read("input_distribution_robustness")
    scenario_panels(13,"input_weights",dist,["uniform","half_endpoints","central"])
    scenario_panels(14,"subdomains",dist,[f"{p}_{d}" for p in FACTORS for d in ("low","high")])
    fig,axes=plt.subplots(2,3,figsize=(11,6),sharey=True,layout="constrained")
    for ax,r in zip(axes.flat,RESPONSES):
        row=tab.loc[r]
        grouped(ax,FACTORS,[row[["S_"+p for p in FACTORS]],row[["ST_"+p for p in FACTORS]]],["First order","Total effect"])
        ax.set_title(NAMES[r])
    axes[0,2].legend(frameon=False)
    finish(fig,15,"response_comparison")
    index_panels(16,"threshold_comparison",tab,RESPONSES[3:])
    (OUT/"plot_environment.txt").write_text(f"Matplotlib {matplotlib.__version__}\n")


if __name__=="__main__":
    main()
