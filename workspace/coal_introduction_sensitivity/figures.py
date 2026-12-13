"""Render twelve review figures from the summary tables."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
FIG=OUT/"figures"
FIG.mkdir(exist_ok=True)
font=Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf")
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"]=font_manager.FontProperties(fname=font).get_name()
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,
                     "axes.unicode_minus":False,"savefig.facecolor":"white","font.size":10})
NAVY="#163047"
MODES=("legacy","coal_only")
COLORS={"legacy":"#225a89","coal_only":"#ad4b17"}
LABELS={"legacy":"legacy（既存v0.4）","coal_only":"coal_only（新規v0.5）"}
SCOPES={"all_activity":"全活動","non_doll_activity":"非doll活動","non_doll_end":"期末非doll"}
CONDITIONS=("food_01","food_03","food_06","food_07","food_09","food_12")


def read(name):
    return pd.read_csv(OUT/f"{name}.csv")


def save(fig,filename):
    fig.savefig(FIG/f"{filename}.png",dpi=165,bbox_inches="tight",pad_inches=.25)
    plt.close(fig)


def layout(title, subtitle, shape=(2,3), size=(12,7.3)):
    fig, axes=plt.subplots(*shape,figsize=size,squeeze=False)
    fig.subplots_adjust(left=.08,right=.974,bottom=.14,top=.81,wspace=.31,hspace=.48)
    fig.suptitle(title,fontsize=19,color=NAVY,y=.968)
    fig.text(.5,.879 if size[1]<5 else .904,subtitle,ha="center",color="#42556a",fontsize=10)
    return fig,axes.flat


def mode_legend(fig, extra=()):
    lines=[Line2D([],[],color=COLORS[m],label=LABELS[m],lw=2) for m in MODES]
    fig.legend(handles=[*lines,*extra],loc="lower center",bbox_to_anchor=(.5,.018),ncol=5,frameon=False)


def comparison(dataset,metrics,title,ylabel,filename,factor=1,limits=None, subtitle=None):
    fig,axes=layout(title,subtitle or "6条件・各方式20反復 ／ Stepごとに有効反復を等重み平均")
    for ax,condition in zip(axes,CONDITIONS):
        for mode in MODES:
            view=dataset[(dataset.condition==condition)&(dataset["mode"]==mode)]
            assert len(view)==800 and view.Step.tolist()==list(range(800))
            for i,(column,label) in enumerate(metrics):
                ax.plot(view.Step,factor*view[column],lw=1.2,color=COLORS[mode],
                        linestyle=("-","--",":")[i])
        ax.set_title(condition,loc="left",color=NAVY)
        ax.set(xlabel="更新Step",ylabel=ylabel)
        if limits:
            ax.set_ylim(limits)
        ax.axvline(30,color="#8a98a5",lw=.75,alpha=.75)
        ax.grid(axis="y",alpha=.19)
    extra=[Line2D([],[],color="#52697e",linestyle=("-","--",":")[i],label=label)
           for i,(_,label) in enumerate(metrics)] if len(metrics)>1 else []
    mode_legend(fig,extra)
    save(fig,filename)


def event_plot():
    dataset=read("introduction_event_summary")
    fig,axes=layout("導入直前・イベント直後・更新末","6条件を等重みで集計 ／ legacyの直後は直接観測のない項目を空欄または範囲表示",
                    shape=(2,2),size=(11,7.2))
    phases=("before","after_event","end_step")
    for ax,(metric,label) in zip(axes,(("population_all","全人口（num合計）"),("farm","耕地セル数"),
                                      ("forest","森林セル数"),("K","潜在耕作可能セル数 K"))):
        for m in MODES:
            subset=dataset[dataset["mode"]==m]
            values=subset.groupby("phase")[metric].mean().reindex(phases)
            if mode_missing := (m=="legacy" and metric in ("farm","forest")):
                values.loc["after_event"]=np.nan
            ax.plot(range(3),values,color=COLORS[m],marker="o",lw=1.3)
            if mode_missing:
                after=subset[subset.phase=="after_event"]
                low, high=(after[f"{metric}_{suffix}"].mean() for suffix in ("min","max"))
                ax.vlines(1,low,high,color=COLORS[m],lw=4)
        ax.set_title(label,loc="left",color=NAVY)
        ax.set_xticks(range(3),["直前","直後","Step 30末"])
        ax.grid(axis="y",alpha=.22)
    mode_legend(fig)
    save(fig,"01_introduction_event")


def cumulative_plot(data,endpoint,title,filename):
    fig,axes=layout(title,
        "全活動指標 ／ 未到達も分母の20反復に含む" +
        (" ／ 確認時点は連続20更新の20番目" if endpoint=="sustained_confirm" else " ／ Step 30〜70を拡大" if endpoint=="onset" else ""))
    sub=data[(data.scope=="all_activity")&(data.endpoint==endpoint)]
    thresholds=(0,) if endpoint=="onset" else (20,50,80)
    for ax,c in zip(axes,CONDITIONS):
        for m in MODES:
            for i,p in enumerate(thresholds):
                v=sub[(sub.condition==c)&(sub["mode"]==m)&(sub.threshold_pp==p)]
                ax.step(v.Step,v.fraction*100,where="post",color=COLORS[m],linestyle=("-","--",":")[i],lw=1.3)
        ax.set(title=c,xlabel="更新Step",ylabel="累積割合 (%)",ylim=(-3,103),xlim=(30,70) if endpoint=="onset" else (30,799))
        ax.grid(axis="y",alpha=.18)
    extra=() if endpoint=="onset" else [Line2D([],[],color="#52697e",linestyle=s,label=f"{p}%")
                                        for s,p in zip(("-","--",":"),thresholds)]
    mode_legend(fig,extra)
    save(fig,filename)


def paired(effect, columns, title, unit, filename, factor=1):
    fig,axes=layout(title,"coal_only − legacy ／ 同一条件・シード20組の対応差、点は平均・線は95%信頼区間",
                    shape=(1,len(columns)),size=(5.7*len(columns)+1,4.8))
    for ax,(metric,label) in zip(axes,columns):
        data=effect[effect.metric==metric].set_index("condition").reindex(CONDITIONS)
        x=data["mean"].to_numpy()*factor
        y=np.arange(len(data))[::-1]
        ax.axvline(0,color="#8595a3",lw=.9)
        ax.errorbar(x,y,xerr=[np.maximum(0,(data["mean"]-data.ci_low).to_numpy()*factor),
                              np.maximum(0,(data.ci_high-data["mean"]).to_numpy()*factor)],
                    fmt="o",color=NAVY,capsize=3)
        ax.set(yticks=y,yticklabels=CONDITIONS,xlabel=unit,title=label)
        ax.grid(axis="x",alpha=.2)
    save(fig,filename)


def accounting(data):
    fig,axes=layout("石炭依存率の集計方法による違い","終盤Step 600〜799 ／ 反復平均を条件・方式ごとに等重みで集計",
                    shape=(1,2),size=(12,4.8))
    x=np.arange(6)
    for ax,m in zip(axes,MODES):
        for i,(scope,label) in enumerate(SCOPES.items()):
            d=data[(data["mode"]==m)&(data.metric==scope+"_share")].set_index("condition").reindex(CONDITIONS)
            ax.bar(x+(i-1)*.23,d["mean"]*100,width=.22,label=label,color=("#24587e","#d79e60","#83a49b")[i])
        ax.set(title=LABELS[m],ylabel="終盤平均 (%)",xticks=x,xticklabels=CONDITIONS,ylim=(0,105))
        ax.grid(axis="y",alpha=.18)
    handles,labels=fig.axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,-.001),frameon=False,ncol=3)
    save(fig,"11_accounting_scopes")


def convergence(data):
    fig,axes=layout("終盤の区間差による収束性診断","Step 700〜799平均 − Step 600〜699平均 ／ 反復内差の平均と95%信頼区間",
                    size=(12,7.1))
    metrics=(("all_activity_share","全活動石炭依存率 (pp)",100),("population_all","全人口",1),
             ("farm","耕地セル数",1),("forest","森林セル数",1),("wood_stock","薪在庫",1))
    for ax,(metric,label,factor) in zip(axes,metrics):
        ax.axvline(0,color="#8595a3",lw=.85)
        for i,m in enumerate(MODES):
            v=data[(data.metric==metric)&(data["mode"]==m)].set_index("condition").reindex(CONDITIONS)
            y=np.arange(6)[::-1]+(.13 if i==0 else -.13)
            ax.errorbar(v["mean"]*factor,y,xerr=[np.maximum(0,(v["mean"]-v.ci_low)*factor),
                        np.maximum(0,(v.ci_high-v["mean"])*factor)],fmt="o",markersize=4,color=COLORS[m],capsize=2)
        ax.set(yticks=np.arange(6)[::-1],yticklabels=CONDITIONS,title=label)
        ax.grid(axis="x",alpha=.17)
    fig.axes[-1].axis("off")
    mode_legend(fig)
    save(fig,"12_convergence")


def main():
    ts=read("mean_time_series")
    ca=read("cumulative_attainment")
    event_plot()
    comparison(ts,[("all_activity_share","全活動")],"石炭依存率の時系列","石炭依存率 (%)","02_coal_share",100,(-2,102))
    comparison(ts,[("population_all","全人口"),("population_non_doll","非doll人口")],
               "全人口と非doll人口","人口（num合計）","03_population")
    comparison(ts,[("all_activity_wood","薪"),("all_activity_coal","石炭")],
               "薪と石炭の実調達","調達量（モデル単位）","04_fuel")
    comparison(ts,[("farm","耕地"),("forest","森林")],"耕地と森林の推移","セル数","05_land")
    cumulative_plot(ca,"onset","石炭調達開始の累積割合","06_onset")
    cumulative_plot(ca,"first","石炭依存率の初回閾値到達","07_thresholds")
    cumulative_plot(ca,"sustained_confirm","石炭依存率の20更新連続到達","08_sustained")
    effects=read("paired_effect_summary")
    paired(effects,[("all_activity_share","全活動石炭依存率")],"終盤平均石炭依存率の対応差","差 (pp)","09_paired_coal",100)
    paired(effects,[("population_all","全人口"),("population_non_doll","非doll人口")],
           "終盤平均人口の対応差","差（num合計）","10_paired_population")
    accounting(read("pilot_results_summary"))
    convergence(read("convergence_diagnostics"))


if __name__=="__main__":
    main()
