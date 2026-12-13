"""Generate Japanese reports from observed pilot and gate tables."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import ci

HERE=Path(__file__).resolve().parents[1]
gate=json.loads((HERE/"gate_results.json").read_text())
meta=json.loads((HERE/"pilot_experiment_metadata.json").read_text())
checks=pd.DataFrame(gate["checks"])
summary=pd.read_csv(HERE/"pilot_results_summary.csv")
runs=pd.read_csv(HERE/"replicate_level_summary.csv")
changes=pd.read_csv(HERE/"paired_effect_summary.csv")
threshold=pd.read_csv(HERE/"threshold_crossings.csv")
ext=pd.read_csv(HERE/"extinction_summary.csv")
conv=pd.read_csv(HERE/"convergence_diagnostics.csv")
audit=pd.read_csv(HERE/"resource_audit.csv")
dec=pd.read_csv(HERE/"forest_resource_decomposition.csv")
init=pd.read_csv(HERE/"initial_state_diagnostics.csv")
conditions=pd.read_csv(HERE/"pilot_conditions.csv")
assert len(runs)==600 and len(init)==4800
assert len(checks)==45
assert gate["serial_parallel_equal"]


def save(name,body):
    (HERE/(name+".md")).write_text(body.strip()+"\n",encoding="utf-8")


def fmt(x,places=3):
    return f"{x:.{places}f}" if pd.notna(x) else "未定義"


def table(header,rows):
    lines=[header,["---"]*len(header),*rows]
    return "\n".join("| "+" | ".join(str(x) for x in row)+" |" for row in lines)


def gate_table(test):
    return table(["条件","rho","シード","既存CSV SHA-256"],
                 [(r.condition,r.rho,r.seed,f"`{r.sha256}`")
                  for r in checks[checks.test==test].itertuples()])


save("backward_compatibility_report",f"""# 後方互換性検証

合格。同一パラメータとPython・NumPy・Mesaへの同一実効シードを使い、800ステップと初期行を含む既存CSVをバイト比較した。条件food_02（高）、food_06（低）、food_09（中間）、各シード1～3。Python {meta['runtime']['python']}、Mesa {meta['runtime']['libraries']['mesa']}。ベース版は保存した必要ソースのみから再実行した。

## v0.2 対 v0.4（rho 1.0、食料初期化False）

{gate_table('v02')}

## v0.3 対 v0.4（rho 1.0、食料初期化True）

{gate_table('v03')}

いずれも全行・全列一致。比較元に未対応のrhoは渡していない。 [検証記録](gate_results.json)
""")

save("measurement_invariance_report",f"""# 追加計測の不変性検証

合格。food_02・food_06・food_09、それぞれシード1～3、rho 1.00・0.50・0.25、食料初期化Trueで、計測ON/OFFの既存CSVをバイト比較した。27組すべて全行・全列一致。観測は個体参照を処理フェーズ間に保持せず、乱数を消費しない。さらにfood_06・rho 0.50・シード1を、並列検証終了後にワーカー1本で再実行し、既存CSV、森林・燃料CSV、導入診断CSVすべてのハッシュが一致した。

{gate_table('observation')}

[検証記録](gate_results.json)
""")

max_res=audit.max_abs_residual.max()
max_rel=audit.max_relative_residual.max()
save("resource_balance_validation_report",f"""# 森林資源収支の検証

600反復×800更新Step＝480,000行で、森林資源収支、全員の薪調達量との一致、全土地型のセル数、森林在庫の非負・上限を検査し合格。収支残差の最大絶対値は {max_res:.3e} FU、許容誤差に対する比の最大は {max_rel:.3e}。許容誤差の式と測定順序は[仕様](model_specification.md)を参照。

採取は森林セルの採取前後差と各人間の調達実績で二重照合し、doll・期中に死亡した個体を含めた。Gは通常回復、Jは新規森林の最初の満額化、I/Oは型変更時点での流出入。Forestを経由する強制耕地化はイベントごとに記録する。[反復別監査](resource_audit.csv) · [残差図](figures/10_resource_balance.png)
""")

perf=[]
for r in checks[checks.test=="observation"].itertuples():
    on,off=[json.loads((HERE/name/"run.json").read_text()) for name in (r.first,r.second)]
    perf.append(dict(experiment=r.condition,rho=r.rho,seed=r.seed,
                     on_seconds=on["seconds"],off_seconds=off["seconds"],
                     time_ratio=on["seconds"]/off["seconds"],
                     on_rss=on["peak_rss_bytes"],off_rss=off["peak_rss_bytes"],
                     extra_bytes=sum((HERE/r.first/f).stat().st_size for f in ("forest.csv","introduction.csv"))))
perf=pd.DataFrame(perf)
perf.to_csv(HERE/"performance_benchmark.csv",index=False)
save("performance_benchmark_report",f"""# 性能ベンチマーク

Mac、論理CPU数{meta['cpu_count']}、物理メモリ64 GiB。環境確認時の利用可能メモリは約30 GiB。各数値ライブラリの内部スレッドは1、4並列。観測ON/OFF検証27組をベンチマークとして用いた。条件・シードは対応するが、実行中のCPU負荷は一定ではない。

| 指標 | 実測 |
|---|---:|
| 観測OFF中央値 | {perf.off_seconds.median():.2f} 秒/反復 |
| 観測ON中央値 | {perf.on_seconds.median():.2f} 秒/反復 |
| 対応時間比の中央値 | {perf.time_ratio.median():.2f} 倍 |
| 検証の最大RSS OFF / ON | {perf.off_rss.max()/2**20:.1f} / {perf.on_rss.max()/2**20:.1f} MiB |
| 観測CSV追加量の中央値 | {perf.extra_bytes.median()/2**10:.1f} KiB/反復 |
| パイロット所要時間 | {meta['elapsed_seconds']/60:.1f} 分 |
| パイロット最大RSS | {audit.rss_bytes.max()/2**20:.1f} MiB |
| パイロット全CSV合計 | {audit.output_bytes.sum()/2**20:.1f} MiB |

観測の追加コストには期中の森林状態走査、調達実績の集約、別CSVの保存を含む。600本のうち{len(meta['reused_new_v04_gate_runs'])}本は今回の検証で生成したv0.4観測ONを再利用した。[対応測定](performance_benchmark.csv) · [反復別監査](resource_audit.csv)
""")

levels=(1.,.9,.75,.5,.25)
coal=summary[summary.variable=="coal_share_pct"]
effect=changes[changes.variable=="coal_share_pct"]
cross=threshold[threshold.crosses]
uncertainty=int(threshold.uncertain.sum())
shapes=[]
adj=[]
for name,d in runs.groupby("experiment"):
    wide=d.pivot(index="seed",columns="rho",values="coal_share_pct")
    means=wide.mean().reindex(levels)
    differences=np.diff(means)
    for a,b in zip(levels,levels[1:]):
        adj.append(dict(experiment=name,from_rho=a,to_rho=b,**ci(wide[b]-wide[a])))
    if not np.isfinite(means).all():
        shape="欠測"
    elif means.max()-means.min()<2:
        shape="変動幅2 pp未満"
    elif (differences>=0).all():
        shape="平均値は上昇方向"
    elif (differences<=0).all():
        shape="平均値は低下方向"
    else:
        shape="平均値は非単調"
    shapes.append(dict(experiment=name,classification=shape,spread=means.max()-means.min()))
shapes=pd.DataFrame(shapes)
pd.DataFrame(adj).to_csv(HERE/"adjacent_rate_differences.csv",index=False)
shapes.to_csv(HERE/"response_shapes.csv",index=False)

extinction=ext.groupby("population_definition")[["before_mine","after_mine","last_zero","reappeared"]].sum()
peak=conv.groupby(["experiment","rho","variable"]).change.agg(lambda x: x.abs().mean())
trend=conv.groupby(["experiment","rho","variable"],as_index=False).change.agg(list)
late_rows=[]
for rec in trend.itertuples():
    late_rows.append(dict(experiment=rec.experiment,rho=rec.rho,variable=rec.variable,**ci(rec.change)))
late=pd.DataFrame(late_rows)
late.to_csv(HERE/"convergence_group_summary.csv",index=False)
dec_group=dec.groupby(["experiment","rho"],as_index=False).agg(
    n=("seed","size"), mean_area=("area_effect","mean"),mean_capacity=("capacity_effect","mean"),
    mean_total=("stock_difference_all","mean"),omitted=("omitted_steps","sum"))
dec_group.to_csv(HERE/"forest_decomposition_group_summary.csv",index=False)
intro_unique=init.drop_duplicates(["experiment","rho","seed"])
intro_groups=intro_unique.groupby("rho")[["pre_population","pre_forests","pre_farms","pre_waste"]].mean()
main_rho=changes[changes.rho==.25].pivot(index="experiment",columns="variable",values="mean")
main=coal.pivot(index="experiment",columns="rho",values="mean")
sharename="coal_share_pct"
margin=(effect.low<0)&(effect.high>0)
pop=changes[(changes.variable=="population")&(changes.rho==.25)]
rate25=effect[effect.rho==.25]
count_up=int((rate25.low>0).sum())
count_down=int((rate25.high<0).sum())
absolute=dec_group[dec_group.rho==.25]
forest=main_rho["forest"]
capacity=main_rho["forest_capacity_mean"]
cross_context=table(["条件","rho","閾値%","基準%","処置%","いずれかの95%区間が閾値を含む"],
                    [(r.experiment,r.rho,r.threshold_pct,fmt(r.control),fmt(r.treatment),"該当" if r.uncertain else "なし")
                     for r in cross.itertuples()]) if len(cross) else "該当なし。"
convergence_summary=table(["指標","条件×rhoでの最大絶対平均変化","95%区間が0を含まない組数"],
    [(k,fmt(g["mean"].abs().max()),int(((g.low>0)|(g.high<0)).sum())) for k,g in late.groupby("variable")])
shape_counts="、".join(f"{k} {v}条件" for k,v in shapes.classification.value_counts().items())
lim=(f"rho 0.25の基準差は{fmt(rate25['mean'].min())}～{fmt(rate25['mean'].max())} pp。"
     f"対応95%区間が正の側のみは{count_up}条件、負の側のみは{count_down}条件。")
ext_line=(f"期末の最終人口ゼロは非doll {extinction.loc['population','last_zero']}反復、"
          f"doll込み {extinction.loc['population_with_doll','last_zero']}反復。")
area_line=(f"rho 0.25では、森林セル数の点推定差は{fmt(forest.min())}～{fmt(forest.max())}セル、"
           f"セル当たり供給能力は{fmt(capacity.min())}～{fmt(capacity.max())} FU/セル。")
pop_line=f"rho 0.25の人口平均差は{fmt(pop['mean'].min())}～{fmt(pop['mean'].max())}。"
coal_undefined=int(runs.coal_share_pct.isna().sum())
late_part=int((runs.coal_share_pct_undefined_steps>0).sum())
figs=sorted((HERE/"figures").glob("*.png"))
assert len(figs)==10

save("statistical_analysis_report",f"""# 森林再生制約パイロットの統計分析

## 設定と推定方法

v0.3の条件CSVをそのまま使用した。12条件×5水準×20シード＝600反復。食料初期化は全水準True、突然変異率0.05、800ステップ。各指標を更新後Step 600～799で時間平均し、反復平均を集計単位とした。群平均・同一シード差の95%区間はt区間。区間には多重比較補正をしていない。初期シードを揃え、分岐後の乱数消費の一致は仮定しない。

総燃料量0では石炭依存率を空欄とした。定義されたStepで反復平均を算出し、全200ステップが未定義の場合は反復平均も空欄とした。終盤に未定義Stepを含む反復は{late_part}件、全200 Step未定義は{coal_undefined}件。対応差は両群で平均が定義されたシードを使った。人口・土地セル数は期末、燃料量・需要・費用は期中実績全員集計を主要分析に併記し、期末非doll燃料量も別の指標として保存した。欠損、未定義、有効数は[条件別統計](pilot_results_summary.csv)を参照。

## 石炭依存率と人口

{lim} {pop_line} 5水準の点推定の形は{shape_counts}。変動幅2 ppは記述上の目安。全条件に共通する単調な効果は仮定しない。隣接水準の差と区間を別に示し、標本平均の順序だけで母平均の単調性を断定しない。

{table(["条件","1.00","0.90","0.75","0.50","0.25","rho 0.25差 pp","人口差","石炭量差","薪量差"],
        [(name,*[fmt(row[r]) for r in levels],fmt(main_rho.loc[name,sharename]),
          fmt(main_rho.loc[name,"population"]),fmt(main_rho.loc[name,"coal"]),fmt(main_rho.loc[name,"wood"]))
         for name,row in main.iterrows()])}

石炭依存率の上昇と石炭の実調達量の増加は別の結果になり得る。人口、実調達量、燃料需要、充足率の対応差も保存した。[対応差](paired_effect_summary.csv) · [シード別差](paired_differences.csv) · [隣接水準差](adjacent_rate_differences.csv) · [平均の形](response_shapes.csv)

## 閾値

群平均が20・40・60・80%をまたいだのは{len(cross)}組。候補全比較のうち、基準・処置いずれかの95%区間が閾値を含むか区間が未定義のものは{uncertainty}組。群平均の比較からFigure 7全域の境界移動は推定できない。

{cross_context}

## 森林資源と土地利用

{area_line} `W=A×f` と、同一シード・同時点での対称分解の恒等式を検査した。どちらかの森林数が0なら平均fは未定義とし、分解から除外した。除外の延べStep数は{int(dec.omitted_steps.sum())}。全Stepでの総在庫差も別列に残した。この分解は会計的寄与で、独立した因果効果を識別しない。

rho 0.25の条件別点推定で、面積寄与は{fmt(absolute.mean_area.min())}～{fmt(absolute.mean_area.max())} FU、セル当たり寄与は{fmt(absolute.mean_capacity.min())}～{fmt(absolute.mean_capacity.max())} FU。既存の土地利用転換機構はルールとして維持され、土地数と森林当たり在庫の両方が変化し得る。どちらの機構が石炭依存の変化を媒介したかは、パイロットの会計分解では特定できない。森林から耕地への転換数と薪・石炭量は同じ反復で保存している。[分解](forest_resource_decomposition.csv) · [条件別分解](forest_decomposition_group_summary.csv)

## 石炭導入・絶滅

導入時の初回食料ゼロは{int(init.removed_zero_food.sum())}体。導入前の土地・人口と導入後の生存は別の時点で記録した。正の食料を得ても燃料不足で死亡した新規dollは{int(init.death_fuel_shortage.sum())}体。[導入診断](initial_state_diagnostics.csv)

{table(["rho","導入前人口","森林","耕地","荒廃地"],
        [(rho,*[fmt(x) for x in values]) for rho,values in intro_groups.iterrows()])}

{ext_line} 初期状態行は食料計算前のため除き、更新後Stepで最初のゼロ、導入前・後、最終ゼロ、ゼロ後に正へ戻る事象を2種類の人口定義で集計した。一時ゼロと最後までゼロは併存し得る。[絶滅集計](extinction_summary.csv) · [時点別記録](extinction_replicates.csv)

{table(["人口定義","導入前ゼロ","導入後ゼロ","Step 799ゼロ","ゼロ後に再出現"],[(k,*v) for k,v in extinction.iterrows()])}

## 800ステップの診断

Step 400～599と600～799を各反復で比較した。正値は後半の平均増加。以下の最大値は、各条件×rhoの平均変化の絶対値であり、最も変化の大きい群を表す。差の持続や図の傾向は条件別に検討し、800ステップでの収束を一律には認定しない。群内で未定義Stepがある場合は分母が異なる。[反復別診断](convergence_diagnostics.csv) · [群別診断](convergence_group_summary.csv)

{convergence_summary}

## 図

{chr(10).join(f"- [{p.stem}](figures/{p.name})" for p in figs)}

代表時系列は事前に互換性用として選んだ高（food_02）、低（food_06）、中間（food_09）を使用した。ほかの図は12条件すべてを表示する。
""")

save("research_management_summary",f"""# 研究管理向け要約

1. **実装。** 継続森林の採取後在庫にrho×最大薪量を加え、上限を適用。rho 1.0は従来の満額代入。
2. **新規森林。** 復帰直後は従来の在庫。次の資源更新のみrhoによらず満額とし、満額化前の転換でフラグを消去。
3. **互換性。** v0.2とFalse、v0.3とTrueが各9組の800ステップ既存CSVでバイト一致。
4. **計測。** 27組のON/OFF既存CSVおよび代表1組の直列・並列出力が一致。
5. **収支。** 480,000更新Stepで合格。最大絶対残差は{max_res:.3e} FU。
6. **性能。** 4並列、観測ON/OFFの時間比中央値{perf.time_ratio.median():.2f}。最大RSS {audit.rss_bytes.max()/2**20:.1f} MiB/反復。
7. **石炭依存率。** {lim}
8. **人口。** {pop_line}
9. **森林資源。** {area_line} 面積とセル当たり在庫の寄与は会計分解。
10. **非単調性。** {shape_counts}。真の応答の単調性には不確実性が残る。
11. **閾値。** 基準群と再生制約群の点推定が閾値をまたいだのは{len(cross)}組。条件別区間と併記した。
12. **絶滅。** {ext_line} 初回、導入前後、再出現を別に記録。
13. **収束性。** Step 400～599と600～799を対照。800ステップで一律に収束したとは判断できない。
14. **本計算前の課題。** 閾値付近と後半の変化が残る条件を優先し、反復精度と期間感度を確認する。感度設定のrhoを歴史的な較正値として扱わない。
15. **推奨設計。** rho 1.0・食料初期化Trueを基準に同一シードで比較。層別して閾値の近傍と両側を含め、追加するシード数は必要な対応差の区間幅に基づき決定する。パイロット外のFigure 7の境界移動は未推定。既存結果は既存仕様として保存する。

[統計分析](statistical_analysis_report.md) · [モデル仕様](model_specification.md) · [互換性](backward_compatibility_report.md) · [計測](measurement_invariance_report.md) · [収支](resource_balance_validation_report.md) · [性能](performance_benchmark_report.md)
""")
