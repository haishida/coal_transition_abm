"""Generate Japanese reports and verify the submission ZIP against its sources."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import pandas as pd

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent / "energy_accounting_sensitivity_review_package.zip"

def save(name, text):
    (HERE / f"{name}.md").write_text(text.rstrip()+"\n", encoding="utf-8")

def read(name):
    return pd.read_csv(HERE / f"{name}.csv")

def main():
    meta = json.loads((HERE/"execution_metadata.json").read_text())
    assert meta["status"] == "complete"
    runs = read("replicate_level_summary")
    sums = read("pilot_results_summary")
    beta = read("beta_relationships")
    extrema = read("extinction_summary")
    pairs = read("paired_effect_summary")
    effects = read("factorial_simple_effects")
    thresholds = read("threshold_crossings")
    conv = read("convergence_diagnostics")
    state = read("initial_state_diagnostics")
    coal = sums[sums.metric == "coal_share_pct"]
    paired_coal = pairs[pairs.metric == "coal_share_pct"]
    assert len(runs) == 2160 and len(coal) == 108 and len(paired_coal) == 96
    undefined = int((~runs.coal_share_valid).sum())
    undefined_steps = int(runs.coal_share_pct_undefined_steps.sum())
    crosses = thresholds[thresholds.crosses == True]
    crossing_rows = len(crosses)
    crossing_cells = len(crosses[["condition","level"]].drop_duplicates())
    uncertain = int((crosses.uncertain == True).sum())
    end_ext = runs.last_zero_all.sum()
    end_nondoll = runs.last_zero_non_doll.sum()
    support = paired_coal[(paired_coal.low > 0) | (paired_coal.high < 0)]
    conv_counts = conv.groupby("metric").agg(shifts=("detectable_shift","sum"),
                                              missing=("insufficient_data","sum"))
    candidates = conv[conv.extension_candidate][["condition","level"]].drop_duplicates()
    phis = []
    for key,label in (("coal_share_pct","石炭依存率（%）"),("population","非doll人口"),
                      ("extinction_rate","Step 799の全人口ゼロ率（%）"),("coal","石炭実調達（FU）"),
                      ("total_fuel","総燃料調達（FU）")):
        wide = beta.pivot(index="condition",columns="beta",values=key)
        scale = 100 if key == "extinction_rate" else 1
        delta = (wide[.39]-wide[.05])*scale
        subset = delta.dropna()
        phis.append(f"| {label} | {len(subset)}/12 | {int((subset>0).sum())} | {int((subset<0).sum())} | "
                    f"{subset.min():.3f} 〜 {subset.max():.3f} |" if len(subset) else
                    f"| {label} | 0/12 | 0 | 0 | 未定義 |")
    factor_lines = []
    for factor,label in (("bmr","身体維持"),("ex_cost_Food","食料費")):
        for metric in ("coal_share_pct","population","coal","total_fuel","last_zero_all"):
            rows = effects[(effects.factor == factor)&(effects.metric == metric)]
            up = int((rows.low > 0).sum())
            down = int((rows.high < 0).sum())
            factor_lines.append(f"| {label} | {metric} | {int((rows.n>0).sum())}/{len(rows)} | {up} | {down} |")
    incidence = extrema[extrema.population_definition == "population_with_doll"].groupby("event").events.sum()
    missing_conv = int(conv.insufficient_data.sum())
    population_span = f"{beta.population.min():.3f}〜{beta.population.max():.3f}"
    save("statistical_analysis_report", f"""# エネルギー収支感度パイロットの統計分析

108条件×20反復の全2,160反復。基準240反復は森林再生パイロットと同じデータを再利用。時系列の期末記録にはStep 0〜799を使い、model.csv冒頭の初期状態行は除いた。主要統計はStep 600〜799の反復内平均を同じ重みで要約する。平均・標準偏差・標準誤差・t型95%区間・中央値・最小・最大を指標別に保存した。条件・シードをそろえた対応差の区間もt型。欠測を補完せず、有効件数を併記した。 [条件別統計](pilot_results_summary.csv) · [反復別統計](replicate_level_summary.csv) · [対応差](paired_differences.csv)

## 石炭依存率と基準差

期末非dollの石炭取得量÷総燃料取得量を使用。総燃料ゼロのStepは未定義とし、期末薪依存の0%と区別した。主要期間の432,000観測Stepのうち{undefined_steps:,}が未定義で、全Stepが未定義の反復は{undefined:,}件。有効な条件別反復数は{coal.n.min()}〜{coal.n.max()}。非基準96セル中{int((paired_coal.n>0).sum())}セルで対応差を算出でき、{len(support)}セルで対応95%区間が0を含まなかった。閾値20・40・60・80%の横断は{crossing_cells}セル・{crossing_rows}件。そのうち{uncertain}件では少なくとも片側の95%区間が閾値を含むか区間を推定できなかった。閾値表には比較不能も記録した。 [対応区間](paired_effect_summary.csv) · [閾値](threshold_crossings.csv)

## βによる変化

表は同じ立地条件でβ=0.39の群平均からβ=0.05の群平均を引いた結果。両端で定義できる条件を集計した。石炭依存率・絶滅率の差の単位はpp。比較の分母は指標と立地条件で異なり得る。中間水準を含む全9点の群平均は別表に収録。

| 指標 | 比較可能 | 増加 | 減少 | 差の範囲 |
|---|---:|---:|---:|---:|
{chr(10).join(phis)}

全条件の平均人口の範囲は{population_span}。今回の9水準は全て異なるβを持つ。これらの結果から等βの条件での軌跡一致は判断できない。 [βと主要指標](beta_relationships.csv)

## 身体維持と食料費の単純効果

同一立地・同一シードで他方の係数を固定した。身体維持はbmr=0.75との比較、食料費はex_cost_Food=0.02との比較。両方向の水準が含まれる。区間が正・負の件数は水準別の差の存在を記述するもので、方向別に読むにはcsvのvalueとreferenceを参照。水準幅が異なるため、件数を単位変化当たりの感度比較には用いない。

| 要因 | 指標 | 比較可能 | 区間が正 | 区間が負 |
|---|---|---:|---:|---:|
{chr(10).join(factor_lines)}

[単純効果の全結果](factorial_simple_effects.csv)

## 絶滅と外生的な再出現

全Human人口相当値と非doll人口を分けた。Step末の人口ゼロを記録し、初回ゼロと再出現を判定した。全人口における導入前（0〜29）のゼロは{incidence.before_mine}反復、導入Step 30末のゼロは{incidence.intro_zero}反復、導入後（31〜799）のゼロは{incidence.after_mine}反復、ゼロ後の正人口は{incidence.reappeared}反復。Step 799の人口ゼロは全人口{end_ext}反復、非doll{end_nondoll}反復。Step 30の新規doll供給は既存モデルの外生処理として初期状態表に独立記録した。外生加入は計{int(state.introduction_added.sum()):,}体、そのうち導入Step末に残ったのは{int(state.introduction_survived.sum()):,}体。各イベントの条件別比率にWilson 95%区間を付した。 [絶滅率](extinction_summary.csv) · [絶滅判定](extinction_replicates.csv) · [導入前後](initial_state_diagnostics.csv)

## 収束性

同一反復のStep 700〜799平均との差を600〜699に対して算出。対応95%区間が0を含まないセルは石炭依存率{int(conv_counts.loc['coal_share_pct','shifts'])}、非doll人口{int(conv_counts.loc['population','shifts'])}、薪在庫{int(conv_counts.loc['stock','shifts'])}。いずれかに該当する{len(candidates)}条件を延長検討候補とした。{missing_conv}件の条件×指標では有効な差が2件未満。残るセルにはこの比較で系統的なシフトを検出しなかったものが含まれる。2区間の差のみで長期安定性を保証できない。 [条件別診断](convergence_diagnostics.csv)

## 計測範囲

採取時点の実調達、需要、充足率、費用は全個体の既存観測を使用し、死亡・競争で後から除去される個体も含む。期末人口と石炭依存率は主に非doll。残存MEUは既存の観測で取得できない。石炭在庫差から作る累積採掘量は調達量の代用から除外した。 [統計定義](statistics_definition.csv)

## 図表

各図内の立地パネル間で軸・色尺度を統一。石炭依存率の未定義セルは灰色のNAで、定義済み0%と区別した。対応図の未定義値はNA。図はPNG・PDF両形式。

- 水準別ヒートマップ [石炭依存率](figures/01_coal_share_heatmaps.pdf) · [人口](figures/02_population_heatmaps.pdf) · [人口ゼロ率](figures/03_extinction_heatmaps.pdf)
- βとの関係 [石炭依存率](figures/04_beta_coal_share.pdf) · [人口](figures/05_beta_population.pdf)
- 追加比較 [基準への対応差](figures/06_coal_share_paired.pdf) · [燃料調達量](figures/07_fuel_procurement.pdf) · [導入前の状態](figures/08_pre_introduction.pdf) · [収束性](figures/09_convergence.pdf)

""")
    save("execution_report", f"""# 実行報告

- 開始 {meta['started']}
- 完了 {meta['ended']}
- MacBook Pro、{meta['cpu']}論理コア、48 GB。{meta['workers']}並列ワーカー、数値ライブラリは1スレッド、caffeinate -iでアイドルスリープを抑制。
- Python {meta['runtime']['python']}。{', '.join(f'{k} {v}' for k,v in meta['runtime']['libraries'].items())}
- 完了数は新規{meta['new_total']:,}＋既存再利用{meta['reused']}、別枠の基準検証9。再利用は全240反復でソース、実効設定、シード、800ステップ、CSVの列・SHA-256を照合した。
- 結果保存先 `energy_accounting_sensitivity/replicates/`。基準の既存所在は再利用一覧。
- 全2,160反復でStep連番、土地型セル数441、森林在庫残差の許容範囲、導入時のdoll8体・初回食料1を分析時に再照合。
- 100反復への拡張、800ステップ超の計算、OCTOPUS投入は未実施。ABMコード・既存結果は変更していない。

[実行メタデータ](execution_metadata.json) · [実行ログ](execution.log) · [実効設定](effective_parameters.csv) · [再利用一覧](reused_replicates.csv)
""")
    save("research_management_summary", f"""# エネルギー収支感度分析の要約

v0.4の3×3・12立地条件を各20反復、合計2,160反復まで完了。基準240反復を再利用し、新規は1,920反復。実験前の基準照合9件は3種のCSVがバイト一致した。

- 燃料調達前予算βは満額時0.05〜0.39 MEU。身体維持係数と食料費の効果は他方を固定した対応比較として集計した。9水準は全て異なるβで、等βの軌跡一致は未検証。
- Step 600〜799の石炭依存率が全て未定義の反復は{undefined}件。人口ゼロや総燃料ゼロを薪依存の0%へ置換していない。対応差を算出できた水準・立地の組は{int((paired_coal.n>0).sum())}/96、うち{len(support)}組で95%区間が0を含まなかった。
- 20/40/60/80%の群平均閾値の横断は{crossing_cells}条件で延べ{crossing_rows}件。全人口がStep 799にゼロだったのは{end_ext}反復、非doll人口では{end_nondoll}反復。導入前後の状態と外生的doll追加は別に整理した。
- 終盤2区間の対応比較で、石炭依存率・人口・森林薪在庫の少なくとも1指標に系統的な変化が検出された条件は{len(candidates)}件。長期計算が必要な候補はこの一覧から判断する。100反復化・800ステップ超の追加計算はこの分析に含まれない。
- 実効a₁は全条件で0。石炭の在庫差による累積値に丸め問題があるため、実調達量を使用した。残存MEUは既存観測に含まれず取得不能。

下記の資料に指標、対象範囲および検証内容を示す。 [統計分析](statistical_analysis_report.md) · [検証結果](preflight_validation_report.md) · [実行報告](execution_report.md)
""")
    files = sorted(p for p in HERE.iterdir() if p.is_file() and p.name != "finalize.log" and p.suffix in
                   (".csv",".json",".md",".py",".log",".sh"))
    files += sorted(p for p in (HERE/"preflight").iterdir() if p.is_file() and p.suffix in (".json",".log",".py"))
    files += sorted((HERE/"figures").glob("*.*"))
    assert len(list((HERE/"figures").glob("*.png"))) == 9
    assert len(list((HERE/"figures").glob("*.pdf"))) == 9
    temporary = PACKAGE.with_suffix(".tmp")
    with ZipFile(temporary,"w",compression=ZIP_DEFLATED) as archive:
        for source in files:
            archive.write(source, str(source.relative_to(HERE.parent)))
    with ZipFile(temporary) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(files)
        for source in files:
            assert archive.read(str(source.relative_to(HERE.parent))) == source.read_bytes()
    temporary.replace(PACKAGE)
    print(f"{len(files)} files matched; ZIP CRC passed; SHA256={hashlib.sha256(PACKAGE.read_bytes()).hexdigest()}")

if __name__ == "__main__":
    main()
