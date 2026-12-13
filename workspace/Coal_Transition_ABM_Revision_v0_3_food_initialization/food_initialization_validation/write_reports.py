"""Write Japanese reports from a complete analysis."""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
stats = pd.read_csv(HERE/"pilot_results_summary.csv")
changes = stats[stats.variable=="coal_share_pct"]
frequency = pd.read_csv(HERE/"initial_food_frequency.csv")
false, true = [frequency[(frequency.experiment=="ALL") &
                         (frequency.fix_initial_food_supply == flag)].iloc[0] for flag in (False, True)]
runs = pd.read_csv(HERE/"pilot_run_summary.csv")
pairs = pd.read_csv(HERE/"paired_differences.csv")
threshold = pd.read_csv(HERE/"threshold_comparison.csv")
timing = pd.read_csv(HERE/"pilot_timing.csv")
meta = json.loads((HERE/"pilot_experiment_metadata.json").read_text())


def f(value, precision=3):
    return f"{value:.{precision}f}" if pd.notna(value) else "未定義"


def save(name, content):
    with (HERE/name).open("x") as file:
        file.write(content + "\n")


def table(frame, columns):
    headings = "| " + " | ".join(title for title, _ in columns) + " |"
    rule = "|" + "|".join("---" for _ in columns) + "|"
    rows = ["| " + " | ".join(render(row) for _, render in columns) + " |"
            for row in frame.itertuples()]
    return "\n".join([headings, rule, *rows])


freq_line = (f"Falseで初回食料ゼロが生じた反復は{false.zero_runs}/{false.n}件"
             f"（{false.zero_fraction:.1%}）、Trueでは{true.zero_runs}/{true.n}件。"
             f"ゼロ食料による除去は{false.zero_removed_total}体から{true.zero_removed_total}体へ変化し、"
             f"初期生存数の平均差は{f(false.mean_survival_delta)}体/反復だった。")
long_line = (f"12条件の終盤平均差（True−False）は{f(changes.delta.min())}～{f(changes.delta.max())} pp。"
             f"対応95%区間が±2 pp内に収まったのは{(changes.eq2_pp=='within').sum()}条件、"
             f"±5 pp内は{(changes.eq5_pp=='within').sum()}条件だった。")
begin = stats[stats.variable=="onset_by_99"]
early = stats[stats.variable=="early_coal_share_pct"]
early_line = (f"Step 99までに非dollの石炭利用者が出現した割合の条件別差は"
              f"{f(begin.delta.min()*100)}～{f(begin.delta.max()*100)} pp。"
              f"Step 30～99の平均石炭依存率の条件別差は{f(early.delta.min())}～{f(early.delta.max())} pp。")
crossover = threshold[threshold.crosses]
cross_line = ("記録した20・40・60・80%閾値を群平均がまたいだ組は" + str(len(crossover)) + "件"
              + ("（" + "、".join(f"{r.experiment}・{r.threshold_pct}%" for r in crossover.itertuples())+"）" if len(crossover) else "") + "。")
assoc = []
for name, block in pairs.groupby("experiment"):
    for flag, records in block.groupby("food_zero_false"):
        base = runs[(runs.experiment==name)&(~runs.fix_initial_food_supply)&(runs.food_zero==flag)]
        assoc.append(dict(experiment=name, food_zero_false=bool(flag), n=len(records),
                          baseline_pp=base.coal_share_pct.mean(),
                          paired_delta_pp=records.delta_coal_share_pct.mean()))
pd.DataFrame(assoc).to_csv(HERE/"zero_food_association.csv", index=False, mode="x")

report = f"""# 食料初期化パイロットの統計分析

## 条件選定と再現性

既存Figure 7の条件別集計 `figure7_integrated_analysis_800/condition_summary.csv` のコピーを選定元とした。Step 600～799の平均を用い、高群は0.95・0.97・0.99、低群は0.01・0.03・0.05、中間群は0.20・0.40・0.60・0.80・0.40・0.60を順に目標とした。目標からの最小距離に0.015を加えた候補帯で、既選定条件と同じパラメータ水準の反復を最小化し、同点は目標への距離、条件値の順で解消した。高群は0.90以上、低群は0.10以下。条件は修正版の結果が出る前に確定した。各条件の選定理由は群・目標・既存平均・参照ZIPを収録した [条件CSV](pilot_conditions.csv) に示す。

12条件×2群×20シードの480反復を、既存アーカイブを対照群に流用せずローカルで取得した。Falseの9本は同じソース・実効シード・追加計測で今回の互換性検証時に完了したものを再利用した。シード1～20、800ステップ、突然変異率0.05、完全回復。各反復の実効シードとソースハッシュ・ライブラリ版は [実行メタデータ](pilot_experiment_metadata.json) を参照。{meta['workers']}並列、観測付き反復の中央値は{timing.seconds.median():.2f}秒、最大ピークRSSは{timing.peak_rss_bytes.max()/2**20:.1f} MiB。

## 初回食料と初期普及

{freq_line}

{table(frequency, [('条件',lambda r:r.experiment),('修正',lambda r:str(r.fix_initial_food_supply)),('ゼロ発生 n/N',lambda r:f'{r.zero_runs}/{r.n}'),('割合',lambda r:f'{r.zero_fraction:.1%}'),('除去総数',lambda r:str(r.zero_removed_total)),('平均除去',lambda r:f(r.zero_removed_mean)),('平均生存',lambda r:f(r.mean_survival))])}

除去数0～8の分布は [頻度CSV](initial_food_frequency.csv)、8セル×480反復の記録は [診断CSV](initial_food_diagnostics.csv)。旧住民の有無と新規dollを別の列で記録した。生存はStep 30の統計作成時点で、本来の燃料不足や繁殖時の争いも反映する。

{early_line} 初期普及はStep 30以降で期末の非dollに石炭調達量が正の者が現れる最初のStepと、Step 99までの発生割合で評価した。未出現反復の発生Stepは空欄とし、平均発生Stepの差は発生例に限定した補足値。早期平均はStep 30～99。終盤の変化とは分けて解釈する。

## 終盤の石炭依存率

各反復のStep 600～799で非dollの石炭量÷総燃料量を時間平均した。総燃料量0のStepは未定義とし、正の燃料量があるStepに限って平均。全200 Stepが未定義の反復は空欄。既存モデルが0を記録する集計値も別列に保存した。未定義Stepを含む反復はFalse {false.undefined_late_runs}件（{false.undefined_late_steps} Step）、True {true.undefined_late_runs}件（{true.undefined_late_steps} Step）。未定義のため時点集合が異なる反復では、比較対象の時点集合にも差が生じ得る。

推定の単位は反復。同じシードのTrue−Falseの差から対応t区間を計算し、非対応のWelch 95%区間を補足した。群平均の区間は反復平均へのt区間。区間は個別条件ごとの記述・推定で多重比較調整なし。同じ初期シードでも処理の分岐後まで同じ乱数消費を仮定しない。

{table(changes,[('条件',lambda r:r.experiment),('False 平均・SD',lambda r:f'{f(r.mean_false)} / {f(r.sd_false)}'),('True 平均・SD',lambda r:f'{f(r.mean_true)} / {f(r.sd_true)}'),('差 pp',lambda r:f(r.delta)),('対応95%区間',lambda r:f'[{f(r.paired_ci95_low)}, {f(r.paired_ci95_high)}]'),('Welch 95%区間',lambda r:f'[{f(r.welch_ci95_low)}, {f(r.welch_ci95_high)}]'),('±2 / ±5 pp',lambda r:f'{r.eq2_pp} / {r.eq5_pp}')])}

{long_line} `within` は95%区間全体が許容範囲内、`outside` は区間全体が片側の許容限界外、`inconclusive` はその他で判断保留。幅の基準は暫定で、有意差の有無による同等性判定はしていない。{cross_line} 群平均での分類であり、閾値をはさむ不確実性は対応区間と両群の平均区間を参照。

## その他の長期指標

石炭利用者率は期末非dollエージェントのうち `h.coal>0` の人数比。石炭選好率 `Coal_favor_share` と石炭依存率 `Coal_share` も別列で示す。薪量は期末非dollの `h.wood` 合計。人口と石炭量は既存CSVの定義。人口ゼロは記録対象の非doll人口について判定し、全エージェントの消滅を示すものではない。Step 799の人口ゼロはFalse {false.zero_population_at_799}件、True {true.zero_population_at_799}件。

{table(stats[stats.variable.isin(['population','coal','wood','coal_user_share_pct'])].pivot(index='experiment',columns='variable',values='delta').reset_index(), [('条件',lambda r:r.experiment),('人口差',lambda r:f(r.population)),('石炭量差',lambda r:f(r.coal)),('薪量差',lambda r:f(r.wood)),('利用者率差 pp',lambda r:f(r.coal_user_share_pct))])}

Falseで初回ゼロがあったかで層別し、Falseの終盤平均と同一シード差を比較した。初回ゼロに露出する組は無作為割付ではなく、旧セル状態や条件と関連し得るため、層別値は記述的。対象数と値は [層別記録](zero_food_association.csv) を参照。

[条件別全統計](pilot_results_summary.csv) · [シード別の差](paired_differences.csv) · [反復別集計](pilot_run_summary.csv) · [閾値比較](threshold_comparison.csv)
"""
save("statistical_analysis_report.md", report)
save("research_management_summary.md", f"""# 研究管理向け要約

1. **再現。** v0.2の単体テストで、在庫ゼロの荒廃地・復帰森林から新規dollへの初回食料は0になり、除去された。
2. **修正。** Trueで既存の食料上限を明示設定すると、単体テストのゼロ・部分在庫ケースで満額となった。高い費用に伴う燃料不足の死亡判定は維持された。
3. **後方互換。** 3条件×3シード×800ステップでFalseはv0.2と全列・全行がバイト単位で一致。追加計測ありとなしも一致。
4. **発生頻度。** {freq_line}
5. **初期普及。** {early_line}
6. **終盤。** {long_line}
7. **条件差。** {cross_line} 条件別の点推定と区間は統計分析報告書を参照。
8. **Figure 7。** 選定12条件から全1,000条件への一般化はできない。評価を広げる場合は、旧セル状態の頻度と閾値近辺の区間幅に基づいて対象を選ぶ。
9. **既存計算。** 現行仕様の結果として保存し、修正版の結果と同じ設定として混ぜない。無効化や大規模再計算の判断は行っていない。
10. **森林再生制約。** 食料初期化を独立条件として扱う実験基盤はできた。再生制約自体の実装と荒廃地復帰時点の決定、rho=1.0の互換性検証は別途必要。

[検証報告](backward_compatibility_report.md) · [統計分析](statistical_analysis_report.md)
""")
