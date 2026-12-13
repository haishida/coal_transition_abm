"""Write the data-dependent Japanese reports after successful aggregation."""
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]

def read(name):
    return pd.read_csv(HERE / (name + ".csv"))

def write(name, text):
    (HERE / (name + ".md")).write_text(text.strip() + "\n")

pair=read("paired_differences")
summary=read("pilot_results_summary")
cross=read("threshold_crossings")
balance=read("cultivability_balance_summary")
extinction=read("extinction_summary")
conv=read("convergence_diagnostics")
provenance=read("replicate_provenance")
gate=read("validation_results")
execution=json.loads((HERE/"execution_metadata.json").read_text())
counts=provenance.source.value_counts().to_dict()
assert counts==dict(reused_v04=240,new_v05=200,cr1_equivalent_v04=40)
assert gate.status.eq("PASS").all()
effect=pair[pair.metric=="coal_share"].set_index("experiment")
new=effect[effect.probabilistic_source=="new_v05"]
population=pair[(pair.metric=="population_all")&(pair.probabilistic_source=="new_v05")]
terminal=summary[(summary.metric=="coal_share")].pivot(index="experiment",columns="mode",values="mean")
movement=cross[cross.direction.isin(["up","down"])]
shifts="、".join(f"{r.experiment} {r.threshold:.0%} {'上方' if r.direction=='up' else '下方'}" for r in movement.itertuples()) or "なし"
retained=conv[(conv["mode"]=="probabilistic")&(conv.metric=="K")&(conv.ci_high<0)]
watch=conv[(conv["mode"]=="probabilistic") & ((conv.ci_high<0)|(conv.ci_low>0))]
needed="、".join(sorted(set(watch.experiment)-{"food_02","food_03"})) or "該当なし"
realized=summary[(summary.metric=="realized_cr")&(summary.source=="new_v05")].merge(
    read("experiment_conditions")[["experiment","cultivable_rate"]],on="experiment")
gap=100*(realized["mean"]-realized.cultivable_rate)
k_new=balance[balance.source=="new_v05"]
k_old=balance[(balance.source=="reused_v04") & balance.experiment.isin(k_new.experiment)]
win=int((new.ci_low>0).sum())
lose=int((new.ci_high<0).sum())
min_n=int(new.n.min())
zero_counts=extinction[extinction.source=="new_v05"].drop(columns=["experiment","mode","source"]).sum()

table=["| 条件 | legacy | probabilistic | 対応差 pp | 95%区間 pp | 有効組 |",
       "| --- | ---: | ---: | ---: | ---: | ---: |"]
for c,r in effect.iterrows():
    legacy,prob=terminal.loc[c,["legacy","probabilistic"]]
    result=f"{r['mean']*100:+.2f} | [{r.ci_low*100:+.2f}, {r.ci_high*100:+.2f}]" if r.n else "— | —"
    legacy_text = f"{legacy:.2%}" if pd.notna(legacy) else "未定義"
    prob_text = f"{prob:.2%}" if pd.notna(prob) else "未定義"
    table.append(f"| {c} | {legacy_text} | {prob_text} | {result} | {int(r.n)} |")
table="\n".join(table)
delta_sentence=(f"cr<1の対応差を推定できた条件で、終盤の石炭依存率の平均差は "
                f"{new['mean'].min()*100:+.2f}〜{new['mean'].max()*100:+.2f} pp。"
                f"95%区間全体が正の条件は{win}、負の条件は{lose}。最小有効組数は{min_n}。")
write("statistical_analysis_report",f"""
# T4 統計分析

12条件、各20シードで、Step 600〜799の反復内平均を比較した。{delta_sentence}
全人口の対応差の条件平均は {population["mean"].min():+.2f}〜{population["mean"].max():+.2f}。
food_02・03の確率方式は等価代替であり、行の0差は独立した追加標本による推定値と解釈しない。
比率の分母がゼロの時点は欠測。有効反復数は指標ごとに表示した。

{table}

## 閾値

方式の変更に伴う条件平均の閾値横断は{len(movement)}件。{shifts}。
20%、40%、60%、80%について、閾値以上かどうかを両方式で比較した。今回の範囲は選定した12条件。

## 実現森林率・人口・燃料

cr<1の確率方式では、終盤の実現転換可能森林率から設定crを引いた条件平均差は
{gap.min():+.2f}〜{gap.max():+.2f} pp。再生イベントでの付与確率と、開墾・放棄・再生後の森林ストックの構成は区別される。
各土地型・人口・燃料の結果は反復別、方式別、対応比較のCSVに収録した。

新規200反復では、導入前のいずれかの更新で全人口ゼロが{int(zero_counts.any_zero_pre_mine)}件、
Step 29に全人口ゼロかつ導入年末に正のdoll人口が{int(zero_counts.reappearance_at_introduction)}件、
導入後のいずれかの更新で全人口ゼロが{int(zero_counts.any_zero_post_mine)}件。
Step 799は全人口ゼロが{int(zero_counts.zero_all_799)}件、非doll人口ゼロが{int(zero_counts.zero_non_doll_799)}件。
この分類は更新後の人口に基づき、瞬間的な配置人数とは区別する。依存率の未定義時点はゼロ依存率に置換していない。

## 終盤の変化

Step 700〜799と600〜699の反復内差を評価した。確率方式でKの変化の95%区間が全て負の条件は
{len(retained)}条件（{'、'.join(retained.experiment) or 'なし'}）。
収束の追加診断候補は{needed}。選定基準は、確率方式のK、石炭依存率、非doll人口、全人口、森林薪在庫の
いずれかの終盤差の95%区間が0を含まないこと。探索的選定で、800更新における定常性を判定する検定ではない。

[方式別統計](pilot_results_summary.csv) · [対応差](paired_differences.csv) · [閾値](threshold_crossings.csv) ·
[絶滅](extinction_summary.csv) · [終盤診断](convergence_diagnostics.csv) · [図表](figures/)
""")

write("land_cultivability_balance_report",f"""
# 耕作可能土地の収支

K = 転換可能なForest＋Farm＋適性Trueで再生可能なWaste。通常のパイロット設定では正の復帰閾値があり、全Wasteがこの条件を満たす。
居住はHumanの占有状態。MineとDesertを除く。初期値は住民配置後、最初の更新前。

全方式・全480反復相当で、各更新の末尾のKを独立集計し、前期K＋導入によるΔK−当期再生時の適性喪失Dと一致した。
legacyのDは全件0。導入時のΔKは周辺で新たに適性Trueになったセル数から、中心が元々Kに含まれた場合の1を引いたもの。
導入前の再生が起こる確率方式では、導入直前までのDも説明変数に含める。
導入時の適性変更件数は中心のMine化によるKの除外と区別する。
累積喪失数はイベントの合計。導入前に適性を失い導入時に適性を回復した周辺セルでは、その後の再喪失を別イベントとして数え得る。

| cr<1の同一10条件 | legacy 再利用200件 | probabilistic 新規200件 |
| --- | ---: | ---: |
| 平均初期K | {k_old.K_initial.mean():.2f} | {k_new.K_initial.mean():.2f} |
| 平均導入直前K | {k_old.K_pre_mine.mean():.2f} | {k_new.K_pre_mine.mean():.2f} |
| 平均導入直後K | {k_old.K_immediately_after_mine.mean():.2f} | {k_new.K_immediately_after_mine.mean():.2f} |
| 平均Step 799 K | {k_old.K_step799.mean():.2f} | {k_new.K_step799.mean():.2f} |
| 平均初期→末尾のK減少 | {k_old.initial_to_end_loss.mean():.2f} | {k_new.initial_to_end_loss.mean():.2f} |
| 平均初期→末尾のK減少率 | {k_old.initial_to_end_loss_fraction.mean():.2%} | {k_new.initial_to_end_loss_fraction.mean():.2%} |
| 平均導入直後→末尾のK減少率 | {k_old.after_mine_loss_fraction.mean():.2%} | {k_new.after_mine_loss_fraction.mean():.2%} |
| 平均適性喪失件数 | {k_old.regeneration_cultivability_loss.mean():.2f} | {k_new.regeneration_cultivability_loss.mean():.2f} |
| 平均導入時ΔK | {k_old.mine_K_delta.mean():.2f} | {k_new.mine_K_delta.mean():.2f} |

両列はcr<1の10条件と同じシードを比較する記述集計。全12条件の内訳はCSVを参照。
森林資源収支は独立に、期末在庫 = 期首在庫 − 採取 ＋ 通常補給 ＋ 復帰後初回補給 ＋ 型転換流入 − 型転換流出として照合した。
新規反復の全160,000更新で、v0.4と同じ許容誤差の実行時検査に合格。

[反復別K収支](cultivability_balance_summary.csv) · [再生イベント集計](regeneration_events_summary.csv)
""")

write("execution_report",f"""
# パイロット実行

実行端末は利用者承認のMacBook Pro。M4 Pro（14コア、10P＋4E）・48 GBで6ワーカーを使用した。
起動時の負荷平均は4.25、4.11、7.41。個別プロセス一覧はサンドボックス制約で確認できなかった。
Pythonや各ライブラリの版、ソースハッシュ、実行設定はマニフェストに記録した。
開始 {execution['started']}。集計・照合完了 {datetime.now().astimezone().isoformat(timespec="seconds")}。

| 来歴 | 件数 |
| --- | ---: |
| v0.4のlegacy再利用 | 240 |
| v0.5の新規確率方式 | 200 |
| cr=1の等価代替 | 40 |
| 本計算外の800ステップ検証 | 34 |

各完了ディレクトリはステージング後に一括発行。再開時は出力ハッシュ、全実効パラメータとシード、
方式・観測設定・環境を照合して正常終了済みの実行を再利用する。ロックは同一ホストの二重実行を防止する。
端末間では同じ出力先を同時に使わない。同期状態の全端末照合は未確認。
既存v0.4は実行メタデータと各反復の3出力ハッシュを照合した。更新後時系列は各条件・方式の出典とともに保存した。

[実行メタデータ](execution_metadata.json) · [実効設定](effective_parameters.csv) · [反復来歴](replicate_provenance.csv) · [実行ログ](execution.log)
""")

write("research_management_summary",f"""
# T4 研究管理向け要約

v0.5で、実際の森林再生時に限り適性を確率crで再割当する方式を実装し、legacyを既定とした。
必須検証を通過後、v0.5で200反復を新規実行し、v0.4基準240件を再利用、cr=1の40件を等価代替した。

{delta_sentence}
閾値の横断は{len(movement)}件。{shifts}。今回の比較範囲は12条件であり、Figure 7全域の境界位置は未推定。

通常の土地遷移ではlegacyのKが保存された。確率方式では適性を失う再生イベントに対応してKが減少した。
炭鉱導入の影響は別項として土地収支に含め、全更新で照合した。
終盤の実現率と設定crの差は、cr<1の確率方式で {gap.min():+.2f}〜{gap.max():+.2f} pp。
Kの減少が終盤にも見られるため、800更新の結果は有限期間での感度として扱う。
収束診断の追加候補は{needed}。

[統計分析](statistical_analysis_report.md) · [収支](land_cultivability_balance_report.md) · [互換性などの検証](preflight_validation_report.md)
""")

write("management_update_T4_experiment",f"""
# T4 実験の要約

モデルは
`Coal_Transition_ABM_Revision_v0_5_forest_convertibility`。legacyとprobabilisticを外部設定で切り替える。
v0.4からの差分は再生時の転換可能性、専用乱数、観測、実行管理。
検証を通過し、新規200件、既存再利用240件、等価代替40件を記録した。

{delta_sentence} 閾値の横断は{len(movement)}件。
土地・森林資源収支は全対象で照合済み。800更新を超える終盤挙動とFigure 7全体への外挿は未確認。
追加計算の検討候補は{needed}。設定crと実現率の区別、
石炭導入時の例外、適性喪失の機構、有限期間の解釈を記録した。
`Human.cultivate()` の `a.update_attribute` の呼び出し表記は独立課題として残した。

[実行記録](execution_report.md) · [研究管理向け要約](research_management_summary.md) · [差分](source_changes.diff)
""")
