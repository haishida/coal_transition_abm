# F7-002 出力データ辞書

## 共通列と単位

`condition_id` は元の条件ID。 `pcf` は一人当たり燃料需要、`cr` は森林転換可能割合、`exc` は石炭採掘費用パラメータ。 `n` は反復数、`n_valid` は有効反復数、`seed` は指定シード、`draw` は1始まりの再標本番号。列名の `pp` は0〜100にスケールした比率またはその差の単位。閾値の `threshold_pp` も0〜100。 `fraction`、`share`、`wilson`、`bootstrap_ge` 等の割合列は0〜1。ブール列はTrue/False。空欄は欠測、算出不能、または該当なし。

## 反復数、精度、閾値

| ファイル | 行粒度と列の意味 |
|---|---|
| input_hashes / input_column_inventory / input_column_definitions_F7_001 | ファイル別ハッシュ・行列数、入力列別の型・有効数、継承した定義 |
| prefix_means | 条件別に先頭nの平均 |
| replication_count_diagnostics / subsampling_pooled | n別。100反復平均からの絶対差の平均、中央値、RMSE、各分位点、最大、閾値超過数。後者の集計は条件×抽出。 `within` は以下の割合 |
| subsampling_summary / subsampling_classification | 条件×n（後者はさらに閾値）。 `agree` は同分類。 `below_to_above` と `above_to_below` は100反復判定を起点とする変更割合 |
| independent_seed_block_comparison / independent_seed_block_pairs | 条件×非重複群の平均・標本SD、および群ペアの全条件差 |
| seed_block_provenance / seed_block_condition_provenance / seed_block_source_stratified | 端末・バッチ別構成（条件別版あり）、最初のブロックの端末・バッチで層別した群間差 |
| condition_uncertainty_summary | 条件ごとの平均、標本SD、MCSE、t区間、百分位ブートストラップ区間、分位点、IQR |
| required_replication_estimates | 条件別に標本SD固定のt区間目標半幅に必要な整数n |
| threshold_classification_summary / threshold_classification_disagreement | 閾値×nの格子分類数と100反復基準の一致数、条件別の変更方向と100反復平均との差 |
| contour_uncertainty_summary | 条件×閾値。ブートストラップの閾値以上割合と、点別区間の下側・含む・上側 |
| contour_topology / contour_bootstrap_panel_draws | pcf×閾値の線本数、閉ループ、4近傍領域数の頻度。格子点割合、72×72中点による補間面積率、分位点と再標本別値 |
| contour_edge_crossing | 格子辺×閾値。辺の開始は `cr_start` と `exc_start`、増加方向の軸は `varying_axis`。 `p_cross` は交差率、位置は交差時のみ辺長で規格化した分位点 |
| contour_interpolation_sensitivity | pcf×閾値の実格子分類率と181×181双線形補間格子の分類率 |
| legacy_comparison_conditions / legacy_comparison_summary | 旧800更新集計・公開Figure 7データの対応、差と判定、出典のハッシュ |

## 分布、時間変化、計画

| ファイル | 行粒度と列の意味 |
|---|---|
| replicate_distribution_summary / representative_conditions / representative_distribution_plot_data | 条件別歪度・超過尖度・Tukey外れ値数・ビン条件別ピーク探索結果・依存状態数・人口ゼロ。代表条件、作図に使用した反復値 |
| coal_dependence_probability | 条件×閾値。該当反復数、頻度とWilson 95%区間 |
| temporal_stability_summary | 条件×指標の前後平均・後半−前半・差のt区間・p/BH q・絶対差分位点。人口は人数相当、調達量はFU、石炭割合はpp。相対絶対差%は前半平均>1e−12の反復で求めた。 `n_relative` が分母 |
| condition_diagnostics / temporal_instability_candidates | 石炭依存率の時間統計に人口、反復間SD、反復内Step別SD、閾値距離を結合。候補は平均絶対差>2 pp、符号付き絶対差>1 pp、または人口変化フラグ |
| associations / temporal_by_cr | 条件間Spearman相関とcr水準別終盤変動 |
| selected_timeseries_windows / selected_timeseries_window_summary / selected_timeseries_rolling | 反復または条件別区間統計、後半2差分の方向一致、lag 1、50更新後方移動平均の反復間平均・10/90%点。有効なlag 1のみ条件平均 |
| additional_replication_candidates / long_horizon_experiment_candidates | 追加反復の優先度、長期候補の群と理由。同一条件が複数群に載る場合あり |
| proposed_additional_experiment_designs / proposed_additional_experiment_totals / proposed_experiment_conditions | 案・フェーズ別の負荷、案別合計、候補条件・予定シード |
| preliminary_results_crosscheck | 再計算値、予備報告値、差、丸め精度内の一致 |
| sensitivity_main / sensitivity_interaction | 1水準または2水準の組ごと。残る次元を均等に平均し、条件平均・反復間SD・人口・終盤変動・半幅の平均、SD、条件数 |

分位点は線形補間。標本SDは `ddof=1`、F7-001から継承した反復内Step別SDは母SD。平均石炭依存率の95%区間は点別。BHは指標ごとに全1,000条件。欠測の土地利用・森林・荒廃・食料系列は補完せず、時間表で `n=0`。
