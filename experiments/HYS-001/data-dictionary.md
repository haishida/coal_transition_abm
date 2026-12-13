# HYS-001 data dictionary

## Design and time index

`formal-design.txt` is a pipe-delimited projection of the archived formal run inventory, with one record for each condition, arm and seed. `pcf` and `cr` preserve recorded model settings. `initial_exc` and `target_exc` record the extraction costs at initialization and after the intervention. `steps` is the number of updates and `switch_at` is the intervention boundary where applicable. `D3_reference_sha256` identifies each archived D3-005 reference. Seeds 1–100 are paired across A, B and C within each condition.

An extras row with `completed_updates=0` describes the initial state. For actual updates, `completed_updates = Step + 1`. The first post-switch observation is `Step=1600` for arms A and B. Analysis windows use inclusive endpoints on the `Step` index and exclude initialization.

## Extras time series

| Field | Definition |
|---|---|
| `population` | Sum of represented people (`Human.num`) over non-doll agents at the observation point |
| `human_count` | Number of `Human` agents including dolls |
| `non_doll_count` | Number of `Human` agents with the doll flag off |
| `forest_count`, `farm_count` | Numbers of `Field` agents whose type is Forest or Farm respectively |
| `coal_procured`, `wood_procured` | Sums of the respective stored fuel quantities over non-doll agents at the observation point, in model fuel units |
| `total_fuel` | Sum of the two fuel quantities |
| `valid_share` | Coal divided by total fuel when total fuel is positive, stored as a fraction. A blank cell represents an undefined share. |

Population and agent counts describe different quantities. The fuel quantities use the population observed at the end of the update, so their scope differs from an activity log that counts procurement events as they occur. For the standard-series fields use the D3-005 dictionary and the archived model source. In particular, `Cumulative_coal_production` carries the previously documented stock-rounding limitation and is outside the HYS primary endpoint.

## Saved analysis tables

| Table | Grain and measures |
|---|---|
| `period_records.csv` | One row per trajectory and window. `valid_rows` and `missing_rows` count defined and undefined shares. `valid_share_pct` averages defined shares and converts to percent. `legacy_share_pct` averages standard-output `Coal_share` and converts to percent. `zero_*_updates` count zero observations. Population, counts and fuels are window averages. |
| `group_summary.csv`, `final_group_summary.csv` | Condition–arm–window summaries and the final-window subset. `mean_*` and `sd_*` describe trajectory-level window means. The update totals pool trajectory counts. |
| `individual_paired.csv` | Seed-matched differences in window averages, in the order given by `contrast`. Share differences are in percentage points. The other differences inherit the underlying units. |
| `paired_summary.csv`, `primary_results.csv` | Across-seed contrast summaries and the primary subset. `n` counts pairs, `sd` and `se` are sample standard deviation and standard error, and `q05` / `q95` are empirical quantiles. `ci_type` states the interval method. `abs_gt_*pp` are strict thresholds on absolute individual share differences. `ci_within_pm5pp` assesses both interval endpoints against the margin. |
| `legacy_sensitivity.csv` | Group-level comparison of valid and legacy share means with undefined update counts and differences in percentage points. |
| `independent_primary.csv` | D02b independent reconstruction of the primary paired contrasts, simultaneous intervals and individual exceedances. |

Source definitions are in `code_reference/hys_core.py`, `code_reference/source/stats.py` and the archived D02a/D02b analysis scripts under `code_reference/`.
