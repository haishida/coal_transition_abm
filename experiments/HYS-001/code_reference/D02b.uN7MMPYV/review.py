import csv
import json
import math
import os
import statistics
from pathlib import Path

import pandas as pd

base = Path.home() / 'Research_ABM_HYS_001'
root = base / 'formal/formal_v1'
analysis = base / 'D02a.MI4HWj7B'
out = Path(os.environ['HYS_REVIEW_OUT'])

def require(ok, message):
    if not ok:
        raise ValueError(message)

primary = pd.read_csv(analysis / 'primary_results.csv')
groups = pd.read_csv(analysis / 'group_summary.csv')
pairs = pd.read_csv(analysis / 'paired_summary.csv')

tcrit = 2.276003474751275
verified = []

print('=== INDEPENDENT PRIMARY RECOMPUTATION ===')

for condition in ('HYS-01', 'HYS-02'):
    delta = []

    for seed in range(1, 101):
        means = {}

        for group in ('A', 'B'):
            label = f'{condition}_{group}_{seed:04d}'
            job = 'F01' if seed <= 50 else 'F02'
            p = root / job / label / 'extras.csv'

            with p.open(newline='') as f:
                selected = [
                    (int(r['completed_updates']),
                     float(r['valid_share']))
                    for r in csv.DictReader(f)
                    if 6201 <= int(r['completed_updates']) <= 6400
                ]

            require(
                [x[0] for x in selected] == list(range(6201,6401)),
                'Final period update sequence: ' + label
            )
            require(
                all(math.isfinite(x[1]) for x in selected),
                'Valid share: ' + label
            )

            means[group] = statistics.fmean(
                x[1] for x in selected
            ) * 100

        delta.append(means['A'] - means['B'])

    mean = statistics.fmean(delta)
    sd = statistics.stdev(delta)
    se = sd / math.sqrt(len(delta))
    lower = mean - tcrit * se
    upper = mean + tcrit * se
    exceed = sum(abs(x) > 5 for x in delta)

    result = {
        'condition': condition,
        'n': len(delta),
        'mean_difference': mean,
        'sd': sd,
        'ci_lower': lower,
        'ci_upper': upper,
        'abs_gt_5pp': exceed,
        'ci_within_pm5pp': lower >= -5 and upper <= 5
    }

    original = primary.loc[
        primary.condition == condition
    ].iloc[0]

    for key in (
        'n', 'mean_difference', 'sd',
        'ci_lower', 'ci_upper', 'abs_gt_5pp'
    ):
        require(math.isclose(
            float(original[key]),
            float(result[key]),
            rel_tol=1e-9, abs_tol=1e-9
        ), condition + ': ' + key)

    verified.append(result)
    print(condition, 'INDEPENDENT RECOMPUTATION: PASS')

pd.DataFrame(verified).to_csv(
    out / 'independent_primary.csv', index=False
)

print('\n=== FINAL POPULATION AND LAND USE ===')

final = groups[groups.period_start == 6200]

print(final[[
    'condition', 'group',
    'mean_population',
    'mean_human_count',
    'mean_non_doll_count',
    'mean_forest_count',
    'mean_farm_count'
]].round(4).to_string(index=False))

print('\n=== FINAL FUEL QUANTITY MEANS ===')

print(final[[
    'condition', 'group',
    'mean_coal_procured',
    'mean_wood_procured',
    'mean_total_fuel'
]].round(4).to_string(index=False))

print('\n=== TIME COURSE OF PAIRED SHARE DIFFERENCES ===')

share = pairs[pairs.metric == 'valid_share_pct']

print(share.pivot(
    index=['condition', 'contrast'],
    columns='period_start',
    values='mean_difference'
).round(4).to_string())

print('\n=== FINAL INDIVIDUAL DIFFERENCES ===')

print(share[share.period_start == 6200][[
    'condition', 'contrast', 'median',
    'q05', 'q95', 'min', 'max',
    'abs_gt_2pp', 'abs_gt_5pp', 'abs_gt_10pp',
    'abs_gt_20pp'
]].round(4).to_string(index=False))

print('\n=== LEGACY SHARE SENSITIVITY ===')

compare = groups[[
    'condition', 'group', 'period_start',
    'mean_valid_share_pct', 'mean_legacy_share_pct',
    'missing_updates'
]].copy()

compare['difference_pp'] = (
    compare.mean_valid_share_pct
    - compare.mean_legacy_share_pct
)

print(compare[
    compare.missing_updates > 0
].to_string(index=False))

compare.to_csv(
    out / 'legacy_sensitivity.csv', index=False
)

final.to_csv(out / 'final_group_summary.csv', index=False)

summary = {
    'status': 'PASS',
    'independent_primary_checks': 2,
    'new_job_submissions': 0
}

with (out / 'summary.json').open('x') as f:
    json.dump(summary, f, indent=2)

print('\n=== D02b SUMMARY ===')
print(json.dumps(summary, indent=2))
