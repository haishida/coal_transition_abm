import csv
import io
import json
import os
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

base = Path.home() / 'Research_ABM_HYS_001'
root = base / 'formal/formal_v1'
out = Path(os.environ['HYS_ANALYSIS_OUT'])

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def load(p):
    return json.loads(p.read_text())

def jsonl(p):
    return [json.loads(x) for x in p.read_text().splitlines()]

integrity = base / 'D01b_02.fLa0hTsL'
numeric = base / 'D01c_02.mCmkPwM0'

require(load(integrity / 'summary.json')['status'] == 'PASS',
        'Integrity gate')
require(load(numeric / 'summary.json')['status'] == 'PASS',
        'Numeric validation gate')
require(not (root / 'STOP.json').exists(), 'Global STOP')

hash_records = {
    r['label']: r for r in
    jsonl(integrity / 'trajectory_validation.jsonl')
}

numeric_records = {
    r['label']: r for r in
    jsonl(numeric / 'trajectory_numeric_validation.jsonl')
}

with (base / 'controls_formal_v1/formal_allocation.csv').open() as f:
    allocation = list(csv.DictReader(f))

require(len(allocation) == 600, 'Allocation count')

periods = [
    (1400,1599), (1600,1799), (2200,2399),
    (3000,3199), (4600,4799), (6200,6399)
]

metrics = [
    'valid_share_pct', 'legacy_share_pct',
    'population', 'human_count', 'non_doll_count',
    'forest_count', 'farm_count',
    'coal_procured', 'wood_procured', 'total_fuel'
]

records = []

for i, r in enumerate(allocation, 1):
    label = r['label']
    d = root / r['job'] / label

    frames = {}
    for name in ('standard.csv', 'extras.csv'):
        b = (d / name).read_bytes()
        require(
            hashlib.sha256(b).hexdigest()
            == hash_records[label]['sha256'][name],
            'Data hash: ' + label
        )
        frames[name] = pd.read_csv(io.BytesIO(b))

    s = frames['standard.csv'].iloc[1:].reset_index(drop=True)
    e = frames['extras.csv'].iloc[1:].reset_index(drop=True)

    require(len(s) == len(e) == 6400, 'Update count')
    require(np.array_equal(
        s.Step.to_numpy() + 1,
        e.completed_updates.to_numpy()
    ), 'Update alignment')

    for j, (lo, hi) in enumerate(periods):
        mask = (s.Step >= lo) & (s.Step <= hi)
        a = s.loc[mask]
        b = e.loc[mask]

        n = int(b.valid_share.notna().sum())
        require(len(b) == 200, 'Period row count')
        require(n == numeric_records[label]['coverage'][j]['valid_rows'],
                'Validated coverage mismatch')
        require(n > 0, 'Entire period undefined')

        rec = {
            'label': label,
            'condition': r['condition'],
            'group': r['group'],
            'seed': int(r['seed']),
            'period_start': lo,
            'period_end': hi,
            'valid_rows': n,
            'missing_rows': 200 - n,
            'valid_share_pct': float(b.valid_share.mean() * 100),
            'legacy_share_pct': float(a.Coal_share.mean() * 100),
            'zero_population_updates': int((b.population == 0).sum()),
            'zero_human_updates': int((b.human_count == 0).sum()),
            'zero_non_doll_updates': int((b.non_doll_count == 0).sum()),
            'zero_fuel_updates': int((b.total_fuel == 0).sum())
        }

        for name in metrics[2:]:
            rec[name] = float(b[name].mean())

        records.append(rec)

    if i % 100 == 0:
        print(f'Extracted: {i}/600')

df = pd.DataFrame(records)

require(len(df) == 3600, 'Period record count')
require(df.missing_rows.sum() == 76, 'Period missing count')

df.to_csv(out / 'period_records.csv', index=False)

# Each trajectory has equal weight within its group.
groups = []

for keys, g in df.groupby(
    ['condition', 'group', 'period_start', 'period_end']
):
    cond, group, lo, hi = keys

    require(len(g) == 100, 'Group size')
    require(g.seed.nunique() == 100, 'Group unique seed count')

    rec = {
        'condition': cond,
        'group': group,
        'period_start': lo,
        'period_end': hi,
        'n_trajectories': len(g),
        'valid_updates': int(g.valid_rows.sum()),
        'missing_updates': int(g.missing_rows.sum())
    }

    for name in metrics:
        rec['mean_' + name] = float(g[name].mean())
        rec['sd_' + name] = float(g[name].std(ddof=1))

    groups.append(rec)

group_df = pd.DataFrame(groups)
group_df.to_csv(out / 'group_summary.csv', index=False)

# t quantiles for df=99, independently calculated
# with scipy.stats.t.ppf:
# 0.9875: two-sided 97.5%, Bonferroni family of two
# 0.9750: two-sided 95%, descriptive secondary comparisons
t_bonf = 2.276003474751275
t_95 = 1.9842169515864174

paired = []
individual = []

for keys, g in df.groupby(
    ['condition', 'period_start', 'period_end']
):
    cond, lo, hi = keys

    by_group = {
        name: g[g.group == name].set_index('seed').sort_index()
        for name in ('A', 'B', 'C')
    }

    for x, y in [('A','B'), ('A','C'), ('B','C')]:
        a, b = by_group[x], by_group[y]

        require(list(a.index) == list(range(1, 101)),
                'Seed alignment')
        require(a.index.equals(b.index), 'Paired seed mismatch')

        delta = a[metrics] - b[metrics]

        require(np.isfinite(delta.to_numpy()).all(),
                'Missing paired estimate')

        for seed, vals in delta.iterrows():
            individual.append({
                'condition': cond,
                'period_start': lo,
                'period_end': hi,
                'contrast': x + '-' + y,
                'seed': int(seed),
                **{name: float(vals[name]) for name in metrics}
            })

        for name in metrics:
            z = delta[name].to_numpy(dtype=float)
            n = len(z)
            require(n == 100, 'Paired sample size')

            mean = float(z.mean())
            sd = float(z.std(ddof=1))
            se = sd / np.sqrt(n)

            is_primary = (
                lo == 6200 and x == 'A' and y == 'B'
                and name == 'valid_share_pct'
            )

            crit = t_bonf if is_primary else t_95
            lower = mean - crit * se
            upper = mean + crit * se

            rec = {
                'condition': cond,
                'period_start': lo,
                'period_end': hi,
                'contrast': x + '-' + y,
                'metric': name,
                'n': n,
                'mean_difference': mean,
                'sd': sd,
                'se': se,
                'median': float(np.median(z)),
                'q05': float(np.quantile(z, 0.05)),
                'q95': float(np.quantile(z, 0.95)),
                'min': float(z.min()),
                'max': float(z.max()),
                'ci_lower': lower,
                'ci_upper': upper,
                'ci_type': (
                    'Bonferroni simultaneous 95% (family=2)'
                    if is_primary
                    else 'pointwise 95% (descriptive)'
                ),
                'primary': is_primary
            }

            if name in ('valid_share_pct', 'legacy_share_pct'):
                for threshold in (2, 5, 10, 20):
                    rec[f'abs_gt_{threshold}pp'] = int(
                        (np.abs(z) > threshold).sum()
                    )

                if is_primary:
                    rec['ci_within_pm5pp'] = bool(
                        lower >= -5 and upper <= 5
                    )

            paired.append(rec)

paired_df = pd.DataFrame(paired)
individual_df = pd.DataFrame(individual)

paired_df.to_csv(out / 'paired_summary.csv', index=False)
individual_df.to_csv(out / 'individual_paired.csv', index=False)

primary = paired_df[paired_df.primary].copy()

require(len(primary) == 2, 'Primary family size')
require((primary.n == 100).all(), 'Primary sample size')

primary.to_csv(out / 'primary_results.csv', index=False)

print('\n=== PRIMARY RESULTS: FINAL A-B, pp ===')

cols = [
    'condition', 'n', 'mean_difference',
    'sd', 'ci_lower', 'ci_upper',
    'ci_within_pm5pp', 'abs_gt_5pp'
]

print(primary[cols].to_string(index=False))

print('\n=== GROUP MEANS: VALID COAL SHARE (%) ===')

wide = group_df.pivot(
    index=['condition', 'group'],
    columns='period_start',
    values='mean_valid_share_pct'
)

print(wide.round(4).to_string())

print('\n=== FINAL PERIOD LEGACY SHARE COMPARISON ===')

final_groups = group_df[group_df.period_start == 6200]

print(final_groups[[
    'condition', 'group',
    'mean_valid_share_pct', 'mean_legacy_share_pct',
    'valid_updates', 'missing_updates'
]].to_string(index=False))

print('\n=== FINAL PAIRED SHARE DIFFERENCES ===')

final_pairs = paired_df[
    (paired_df.period_start == 6200)
    & (paired_df.metric == 'valid_share_pct')
]

print(final_pairs[[
    'condition', 'contrast', 'n',
    'mean_difference', 'ci_lower', 'ci_upper',
    'abs_gt_5pp'
]].to_string(index=False))

print('\n=== MISSINGNESS ===')

print(df[df.missing_rows > 0][[
    'label', 'period_start', 'period_end',
    'valid_rows', 'missing_rows',
    'valid_share_pct', 'legacy_share_pct'
]].to_string(index=False))

summary = {
    'status': 'PASS',
    'formal_trajectories': 600,
    'period_records': len(df),
    'group_records': len(group_df),
    'paired_summary_records': len(paired_df),
    'individual_paired_records': len(individual_df),
    'period_missing_updates': int(df.missing_rows.sum()),
    'final_period_missing_updates': int(
        df.loc[df.period_start == 6200, 'missing_rows'].sum()
    ),
    'primary_family_size': 2,
    'primary_t_quantile': t_bonf,
    'equivalence_margin_pp': 5,
    'pilot_added_to_sample': False,
    'new_job_submissions': 0
}

with (out / 'summary.json').open('x') as f:
    json.dump(summary, f, indent=2)

print('\n=== D02a SUMMARY ===')
print(json.dumps(summary, indent=2))
