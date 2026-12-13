"""Aggregate the approved 1,800 runs and export manuscript evidence."""
import math
import os
from pathlib import Path
from zipfile import ZipFile

from run import COLUMNS, CONDITIONS, GROUPS, HERE, ROOT, audit_csv, digest, rows_from, save_csv

os.environ.setdefault('MPLCONFIGDIR', str(HERE / '.mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


def summarize(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    keys = ('mean', 'sd', 'mcse', 'ci_low', 'ci_high', 'median', 'p05', 'p25',
            'p75', 'p95', 'min', 'max')
    if not n:
        return dict(n=0, **dict.fromkeys(keys, math.nan))
    avg = float(np.mean(values))
    sd = float(np.std(values, ddof=1)) if n > 1 else math.nan
    se = sd / np.sqrt(n)
    h = stats.t.ppf(.975, n - 1) * se if n > 1 else math.nan
    return dict(n=n, **dict(zip(keys, (avg, sd, se, avg-h, avg+h, *np.quantile(
        values, [.5, .05, .25, .75, .95]), min(values), max(values)))))


def build():
    manifest = rows_from(HERE / 'replicate_manifest.csv')
    assert len(manifest) == 1800
    keys = ['condition', 'group', 'seed']
    expected = {(f'trans_{i:02}', g, str(s)) for i in range(1, 7) for g in GROUPS for s in range(1, 101)}
    assert {tuple(r[k] for k in keys) for r in manifest} == expected
    metric_indices = [1, 2, 3, 4, 5, 6, 7]
    archives = {}
    rows = []
    traces = {}
    try:
        for r in manifest:
            source = ROOT / r['source']
            if r['member']:
                if source not in archives:
                    archives[source] = ZipFile(source)
                data = archives[source].read(r['member'])
            else:
                data = source.read_bytes()
            assert r['complete'] == 'True' and digest(data) == r['sha256']
            values = np.array(audit_csv(data, CONDITIONS[int(r['condition'][-2:])-1][-1]))[1:]
            saved_share = values[:, 3].copy()
            share = saved_share.copy()
            denominator_zero = (values[:, 2] == 0) & (values[:, 7] == 0)
            share[denominator_zero] = np.nan
            values[:, 3] = share
            late = values[600:800]
            row = {k: r[k] for k in keys}
            for j in metric_indices:
                good = late[:, j][np.isfinite(late[:, j])]
                row[COLUMNS[j]] = good.mean() if len(good) else np.nan
            row.update(zero_population_fraction=np.mean(late[:,1] == 0),
                       population_zero_at_step799=int(late[-1,1] == 0),
                       undefined_share_steps=int(denominator_zero[600:800].sum()),
                       stored_share_mean=float(np.mean(saved_share[600:800])),
                       share_abs230=share[230],
                       stored_share_abs230=saved_share[230],
                       first_half=float(np.nanmean(share[600:700])),
                       second_half=float(np.nanmean(share[700:800])))
            row['window_change'] = row['second_half'] - row['first_half']
            row['window_abs_change'] = abs(row['window_change'])
            rows.append(row)
            if r['condition'] in ('trans_04','trans_06'):
                traces.setdefault((r['condition'],r['group']), []).append(share)
    finally:
        for archive in archives.values():
            archive.close()
    df = pd.DataFrame(rows).sort_values(keys)
    df['seed'] = df.seed.astype(int)
    df.to_csv(HERE / 'replicate_summary.csv', index=False)
    return df, traces, [COLUMNS[j] for j in metric_indices] + [
        'zero_population_fraction','population_zero_at_step799','undefined_share_steps',
        'stored_share_mean']


def analyze(df, traces, metrics):
    summaries, contrasts, windows = [], [], []
    for (condition, group), frame in df.groupby(['condition', 'group']):
        for metric in metrics:
            summaries.append(dict(condition=condition, group=group, metric=metric, **summarize(frame[metric])))
        for name in ('window_change','window_abs_change'):
            windows.append(dict(condition=condition, group=group, quantity=name, unit='pp',
                                **summarize(frame[name]*100)))
    for condition, frame in df.groupby('condition'):
        for metric in metrics:
            pivot = frame.pivot(index='seed', columns='group', values=metric)
            for lhs, rhs in (('B','A'),('C','A'),('B','C')):
                is_share = metric in ('Coal_share','stored_share_mean')
                differences = ((pivot[lhs] - pivot[rhs]) * (100 if is_share else 1)).dropna()
                p_value = stats.ttest_1samp(differences, 0).pvalue if len(differences) > 1 else np.nan
                if len(differences) > 1 and differences.std() == 0:
                    p_value = float(differences.iloc[0] == 0)
                contrasts.append(dict(condition=condition, contrast=lhs+'-'+rhs, metric=metric,
                                      unit='pp' if is_share else 'model_unit', **summarize(differences),
                                      p=p_value, p_holm_18=np.nan))
    family = sorted((r for r in contrasts if r['metric'] == 'Coal_share' and np.isfinite(r['p'])),
                    key=lambda r: r['p'])
    running = 0
    for idx, row in enumerate(family):
        running = max(running, (18 - idx) * row['p'])
        row['p_holm_18'] = min(1, running)
    save_csv('condition_summary.csv', summaries)
    save_csv('paired_contrasts.csv', contrasts)
    save_csv('late_window_stability.csv', windows)
    compare_conditions(df)
    make_table_and_plots(summaries, contrasts, traces)
    original = pd.read_csv(HERE / 'original_table2_comparison.csv')
    original = original.loc[original.published_percent.notna(),
                            [c for c in original if not c.startswith('new_')]]
    extra = []
    for (condition, group), frame in df.groupby(['condition', 'group']):
        first = frame[frame.seed <= 20]
        extra.append(dict(condition=condition, multiplier=GROUPS[group],
                          new_first20_abs230_percent=100*first.share_abs230.mean(),
                          new_first20_abs230_saved_percent=100*first.stored_share_abs230.mean(),
                          new_first20_late_percent=100*first.Coal_share.mean(),
                          new_all100_abs230_percent=100*frame.share_abs230.mean(),
                          new_all100_abs230_saved_percent=100*frame.stored_share_abs230.mean(),
                          new_all100_late_percent=100*frame.Coal_share.mean()))
    original.merge(pd.DataFrame(extra), on=['condition','multiplier'], how='outer',
                   validate='one_to_one').sort_values(['condition','multiplier']).to_csv(
        HERE / 'original_table2_comparison.csv', index=False)


def compare_conditions(df):
    contrasts = {}
    for metric in ('Coal_share', 'Population', 'Annual_coal_production'):
        pivot = df.pivot(index='seed', columns=['condition', 'group'], values=metric)
        contrasts[metric] = pivot.xs('B', axis=1, level='group') - pivot.xs('C', axis=1, level='group')
    coal = contrasts['Coal_share'] * 100
    pairs = [
        ('exc', 'trans_04', 'trans_02'), ('exc', 'trans_05', 'trans_03'),
        ('cr', 'trans_03', 'trans_02'), ('cr', 'trans_05', 'trans_04'),
        ('pcf', 'trans_05', 'trans_01'), ('pcf', 'trans_06', 'trans_05'),
    ]
    save_csv('effect_modification.csv', [
        dict(parameter=parameter, higher=higher, lower=lower, comparison='B-C', unit='pp',
             **summarize(coal[higher] - coal[lower]))
        for parameter, higher, lower in pairs
    ])
    associations = []
    for condition in coal:
        for metric in ('Population', 'Annual_coal_production'):
            pair = pd.concat([coal[condition], contrasts[metric][condition]], axis=1).dropna()
            correlation = (stats.spearmanr(pair.iloc[:, 0], pair.iloc[:, 1]).statistic
                           if len(pair) > 1 and (pair.nunique() > 1).all() else np.nan)
            associations.append(dict(condition=condition, contrast='B-C', outcome=metric,
                                     n=len(pair), spearman=correlation))
    save_csv('paired_outcome_associations.csv', associations)


def make_table_and_plots(summaries, contrasts, traces):
    means = {(r['condition'],r['group']):r for r in summaries if r['metric'] == 'Coal_share'}
    diffs = {(r['condition'],r['contrast']):r for r in contrasts if r['metric'] == 'Coal_share'}
    table, latex = [], []
    for idx, (pcf, cr, exc) in enumerate(CONDITIONS, 1):
        condition = f'trans_{idx:02}'
        row = dict(condition=condition, pcf=pcf, cr=cr, exc=exc)
        cells = []
        for label, result, scale in [
            (group, means[condition, group], 100) for group in ('B','A','C')
        ] + [('B_minus_C_pp', diffs[condition, 'B-C'], 1)]:
            for key in ('mean','ci_low','ci_high'):
                row[f'{label}_{key}'] = scale * result[key]
            cells.append(f"{row[label+'_mean']:.2f} [{row[label+'_ci_low']:.2f}, {row[label+'_ci_high']:.2f}]")
        table.append(row)
        latex.append(f'{pcf:.1f} & {cr:.1f} & {exc:.2f} & ' + ' & '.join(cells) + r' \\')
    save_csv('revised_table2.csv', table)
    header = r'''\begin{table}[htbp]
\centering
\caption{Sensitivity of late-window coal dependence to transportation costs.}
\label{tab:transport_sensitivity_revised}
\begin{tabular}{ccc rrr r}
\toprule
$pcf$ & $cr$ & $exc$ & $0.5\times$ (\%) & $1.0\times$ (\%) & $1.5\times$ (\%) & $0.5-1.5$ (pp) \\
\midrule
'''
    footer = r'''\bottomrule
\end{tabular}
\par\smallskip
\footnotesize Entries are means with 95\% $t$ intervals across 100 runs per group.
Coal shares are first averaged over update steps 600--799 within each run.
The last column pairs outcomes by designated seed.
Both transportation coefficients are multiplied simultaneously.
\end{table}
'''
    (HERE / 'revised_table2.tex').write_text(header + '\n'.join(latex) + '\n' + footer)
    fig, axes = plt.subplots(2, 3, figsize=(9.4, 5.4), sharex=True, sharey=True, layout='constrained')
    for idx, ax in enumerate(axes.flat, 1):
        cid = f'trans_{idx:02}'
        data = [means[cid,g] for g in ('B','A','C')]
        y = np.array([r['mean'] for r in data]) * 100
        err = np.array([[r['mean']-r['ci_low'] for r in data],
                        [r['ci_high']-r['mean'] for r in data]]) * 100
        ax.errorbar([.5,1,1.5], y, yerr=np.maximum(err,0), fmt='o-', capsize=3, color='#205875')
        p,c,e = CONDITIONS[idx-1]
        ax.set(title=f'pcf={p:g}, cr={c:g}, exc={e:g}', xticks=[.5,1,1.5], ylim=(0,100))
    fig.supxlabel('Transportation-cost multiplier')
    fig.supylabel('Late-window coal share (%)')
    write_plot(fig,'coal_share_by_multiplier')
    fig, ax = plt.subplots(figsize=(8,4.6), layout='constrained')
    ax.axvline(0,color='0.65',lw=1)
    for offset, contrast, color in zip((-.2,0,.2),('B-A','C-A','B-C'),('#287271','#bb5b3c','#51548a')):
        data = [diffs[f'trans_{i:02}',contrast] for i in range(1,7)]
        y = np.arange(1,7)+offset
        x = np.array([r['mean'] for r in data])
        err = np.array([[r['mean']-r['ci_low'] for r in data],
                        [r['ci_high']-r['mean'] for r in data]])
        ax.errorbar(x,y,xerr=np.maximum(err,0),fmt='o',capsize=3,label=contrast,color=color)
    ax.set(yticks=range(1,7),yticklabels=[f'{p:g}, {c:g}, {e:g}' for p,c,e in CONDITIONS],
           xlabel='Seed-paired difference (percentage points)',ylabel='pcf, cr, exc')
    ax.invert_yaxis()
    ax.legend()
    write_plot(fig,'paired_coal_share')
    fig, axes = plt.subplots(2,1,figsize=(8,5.6),sharex=True,layout='constrained')
    for ax, cid in zip(axes,('trans_04','trans_06')):
        ax.axvspan(600,799,color='0.9')
        for group, color in zip(('B','A','C'),('#287271','#51548a','#bb5b3c')):
            data = np.asarray(traces[cid,group])*100
            low,med,high = np.nanquantile(data,[.05,.5,.95],axis=0)
            ax.fill_between(range(800),low,high,color=color,alpha=.12,lw=0)
            ax.plot(med,color=color,label=f'{GROUPS[group]:g}×')
        ax.set(ylabel='Coal share (%)',title=cid,ylim=(0,100))
    axes[0].legend()
    axes[-1].set_xlabel('Absolute update step')
    write_plot(fig,'representative_time_series')


def write_plot(fig, name):
    for ext in ('pdf','png'):
        fig.savefig(HERE / f'{name}.{ext}', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    analyze(*build())
