"""Recalculate fuel ratios, summarize paired replications, and produce figures."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from run import HERE, ROOT, CONDITIONS, GROUPS, archived, checksum, read_json

THRESHOLDS = (.1, .2, .4, .5, .6, .8)
WINDOWS = ((30, 49), (600, 799))
METRICS = ('share', 'end_share', 'population_all', 'population_non_doll', 'humans',
           'farm', 'forest', 'waste', 'wood_stock', 'coal', 'wood', 'fuel', 'fulfillment',
           'pre_fuel_energy', 'residual_energy', 'fuel_shortage_deaths',
           'zero_demand_removals', 'births', 'competition_removals',
           'coal_favor_share', 'activity_user_share', 'wood_cost', 'coal_cost')
STABILITY = ('share', 'population_all', 'coal', 'farm', 'forest', 'wood_stock')


def output(name, data):
    frame = pd.DataFrame(data)
    frame.to_csv(HERE / (name + '.csv'), index=False)
    return frame


def describe(values):
    v = pd.Series(values, dtype=float).dropna()
    n = len(v)
    sd = v.std()
    se = sd / np.sqrt(n) if n else np.nan
    margin = t.ppf(.975, n - 1) * se if n > 1 else np.nan
    mean = v.mean()
    return dict(n=n, mean=mean, sd=sd, mcse=se, ci_low=mean-margin, ci_high=mean+margin,
                median=v.median(), q025=v.quantile(.025), q25=v.quantile(.25),
                q75=v.quantile(.75), q975=v.quantile(.975), minimum=v.min(), maximum=v.max())


def ratio(num, den):
    return num / den.where(den > 0)


def onset(flag):
    return int(flag.index[flag][0]) if flag.any() else None


def trajectory(path, group):
    detail_name = {'A': None, 'F': 't6_step.csv'}.get(group, 'detail.csv')
    d = pd.read_csv(path / 't5_step.csv').set_index('Step')
    f = pd.read_csv(path / 'forest.csv').set_index('Step')
    assert d.index.to_list() == f.index.to_list() == list(range(800)), path
    if detail_name:
        e = pd.read_csv(path / detail_name).set_index('Step')
        assert e.index.equals(d.index), path
        d = d.join(e)
    d = d.rename(columns={'all_activity_coal': 'coal', 'all_activity_wood': 'wood'})
    d['fuel'] = d.coal + d.wood
    d['share'] = ratio(d.coal, d.fuel)
    d['end_share'] = ratio(d.non_doll_end_coal, d.non_doll_end_wood + d.non_doll_end_coal)
    d['coal_favor_share'] = ratio(d.coal_favor, d.humans)
    # Fuel activities happen before reproduction. T6 does not record total fuel actors.
    if detail_name and 'zero_demand_removals' in d:
        actors = d.humans - d.births + d.competition_removals + d.fuel_shortage_deaths + d.zero_demand_removals
        d['activity_user_share'] = ratio(d.all_activity_coal_users, actors)
    else:
        d['activity_user_share'] = np.nan
    d['end_user_share'] = ratio(d.non_doll_end_coal_users, d.non_doll_humans)
    d['fulfillment'] = ratio(f.activity_all_demand - f.activity_all_unmet, f.activity_all_demand)
    for fuel in ('wood', 'coal'):
        d[fuel + '_cost'] = f['activity_all_extract_' + fuel] + f['activity_all_transport_' + fuel]
    if group in 'FG':
        assert not d.coal.any() and not d.mine.any() and not d.dolls.any()
    return d.reindex(columns=[*METRICS, 'end_user_share', 'mine', 'all_activity_coal_users', 'coal_favor'])


def source_path(c, g, s):
    return archived(c, g, s) if g in 'AF' else HERE / 'replicates' / g / c / f'{s:02}' / 'on'


def summary_by_group(frame, metrics):
    for (condition, group), part in frame.groupby(['condition', 'group']):
        for metric in metrics:
            yield dict(condition=condition, group=group, metric=metric, **describe(part[metric]))


def paired(frame, groups, metrics, label):
    for c, part in frame.groupby('condition'):
        for metric in metrics:
            wide = part.pivot(index='seed', columns='group', values=metric)
            for name, weights in groups.items():
                difference = sum(wide[g] * weight for g, weight in weights.items())
                multiplier = 100 if metric in ('share', 'end_share', 'pooled_share') else 1
                yield dict(condition=c, contrast=name, metric=metric, window=label,
                           unit='pp' if multiplier == 100 else 'native', **describe(difference * multiplier))


def analyze():
    from integrity import verify

    verify(source_path)
    rep, manifest, event_rows, targets, time_frames = [], [], [], [], []
    timings, stability, period_rows = [], [], []
    for c in CONDITIONS:
        for g in GROUPS:
            for seed in range(1, 21):
                path = source_path(c, g, seed)
                keys = dict(condition=c, group=g, seed=seed)
                m = read_json(path / 'run.json')
                manifest.append(dict(keys, source='T5-A1' if g == 'A' else 'T6' if g == 'F' else 'T5-002',
                                     path=path.relative_to(ROOT), status='complete', seconds=m['seconds'],
                                     peak_rss_bytes=m['peak_rss_bytes'], python_seed=m['python_seed'],
                                     numpy_seed=m['numpy_seed'], mesa_seed=m['mesa_seed'],
                                     model_manifest=m['manifest'], run_json_sha256=checksum(path / 'run.json')))
                if g not in 'AF':
                    event = read_json(path / 'event.json')
                    for phase in ('before', 'after_mine', 'after'):
                        event_rows.append(dict(keys, phase=phase, **{k: event[k] for k in
                                               ('step', 'requested', 'eligible', 'actual', 'reason', 'pre_digest')},
                                               **event[phase]))
                    tracking_file = path / 'targets.csv'
                    tracked = pd.read_csv(tracking_file).to_dict('records') if tracking_file.stat().st_size else []
                    assert [r['id'] for r in tracked] == [r['id'] for r in event['targets']]
                    targets.extend(dict(keys, **r) for r in tracked)
                d = trajectory(path, g)
                time_frames.append(d.assign(**keys).reset_index())
                late = d.loc[600:799]
                start = d.loc[30:]
                ext = onset(d.humans.eq(0))
                row = dict(keys, **late.mean().to_dict(), defined_late_steps=int(late.share.notna().sum()),
                           pooled_share=late.coal.sum()/late.fuel.sum() if late.fuel.sum() else np.nan,
                           terminal_share=d.share.iloc[-1], terminal_end_share=d.end_share.iloc[-1],
                           extinct_step=ext, zero_population_step=onset(d.population_all.eq(0)),
                           extinct_end=int(d.humans.iloc[-1] == 0),
                           population_zero_end=int(d.population_all.iloc[-1] == 0))
                rep.append(row)
                for a, b in WINDOWS:
                    period_rows.append(dict(keys, window=f'{a}–{b}', **d.loc[a:b].mean().to_dict()))
                for metric in STABILITY:
                    a, b = d.loc[600:699, metric].mean(), d.loc[700:799, metric].mean()
                    stability.append(dict(keys, metric=metric, first=a, second=b, difference=b-a))
                coal_step = onset(start.coal.gt(0))
                timings.append(dict(keys, threshold=0., endpoint='first_coal', step=coal_step,
                                    confirmation_step=coal_step, extinction_step=ext))
                for level in THRESHOLDS:
                    reached = start.share.ge(level)
                    first = onset(reached)
                    confirmed = onset(reached.rolling(20, min_periods=20).sum().eq(20))
                    timings.extend((dict(keys, threshold=level, endpoint='first', step=first,
                                         confirmation_step=first, extinction_step=ext),
                                    dict(keys, threshold=level, endpoint='sustained_20',
                                         step=None if confirmed is None else confirmed-19,
                                         confirmation_step=confirmed, extinction_step=ext)))
    for c in CONDITIONS:
        for seed in range(1, 21):
            group = {g: read_json(source_path(c, g, seed) / 'event.json') for g in 'BCDEG'}
            assert len({r['pre_digest'] for r in group.values()}) == 1, (c, seed)
            biggest = [t['id'] for t in group['E']['targets']]
            for g, event in group.items():
                assert [t['id'] for t in event['targets']] == biggest[:event['actual']], (c, seed, g)
            assert group['D']['targets'] == group['G']['targets'], (c, seed)

    output('replicate_manifest', manifest)
    output('seeding_event_records', event_rows)
    spatial = pd.DataFrame(targets)
    spatial['survival_follow_up_updates'] = spatial.first_absent.fillna(799).astype(int) - 29
    spatial['survival_right_censored'] = spatial.first_absent.isna()
    no_coal_targets = spatial.query("group == 'G'")
    assert no_coal_targets.first_coal.isna().all()
    assert no_coal_targets.immediate_satisfaction.dropna().eq(0).all()
    spatial = output('selected_agents_manifest', spatial)
    frame = output('replicate_summary', rep)
    group_table = output('condition_summary', summary_by_group(
        frame, (*METRICS, 'end_user_share', 'pooled_share', 'terminal_share', 'terminal_end_share',
                'extinct_end', 'population_zero_end')))
    contrast = output('paired_contrasts', paired(frame, {f'{g}-A': {g: 1, 'A': -1} for g in 'BCDE'},
                                                ('share', 'end_share', 'pooled_share'), '600–799'))
    comp_metrics = tuple(m for m in METRICS if m not in ('share', 'end_share'))
    period = pd.DataFrame(period_rows)
    no_coal = []
    interactions = []
    for window, part in period.groupby('window'):
        no_coal += paired(part, {'G-F': {'G': 1, 'F': -1}}, comp_metrics, window)
        interactions += paired(part, {'(D-A)-(G-F)': {'D': 1, 'A': -1, 'G': -1, 'F': 1}},
                               ('population_all', 'population_non_doll', 'humans', 'farm', 'forest', 'waste',
                                'fuel', 'wood_stock', 'fulfillment', 'residual_energy'), window)
    no_coal += paired(frame, {'G-F': {'G': 1, 'F': -1}}, ('extinct_end', 'population_zero_end'), 'Step 799')
    no_coal_table = output('no_coal_comparison', no_coal)
    interaction_table = output('interaction_contrasts', interactions)
    raw_timing = pd.DataFrame(timings)
    raw_timing['lag'] = raw_timing.step - 30
    raw_timing['status'] = np.select(
        [raw_timing.step.notna(), raw_timing.extinction_step.notna()],
        ['reached', 'extinction_before_attainment'], default='right_censored_at_799')
    output('adoption_timing_by_seed', raw_timing)
    speed = []
    for (c, g, level, endpoint), sub in raw_timing.groupby(['condition', 'group', 'threshold', 'endpoint']):
        reached = sub.step.notna()
        reached_steps = sorted(sub.step.dropna())
        # Empirical cumulative incidence uses all runs, including extinctions.
        rank = int(np.ceil(len(sub)/2))
        speed.append(dict(condition=c, group=g, threshold=level, endpoint=endpoint, total=len(sub),
                          reached=int(reached.sum()), reached_fraction=reached.mean(),
                          extinct_before=int(sub.status.eq('extinction_before_attainment').sum()),
                          right_censored=int(sub.status.eq('right_censored_at_799').sum()),
                          population_median_step=reached_steps[rank-1] if len(reached_steps) >= rank else np.nan,
                          median_among_reached=sub.step.median(), median_lag_among_reached=sub.lag.median()))
    timing_table = pd.DataFrame(speed)
    output('adoption_timing_summary', timing_table.query("endpoint == 'first_coal'"))
    output('threshold_attainment_summary', timing_table.query("endpoint != 'first_coal'"))
    all_times = []
    for (level, endpoint), part in raw_timing.groupby(['threshold', 'endpoint']):
        bounded = part.assign(restricted_wait=part.confirmation_step.fillna(800) - 30,
                              attainment=part.step.notna().astype(int))
        all_times.extend(dict(row, threshold=level, endpoint=endpoint)
                         for row in paired(bounded, {f'{g}-A': {g: 1, 'A': -1} for g in 'BCDE'},
                                           ('restricted_wait', 'attainment'), '30–799'))
    output('adoption_timing_paired_contrasts', all_times)
    stability_raw = output('late_window_stability_by_seed', stability)
    stability_table = output('late_window_stability', [
        dict(condition=c, group=g, metric=m, **describe(part.difference),
             mean_absolute=part.difference.abs().mean(), absolute_ci_low=describe(part.difference.abs())['ci_low'],
             absolute_ci_high=describe(part.difference.abs())['ci_high'])
        for (c, g, m), part in stability_raw.groupby(['condition', 'group', 'metric'])])
    trajectory_frame = pd.concat(time_frames, ignore_index=True)
    series = trajectory_frame.groupby(['condition', 'group', 'Step'])[list(METRICS)].agg(['mean', 'std', 'count'])
    series.columns = ['_'.join(col) for col in series.columns]
    series = output('mean_time_series', series.reset_index())
    from figures import make_figures
    from reports import make_reports
    make_figures(frame, group_table, contrast, series, timing_table, raw_timing,
                 no_coal_table, interaction_table, spatial)
    make_reports(frame, group_table, contrast, timing_table, no_coal_table, interaction_table,
                 stability_table, pd.DataFrame(event_rows), spatial, pd.DataFrame(manifest))


if __name__ == '__main__':
    analyze()
