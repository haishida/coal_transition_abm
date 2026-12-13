"""Validate, execute, and resume T5-002 with per-replicate provenance."""
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

from worker import csv_write

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BRANCH = ROOT / 'Coal_Transition_ABM_Revision_v0_6_initial_preference_seeding'
A_ROOT = ROOT / 'coal_introduction_sensitivity'
F_ROOT = ROOT / 'feedback_ablation_sensitivity'
CONDITIONS = ('food_03', 'food_06', 'food_09')
GROUPS = dict(A=('coal_only', 0), B=('coal_only', 1), C=('coal_only', 4),
              D=('coal_only', 8), E=('coal_only', 16), F=('no_coal', 0), G=('no_coal', 8))


def read_json(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def archived(condition, arm, seed):
    if arm == 'A':
        return A_ROOT / 'replicates' / 'coal_only' / condition / f'{seed:02}'
    return F_ROOT / 'replicates' / 'B' / condition / f'{seed:02}'


def archived_settings():
    reference = {r['condition']: r for r in rows(A_ROOT / 'experiment_conditions.csv')
                 if r['mode'] == 'coal_only'}
    provenance = {
        'A': {(r['condition'], int(r['seed'])): r for r in rows(A_ROOT / 'replicate_provenance.csv')
              if r['mode'] == 'coal_only'},
        'F': {(r['condition'], int(r['seed'])): r for r in rows(F_ROOT / 'replicate_manifest.csv')
              if r['arm'] == 'B'},
    }
    settings = {}
    for c in CONDITIONS:
        base = read_json(archived(c, 'A', 1) / 'run.json')['parameters']
        for key in ('fuel_needs_pc', 'cultivable_rate', 'ex_cost_Coal'):
            assert base[key] == float(reference[c][key]), (c, key)
        expected = dict(width=21, height=21, mine_position=[10, 10], timing_put_mine=30,
                        neighbor_radius=10, mutant_rate=.05, forest_recovery_rate=1,
                        fix_initial_food_supply=True, bmr=.75, ex_cost_Food=.02, metabo=1,
                        eta_Human=1, exist_mine=True, coal_introduction_mode='coal_only')
        assert all(base[k] == v for k, v in expected.items()), c
        settings[c] = base
        for g in 'AF':
            for seed in range(1, 21):
                path = archived(c, g, seed)
                meta = read_json(path / 'run.json')
                actual = meta['parameters'].copy()
                intended = base.copy()
                if g == 'F':
                    assert actual.pop('farmland_cap_mode') == 'off'
                    intended['coal_introduction_mode'] = 'no_coal'
                assert actual == intended, (path, actual, intended)
                assert meta['status'] == 'complete' and meta['steps'] == 800
                assert all(meta[k] == seed for k in ('seed', 'python_seed', 'numpy_seed', 'mesa_seed'))
                record = provenance[g][c, seed]
                assert ROOT / record['path'] == path
                assert meta['manifest'] == record['manifest' if g == 'A' else 'model_manifest']
                if g == 'F':
                    assert checksum(path / 'run.json') == record['run_json_sha256']
                for name in ('model.csv', 'forest.csv', 't5_step.csv') + (('t6_step.csv',) if g == 'F' else ()):
                    assert checksum(path / name) == meta['output_sha256'][name], (path, name)
                assert len(rows(path / 'model.csv')) == 801
    return settings


def environment():
    files = sorted(BRANCH.glob('*.py')) + [HERE / 'worker.py', HERE / 'run.py']
    sources = {str(p.relative_to(ROOT)): checksum(p) for p in files}
    versions = {p: version(p) for p in ('mesa', 'numpy', 'pandas', 'scipy', 'matplotlib')}
    manifest = sha256(json.dumps([sources, versions, sys.version], sort_keys=True).encode()).hexdigest()
    (HERE / 'execution_environment.json').write_text(json.dumps(
        dict(sources=sources, versions=versions, manifest=manifest, python=sys.version,
             executable=sys.executable, platform=platform.platform(), cpu=os.cpu_count(),
             host=platform.node()), indent=2))
    return manifest


def execute(task, settings, manifest):
    c, g, seed, phase, observe = task
    mode, count = GROUPS[g]
    overrides = dict(settings[c], coal_introduction_mode=mode, seed_coal_preference_count=count)
    steps = 31 if phase == 'preflight' else 800
    path = HERE / phase / g / c / f'{seed:02}' / ('on' if observe else 'off')
    if path.exists():
        try:
            meta = read_json(path / 'run.json')
            assert meta['manifest'] == manifest and meta['seed'] == seed
            assert meta['settings'] == overrides and meta['steps'] == steps and meta['observed'] == observe
            assert meta['hashes'] and all(checksum(path / name) == digest for name, digest in meta['hashes'].items())
            return path
        except (KeyError, ValueError, OSError, AssertionError):
            path.rename(path.with_name(f'.incomplete-{path.name}-{time.time_ns()}'))
    with (HERE / 'execution.log').open('a') as log:
        command = [sys.executable, str(HERE / 'worker.py'), json.dumps(overrides), str(seed), str(steps),
                   str(path), str(int(observe)), str(int(phase != 'replicates')), manifest]
        subprocess.run(command, check=True, stdout=log, stderr=log)
        log.write(f'complete {c} {g} {seed} {phase} observation={observe}\n')
    return path


def comparable(path, ref, name, archived_t5=False):
    import pandas as pd

    a = pd.read_csv(path / name)
    b = pd.read_csv(ref / name)
    cols = [column for column in a if column in b]
    if archived_t5 and name == 't5_step.csv':
        cols = [column for column in cols if not column.endswith('_share')]
    if name == 't5_step.csv':
        for frame in (a, b):
            for prefix in ('all_activity', 'non_doll_activity', 'non_doll_end'):
                coal, wood = frame[prefix + '_coal'], frame[prefix + '_wood']
                total = coal + wood
                frame[prefix + '_recomputed_share'] = coal / total.where(total > 0)
        cols += [column for column in a if column.endswith('_recomputed_share')]
    pd.testing.assert_frame_equal(a[cols], b[cols], check_dtype=False, rtol=1e-12, atol=1e-12)
    return len(cols)


def preflight_check(paths):
    evidence = []
    for (c, seed), group in paths.items():
        events = {g: read_json(p / 'event.json') for g, p in group.items()}
        traces = [read_json(p / 'run.json')['pre'] for p in group.values()]
        assert len(traces[0]) == 31 and all(t == traces[0] for t in traces), (c, seed)
        for g, event in events.items():
            count = GROUPS[g][1]
            assert event['step'] == 30 and event['actual'] == count, (c, g, seed, event['reason'])
            assert len({t['id'] for t in event['targets']}) == count
            assert all(t['after_favor'] and t['after_ratio'] == 1 and t['distance'] >= 1
                       for t in event['targets'])
            assert {k: v for k, v in event['after'].items() if k != 'coal_favor'} == {
                k: v for k, v in event['after_mine'].items() if k != 'coal_favor'}
            assert event['before']['mine'] == 0
            assert event['after_mine']['mine'] == int(g not in 'FG')
            assert event['before']['humans'] == event['after_mine']['humans']
            assert event['before']['population'] == event['after_mine']['population']
            if g in 'FG':
                assert event['before'] == event['after_mine']
            def ids(arm):
                return [t['id'] for t in events[arm]['targets']]
            assert ids(g) == ids('E')[:count]
            evidence.append(dict(check='preflight', condition=c, group=g, seed=seed, result='pass',
                                 detail=f"eligible={event['eligible']}, actual={count}; pre-state and prefix match"))
    return evidence


def validate(pool, settings, manifest):
    def launch(tasks):
        return dict(zip(tasks, pool.map(lambda t: execute(t, settings, manifest), tasks)))

    short = [(c, g, s, 'preflight', False) for c in CONDITIONS for s in range(1, 4) for g in GROUPS]
    paths = launch(short)
    checks = preflight_check({(c, s): {g: paths[c, g, s, 'preflight', False] for g in GROUPS}
                             for c in CONDITIONS for s in range(1, 4)})
    csv_write(HERE / 'validation_results.csv', checks)
    full = [(c, g, s, 'validation', True) for c in CONDITIONS for s in range(1, 4) for g in 'AF']
    full += [(c, g, 1, 'validation', on) for c in CONDITIONS for g in 'DG' for on in (True, False)]
    full += [(c, g, 1, 'validation', False) for c in CONDITIONS for g in 'AF']
    paths = launch(full)
    for c, g, seed, phase, on in full:
        path = paths[c, g, seed, phase, on]
        if on and g in 'AF':
            ref = archived(c, g, seed)
            assert len(rows(path / 'model.csv')) == 801
            cols = {name: comparable(path, ref, name, archived_t5=g == 'A') for name in ('model.csv', 't5_step.csv', 'forest.csv')}
            checks.append(dict(check='compatibility', condition=c, group=g, seed=seed, result='pass', detail=str(cols)))
        if on and g in 'FG':
            assert all(float(r['all_activity_coal']) == 0 and int(r['mine']) == 0 for r in rows(path / 't5_step.csv'))
        if not on:
            other = paths[c, g, seed, phase, True]
            assert checksum(path / 'model.csv') == checksum(other / 'model.csv')
            assert checksum(path / 'event.json') == checksum(other / 'event.json')
            left, right = (read_json(p / 'run.json') for p in (path, other))
            assert all(left[k] == right[k] for k in ('pre', 'final'))
            checks.append(dict(check='observation_on_off', condition=c, group=g, seed=seed,
                               result='pass', detail='standard CSV, event, pre-states and final RNG/state'))
    csv_write(HERE / 'validation_results.csv', checks)
    return checks


def main():
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument('--workers', type=int, default=3)
    cli.add_argument('--validate-only', action='store_true')
    args = cli.parse_args()
    with (HERE / '.run.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = archived_settings()
        out = []
        for c in CONDITIONS:
            for g, (mode, count) in GROUPS.items():
                out.append(dict(condition=c, group=g, seeds='1–20', steps=800, late_start=600, late_end=799,
                                **dict(settings[c], coal_introduction_mode=mode, seed_coal_preference_count=count)))
        csv_write(HERE / 'experiment_conditions.csv', out)
        manifest = environment()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            validate(pool, settings, manifest)
            if args.validate_only:
                return
            tasks = [(c, g, s, 'replicates', True) for g in 'BCDEG' for c in CONDITIONS for s in range(1, 21)]
            for path in pool.map(lambda t: execute(t, settings, manifest), tasks):
                event = read_json(path / 'event.json')
                if event['actual'] != event['requested']:
                    print(f'Candidate shortage {path}: {event["reason"]}', flush=True)
        subprocess.run([sys.executable, str(HERE / 'analyze.py')], check=True)
        subprocess.run([sys.executable, str(HERE / 'package.py')], check=True)


if __name__ == '__main__':
    main()
