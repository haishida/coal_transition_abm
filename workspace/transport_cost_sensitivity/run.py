"""Run T11 after all preflight checks, keeping each replicate atomic."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
from hashlib import sha256
from importlib.metadata import version
import io
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile

from baseline_gate import CONDITIONS, HERE, ROOT, SOURCE

GROUPS = {'A': 1., 'B': .5, 'C': 1.5}
STEPS = [0, *range(800)]
COLUMNS = ('Step Population Annual_coal_production Coal_share Coal_favor_share '
           'Average_coal_ratio Average_coal_cost Average_wood_cost Average_coal_mileage '
           'Average_wood_mileage Cumulative_coal_production Coal_extraction_cost').split()


def digest(data):
    return sha256(data).hexdigest()


def rows_from(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def save_csv(name, rows):
    tmp = HERE / (name + '.tmp')
    with tmp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(HERE / name)


def audit_csv(data, exc):
    reader = csv.reader(io.StringIO(data.decode()))
    assert next(reader) == COLUMNS
    rows = [tuple(map(float, row)) for row in reader]
    assert [row[0] for row in rows] == STEPS
    for index, row in enumerate(rows):
        assert len(row) == len(COLUMNS) and all(map(math.isfinite, row))
        assert 0 <= row[3] <= 1 and row[1] >= 0 and row[2] >= 0
        assert row[-1] == (0 if index <= 30 else exc)
        assert row[2] > 0 or row[3] == 0
    return rows


def settings(idx, group):
    pcf, cr, exc = CONDITIONS[idx - 1]
    coal = .005 * GROUPS[group]
    return dict(fuel_needs_pc=pcf, cultivable_rate=cr, ex_cost_Coal=exc,
                tr_cost_Coal=coal, tr_cost_Wood=2 * coal)


def originals():
    names = {f'pcf{p:.1f}_cr{c}_exc{e}': i for i, (p,c,e) in enumerate(CONDITIONS, 1)}
    refs = {}
    with (ROOT / 'figure7_data_integration/replicate_manifest.csv').open(newline='') as stream:
        for ref in csv.DictReader(stream):
            idx = names.get(ref['condition_id'])
            if idx and ref['validation'] == 'valid':
                key = idx, int(ref['seed'])
                assert key not in refs and ref['model_version'] == 'v0.2'
                assert ref['data_rows'] == '801' and ref['late_rows'] == '200'
                assert ref['effective_seed_recorded'] in ('', ref['seed'])
                refs[key] = ref
    assert set(refs) == {(i,s) for i in range(1, 7) for s in range(1, 101)}
    return refs


def read_original(ref, archives):
    source = ref['source']
    if source not in archives:
        archives[source] = ZipFile(ROOT / source)
    data = archives[source].read(ref['member'])
    assert digest(data) == ref['result_sha256']
    return data


def calculate(idx, group, seed, out):
    start = time.monotonic()
    params = settings(idx, group)
    limits = {'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
    subprocess.run([sys.executable, '-B', str(ROOT / 'attribute_update_validation/worker.py'),
                    str(SOURCE), json.dumps(params), str(seed), str(out)],
                   check=True, env={**os.environ, **limits})
    actual = json.loads((out / 'settings.json').read_text())
    expected = json.loads((ROOT / 'attribute_update_validation/shared_effective_settings.json').read_text())
    expected.update(params, a_0=params['ex_cost_Coal'])
    assert actual == expected, (actual, expected)
    data = (out / 'model.csv').read_bytes()
    audit_csv(data, params['ex_cost_Coal'])
    return digest(data), time.monotonic() - start


def run_item(task):
    idx, group, seed, env_hash = task
    location = HERE / 'runs' / f'trans_{idx:02}' / group / f'{seed:03}'
    location.parent.mkdir(parents=True, exist_ok=True)
    expected = dict(condition=f'trans_{idx:02}', group=group, seed=seed, python_seed=seed,
                    numpy_seed=seed, mesa_seed=seed, environment_hash=env_hash,
                    overrides=settings(idx, group), complete=True)
    if location.exists():
        try:
            record = json.loads((location / 'complete.json').read_text())
            assert all(record[k] == v for k, v in expected.items())
            data = (location / 'model.csv').read_bytes()
            assert digest(data) == record['sha256']
            assert digest((location / 'settings.json').read_bytes()) == record['settings_sha256']
            audit_csv(data, expected['overrides']['ex_cost_Coal'])
            return record
        except (OSError, ValueError, KeyError, AssertionError):
            location.rename(location.with_name(f'{location.name}.incomplete.{time.time_ns()}'))
    staging = Path(tempfile.mkdtemp(prefix=f'.{seed:03}-', dir=location.parent))
    try:
        checksum, seconds = calculate(idx, group, seed, staging)
        record = dict(expected, sha256=checksum, seconds=seconds,
                      settings_sha256=digest((staging / 'settings.json').read_bytes()))
        (staging / 'complete.json').write_text(json.dumps(record, indent=2))
        staging.rename(location)
    except BaseException:
        staging.rename(location.with_name(f'{location.name}.incomplete.{time.time_ns()}'))
        raise
    print(f'{record["condition"]} {group} {seed:03} {seconds:.1f}s', flush=True)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    assert 1 <= args.workers <= max(1, (os.cpu_count() or 2)//2)
    assert shutil.disk_usage(HERE).free >= 2**30
    with (HERE / 'run.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args.workers)


def execute(workers):
    gate = rows_from(HERE / 'validation_results.csv')
    assert len(gate) == 12 and all(row['material_cells'] == '0' for row in gate)
    assert len(rows_from(HERE / 'original_table2_comparison.csv')) == 12
    expected = {r['member']: r['sha256'] for r in
                rows_from(ROOT / 'attribute_update_validation/model_hash_manifest.csv')
                if r['origin'] == SOURCE.name}
    hashes = {name: digest((SOURCE / name).read_bytes()) for name in expected}
    assert hashes == expected
    worker_path = ROOT / 'attribute_update_validation/worker.py'
    environment = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                       cpu=os.cpu_count(), packages={p: version(p) for p in ('mesa','numpy','pandas','scipy','matplotlib')},
                       model_sha256=hashes, worker_sha256=digest(worker_path.read_bytes()),
                       runner_sha256=digest(Path(__file__).read_bytes()), updates=800)
    env_data = json.dumps(environment, indent=2, sort_keys=True).encode()
    (HERE / 'environment.json').write_bytes(env_data)
    env_hash = digest(env_data)
    plan = [dict(condition=f'trans_{idx:02}', group=group, multiplier=GROUPS[group],
                 seeds='1–100', **settings(idx, group)) for idx in range(1, 7) for group in GROUPS]
    save_csv('experiment_conditions.csv', plan)
    refs = originals()
    archives = {}
    manifest = []
    try:
        for (idx, seed), ref in sorted(refs.items()):
            data = read_original(ref, archives)
            audit_csv(data, CONDITIONS[idx-1][-1])
            manifest.append(dict(condition=f'trans_{idx:02}', group='A', seed=seed,
                                 source=ref['source'], member=ref['member'],
                                 sha256=ref['result_sha256'], complete=True,
                                 seed_evidence=ref['seed_confirmation']))
    finally:
        for archive in archives.values():
            archive.close()
    print('Verified 600 original Figure 7 CSVs', flush=True)
    subprocess.run([sys.executable, '-B', str(HERE / 'cost_gate.py')], check=True)
    with tempfile.TemporaryDirectory(prefix='t11-repeat-') as tmp:
        base = Path(tmp)
        serial = [calculate(4, group, 1, base / f'{group}-serial')[0] for group in ('B', 'C')]
        with ThreadPoolExecutor(2) as pool:
            parallel = list(pool.map(lambda group: calculate(4, group, 1, base / f'{group}-parallel')[0],
                                     ('B', 'C')))
        assert serial == parallel
        save_csv('parallel_validation.csv', [dict(group=g, serial=a, parallel=b)
                                              for g, a, b in zip(('B','C'), serial, parallel)])
        for group, checksum in zip(('B','C'), serial):
            record = run_item((4, group, 1, env_hash))
            assert record['sha256'] == checksum
    tasks = [(i, g, s, env_hash) for s in range(1, 101) for i in range(1, 7) for g in ('B', 'C')]
    with ThreadPoolExecutor(workers) as pool:
        for task, result in zip(tasks, pool.map(run_item, tasks)):
            idx, group, seed, _ = task
            location = HERE / 'runs' / f'trans_{idx:02}' / group / f'{seed:03}' / 'model.csv'
            manifest.append(dict(condition=result['condition'], group=group, seed=seed,
                                 source=str(location.relative_to(ROOT)), member='',
                                 sha256=result['sha256'], complete=True, seed_evidence='explicit Python/NumPy/Mesa',
                                 seconds=result['seconds'], environment_hash=env_hash))
    fields = list(dict.fromkeys(key for row in manifest for key in row))
    save_csv('replicate_manifest.csv', [{key: row.get(key, '') for key in fields} for row in manifest])


if __name__ == '__main__':
    main()
