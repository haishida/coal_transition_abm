"""F7-001: read and validate each result member, with transactional checkpoints."""
import csv
import fcntl
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import re
import resource
import sqlite3
import time
import warnings
import zipfile

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
MODEL = ROOT / 'Coal_Transition_ABM_Revision_v0_2'
OCT = MODEL / 'OCTOPUS_results'
PLAN = MODEL / 'figure7_additional_100runs_plan'
RECORD = OCT / 'OCTOPUS_experiment_records.zip'
HEADER = b'Step,Population,Annual_coal_production,Coal_share,Coal_favor_share,Average_coal_ratio,Average_coal_cost,Average_wood_cost,Average_coal_mileage,Average_wood_mileage,Cumulative_coal_production,Coal_extraction_cost'
PARAMETERS = ('fuel_needs_pc', 'cultivable_rate', 'ex_cost_Coal')
STEPS = np.r_[0, np.arange(800)]
GRID = list(itertools.product(range(1, 11), repeat=3))
PATTERN = re.compile(r'pcf([\d.]+)_cr([\d.]+)_exc([\d.]+)')
RUN = re.compile(r'run_(\d+)\.csv')
THRESHOLDS = (20, 40, 60, 80)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def grid_key(values):
    scaled = [float(value) * scale for value, scale in zip(values, (2, 10, 100))]
    rounded = tuple(round(value) for value in scaled)
    if not all(abs(a-b) < 1e-10 and 1 <= b <= 10 for a, b in zip(scaled, rounded)):
        raise ValueError(f'off-grid parameters: {values}')
    return rounded


def identifiers(key):
    p, c, e = key
    return dict(model_version='v0.2', condition_id=f'pcf{p/2:.1f}_cr{c/10:.1f}_exc{e/100:.2f}',
                pcf=p/2, cr=c/10, exc=e/100, pcf_index=p, cr_index=c, exc_index=e)


def sources():
    for stem, plan, machine, count, end in [
        ('main_grid_800', 'main_grid_60', 'Mac 基本格子', 60, 100),
        ('figure7_transition_800', 'figure7_transition_new_278', '研究室 Mac Studio', 278, 20),
        ('figure7_adjacent_800', 'figure7_adjacent_new_286', '研究室 MacBook Pro', 286, 20),
    ]:
        yield MODEL / f'results_{stem}.zip', MODEL / f'{plan}.csv', machine, '', count, 1, end
    for stem, plan, count in [
        ('bench_64', 'bench_64', 32), ('bench_128', 'bench_128', 32),
        ('bench_256', 'bench_256', 32), ('remaining_280', 'after_bench_280', 280),
    ]:
        yield OCT / f'results_figure7_{stem}.zip', f'figure7_{plan}.csv', 'OCTOPUS', stem, count, 1, 20
    for batch in range(1, 11):
        suffix = f'batch_{batch:02}'
        yield (OCT / 'Additional_100runs' / f'results_additional_{suffix}.zip',
               PLAN / f'figure7_additional_{suffix}.csv', 'OCTOPUS', batch, 94, 21, 100)


def read_plan(plan):
    if isinstance(plan, Path):
        raw = plan.read_bytes()
    else:
        with zipfile.ZipFile(RECORD) as z:
            raw = z.read(plan)
    conditions = {}
    for row in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
        values = [row[name] for name in PARAMETERS]
        key = grid_key(values)
        if key in conditions or key != grid_key(PATTERN.fullmatch(row['experiment']).groups()):
            raise ValueError(f'duplicate or inconsistent condition in {plan}: {row}')
        conditions[key] = values
    return conditions, sha(raw)


def stats(data):
    first, separator, body = data.partition(b'\n')
    if first.rstrip(b'\r') != HEADER or not separator:
        raise ValueError('unexpected CSV header')
    rows = body.splitlines()
    # Count and check widths before parsing so ragged rows cannot be reshaped.
    row_count = len(rows)
    if row_count != 801 or any(row.count(b',') != 11 for row in rows):
        raise ValueError(f'bad row count/width: {row_count}')
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        matrix = np.fromstring(body.replace(b'\n', b',').rstrip(b','), sep=',').reshape(801, 12)
    if not np.isfinite(matrix).all() or not np.array_equal(matrix[:, 0], STEPS):
        raise ValueError('nonfinite values or incorrect Step sequence')
    if np.any(matrix[:, 1:] < 0) or np.any(matrix[:, 3:6] > 1 + 1e-12):
        raise ValueError('negative value or ratio above one')
    if np.any(matrix[0]) or np.any(np.diff(matrix[:, 10]) < 0):
        raise ValueError('unexpected initial state or decreasing cumulative coal')
    a = matrix[1:]
    pop, coal, stored, wood_cost = a[:, [1, 2, 3, 7]].T
    wood_positive = wood_cost > 0
    zero_fuel = (coal == 0) & ~wood_positive
    if np.any((coal == 0) & (stored != 0)) or np.any((coal > 0) & ~wood_positive & (stored != 1)):
        raise ValueError('fuel component and stored ratio disagree')
    share = stored.copy()
    share[zero_fuel] = np.nan
    tail = share[600:]
    valid = tail[np.isfinite(tail)]
    zero_pop = pop == 0
    positive_coal = np.flatnonzero(coal > 0)
    positive_pop = np.flatnonzero(pop > 0)
    zeros = np.flatnonzero(zero_pop)
    after_start = zeros[zeros > positive_pop[0]] if positive_pop.size else zeros[:0]
    recovery = (positive_pop[positive_pop > after_start[0]] if after_start.size else positive_pop[:0])
    out = dict(
        data_rows=row_count, late_rows=len(tail), independent_recalc_steps=0,
        stored_ratio_mean_late=float(stored[600:].mean()), valid_share_steps=len(valid),
        undefined_share_steps=int(zero_fuel[600:].sum()), zero_total_fuel_steps=int(zero_fuel.sum()),
        late_zero_total_fuel_steps=int(zero_fuel[600:].sum()),
        zero_coal_steps=int((coal == 0).sum()), positive_coal_no_wood_steps=int(((coal > 0) & ~wood_positive).sum()),
        zero_population_pre_coal=int(zero_pop[:30].any()), zero_population_post_coal=int(zero_pop[30:].any()),
        first_zero_population_step=int(zeros[0]) if zeros.size else None,
        population_positive_after_zero=int(bool(zeros.size and positive_pop.size and positive_pop[-1] > zeros[0])),
        population_recovery_after_positive_and_zero=int(bool(recovery.size)),
        first_recovery_after_positive_and_zero=int(recovery[0]) if recovery.size else None,
        possible_intervention_reappearance=int(bool((zeros < 30).any() and (positive_pop >= 30).any() and not (positive_pop < 30).any()) or bool(after_start.size and after_start[0] < 30 and recovery.size and recovery[0] >= 30)),
        final_zero_population=int(zero_pop[-1]), late_zero_population_steps=int(zero_pop[600:].sum()),
        first_positive_coal_step=int(positive_coal[0]) if positive_coal.size else None,
        final_positive_coal=int(coal[-1] > 0),
        coal_returned_to_zero=int(bool(positive_coal.size and (coal[positive_coal[0]+1:] == 0).any())),
        wood_positive_steps=int(wood_positive.sum()), fuel_check='partial_no_wood_quantity',
    )
    for name, operation in [('mean', np.mean), ('sd', np.std), ('median', np.median),
                            ('min', np.min), ('max', np.max)]:
        out[f'coal_share_late_{name}'] = float(operation(valid)) if valid.size else None
    for name, series in [('coal_share', share), ('population', pop), ('coal_procured', coal)]:
        blocks = [s[np.isfinite(s)] for s in (series[600:700], series[700:800])]
        early, late = [float(s.mean()) if s.size else None for s in blocks]
        difference = late - early if early is not None and late is not None else None
        out.update({f'{name}_600_699': early, f'{name}_700_799': late, f'{name}_difference': difference,
                    f'{name}_absolute_difference': abs(difference) if difference is not None else None})
        if name != 'coal_share':
            out[f'{name}_late_mean'] = float(series[600:].mean())
            out[f'{name}_final'] = float(series[-1])
    for threshold in THRESHOLDS:
        hits = np.flatnonzero(share >= threshold / 100)
        out[f'first_share_ge_{threshold}_step'] = int(hits[0]) if hits.size else None
        out[f'share_ge_{threshold}_not_reached'] = int(not hits.size)
    for name in ('human_agent_count', 'cropland_cells', 'forest_cells', 'degraded_cells', 'wood_stock',
                 'wood_procured', 'total_fuel_procured', 'fuel_demand', 'unmet_fuel_demand'):
        out[f'{name}_late_mean'] = out[f'{name}_final'] = None
        if name in ('cropland_cells', 'forest_cells', 'wood_stock', 'wood_procured'):
            for window in ('600_699', '700_799', 'difference', 'absolute_difference'):
                out[f'{name}_{window}'] = None
    out['coal_share_ratio_of_period_totals'] = None
    out['true_extinction_observable'] = 0
    return out


def analyze_archive(db, spec):
    path, plan, machine, batch, condition_count, start, end = spec
    relative = str(path.relative_to(ROOT))
    plan_name = str(plan.relative_to(ROOT)) if isinstance(plan, Path) else f'{RECORD.relative_to(ROOT)}::{plan}'
    source = dict(source=relative, filename=path.name, machine=machine, batch=batch, model_version='v0.2',
                  expected_conditions=condition_count, expected_replicates=condition_count*(end-start+1),
                  role='figure7_primary', condition_csv=plan_name, provenance='experiment_records_and_condition_metadata',
                  execution_log='OCTOPUS_experiment_records.zip' if isinstance(plan, str) else '未確認')
    try:
        signature = file_hash(path)
        planned, plan_hash = read_plan(plan)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        db.execute('delete from runs where source=?', (relative,))
        source.update(readability='failed', error=str(error))
        db.execute('replace into archives values (?,?,?)', (relative, '', json.dumps(source)))
        db.commit()
        print(relative, str(error), flush=True)
        return
    stamp = ':'.join((signature, plan_hash, file_hash(Path(__file__)), np.__version__))
    if db.execute('select 1 from archives where source=? and stamp=?', (relative, stamp)).fetchone():
        print(f'reused {relative}', flush=True)
        return
    if not db.execute('select 1 from in_progress where source=? and stamp=?', (relative, stamp)).fetchone():
        db.execute('delete from runs where source=?', (relative,))
        db.execute('delete from archives where source=?', (relative,))
        db.execute('replace into in_progress values (?,?)', (relative, stamp))
        db.commit()
    began = time.monotonic()
    snapshot = path.stat()
    source.update(sha256=signature, size_bytes=snapshot.st_size, condition_csv_sha256=plan_hash,
                  plan_actual_conditions=len(planned), readability='ok', error='')
    seen = set()
    count = bad_members = metadata_count = 0
    try:
        with zipfile.ZipFile(path) as z:
            metadata = {}
            metadata_errors = {}
            for member in z.infolist():
                if member.is_dir() or '__MACOSX' in Path(member.filename).parts:
                    # Keep CRC coverage for directory and Apple metadata entries as well.
                    try:
                        z.read(member)
                    except (OSError, zipfile.BadZipFile, RuntimeError) as error:
                        bad_members += 1
                        source['error'] += f'{member.filename}: {error}; '
                    continue
                match = RUN.fullmatch(Path(member.filename).name)
                if match:
                    continue
                try:
                    raw = z.read(member)
                except (OSError, zipfile.BadZipFile, RuntimeError) as error:
                    bad_members += 1
                    metadata_errors[str(Path(member.filename).parent)] = str(error)
                    source['error'] += f'{member.filename}: {error}; '
                    continue
                if member.filename.endswith('/experiment.json'):
                    parent = str(Path(member.filename).parent)
                    metadata_count += 1
                    try:
                        if parent in metadata:
                            raise ValueError('duplicate experiment.json')
                        metadata[parent] = json.loads(raw)
                    except (ValueError, UnicodeError) as error:
                        metadata_errors[parent] = str(error)
            for member in z.infolist():
                name = Path(member.filename)
                match = RUN.fullmatch(name.name)
                if not match or '__MACOSX' in name.parts:
                    continue
                count += 1
                previous = db.execute('select details from runs where source=? and member=? and offset=?',
                                      (relative, member.filename, member.header_offset)).fetchone()
                if previous:
                    cached = json.loads(previous[0])
                    if cached['validation'] == 'valid':
                        seen.add((cached['pcf_index'], cached['cr_index'], cached['exc_index']))
                        continue
                    db.execute('delete from runs where source=? and member=? and offset=?',
                               (relative, member.filename, member.header_offset))
                seed = int(match[1])
                row = dict(source=relative, member=member.filename, member_offset=member.header_offset,
                           machine=machine, batch=batch, seed=seed, filename_seed=seed,
                           effective_seed_recorded=None, model_version='v0.2', result_sha256=None,
                           validation='valid', error='')
                key = None
                try:
                    raw = z.read(member)
                    row['result_sha256'] = sha(raw)
                except (OSError, zipfile.BadZipFile, RuntimeError) as error:
                    raw = None
                    bad_members += 1
                    row.update(validation='invalid', error=f'ZIP read: {error}')
                try:
                    match = PATTERN.fullmatch(name.parent.name)
                    if not match:
                        raise ValueError('unrecognized condition folder')
                    row.update(zip_pcf=match[1], zip_cr=match[2], zip_exc=match[3])
                    key = grid_key(match.groups())
                    seen.add(key)
                    row.update(identifiers(key))
                    if key not in planned or not start <= seed <= end:
                        raise ValueError('condition or seed outside archive plan')
                    row.update(zip(planned_fields(), planned[key]))
                    parent = str(name.parent)
                    if parent in metadata_errors or parent not in metadata:
                        raise ValueError(f'missing or invalid metadata: {metadata_errors.get(parent, "")}')
                    m = metadata[parent]
                    params = m['parameters']
                    if set(params) != set(PARAMETERS) or grid_key([params[p] for p in PARAMETERS]) != key:
                        raise ValueError('condition metadata mismatch')
                    if m['steps'] != 800 or m['runs'] != end-start+1:
                        raise ValueError('steps or runs metadata mismatch')
                    if start == 1 and m.get('seed_scheme') != 'seed = repetition index 1..runs':
                        raise ValueError('legacy seed scheme mismatch')
                    if start != 1 and (m.get('start_seed'), m.get('end_seed')) != (start, end):
                        raise ValueError('metadata seed range mismatch')
                    row.update(seed_confirmation='filename_and_experiment_seed_scheme',
                               specified_seed_start=start, specified_seed_end=end)
                    if raw is not None:
                        row.update(stats(raw))
                except (KeyError, ValueError, TypeError, DeprecationWarning) as error:
                    row.update(validation='invalid', error=f"{row['error']} {error}".strip())
                db.execute('insert into runs values (?,?,?,?,?,?)', (relative, member.filename,
                           member.header_offset, row.get('condition_id'), seed, json.dumps(row)))
                if count % 500 == 0:
                    db.commit()
    except (OSError, zipfile.BadZipFile, RuntimeError) as error:
        source.update(readability='failed', error=str(error))
        bad_members += 1
        db.execute('delete from runs where source=?', (relative,))
    source.update(actual_conditions=len(seen), actual_replicates=count, metadata_count=metadata_count,
                  zip_crc='failed' if bad_members else 'passed', damaged_members=bad_members,
                  unchanged_during_read=(snapshot.st_size, snapshot.st_mtime_ns) ==
                  (path.stat().st_size, path.stat().st_mtime_ns))
    db.execute('replace into archives values (?,?,?)', (relative, stamp if not bad_members else '', json.dumps(source)))
    db.execute('delete from in_progress where source=?', (relative,))
    db.commit()
    print(f'{relative} {count} runs {len(seen)} conditions CRC={source["zip_crc"]} {time.monotonic()-began:.1f}s', flush=True)


def planned_fields():
    return ['plan_pcf', 'plan_cr', 'plan_exc']


def main():
    import sys
    with (OUT / '.audit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with sqlite3.connect(OUT / 'checkpoint.sqlite3') as db:
            db.executescript('''
                create table if not exists archives (source primary key, stamp, details);
                create table if not exists in_progress (source primary key, stamp);
                create table if not exists runs (source, member, offset, condition, seed, details,
                                                  primary key (source, member, offset));
                create index if not exists runs_condition_seed on runs (condition,seed);
            ''')
            began = time.monotonic()
            for spec in sources():
                analyze_archive(db, spec)
            if '--scan-only' not in sys.argv:
                from finalize import finalize
                finalize(db, began)
            print(f'Elapsed {time.monotonic()-began:.1f}s; peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss} bytes', flush=True)


if __name__ == '__main__':
    main()
