"""Resolve replicate identities, aggregate, verify and package F7-001."""
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import resource
import statistics
import sys
import time
import zipfile

import numpy as np
import scipy
from scipy.stats import t

from audit import (GRID, MODEL, OCT, OUT, PLAN, RECORD, ROOT, THRESHOLDS, file_hash,
                   grid_key, identifiers, sha, sources, stats)

PACKAGE = ROOT / 'figure7_data_integration_review_package.zip'
STAGE = OUT / '.staging'
MODEL_FILES = ('agents.py', 'model.py', 'params.py', 'stats.py', 'experiment_runner.py',
               'figure7_additional_100runs_plan/experiment_runner_extended.py', 'run_worker.py',
               'requirements.txt')
TRANSFER = MODEL / 'octopus_figure7_additional_100runs.zip'


def write_csv(name, rows, fields=()):
    delimiter = list(dict.fromkeys([*fields, *(key for row in rows for key in row)]))
    with (STAGE / f'{name}.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, delimiter)
        writer.writeheader()
        writer.writerows(rows)


def report(name, body):
    (STAGE / f'{name}.md').write_text(f'# F7-001｜{body.strip()}\n', encoding='utf-8')


def descriptive(row, name, values):
    values = [v for v in values if v is not None]
    n = len(values)
    average = statistics.mean(values) if n else None
    sd = statistics.stdev(values) if n > 1 else None
    row[f'{name}_mean'] = average
    row[f'{name}_sd'] = sd
    return values, n, average, sd


def condition_statistics(identity, records, present):
    row = dict(identity, expected_replicates=100, actual_replicates=present,
               structurally_valid_replicates=len(records))
    values, n, mean, sd = descriptive(row, 'coal_share', [r['coal_share_late_mean'] for r in records])
    se = sd/math.sqrt(n) if sd is not None else None
    margin = se*t.ppf(.975, n-1) if se is not None else None
    row.update(valid_replicates=n, undefined_replicates=len(records)-n,
               undefined_reason='全終盤更新で非doll燃料ゼロ',
               coal_share_se=se, coal_share_ci95_lower=mean-margin if margin is not None else None,
               coal_share_ci95_upper=mean+margin if margin is not None else None)
    for name, quantile in [('min', 0), ('p05', .05), ('p25', .25), ('median', .5),
                           ('p75', .75), ('p95', .95), ('max', 1)]:
        row[f'coal_share_{name}'] = np.quantile(values, quantile) if n else None
    for threshold in THRESHOLDS:
        row[f'fraction_gt_{threshold}_among_defined'] = sum(x > threshold/100 for x in values)/n if n else None
        row[f'fraction_ge_{threshold}_among_defined'] = sum(x >= threshold/100 for x in values)/n if n else None
    for flag in ('final_zero_population', 'zero_population_pre_coal', 'zero_population_post_coal',
                 'population_recovery_after_positive_and_zero', 'possible_intervention_reappearance'):
        row[f'{flag}_replicates'] = sum(r[flag] for r in records)
        row[f'{flag}_fraction'] = row[f'{flag}_replicates']/len(records) if records else None
    row['any_update_zero_population_replicates'] = sum(r['first_zero_population_step'] is not None for r in records)
    row['any_late_zero_fuel_replicates'] = sum(r['late_zero_total_fuel_steps'] > 0 for r in records)
    row['all_late_zero_fuel_fraction'] = (len(records)-n)/len(records) if records else None
    row['late_zero_fuel_steps'] = sum(r['late_zero_total_fuel_steps'] for r in records)
    for metric in ('stored_ratio_mean_late', 'population_late_mean', 'population_final', 'coal_procured_late_mean',
                   'coal_procured_final', 'coal_share_ratio_of_period_totals', 'human_agent_count_late_mean',
                   'cropland_cells_late_mean', 'forest_cells_late_mean', 'degraded_cells_late_mean',
                   'wood_stock_late_mean', 'wood_procured_late_mean', 'total_fuel_procured_late_mean',
                   'fuel_demand_late_mean', 'unmet_fuel_demand_late_mean'):
        descriptive(row, metric, [r[metric] for r in records])
    for name in ('coal_share', 'population', 'coal_procured', 'cropland_cells', 'forest_cells',
                 'wood_stock', 'wood_procured'):
        for suffix in ('600_699', '700_799', 'difference', 'absolute_difference'):
            field = f'{name}_{suffix}'
            descriptive(row, field, [r[field] for r in records])
    return row


def verify_sample(record, archive):
    raw = archive.read(record['member'])
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    tail = [r for r in rows[1:] if 600 <= int(r['Step']) <= 799]
    direct = [float(r['Coal_share']) for r in tail
              if float(r['Annual_coal_production']) > 0 or float(r['Average_wood_cost']) > 0]
    equivalent = dict(data_rows=len(rows), late_rows=len(tail), valid_share_steps=len(direct),
                      late_zero_total_fuel_steps=len(tail)-len(direct),
                      stored_ratio_mean_late=statistics.mean(float(r['Coal_share']) for r in tail),
                      coal_share_late_mean=statistics.mean(direct) if direct else None,
                      coal_share_late_sd=statistics.pstdev(direct) if direct else None,
                      coal_share_late_median=statistics.median(direct) if direct else None,
                      population_late_mean=statistics.mean(float(r['Population']) for r in tail),
                      coal_procured_late_mean=statistics.mean(float(r['Annual_coal_production']) for r in tail),
                      final_zero_population=int(float(tail[-1]['Population']) == 0),
                      first_zero_population_step=next((int(r['Step']) for r in rows[1:] if float(r['Population']) == 0), None))
    for result in equivalent:
        observed, reference = record[result], equivalent[result]
        passed = observed == reference or (observed is not None and reference is not None and
                                            math.isclose(observed, reference, rel_tol=1e-12, abs_tol=1e-12))
        yield dict(source=record['source'], member=record['member'], condition_id=record['condition_id'],
                   seed=record['seed'], metric=result, production_value=observed, independent_value=reference,
                   passed=int(passed and sha(raw) == record['result_sha256']))


def compare_folders(inventory, manifests):
    """Compare the three extracted Mac copies byte for byte without counting them."""
    results, duplicates, conflicts = [], [], []
    for source in inventory:
        original = ROOT / source['source']
        folder = original.with_suffix('')
        if not folder.is_dir() or source.get('role') != 'figure7_primary':
            continue
        by_path = {str(Path(r['member']).relative_to(folder.name)): r
                   for r in manifests[source['source']] if Path(r['member']).parts[0] == folder.name}
        fingerprint = hashlib.sha256()
        seen = set()
        counters = Counter()
        byte_count = 0
        for file in sorted(folder.rglob('*')):
            if not file.is_file():
                continue
            local = str(file.relative_to(folder))
            file_stat = file.stat()
            byte_count += file_stat.st_size
            # macOS File Provider dataless entries would hydrate a second copy of the data.
            if getattr(file_stat, 'st_flags', 0) & 0x40000000:
                counters['placeholders'] += 1
                if local in by_path:
                    seen.add(local)
                    counters['unverified_runs'] += 1
                elif file.name.startswith('run_') and file.suffix == '.csv':
                    counters['extra'] += 1
                    conflicts.append(dict(other_reference=str(file.relative_to(ROOT)),
                                          type='extracted_unmapped_placeholder'))
                fingerprint.update(f'{local}\0PLACEHOLDER:{file_stat.st_size}\n'.encode())
                continue
            try:
                digest = file_hash(file)
            except OSError as error:
                digest = None
                counters['unreadable'] += 1
                print(file, error, flush=True)
            fingerprint.update(f'{local}\0{digest}\n'.encode())
            if file.name == 'experiment.json':
                counters['metadata'] += 1
            if not file.name.startswith('run_') or file.suffix != '.csv':
                continue
            if local in by_path:
                seen.add(local)
                original_record = by_path[local]
                entity = {key: original_record.get(key) for key in
                          ('condition_id', 'seed', 'source', 'member', 'result_sha256')}
                entity.update(other_reference=str(file.relative_to(ROOT)), other_sha256=digest)
                if digest == original_record['result_sha256'] and digest is not None:
                    counters['identical'] += 1
                    duplicates.append(dict(entity, type='extracted_byte_identical'))
                else:
                    counters['different'] += 1
                    conflicts.append(dict(entity, type='extracted_different_or_unreadable'))
            else:
                counters['extra'] += 1
                conflicts.append(dict(other_reference=str(file.relative_to(ROOT)), other_sha256=digest,
                                      type='extracted_unmapped_run'))
        results.append(dict(source=str(folder.relative_to(ROOT)), filename=folder.name,
                            role='extracted_copy', model_version='v0.2', machine=source['machine'],
                            expected_conditions=source['expected_conditions'], expected_replicates=source['expected_replicates'],
                            actual_conditions=len({Path(name).parent for name in seen}),
                            actual_replicates=len(seen)+counters['extra'], size_bytes=byte_count,
                            sha256=fingerprint.hexdigest(), zip_crc='not_applicable_directory_tree_digest',
                            readability='failed' if counters['unreadable'] else
                            'partial_dataless' if counters['placeholders'] else 'ok', execution_log='未確認',
                            metadata_count=counters['metadata'], provenance='compared_with_primary_zip',
                            identical_runs=counters['identical'], differing_runs=counters['different'],
                            dataless_files=counters['placeholders'], unverified_copy_runs=counters['unverified_runs'],
                            extra_runs=counters['extra'], absent_copy_runs=len(by_path)-len(seen)))
    return results, duplicates, conflicts


def provenance():
    rows = []
    package_sha = file_hash(TRANSFER)
    with zipfile.ZipFile(TRANSFER) as z:
        assert z.testzip() is None
        for name in MODEL_FILES:
            current = file_hash(MODEL / name)
            packed = sha(z.read(name))
            rows.append(dict(file=name, workspace_sha256=current, transfer_member_sha256=packed,
                             workspace_equals_transfer=int(current == packed), transfer_zip_sha256=package_sha))
        for _, plan, _, batch, _, start, _ in sources():
            if start == 21:
                name = str(plan.relative_to(MODEL))
                current = file_hash(plan)
                packed = sha(z.read(name))
                rows.append(dict(file=name, workspace_sha256=current, transfer_member_sha256=packed,
                                 workspace_equals_transfer=int(current == packed), transfer_zip_sha256=package_sha))
    write_csv('source_code_provenance', rows)
    with zipfile.ZipFile(RECORD) as z:
        assert z.testzip() is None
        write_csv('octopus_record_inventory', [dict(member=n, sha256=sha(z.read(n))) for n in z.namelist()])
    return package_sha, rows


def write_transfer_validation(inventory):
    reference = OUT / 'octopus_remote_sha256.csv'
    remote = {}
    if reference.exists():
        with reference.open(newline='', encoding='utf-8-sig') as stream:
            remote = {row['filename']: row['sha256'].strip().lower() for row in csv.DictReader(stream)}
    rows = []
    for source in inventory:
        if source['role'] != 'figure7_primary' or not isinstance(source['batch'], int):
            continue
        name = source['filename']
        local = source.get('sha256')
        expected = remote.get(name)
        rows.append(dict(batch=source['batch'], filename=name, local_sha256=local, octopus_sha256=expected,
                         status=('matches' if local == expected else 'mismatch') if expected else 'awaiting_D3_002'))
    write_csv('octopus_transfer_validation', rows)
    return all(row['status'] != 'mismatch' for row in rows)


def write_octopus_log_validation(by_source):
    import re
    rows = []
    with zipfile.ZipFile(RECORD) as z:
        for path, plan, _, _, _, _, _ in sources():
            if not isinstance(plan, str):
                continue
            name = path.stem.removeprefix('results_') + '.log'
            log = z.read(name).decode()
            entries = []
            for condition, seeds in re.findall(r'^OK (\S+) seeds \[([^\]]*)\]', log, re.M):
                entries.extend((condition, int(seed)) for seed in seeds.split(','))
            expected = {(r['condition_id'], r['seed']) for r in by_source[str(path.relative_to(ROOT))]}
            rows.append(dict(log=name, log_sha256=sha(log.encode()), logged_successes=len(entries),
                             logged_missing_pairs=len(expected-set(entries)),
                             logged_extra_pairs=len(set(entries)-expected),
                             duplicate_success_lines=len(entries)-len(set(entries)),
                             termination_confirmed=int('Experiment completed.' in log)))
    write_csv('octopus_log_validation', rows)
    return all(not (r['logged_missing_pairs'] or r['logged_extra_pairs'] or r['duplicate_success_lines'])
               and r['termination_confirmed'] for r in rows)


def ancillary_inventory():
    paths = [*MODEL.glob('results*.zip'), *OCT.glob('*.zip'), *MODEL.glob('results*')]
    known = {spec[0] for spec in sources()}
    for path in sorted(set(paths)):
        if path in known or path.with_suffix('.zip') in known:
            continue
        if path.is_dir():
            yield dict(source=str(path.relative_to(ROOT)), filename=path.name, role='excluded_other_experiment_directory',
                       actual_replicates=sum(1 for _ in path.glob('*/run_*.csv')), readability='not_checked')
        elif path.suffix == '.zip':
            with zipfile.ZipFile(path) as z:
                names = [n for n in z.namelist() if '/run_' in n and n.endswith('.csv')]
                yield dict(source=str(path.relative_to(ROOT)), filename=path.name, role='excluded_other_experiment_or_plan',
                           actual_replicates=len(names), actual_conditions=len({str(Path(n).parent) for n in names}),
                           size_bytes=path.stat().st_size, sha256=file_hash(path), readability='index_read',
                           zip_crc='outside_scope')


def finalize(db, start):
    STAGE.mkdir(exist_ok=True)
    inventory = [json.loads(x[0]) for x in db.execute('select details from archives order by source')]
    expected = [dict(identifiers(key), seed=seed) for key in GRID for seed in range(1, 101)]
    write_csv('expected_condition_seed_inventory', expected)
    master = {(row['condition_id'], row['seed']): row for row in expected}
    by_source = defaultdict(list)
    indexed = defaultdict(list)
    invalid = []
    manifest = []
    # Read one condition at a time below so rich time-series metrics do not accumulate in RAM.
    manifest_fields = ('source', 'member', 'member_offset', 'machine', 'batch', 'seed', 'filename_seed',
                       'effective_seed_recorded', 'model_version', 'result_sha256', 'validation', 'error',
                       'zip_pcf', 'zip_cr', 'zip_exc', 'condition_id', 'pcf', 'cr', 'exc',
                       'pcf_index', 'cr_index', 'exc_index', 'plan_pcf', 'plan_cr', 'plan_exc',
                       'specified_seed_start', 'specified_seed_end', 'seed_confirmation', 'data_rows', 'late_rows')
    for (payload,) in db.execute('select details from runs order by source,member,offset'):
        row = json.loads(payload)
        item = {key: row.get(key) for key in manifest_fields}
        manifest.append(item)
        reference = {k: item[k] for k in ('source', 'member', 'member_offset', 'condition_id', 'seed',
                                          'result_sha256', 'validation')}
        by_source[reference['source']].append(reference)
        identity = item['condition_id'], item['seed']
        if identity in master:
            indexed[identity].append(reference)
        if item['validation'] != 'valid':
            invalid.append(item)
    copies, duplicates, conflicts = compare_folders(inventory, by_source)
    blocked = {(c.get('condition_id'), c.get('seed')) for c in conflicts}
    coverage, conditions, missing, verification = [], [], [], []
    observed_zero = Counter()
    fuel_totals = Counter()
    absolute_differences = []
    sample_counts = Counter()
    valid_count = unique = data_rows = late_rows = 0
    condition_ids = {row['condition_id'] for row in manifest if row['condition_id']}
    baseline = {}
    with (MODEL / 'figure7_integrated_analysis_800/run_summary.csv').open(newline='') as file:
        for row in csv.DictReader(file):
            baseline[(row['source_zip'], row['zip_member'])] = float(row['mean_600_799'])
    baseline_seen = baseline_mismatch = 0
    baseline_max_error = 0
    fuel_fields = ('condition_id', 'seed', 'source', 'member', 'fuel_check', 'independent_recalc_steps',
                   'zero_total_fuel_steps', 'late_zero_total_fuel_steps', 'zero_coal_steps',
                   'positive_coal_no_wood_steps', 'wood_positive_steps')
    with ((STAGE / 'figure7_replicate_summary.csv').open('w', newline='') as replicate_file,
          (STAGE / 'fuel_statistics_validation.csv').open('w', newline='') as fuel_file):
        replicate_writer = None
        fuel_writer = csv.DictWriter(fuel_file, fuel_fields, extrasaction='ignore')
        fuel_writer.writeheader()
        for key in GRID:
            identity = identifiers(key)
            condition_id = identity['condition_id']
            present = []
            admitted = []
            for seed in range(1, 101):
                pair = condition_id, seed
                candidates = indexed[pair]
                if not candidates:
                    missing.append(master[pair])
                    continue
                present.append(seed)
                unique += 1
                signatures = {r['result_sha256'] for r in candidates}
                if len(candidates) > 1:
                    for candidate in candidates:
                        if len(signatures) > 1 or None in signatures:
                            conflicts.append(dict(candidate, type='primary_conflicting'))
                        else:
                            duplicates.append(dict(candidate, type='primary_byte_identical'))
                if pair in blocked or len(signatures) != 1 or None in signatures:
                    continue
                eligible = [r for r in candidates if r['validation'] == 'valid']
                if not eligible:
                    continue
                chosen = eligible[0]
                payload = db.execute('select details from runs where source=? and member=? and offset=?',
                                     (chosen['source'], chosen['member'], chosen['member_offset'])).fetchone()[0]
                record = json.loads(payload)
                if replicate_writer is None:
                    replicate_writer = csv.DictWriter(replicate_file, list(record))
                    replicate_writer.writeheader()
                replicate_writer.writerow(record)
                fuel_writer.writerow(record)
                valid_count += 1
                data_rows += record['data_rows']
                late_rows += record['late_rows']
                admitted.append(record)
                for name in ('zero_population_pre_coal', 'zero_population_post_coal', 'final_zero_population',
                             'late_zero_population_steps', 'population_positive_after_zero',
                             'population_recovery_after_positive_and_zero', 'possible_intervention_reappearance'):
                    observed_zero[name] += record[name]
                observed_zero['any_late_zero_population'] += record['late_zero_population_steps'] > 0
                diff = record['coal_share_absolute_difference']
                if diff is not None:
                    absolute_differences.append(diff)
                for name in ('independent_recalc_steps', 'zero_total_fuel_steps', 'late_zero_total_fuel_steps',
                             'zero_coal_steps', 'positive_coal_no_wood_steps', 'wood_positive_steps'):
                    fuel_totals[name] += record[name]
                fuel_totals['undefined_replicates'] += record['valid_share_steps'] == 0
                fuel_totals['partly_undefined_replicates'] += 0 < record['valid_share_steps'] < 200
                source = record['source']
                ref = (str((ROOT / source).relative_to(MODEL)), record['member'])
                if ref in baseline:
                    delta = abs(baseline[ref] - record['stored_ratio_mean_late'])
                    baseline_max_error = max(delta, baseline_max_error)
                    baseline_mismatch += delta > 1e-12
                    baseline_seen += 1
                category = (source, 'zero_fuel' if record['late_zero_total_fuel_steps'] else 'positive_fuel')
                if sample_counts[category] < 2:
                    with zipfile.ZipFile(ROOT / source) as z:
                        verification.extend(verify_sample(record, z))
                    sample_counts[category] += 1
            conditions.append(condition_statistics(identity, admitted, len(present)))
            coverage.append(dict(identity, expected_replicates=100, present_replicates=len(present),
                                 admitted_replicates=len(admitted), present_seeds=' '.join(map(str, present)),
                                 missing_seeds=' '.join(str(s) for s in range(1, 101) if s not in present),
                                 excluded_seeds=' '.join(str(s) for s in present if s not in {r['seed'] for r in admitted})))
        if replicate_writer is None:
            csv.writer(replicate_file).writerow(manifest_fields)
    write_csv('condition_coverage', coverage)
    write_csv('figure7_condition_summary', conditions)
    write_csv('replicate_manifest', manifest, manifest_fields)
    write_csv('missing_replicates', missing, tuple(expected[0]))
    exception_fields = ('type', 'condition_id', 'seed', 'source', 'member', 'result_sha256',
                        'other_reference', 'other_sha256')
    write_csv('duplicate_replicates', duplicates, exception_fields)
    write_csv('conflicting_replicates', conflicts, exception_fields)
    write_csv('invalid_replicates', invalid, manifest_fields)
    inventory.extend(copies)
    inventory.extend(ancillary_inventory())
    write_csv('source_archive_inventory', inventory)
    transfer_gate = write_transfer_validation(inventory)
    log_gate = write_octopus_log_validation(by_source)
    verification.append(dict(metric='legacy_stored_ratio_mean_all_initial_runs', production_value=baseline_seen,
                             independent_value=len(baseline), max_abs_difference=baseline_max_error,
                             passed=int(baseline_seen == len(baseline) and baseline_mismatch == 0)))
    from verify_outputs import verify
    verification.extend(verify(STAGE))
    previous = OUT / 'source_archive_inventory.csv'
    if previous.exists():
        def input_hashes(path):
            with path.open(newline='', encoding='utf-8') as stream:
                return {row['source']: row['sha256'] for row in csv.DictReader(stream)
                        if row['role'] == 'figure7_primary'}
        if input_hashes(previous) == input_hashes(STAGE / previous.name):
            for name in ('figure7_replicate_summary.csv', 'figure7_condition_summary.csv',
                         'replicate_manifest.csv', 'condition_coverage.csv'):
                before = file_hash(OUT / name)
                after = file_hash(STAGE / name)
                verification.append(dict(metric=f'replay_sha256:{name}', production_value=after,
                                         independent_value=before, passed=int(before == after)))
    write_csv('aggregation_validation', verification)
    package_sha, provenance_rows = provenance()
    primary = [r for r in inventory if r['role'] == 'figure7_primary']
    errors = sum(r.get('damaged_members', 0) for r in primary)
    source_gate = all(r.get('zip_crc') == 'passed' and r.get('unchanged_during_read') and
                      r.get('actual_conditions') == r['expected_conditions'] and
                      r.get('plan_actual_conditions') == r['expected_conditions'] and
                      r.get('actual_replicates') == r['expected_replicates'] and
                      file_hash(ROOT / r['source']) == r.get('sha256') for r in primary)
    passed = (len(primary) == 17 and source_gate and transfer_gate and log_gate and unique == valid_count == 100000 and
              not (missing or conflicts or invalid or errors) and data_rows == 80100000 and
              late_rows == 20000000 and len(conditions) == 1000 and
              sum(row['actual_replicates'] for row in conditions) == unique and
              all(v['passed'] for v in verification))
    status = '構造・一意性の監査に合格。来歴と比率には下記の検証限界あり' if passed else '暫定データ。監査に未合格'
    n_defined = valid_count-fuel_totals['undefined_replicates']
    mean_abs = statistics.mean(absolute_differences)*100 if absolute_differences else None
    overview = dict(status=status, structural_passed=passed, distinct_conditions=len(condition_ids),
                    unique_replicates=unique, admitted_replicates=valid_count, missing_replicates=len(missing),
                    identical_copies=len(duplicates), primary_duplicate_entries=sum(d['type']=='primary_byte_identical' for d in duplicates),
                    conflicts=len(conflicts), invalid_replicates=len(invalid), damaged_members=errors,
                    data_rows=data_rows, late_rows=late_rows, condition_rows=len(conditions),
                    defined_replicates=n_defined, fuel=dict(fuel_totals), population=dict(observed_zero),
                    mean_abs_late_window_difference_pp=mean_abs, source_hash_recheck_passed=source_gate,
                    octopus_log_passed=log_gate, remote_transfer_no_reported_mismatch=transfer_gate,
                    finalization_seconds=time.monotonic()-start, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (STAGE / 'audit_totals.json').write_text(json.dumps(overview, ensure_ascii=False, indent=2) + '\n')
    from reporting import write_reports
    write_reports(overview, inventory, verification, package_sha, provenance_rows)
    write_dictionary()
    package()
    print(json.dumps(overview, ensure_ascii=False), flush=True)


def write_dictionary():
    from reporting import definition
    rows = []
    for path in sorted(STAGE.glob('*.csv')):
        if path.name in ('statistics_definition.csv', 'data_dictionary.csv'):
            continue
        with path.open(newline='') as file:
            for name in next(csv.reader(file)):
                rows.append(dict(table=path.name, field=name, definition=definition(name),
                                 null='空欄は該当なし・未観測・算出不能。数値の0とは区別'))
    write_csv('data_dictionary', rows)
    write_csv('statistics_definition', [row for row in rows if row['table'] in
              ('figure7_replicate_summary.csv', 'figure7_condition_summary.csv', 'fuel_statistics_validation.csv')])


def package():
    sources_to_pack = sorted(OUT.glob('*.py')) + sorted(OUT.glob('*.sh'))
    files = sorted(STAGE.iterdir()) + sources_to_pack
    files += [OUT / 'scan.log'] if (OUT / 'scan.log').exists() else []
    sums = STAGE / 'SHA256SUMS.txt'
    sums.write_text(''.join(f'{file_hash(path)}  {path.name}\n' for path in files), encoding='utf-8')
    files.append(sums)
    temporary = PACKAGE.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for path in files:
            z.write(path, f'{OUT.name}/{path.name}')
    with zipfile.ZipFile(temporary) as z:
        assert z.testzip() is None
        for path in files:
            with z.open(f'{OUT.name}/{path.name}') as stream:
                assert hashlib.file_digest(stream, 'sha256').hexdigest() == file_hash(path), path
    for path in files:
        if path.parent == STAGE:
            os.replace(path, OUT / path.name)
    os.replace(temporary, PACKAGE)
    (OUT / 'package_verification.txt').write_text(
        f'F7-001\nCRC: PASS\nMember byte SHA-256: PASS ({len(files)} files)\nZIP SHA-256: {file_hash(PACKAGE)}\n',
        encoding='utf-8')
    print(f'verified {len(files)} package members: {PACKAGE}', flush=True)
