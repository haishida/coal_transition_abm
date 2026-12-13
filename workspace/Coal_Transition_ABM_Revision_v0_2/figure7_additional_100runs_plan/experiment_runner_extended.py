"""Run explicit seed ranges with validated checkpoints for the coal-transition ABM."""

import argparse
import csv
import fcntl
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import TextIOWrapper
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from experiment_runner import load_experiments, run_chunk

# Keep this schema in sync with FossilModel.update_df().
RESULT_COLUMNS = [
    'Step', 'Population', 'Annual_coal_production', 'Coal_share', 'Coal_favor_share',
    'Average_coal_ratio', 'Average_coal_cost', 'Average_wood_cost',
    'Average_coal_mileage', 'Average_wood_mileage', 'Cumulative_coal_production',
    'Coal_extraction_cost',
]


def complete_result(path, steps):
    try:
        with path.open('rb') as binary:
            if not binary.seek(0, os.SEEK_END):
                return False
            binary.seek(-1, os.SEEK_END)
            if binary.read(1) != b'\n':
                return False
            binary.seek(0)
            rows = csv.reader(TextIOWrapper(binary, encoding='utf-8', newline=''), strict=True)
            if next(rows, None) != RESULT_COLUMNS:
                return False
            # Initialization and the first call to step() both record Step 0.
            for step in chain((0,), range(steps)):
                row = next(rows, [])
                if len(row) != len(RESULT_COLUMNS) or row[0] != str(step):
                    return False
                if not all(math.isfinite(float(value)) for value in row[1:]):
                    return False
            return next(rows, None) is None
    except (FileNotFoundError, UnicodeError, csv.Error, ValueError):
        return False


def metadata(params, args):
    return {
        'parameters': params,
        'steps': args.steps,
        'runs': args.runs,
        'start_seed': args.start_seed,
        'end_seed': args.start_seed + args.runs - 1,
    }


def check_output(folder, desired):
    meta = folder / 'experiment.json'
    if folder.is_symlink() or meta.is_symlink():
        raise ValueError(f'Symbolic links are not supported for checkpoints: {folder}')
    if meta.exists():
        existing = json.loads(meta.read_text(encoding='utf-8'))
        if json.dumps(existing, sort_keys=True) != json.dumps(desired, sort_keys=True):
            raise ValueError(f'Output metadata does not match the requested experiment: {meta}')
    elif folder.exists() and any(folder.iterdir()):
        raise ValueError(f'Nonempty experiment folder has no metadata: {folder}')


def write_metadata(folder, desired):
    folder.mkdir(exist_ok=True)
    meta = folder / 'experiment.json'
    if not meta.exists():
        with TemporaryDirectory(prefix='.metadata-', dir=folder.parent) as staging:
            temporary_meta = Path(staging) / meta.name
            temporary_meta.write_text(json.dumps(desired, ensure_ascii=False, indent=2) + '\n',
                                      encoding='utf-8')
            os.replace(temporary_meta, meta)


def run_checked_chunk(folder, params, seeds, steps):
    # The unchanged worker skips existing output paths. Give it fresh staging
    # paths, then replace invalid results only after validating their replacements.
    with TemporaryDirectory(prefix='.runs-', dir=folder) as staging:
        jobs = [
            {'seed': seed, 'output': str(Path(staging) / f'run_{seed:04d}.csv')}
            for seed in seeds
        ]
        proc = run_chunk(params, jobs, steps)
        missing = []
        for job in jobs:
            staged = Path(job['output'])
            if complete_result(staged, steps):
                os.replace(staged, folder / staged.name)
            else:
                missing.append(job['seed'])
        if proc.returncode or missing:
            raise RuntimeError(f'worker exit={proc.returncode}, incomplete seeds={missing}\n'
                               f'{proc.stderr[-1200:]}')


def execute(root_out, experiments, args):
    # Check every condition before updating any checkpoint metadata or results.
    for name, params in experiments:
        check_output(root_out / name, metadata(params, args))

    tasks = []
    completed = 0
    for name, params in experiments:
        folder = root_out / name
        write_metadata(folder, metadata(params, args))
        pending = []
        for seed in range(args.start_seed, args.start_seed + args.runs):
            path = folder / f'run_{seed:04d}.csv'
            if path.is_symlink() or (path.exists() and not path.is_file()):
                raise ValueError(f'Unexpected checkpoint path: {path}')
            if complete_result(path, args.steps):
                completed += 1
            else:
                if path.exists():
                    print(f'INCOMPLETE {path}', flush=True)
                pending.append(seed)
        for start in range(0, len(pending), args.chunk_size):
            tasks.append((folder, params, pending[start:start + args.chunk_size]))

    total = len(experiments) * args.runs
    print(f'Planned: {total}, completed: {completed}, pending: {total - completed}',
          flush=True)
    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(run_checked_chunk, folder, params, seeds, args.steps): (folder, seeds)
            for folder, params, seeds in tasks
        }
        for future in as_completed(futures):
            folder, seeds = futures[future]
            try:
                future.result()
            except Exception as error:
                failures += 1
                print(f'FAILED {folder.name} seeds {seeds}: {error}', file=sys.stderr, flush=True)
            else:
                print(f'OK {folder.name} seeds {seeds}', flush=True)
    if failures:
        print(f'{failures} chunk(s) failed. Resume with the same experiment settings.',
              file=sys.stderr)
        return 1
    print('All requested simulations completed.', flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiments', default='experiments.csv')
    parser.add_argument('--start-seed', type=int, default=1, help='first seed (default: 1)')
    parser.add_argument('--runs', type=int, default=100, help='number of seeds per condition')
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--chunk-size', type=int, default=5)
    parser.add_argument('--output', default='results_extended')
    args = parser.parse_args()
    if min(args.start_seed, args.runs, args.steps, args.workers, args.chunk_size) < 1:
        parser.error('start-seed/runs/steps/workers/chunk-size must be positive')
    if args.start_seed + args.runs - 1 > 2**32 - 1:
        parser.error('last seed exceeds the NumPy worker seed limit')

    try:
        experiments = list(load_experiments(args.experiments))
        if any(None in params for _, params in experiments):
            raise ValueError('Experiment CSV has fields outside the header')
        if any(name == '.runner.lock' for name, _ in experiments):
            raise ValueError('Reserved experiment name: .runner.lock')
        root_out = Path(args.output).resolve()
        root_out.mkdir(parents=True, exist_ok=True)
        with (root_out / '.runner.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError(f'Another runner is using {root_out}') from None
            return execute(root_out, experiments, args)
    except (OSError, ValueError, AttributeError) as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
