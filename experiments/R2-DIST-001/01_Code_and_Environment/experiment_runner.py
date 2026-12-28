"""Resumable, parallel experiment runner for coal-transition ABM.

Each subprocess runs one parameter set with multiple independent seeds.
Each run is checkpointed to its own CSV file. Run from a terminal:
    python experiment_runner.py --experiments experiments.csv --runs 100 --steps 200 --workers 4
"""
import argparse
import csv
import json
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def parse_value(s):
    if s is None or s == '':
        return None
    if str(s).lower() in ('true', 'false'):
        return str(s).lower() == 'true'
    try:
        return json.loads(s)
    except (ValueError, TypeError):
        return s


def load_experiments(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows or 'experiment' not in rows[0]:
        raise ValueError('CSV must contain a nonempty experiment column')
    names = set()
    for row in rows:
        name = row['experiment'].strip()
        if not name or '/' in name or '\\' in name or name in names or name in ('.', '..'):
            raise ValueError(f'Invalid/duplicate experiment name: {name!r}')
        names.add(name)
        yield name, {k: parse_value(v) for k, v in row.items() if k != 'experiment' and v not in ('', None)}


def run_chunk(params, jobs, steps):
    cmd = [sys.executable, str(ROOT / 'run_worker.py'), '--parameters', json.dumps(params),
           '--jobs', json.dumps(jobs), '--steps', str(steps)]
    return subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiments', default='experiments.csv')
    parser.add_argument('--runs', type=int, default=100)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--chunk-size', type=int, default=5)
    parser.add_argument('--output', default='results')
    args = parser.parse_args()
    if min(args.runs, args.steps, args.workers, args.chunk_size) < 1:
        parser.error('runs/steps/workers/chunk-size must be positive')
    root_out = Path(args.output).resolve()
    root_out.mkdir(parents=True, exist_ok=True)
    experiments = list(load_experiments(args.experiments))
    tasks = []
    for name, params in experiments:
        folder = root_out / name
        folder.mkdir(parents=True, exist_ok=True)
        meta = folder / 'experiment.json'
        desired = {'parameters': params, 'steps': args.steps, 'runs': args.runs,
                   'seed_scheme': 'seed = repetition index 1..runs'}
        if meta.exists():
            existing = json.loads(meta.read_text())
            if existing['parameters'] != params or existing['steps'] != args.steps:
                raise ValueError(f'Output folder {folder} belongs to different parameters or steps')
        else:
            meta.write_text(json.dumps(desired, ensure_ascii=False, indent=2) + '\n')
        jobs = [{'seed': i, 'output': str(folder / f'run_{i:04d}.csv')}
                for i in range(1, args.runs + 1)
                if not (folder / f'run_{i:04d}.csv').exists()]
        for start in range(0, len(jobs), args.chunk_size):
            tasks.append((name, params, jobs[start:start + args.chunk_size]))
    print(f'{len(experiments)} experiment(s), {sum(len(t[2]) for t in tasks)} pending run(s), {len(tasks)} chunk(s)', flush=True)
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run_chunk, p, jobs, args.steps): (name, jobs)
                   for name, p, jobs in tasks}
        for future in as_completed(futures):
            name, jobs = futures[future]
            try:
                proc = future.result()
                if proc.returncode:
                    errors.append((name, jobs, proc.stderr))
                    print(f'FAILED {name} seeds {[j["seed"] for j in jobs]}: {proc.stderr[-1200:]}', file=sys.stderr, flush=True)
                else:
                    print(f'OK {name} seeds {[j["seed"] for j in jobs]}', flush=True)
            except Exception as e:
                errors.append((name, jobs, str(e)))
                print(f'FAILED {name}: {e}', file=sys.stderr, flush=True)
    if errors:
        print(f'{len(errors)} chunk(s) failed; rerun same command to retry.', file=sys.stderr)
        sys.exit(1)
    print('All requested simulations completed.')

if __name__ == '__main__':
    main()
