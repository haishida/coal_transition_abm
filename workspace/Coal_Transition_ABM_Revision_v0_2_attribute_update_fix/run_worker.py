"""Isolated batch worker for the published model, with no changes to model equations."""
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--parameters', required=True, help='JSON object of Params overrides')
    p.add_argument('--jobs', required=True, help='JSON list of jobs with seed, output')
    p.add_argument('--steps', type=int, required=True)
    a = p.parse_args()
    # Params gets instantiated at import time by agents.py and model.py.
    os.environ['COAL_ABM_OVERRIDES'] = a.parameters
    from model import FossilModel
    jobs = json.loads(a.jobs)
    for job in jobs:
        output = Path(job['output'])
        if output.exists():
            continue
        seed = int(job['seed'])
        random.seed(seed)
        np.random.seed(seed)
        # Seed both Python global random and Mesa model RNG before any initialization.
        model = FossilModel(seed=seed)
        for _ in range(a.steps):
            model.step()
        output.parent.mkdir(parents=True, exist_ok=True)
        tmp = output.with_suffix('.tmp')
        model.df.to_csv(tmp, index=False)
        os.replace(tmp, output)
        print(f'FINISHED {output}', flush=True)

if __name__ == '__main__':
    main()
