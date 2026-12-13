"""Run one repetition; publish its complete directory atomically."""
import csv
import hashlib
import json
import os
import random
import resource
import sys
import tempfile
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        if rows:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def run(params, seed, steps, output, observed, manifest):
    os.environ["COAL_ABM_OVERRIDES"] = json.dumps(params)
    from model import FossilModel, params as actual
    from agents import Human

    start = time.monotonic()
    timestamp = datetime.now(timezone.utc).isoformat()
    random.seed(seed)
    np.random.seed(seed)
    model = FossilModel(seed=seed)
    if observed:
        from forest_observation import ForestObservation, install
        install()
        observer = ForestObservation(actual.forest_recovery_rate)
        observer.mine_step, observer.mine_position, observer.exist_mine = (
            actual.timing_put_mine, actual.mine_position, actual.exist_mine)
        model.forest_observer = observer
    for _ in range(steps):
        model.step()
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".stage-",dir=output.parent) as stage:
        completed = Path(stage)/"result"
        completed.mkdir()
        model.df.to_csv(completed/"model.csv",index=False)
        if observed:
            write_csv(completed/"forest.csv",observer.rows)
            write_csv(completed/"introduction.csv",observer.introduction)
        hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in completed.iterdir()}
        with (completed/"run.json").open("w") as f:
            json.dump(dict(seed=seed, python_seed=seed, numpy_seed=seed, mesa_seed=seed,
                           parameters=asdict(actual), overrides=params, observed=observed, steps=steps,
                           started_utc=timestamp, seconds=time.monotonic()-start, manifest=manifest,
                           peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                           status="complete", output_sha256=hashes),f)
        completed.rename(output)


if __name__ == "__main__":
    params, seed, steps, output, observed, manifest = sys.argv[1:]
    run(json.loads(params),int(seed),int(steps),Path(output),observed=="on",manifest)
