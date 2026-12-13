"""One independently seeded T4 repetition, published atomically."""
import csv
import hashlib
import json
import os
import random
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np


def write_rows(path, rows):
    if rows:
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main(model_dir, parameters, seed, output, observed, manifest):
    os.environ["COAL_ABM_OVERRIDES"] = json.dumps(parameters)
    sys.path.insert(0, model_dir)
    from model import FossilModel, params

    random.seed(seed)
    np.random.seed(seed)
    model = FossilModel(seed=seed)
    if observed:
        from convertibility_observation import ConvertibilityObservation
        from forest_observation import install

        install()
        model.forest_observer = ConvertibilityObservation(model, params)
    for _ in range(800):
        model.step()

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".stage-", dir=output.parent) as tmp:
        result = Path(tmp) / "result"
        result.mkdir()
        model.df.to_csv(result / "model.csv", index=False)
        if observed:
            observer = model.forest_observer
            write_rows(result / "forest.csv", observer.rows)
            write_rows(result / "convertibility.csv", observer.convertibility_rows)
            write_rows(result / "initial_land.csv", [observer.initial_land])
        hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in result.iterdir()}
        (result / "run.json").write_text(json.dumps(dict(
            manifest=manifest, observed=observed, steps=800, parameters=asdict(params),
            overrides=parameters, python_seed=seed, numpy_seed=seed, mesa_seed=seed,
            regeneration_seed=model.regeneration_seed, output_sha256=hashes, status="complete")))
        result.rename(output)


if __name__ == "__main__":
    model_dir, encoded, seed, output, observed, manifest = sys.argv[1:]
    main(model_dir, json.loads(encoded), int(seed), Path(output), observed == "on", manifest)
