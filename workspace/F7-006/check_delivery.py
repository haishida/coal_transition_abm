"""Independently reconcile the key claims and expected export shapes."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

out = Path(sys.argv[1])
shapes = {
    "condition_window_statistics": 72 * (6 * 5 + 2),
    "replicate_windows": 43200,
    "prefix_comparison": 7200,
    "population_events": 7200,
    "threshold_classification": 72 * 7 * 6,
    "threshold_transitions": 72 * 8 * 6,
    "paired_changes": 72 * 8,
    "replicate_changes": 7200 * 8,
    "dynamic_associations": 72 * 6 * 3,
    "figure7_matched_contrasts": 215 * 8,
    "observation_coverage": 72 * 6,
    "figure6d_timeseries": 3 * (6400 * 3 + 800 * 2),
}
for name, rows in shapes.items():
    data = pd.read_csv(out / f"{name}.csv")
    assert len(data) == rows and not data.duplicated().any(), name
    print(f"{name}: {rows:,} rows, unique", flush=True)

prefix = pd.read_csv(out/"prefix_comparison.csv")
assert prefix.byte_equal.all() and prefix.numeric_equal.all()
assert (prefix.historical_sha256 == prefix.long_prefix_sha256).all()
events = pd.read_csv(out/"population_events.csv")
assert (events[["zero_population_steps", "zero_fuel_steps"]] == 0).all().all()
assert events.wood_only_steps.sum() == 2274009

rep = pd.read_csv(out/"replicate_windows.csv")
seed = rep.pivot(index=["condition_id", "seed"], columns="start", values="share")
changes = pd.read_csv(out/"paired_changes.csv")
for first, expected in [(600, (21, 41, 72, 1090)), (4600, (20, 42, 72, 1104))]:
    x = (seed[6200] - seed[first]) * 100
    actual = changes[(changes["first"] == str(first)) & (changes["last"] == 6200)].set_index("condition_id")
    assert np.allclose(x.groupby("condition_id").mean().sort_index(), actual["mean"].sort_index())
    assert [(actual[f"sim_inside_{i}"]).sum() for i in [1, 2, 5]] == list(expected[:3])
    assert (x.abs() > 5).sum() == expected[3]

t = pd.read_csv(out/"threshold_transitions.csv")
t = t[(t["first"] == "600") & (t["last"] == 6200)]
assert list(t.assign(upmean=~t.first_ge & t.last_ge).groupby("threshold_pp").upmean.sum()) == [0, 1, 0, 1, 0, 0]
assert list(t.assign(downmean=t.first_ge & ~t.last_ge).groupby("threshold_pp").downmean.sum()) == [1, 0, 0, 0, 0, 0]
assert (t.n_pairs == 100).all()
plan = json.loads((out/"plan_and_model_check.json").read_text())
assert plan["result"] == "PASS" and plan["actual_trajectory_paths"] == 7200
for name in ("figure6d_candidate", "temporal_stability", "dynamic_associations"):
    assert (out/f"{name}.pdf").read_bytes().startswith(b"%PDF-")
    assert (out/f"{name}.png").read_bytes().startswith(b"\x89PNG")
print("PASS: export shapes, key numerical claims, matching hashes, plan and figure files")
