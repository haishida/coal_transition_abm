import csv
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parent.parent
src = root / "figure7_source.csv"
keys = ["fuel_needs_pc", "cultivable_rate", "ex_cost_Coal"]
with src.open() as f:
    pool = list(csv.DictReader(f))
used = []
out = []
targets = [("high", .95), ("high", .97), ("high", .99),
           ("low", .01), ("low", .03), ("low", .05),
           ("boundary", .20), ("boundary", .40), ("boundary", .60), ("boundary", .80),
           ("boundary", .40), ("boundary", .60)]
for index, (group, target) in enumerate(targets, 1):
    candidates = [row for row in pool if row not in used]
    mean = lambda row: float(row["mean_600_799_mean"])
    gap = min(abs(mean(row) - target) for row in candidates)
    nearby = [row for row in candidates if abs(mean(row) - target) <= gap + .015
              and (group != "high" or mean(row) >= .90)
              and (group != "low" or mean(row) <= .10)]
    def rank(row):
        repeats = sum(sum(other[key] == row[key] for other in used) for key in keys)
        return repeats, abs(mean(row) - target), tuple(float(row[key]) for key in keys)
    row = min(nearby, key=rank)
    used.append(row)
    out.append(dict(experiment=f"food_{index:02d}", **{key: row[key] for key in keys},
                    group=group, reference_target=target, reference_mean=mean(row),
                    reference_n=row["n_runs"], reference_zip=row["source_zip"],
                    source_sha256=hashlib.sha256(src.read_bytes()).hexdigest()))
with (Path(__file__).parent / "pilot_conditions.csv").open("x", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(out[0]))
    writer.writeheader()
    writer.writerows(out)
