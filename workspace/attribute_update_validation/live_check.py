"""Read-only progress check against Figure 7 for committed replicates."""
import argparse
from collections import Counter

from run import HERE, compare, original, plans

parser = argparse.ArgumentParser()
parser.add_argument("stage", choices=("paired", "space"), default="paired", nargs="?")
args = parser.parse_args()
_, labels, references = plans()
checkpoints = sorted((HERE / "runs/fixed_observed").glob("*/*/complete.json"))
if args.stage == "space":
    checkpoints = [flag for flag in checkpoints
                   if flag.parent.name == "1" and flag.parent.parent.name in labels]
    checkpoints.extend(sorted((HERE / "runs/fixed_space").glob("*/*/complete.json")))
counts = Counter()
for flag in checkpoints:
    condition, seed = flag.parent.parent.name, int(flag.parent.name)
    result, details = compare(original(references[condition, seed]),
                              (flag.parent / "model.csv").read_bytes())
    counts["completed"] += 1
    counts["bytes_equal"] += result["byte_equal"]
    counts["numerically_equal"] += result["numeric_equal"]
    if details:
        print(condition, seed, details)
print(dict(counts))
