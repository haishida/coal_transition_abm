"""Compare initialized agent state and RNG states before any update."""
import json
import os
import random
import subprocess
import sys

from validate import HERE, REFERENCE, REPRESENTATIVE, SOURCE


def probe(condition, group):
    overrides = json.loads((REFERENCE / condition / "01" / "run.json").read_text())["overrides"]
    if group == "B":
        overrides["fuel_choice_mode"] = "cost_based"
    os.environ["COAL_ABM_OVERRIDES"] = json.dumps(overrides)
    sys.path.insert(0, str(SOURCE))
    import numpy as np
    from hashlib import sha256
    from introduction_observation import state_digest
    from model import FossilModel

    random.seed(1)
    np.random.seed(1)
    model = FossilModel(seed=1)
    print(sha256((state_digest(model) + repr(np.random.get_state())).encode()).hexdigest())


def main():
    import csv

    with (HERE / "initial_state_validation.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["condition", "seed", "A_sha256", "B_sha256", "passed"])
        for condition in sorted(REPRESENTATIVE):
            a, b = (subprocess.check_output([sys.executable, __file__, condition, g], text=True).strip()
                    for g in "AB")
            writer.writerow([condition, 1, a, b, a == b])
            assert a == b


if __name__ == "__main__":
    probe(*sys.argv[1:]) if len(sys.argv) > 1 else main()
