"""Redraw the approved Figure 7 candidate B from the 419 saved vertices."""
import argparse
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "workspace/figure7_manuscript_preparation"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    spec = importlib.util.spec_from_file_location("f7", SOURCE / "make_figures.py")
    f7 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(f7)
    table = f7.pd.read_csv(SOURCE / "figure7_contour_coordinates.csv", float_precision="round_trip")
    table = table[(table.dataset == "n100") & (table.method == "native10")
                  & table.threshold_pp.isin(f7.BODY)]
    if len(table) != 419:
        raise ValueError("Unexpected Figure 7 vertex count")
    paths = {("n100", "native10", t, p): [] for t in f7.BODY for p in f7.P}
    for (threshold, pcf, branch), rows in table.groupby(["threshold_pp", "pcf", "branch"], sort=True):
        if list(rows.vertex) != list(range(len(rows))):
            raise ValueError("Unexpected Figure 7 vertex order")
        paths["n100", "native10", threshold, pcf].append(rows[["exc", "cr"]].to_numpy())
    out.mkdir(parents=True, exist_ok=False)
    f7.candidate(paths, out, "B")


if __name__ == "__main__":
    main()
