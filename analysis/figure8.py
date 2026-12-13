"""Replay the F7-007 analysis from the distributed condition summary."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "workspace"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for regenerated results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as temporary:
        working = Path(temporary)
        summary = "figure7_statistical_analysis/condition_uncertainty_summary.csv"
        archive = working / "conditions.zip"
        with ZipFile(archive, "w") as bundle:
            bundle.write(WORK / summary, summary)
        script = working / "analyze.py"
        shutil.copyfile(WORK / "F7-007" / script.name, script)
        subprocess.run([sys.executable, str(script), str(archive)], check=True)
        for filename in ("threshold_counts.csv", "grid_boundaries.csv",
                         "qualifying_grid_points.pdf", "qualifying_grid_points.png"):
            shutil.copyfile(working / filename, args.output / filename)


if __name__ == "__main__":
    main()
