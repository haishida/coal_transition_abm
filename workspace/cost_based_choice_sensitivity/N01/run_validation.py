"""Run the 12 authorized verification cases. No production entry point."""
import fcntl
import hashlib
import json
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version

from worker import HERE, ROOT, SOURCE, sha

CONDITIONS = ("food_01", "food_06", "food_12")
VERSIONS = ("v0_2", "v0_2_attribute_update_fix", "v0_5_coal_introduction", "v0_6_cost_based_choice")


def main():
    sources = [*SOURCE.glob("*.py"), *HERE.glob("*.py")]
    for version_name in VERSIONS:
        parent = ROOT / f"Coal_Transition_ABM_Revision_{version_name}"
        sources += [parent / name for name in ("agents.py", "model.py", "params.py", "stats.py")]
    metadata = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                    packages={name: version(name) for name in ("mesa", "numpy", "pandas", "scipy")},
                    sha256={str(p.relative_to(ROOT)): sha(p) for p in sorted(sources)})
    (HERE / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    # Only sources used inside the worker affect reuse.
    signature = hashlib.sha256(json.dumps(
        [metadata["python"], metadata["packages"], sha(HERE / "worker.py"),
         [sha(p) for p in sorted(SOURCE.glob("*.py"))]]).encode()).hexdigest()

    def run(job):
        condition, group, obs = job
        log = HERE / "runs" / condition / f"{group}_{obs}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as output:
            subprocess.run([sys.executable, str(HERE / "worker.py"), *job, signature],
                           stdout=output, stderr=subprocess.STDOUT, check=True)
        print(*job, flush=True)

    jobs = [(c, g, obs) for obs in ("on", "off") for c in CONDITIONS for g in "AB"]
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(run, jobs))


if __name__ == "__main__":
    with (HERE / ".validation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
