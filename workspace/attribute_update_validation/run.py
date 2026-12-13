"""Replicate-level checkpoints and Figure 7 provenance checks."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import argparse
import csv
from decimal import Decimal
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT / "Coal_Transition_ABM_Revision_v0_2"
FIX = ROOT / (BASE.name + "_attribute_update_fix")
SOURCES = ("agents.py", "model.py", "params.py", "stats.py")
PARAMS = ("fuel_needs_pc", "cultivable_rate", "ex_cost_Coal")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(name, rows):
    if not rows:
        return
    target = HERE / name
    tmp = target.with_suffix(".tmp")
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, keys)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(target)


def plans():
    f7 = ROOT / "figure7_data_integration"
    grid = {
        tuple(Decimal(row[k]) for k in ("pcf", "cr", "exc")): row["condition_id"]
        for row in read(f7 / "condition_coverage.csv")
    }
    expected = {(Decimal(p) / 2, Decimal(c) / 10, Decimal(e) / 100)
                for p in range(1, 11) for c in range(1, 11) for e in range(1, 11)}
    assert set(grid) == expected and len(set(grid.values())) == 1000
    choices = read(ROOT / "Coal_Transition_ABM_Revision_v0_3_food_initialization"
                   / "food_initialization_validation/pilot_conditions.csv")
    labels = {grid[tuple(Decimal(row[k]) for k in PARAMS)]: row["experiment"]
              for row in choices}
    assert len(labels) == 12 and set(labels.values()) == {f"food_{i:02}" for i in range(1, 13)}
    conditions = {identifier: dict(zip(PARAMS, map(float, values)))
                  for values, identifier in grid.items()}
    references = {}
    with (f7 / "replicate_manifest.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["condition_id"], int(row["seed"])
            if row["validation"] != "valid" or not (
                key[1] == 1 or (key[1] <= 20 and key[0] in labels)
            ):
                continue
            assert key not in references, key
            references[key] = row
    target_keys = {(identifier, 1) for identifier in conditions}
    target_keys.update((identifier, seed) for identifier in labels for seed in range(1, 21))
    assert len(references) == 1228 and set(references) == target_keys
    return conditions, labels, references


def original(ref):
    with ZipFile(ROOT / ref["source"]) as archive:
        data = archive.read(ref["member"])
    assert sha(data) == ref["result_sha256"]
    return data


def compare(a, b):
    left = list(csv.reader(io.StringIO(a.decode())))
    right = list(csv.reader(io.StringIO(b.decode())))
    assert len(left) == len(right) == 802 and left[0] == right[0]
    assert [int(row[0]) for row in left[1:]] == [0, *range(800)]
    assert [row[0] for row in left[1:]] == [row[0] for row in right[1:]]
    details = []
    for idx, column in enumerate(left[0]):
        changes = [(row, abs(Decimal(x[idx]) - Decimal(y[idx])))
                   for row, (x, y) in enumerate(zip(left[1:], right[1:]))
                   if Decimal(x[idx]) != Decimal(y[idx])]
        if changes:
            first = changes[0][0]
            last = changes[-1][0]
            details.append(dict(column=column, first="initial" if not first else first - 1,
                                last="initial" if not last else last - 1,
                                rows_different=len(changes), max_abs=str(max(x[1] for x in changes))))
    return dict(byte_equal=a == b, numeric_equal=not details,
                differing_columns=" ".join(x["column"] for x in details)), details


def run(source, variant, condition, overrides, seed, observe):
    output = HERE / "runs" / variant / condition / str(seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(condition=condition, variant=variant, overrides=overrides, seed=seed,
                python_seed=seed, numpy_seed=seed, mesa_seed=seed, steps=800,
                observe=observe, sources={name: sha((source / name).read_bytes()) for name in SOURCES},
                worker=sha((HERE / "worker.py").read_bytes()), environment=ENVIRONMENT)
    if output.exists():
        done = json.loads((output / "complete.json").read_text())
        assert done["configuration"] == meta
        for name, digest in done["outputs"].items():
            assert sha((output / name).read_bytes()) == digest
        return output
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="working-") as temporary:
        work = Path(temporary) / "result"
        cmd = [sys.executable, str(HERE / "worker.py"), str(source), json.dumps(overrides),
               str(seed), str(work)]
        if observe:
            cmd.append("--observe")
        start = time.monotonic()
        subprocess.run(cmd, check=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        done = dict(configuration=meta, seconds=time.monotonic() - start,
                    outputs={p.name: sha(p.read_bytes()) for p in work.iterdir()})
        (work / "complete.json").write_text(json.dumps(done, indent=2) + "\n")
        work.rename(output)
    print(f"{variant} {condition} {seed} {done['seconds']:.2f}s", flush=True)
    return output


@contextmanager
def lock():
    with (HERE / "run.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def main():
    global ENVIRONMENT
    from importlib.metadata import version
    ENVIRONMENT = dict(python=sys.version, platform=platform.platform(),
                       **{name: version(name) for name in ("numpy", "pandas", "mesa")})
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("gate", "paired", "space"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    with lock():
        execute(args)


def assess_mac(workers):
    import re
    import shutil
    import statistics

    checkpoints = list((HERE / "runs/fixed_observed").glob("*/*/complete.json"))
    durations = [json.loads(path.read_text())["seconds"] for path in checkpoints]
    cpu = os.cpu_count() or 1
    loads = [os.getloadavg()[0]]
    for _ in range(2):
        if loads[-1] <= cpu:
            break
        time.sleep(10)
        loads.append(os.getloadavg()[0])
    load = max(loads[-2:]) if len(loads) > 1 else loads[-1]
    free_disk_gib = shutil.disk_usage(HERE).free / (1024 ** 3)
    memory_free = None
    if sys.platform == "darwin":
        memory = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True)
        match = re.search(r"free percentage: (\d+)%", memory.stdout)
        if match:
            memory_free = int(match[1])
    width = min(workers, max(1, cpu // 2), int(cpu - load))
    eligible = (sys.platform == "darwin" and len(checkpoints) == 240
                and memory_free is not None and memory_free >= 20
                and free_disk_gib >= 2 and width >= 1)
    duration = statistics.median(durations) if durations else 0
    decision = "Macでの追加検証を開始。" if eligible else "現時点のMacの空き資源を踏まえ、追加検証は保留。"
    activity = subprocess.run(["lsof", "-a", "-d", "cwd", "-c", "python3", "-F", "n"],
                              capture_output=True, text=True)
    directories = sorted({Path(line[1:]).name for line in activity.stdout.splitlines()
                          if line.startswith("n" + str(ROOT) + "/")
                          and Path(line[1:]).name != HERE.name})
    others = ("同時作業の実行ディレクトリ " + "、".join(directories) + "。"
              if directories else "")
    report = (
        f"{decision} 論理CPU {cpu}、直近1分の負荷 {load:.2f}、"
        f"メモリ空き指標 {memory_free}%、ストレージ空き {free_disk_gib:.1f} GiB。"
        f"第3段階の反復実測中央値 {duration:.2f} 秒、"
        f"988反復・{max(1, width)}並列の単純見積もり {duration*988/max(1, width)/60:.1f} 分。"
        f"実時間は条件別負荷と他作業の影響を受ける。{others}\n"
    )
    if not eligible:
        report += (f"再開時の推奨環境は他作業の終了後のMacBook Pro。"
                   f"6並列を確保できる場合の概算は{duration*988/6/60:.1f}分。"
                   "OCTOPUSでの実施は別途承認が必要。\n")
    (HERE / "stage4_mac_assessment.md").write_text(report)
    if not eligible:
        raise SystemExit(report)
    return width


def execute(args):
    conditions, labels, refs = plans()
    gate = [(identifier, seed) for identifier, label in labels.items()
            if label in ("food_03", "food_06", "food_09") for seed in range(1, 4)]
    paired = [(identifier, seed) for identifier in labels for seed in range(1, 21)]
    save("experiment_conditions.csv", [dict(condition=key, label=labels.get(key, ""), **values)
                                       for key, values in conditions.items()])
    save("replicate_manifest.csv", [dict(condition=key[0], seed=key[1], source=ref["source"],
                                        member=ref["member"], sha256=ref["result_sha256"],
                                        seed_evidence=ref["seed_confirmation"])
                                     for key, ref in refs.items()])

    def baseline(key):
        identifier, seed = key
        base = run(BASE, "baseline", identifier, conditions[identifier], seed, False)
        out = (base / "model.csv").read_bytes()
        result, details = compare(original(refs[key]), out)
        return dict(condition=identifier, label=labels[identifier], seed=seed, **result,
                    details=json.dumps(details))

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(baseline, gate))
        save("baseline_reproducibility_results.csv", results)
        if not all(row["numeric_equal"] for row in results):
            raise SystemExit("Figure 7 baseline trajectory differs. Main runs blocked.")
        if args.stage == "gate":
            return
        space_width = None
        if args.stage == "space":
            prior = read(HERE / "paired_comparison_results.csv")
            if len(prior) != 240 or any(row["numeric_equal"] != "True" for row in prior):
                raise SystemExit("Stage 4 blocked by stage 3.")
            space_width = assess_mac(args.workers)
        subprocess.run([sys.executable, str(HERE / "controlled.py")], check=True)
        def observed_gate(key):
            identifier, seed = key
            for variant, source in (("baseline", BASE), ("fixed", FIX)):
                off = run(source, variant, identifier, conditions[identifier], seed, False)
                on = run(source, variant + "_observed", identifier, conditions[identifier], seed, True)
                if (off / "model.csv").read_bytes() != (on / "model.csv").read_bytes():
                    raise RuntimeError(f"Observation changed {variant} {key}")
            return dict(condition=identifier, seed=seed, baseline_on_off=True, fixed_on_off=True)
        save("observation_compatibility.csv", list(pool.map(observed_gate, gate)))

        def candidate(key):
            identifier, seed = key
            observed = identifier in labels
            variant = "fixed_observed" if observed else "fixed_space"
            fixed = run(FIX, variant, identifier, conditions[identifier], seed, observed)
            result, details = compare(original(refs[key]), (fixed / "model.csv").read_bytes())
            return dict(condition=identifier, label=labels.get(identifier, ""), seed=seed,
                        **result, details=json.dumps(details))
        keys = paired if args.stage == "paired" else [(identifier, 1) for identifier in conditions]
        output = "paired_comparison_results.csv" if args.stage == "paired" else "parameter_space_validation_results.csv"
        if space_width is None:
            save(output, list(pool.map(candidate, keys)))
        else:
            with ThreadPoolExecutor(max_workers=space_width) as space_pool:
                save(output, list(space_pool.map(candidate, keys)))


if __name__ == "__main__":
    main()
