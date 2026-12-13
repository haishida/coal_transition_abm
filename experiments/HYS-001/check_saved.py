"""Reconcile the HYS-001 saved formal aggregates without model execution."""
from collections import defaultdict
import csv
import math
from pathlib import Path
from statistics import mean, stdev

DATA = Path(__file__).resolve().parent / "inputs" / "official"
WINDOWS = (1400, 1600, 2200, 3000, 4600, 6200)
CONDITIONS = ("HYS-01", "HYS-02")
T_975_FAMILY_2 = 2.276003474751275


def read(name):
    with (DATA / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def compare(actual, expected):
    if not math.isclose(actual, float(expected), rel_tol=0, abs_tol=1e-10):
        raise ValueError(f"Saved value mismatch: {actual} vs {expected}")


def main():
    window_rows = read("period_records.csv")
    periods = {}
    grouped = defaultdict(list)
    for r in window_rows:
        condition, group = r["condition"], r["group"]
        seed, start = int(r["seed"]), int(r["period_start"])
        valid, missing = int(r["valid_rows"]), int(r["missing_rows"])
        assert int(r["period_end"]) == start + 199 and valid + missing == 200
        key = condition, group, seed, start
        assert key not in periods
        periods[key] = float(r["valid_share_pct"])
        grouped[condition, group, start].append((periods[key], valid, missing))
    assert set(periods) == {(c,g,s,w) for c in CONDITIONS for g in "ABC"
                            for s in range(1,101) for w in WINDOWS}
    groups = read("group_summary.csv")
    assert len(groups) == len({(r["condition"],r["group"],r["period_start"]) for r in groups}) == 36
    for r in groups:
        values, valid, missing = zip(*grouped[r["condition"],r["group"],int(r["period_start"])])
        assert len(values)==int(r["n_trajectories"])==100
        assert sum(valid)==int(r["valid_updates"]) and sum(missing)==int(r["missing_updates"])
        compare(mean(values),r["mean_valid_share_pct"])
        compare(stdev(values),r["sd_valid_share_pct"])
    assert sum(x[2] for values in grouped.values() for x in values)==76
    assert all(not x[2] for k,values in grouped.items() if k[-1]==6200 for x in values)
    print("PASS: 600 trajectories × six saved windows; 36 group means and SD; window missing rows 76")

    independent = {r["condition"]:r for r in read("independent_primary.csv")}
    primary = {r["condition"]:r for r in read("primary_results.csv")}
    assert set(independent)==set(primary)==set(CONDITIONS)
    individuals = [r for r in read("individual_paired.csv")
                   if (r["contrast"], r["period_start"]) == ("A-B", "6200")]
    index = {(r["condition"], int(r["seed"])):float(r["valid_share_pct"]) for r in individuals}
    assert len(index) == len(individuals) == 200
    for c in CONDITIONS:
        differences = [periods[c,"A",s,6200]-periods[c,"B",s,6200] for s in range(1,101)]
        for seed, (actual, expected) in enumerate(zip(differences, (index[c,s] for s in range(1,101))),1):
            compare(actual, expected)
        center, sd = mean(differences), stdev(differences)
        half = T_975_FAMILY_2 * sd / 10
        lo, hi = center-half, center+half
        count = sum(abs(d)>5 for d in differences)
        for r in (primary[c], independent[c]):
            for field,val in (("mean_difference",center),("sd",sd),("ci_lower",lo),("ci_upper",hi)):
                compare(val,r[field])
            assert int(r["n"])==100 and int(float(r["abs_gt_5pp"]))==count
            assert r["ci_within_pm5pp"]=="True" and lo>=-5 and hi<=5
        print(f"PASS: {c} A-B {center:+.6f} pp, simultaneous 95% CI [{lo:.6f}, {hi:.6f}], |difference|>5 pp {count}/100")


if __name__ == "__main__":
    main()
