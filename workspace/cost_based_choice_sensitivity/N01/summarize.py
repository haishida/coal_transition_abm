"""Verify output identity and summarize observed and counterfactual mine stocks."""
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from decimal import Decimal, localcontext

import numpy as np
import pandas as pd

from run_validation import CONDITIONS
from worker import HERE, REFERENCE, ROOT, close, sha, write


def transactions(path):
    with gzip.open(path, "rt", newline="") as stream, localcontext() as context:
        context.prec = 100
        totals = defaultdict(Decimal)
        debits = defaultdict(Decimal)
        counts = Counter()
        types = set()
        maximum = max_ratio = 0.0
        min_ratio = math.inf
        minimum_stock = math.inf
        for row in csv.DictReader(stream):
            step = int(row["step"])
            q = float(row["quantity"])
            before = Decimal(row["stock_before"])
            after = Decimal(row["stock_after"])
            debit = before - after
            ulp = float(row["ulp"])
            ratio = float(row["quantity_over_ulp"])
            assert float(debit) == float(row["debit"]) and ratio == q / ulp
            assert float(after) == float(before - Decimal(q))
            totals[step] += Decimal(q)
            debits[step] += debit
            counts["transactions"] += 1
            counts["zero_debit_transactions"] += not debit
            counts["stock_binding"] += int(row["stock_binding"])
            types.add(f'{row["before_type"]}->{row["after_type"]}')
            maximum = max(maximum, q)
            max_ratio = max(max_ratio, ratio)
            min_ratio = min(min_ratio, ratio)
            minimum_stock = min(minimum_stock, after)
        summary = dict(transactions=counts["transactions"],
                       zero_debit_transactions=counts["zero_debit_transactions"],
                       stock_binding=counts["stock_binding"], maximum_coal_purchase=maximum,
                       minimum_purchase_over_ulp=min_ratio if counts else "",
                       maximum_purchase_over_ulp=max_ratio if counts else "",
                       minimum_transaction_stock=minimum_stock if counts else "",
                       stock_type_transitions=";".join(sorted(types)))
        return totals, debits, summary


def repo_reference():
    original = ROOT / "cost_based_choice_sensitivity" / "replicate_manifest.csv"
    rows = []
    for run in csv.DictReader(original.open()):
        if run["group"] != "A":
            continue
        file = ROOT / run["path"] / "t5_step.csv"
        assert sha(file) == run["observation_sha256"]
        steps = pd.read_csv(file).all_activity_coal
        total = math.fsum(steps)
        rows.append(dict(condition=run["condition"], seed=run["seed"], activity_coal=total,
                         ratio_of_initial_stock=total / 10**17, largest_step_coal=steps.max()))
    assert len(rows) == 120
    write(HERE / "archived_A_stock_scale.csv", rows)


def main():
    checks, mine_rows, tie_rows, early, timing = [], [], [], [], []

    def check(condition, group, name, result):
        checks.append(dict(condition=condition, group=group, check=name, passed=bool(result)))

    for condition in CONDITIONS:
        folder = HERE / "runs" / condition
        a, b = (folder / f"{group}_on" for group in "AB")
        ref = REFERENCE / condition / "01"
        early_a, early_b = (pd.read_csv(p / "early_state.csv") for p in (a, b))
        check(condition, "A/B", "pre_update_state_all_31", early_a.equals(early_b))
        for r_a, r_b in zip(early_a.itertuples(), early_b.itertuples()):
            early.append(dict(condition=condition, step=r_a.step, sha256_A=r_a.state_sha256,
                              sha256_B=r_b.state_sha256, equal=r_a == r_b))
        for filename, n in (("model.csv", 31), ("t5_step.csv", 30), ("forest.csv", 30), ("t5_event.csv", 2)):
            aa, bb = (pd.read_csv(p / filename).head(n) for p in (a, b))
            # Later all-zero columns can change how earlier zeros are serialized
            # or inferred (integer versus floating point) in the full CSV.
            try:
                pd.testing.assert_frame_equal(aa, bb, check_dtype=False, check_exact=True)
            except AssertionError:
                equal = False
            else:
                equal = True
            check(condition, "A/B", f"early_{filename}", equal)
        check(condition, "A", "reference_model_801", sha(ref / "model.csv") == sha(a / "model.csv"))
        for filename in ("t5_step.csv", "forest.csv", "t5_event.csv", "t5_event_cells.csv"):
            archived, current = (pd.read_csv(p / filename) for p in (ref, a))
            if filename == "t5_step.csv":
                archived = archived.drop(columns=[k for k in archived.columns if k.endswith("_share")])
                current = current[archived.columns]
            check(condition, "A", f"reference_{filename}", archived.equals(current))

        for group, on in (("A", a), ("B", b)):
            off = folder / f"{group}_off"
            check(condition, group, "observation_on_off", sha(on / "model.csv") == sha(off / "model.csv"))
            frame = pd.read_csv(on / "model.csv")
            steps = pd.read_csv(on / "t5_step.csv")
            forest = pd.read_csv(on / "forest.csv")
            health = pd.read_csv(on / "diagnostics.csv")
            check(condition, group, "step_indexes",
                  frame.Step.tolist() == [0, *range(800)]
                  and steps.Step.tolist() == forest.Step.tolist() == list(range(800))
                  and health.step.tolist() == list(range(30, 800)))
            check(condition, group, "forest_balance", np.all(forest.residual.abs() <= forest.tolerance))
            check(condition, group, "wood_harvest_vs_activity",
                  np.all((forest.harvest - steps.all_activity_wood).abs() <= forest.tolerance))
            check(condition, group, "end_coal_vs_standard",
                  np.allclose(steps.non_doll_end_coal, frame.Annual_coal_production.iloc[1:]))
            for label in ("all_activity", "non_doll_activity", "non_doll_end"):
                coal, wood = (steps[f"{label}_{fuel}"] for fuel in ("coal", "wood"))
                total = coal + wood
                check(condition, group, f"{label}_share",
                      np.allclose(coal / total.where(total > 0), steps[f"{label}_share"], equal_nan=True))
            active = health.loc[health.cost_activations > 0, "step"]
            onset = int(active.iloc[0]) if len(active) else None
            check(condition, group, "activation_onset", onset == (30 if group == "B" else None))
            check(condition, group, "post_introduction_per_activation",
                  (health.cost_activations == (health.activations if group == "B" else 0)).all())
            timing.append(dict(condition=condition, group=group, first_cost_based_step=onset,
                               step_30_activations=health.activations.iloc[0],
                               step_30_cost_based_calls=health.cost_activations.iloc[0],
                               step_30_actual_coal=health.coal.iloc[0]))
            totals, debits, summary = transactions(on / "mine_transactions.csv.gz")
            check(condition, group, "transaction_coal_vs_observed_activity",
                  all(close(float(totals[r.Step]), r.all_activity_coal) for r in steps.itertuples()))
            check(condition, group, "transaction_debits_vs_actual_mine_update",
                  all(float(debits[r.step]) == r.annual_stock_debit for r in health.itertuples()))
            check(condition, group, "cumulative_stock_debit_vs_standard",
                  np.array_equal(health.cumulative_stock_debit, frame.Cumulative_coal_production.iloc[31:]))
            check(condition, group, "no_mine_stock_binding", summary["stock_binding"] == 0)
            check(condition, group, "procurement_energy_and_stock_assertions", all(
                sha(on / name) == digest for name, digest in json.loads((on / "run.json").read_text())["outputs"].items()))
            initial = int(health.initial_stock.iloc[0])
            with localcontext() as context:
                context.prec = 100
                actual = sum(totals.values(), Decimal(0))
                theoretical_stock = Decimal(initial) - actual
                mine_rows.append(dict(condition=condition, group=group, initial_stock=initial,
                                      initial_type=health.initial_type.iloc[0], ulp=math.ulp(initial),
                                      final_model_stock=health.stock.iloc[-1],
                                      theoretical_stock=theoretical_stock, cumulative_actual_coal=float(actual),
                                      actual_to_initial_ratio=float(actual / initial),
                                      cumulative_stock_debit=health.cumulative_stock_debit.iloc[-1],
                                      minimum_extraction_cost=health.extraction_cost.min(),
                                      maximum_extraction_cost=health.extraction_cost.max(), **summary))
            if group == "B":
                n = int(health.cost_activations.sum())
                with_cands = int(health.with_candidates.sum())
                any_tie = int(health.any_exact_tie.sum())
                mixed = int(health.mixed_fuel_tie.sum())
                tie_rows.append(dict(condition=condition, activations=n, with_candidates=with_cands,
                                     any_exact_tie=any_tie, mixed_fuel_exact_tie=mixed,
                                     any_tie_share=any_tie / with_cands, mixed_fuel_tie_share=mixed / with_cands))

    for filename, rows in (("validation_results.csv", checks), ("mine_summary.csv", mine_rows),
                           ("tie_frequency.csv", tie_rows), ("early_state_comparison.csv", early),
                           ("activation_timing.csv", timing)):
        write(HERE / filename, rows)
    repo_reference()
    failed = [row for row in checks if not row["passed"]]
    if failed:
        raise AssertionError(failed)
    print(f"{len(checks)} output checks passed")


if __name__ == "__main__":
    main()
