"""Analytical cases and independent lexicographic LP for the B procurement path."""
import csv
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "Coal_Transition_ABM_Revision_v0_6_1_cost_based_choice"))

from agents import Field, Human, _neighbor_fields, params
from model import FossilModel

# Candidate tuples are fuel, unit cost, initial inventory and distance.
# Expected columns are wood, coal, total cost and residual energy.
CASES = [
    ("wood_cheaper", [("Forest", 1, 4, 1), ("Mine", 2, 4, 1)], 3, 10, (3, 0, 3, 7)),
    ("coal_cheaper", [("Forest", 2, 4, 1), ("Mine", 1, 4, 1)], 3, 10, (0, 3, 3, 7)),
    ("cheapest_stock_limited", [("Forest", 1, 2, 1), ("Mine", 3, 4, 1)], 3, 10, (2, 1, 5, 5)),
    ("multiple_sources", [("Forest", 1, 1, 1), ("Mine", 2, 1, 1),
                          ("Forest", 3, 2, 1)], 4, 10, (3, 1, 9, 1)),
    ("budget_limited", [("Forest", 1, 2, 1), ("Mine", 2, 4, 1)], 5, 5, (2, 1.5, 5, 0)),
    ("zero_demand", [("Forest", 1, 4, 1)], 0, 10, (0, 0, 0, 10)),
    ("zero_budget", [("Forest", 1, 4, 1)], 4, 0, (0, 0, 0, 0)),
    ("zero_cost_zero_budget", [("Forest", 0, 2, 1), ("Mine", 1, 4, 1)], 4, 0, (2, 0, 0, 0)),
    ("zero_stock", [("Forest", 1, 0, 1), ("Mine", 2, 0, 1)], 4, 10, (0, 0, 0, 10)),
    ("equal_cost", [("Mine", 1, 4, 1), ("Forest", 1, 4, 1)], 3, 10, (3, 0, 3, 7)),
    ("outside_radius", [("Forest", 2, 4, 1), ("Mine", 1, 4, 2)], 3, 10, (3, 0, 6, 4)),
    ("prior_agent", [("Forest", 1, 4, 1), ("Mine", 2, 4, 1)], 3, 10, (1, 2, 5, 5)),
    ("rounding_budget", [("Forest", 0.07, 4, 1)], 4, 0.1,
     (0.1 / 0.07, 0, 0.1, 0)),
]


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


def test(name, supplies, demand, budget, expected):
    model = FossilModel(seed=1)
    h = SimpleNamespace(model=model, cell=model.grid[(0, 0)], energy=budget, fuel_needs=demand)
    params.neighbor_radius = 1
    for field in model.agents_by_type[Field]:
        field.size = 0
    locations = {1: iter([(1, 0), (0, 1), (1, 1)]), 2: iter([(2, 0)])}
    fields = []
    for fuel, cost, stock, distance in supplies:
        cell = model.grid[next(locations[distance])]
        field = next(agent for agent in cell.agents if isinstance(agent, Field))
        field.type, field.size = fuel, stock
        field.transportation_cost = cost / (2 * distance)
        field.extraction_cost = cost / 2
        fields.append(field)

    if name == "prior_agent":
        prior = SimpleNamespace(model=model, cell=h.cell, energy=budget, fuel_needs=3)
        Human.collect_fuel_by_cost(prior)
        assert (prior.wood, prior.coal, fields[0].size) == (3, 0, 1)
    accessible = _neighbor_fields(h, params.neighbor_radius)
    initial = [f.size for f in fields]
    eligible = [i for i, f in enumerate(fields) if f in accessible]
    costs = np.array([supplies[i][1] for i in eligible])
    bounds = [(0, initial[i]) for i in eligible]
    ones = np.ones(len(costs))
    first = linprog(-ones, A_ub=[costs, ones], b_ub=[budget, demand], bounds=bounds, method="highs")
    assert first.success, first.message
    second = linprog(costs, A_ub=[costs], b_ub=[budget], A_eq=[ones],
                     b_eq=[-first.fun], bounds=bounds, method="highs")
    assert second.success, second.message

    Human.collect_fuel_by_cost(h)
    spent = math.fsum([h.o_EI_wood, h.o_EI_coal, h.tr_EI_wood, h.tr_EI_coal])
    actual = (h.wood, h.coal, spent, h.energy)
    unit_ok = all(close(a, b) for a, b in zip(actual, expected))
    lp_ok = close(h.wood + h.coal, -first.fun) and close(spent, second.fun)
    stock_ok = all(0 <= f.size <= old for f, old in zip(fields, initial))
    for fuel, observed in (("Forest", h.wood), ("Mine", h.coal)):
        stock_ok &= close(sum(old - f.size for f, old in zip(fields, initial) if f.type == fuel), observed)
    balance_ok = (stock_ok and spent <= budget + 1e-12 and h.energy >= 0
                  and h.wood + h.coal <= demand + 1e-12 and close(budget - spent, h.energy))
    row = dict(case=name, demand=demand, budget=budget, lp_quantity=-first.fun,
               lp_cost=second.fun, unit_passed=unit_ok, lp_passed=lp_ok)
    for key, e, a in zip(("wood", "coal", "cost", "energy"), expected, actual):
        row[f"expected_{key}"], row[f"actual_{key}"] = e, a
    return row, dict(case=name, stock_passed=stock_ok, balance_passed=balance_ok)


def write(name, rows):
    with (HERE / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    results, balances = zip(*(test(*case) for case in CASES))
    write("optimization_unit_test_results.csv", results)
    write("resource_and_budget_validation.csv", balances)
    if not all(r["unit_passed"] and r["lp_passed"] and b["balance_passed"]
               for r, b in zip(results, balances)):
        raise SystemExit("Optimization or balance check failed")
    print(f"{len(results)} analytical, LP, and balance checks passed")


if __name__ == "__main__":
    main()
