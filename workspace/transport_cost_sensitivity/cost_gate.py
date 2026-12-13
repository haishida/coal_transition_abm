"""Verify effective cost and candidate search across isolated child runs."""
import json
import math
import os
import random
import subprocess
import sys

from run import SOURCE, settings, save_csv


def probe(group):
    params = settings(4, group)
    sys.path.insert(0, str(SOURCE))
    os.environ['COAL_ABM_OVERRIDES'] = json.dumps(params)
    import numpy as np
    from agents import Field, Human, distance_cell, neighbor_forest, neighbor_mine
    from model import FossilModel

    random.seed(1)
    np.random.seed(1)
    model = FossilModel(seed=1)
    for _ in range(31):
        model.step()
    forest_checks = mine_checks = 0
    for human in model.agents_by_type[Human]:
        human.energy = 1.0
        human.wood_needs = human.coal_needs = 1.0
        human.wood = human.coal = 0.0
        for search, fuel, extraction in ((neighbor_forest, 'Wood', .01),
                                        (neighbor_mine, 'Coal', params['ex_cost_Coal'])):
            for candidate in search(human, 10):
                assert isinstance(candidate, Field)
                distance = distance_cell(human.cell, candidate.cell)
                assert 1 <= distance <= 10
                coefficient = params[f'tr_cost_{fuel}']
                assert candidate.transportation_cost == coefficient
                assert candidate.extraction_cost == extraction
                _, quantity, _, transport, _ = human.fuel_production_plan(candidate)
                assert quantity > 0
                assert math.isclose(transport / quantity, coefficient * distance, rel_tol=1e-12)
                if fuel == 'Wood':
                    forest_checks += 1
                else:
                    mine_checks += 1
    assert forest_checks > 0 and mine_checks > 0
    print(json.dumps(dict(group=group, wood_coefficient=params['tr_cost_Wood'],
                          coal_coefficient=params['tr_cost_Coal'], mining=params['ex_cost_Coal'],
                          forest_candidates=forest_checks, mine_candidates=mine_checks)), flush=True)


def main():
    results = [
        json.loads(subprocess.check_output([sys.executable, '-B', __file__, group], text=True))
        for group in ('A', 'B', 'C', 'B')
    ]
    assert results[1] == results[3]
    save_csv('cost_validation.csv', results)


if __name__ == '__main__':
    if len(sys.argv) > 1:
        probe(sys.argv[1])
    else:
        main()
