"""Artificial candidate ordering, ties, exclusions, RNG, and shortage."""
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] /
                       'Coal_Transition_ABM_Revision_v0_6_initial_preference_seeding'))
from preference_seeding import Field, Human, PreferenceSeeding


def check():
    model = SimpleNamespace(step_counter=30, mine_position=[(10, 10)], random=random.Random(5),
                            rng=np.random.default_rng(5))
    center = SimpleNamespace(coordinate=(10, 10))
    model.grid = {(10, 10): center}
    locations = [center] + [SimpleNamespace(coordinate=(10 + i // 5, 11 + i % 5))
                            for i in range(20)]
    humans = [SimpleNamespace(unique_id=i + 1, cell=cell, coal_favor=i == 2,
                              coal_ratio=1 if i == 2 else .5, doll=i == 1, num=2,
                              food=3, energy=.2)
              for i, cell in enumerate(locations)]
    humans.append(SimpleNamespace(**(vars(humans[3]) | {'unique_id': 22})))
    field = SimpleNamespace(unique_id=60, type='Forest', size=1, current_stock=1)
    model.agents_by_type = {Field: [field], Human: list(reversed(humans))}
    rng = (random.getstate(), model.random.getstate(), repr(model.rng.bit_generator.state),
           repr(np.random.get_state()))
    ordered = [h.unique_id for h in sorted(humans[3:],
               key=lambda h: (max(abs(v - 10) for v in h.cell.coordinate), h.cell.coordinate, h.unique_id))]
    for n in (1, 4, 8, 16, 0):
        selection = PreferenceSeeding(model, n, 1)
        assert list(selection.ids) == ordered[:n]
    selection = PreferenceSeeding(model, 8, 1)
    model.agents_by_type[Human] = [humans[0], humans[1], humans[2], humans[3]]
    short = PreferenceSeeding(model, 8, 1)
    model.preference_event = result = short.apply(model)
    assert result['eligible'] == result['actual'] == 1
    assert result['reason'] == 'insufficient_pre_event_candidates'
    assert result['after']['population'] == result['before']['population'] == 8
    assert result['after']['dolls'] == result['before']['dolls'] == 1
    assert result['after']['energy'] == result['before']['energy']
    assert result['after']['food'] == result['before']['food']
    assert result['after']['stock'] == result['before']['stock']
    assert humans[0].coal_favor is False and humans[1].coal_favor is False
    assert (humans[3].coal_favor, humans[3].coal_ratio) == (True, 1)
    assert selection.ids == tuple(ordered[:8])
    assert rng == (random.getstate(), model.random.getstate(), repr(model.rng.bit_generator.state),
                   repr(np.random.get_state()))
    try:
        short.apply(model)
    except RuntimeError as exc:
        assert str(exc) == 'Preference event already applied'
    else:
        raise AssertionError('Duplicate application accepted')


if __name__ == '__main__':
    check()
    print('PASS artificial ordering, ties, exclusions, invariants, shortages, duplicate execution')
