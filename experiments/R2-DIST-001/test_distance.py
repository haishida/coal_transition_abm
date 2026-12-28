from types import SimpleNamespace as NS
import math
import sys
import unittest

from agents import Human, neighbor_forest, neighbor_mine
from model import FossilModel
from run_distance import bands


def cell(x,y):
    return NS(coordinate=(x,y))


class DistanceTests(unittest.TestCase):
    def test_geometry(self):
        for metric in ('chebyshev', 'euclidean'):
            human = NS(cell=cell(0,0), model=NS(transport_distance_metric=metric))
            values = [0,3,3,1,4,10] if metric == 'chebyshev' else [0,3,3,math.sqrt(2),5,math.sqrt(200)]
            for xy, expected in zip([(0,0),(3,0),(0,3),(1,1),(3,4),(10,10)],values):
                self.assertAlmostEqual(Human.transport_distance(human, cell(*xy)), expected)
                self.assertAlmostEqual(Human.transport_distance(human, cell(-xy[0],-xy[1])), expected)
        for x in range(-10,11):
            for y in range(-10,11):
                cheb = max(abs(x),abs(y))
                self.assertLessEqual(cheb, math.hypot(x,y))
                self.assertLessEqual(math.hypot(x,y), math.sqrt(2)*cheb)

    def test_procurement_cost_and_stable_order(self):
        for kind, coefficient in [('Forest', .01), ('Mine', .005)]:
            human = NS(cell=cell(0,0), model=NS(transport_distance_metric='chebyshev'),
                       energy=100, wood_needs=1, wood=0, coal_needs=1, coal=0)
            human.transport_distance = lambda source: Human.transport_distance(human, source)
            human.fuel_production_plan = lambda source: Human.fuel_production_plan(human, source)
            diagonal, axial = [NS(cell=cell(*xy), type=kind, size=5,
                                  transportation_cost=coefficient, extraction_cost=.05)
                               for xy in [(1,1),(1,0)]]
            cost = lambda field: Human.fuel_cost(human, field)
            self.assertEqual(cost(diagonal), cost(axial))
            self.assertEqual(sorted([diagonal, axial], key=cost), [diagonal, axial])
            human.model.transport_distance_metric = 'euclidean'
            self.assertAlmostEqual(cost(diagonal), .05 + coefficient*math.sqrt(2))
            self.assertAlmostEqual(cost(axial), .05 + coefficient)
            self.assertEqual(sorted([diagonal, axial], key=cost), [axial, diagonal])

    def test_search_geometry(self):
        import random
        snapshots = []
        for metric in ('chebyshev', 'euclidean'):
            random.seed(1)
            model = FossilModel(seed=1, transport_distance_metric=metric)
            human = next(iter(model.agents_by_type[Human]))
            model.step_counter = 30
            model.put_mine_with_agents()
            snapshots.append((
                [f.cell.coordinate for f in neighbor_forest(human, 10)],
                [f.cell.coordinate for f in neighbor_mine(human, 10)],
                [c.coordinate for c in human.cell.get_neighborhood(radius=2, include_center=False)],
                [h.cell.coordinate for h in model.agents_by_type[Human] if h.doll],
            ))
        self.assertEqual(*snapshots)

    def test_bands(self):
        human = lambda x,y,coal,doll=False: NS(cell=cell(x,y),coal=coal,doll=doll)
        self.assertEqual(bands([], (10,10)), [[0,0]]*9)
        residents=[human(8,10,0),human(8,10,1),human(12,10,0),human(12,10,1,True),
                   human(7,10,1,True),human(9,10,1),human(10,10,1)]
        self.assertEqual(bands(residents,(10,10)), [[2,1]]+[[0,0]]*8)


if __name__ == '__main__':
    unittest.main()
