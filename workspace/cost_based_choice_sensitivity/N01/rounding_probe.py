"""Reproduce withdrawal rounding using the actual A and B procurement methods."""
import math
from decimal import Decimal

from worker import HERE, write

from agents import Field, Human, _neighbor_fields
from model import FossilModel, params


def main():
    rows = []
    for group in "AB":
        for requested in (4.0, 8.0, 9.0, 15.0):
            model = FossilModel(seed=1)
            human = next(iter(model.agents_by_type[Human]))
            field = next(iter(_neighbor_fields(human, params.neighbor_radius)))
            for other in model.agents_by_type[Field]:
                other.size = 0
            field.type = "Mine"
            field.update_attribute()
            field.extraction_cost = 1.0
            field.transportation_cost = 0.0
            human.energy = 100.0
            human.coal_needs = human.fuel_needs = requested
            before = field.size
            if group == "A":
                human.collect_coal()
            else:
                human.collect_fuel_by_cost()
            after = field.size
            field.update_coal_stock()
            exact = Decimal(before) - Decimal(human.coal)
            assert human.coal == requested and human.energy == 100 - requested
            assert after == float(exact) and field.current_stock == after
            assert field.annual_coal_production == before - after
            rows.append(dict(group=group, actual_coal=human.coal, stock_before=before,
                             stock_after=after, type_before=type(before).__name__,
                             type_after=type(after).__name__, ulp=math.ulp(before),
                             quantity_over_ulp=human.coal / math.ulp(before),
                             stock_debit=before - after, exact_stock=exact))
    write(HERE / "artificial_stock_rounding.csv", rows)


if __name__ == "__main__":
    main()
