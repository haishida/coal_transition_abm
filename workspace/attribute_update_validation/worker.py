"""Isolated v0.2 run with optional phase-neutral observation."""
import argparse
import csv
import json
import os
from pathlib import Path
import random
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("overrides")
    parser.add_argument("seed", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--observe", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, args.source)
    os.environ["COAL_ABM_OVERRIDES"] = args.overrides
    from agents import Field, Human
    from model import FossilModel, params
    from stats import stat_annual_coal_production, stat_annual_wood_production, stat_coal_share

    random.seed(args.seed)
    np.random.seed(args.seed)
    conversions = []
    if args.observe:
        cultivate = Human.cultivate

        def observe_conversion(human):
            if human.cell is not None:
                for field in human.cell.agents:
                    if isinstance(field, Field) and field.type == "Forest" and field.cultivable:
                        result = cultivate(human)
                        if field.type == "Farm":
                            conversions.append((human.model.step_counter, *field.cell.coordinate,
                                                human.unique_id, field.potential, field.extraction_cost,
                                                field.transportation_cost, field.potential_Food,
                                                field.extraction_cost_Food, 0))
                        return result
            return cultivate(human)

        Human.cultivate = observe_conversion

    model = FossilModel(seed=args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []

    def observe(phase, step):
        fields = model.agents_by_type[Field]
        humans = model.agents_by_type.get(Human, ())
        wood = stat_annual_wood_production(model)
        coal = stat_annual_coal_production(model)
        total = wood + coal
        share = coal / total if total else None
        stored = stat_coal_share(model)
        assert stored == (share if share is not None else 0)
        rows.append(dict(phase=phase, Step=step, wood=wood, coal=coal, total=total,
                         calculated_share=share, stored_share=stored, humans=len(humans),
                         food_obtained=sum(h.food for h in humans if not h.doll),
                         food_production=sum(f.annual_food_production for f in fields),
                         forest_stock=sum(f.size for f in fields if f.type == "Forest"),
                         **{kind: sum(f.type == kind for f in fields)
                            for kind in ("Forest", "Farm", "Waste", "Mine", "Desert")}))

    for step in range(800):
        model.step()
        if args.observe:
            observe("updated", step)
    model.df.to_csv(args.output / "model.csv", index=False)
    (args.output / "settings.json").write_text(json.dumps(vars(params), indent=2))
    if args.observe:
        with (args.output / "observations.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, rows[0])
            writer.writeheader()
            writer.writerows(rows)
        with (args.output / "conversions.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["Step", "x", "y", "owner", "potential", "extraction_cost",
                             "transportation_cost", "expected_potential", "expected_extraction_cost",
                             "expected_transportation_cost"])
            writer.writerows(conversions)


if __name__ == "__main__":
    main()
