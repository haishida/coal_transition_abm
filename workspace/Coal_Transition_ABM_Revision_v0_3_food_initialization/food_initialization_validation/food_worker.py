"""Run the unchanged model phases and record observations separately."""
import argparse
import csv
import json
import os
import random
import resource
import sys
import time
from pathlib import Path
from functools import wraps

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def add_observers(Human):
    names = ("collect_fuel", "off_spring", "set_target_cell")
    originals = {name: getattr(Human, name) for name in names}

    def observe(name):
        method = originals[name]

        @wraps(method)
        def call(human, *args, **kwargs):
            row = human.model.tracked.get(human.unique_id)
            if row is None or human.model.step_counter != human.model.introduction:
                return method(human, *args, **kwargs)
            if name == "off_spring":
                row["reached_reproduction"] = 1
            elif name == "set_target_cell":
                row["attempted_reproduction"] += 1
            result = method(human, *args, **kwargs)
            if name == "collect_fuel":
                row["first_food"] = human.food
                removed = human not in human.model.agents
                row["removed_zero_food"] = int(removed and human.food == 0)
                row["death_fuel_shortage"] = int(removed and human.fuel_needs > 0)
            return result
        return call

    for name in names:
        setattr(Human, name, observe(name))


def run(parameters, seed, steps, output, observe):
    os.environ["COAL_ABM_OVERRIDES"] = json.dumps(parameters)
    from agents import Field, Human
    from model import FossilModel, params

    if observe:
        add_observers(Human)

    class ObservedModel(FossilModel):
        def __init__(self, seed):
            self.introduction = params.timing_put_mine
            self.tracked = {}
            self.fuel_rows = []
            super().__init__(seed=seed)

        def put_mine_with_agents(self):
            if self.step_counter != self.introduction or not params.exist_mine:
                return super().put_mine_with_agents()
            center = self.grid[tuple(params.mine_position)]
            cells = center.get_neighborhood(1, include_center=False)
            before = {}
            for cell in cells:
                field = next(a for a in cell.agents if isinstance(a, Field))
                residents = {a for a in cell.agents if isinstance(a, Human)}
                before[cell] = field.type, field.size, residents
            super().put_mine_with_agents()
            for cell, (kind, size, residents) in before.items():
                for human in cell.agents:
                    if isinstance(human, Human) and human not in residents and human.doll:
                        x, y = cell.coordinate
                        self.tracked[human.unique_id] = dict(x=x, y=y, previous_type=kind, previous_size=size,
                                                  old_resident=int(bool(residents)),
                                                  old_residents=len(residents), new_doll=1,
                                                  first_food=None, removed_zero_food=0,
                                                  death_fuel_shortage=0, reached_reproduction=0,
                                                  attempted_reproduction=0, survives_step=0)

        def update_df(self):
            super().update_df()
            humans = self.agents_by_type.get(Human, ())
            eligible = [human for human in humans if not human.doll]
            wood = sum(human.wood for human in eligible)
            coal = sum(human.coal for human in eligible)
            users = sum(human.coal > 0 for human in eligible)
            self.fuel_rows.append(dict(Step=self.step_counter, wood=wood, coal=coal,
                                       coal_share_defined=int(wood + coal > 0),
                                       coal_users=users, eligible_agents=len(eligible),
                                       coal_user_share=users/len(eligible) if eligible else None))
            if self.step_counter == self.introduction:
                living_ids = {human.unique_id for human in humans}
                for agent_id, row in self.tracked.items():
                    row["survives_step"] = int(agent_id in living_ids)

    start = time.monotonic()
    random.seed(seed)
    np.random.seed(seed)
    model = (ObservedModel if observe else FossilModel)(seed=seed)
    for _ in range(steps):
        model.step()
    output.mkdir(parents=True, exist_ok=False) if not output.parent.exists() else output.mkdir()
    model.df.to_csv(output / "model.csv", index=False)
    if observe:
        assert len(model.tracked) == 8 and all(row["first_food"] is not None for row in model.tracked.values())
        for name, rows in [("initial.csv", list(model.tracked.values())), ("fuel.csv", model.fuel_rows)]:
            with (output / name).open("x", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    with (output / "run.json").open("x") as file:
        json.dump(dict(python_seed=seed, numpy_seed=seed, mesa_seed=seed, parameters=parameters,
                       steps=steps, observed=observe, seconds=time.monotonic()-start,
                       peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss), file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parameters", type=json.loads)
    parser.add_argument("seed", type=int)
    parser.add_argument("steps", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--observe", action="store_true")
    args = parser.parse_args()
    run(args.parameters, args.seed, args.steps, args.output, args.observe)
