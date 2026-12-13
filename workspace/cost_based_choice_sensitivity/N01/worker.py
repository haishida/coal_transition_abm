"""Run an isolated validation case. Observation records scalar values only."""
import csv
import gzip
import hashlib
import inspect
import json
import math
import os
import random
import sys
import tempfile
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "Coal_Transition_ABM_Revision_v0_6_1_cost_based_choice"
REFERENCE = ROOT / "coal_introduction_sensitivity" / "replicates" / "coal_only"
sys.path.insert(0, str(SOURCE))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, rows):
    with path.open("w", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def close(a, b):
    return math.isclose(a, b, abs_tol=1e-10, rel_tol=1e-12)


class Transactions:
    def __init__(self, Human, stream):
        # Line hooks sample operands around the original mutation.
        self.targets = {}
        for name, subtraction in (("collect_wood", "f.size -= l[2]"),
                                  ("collect_coal", "f.size -= l[2]"),
                                  ("collect_fuel_by_cost", "field.size -= quantity")):
            func = getattr(Human, name)
            lines, start = inspect.getsourcelines(func)
            index = next(i for i, line in enumerate(lines) if line.strip() == subtraction)
            following = next(i for i in range(index + 1, len(lines)) if lines[i].strip())
            indices = [index, following]
            if name == "collect_fuel_by_cost":
                indices.append(next(i for i, line in enumerate(lines)
                                    if line.strip().startswith("candidates.sort(")))
            targets = {start + i: lines[i].strip() for i in indices}
            self.targets[func.__code__] = (name, subtraction, targets)
        self.pending = None
        self.mine = csv.writer(stream)
        self.mine.writerow(("step", "human_id", "field_id", "quantity", "stock_before",
                            "stock_after", "before_type", "after_type", "ulp",
                            "quantity_over_ulp", "debit", "stock_binding"))
        self.start_step()

    def start_step(self):
        self.stats = Counter()
        self.human = Counter()

    def dispatch(self, frame, event, arg):
        if event == "call" and frame.f_code in self.targets:
            return self.line
        return None

    def line(self, frame, event, arg):
        if event != "line":
            return self.line
        name, subtraction, targets = self.targets[frame.f_code]
        action = targets.get(frame.f_lineno)
        if action is None:
            return self.line
        local = frame.f_locals
        human = local["self"]
        if action.startswith("candidates.sort("):
            fuels = {}
            tied = False
            for cost, coal, *_ in local["candidates"]:
                tied |= cost in fuels
                fuels[cost] = fuels.get(cost, 0) | (2 if coal else 1)
            self.stats["cost_activations"] += 1
            self.stats["with_candidates"] += bool(fuels)
            self.stats["any_exact_tie"] += tied
            self.stats["mixed_fuel_tie"] += 3 in fuels.values()
        elif action == subtraction:
            if name == "collect_fuel_by_cost":
                field, quantity, payment = (local[k] for k in ("field", "quantity", "payment"))
            else:
                field = local["f"]
                payment, _, quantity, *_ = local["l"]
            self.pending = (field.size, quantity, payment)
        else:
            field = local["field"] if name == "collect_fuel_by_cost" else local["f"]
            before, quantity, payment = self.pending
            self.pending = None
            after = field.size
            assert 0 <= quantity <= before and 0 <= after <= before
            assert after == before - quantity
            fuel = "coal" if field.type == "Mine" else "wood"
            self.human[fuel] += quantity
            self.human["payment"] += payment
            self.stats[fuel] += quantity
            if fuel == "wood":
                assert close(before - after, quantity)
            elif quantity > 0:
                step = human.model.step_counter
                ulp = math.ulp(before)
                debit = before - after
                stock_binding = quantity == before
                self.stats["coal_transactions"] += 1
                self.stats["coal_zero_debit"] += debit == 0
                self.stats["coal_stock_binding"] += stock_binding
                self.mine.writerow((step, human.unique_id, field.unique_id, quantity, before,
                                    after, type(before).__name__, type(after).__name__,
                                    ulp, quantity / ulp, debit, int(stock_binding)))
        return self.line


def run(condition, group, observed, signature):
    reference = REFERENCE / condition / "01"
    overrides = json.loads((reference / "run.json").read_text())["overrides"]
    if group == "B":
        overrides["fuel_choice_mode"] = "cost_based"
    os.environ["COAL_ABM_OVERRIDES"] = json.dumps(overrides)
    from model import FossilModel, params
    from agents import Field, Human
    from introduction_observation import IntroductionObservation, state_digest
    from forest_observation import install

    random.seed(1)
    np.random.seed(1)
    start = time.monotonic()
    model = FossilModel(seed=1)
    early, diagnostic = [], []
    path = HERE / "runs" / condition / f"{group}_{'on' if observed else 'off'}"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        meta = json.loads((path / "run.json").read_text())
        assert meta["signature"] == signature
        assert all(sha(path / name) == digest for name, digest in meta["outputs"].items())
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        output = Path(staging) / "result"
        output.mkdir()
        if observed:
            stream = gzip.open(output / "mine_transactions.csv.gz", "wt", newline="")
            trace = Transactions(Human, stream)
            collect = Human.collect_fuel

            def check_collect(h):
                budget = h.energy
                trace.human.clear()
                collect(h)
                cost = math.fsum((h.o_EI_wood, h.tr_EI_wood, h.o_EI_coal, h.tr_EI_coal))
                assert close(cost, trace.human["payment"]), (h.model.step_counter, h.unique_id, cost, trace.human)
                assert close(h.wood, trace.human["wood"]) and close(h.coal, trace.human["coal"])
                assert -1e-10 <= h.energy and close(budget - h.energy, cost)
                assert h.wood + h.coal <= h.fuel_needs + 1e-10
                trace.stats["activations"] += 1

            Human.collect_fuel = check_collect
            install()
            observer = IntroductionObservation(params)
            model.forest_observer = model.introduction_observer = observer
            sys.settrace(trace.dispatch)
        try:
            for step in range(800):
                if observed:
                    trace.start_step()
                    if step <= params.timing_put_mine:
                        cells = tuple((cell.coordinate, tuple(a.unique_id for a in cell.agents))
                                      for cell in model.grid.all_cells)
                        state = repr((state_digest(model), np.random.get_state(), cells))
                        early.append(dict(step=step, phase="before_update",
                                          state_sha256=hashlib.sha256(state.encode()).hexdigest()))
                model.step()
                if observed:
                    stats = trace.stats
                    row = observer.steps[-1]
                    assert row["Step"] == step
                    assert close(stats["wood"], row["all_activity_wood"])
                    assert close(stats["coal"], row["all_activity_coal"])
                    expected_calls = stats["activations"] if group == "B" and step >= params.timing_put_mine else 0
                    assert stats["cost_activations"] == expected_calls
                    assert model.coal_introduced == (step >= params.timing_put_mine)
                    if step >= params.timing_put_mine:
                        mine = next(x for x in model.grid[tuple(params.mine_position)].agents if isinstance(x, Field))
                        diagnostic.append(dict(step=step, **{k: stats[k] for k in (
                            "activations", "cost_activations", "with_candidates", "any_exact_tie", "mixed_fuel_tie",
                            "coal_transactions", "coal_zero_debit", "coal_stock_binding", "coal", "wood")},
                            stock=mine.current_stock, stock_type=type(mine.current_stock).__name__,
                            initial_stock=mine.initial_stock, initial_type=type(mine.initial_stock).__name__,
                            annual_stock_debit=mine.annual_coal_production,
                            cumulative_stock_debit=mine.cumulative_production, extraction_cost=mine.extraction_cost))
        finally:
            if observed:
                sys.settrace(None)
                stream.close()
        model.df.to_csv(output / "model.csv", index=False)
        if observed:
            write(output / "early_state.csv", early)
            write(output / "diagnostics.csv", diagnostic)
            write(output / "forest.csv", observer.rows)
            write(output / "t5_step.csv", observer.steps)
            write(output / "t5_event.csv", observer.event)
            write(output / "t5_event_cells.csv", observer.event_cells)
        meta = dict(signature=signature, condition=condition, group=group, observed=observed,
                    parameters=asdict(params), python_seed=1, numpy_seed=1, mesa_seed=1, steps=800,
                    seconds=time.monotonic() - start,
                    outputs={file.name: sha(file) for file in output.iterdir()})
        (output / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
        output.rename(path)


if __name__ == "__main__":
    condition, group, observer, signature = sys.argv[1:]
    run(condition, group, observer == "on", signature)
