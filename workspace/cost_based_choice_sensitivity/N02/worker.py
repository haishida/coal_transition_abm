"""Production observation for the unmodified, hash-verified N01 model."""
import csv
import hashlib
import inspect
import json
import math
import os
import random
import resource
import sys
import tempfile
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "Coal_Transition_ABM_Revision_v0_6_1_cost_based_choice"
REFERENCE = ROOT / "coal_introduction_sensitivity/replicates/coal_only"
sys.path.insert(0, str(SOURCE))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def close(a, b):
    return math.isclose(a, b, abs_tol=1e-10, rel_tol=1e-12)


class Monitor:
    """Measure original Python instructions without changing model source."""
    def __init__(self, Human):
        self.counters = Counter()
        self.rows = []
        self.step_coal = []
        self.step_wood = []
        self.activations = []
        self.cost_used = []
        self.selected_costs = []
        self.lowest = []
        self.phase = None
        self.before = None
        self.counts = {}
        self.actions = {}
        for name, debit, following in (
            ("collect_fuel_by_cost", "field.size -= quantity", "if coal:"),
            ("collect_wood", "f.size -= l[2]", "self.tr_EI_wood += l[3]"),
            ("collect_coal", "f.size -= l[2]", "if l[2] > 0:"),
        ):
            fn = getattr(Human, name)
            source, start = inspect.getsourcelines(fn)
            wanted = {debit: "before", following: "after"}
            if name == "collect_fuel_by_cost":
                wanted["for cost, coal, field, distance, transport in candidates:"] = "candidates"
            for i, line in enumerate(source):
                if line.strip() in wanted:
                    self.actions[fn.__code__, start + i] = wanted.pop(line.strip())
            assert not wanted
        self.tool = 3
        sys.monitoring.use_tool_id(self.tool, "T2 N02")
        sys.monitoring.register_callback(self.tool, sys.monitoring.events.LINE, self.line)
        for code, _ in self.actions:
            sys.monitoring.set_local_events(self.tool, code, sys.monitoring.events.LINE)

        collect, remove = Human.collect_fuel, Human.remove
        init, reproduce, survive = Human.__init__, Human.off_spring, Human.dead_or_alive

        def checked_collect(h):
            before = h.energy
            self.coal_before_user = len(self.step_coal)
            self.wood_before_user = len(self.step_wood)
            self.cost_used.clear()
            self.counts.clear()
            self.activations.append(before)
            collect(h)
            quantity_coal = math.fsum(self.step_coal[self.coal_before_user:])
            quantity_wood = math.fsum(self.step_wood[self.wood_before_user:])
            spent = math.fsum(self.cost_used)
            costs = sum((h.o_EI_wood, h.o_EI_coal, h.tr_EI_wood, h.tr_EI_coal))
            assert close(costs, spent) and close(before - spent, h.energy)
            assert close(h.coal, quantity_coal) and close(h.wood, quantity_wood)
            assert h.energy >= -1e-10 and h.wood + h.coal <= h.fuel_needs + 1e-10
            self.counters["energy_after"] += h.energy
            if self.counts:
                short = max(h.fuel_needs - h.fuel, 0)
                stock_short = min(short, max(h.fuel_needs - self.counts["stock"], 0))
                self.counters["stock_shortfall"] += stock_short
                self.counters["budget_shortfall"] += short - stock_short

        def observed_remove(h):
            if self.phase is not None:
                self.counters[self.phase] += 1
            return remove(h)

        def observed_init(h, *args, **kwargs):
            init(h, *args, **kwargs)
            self.counters["births"] += 1

        def record_phase(method, phase):
            def wrapped(h):
                self.phase = phase
                try:
                    return method(h)
                finally:
                    self.phase = None
            return wrapped

        Human.collect_fuel, Human.remove, Human.__init__ = checked_collect, observed_remove, observed_init
        Human.off_spring = record_phase(reproduce, "competition_removals")
        Human.dead_or_alive = record_phase(survive, "fuel_phase_removals")

    def line(self, code, number):
        action = self.actions.get((code, number))
        if action is None:
            return sys.monitoring.DISABLE
        loc = sys._getframe(1).f_locals
        if action == "candidates":
            if self.counts:
                return
            candidates = loc["candidates"]
            self.counts["stock"] = math.fsum(x[2].size for x in candidates)
            self.counters["cost_calls"] += 1
            if candidates:
                costs = {}
                self.lowest.append(candidates[0][0])
                for cost, coal, *_ in candidates:
                    self.counters["coal_candidates" if coal else "wood_candidates"] += 1
                    costs[cost] = costs.get(cost, 0) | (2 if coal else 1)
                self.counters["with_candidates"] += 1
                self.counters["any_tie"] += len(candidates) > len(costs)
                self.counters["mixed_tie"] += 3 in costs.values()
            return
        is_cost = code.co_name == "collect_fuel_by_cost"
        field = loc["field"] if is_cost else loc["f"]
        if action == "before":
            quantity, payment = ((loc["quantity"], loc["payment"]) if is_cost else (loc["l"][2], loc["l"][0]))
            self.before = (field.size, quantity, payment)
            return
        before, quantity, payment = self.before
        assert 0 <= quantity <= before and field.size == before - quantity and 0 <= field.size <= before
        self.cost_used.append(payment)
        if is_cost and quantity > 0:
            self.selected_costs.append((loc["cost"], quantity))
        if field.type == "Mine":
            self.step_coal.append(quantity)
            if quantity > 0:
                self.counters["coal_transactions"] += 1
                self.counters["coal_stock_binding"] += quantity == before
                self.counters["coal_rounded_zero"] += field.size == before
                self.counters["coal_max_transaction"] = max(self.counters["coal_max_transaction"], quantity)
                assert field.size == before, "Mine subtraction outside N01 diagnosis"
        else:
            self.step_wood.append(quantity)
            assert close(before - field.size, quantity)

    def end(self, model, obs, step, params, Field):
        c = self.counters
        coal, wood = math.fsum(self.step_coal), math.fsum(self.step_wood)
        stock_debit = 0
        if step >= params.timing_put_mine:
            mine = next(f for f in model.grid[tuple(params.mine_position)].agents if isinstance(f, Field))
            stock_debit = mine.annual_coal_production
            assert mine.extraction_cost == params.ex_cost_Coal and not stock_debit
            assert c["coal_stock_binding"] == 0
        assert c["cost_calls"] == (len(self.activations) if step >= params.timing_put_mine else 0)
        assert close(coal, obs.steps[-1]["all_activity_coal"])
        assert close(wood, obs.steps[-1]["all_activity_wood"])
        assert coal + wood <= 441 * params.fuel_needs_pc + 1e-8
        numeric = ("cost_calls", "with_candidates", "any_tie", "mixed_tie", "coal_candidates", "wood_candidates",
                   "coal_transactions", "coal_stock_binding", "coal_rounded_zero", "coal_max_transaction",
                   "births", "fuel_phase_removals", "competition_removals")
        row = dict(Step=step, activations=len(self.activations), **{k: c[k] for k in numeric},
                   independent_coal=coal, independent_wood=wood, mine_stock_debit=stock_debit,
                   energy_before=math.fsum(self.activations), energy_after=c["energy_after"],
                   stock_shortfall=c["stock_shortfall"] if step >= 30 else None,
                   budget_shortfall=c["budget_shortfall"] if step >= 30 else None,
                   lowest_unit_cost_mean=math.fsum(self.lowest) / len(self.lowest) if self.lowest else None,
                   selected_unit_cost_weighted=(math.fsum(k*q for k, q in self.selected_costs) / (coal+wood)
                                               if self.selected_costs and coal+wood else None))
        self.rows.append(row)
        for values in (self.step_coal, self.step_wood, self.activations, self.selected_costs, self.lowest, c):
            values.clear()


def run(condition, seed, signature):
    start = time.monotonic()
    started = datetime.now(timezone.utc).isoformat()
    ref = REFERENCE / condition / f"{seed:02d}"
    original = json.loads((ref / "run.json").read_text())
    overrides = original["overrides"] | {"fuel_choice_mode": "cost_based"}
    os.environ["COAL_ABM_OVERRIDES"] = json.dumps(overrides)
    from model import FossilModel, params
    from agents import Field, Human
    from introduction_observation import IntroductionObservation
    from forest_observation import install

    random.seed(seed)
    np.random.seed(seed)
    model = FossilModel(seed=seed)
    monitor = Monitor(Human)
    install()
    obs = IntroductionObservation(params)
    model.forest_observer = model.introduction_observer = obs
    output = HERE / "replicates" / condition / f"{seed:02d}"
    output.parent.mkdir(parents=True, exist_ok=True)
    for step in range(800):
        model.step()
        monitor.end(model, obs, step, params, Field)
    actual = math.fsum(r["independent_coal"] for r in monitor.rows)
    assert actual <= 441 * 770 * params.fuel_needs_pc + 1e-8
    assert obs.event[0]["phase"] == "before"
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".stage-") as stage:
        completed = Path(stage) / "result"
        completed.mkdir()
        model.df.to_csv(completed / "model.csv", index=False)
        write(completed / "forest.csv", obs.rows)
        write(completed / "t5_step.csv", obs.steps)
        write(completed / "t5_event.csv", obs.event)
        write(completed / "diagnostics.csv", monitor.rows)
        meta = dict(status="complete", condition=condition, seed=seed, steps=800, signature=signature,
                    python_seed=seed, numpy_seed=seed, mesa_seed=seed, parameters=asdict(params),
                    started_utc=started, seconds=time.monotonic()-start,
                    peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    output_sha256={p.name: sha(p) for p in completed.iterdir()})
        (completed / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
        completed.rename(output)


if __name__ == "__main__":
    condition, seed, signature = sys.argv[1:]
    run(condition, int(seed), signature)
