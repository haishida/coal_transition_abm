"""Read-only event, land, and fuel-user observations layered on the v0.4 observer."""

from collections import Counter
from hashlib import sha256
from math import fsum
import random

from agents import Field, Human
from forest_observation import ForestObservation, ratio


def land_counts(model):
    fields = model.agents_by_type[Field]
    counts = Counter(field.type for field in fields)
    convertible = sum(f.type == "Forest" and f.cultivable for f in fields)
    viable_waste = sum(f.type == "Waste" and f.cultivable for f in fields)
    return dict(farm=counts["Farm"], forest=counts["Forest"], waste=counts["Waste"],
                mine=counts["Mine"], desert=counts["Desert"], convertible_forest=convertible,
                nonconvertible_forest=counts["Forest"]-convertible,
                K=counts["Farm"]+convertible+viable_waste)


def population(model):
    humans = model.agents_by_type.get(Human, ())
    return dict(humans=len(humans), non_doll_humans=sum(not h.doll for h in humans),
                dolls=sum(h.doll for h in humans), population_all=fsum(h.num for h in humans),
                population_non_doll=fsum(h.num for h in humans if not h.doll),
                population_doll=fsum(h.num for h in humans if h.doll),
                coal_favor=sum(h.coal_favor for h in humans),
                non_doll_coal_favor=sum(h.coal_favor and not h.doll for h in humans))


def snapshot(cell):
    field = next(a for a in cell.agents if isinstance(a, Field))
    residents = tuple((h.unique_id, h.num, h.coal_favor, h.doll, h.coal_ratio)
                      for h in cell.agents if isinstance(h, Human))
    return field.type, field.cultivable, field.size, field.current_stock, residents


def state_digest(model, omit_preference_ids=()):
    """Fingerprint scalar state, registration order, references by ID, and RNG state."""
    def scalar(value):
        if isinstance(value, (Field, Human)):
            return value.unique_id
        if hasattr(value, "coordinate"):
            return value.coordinate
        if isinstance(value, list):
            return tuple(scalar(item) for item in value)
        return value

    digest = sha256()
    for cls in (Field, Human):
        for agent in model.agents_by_type.get(cls, ()):
            excluded = {"model"}
            if agent.unique_id in omit_preference_ids:
                excluded.update(("coal_favor", "coal_ratio"))
            items = tuple((k, scalar(v)) for k, v in vars(agent).items() if k not in excluded)
            digest.update(repr(items).encode())
    digest.update(repr((random.getstate(), model.random.getstate(), model.rng.bit_generator.state)).encode())
    return digest.hexdigest()


class IntroductionObservation(ForestObservation):
    def __init__(self, settings):
        super().__init__(settings.forest_recovery_rate)
        self.mine_step, self.mine_position, self.exist_mine = (
            settings.timing_put_mine, tuple(settings.mine_position), settings.exist_mine)
        self.mode = settings.coal_introduction_mode
        self.steps, self.event, self.event_cells = [], [], []
        self.pre_cells = {}
        self.after_cells = {}
        self.prior_K = None

    def cells(self, model):
        center = model.grid[self.mine_position]
        return {c.coordinate: snapshot(c) for c in center.get_neighborhood(1, include_center=True)}

    def event_row(self, model, phase):
        return dict(Step=model.step_counter, phase=phase, **population(model), **land_counts(model))

    def begin(self, model):
        super().begin(model)
        self.users = Counter()
        if self.prior_K is None:
            self.prior_K = land_counts(model)["K"]
        self.delta_K = 0
        if self.exist_mine and model.step_counter == self.mine_step:
            self.pre_cells = self.cells(model)
            self.event.append(self.event_row(model, "before") | {"state_sha256": state_digest(model)})

    def after_introduction(self, model):
        if not (self.exist_mine and model.step_counter == self.mine_step):
            return
        self.after_cells = self.cells(model)
        row = self.event_row(model, "after_event")
        self.delta_K = row["K"] - self.event[0]["K"]
        self.event.append(row | {"state_sha256": ""})

    def fuel(self, h):
        super().fuel(h)
        if h.coal > 0:
            self.users["all"] += 1
            self.users["non_doll"] += int(not h.doll)

    def end(self, model):
        super().end(model)
        lands = land_counts(model)
        pop = population(model)
        base = self.rows[-1]
        assert lands["K"] == self.prior_K + self.delta_K, (model.step_counter, self.prior_K, lands)
        self.prior_K = lands["K"]
        if self.mode == "coal_only":
            assert pop["dolls"] == 0 and self.users["all"] == self.users["non_doll"]
        row = dict(Step=model.step_counter, **pop, **lands, wood_stock=base["stock"],
                   all_activity_coal_users=self.users["all"], non_doll_activity_coal_users=self.users["non_doll"],
                   non_doll_end_coal_users=sum(h.coal > 0 and not h.doll for h in model.agents_by_type.get(Human, ())))
        for label, prefix in (("all_activity", "activity_all_"), ("non_doll_activity", "activity_non_doll_"),
                              ("non_doll_end", "")):
            coal = base[prefix+"coal"] if prefix else base["coal_end_non_doll"]
            wood = base[prefix+"wood"] if prefix else base["wood_end_non_doll"]
            row.update({f"{label}_coal": coal, f"{label}_wood": wood,
                        f"{label}_fuel": coal+wood, f"{label}_share": ratio(coal, coal+wood)})
        self.steps.append(row)
        if self.exist_mine and model.step_counter == self.mine_step:
            self.event.append(self.event_row(model, "end_step") | {"state_sha256": ""})
            end = self.cells(model)
            for (x,y), before in self.pre_cells.items():
                after = self.after_cells[x,y]
                final = end[x,y]
                old = {r[0]: r for r in before[4]}
                new = {r[0]: r for r in after[4]}
                live = {r[0] for r in final[4]}
                self.event_cells.append(dict(
                    x=x, y=y, center=int((x,y)==self.mine_position),
                    type_before=before[0], type_after=after[0], type_end=final[0],
                    cultivable_before=int(before[1]), cultivable_after=int(after[1]), cultivable_end=int(final[1]),
                    size_before=before[2], size_after=after[2], coal_stock_at_event=after[3],
                    old_humans=len(old), humans_after=len(new), humans_end=len(live),
                    removed_at_event=len(old.keys()-new.keys()),
                    old_exited_after_event=len((old.keys() & new.keys())-live),
                    new_dolls=sum(new[uid][3] for uid in new.keys()-old.keys()),
                    new_forced_coal=sum(new[uid][2] for uid in new.keys()-old.keys()),
                    resident_preference_changes=sum((old[uid][2],old[uid][4]) != (new[uid][2],new[uid][4])
                                                     for uid in old.keys() & new.keys())))
        # The only observer state retained across steps is numeric, textual, or immutable ID/coordinate snapshots.
