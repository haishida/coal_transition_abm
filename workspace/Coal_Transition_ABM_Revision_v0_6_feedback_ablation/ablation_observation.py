"""Numeric observations for the farmland-cap experiment."""
from collections import Counter
from math import fsum

from agents import Field, Human
from introduction_observation import IntroductionObservation


class AblationObservation(IntroductionObservation):
    def __init__(self, settings):
        super().__init__(settings)
        self.exist_mine = settings.exist_mine and self.mode != "no_coal"
        self.detail = []

    def begin(self, model):
        super().begin(model)
        self.counts = Counter()
        self.opening_types = Counter(f.type for f in model.agents_by_type[Field])
        self.opening_humans = len(model.agents_by_type.get(Human, ()))
        self.farm = self.max_farm = self.opening_types["Farm"]
        self.cap = model.farmland_cap

    def after_introduction(self, model):
        super().after_introduction(model)
        self.event_removals = self.opening_humans - len(model.agents_by_type.get(Human, ()))

    def transition(self, field, old, new):
        super().transition(field, old, new)
        self.farm += int(new == "Farm") - int(old == "Farm")
        self.max_farm = max(self.farm, self.max_farm)
        if self.cap is not None and self.farm > self.cap:
            raise RuntimeError(f"Step {field.model.step_counter}: observed cap breach")

    def before_harvest(self, model):
        super().before_harvest(model)
        humans = model.agents_by_type.get(Human, ())
        fields = model.agents_by_type[Field]
        self.counts.update(food_potential=fsum(f.potential_Food for f in fields if f.type == "Farm"),
                           food_acquired=fsum(h.food for h in humans),
                           food_supplied=fsum(h.food for h in humans) +
                                         fsum(f.size for f in fields if f.type == "Farm"),
                           post_food_population=fsum(h.num for h in humans))
        self.counts["pre_fuel_energy"] = fsum(h.energy for h in humans)
        self.counts["non_doll_pre_fuel_energy"] = fsum(h.energy for h in humans if not h.doll)

    def fuel(self, h):
        super().fuel(h)
        self.counts.update(wood_demand=h.wood_needs, coal_demand=h.coal_needs,
                           residual_energy=h.energy, activity_coal_favor=int(h.coal_favor))
        if not h.doll:
            self.counts.update(non_doll_wood_demand=h.wood_needs, non_doll_coal_demand=h.coal_needs,
                               non_doll_residual_energy=h.energy)
        if h not in h.model.agents:
            self.counts["fuel_shortage_deaths" if h.fuel_needs > 0 else "zero_demand_removals"] += 1

    def target(self, available, excluded, farm_available):
        self.counts.update(reproduction_attempts=1, forest_available=int(available),
                           forest_excluded=int(excluded), fallback_farm=int(excluded and farm_available),
                           fallback_none=int(excluded and not farm_available))

    def before_fight(self, h):
        cell = h.target_cell
        field = next(f for f in cell.agents if isinstance(f, Field))
        self.target_type = field.type
        self.contest = field.type == "Farm" and any(isinstance(a, Human) for a in cell.agents)
        self.pre_fight_count = len(h.model.agents_by_type[Human])
        self.counts["farm_contests"] += self.contest

    def after_fight(self, h):
        self.counts["competition_removals"] += self.pre_fight_count - len(h.model.agents_by_type[Human])
        success = h.target_cell is not None
        self.counts["contest_wins"] += self.contest and success
        self.counts["contest_losses"] += self.contest and not success
        self.counts["forest_failed"] += self.target_type == "Forest" and not success

    def birth(self):
        self.counts["births"] += 1
        self.counts["forest_success"] += self.target_type == "Forest"
        self.counts["empty_farm_births"] += self.target_type == "Farm" and not self.contest

    def end(self, model):
        super().end(model)
        step = self.steps[-1]
        lands = Counter(f.type for f in model.agents_by_type[Field])
        for land in ("Farm", "Forest", "Waste", "Mine", "Desert"):
            incoming = sum(self.flows[f"{old}_to_{land}"] for old in
                           ("Farm", "Forest", "Waste", "Mine", "Desert"))
            outgoing = sum(self.flows[f"{land}_to_{new}"] for new in
                           ("Farm", "Forest", "Waste", "Mine", "Desert"))
            if lands[land] != self.opening_types[land] + incoming - outgoing:
                raise RuntimeError(f"Step {model.step_counter}: land balance {land}")
        if self.farm != lands["Farm"] or any(f.size < 0 for f in model.agents_by_type[Field]):
            raise RuntimeError(f"Step {model.step_counter}: Farm count or negative stock")
        if self.mode == "no_coal" and (step["mine"] or step["dolls"] or step["all_activity_coal"] or self.event_removals):
            raise RuntimeError(f"Step {model.step_counter}: unexpected no_coal event")
        if self.mode != "legacy":
            expected = self.opening_humans + self.counts["births"] - sum(
                self.counts[k] for k in ("fuel_shortage_deaths", "zero_demand_removals", "competition_removals")
            )
            if expected != step["humans"]:
                raise RuntimeError(f"Step {model.step_counter}: Human balance expected {expected}, got {step['humans']}")
        self.detail.append(dict(Step=model.step_counter, A_cap=self.cap, farm_open=self.opening_types["Farm"],
                                farm_close=self.farm, farm_max=self.max_farm,
                                cap_reached=int(self.cap is not None and self.max_farm == self.cap),
                                farm_abandoned=self.flows["Farm_to_Waste"],
                                forest_regenerated=self.flows["Waste_to_Forest"],
                                change_Farm_to_Mine=self.flows["Farm_to_Mine"],
                                other_removals=max(0, self.event_removals),
                                **{key: self.counts[key] for key in (
                                    "food_potential", "food_supplied", "food_acquired", "post_food_population",
                                    "pre_fuel_energy", "non_doll_pre_fuel_energy", "wood_demand", "coal_demand",
                                    "non_doll_wood_demand", "non_doll_coal_demand", "residual_energy",
                                    "non_doll_residual_energy", "activity_coal_favor", "fuel_shortage_deaths",
                                    "zero_demand_removals", "reproduction_attempts", "forest_available",
                                    "forest_excluded", "fallback_farm", "fallback_none", "farm_contests",
                                    "competition_removals", "contest_wins", "contest_losses", "forest_failed",
                                    "births", "forest_success", "empty_farm_births")} ))
