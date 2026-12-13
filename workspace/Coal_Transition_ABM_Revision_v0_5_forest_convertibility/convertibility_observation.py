"""Read-only T4 diagnostics. Persist only scalar counts and values."""
from math import fsum

from agents import Field, Human
from forest_observation import ForestObservation, ratio


class ConvertibilityObservation(ForestObservation):
    def __init__(self, model, settings):
        super().__init__(settings.forest_recovery_rate)
        self.mine_step = settings.timing_put_mine
        self.mine_position = settings.mine_position
        self.exist_mine = settings.exist_mine
        self.restoration_time = settings.lead_time_restration
        self.convertibility_rows = []
        self.cumulative_regenerations = 0
        self.cumulative_loss = 0
        initial = self.land_counts(model)
        self.previous_k = initial["K"]
        self.initial_land = initial

    def land_counts(self, model):
        true_forest = false_forest = farm = waste = viable_waste = 0
        for field in model.agents_by_type[Field]:
            if field.type == "Forest":
                true_forest += field.cultivable
                false_forest += not field.cultivable
            elif field.type == "Farm":
                farm += 1
            elif field.type == "Waste":
                waste += 1
                viable_waste += field.cultivable and self.restoration_time > 0
        forest = true_forest + false_forest
        return dict(convertible_forest=true_forest, nonconvertible_forest=false_forest,
                    forest=forest, realized_cr=ratio(true_forest, forest), farm=farm, waste=waste,
                    viable_waste=viable_waste, K=true_forest + farm + viable_waste)

    def mine_flags(self, model):
        center = model.grid[tuple(self.mine_position)]
        cells = center.get_neighborhood(1, include_center=True)
        return {cell.coordinate: field.cultivable for cell in cells for field in cell.agents
                if isinstance(field, Field)}

    def begin(self, model):
        super().begin(model)
        self.mine_flags_before = None
        self.mine_k = None
        self.mine_delta = self.mine_changes = self.loss = self.gain = 0
        if self.exist_mine and model.step_counter == self.mine_step:
            self.mine_flags_before = self.mine_flags(model)

    def after_mine(self, model):
        if self.mine_flags_before is not None:
            after = self.mine_flags(model)
            self.mine_changes = sum(after[pos] != old for pos, old in self.mine_flags_before.items())
            self.mine_k = self.land_counts(model)["K"]
            self.mine_delta = self.mine_k - self.previous_k

    def restored(self, before, after):
        self.loss += before and not after
        self.gain += after and not before

    def end(self, model):
        super().end(model)
        land = self.land_counts(model)
        if land["K"] != self.previous_k + self.mine_delta - self.loss + self.gain:
            raise ValueError(("cultivability balance", model.step_counter, land["K"], self.previous_k,
                              self.mine_delta, self.loss, self.gain))
        if self.gain:
            raise ValueError(("unexpected restoration of a False Waste", model.step_counter, self.gain))
        self.previous_k = land["K"]
        base = self.rows[-1]
        regenerated = base["waste_to_forest"]
        self.cumulative_regenerations += regenerated
        self.cumulative_loss += self.loss
        doll_pop = fsum(h.num for h in model.agents_by_type.get(Human, ()) if h.doll)
        wood, coal = base["activity_all_wood"], base["activity_all_coal"]
        self.convertibility_rows.append(dict(
            Step=model.step_counter, **land, K_after_mine=self.mine_k, mine_K_delta=self.mine_delta,
            mine_cultivability_changes=self.mine_changes, regenerations=regenerated,
            cumulative_regenerations=self.cumulative_regenerations, cultivability_loss=self.loss,
            cumulative_cultivability_loss=self.cumulative_loss, population_non_doll=base["population"],
            population_doll=doll_pop, population_all=base["population_with_doll"],
            coal_share=base["coal_share"], wood_actual=wood, coal_actual=coal,
            fuel_actual=wood + coal, coal_share_actual=ratio(coal, wood + coal), wood_stock=base["stock"]))
