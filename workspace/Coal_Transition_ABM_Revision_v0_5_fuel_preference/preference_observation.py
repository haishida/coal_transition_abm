"""Step-level observations. State contains only scalar counts and sums."""
from collections import Counter
from math import isclose

from agents import Human, neighbor_forest, neighbor_mine
from forest_observation import ForestObservation, install as install_forest, ratio
from params import Params

params = Params()


class PreferenceObservation(ForestObservation):
    def __init__(self, settings):
        super().__init__(settings.forest_recovery_rate)
        self.mine_step = settings.timing_put_mine
        self.mine_position = settings.mine_position
        self.exist_mine = settings.exist_mine
        self.preference_rows = []

    def begin(self, model):
        super().begin(model)
        self.totals = Counter(dict.fromkeys((
            "wood_only", "coal_only", "mixed", "coal_eligible", "coal_buyers",
            "ratio_sum", "ratio_n", "births", "mutations", "attribute_changes",
            "effective_preference_changes", "budget_before", "budget_after",
            "wood_target", "coal_target", "wood", "coal", "wood_cost", "coal_cost",
            "unmet", "mixed_later_budget_limited", "mixed_later_supply_limited",
            "mixed_later_first_cost_and_budget_limited", "mixed_later_unmet",
            "mixed_budget_before", "mixed_budget_after", "mixed_wood", "mixed_coal",
            "mixed_unmet", "residual_max", "ratio_bin_0_25", "ratio_bin_25_50",
            "ratio_bin_50_75", "ratio_bin_75_100"
        ), 0))

    def birth(self, inherited, parent_flag, parent_ratio, flag, child_ratio):
        t = self.totals
        t["births"] += 1
        if not inherited:
            t["mutations"] += 1
            t["attribute_changes"] += (parent_flag, parent_ratio) != (flag, child_ratio)
            t["effective_preference_changes"] += (
                (parent_ratio if parent_flag else 0) != (child_ratio if flag else 0)
            )

    def collect(self, human, before):
        t = self.totals
        share = human.coal_ratio if human.coal_favor else 0
        t["wood_only" if share <= 0 else "coal_only" if share >= 1 else "mixed"] += 1
        t["coal_eligible"] += human.coal_favor
        t["coal_buyers"] += human.coal > 0
        if human.coal_favor:
            t["ratio_n"] += 1
            t["ratio_sum"] += share
            bins = ("ratio_bin_0_25", "ratio_bin_25_50", "ratio_bin_50_75", "ratio_bin_75_100")
            t[bins[min(3, int(share * 4))]] += 1
        wood_cost = human.tr_EI_wood + human.o_EI_wood
        coal_cost = human.tr_EI_coal + human.o_EI_coal
        short = max(0, human.fuel_needs - human.fuel)
        residual = before - human.energy - wood_cost - coal_cost
        assert isclose(residual, 0, abs_tol=1e-11) and human.energy >= -1e-11
        assert -1e-11 <= human.wood <= human.wood_needs + 1e-11
        assert -1e-11 <= human.coal <= human.coal_needs + 1e-11
        t["residual_max"] = max(t["residual_max"], abs(residual))
        t.update(dict(budget_before=before, budget_after=human.energy, wood_target=human.wood_needs,
                      coal_target=human.coal_needs, wood=human.wood, coal=human.coal,
                      wood_cost=wood_cost, coal_cost=coal_cost, unmet=short))
        if 0 < share < 1:
            t.update(dict(mixed_budget_before=before, mixed_budget_after=human.energy,
                          mixed_wood=human.wood, mixed_coal=human.coal, mixed_unmet=short))
            # Read the later fuel's accessible residual stock before returning to the scheduler.
            # Death clears the farm, but Mesa may also clear the cell. The wrapper below
            # supplies this diagnostic before death via the original death call.
    
    def later_fuel(self, human):
        if not human.coal_favor or not 0 < human.coal_ratio < 1:
            return
        coal_later = params.fuel_collection_order == "wood_first"
        if coal_later:
            shortage = human.coal_needs - human.coal
            first_cost = human.o_EI_wood + human.tr_EI_wood
            find = neighbor_mine
        else:
            shortage = human.wood_needs - human.wood
            first_cost = human.o_EI_coal + human.tr_EI_coal
            find = neighbor_forest
        if shortage <= 1e-11:
            return
        self.totals["mixed_later_unmet"] += shortage
        available = sum(f.size for f in find(human, params.neighbor_radius))
        if available + 1e-11 < shortage:
            self.totals["mixed_later_supply_limited"] += 1
        if available > 1e-11 and human.energy <= 1e-11:
            self.totals["mixed_later_budget_limited"] += 1
            self.totals["mixed_later_first_cost_and_budget_limited"] += first_cost > 1e-11

    def end(self, model):
        super().end(model)
        t = self.totals
        row = self.rows[-1]
        for key in ("wood", "coal", "unmet"):
            assert isclose(t[key], row["activity_all_" + key], abs_tol=1e-9)
        self.preference_rows.append(dict(Step=model.step_counter, **t,
            mean_eligible_ratio=ratio(t["ratio_sum"], t["ratio_n"])))


def install():
    install_forest()
    collect, death = Human.collect_fuel, Human.dead_or_alive

    def observed_collect(human):
        before = human.energy
        collect(human)
        human.model.preference_observer.collect(human, before)

    def observed_death(human):
        human.model.preference_observer.later_fuel(human)
        death(human)

    Human.collect_fuel = observed_collect
    Human.dead_or_alive = observed_death
