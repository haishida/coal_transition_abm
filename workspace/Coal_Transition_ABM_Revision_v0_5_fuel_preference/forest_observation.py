"""Optional read-only observation of the existing model phases."""
from collections import Counter
from itertools import chain
from math import fsum

from agents import Field, Human


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


class ForestObservation:
    def __init__(self, rho):
        self.rho = rho
        self.rows = []
        self.introduction = []
        self.tracked = {}
        self.pre_mine = {}

    def begin(self, model):
        self.flows = Counter()
        self.all_fuel = Counter()
        self.non_doll_fuel = Counter()
        self.opening = fsum(field.size for field in model.agents_by_type[Field] if field.type == "Forest")
        if model.step_counter == self.mine_step:
            if not self.exist_mine:
                return
            lands = Counter(field.type for field in model.agents_by_type[Field])
            population = fsum(h.num for h in model.agents_by_type.get(Human, ()) if not h.doll)
            center = model.grid[tuple(self.mine_position)]
            for cell in center.get_neighborhood(1, include_center=False):
                field = next(a for a in cell.agents if isinstance(a, Field))
                residents = sum(isinstance(a, Human) for a in cell.agents)
                self.pre_mine[cell.coordinate] = dict(x=cell.coordinate[0], y=cell.coordinate[1],
                    before_type=field.type, before_size=field.size, old_residents=residents,
                    pre_population=population, pre_forests=lands["Forest"],
                    pre_farms=lands["Farm"], pre_waste=lands["Waste"])

    def before_harvest(self, model):
        self.stocks = {f.unique_id: (f.size, f.potential_Wood)
                       for f in model.agents_by_type[Field] if f.type == "Forest"}
        if model.step_counter == self.mine_step and self.pre_mine:
            for h in model.agents_by_type.get(Human, ()):
                if h.doll and h.cell.coordinate in self.pre_mine:
                    row = dict(self.pre_mine[h.cell.coordinate], new_doll=1, first_food=h.food,
                               removed_zero_food=0, death_fuel_shortage=0, survives_step=0)
                    self.tracked[h.unique_id] = row

    def after_harvest(self, model):
        self.after = 0.0
        harvest = []
        excess = []
        for f in model.agents_by_type[Field]:
            if f.type == "Forest":
                before, capacity = self.stocks[f.unique_id]
                taken = before - f.size
                harvest.append(taken)
                excess.append(max(0, taken - self.rho * capacity))
                self.after += f.size
        self.harvest = fsum(harvest)
        self.excess = fsum(excess)

    def transition(self, field, old, new):
        self.flows[old + "_to_" + new] += 1
        if old == "Forest":
            self.flows["outflow"] += field.size
        elif new == "Forest":
            self.flows["inflow"] += field.size

    def fuel(self, h):
        v = dict(coal=h.coal, wood=h.wood, demand=h.fuel_needs, unmet=max(h.fuel_needs-h.fuel, 0),
                 extract_wood=h.o_EI_wood, transport_wood=h.tr_EI_wood,
                 extract_coal=h.o_EI_coal, transport_coal=h.tr_EI_coal,
                 mileage_wood=h.mileage_wood, mileage_coal=h.mileage_coal)
        self.all_fuel.update(v)
        if not h.doll:
            self.non_doll_fuel.update(v)
        if h.model.step_counter == self.mine_step and h.unique_id in self.tracked:
            row = self.tracked[h.unique_id]
            removed = h not in h.model.agents
            row["removed_zero_food"] = int(removed and h.food == 0)
            row["death_fuel_shortage"] = int(removed and h.fuel_needs > 0)

    def end(self, model):
        lands = Counter()
        forest = []
        below = zero = 0
        for field in model.agents_by_type[Field]:
            lands[field.type] += 1
            if field.type == "Forest":
                assert 0 <= field.size <= field.potential_Wood
                forest.append(field.size)
                below += field.size < field.potential_Wood
                zero += field.size == 0
        n = len(forest)
        closing = fsum(forest)
        fl = self.flows
        residual = closing - fsum((self.opening, -self.harvest, fl["regrowth"], fl["first_fill"],
                                    fl["inflow"], -fl["outflow"]))
        tolerance = 1e-12 * max(1, abs(self.opening), abs(closing), abs(fl["inflow"]),abs(fl["outflow"]))
        if (abs(residual) > tolerance or abs(self.harvest-self.all_fuel["wood"]) > tolerance
                or sum(lands.values()) != model.width * model.height):
            raise ValueError((model.step_counter, residual, self.harvest, self.all_fuel["wood"], lands))
        humans = model.agents_by_type.get(Human, ())
        all_population = fsum(h.num for h in humans)
        eligible = [h for h in humans if not h.doll]
        base = model.df.iloc[-1]
        row = dict(Step=model.step_counter, population=base.Population, population_with_doll=all_population,
                   coal_share=base.Coal_share if any(h.coal + h.wood > 0 for h in eligible) else None,
                   coal_favor_share=base.Coal_favor_share if eligible else None,
                   wood_end_non_doll=fsum(h.wood for h in eligible), coal_end_non_doll=base.Annual_coal_production,
                   forest=lands["Forest"], farm=lands["Farm"], waste=lands["Waste"], mine=lands["Mine"],
                   desert=lands["Desert"], forest_to_farm=fl["Forest_to_Farm"], farm_to_waste=fl["Farm_to_Waste"],
                   waste_to_forest=fl["Waste_to_Forest"],
                   other_transitions=sum(v for k,v in fl.items() if "_to_" in k and
                                         k not in {"Forest_to_Farm","Farm_to_Waste","Waste_to_Forest"}),
                   opening_wood_stock=self.opening, after_harvest_stock=self.after, stock=closing,
                   forest_capacity_mean=ratio(closing,n), forest_below_capacity=below, forest_zero=zero,
                   harvest=self.harvest, excess_harvest=self.excess, regrowth=fl["regrowth"],
                   first_fill=fl["first_fill"], inflow=fl["inflow"], outflow=fl["outflow"],
                   residual=residual, tolerance=tolerance)
        for prefix, fuel in (("activity_all_", self.all_fuel), ("activity_non_doll_", self.non_doll_fuel)):
            for key in ("coal","wood","demand","unmet","extract_wood","transport_wood","extract_coal","transport_coal"):
                row[prefix+key] = fuel[key]
            row[prefix+"satisfaction"] = ratio(fuel["demand"]-fuel["unmet"],fuel["demand"])
            total_cost = 0
            for key in ("wood", "coal"):
                cost = fuel[f"extract_{key}"]+fuel[f"transport_{key}"]
                total_cost += cost
                row[prefix+key+"_cost_per_fu"] = ratio(cost,fuel[key])
                row[prefix+key+"_distance"] = ratio(fuel[f"mileage_{key}"],fuel[key])
            row[prefix+"cost_per_fu"] = ratio(total_cost, fuel["wood"]+fuel["coal"])
        self.rows.append(row)
        if model.step_counter == self.mine_step:
            live_ids = {h.unique_id for h in humans}
            for uid, info in self.tracked.items():
                info["survives_step"] = int(uid in live_ids)
                self.introduction.append(info)
            self.tracked.clear()


def install():
    """Install wrappers only in a dedicated observation worker."""
    set_type, grow, collect = Field.type.fset, Field.grow, Human.collect_fuel

    def transition(field, value):
        old = field.type
        observer = getattr(field.model, "forest_observer", None)
        if observer is not None and old != value:
            observer.transition(field, old, value)
        set_type(field, value)

    def growth(field):
        observer = getattr(field.model, "forest_observer", None)
        if observer is None or field.type != "Forest":
            return grow(field)
        first, prior = field.pending_forest_fill, field.size
        grow(field)
        observer.flows["first_fill" if first else "regrowth"] += field.size - prior

    def fuel(human):
        collect(human)
        human.model.forest_observer.fuel(human)

    Field.type = Field.type.setter(transition)
    Field.grow = growth
    Human.collect_fuel = fuel
