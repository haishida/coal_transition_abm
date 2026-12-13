from dataclasses import dataclass
import os
import json
import warnings


@dataclass
class Params:
    #### Model Parameters ####
    width: int = 21
    height: int = 21
    init_Human: float = 0.5   # Initial human number (probability)
    mutant_rate: float = 0.05   # Mutant rate
    fix_initial_food_supply: bool = False
    timing_put_mine: int = 30
    coal_introduction_mode: str = "legacy"
    seed_coal_preference_count: int = 0
    uncultivable_range: int = 0   # Uncultivable field from mine
    desert_rate: float = 0.0   # Tendency of deserty area
    coal_ratio: float = 1.0   # Only for coal_favor, max value
    cultivable_rate: float = 1.0   # Cultivable rate of forests; default = 1.0

    #############
    ### Human ###
    #############
    metabo: float = 1.0
    bmr: float = 0.75   # BMR for human metabolism
    eta_Human: float = 1.0   # Thermal efficiency of human work
    fuel_needs_pc: float = 1.0   # Fuel needs of a human being; default = 1.0

    neighbor_radius: int = 10   # Search area/distance for fuels
    target_area: int = 2   # Search area for target cell to place offspring

    #############
    ### Fuels ###
    #############

    #### Mine / Coal ####
    exist_mine: bool = True
    mine_position: tuple = (10, 10)
    init_stock_Coal: float = 100000000000000000   # Initial stock

    ex_cost_Coal: float = 0.01   # Default = 0.01; range: 0.01, 0.02, ..., 0.10

    # Coal extraction cost function: f = a_0 + a_1 * x^a_2
    a_0: float = None   # Constant term
    a_1: float = 0.0   # Coefficient
    a_2: float = 1.0   # Exponent
    tr_cost_Coal: float = 0.005   # Transportation cost; default = 0.005

    #### Forest / Fuelwood ####
    forest_recovery_rate: float = 1.0
    potential_Wood: float = 1.0   # Default = 1.0
    lead_time_restration: int = 2   # Lead time of forest restoration from waste land
    ex_cost_Wood: float = 0.01   # Extraction energy cost per unit mass; default = 0.01
    tr_cost_Wood_ratio: float = 2.0   # Wood/Coal ratio of transportation cost per unit mass and distance
    tr_cost_Wood: float = None   # Transportation energy cost per unit mass and distance

    #### Decrease rate of transportation cost: coal and fuelwood ####
    interval: int = 10   # Period during which transportation cost decreases by dec_rate
    dec_rate: float = 0.0
    both: bool = True   # True: fuelwood and coal; False: coal only

    ############
    ### Food ###
    ############

    #### Farm / Food ####
    # Food does not require transportation cost.
    lead_time_ignored_farm_into_waste: int = 1
    potential_Food: float = 1.0
    ex_cost_Food: float = 0.02   # Default = 0.02

    def __post_init__(self):
        # Environment overrides are set *before* agents/model import, so all
        # module-level Params() objects receive identical experiment settings.
        overrides = json.loads(os.environ.get("COAL_ABM_OVERRIDES", "{}"))
        known = set(self.__dataclass_fields__)
        for name, value in overrides.items():
            if name not in known:
                raise ValueError(f"Unknown parameter: {name}")
            setattr(self, name, value)
        if self.coal_introduction_mode not in ("legacy", "coal_only", "no_coal"):
            raise ValueError("coal_introduction_mode must be legacy, coal_only or no_coal")
        count = self.seed_coal_preference_count
        if type(count) is not int or count not in (0, 1, 4, 8, 16):
            raise ValueError("Unsupported preference seeding count")
        if count and self.coal_introduction_mode == "legacy":
            raise ValueError("Preference seeding requires coal_only or no_coal")
        rho = self.forest_recovery_rate
        if isinstance(rho, bool) or not isinstance(rho, (int, float)) or not 0 <= rho <= 1:
            raise ValueError("forest_recovery_rate must be a finite number in [0, 1]")
        if rho < 1 and not self.fix_initial_food_supply:
            warnings.warn("Partial forest recovery with fix_initial_food_supply=False "
                          "can carry fuelwood stock into initial food supply.", stacklevel=2)
        # Recompute dependent cost parameters unless explicitly overridden.
        if "tr_cost_Wood" not in overrides:
            self.tr_cost_Wood = None
        if self.tr_cost_Wood is None:
            self.tr_cost_Wood = self.tr_cost_Wood_ratio * self.tr_cost_Coal

        self.a_0 = self.ex_cost_Coal