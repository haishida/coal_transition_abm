"""One-time preference seeding of existing residents."""
from collections import Counter
from math import fsum

from agents import Field, Human, distance_cell
from introduction_observation import state_digest


def event_state(model):
    humans = model.agents_by_type.get(Human, ())
    fields = model.agents_by_type[Field]
    land = Counter(f.type for f in fields)
    return dict(humans=len(humans), population=fsum(h.num for h in humans),
                coal_favor=sum(h.coal_favor for h in humans), dolls=sum(h.doll for h in humans),
                food=fsum(h.food for h in humans), energy=fsum(h.energy for h in humans),
                farm=land["Farm"], forest=land["Forest"], waste=land["Waste"], mine=land["Mine"],
                field_size=fsum(f.size for f in fields), stock=fsum(f.current_stock for f in fields))


class PreferenceSeeding:
    def __init__(self, model, count, ratio):
        self.count = count
        self.ratio = ratio
        self.center = model.grid[tuple(model.mine_position[0])]
        self.before = event_state(model)
        self.pre_digest = state_digest(model)
        ranked = sorted(
            (h for h in model.agents_by_type.get(Human, ()) if self.eligible(h)),
            key=lambda h: (distance_cell(h.cell, self.center), h.cell.coordinate, h.unique_id),
        )
        self.eligible_count = len(ranked)
        self.ids = tuple(h.unique_id for h in ranked[:count])

    def eligible(self, h):
        return (not h.doll and h.cell is not None and h.cell is not self.center
                and (h.coal_favor, h.coal_ratio) != (True, self.ratio))

    def apply(self, model):
        if hasattr(model, "preference_event"):
            raise RuntimeError("Preference event already applied")
        after_mine = event_state(model)
        unchanged_before = state_digest(model, omit_preference_ids=self.ids)
        humans = {h.unique_id: h for h in model.agents_by_type.get(Human, ())}
        targets = []
        for uid in self.ids:
            h = humans.get(uid)
            if h is None or not self.eligible(h):
                continue
            x, y = h.cell.coordinate
            targets.append(dict(id=uid, x=x, y=y, distance=distance_cell(h.cell, self.center),
                                before_favor=h.coal_favor, before_ratio=h.coal_ratio,
                                after_favor=True, after_ratio=self.ratio, population=h.num))
            h.coal_favor, h.coal_ratio = True, self.ratio
        if state_digest(model, omit_preference_ids=self.ids) != unchanged_before:
            raise RuntimeError("Unexpected state or RNG change during preference seeding")
        actual = len(targets)
        reason = ""
        if actual != self.count:
            reason = ("insufficient_pre_event_candidates" if self.eligible_count < self.count
                      else "candidate_no_longer_eligible")
        return dict(step=model.step_counter, requested=self.count, eligible=self.eligible_count,
                    actual=actual, reason=reason, pre_digest=self.pre_digest, targets=targets,
                    before=self.before, after_mine=after_mine, after=event_state(model))
