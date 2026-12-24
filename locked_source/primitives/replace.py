from __future__ import annotations

from dataclasses import dataclass

from core.models import Itinerary, TourismProblem, Visit
from primitives.base import PrimitiveResult
from primitives.validation import (
    validate_duration,
    validate_not_selected,
    validate_visit_index,
)


@dataclass(frozen=True, slots=True)
class Replace:
    problem: TourismProblem
    day_index: int
    visit_index: int
    new_node_id: int
    new_duration: int
    primitive_id: str = "P03_REPLACE"

    def apply(self, itinerary: Itinerary) -> PrimitiveResult:
        validate_visit_index(itinerary, self.day_index, self.visit_index)
        validate_duration(self.problem, self.new_node_id, self.new_duration)
        validate_not_selected(
            itinerary,
            self.new_node_id,
            excluding=(self.day_index, self.visit_index),
        )

        child = itinerary.copy()
        old = child.days[self.day_index].visits[self.visit_index]
        child.days[self.day_index].visits[self.visit_index] = Visit(
            self.new_node_id,
            self.new_duration,
        )
        return PrimitiveResult(
            self.primitive_id,
            child,
            (old.node_id, self.new_node_id),
            (self.day_index,),
            f"Replaced node {old.node_id} with {self.new_node_id} "
            f"in day {self.day_index}",
        )
