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
class Insert:
    problem: TourismProblem
    day_index: int
    position: int
    node_id: int
    duration: int
    primitive_id: str = "P01_INSERT"

    def apply(self, itinerary: Itinerary) -> PrimitiveResult:
        validate_visit_index(
            itinerary, self.day_index, self.position, allow_end=True
        )
        validate_duration(self.problem, self.node_id, self.duration)
        validate_not_selected(itinerary, self.node_id)

        child = itinerary.copy()
        child.days[self.day_index].visits.insert(
            self.position,
            Visit(self.node_id, self.duration),
        )
        return PrimitiveResult(
            self.primitive_id,
            child,
            (self.node_id,),
            (self.day_index,),
            f"Inserted node {self.node_id} into day {self.day_index} "
            f"at position {self.position}",
        )
