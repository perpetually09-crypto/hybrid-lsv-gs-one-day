from __future__ import annotations

from dataclasses import dataclass

from core.models import Itinerary, TourismProblem
from primitives.base import PrimitiveResult
from primitives.validation import validate_duration, validate_visit_index


@dataclass(frozen=True, slots=True)
class ExtendDuration:
    problem: TourismProblem
    day_index: int
    visit_index: int
    steps: int = 1
    primitive_id: str = "P07_EXTEND_DURATION"

    def apply(self, itinerary: Itinerary) -> PrimitiveResult:
        if self.steps <= 0:
            raise ValueError("steps must be positive")
        validate_visit_index(itinerary, self.day_index, self.visit_index)

        visit = itinerary.days[self.day_index].visits[self.visit_index]
        node = self.problem.nodes[visit.node_id]
        new_duration = visit.duration + node.duration_step * self.steps
        validate_duration(self.problem, visit.node_id, new_duration)

        child = itinerary.copy()
        child.days[self.day_index].visits[self.visit_index].duration = new_duration
        return PrimitiveResult(
            self.primitive_id,
            child,
            (visit.node_id,),
            (self.day_index,),
            f"Extended node {visit.node_id} duration from {visit.duration} "
            f"to {new_duration}",
        )
