from __future__ import annotations

from dataclasses import dataclass

from core.models import Itinerary
from primitives.base import PrimitiveResult
from primitives.validation import validate_visit_index


@dataclass(frozen=True, slots=True)
class Relocate:
    day_index: int
    from_index: int
    to_position: int
    primitive_id: str = "P04_RELOCATE"

    def apply(self, itinerary: Itinerary) -> PrimitiveResult:
        validate_visit_index(itinerary, self.day_index, self.from_index)
        validate_visit_index(
            itinerary, self.day_index, self.to_position, allow_end=True
        )

        child = itinerary.copy()
        visits = child.days[self.day_index].visits
        moved = visits.pop(self.from_index)

        # to_position refers to the original list. Adjust after removal.
        adjusted_position = self.to_position
        if self.to_position > self.from_index:
            adjusted_position -= 1
        visits.insert(adjusted_position, moved)

        return PrimitiveResult(
            self.primitive_id,
            child,
            (moved.node_id,),
            (self.day_index,),
            f"Relocated node {moved.node_id} in day {self.day_index} "
            f"from {self.from_index} to {adjusted_position}",
        )
