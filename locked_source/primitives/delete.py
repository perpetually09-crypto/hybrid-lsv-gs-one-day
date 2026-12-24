from __future__ import annotations

from dataclasses import dataclass

from core.models import Itinerary
from primitives.base import PrimitiveResult
from primitives.validation import validate_visit_index


@dataclass(frozen=True, slots=True)
class Delete:
    day_index: int
    visit_index: int
    primitive_id: str = "P02_DELETE"

    def apply(self, itinerary: Itinerary) -> PrimitiveResult:
        validate_visit_index(itinerary, self.day_index, self.visit_index)
        child = itinerary.copy()
        removed = child.days[self.day_index].visits.pop(self.visit_index)
        return PrimitiveResult(
            self.primitive_id,
            child,
            (removed.node_id,),
            (self.day_index,),
            f"Deleted node {removed.node_id} from day {self.day_index} "
            f"at position {self.visit_index}",
        )
