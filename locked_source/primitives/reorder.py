from __future__ import annotations

from dataclasses import dataclass

from core.models import Itinerary
from primitives.base import PrimitiveResult
from primitives.errors import InvalidPermutationError
from primitives.validation import validate_day_index


@dataclass(frozen=True, slots=True)
class Reorder:
    day_index: int
    permutation: tuple[int, ...]
    primitive_id: str = "P06_REORDER"

    def apply(self, itinerary: Itinerary) -> PrimitiveResult:
        validate_day_index(itinerary, self.day_index)
        visits = itinerary.days[self.day_index].visits
        expected = tuple(range(len(visits)))
        if tuple(sorted(self.permutation)) != expected:
            raise InvalidPermutationError(
                f"Permutation {self.permutation} must contain each index "
                f"in {expected} exactly once"
            )

        child = itinerary.copy()
        original = child.days[self.day_index].visits
        child.days[self.day_index].visits = [
            original[index] for index in self.permutation
        ]
        return PrimitiveResult(
            self.primitive_id,
            child,
            tuple(visit.node_id for visit in child.days[self.day_index].visits),
            (self.day_index,),
            f"Reordered day {self.day_index} using {self.permutation}",
        )
