from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from core.models import Itinerary


@dataclass(frozen=True, slots=True)
class PrimitiveResult:
    primitive_id: str
    itinerary: Itinerary
    changed_nodes: tuple[int, ...]
    affected_days: tuple[int, ...]
    description: str


class Primitive(Protocol):
    primitive_id: str

    def apply(self, itinerary: Itinerary) -> PrimitiveResult:
        ...
