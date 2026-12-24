from __future__ import annotations

from core.models import Itinerary, TourismProblem
from primitives.errors import (
    DuplicatePOIError,
    InvalidDayIndexError,
    InvalidDurationError,
    InvalidNodeError,
    InvalidVisitIndexError,
)


def validate_day_index(itinerary: Itinerary, day_index: int) -> None:
    if day_index < 0 or day_index >= len(itinerary.days):
        raise InvalidDayIndexError(
            f"day_index={day_index} is outside [0, {len(itinerary.days) - 1}]"
        )


def validate_visit_index(
    itinerary: Itinerary,
    day_index: int,
    visit_index: int,
    *,
    allow_end: bool = False,
) -> None:
    validate_day_index(itinerary, day_index)
    size = len(itinerary.days[day_index].visits)
    upper = size if allow_end else size - 1
    if visit_index < 0 or visit_index > upper:
        qualifier = "insertion" if allow_end else "visit"
        raise InvalidVisitIndexError(
            f"{qualifier} index={visit_index} is invalid for day {day_index} "
            f"with {size} visits"
        )


def validate_attraction(problem: TourismProblem, node_id: int) -> None:
    node = problem.nodes.get(node_id)
    if node is None:
        raise InvalidNodeError(f"Unknown node_id={node_id}")
    if not node.is_attraction:
        raise InvalidNodeError(
            f"Node {node_id} is a boundary node and cannot be used as a visit"
        )


def validate_duration(
    problem: TourismProblem,
    node_id: int,
    duration: int,
) -> None:
    validate_attraction(problem, node_id)
    if duration not in problem.nodes[node_id].allowed_durations():
        raise InvalidDurationError(
            f"Duration {duration} is invalid for node {node_id}; "
            f"allowed={problem.nodes[node_id].allowed_durations()}"
        )


def validate_not_selected(
    itinerary: Itinerary,
    node_id: int,
    *,
    excluding: tuple[int, int] | None = None,
) -> None:
    for day_index, day in enumerate(itinerary.days):
        for visit_index, visit in enumerate(day.visits):
            if excluding == (day_index, visit_index):
                continue
            if visit.node_id == node_id:
                raise DuplicatePOIError(
                    f"Node {node_id} is already selected at "
                    f"day={day_index}, visit={visit_index}"
                )
