from __future__ import annotations

from dataclasses import dataclass
from random import Random

from core.models import Itinerary, TourismProblem, Visit
from experience.model_m4 import recommended_duration


NEIGHBORHOODS: tuple[str, ...] = (
    "RELOCATE",
    "SWAP",
    "UNAVAILABLE",  # Empty slot preserves the original seeded search order.
    "REPLACE",
    "INSERT",
    "DELETE",
)


@dataclass(frozen=True, slots=True)
class NeighborMove:
    neighborhood: str
    itinerary: Itinerary
    affected_nodes: tuple[int, ...]
    description: str


def _selected_locations(itinerary: Itinerary) -> list[tuple[int, int, int]]:
    return [
        (day_index, visit_index, visit.node_id)
        for day_index, day in enumerate(itinerary.days)
        for visit_index, visit in enumerate(day.visits)
    ]


def _unselected(problem: TourismProblem, itinerary: Itinerary) -> list[int]:
    selected = set(itinerary.selected_poi_ids())
    return [
        node_id
        for node_id in problem.attraction_ids
        if node_id not in selected
    ]


def generate_neighbor(
    problem: TourismProblem,
    itinerary: Itinerary,
    rng: Random,
) -> NeighborMove | None:
    """Generate one generic structural neighbor without semantic diagnosis."""
    available = list(NEIGHBORHOODS)
    rng.shuffle(available)

    for neighborhood in available:
        child = itinerary.copy()
        locations = _selected_locations(child)
        unselected = _unselected(problem, child)

        if neighborhood == "RELOCATE":
            eligible_days = [
                index for index, day in enumerate(child.days)
                if len(day.visits) >= 2
            ]
            if not eligible_days:
                continue
            day_index = rng.choice(eligible_days)
            day = child.days[day_index]
            source = rng.randrange(len(day.visits))
            target = rng.randrange(len(day.visits))
            if source == target:
                target = (target + 1) % len(day.visits)
            visit = day.visits.pop(source)
            day.visits.insert(target, visit)
            return NeighborMove(
                neighborhood,
                child,
                (visit.node_id,),
                f"Relocate node {visit.node_id} within day {day_index + 1}",
            )

        if neighborhood == "SWAP":
            eligible_days = [
                index for index, day in enumerate(child.days)
                if len(day.visits) >= 2
            ]
            if not eligible_days:
                continue
            day_index = rng.choice(eligible_days)
            day = child.days[day_index]
            first, second = rng.sample(range(len(day.visits)), 2)
            node_a = day.visits[first].node_id
            node_b = day.visits[second].node_id
            day.visits[first], day.visits[second] = (
                day.visits[second],
                day.visits[first],
            )
            return NeighborMove(
                neighborhood,
                child,
                (node_a, node_b),
                f"Swap nodes {node_a} and {node_b} in day {day_index + 1}",
            )

        if neighborhood == "UNAVAILABLE":
            continue

        if neighborhood == "REPLACE":
            if not locations or not unselected:
                continue
            day_index, visit_index, old_node = rng.choice(locations)
            new_node = rng.choice(unselected)
            duration = recommended_duration(problem.nodes[new_node])
            child.days[day_index].visits[visit_index] = Visit(
                new_node,
                duration,
            )
            return NeighborMove(
                neighborhood,
                child,
                (old_node, new_node),
                f"Replace node {old_node} with node {new_node}",
            )

        if neighborhood == "INSERT":
            if not unselected:
                continue
            new_node = rng.choice(unselected)
            day_index = rng.randrange(len(child.days))
            position = rng.randrange(
                len(child.days[day_index].visits) + 1
            )
            duration = recommended_duration(problem.nodes[new_node])
            child.days[day_index].visits.insert(
                position,
                Visit(new_node, duration),
            )
            return NeighborMove(
                neighborhood,
                child,
                (new_node,),
                f"Insert node {new_node} into day {day_index + 1}",
            )

        if neighborhood == "DELETE":
            if not locations:
                continue
            day_index, visit_index, node_id = rng.choice(locations)
            child.days[day_index].visits.pop(visit_index)
            return NeighborMove(
                neighborhood,
                child,
                (node_id,),
                f"Delete node {node_id} from day {day_index + 1}",
            )

    return None
