from __future__ import annotations
from random import Random
from core.models import Itinerary, Visit
from baselines.vns.neighborhoods import VNS_NEIGHBORHOODS, generate_move

def route_aware_order_crossover(
    parent_a: Itinerary,
    parent_b: Itinerary,
    rng: Random,
) -> Itinerary:
    """Order crossover with inherited day assignments and no hidden repair."""
    child = parent_a.copy()
    for day in child.days:
        day.visits.clear()

    genes_a = [
        (day_index, visit.node_id, visit.duration)
        for day_index, day in enumerate(parent_a.days)
        for visit in day.visits
    ]
    genes_b = [
        (day_index, visit.node_id, visit.duration)
        for day_index, day in enumerate(parent_b.days)
        for visit in day.visits
    ]
    if not genes_a:
        return parent_b.copy()
    if not genes_b:
        return parent_a.copy()

    left = rng.randrange(len(genes_a))
    right = rng.randrange(left, len(genes_a))
    segment = genes_a[left:right + 1]
    used = {node_id for _, node_id, _ in segment}

    target_length = max(len(genes_a), len(genes_b))
    remaining = [
        gene for gene in genes_b
        if gene[1] not in used
    ]
    needed = max(0, target_length - len(segment))
    combined = remaining[:left] + segment + remaining[left:left + needed]
    if len(combined) < target_length:
        for gene in genes_a:
            if gene[1] not in {item[1] for item in combined}:
                combined.append(gene)
                if len(combined) >= target_length:
                    break

    seen: set[int] = set()
    for day_index, node_id, duration in combined:
        if node_id in seen:
            continue
        seen.add(node_id)
        safe_day = min(max(0, day_index), len(child.days) - 1)
        child.days[safe_day].visits.append(Visit(node_id, duration))
    return child

def mutate_itinerary(
    problem,
    itinerary: Itinerary,
    rng: Random,
):
    neighborhoods = list(VNS_NEIGHBORHOODS)
    rng.shuffle(neighborhoods)
    for neighborhood in neighborhoods:
        move = generate_move(problem, itinerary, neighborhood, rng)
        if move is not None:
            return move.itinerary, neighborhood, move.description
    return itinerary.copy(), "NONE", "No mutation available"
