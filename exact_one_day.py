"""Branch-and-bound for a small one-day instance under the locked objective."""
from collections import Counter
from functools import lru_cache
from math import fsum

from config.settings import (
    LUNCH_WINDOW_END, LUNCH_WINDOW_START, MIN_LUNCH_BREAK_MINUTES,
    SCENARIO_BOUNDARIES, TRANSITION_BUFFER_MINUTES,
)
from core.evaluator import evaluate_itinerary
from core.models import DayPlan, Itinerary, Visit
from experience.model_m4 import realized_utility, recommended_duration

TOL = 1e-9


def verify_route(problem, utilities, profile, route):
    boundary = SCENARIO_BOUNDARIES[1][0]
    day = DayPlan(1, boundary.start_node, boundary.end_node,
                  boundary.start_minute, boundary.end_minute,
                  [Visit(node, duration) for node, duration in route])
    return evaluate_itinerary(problem, Itinerary(profile, [day]), utilities)


def solve_exact(problem, utilities, profile, seed_route=(), recommended_only=False):
    boundary = SCENARIO_BOUNDARIES[1][0]
    initial = verify_route(problem, utilities, profile, seed_route)
    if not initial.feasible:
        raise ValueError("The initial lower-bound route must be feasible")
    best = initial.experience_utility
    best_route = tuple(seed_route)
    node_ids = sorted(problem.attraction_ids)
    nodes = [problem.nodes[i] for i in node_ids]
    values = [utilities[i].base_total for i in node_ids]
    grids = [(recommended_duration(n),) if recommended_only else tuple(reversed(n.allowed_durations())) for n in nodes]
    matrix = problem.travel_minutes
    food = [n.category == "Restaurants" or n.food for n in nodes]
    counters = Counter()

    @lru_cache(None)
    def optimistic_remaining(mask):
        return fsum(base for i, base in enumerate(values) if mask & (1 << i))

    @lru_cache(None)
    def reward(i, duration, position, streak):
        return realized_utility(nodes[i], utilities[node_ids[i]], duration, position, streak)[0]

    indices = sorted(range(len(nodes)), key=lambda i: (-values[i], node_ids[i]))

    def search(mask, last, clock, meal, category, streak, score, route):
        nonlocal best, best_route
        counters["visited_prefixes"] += 1
        fallback = MIN_LUNCH_BREAK_MINUTES if route and not meal else 0
        if clock + fallback + matrix[last, boundary.end_node] <= boundary.end_minute + TOL:
            counters["feasible_terminations"] += 1
            if score > best:
                best, best_route = score, route
        # Every possible added visit realizes at most its nonnegative base reward.
        # Do not prune on direct depot return or fallback lunch feasibility:
        # an extension can change the return leg or supply an overlapping meal.
        if score + optimistic_remaining(mask) < best - TOL:
            counters["bound_prunes"] += 1
            return
        for i in indices:
            bit = 1 << i
            if not mask & bit:
                continue
            node = nodes[i]
            node_id = node_ids[i]
            arrival = clock + (TRANSITION_BUFFER_MINUTES if route else 0) + matrix[last, node_id]
            start = max(arrival, node.opening_minute)
            next_streak = streak + 1 if node.category == category else 1
            for duration in grids[i]:
                end = start + duration
                if end > min(node.closing_minute, boundary.end_minute) + TOL:
                    counters["time_prunes"] += 1
                    continue
                qualifies = food[i] and start < LUNCH_WINDOW_END and end > LUNCH_WINDOW_START
                added = reward(i, duration, len(route) + 1, next_streak)
                search(mask ^ bit, node_id, end, meal or qualifies,
                       node.category, next_streak, score + added, route + ((node_id, duration),))

    search((1 << len(nodes)) - 1, boundary.start_node, boundary.start_minute,
           False, None, 0, 0.0, ())
    independently_evaluated = verify_route(problem, utilities, profile, best_route)
    assert independently_evaluated.feasible
    assert abs(independently_evaluated.experience_utility - best) < 1e-10
    return dict(optimum=independently_evaluated.experience_utility,
                optimum_route=best_route, **counters)
