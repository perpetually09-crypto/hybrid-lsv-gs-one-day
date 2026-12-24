"""One-day duration-aware itinerary ILS, adapted from Marzal and Sebastia (2024)."""
from dataclasses import dataclass
from itertools import combinations
from random import Random

from config.settings import SCENARIO_BOUNDARIES
from core.evaluator import evaluate_itinerary
from core.models import DayPlan, Itinerary, Visit
from experience.model_m4 import recommended_duration

TOL = 1e-9
RESTART_AFTER = 10
TOTAL_CAP = 16500
MEMBERSHIP_LIMIT = 160


@dataclass
class Result:
    best_evaluation: object
    initial_best_utility: float
    full_evaluations: int
    stop_reason: str


def prefers(a, b):
    if not a.feasible:
        return False
    gap = a.experience_utility - b.experience_utility
    if abs(gap) > TOL:
        return gap > 0
    return a.travel_minutes < b.travel_minutes - TOL


def resequence(route):
    for i, j in combinations(range(len(route)), 2):
        candidate = list(route)
        candidate[i], candidate[j] = candidate[j], candidate[i]
        yield tuple(candidate)
        if j - i >= 3:
            yield route[:i] + route[i:j + 1][::-1] + route[j + 1:]


def durations(route, grids):
    for i, (node, duration) in enumerate(route):
        allowed = grids[node]
        at = allowed.index(duration)
        for next_at in (at - 1, at + 1):
            if 0 <= next_at < len(allowed):
                yield route[:i] + ((node, allowed[next_at]),) + route[i + 1:]
        if at == 0:
            continue
        for j, (recipient, value) in enumerate(route):
            options = grids[recipient]
            step = options.index(value) + 1
            if i == j or step == len(options):
                continue
            candidate = list(route)
            candidate[i] = (node, allowed[at - 1])
            candidate[j] = (recipient, options[step])
            yield tuple(candidate)


def membership(route, choices, ranking, rng):
    selected = {node for node, _ in route}
    candidates = []
    for node in ranking:
        if node in selected:
            continue
        for duration in choices[node]:
            for i in range(len(route) + 1):
                candidate = ((node, duration),)
                candidates.append(route[:i] + candidate + route[i:])
                if i < len(route):
                    candidates.append(route[:i] + candidate + route[i + 1:])
    rng.shuffle(candidates)
    return candidates[:MEMBERSHIP_LIMIT]


def run_itinerary_ils(problem, utilities, profile, seed):
    rng = Random(seed)
    boundary = SCENARIO_BOUNDARIES[1][0]
    nodes = sorted(problem.attraction_ids)
    grids = {node: problem.nodes[node].allowed_durations() for node in nodes}
    choices = {
        node: tuple(dict.fromkeys((grids[node][0], recommended_duration(problem.nodes[node]))))
        for node in nodes
    }
    ranking = sorted(nodes, key=lambda node: (-utilities[node].base_total**2 / choices[node][-1], node))
    calls = 0
    best_evaluation = None

    def score(route, phase):
        nonlocal calls, best_evaluation
        if calls >= TOTAL_CAP:
            raise RuntimeError("Evaluator call cap already exhausted")
        visits = [Visit(node, duration) for node, duration in route]
        day = DayPlan(1, boundary.start_node, boundary.end_node,
                      boundary.start_minute, boundary.end_minute, visits)
        evaluation = evaluate_itinerary(problem, Itinerary(profile, [day]), utilities)
        calls += 1
        if evaluation.feasible and (best_evaluation is None or prefers(evaluation, best_evaluation)):
            best_evaluation = evaluation
        return evaluation

    def improve(route, base, candidates, phase):
        for candidate in candidates:
            if calls == TOTAL_CAP:
                break
            evaluation = score(candidate, phase)
            if prefers(evaluation, base):
                route, base = candidate, evaluation
        return route, base

    route = ()
    evaluation = score(route, "itinerary_construction")
    for node in ranking:
        candidates = [route[:i] + ((node, duration),) + route[i:]
                      for i in range(len(route) + 1) for duration in choices[node]]
        route, evaluation = improve(route, evaluation, candidates, "itinerary_construction")
        if calls == TOTAL_CAP:
            break
    initial_utility = evaluation.experience_utility
    incumbent = route
    incumbent_evaluation = evaluation
    stagnant = 0
    while calls < TOTAL_CAP:
        route, evaluation = improve(route, evaluation, resequence(route), "itinerary_reorder")
        route, evaluation = improve(route, evaluation, durations(route, grids), "itinerary_duration")
        route, evaluation = improve(route, evaluation, membership(route, choices, ranking, rng),
                                    "itinerary_membership")
        if prefers(evaluation, incumbent_evaluation):
            incumbent, incumbent_evaluation = route, evaluation
            stagnant = 0
        else:
            stagnant += 1
            if stagnant % RESTART_AFTER == 0:
                route, evaluation = incumbent, incumbent_evaluation
        if route and calls < TOTAL_CAP:
            size = min(len(route), 1 + stagnant % 3)
            index = rng.randrange(len(route) - size + 1)
            candidate = route[:index] + route[index + size:]
            disturbed = score(candidate, "itinerary_shake")
            if disturbed.feasible:
                route, evaluation = candidate, disturbed

    return Result(best_evaluation, initial_utility, calls, "total_evaluator_cap")
