from __future__ import annotations

from math import exp
from random import Random
from time import perf_counter

from constructors.realistic import construct_portfolio
from core.evaluator import evaluate_itinerary
from core.models import TourismProblem
from experience.base_utility import UtilityRecord
from search.population import better

from baselines.simulated_annealing.models import SAConfig, SARunResult
from baselines.simulated_annealing.neighborhoods import generate_neighbor


METHOD_ID = "SIMULATED_ANNEALING"


def _initial_solution(
    problem: TourismProblem,
    utilities: dict[int, UtilityRecord],
    profile: str,
    days: int,
    seed: int,
    seeds_per_constructor: int,
):
    records = construct_portfolio(
        problem,
        utilities,
        profile,
        days,
        seeds_per_constructor=seeds_per_constructor,
    )
    if not records:
        raise RuntimeError("Realistic constructor portfolio returned no solution")

    # Select one member reproducibly from the quality-ordered portfolio.
    rng = Random(seed)
    shortlist = records[: min(5, len(records))]
    return rng.choice(shortlist)


def run_simulated_annealing(
    problem: TourismProblem,
    utilities: dict[int, UtilityRecord],
    profile: str,
    days: int,
    seed: int,
    config: SAConfig | None = None,
) -> SARunResult:
    config = config or SAConfig()
    rng = Random(seed)
    total_started = perf_counter()
    initialization_started = perf_counter()

    _, _, initial, initial_eval = _initial_solution(
        problem,
        utilities,
        profile,
        days,
        seed,
        config.initialization_seeds_per_constructor,
    )
    current = initial.copy()
    current_eval = evaluate_itinerary(problem, current, utilities)
    initialization_evaluations = 1
    initialization_runtime_ms = (
        perf_counter() - initialization_started
    ) * 1000.0
    search_started = perf_counter()
    best_itinerary = current.copy()
    best_eval = current_eval

    evaluations = 0
    evaluations_to_best = 0
    iterations = 0
    accepted_moves = 0
    accepted_worse_moves = 0
    improving_moves = 0
    iterations_since_improvement = 0
    temperature = config.initial_temperature
    stop_reason = "evaluation_budget_exhausted"

    convergence_rows: list[dict[str, object]] = [{
        "iteration": 0,
        "full_evaluations": evaluations,
        "temperature": temperature,
        "current_utility": current_eval.experience_utility,
        "best_utility": best_eval.experience_utility,
        "best_landmark_utility": best_eval.landmark_utility,
        "best_travel_minutes": best_eval.travel_minutes,
        "selected_pois": len(best_itinerary.selected_poi_ids()),
    }]
    decision_rows: list[dict[str, object]] = []

    while evaluations < config.evaluation_budget:
        if iterations_since_improvement >= config.stagnation_limit:
            stop_reason = "stagnation_limit"
            break
        if temperature < config.minimum_temperature:
            stop_reason = "minimum_temperature"
            break

        move = generate_neighbor(problem, current, rng)
        if move is None:
            stop_reason = "no_available_neighborhood"
            break

        iterations += 1
        candidate = move.itinerary
        candidate_eval = evaluate_itinerary(
            problem,
            candidate,
            utilities,
        )
        evaluations += 1

        utility_delta = (
            candidate_eval.experience_utility
            - current_eval.experience_utility
        )
        lexicographic_improvement = (
            candidate_eval.feasible
            and better(candidate_eval, current_eval)
        )
        acceptance_probability = 0.0
        accepted = False
        reason = "infeasible"

        if candidate_eval.feasible:
            if lexicographic_improvement:
                accepted = True
                reason = "improvement"
                acceptance_probability = 1.0
            else:
                acceptance_probability = min(
                    1.0,
                    exp(
                        min(
                            0.0,
                            utility_delta / max(temperature, 1e-12),
                        )
                    ),
                )
                accepted = rng.random() < acceptance_probability
                reason = (
                    "metropolis_accept"
                    if accepted
                    else "metropolis_reject"
                )

        if accepted:
            if utility_delta < -1e-12:
                accepted_worse_moves += 1
            accepted_moves += 1
            current = candidate
            current_eval = candidate_eval

        global_improved = (
            candidate_eval.feasible
            and better(candidate_eval, best_eval)
        )
        if global_improved:
            best_itinerary = candidate.copy()
            best_eval = candidate_eval
            evaluations_to_best = evaluations
            improving_moves += 1
            iterations_since_improvement = 0
        else:
            iterations_since_improvement += 1

        decision_rows.append({
            "iteration": iterations,
            "full_evaluations": evaluations,
            "temperature": temperature,
            "neighborhood": move.neighborhood,
            "affected_nodes": "|".join(
                str(node_id) for node_id in move.affected_nodes
            ),
            "description": move.description,
            "feasible": candidate_eval.feasible,
            "utility_delta": utility_delta,
            "landmark_delta": (
                candidate_eval.landmark_utility
                - current_eval.landmark_utility
                if not accepted else 0.0
            ),
            "acceptance_probability": acceptance_probability,
            "accepted": accepted,
            "acceptance_reason": reason,
            "global_best_improved": global_improved,
        })

        temperature *= config.cooling_rate
        convergence_rows.append({
            "iteration": iterations,
            "full_evaluations": evaluations,
            "temperature": temperature,
            "current_utility": current_eval.experience_utility,
            "best_utility": best_eval.experience_utility,
            "best_landmark_utility": best_eval.landmark_utility,
            "best_travel_minutes": best_eval.travel_minutes,
            "selected_pois": len(best_itinerary.selected_poi_ids()),
            "iterations_since_improvement": (
                iterations_since_improvement
            ),
        })

    search_runtime_ms = (perf_counter() - search_started) * 1000.0
    runtime_ms = (perf_counter() - total_started) * 1000.0
    return SARunResult(
        method_id=METHOD_ID,
        seed=seed,
        days=days,
        initial_itinerary=initial.copy(),
        initial_evaluation=initial_eval,
        best_itinerary=best_itinerary.copy(),
        best_evaluation=best_eval,
        initialization_evaluations=initialization_evaluations,
        initialization_runtime_ms=initialization_runtime_ms,
        search_runtime_ms=search_runtime_ms,
        full_evaluations=evaluations,
        evaluations_to_best=evaluations_to_best,
        iterations=iterations,
        accepted_moves=accepted_moves,
        accepted_worse_moves=accepted_worse_moves,
        improving_moves=improving_moves,
        runtime_ms=runtime_ms,
        stop_reason=stop_reason,
        convergence_rows=tuple(convergence_rows),
        decision_rows=tuple(decision_rows),
    )
