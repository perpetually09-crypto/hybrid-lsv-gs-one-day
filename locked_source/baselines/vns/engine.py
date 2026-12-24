from __future__ import annotations

from random import Random
from time import perf_counter

from constructors.realistic import construct_portfolio
from core.evaluator import EvaluationResult, evaluate_itinerary
from core.models import Itinerary, TourismProblem
from experience.base_utility import UtilityRecord
from search.population import better

from baselines.vns.models import VNSConfig, VNSRunResult
from baselines.vns.neighborhoods import (
    VNS_NEIGHBORHOODS,
    VNSMove,
    generate_move,
)


METHOD_ID = "VARIABLE_NEIGHBORHOOD_SEARCH"


def _initial_solution(
    problem: TourismProblem,
    utilities: dict[int, UtilityRecord],
    profile: str,
    days: int,
    seed: int,
    seeds_per_constructor: int,
) -> tuple[str, int, Itinerary, EvaluationResult]:
    records = construct_portfolio(
        problem,
        utilities,
        profile,
        days,
        seeds_per_constructor=seeds_per_constructor,
    )
    if not records:
        raise RuntimeError(
            "Realistic constructor portfolio returned no solution"
        )
    rng = Random(seed)
    shortlist = records[: min(5, len(records))]
    return rng.choice(shortlist)


def _first_improvement_local_search(
    problem: TourismProblem,
    utilities: dict[int, UtilityRecord],
    start: Itinerary,
    start_eval: EvaluationResult,
    neighborhood: str,
    rng: Random,
    sample_size: int,
    remaining_budget: int,
) -> tuple[
    Itinerary,
    EvaluationResult,
    int,
    VNSMove | None,
]:
    evaluations = 0
    for _ in range(min(sample_size, remaining_budget)):
        move = generate_move(
            problem,
            start,
            neighborhood,
            rng,
        )
        if move is None:
            break
        candidate_eval = evaluate_itinerary(
            problem,
            move.itinerary,
            utilities,
        )
        evaluations += 1
        if (
            candidate_eval.feasible
            and better(candidate_eval, start_eval)
        ):
            return (
                move.itinerary,
                candidate_eval,
                evaluations,
                move,
            )
    return start, start_eval, evaluations, None


def run_variable_neighborhood_search(
    problem: TourismProblem,
    utilities: dict[int, UtilityRecord],
    profile: str,
    days: int,
    seed: int,
    config: VNSConfig | None = None,
) -> VNSRunResult:
    config = config or VNSConfig()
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
    shaking_evaluations = 0
    local_search_evaluations = 0
    accepted_improvements = 0
    neighborhood_resets = 0
    iterations_since_improvement = 0
    k = 0
    effective_k_max = min(config.k_max, len(VNS_NEIGHBORHOODS))
    stop_reason = "evaluation_budget_exhausted"

    convergence_rows: list[dict[str, object]] = [{
        "iteration": 0,
        "full_evaluations": evaluations,
        "neighborhood_index": k + 1,
        "neighborhood": VNS_NEIGHBORHOODS[k],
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

        iterations += 1
        neighborhood = VNS_NEIGHBORHOODS[k]
        shake_move = generate_move(
            problem,
            current,
            neighborhood,
            rng,
        )
        if shake_move is None:
            decision_rows.append({
                "iteration": iterations,
                "full_evaluations": evaluations,
                "neighborhood_index": k + 1,
                "neighborhood": neighborhood,
                "stage": "shake",
                "move_available": False,
                "accepted": False,
                "global_best_improved": False,
            })
            k = (k + 1) % effective_k_max
            iterations_since_improvement += 1
            continue

        shaken_eval = evaluate_itinerary(
            problem,
            shake_move.itinerary,
            utilities,
        )
        evaluations += 1
        shaking_evaluations += 1

        candidate = shake_move.itinerary
        candidate_eval = shaken_eval
        local_move = None
        local_evaluations = 0

        if (
            shaken_eval.feasible
            and evaluations < config.evaluation_budget
        ):
            (
                candidate,
                candidate_eval,
                local_evaluations,
                local_move,
            ) = _first_improvement_local_search(
                problem,
                utilities,
                shake_move.itinerary,
                shaken_eval,
                neighborhood,
                rng,
                config.local_sample_size,
                config.evaluation_budget - evaluations,
            )
            evaluations += local_evaluations
            local_search_evaluations += local_evaluations

        improved_current = (
            candidate_eval.feasible
            and better(candidate_eval, current_eval)
        )
        improved_global = (
            candidate_eval.feasible
            and better(candidate_eval, best_eval)
        )

        if improved_current:
            current = candidate.copy()
            current_eval = candidate_eval
            accepted_improvements += 1

        if improved_global:
            best_itinerary = candidate.copy()
            best_eval = candidate_eval
            evaluations_to_best = evaluations
            iterations_since_improvement = 0
            k = 0
            neighborhood_resets += 1
        else:
            iterations_since_improvement += 1
            k = (k + 1) % effective_k_max

        decision_rows.append({
            "iteration": iterations,
            "full_evaluations": evaluations,
            "neighborhood_index": (
                VNS_NEIGHBORHOODS.index(neighborhood) + 1
            ),
            "neighborhood": neighborhood,
            "stage": "shake_plus_local_search",
            "shake_description": shake_move.description,
            "shake_feasible": shaken_eval.feasible,
            "local_search_evaluations": local_evaluations,
            "local_improvement_found": local_move is not None,
            "local_description": (
                local_move.description if local_move else ""
            ),
            "candidate_utility": candidate_eval.experience_utility,
            "current_improved": improved_current,
            "accepted": improved_current,
            "global_best_improved": improved_global,
            "next_neighborhood_index": k + 1,
        })

        convergence_rows.append({
            "iteration": iterations,
            "full_evaluations": evaluations,
            "neighborhood_index": k + 1,
            "neighborhood": VNS_NEIGHBORHOODS[k],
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
    return VNSRunResult(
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
        shaking_evaluations=shaking_evaluations,
        local_search_evaluations=local_search_evaluations,
        accepted_improvements=accepted_improvements,
        neighborhood_resets=neighborhood_resets,
        runtime_ms=runtime_ms,
        stop_reason=stop_reason,
        convergence_rows=tuple(convergence_rows),
        decision_rows=tuple(decision_rows),
    )
