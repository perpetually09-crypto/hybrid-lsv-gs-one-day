from __future__ import annotations

from random import Random
from time import perf_counter

from config.settings import SCENARIO_BOUNDARIES
from core.evaluator import evaluate_itinerary
from core.models import DayPlan, Itinerary, TourismProblem, Visit
from experience.base_utility import UtilityRecord
from experience.model_m4 import recommended_duration

from baselines.greedy.models import GreedyConfig, GreedyRunResult


METHOD_ID = "GREEDY_UTILITY_SEARCH"


def empty_itinerary(profile: str, days: int) -> Itinerary:
    return Itinerary(
        profile,
        [
            DayPlan(
                index + 1,
                boundary.start_node,
                boundary.end_node,
                boundary.start_minute,
                boundary.end_minute,
            )
            for index, boundary in enumerate(SCENARIO_BOUNDARIES[days])
        ],
    )


def _candidate_key(
    gain: float,
    landmark_gain: float,
    travel_change: float,
    waiting_change: float,
    random_tie: float,
) -> tuple[float, float, float, float, float]:
    return (
        gain,
        landmark_gain,
        -travel_change,
        -waiting_change,
        random_tie,
    )


def run_greedy_utility_search(
    problem: TourismProblem,
    utilities: dict[int, UtilityRecord],
    profile: str,
    days: int,
    seed: int,
    config: GreedyConfig | None = None,
) -> GreedyRunResult:
    config = config or GreedyConfig()
    rng = Random(seed)
    started = perf_counter()

    current = empty_itinerary(profile, days)
    current_eval = evaluate_itinerary(problem, current, utilities)
    evaluations = 1
    evaluations_to_best = 1
    insertion_count = 0
    remaining = set(problem.attraction_ids)
    convergence_rows: list[dict[str, object]] = [{
        "step": 0,
        "full_evaluations": evaluations,
        "best_utility": current_eval.experience_utility,
        "best_landmark_utility": current_eval.landmark_utility,
        "best_travel_minutes": current_eval.travel_minutes,
        "selected_pois": 0,
    }]
    decision_rows: list[dict[str, object]] = []
    stop_reason = "no_feasible_positive_gain"

    while remaining and evaluations < config.evaluation_budget:
        candidate_records: list[
            tuple[
                tuple[float, float, float, float, float],
                int,
                int,
                int,
                Itinerary,
                EvaluationResult,
            ]
        ] = []
        ordered_nodes = sorted(
            remaining,
            key=lambda node_id: utilities[node_id].base_total,
            reverse=True,
        )[: config.candidate_node_limit]

        budget_exhausted = False
        for node_id in ordered_nodes:
            duration = recommended_duration(problem.nodes[node_id])
            for day_index, day in enumerate(current.days):
                for position in range(len(day.visits) + 1):
                    if evaluations >= config.evaluation_budget:
                        budget_exhausted = True
                        break

                    trial = current.copy()
                    trial.days[day_index].visits.insert(
                        position,
                        Visit(node_id, duration),
                    )
                    result = evaluate_itinerary(problem, trial, utilities)
                    evaluations += 1

                    gain = (
                        result.experience_utility
                        - current_eval.experience_utility
                    )
                    landmark_gain = (
                        result.landmark_utility
                        - current_eval.landmark_utility
                    )
                    travel_change = (
                        result.travel_minutes
                        - current_eval.travel_minutes
                    )
                    waiting_change = (
                        result.waiting_minutes
                        - current_eval.waiting_minutes
                    )
                    random_tie = (
                        rng.random()
                        if config.randomized_tie_breaking
                        else 0.0
                    )

                    decision_rows.append({
                        "step": insertion_count + 1,
                        "full_evaluations": evaluations,
                        "node_id": node_id,
                        "day_index": day_index,
                        "position": position,
                        "duration": duration,
                        "feasible": result.feasible,
                        "experience_gain": gain,
                        "landmark_gain": landmark_gain,
                        "travel_change": travel_change,
                        "waiting_change": waiting_change,
                    })

                    if result.feasible and gain > config.minimum_gain:
                        candidate_records.append((
                            _candidate_key(
                                gain,
                                landmark_gain,
                                travel_change,
                                waiting_change,
                                random_tie,
                            ),
                            node_id,
                            day_index,
                            position,
                            trial,
                            result,
                        ))
                if budget_exhausted:
                    break
            if budget_exhausted:
                break

        if not candidate_records:
            stop_reason = (
                "evaluation_budget_exhausted"
                if evaluations >= config.evaluation_budget
                else "no_feasible_positive_gain"
            )
            break

        candidate_records.sort(key=lambda item: item[0], reverse=True)
        _, node_id, day_index, position, current, current_eval = (
            candidate_records[0]
        )
        remaining.remove(node_id)
        insertion_count += 1
        evaluations_to_best = evaluations

        convergence_rows.append({
            "step": insertion_count,
            "full_evaluations": evaluations,
            "best_utility": current_eval.experience_utility,
            "best_landmark_utility": current_eval.landmark_utility,
            "best_travel_minutes": current_eval.travel_minutes,
            "selected_pois": len(current.selected_poi_ids()),
            "inserted_node_id": node_id,
            "inserted_day_index": day_index,
            "inserted_position": position,
        })

        if evaluations >= config.evaluation_budget:
            stop_reason = "evaluation_budget_exhausted"
            break

    runtime_ms = (perf_counter() - started) * 1000.0
    return GreedyRunResult(
        method_id=METHOD_ID,
        seed=seed,
        days=days,
        best_itinerary=current.copy(),
        best_evaluation=current_eval,
        full_evaluations=evaluations,
        evaluations_to_best=evaluations_to_best,
        insertion_count=insertion_count,
        runtime_ms=runtime_ms,
        stop_reason=stop_reason,
        convergence_rows=tuple(convergence_rows),
        decision_rows=tuple(decision_rows),
    )
