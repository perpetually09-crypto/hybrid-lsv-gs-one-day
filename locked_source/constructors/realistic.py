from __future__ import annotations

from dataclasses import dataclass
from math import log
from random import Random
from typing import Literal

from config.settings import SCENARIO_BOUNDARIES
from core.evaluator import EvaluationResult, evaluate_itinerary
from core.models import DayPlan, Itinerary, TourismProblem, Visit
from experience.base_utility import UtilityRecord
from experience.model_m4 import recommended_duration

ConstructorID = Literal[
    "C1_UTILITY_EXPERIENCE",
    "C2_LANDMARK_ORIENTED",
    "C3_DIVERSITY_ORIENTED",
    "C4_SPATIALLY_COMPACT",
    "C5_RANDOMIZED_REALISTIC",
]

CONSTRUCTOR_IDS: tuple[ConstructorID, ...] = (
    "C1_UTILITY_EXPERIENCE",
    "C2_LANDMARK_ORIENTED",
    "C3_DIVERSITY_ORIENTED",
    "C4_SPATIALLY_COMPACT",
    "C5_RANDOMIZED_REALISTIC",
)


@dataclass(frozen=True, slots=True)
class RealisticConstructorConfig:
    min_pois_per_day: int = 7
    max_pois_per_day: int = 10
    end_safety_margin_minutes: float = 20.0
    minimum_visit_slack_minutes: float = 15.0
    meaningful_gain: float = 0.08
    restricted_candidate_list_size: int = 5
    candidate_node_limit: int = 30

    def __post_init__(self) -> None:
        if self.min_pois_per_day < 1:
            raise ValueError("min_pois_per_day must be positive")
        if self.max_pois_per_day < self.min_pois_per_day:
            raise ValueError("max_pois_per_day must be >= min_pois_per_day")
        if self.restricted_candidate_list_size < 1:
            raise ValueError("restricted_candidate_list_size must be positive")


@dataclass(frozen=True, slots=True)
class InsertionCandidate:
    node_id: int
    day_index: int
    position: int
    duration: int
    score: float
    marginal_experience_gain: float
    travel_change: float
    result: EvaluationResult
    itinerary: Itinerary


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


def _travel_delta(
    problem: TourismProblem,
    itinerary: Itinerary,
    day_index: int,
    position: int,
    node_id: int,
) -> float:
    day = itinerary.days[day_index]
    before = day.start_node if position == 0 else day.visits[position - 1].node_id
    after = day.end_node if position == len(day.visits) else day.visits[position].node_id
    return (
        problem.travel_time(before, node_id)
        + problem.travel_time(node_id, after)
        - problem.travel_time(before, after)
    )


def _category_entropy(problem: TourismProblem, itinerary: Itinerary) -> float:
    ids = itinerary.selected_poi_ids()
    if not ids:
        return 0.0
    counts: dict[str, int] = {}
    for node_id in ids:
        category = problem.nodes[node_id].category
        counts[category] = counts.get(category, 0) + 1
    total = len(ids)
    return -sum(
        (count / total) * log(count / total)
        for count in counts.values()
    )


def _day_target_score(
    itinerary: Itinerary,
    day_index: int,
    config: RealisticConstructorConfig,
) -> float:
    day = itinerary.days[day_index]
    count = len(day.visits)
    under_target = max(0, config.min_pois_per_day - count)
    return 0.15 * under_target + 0.001 * max(0.0, day.unused_minutes)


def _safety_factor(
    candidate: EvaluationResult,
    trial: Itinerary,
    day_index: int,
    config: RealisticConstructorConfig,
) -> float:
    day = trial.days[day_index]
    end_margin = max(0.0, day.unused_minutes)
    visit_slacks = [visit.slack for visit in day.visits]
    minimum_visit_slack = min(visit_slacks) if visit_slacks else 999.0

    if end_margin < config.end_safety_margin_minutes:
        return 0.0
    if minimum_visit_slack < config.minimum_visit_slack_minutes:
        return 0.0
    end_component = min(1.0, end_margin / 60.0)
    visit_component = min(1.0, minimum_visit_slack / 60.0)
    return 0.50 + 0.25 * end_component + 0.25 * visit_component


def _strategy_score(
    constructor_id: ConstructorID,
    problem: TourismProblem,
    parent: Itinerary,
    trial: Itinerary,
    current: EvaluationResult,
    result: EvaluationResult,
    node_id: int,
    day_index: int,
    travel_change: float,
    utilities: dict[int, UtilityRecord],
    config: RealisticConstructorConfig,
    rng: Random,
) -> float:
    gain = result.experience_utility - current.experience_utility
    duration = recommended_duration(problem.nodes[node_id])
    time_cost = max(1.0, duration + max(0.0, travel_change))
    base = gain / time_cost
    safety = _safety_factor(result, trial, day_index, config)
    if safety <= 0:
        return float("-inf")

    day_balance = _day_target_score(parent, day_index, config)
    landmark = 1.0 if problem.nodes[node_id].importance == "Landmark" else 0.0
    entropy_gain = _category_entropy(problem, trial) - _category_entropy(problem, parent)
    compactness = -max(0.0, travel_change) / 60.0

    if constructor_id == "C1_UTILITY_EXPERIENCE":
        score = 1.00 * base + 0.10 * day_balance
    elif constructor_id == "C2_LANDMARK_ORIENTED":
        score = 0.70 * base + 0.50 * landmark + 0.08 * day_balance
    elif constructor_id == "C3_DIVERSITY_ORIENTED":
        score = 0.55 * base + 0.65 * entropy_gain + 0.08 * day_balance
    elif constructor_id == "C4_SPATIALLY_COMPACT":
        score = 0.60 * base + 0.60 * compactness + 0.08 * day_balance
    elif constructor_id == "C5_RANDOMIZED_REALISTIC":
        score = 0.65 * base + 0.15 * entropy_gain + 0.10 * landmark
        score += rng.uniform(-0.03, 0.03)
    else:
        raise ValueError(f"Unknown constructor_id={constructor_id}")

    return score * safety


def construct_realistic(
    problem: TourismProblem,
    utilities: dict[int, UtilityRecord],
    profile: str,
    days: int,
    constructor_id: ConstructorID,
    seed: int = 42,
    config: RealisticConstructorConfig | None = None,
) -> Itinerary:
    config = config or RealisticConstructorConfig()
    rng = Random(seed)
    itinerary = empty_itinerary(profile, days)
    current = evaluate_itinerary(problem, itinerary, utilities)
    remaining = set(problem.attraction_ids)

    while remaining:
        if all(
            len(day.visits) >= config.max_pois_per_day
            for day in itinerary.days
        ):
            break

        candidates: list[InsertionCandidate] = []
        node_pool = sorted(
            remaining,
            key=lambda node_id: utilities[node_id].base_total,
            reverse=True,
        )[: config.candidate_node_limit]

        if constructor_id == "C5_RANDOMIZED_REALISTIC":
            rng.shuffle(node_pool)

        for node_id in node_pool:
            duration = recommended_duration(problem.nodes[node_id])
            for day_index, day in enumerate(itinerary.days):
                if len(day.visits) >= config.max_pois_per_day:
                    continue
                for position in range(len(day.visits) + 1):
                    travel_change = _travel_delta(
                        problem, itinerary, day_index, position, node_id
                    )
                    trial = itinerary.copy()
                    trial.days[day_index].visits.insert(
                        position, Visit(node_id, duration)
                    )
                    result = evaluate_itinerary(problem, trial, utilities)
                    if not result.feasible:
                        continue
                    gain = result.experience_utility - current.experience_utility
                    if gain < config.meaningful_gain:
                        continue
                    score = _strategy_score(
                        constructor_id,
                        problem,
                        itinerary,
                        trial,
                        current,
                        result,
                        node_id,
                        day_index,
                        travel_change,
                        utilities,
                        config,
                        rng,
                    )
                    if score == float("-inf"):
                        continue
                    candidates.append(
                        InsertionCandidate(
                            node_id,
                            day_index,
                            position,
                            duration,
                            score,
                            gain,
                            travel_change,
                            result,
                            trial,
                        )
                    )

        if not candidates:
            break

        candidates.sort(key=lambda item: item.score, reverse=True)
        if constructor_id == "C5_RANDOMIZED_REALISTIC":
            shortlist = candidates[
                : min(config.restricted_candidate_list_size, len(candidates))
            ]
            chosen = rng.choice(shortlist)
        else:
            chosen = candidates[0]

        itinerary = chosen.itinerary
        current = chosen.result
        remaining.remove(chosen.node_id)

    return itinerary


def construct_portfolio(
    problem: TourismProblem,
    utilities: dict[int, UtilityRecord],
    profile: str,
    days: int,
    seeds_per_constructor: int = 2,
    config: RealisticConstructorConfig | None = None,
) -> list[tuple[str, int, Itinerary, EvaluationResult]]:
    config = config or RealisticConstructorConfig()
    records: list[tuple[str, int, Itinerary, EvaluationResult]] = []
    seen: dict[tuple, tuple[str, int, Itinerary, EvaluationResult]] = {}

    for constructor_index, constructor_id in enumerate(CONSTRUCTOR_IDS):
        for local_seed in range(seeds_per_constructor):
            seed = 10_000 * constructor_index + local_seed
            itinerary = construct_realistic(
                problem,
                utilities,
                profile,
                days,
                constructor_id,
                seed,
                config,
            )
            result = evaluate_itinerary(problem, itinerary, utilities)
            record = (constructor_id, seed, itinerary, result)
            signature = itinerary.signature()
            existing = seen.get(signature)
            if existing is None or result.experience_utility > existing[3].experience_utility:
                seen[signature] = record

    records.extend(seen.values())
    records.sort(
        key=lambda record: (
            record[3].experience_utility,
            record[3].landmark_utility,
            -record[3].travel_minutes,
        ),
        reverse=True,
    )
    return records
