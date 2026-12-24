from __future__ import annotations

from dataclasses import dataclass, field

from core.evaluator import EvaluationResult
from core.models import Itinerary


@dataclass(frozen=True, slots=True)
class SearchConfig:
    population_size: int = 12
    elite_fraction: float = 0.20
    evaluation_budget: int = 200
    candidate_budget: int = 30
    top_m: int = 8
    exploration_acceptance_probability: float = 0.05
    stagnation_limit: int = 80

    def __post_init__(self) -> None:
        if self.population_size < 2:
            raise ValueError("population_size must be at least 2")
        if not 0 < self.elite_fraction < 1:
            raise ValueError("elite_fraction must be in (0, 1)")
        if self.evaluation_budget <= 0:
            raise ValueError("evaluation_budget must be positive")
        if self.candidate_budget <= 0 or self.top_m <= 0:
            raise ValueError("candidate_budget and top_m must be positive")


@dataclass(slots=True)
class PopulationMember:
    itinerary: Itinerary
    evaluation: EvaluationResult
    origin: str
    age: int = 0


@dataclass(slots=True)
class SearchContext:
    controller_id: str
    seed: int
    full_evaluations: int = 0
    iterations: int = 0
    iterations_since_improvement: int = 0
    accepted_count: int = 0
    improving_accept_count: int = 0
    global_best_updates: int = 0


@dataclass(frozen=True, slots=True)
class SearchRunResult:
    controller_id: str
    seed: int
    days: int
    best_itinerary: Itinerary
    best_evaluation: EvaluationResult
    initial_best_utility: float
    initialization_evaluations: int
    initialization_runtime_ms: float
    search_runtime_ms: float
    final_best_utility: float
    evaluations_to_best: int
    iterations: int
    full_evaluations: int
    accepted_count: int
    improving_accept_count: int
    global_best_updates: int
    runtime_ms: float
    convergence_rows: tuple[dict[str, object], ...]
    decision_rows: tuple[dict[str, object], ...]
    population_rows: tuple[dict[str, object], ...]
