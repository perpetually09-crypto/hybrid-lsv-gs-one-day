from __future__ import annotations

from dataclasses import dataclass

from core.evaluator import EvaluationResult
from core.models import Itinerary


@dataclass(frozen=True, slots=True)
class VNSConfig:
    evaluation_budget: int = 500
    k_max: int = 6
    local_sample_size: int = 8
    stagnation_limit: int = 150
    initialization_seeds_per_constructor: int = 1

    def __post_init__(self) -> None:
        if self.evaluation_budget <= 0:
            raise ValueError("evaluation_budget must be positive")
        if self.k_max <= 0:
            raise ValueError("k_max must be positive")
        if self.local_sample_size <= 0:
            raise ValueError("local_sample_size must be positive")
        if self.stagnation_limit <= 0:
            raise ValueError("stagnation_limit must be positive")


@dataclass(frozen=True, slots=True)
class VNSRunResult:
    method_id: str
    seed: int
    days: int
    initial_itinerary: Itinerary
    initial_evaluation: EvaluationResult
    best_itinerary: Itinerary
    best_evaluation: EvaluationResult
    initialization_evaluations: int
    initialization_runtime_ms: float
    search_runtime_ms: float
    full_evaluations: int
    evaluations_to_best: int
    iterations: int
    shaking_evaluations: int
    local_search_evaluations: int
    accepted_improvements: int
    neighborhood_resets: int
    runtime_ms: float
    stop_reason: str
    convergence_rows: tuple[dict[str, object], ...]
    decision_rows: tuple[dict[str, object], ...]
