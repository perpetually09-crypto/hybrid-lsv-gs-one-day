from __future__ import annotations

from dataclasses import dataclass

from core.evaluator import EvaluationResult
from core.models import Itinerary


@dataclass(frozen=True, slots=True)
class SAConfig:
    evaluation_budget: int = 500
    initial_temperature: float = 1.0
    cooling_rate: float = 0.995
    minimum_temperature: float = 1e-4
    stagnation_limit: int = 150
    initialization_seeds_per_constructor: int = 1

    def __post_init__(self) -> None:
        if self.evaluation_budget <= 0:
            raise ValueError("evaluation_budget must be positive")
        if self.initial_temperature <= 0:
            raise ValueError("initial_temperature must be positive")
        if not 0.0 < self.cooling_rate < 1.0:
            raise ValueError("cooling_rate must be in (0, 1)")
        if self.minimum_temperature <= 0:
            raise ValueError("minimum_temperature must be positive")
        if self.stagnation_limit <= 0:
            raise ValueError("stagnation_limit must be positive")


@dataclass(frozen=True, slots=True)
class SARunResult:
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
    accepted_moves: int
    accepted_worse_moves: int
    improving_moves: int
    runtime_ms: float
    stop_reason: str
    convergence_rows: tuple[dict[str, object], ...]
    decision_rows: tuple[dict[str, object], ...]
