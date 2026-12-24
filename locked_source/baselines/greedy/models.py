from __future__ import annotations

from dataclasses import dataclass

from core.evaluator import EvaluationResult
from core.models import Itinerary


@dataclass(frozen=True, slots=True)
class GreedyConfig:
    evaluation_budget: int = 500
    candidate_node_limit: int = 30
    minimum_gain: float = 1e-9
    randomized_tie_breaking: bool = True

    def __post_init__(self) -> None:
        if self.evaluation_budget <= 0:
            raise ValueError("evaluation_budget must be positive")
        if self.candidate_node_limit <= 0:
            raise ValueError("candidate_node_limit must be positive")


@dataclass(frozen=True, slots=True)
class GreedyRunResult:
    method_id: str
    seed: int
    days: int
    best_itinerary: Itinerary
    best_evaluation: EvaluationResult
    full_evaluations: int
    evaluations_to_best: int
    insertion_count: int
    runtime_ms: float
    stop_reason: str
    convergence_rows: tuple[dict[str, object], ...]
    decision_rows: tuple[dict[str, object], ...]
