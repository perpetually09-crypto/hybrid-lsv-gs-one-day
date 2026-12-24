from __future__ import annotations
from dataclasses import dataclass
from core.evaluator import EvaluationResult
from core.models import Itinerary

@dataclass(frozen=True, slots=True)
class GAConfig:
    evaluation_budget: int = 500
    population_size: int = 20
    elite_count: int = 2
    tournament_size: int = 3
    crossover_rate: float = 0.80
    mutation_rate: float = 0.15
    stagnation_limit: int = 150

    def __post_init__(self) -> None:
        if self.evaluation_budget <= 0:
            raise ValueError("evaluation_budget must be positive")
        if self.population_size < 2:
            raise ValueError("population_size must be at least 2")
        if not 0 <= self.elite_count < self.population_size:
            raise ValueError("elite_count must be in [0, population_size)")
        if self.tournament_size < 2:
            raise ValueError("tournament_size must be at least 2")
        if not 0.0 <= self.crossover_rate <= 1.0:
            raise ValueError("crossover_rate must be in [0,1]")
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("mutation_rate must be in [0,1]")
        if self.stagnation_limit <= 0:
            raise ValueError("stagnation_limit must be positive")

@dataclass(frozen=True, slots=True)
class GARunResult:
    method_id: str
    seed: int
    days: int
    initial_best_utility: float
    best_itinerary: Itinerary
    best_evaluation: EvaluationResult
    initialization_evaluations: int
    initialization_runtime_ms: float
    search_runtime_ms: float
    full_evaluations: int
    evaluations_to_best: int
    generations: int
    crossover_count: int
    mutation_count: int
    feasible_offspring_count: int
    infeasible_offspring_count: int
    global_best_updates: int
    runtime_ms: float
    stop_reason: str
    convergence_rows: tuple[dict[str, object], ...]
    decision_rows: tuple[dict[str, object], ...]
    population_rows: tuple[dict[str, object], ...]
