from __future__ import annotations

from dataclasses import dataclass

from core.evaluator import EvaluationResult
from core.models import Itinerary


@dataclass(frozen=True, slots=True)
class LSVGSConfig:
    evaluation_budget: int = 500
    population_size: int = 20
    elite_count: int = 2
    tournament_size: int = 3
    crossover_rate: float = 0.80
    mutation_rate: float = 0.15
    stagnation_limit: int = 150
    exploration_rate: float = 0.12
    one_day_local_refinement: bool = True
    local_refinement_samples: int = 4
    local_refinement_trigger: str = "MACRO_FEASIBLE"
    one_day_final_refinement_budget: int = 80
    final_refinement_samples_per_round: int = 8

    # Base operator probability for the one-day experiment.
    macro_rate_1d: float = 0.25

    def __post_init__(self) -> None:
        if self.evaluation_budget <= 0:
            raise ValueError("evaluation_budget must be positive")
        if self.population_size < 4:
            raise ValueError("population_size must be at least 4")
        if not 0 <= self.elite_count < self.population_size:
            raise ValueError("invalid elite_count")
        if self.tournament_size < 2:
            raise ValueError("tournament_size must be at least 2")
        if self.one_day_final_refinement_budget < 0:
            raise ValueError("one_day_final_refinement_budget cannot be negative")
        if self.final_refinement_samples_per_round <= 0:
            raise ValueError("final_refinement_samples_per_round must be positive")
        if self.local_refinement_samples <= 0:
            raise ValueError("local_refinement_samples must be positive")
        if self.local_refinement_trigger not in {"MACRO_FEASIBLE", "ALL_FEASIBLE"}:
            raise ValueError("invalid local_refinement_trigger")
        for name, value in (
            ("crossover_rate", self.crossover_rate),
            ("mutation_rate", self.mutation_rate),
            ("exploration_rate", self.exploration_rate),
            ("macro_rate_1d", self.macro_rate_1d),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class LSVGSRrunResult:
    method_id: str
    seed: int
    days: int
    initial_best_utility: float
    best_itinerary: Itinerary
    best_evaluation: EvaluationResult
    full_evaluations: int
    evaluations_to_best: int
    generations: int
    global_best_updates: int
    feasible_offspring_count: int
    infeasible_offspring_count: int
    macro_applied_count: int
    operator_usage: dict[str, int]
    operator_success: dict[str, int]
    initialization_runtime_ms: float
    search_runtime_ms: float
    total_runtime_ms: float
    stop_reason: str
    convergence_rows: tuple[dict[str, object], ...]
    decision_rows: tuple[dict[str, object], ...]
