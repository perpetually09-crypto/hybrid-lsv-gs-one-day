from __future__ import annotations

from dataclasses import dataclass
from math import log, sqrt
from random import Random
from time import perf_counter

from baselines.genetic_algorithm.operators import (
    mutate_itinerary,
    route_aware_order_crossover,
)
from baselines.vns.neighborhoods import generate_move
from constructors.greedy import construct_feasible
from core.evaluator import evaluate_itinerary
from core.models import TourismProblem
from experience.base_utility import UtilityRecord
from search.models import PopulationMember
from search.population import (
    Population,
    better,
    create_initial_population,
    evaluation_key,
    jaccard_similarity,
)

from proposed.lsv_gs.models import LSVGSConfig, LSVGSRrunResult
from proposed.lsv_gs.operators import (
    MACRO_OPERATORS,
    apply_macro_operator,
)


METHOD_ID = "LSV_GS_V5_4"


@dataclass(frozen=True, slots=True)
class HorizonPolicy:
    macro_rate: float
    max_strength: int
    allowed_operators: tuple[str, ...]
    policy_name: str


def _tournament(
    members: list[PopulationMember],
    rng: Random,
    tournament_size: int,
) -> PopulationMember:
    sample = rng.sample(
        members,
        min(tournament_size, len(members)),
    )
    return max(
        sample,
        key=lambda member: evaluation_key(member.evaluation),
    )


def _diversity(members: list[PopulationMember]) -> float:
    if len(members) < 2:
        return 0.0
    distances = []
    for i in range(len(members)):
        for j in range(i + 1, len(members)):
            distances.append(
                1.0
                - jaccard_similarity(
                    members[i].itinerary,
                    members[j].itinerary,
                )
            )
    return sum(distances) / len(distances)


def _horizon_policy(
    days: int,
    stagnation: int,
    diversity: float,
    config: LSVGSConfig,
) -> HorizonPolicy:
    """Select the structural-search settings for a one-day itinerary."""
    if days != 1:
        raise ValueError("This experiment uses one-day itineraries.")
    rate = config.macro_rate_1d
    strength = 2
    if stagnation >= 5 or diversity < 0.25:
        rate = min(0.45, rate + 0.12)
        strength = 3
    return HorizonPolicy(rate, strength, tuple(MACRO_OPERATORS), "H1_AGGRESSIVE")



def _select_operator(
    allowed_operators: tuple[str, ...],
    usage: dict[str, int],
    reward: dict[str, float],
    total_uses: int,
    exploration_rate: float,
    rng: Random,
) -> str:
    if not allowed_operators:
        raise ValueError("allowed_operators cannot be empty")
    if rng.random() < exploration_rate:
        return rng.choice(list(allowed_operators))

    untried = [
        operator
        for operator in allowed_operators
        if usage[operator] == 0
    ]
    if untried:
        return rng.choice(untried)

    def score(operator: str) -> float:
        mean_reward = reward[operator] / usage[operator]
        confidence = sqrt(
            2.0 * log(max(2, total_uses))
            / usage[operator]
        )
        return mean_reward + 0.15 * confidence

    return max(allowed_operators, key=score)



ONE_DAY_REFINEMENT_NEIGHBORHOODS: tuple[str, ...] = (
    "RELOCATE",
    "SWAP",
    "REPLACE",
    "INSERT",
)


def _short_local_refinement(
    problem: TourismProblem,
    utilities: dict[int, UtilityRecord],
    start,
    start_eval,
    rng: Random,
    sample_size: int,
    remaining_budget: int,
):
    """Apply a small first-improvement VNS-style refinement.

    The refinement consumes the same full-evaluation budget as the main
    search. It is deliberately limited to one-day itineraries and returns
    immediately after the first feasible improvement.
    """
    evaluations = 0
    attempted: list[str] = []
    current = start
    current_eval = start_eval
    best_description = ""

    if remaining_budget <= 0:
        return (
            current,
            current_eval,
            evaluations,
            False,
            attempted,
            best_description,
        )

    for index in range(min(sample_size, remaining_budget)):
        neighborhood = ONE_DAY_REFINEMENT_NEIGHBORHOODS[
            index % len(ONE_DAY_REFINEMENT_NEIGHBORHOODS)
        ]
        attempted.append(neighborhood)
        move = generate_move(
            problem,
            current,
            neighborhood,
            rng,
        )
        if move is None:
            continue
        candidate_eval = evaluate_itinerary(
            problem,
            move.itinerary,
            utilities,
        )
        evaluations += 1
        if (
            candidate_eval.feasible
            and better(candidate_eval, current_eval)
        ):
            return (
                move.itinerary,
                candidate_eval,
                evaluations,
                True,
                attempted,
                move.description,
            )

    return (
        current,
        current_eval,
        evaluations,
        False,
        attempted,
        best_description,
    )

def _survivor_score(
    member: PopulationMember,
    current: list[PopulationMember],
) -> tuple[float, float, float]:
    novelty = (
        min(
            1.0 - jaccard_similarity(
                member.itinerary,
                other.itinerary,
            )
            for other in current
        )
        if current else 1.0
    )
    return (
        member.evaluation.experience_utility,
        novelty,
        -member.evaluation.travel_minutes,
    )


def run_lsv_gs(
    problem: TourismProblem,
    utilities: dict[int, UtilityRecord],
    profile: str,
    days: int,
    seed: int,
    config: LSVGSConfig | None = None,
) -> LSVGSRrunResult:
    config = config or LSVGSConfig()
    if days != 1:
        raise ValueError("This experiment uses one-day itineraries.")

    requested_final_reserve = (
        config.one_day_final_refinement_budget
        if config.one_day_local_refinement
        else 0
    )
    # Preserve at least 20 objective evaluations for population search when
    # small budgets are used in unit tests or smoke runs.
    final_refinement_reserve = min(
        requested_final_reserve,
        max(0, config.evaluation_budget - 20),
    )
    main_search_budget = config.evaluation_budget - final_refinement_reserve
    rng = Random(seed)
    total_started = perf_counter()
    initialization_started = perf_counter()

    base = construct_feasible(
        problem,
        utilities,
        profile,
        days,
        seed=seed,
    )
    initial_population, initial_evaluations = create_initial_population(
        problem,
        base,
        utilities,
        config.population_size,
        rng,
    )
    population = list(initial_population.members)
    initialization_runtime_ms = (
        perf_counter() - initialization_started
    ) * 1000.0
    search_started = perf_counter()

    best_member = max(
        population,
        key=lambda member: evaluation_key(member.evaluation),
    )
    initial_best_utility = best_member.evaluation.experience_utility
    evaluations = 0
    evaluations_to_best = 0
    generations = 0
    global_best_updates = 0
    feasible_offspring_count = 0
    infeasible_offspring_count = 0
    macro_applied_count = 0
    local_refinement_calls = 0
    local_refinement_evaluations = 0
    local_refinement_improvements = 0
    generations_since_improvement = 0
    stop_reason = "evaluation_budget_exhausted"

    usage = {operator: 0 for operator in MACRO_OPERATORS}
    success = {operator: 0 for operator in MACRO_OPERATORS}
    reward = {operator: 0.0 for operator in MACRO_OPERATORS}

    initial_policy = _horizon_policy(
        days,
        0,
        _diversity(population),
        config,
    )
    convergence_rows: list[dict[str, object]] = [{
        "generation": 0,
        "full_evaluations": 0,
        "best_utility": best_member.evaluation.experience_utility,
        "mean_utility": sum(
            member.evaluation.experience_utility
            for member in population
        ) / len(population),
        "population_diversity": _diversity(population),
        "macro_rate": initial_policy.macro_rate,
        "structural_strength": initial_policy.max_strength,
        "horizon_policy": initial_policy.policy_name,
    }]
    decision_rows: list[dict[str, object]] = []

    while evaluations < main_search_budget:
        if generations_since_improvement >= config.stagnation_limit:
            stop_reason = "stagnation_limit"
            break

        generations += 1
        ordered = sorted(
            population,
            key=lambda member: evaluation_key(member.evaluation),
            reverse=True,
        )
        next_generation = [
            PopulationMember(
                member.itinerary.copy(),
                member.evaluation,
                "elite",
            )
            for member in ordered[: config.elite_count]
        ]

        diversity = _diversity(population)
        policy = _horizon_policy(
            days,
            generations_since_improvement,
            diversity,
            config,
        )

        while (
            len(next_generation) < config.population_size
            and evaluations < main_search_budget
        ):
            parent_a = _tournament(
                population,
                rng,
                config.tournament_size,
            )
            parent_b = _tournament(
                population,
                rng,
                config.tournament_size,
            )

            if rng.random() < config.crossover_rate:
                child = route_aware_order_crossover(
                    parent_a.itinerary,
                    parent_b.itinerary,
                    rng,
                )
            else:
                child = parent_a.itinerary.copy()

            mutation_name = "NONE"
            description = ""
            if rng.random() < config.mutation_rate:
                child, mutation_name, mutation_description = (
                    mutate_itinerary(problem, child, rng)
                )
                description = mutation_description

            operator = "NONE"
            if rng.random() < policy.macro_rate:
                operator = _select_operator(
                    policy.allowed_operators,
                    usage,
                    reward,
                    sum(usage.values()) + 1,
                    config.exploration_rate,
                    rng,
                )
                macro = apply_macro_operator(
                    operator,
                    problem,
                    child,
                    parent_b.itinerary,
                    policy.max_strength,
                    rng,
                )
                if macro is not None:
                    child = macro.itinerary
                    description = macro.description
                    macro_applied_count += 1
                    usage[operator] += 1
                else:
                    operator = "NONE"

            child_eval = evaluate_itinerary(
                problem,
                child,
                utilities,
            )
            evaluations += 1

            refinement_applied = False
            refinement_improved = False
            refinement_evaluations = 0
            refinement_neighborhoods: list[str] = []
            refinement_description = ""

            refinement_triggered = (
                config.one_day_local_refinement
                and child_eval.feasible
                and (
                    config.local_refinement_trigger == "ALL_FEASIBLE"
                    or (
                        config.local_refinement_trigger == "MACRO_FEASIBLE"
                        and operator != "NONE"
                    )
                )
                and evaluations < main_search_budget
            )
            if refinement_triggered:
                refinement_applied = True
                local_refinement_calls += 1
                (
                    child,
                    child_eval,
                    refinement_evaluations,
                    refinement_improved,
                    refinement_neighborhoods,
                    refinement_description,
                ) = _short_local_refinement(
                    problem,
                    utilities,
                    child,
                    child_eval,
                    rng,
                    config.local_refinement_samples,
                    main_search_budget - evaluations,
                )
                evaluations += refinement_evaluations
                local_refinement_evaluations += refinement_evaluations
                if refinement_improved:
                    local_refinement_improvements += 1

            parent_best = max(
                parent_a.evaluation.experience_utility,
                parent_b.evaluation.experience_utility,
            )
            immediate_gain = (
                child_eval.experience_utility - parent_best
            )

            accepted = False
            if child_eval.feasible:
                feasible_offspring_count += 1
                member = PopulationMember(
                    child.copy(),
                    child_eval,
                    (
                        f"macro:{operator}"
                        if operator != "NONE"
                        else "offspring"
                    ),
                )
                if all(
                    existing.itinerary.signature()
                    != member.itinerary.signature()
                    for existing in next_generation
                ):
                    next_generation.append(member)
                    accepted = True
            else:
                infeasible_offspring_count += 1

            if operator != "NONE":
                reward[operator] += max(-2.0, immediate_gain)
                if accepted and immediate_gain > 1e-12:
                    success[operator] += 1

            decision_rows.append({
                "generation": generations,
                "full_evaluations": evaluations,
                "days": days,
                "horizon_policy": policy.policy_name,
                "operator": operator,
                "mutation_operator": mutation_name,
                "adaptive_macro_rate": policy.macro_rate,
                "structural_strength": policy.max_strength,
                "allowed_operators": "|".join(
                    policy.allowed_operators
                ),
                "population_diversity": diversity,
                "stagnation": generations_since_improvement,
                "parent_best_utility": parent_best,
                "offspring_utility": (
                    child_eval.experience_utility
                ),
                "immediate_gain": immediate_gain,
                "feasible": child_eval.feasible,
                "accepted_to_generation": accepted,
                "local_refinement_applied": refinement_applied,
                "local_refinement_evaluations": refinement_evaluations,
                "local_refinement_improved": refinement_improved,
                "local_refinement_neighborhoods": "|".join(refinement_neighborhoods),
                "local_refinement_description": refinement_description,
                "description": description,
            })

        candidate_pool = next_generation + [
            PopulationMember(
                member.itinerary.copy(),
                member.evaluation,
                "survivor_candidate",
            )
            for member in ordered
        ]
        selected: list[PopulationMember] = []
        while (
            candidate_pool
            and len(selected) < config.population_size
        ):
            best_index = max(
                range(len(candidate_pool)),
                key=lambda index: _survivor_score(
                    candidate_pool[index],
                    selected,
                ),
            )
            selected.append(candidate_pool.pop(best_index))

        population = Population(
            selected,
            config.population_size,
        ).members

        generation_best = max(
            population,
            key=lambda member: evaluation_key(member.evaluation),
        )
        if better(
            generation_best.evaluation,
            best_member.evaluation,
        ):
            best_member = PopulationMember(
                generation_best.itinerary.copy(),
                generation_best.evaluation,
                "global_best",
            )
            evaluations_to_best = evaluations
            global_best_updates += 1
            generations_since_improvement = 0
        else:
            generations_since_improvement += 1

        next_policy = _horizon_policy(
            days,
            generations_since_improvement,
            _diversity(population),
            config,
        )
        convergence_rows.append({
            "generation": generations,
            "full_evaluations": evaluations,
            "best_utility": best_member.evaluation.experience_utility,
            "mean_utility": sum(
                member.evaluation.experience_utility
                for member in population
            ) / len(population),
            "population_diversity": _diversity(population),
            "macro_rate": next_policy.macro_rate,
            "structural_strength": next_policy.max_strength,
            "horizon_policy": next_policy.policy_name,
            "generations_since_improvement": (
                generations_since_improvement
            ),
            "local_refinement_calls": local_refinement_calls,
            "local_refinement_evaluations": local_refinement_evaluations,
            "local_refinement_improvements": local_refinement_improvements,
        })

    # Variance-control stage for the one-day main experiment.
    # The reserve is part of the same 500-evaluation budget.
    final_refinement_calls = 0
    final_refinement_improvements = 0
    if final_refinement_reserve > 0:
        no_improvement_rounds = 0
        while (
            evaluations < config.evaluation_budget
            and no_improvement_rounds < 4
        ):
            remaining = config.evaluation_budget - evaluations
            (
                refined_itinerary,
                refined_evaluation,
                used,
                improved,
                attempted,
                refinement_description,
            ) = _short_local_refinement(
                problem,
                utilities,
                best_member.itinerary,
                best_member.evaluation,
                rng,
                min(
                    config.final_refinement_samples_per_round,
                    remaining,
                ),
                remaining,
            )
            final_refinement_calls += 1
            evaluations += used

            decision_rows.append({
                "generation": generations,
                "full_evaluations": evaluations,
                "days": days,
                "horizon_policy": "H1_FINAL_VARIANCE_CONTROL",
                "operator": "FINAL_LOCAL_REFINEMENT",
                "mutation_operator": "NONE",
                "adaptive_macro_rate": 0.0,
                "structural_strength": 0,
                "allowed_operators": "|".join(
                    ONE_DAY_REFINEMENT_NEIGHBORHOODS
                ),
                "population_diversity": _diversity(population),
                "stagnation": generations_since_improvement,
                "parent_best_utility": (
                    best_member.evaluation.experience_utility
                ),
                "offspring_utility": (
                    refined_evaluation.experience_utility
                ),
                "immediate_gain": (
                    refined_evaluation.experience_utility
                    - best_member.evaluation.experience_utility
                ),
                "feasible": refined_evaluation.feasible,
                "accepted_to_generation": improved,
                "local_refinement_applied": True,
                "local_refinement_evaluations": used,
                "local_refinement_improved": improved,
                "local_refinement_neighborhoods": "|".join(attempted),
                "local_refinement_description": refinement_description,
                "description": "Final incumbent variance-control refinement",
            })

            if improved:
                best_member = PopulationMember(
                    refined_itinerary.copy(),
                    refined_evaluation,
                    "final_refined_best",
                )
                evaluations_to_best = evaluations
                global_best_updates += 1
                final_refinement_improvements += 1
                no_improvement_rounds = 0
            else:
                no_improvement_rounds += 1

            if used == 0:
                break

        convergence_rows.append({
            "generation": generations + 1,
            "full_evaluations": evaluations,
            "best_utility": best_member.evaluation.experience_utility,
            "mean_utility": sum(
                member.evaluation.experience_utility
                for member in population
            ) / len(population),
            "population_diversity": _diversity(population),
            "macro_rate": 0.0,
            "structural_strength": 0,
            "horizon_policy": "H1_FINAL_VARIANCE_CONTROL",
            "generations_since_improvement": (
                generations_since_improvement
            ),
            "local_refinement_calls": local_refinement_calls,
            "local_refinement_evaluations": (
                local_refinement_evaluations
            ),
            "local_refinement_improvements": (
                local_refinement_improvements
            ),
            "final_refinement_calls": final_refinement_calls,
            "final_refinement_improvements": (
                final_refinement_improvements
            ),
        })

    search_runtime_ms = (
        perf_counter() - search_started
    ) * 1000.0
    total_runtime_ms = (
        perf_counter() - total_started
    ) * 1000.0

    return LSVGSRrunResult(
        method_id=METHOD_ID,
        seed=seed,
        days=days,
        initial_best_utility=initial_best_utility,
        best_itinerary=best_member.itinerary.copy(),
        best_evaluation=best_member.evaluation,
        full_evaluations=evaluations,
        evaluations_to_best=evaluations_to_best,
        generations=generations,
        global_best_updates=global_best_updates,
        feasible_offspring_count=feasible_offspring_count,
        infeasible_offspring_count=infeasible_offspring_count,
        macro_applied_count=macro_applied_count,
        operator_usage=dict(usage),
        operator_success=dict(success),
        initialization_runtime_ms=initialization_runtime_ms,
        search_runtime_ms=search_runtime_ms,
        total_runtime_ms=total_runtime_ms,
        stop_reason=stop_reason,
        convergence_rows=tuple(convergence_rows),
        decision_rows=tuple(decision_rows),
    )
