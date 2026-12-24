from __future__ import annotations
from random import Random
from time import perf_counter

from constructors.greedy import construct_feasible
from core.evaluator import EvaluationResult, evaluate_itinerary
from core.models import Itinerary, TourismProblem
from experience.base_utility import UtilityRecord
from search.models import PopulationMember
from search.population import (
    Population,
    better,
    create_initial_population,
    evaluation_key,
    jaccard_similarity,
)
from baselines.genetic_algorithm.models import GAConfig, GARunResult
from baselines.genetic_algorithm.operators import (
    mutate_itinerary,
    route_aware_order_crossover,
)

METHOD_ID = "GENETIC_ALGORITHM"

def _tournament(
    members: list[PopulationMember],
    rng: Random,
    tournament_size: int,
) -> PopulationMember:
    sample = rng.sample(
        members,
        min(tournament_size, len(members)),
    )
    return max(sample, key=lambda member: evaluation_key(member.evaluation))

def _diversity(members: list[PopulationMember]) -> float:
    if len(members) < 2:
        return 0.0
    distances = []
    for i in range(len(members)):
        for j in range(i + 1, len(members)):
            distances.append(
                1.0 - jaccard_similarity(
                    members[i].itinerary,
                    members[j].itinerary,
                )
            )
    return sum(distances) / len(distances)

def run_genetic_algorithm(
    problem: TourismProblem,
    utilities: dict[int, UtilityRecord],
    profile: str,
    days: int,
    seed: int,
    config: GAConfig | None = None,
) -> GARunResult:
    config = config or GAConfig()
    rng = Random(seed)
    total_started = perf_counter()
    initialization_started = perf_counter()

    base = construct_feasible(problem, utilities, profile, days, seed=seed)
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

    evaluations = 0
    best_member = max(
        population,
        key=lambda member: evaluation_key(member.evaluation),
    )
    initial_best_utility = best_member.evaluation.experience_utility
    evaluations_to_best = 0
    generations = 0
    crossover_count = 0
    mutation_count = 0
    feasible_offspring_count = 0
    infeasible_offspring_count = 0
    global_best_updates = 0
    generations_since_improvement = 0
    stop_reason = "evaluation_budget_exhausted"

    convergence_rows = [{
        "generation": 0,
        "full_evaluations": evaluations,
        "best_utility": best_member.evaluation.experience_utility,
        "mean_utility": sum(m.evaluation.experience_utility for m in population) / len(population),
        "population_size": len(population),
        "population_diversity": _diversity(population),
    }]
    decision_rows: list[dict[str, object]] = []
    population_rows: list[dict[str, object]] = []

    while evaluations < config.evaluation_budget:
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
            for member in ordered[:config.elite_count]
        ]

        offspring_index = 0
        while (
            len(next_generation) < config.population_size
            and evaluations < config.evaluation_budget
        ):
            parent_a = _tournament(
                population, rng, config.tournament_size
            )
            parent_b = _tournament(
                population, rng, config.tournament_size
            )
            used_crossover = rng.random() < config.crossover_rate
            if used_crossover:
                child = route_aware_order_crossover(
                    parent_a.itinerary,
                    parent_b.itinerary,
                    rng,
                )
                crossover_count += 1
            else:
                child = parent_a.itinerary.copy()

            used_mutation = rng.random() < config.mutation_rate
            mutation_name = "NONE"
            mutation_description = ""
            if used_mutation:
                child, mutation_name, mutation_description = mutate_itinerary(
                    problem,
                    child,
                    rng,
                )
                mutation_count += 1

            child_eval = evaluate_itinerary(problem, child, utilities)
            evaluations += 1
            offspring_index += 1
            if child_eval.feasible:
                feasible_offspring_count += 1
                next_generation.append(
                    PopulationMember(
                        child.copy(),
                        child_eval,
                        "offspring",
                    )
                )
            else:
                infeasible_offspring_count += 1

            decision_rows.append({
                "generation": generations,
                "offspring_index": offspring_index,
                "full_evaluations": evaluations,
                "parent_a_utility": parent_a.evaluation.experience_utility,
                "parent_b_utility": parent_b.evaluation.experience_utility,
                "crossover_used": used_crossover,
                "mutation_used": used_mutation,
                "mutation_neighborhood": mutation_name,
                "mutation_description": mutation_description,
                "offspring_feasible": child_eval.feasible,
                "offspring_utility": child_eval.experience_utility,
            })

        if len(next_generation) < config.population_size:
            for member in ordered:
                if len(next_generation) >= config.population_size:
                    break
                if all(
                    existing.itinerary.signature()
                    != member.itinerary.signature()
                    for existing in next_generation
                ):
                    next_generation.append(
                        PopulationMember(
                            member.itinerary.copy(),
                            member.evaluation,
                            "survivor",
                        )
                    )

        survivor_population = Population(
            next_generation,
            config.population_size,
        )
        population = survivor_population.members
        generation_best = max(
            population,
            key=lambda member: evaluation_key(member.evaluation),
        )
        if better(generation_best.evaluation, best_member.evaluation):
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

        convergence_rows.append({
            "generation": generations,
            "full_evaluations": evaluations,
            "best_utility": best_member.evaluation.experience_utility,
            "mean_utility": sum(m.evaluation.experience_utility for m in population) / len(population),
            "population_size": len(population),
            "population_diversity": _diversity(population),
            "generations_since_improvement": generations_since_improvement,
        })
        for rank, member in enumerate(
            sorted(
                population,
                key=lambda item: evaluation_key(item.evaluation),
                reverse=True,
            ),
            start=1,
        ):
            population_rows.append({
                "generation": generations,
                "rank": rank,
                "full_evaluations": evaluations,
                "utility": member.evaluation.experience_utility,
                "landmark_utility": member.evaluation.landmark_utility,
                "travel_minutes": member.evaluation.travel_minutes,
                "selected_pois": len(member.itinerary.selected_poi_ids()),
                "origin": member.origin,
            })

    search_runtime_ms = (perf_counter() - search_started) * 1000.0
    runtime_ms = (perf_counter() - total_started) * 1000.0
    return GARunResult(
        method_id=METHOD_ID,
        seed=seed,
        days=days,
        initial_best_utility=initial_best_utility,
        best_itinerary=best_member.itinerary.copy(),
        best_evaluation=best_member.evaluation,
        initialization_evaluations=initial_evaluations,
        initialization_runtime_ms=initialization_runtime_ms,
        search_runtime_ms=search_runtime_ms,
        full_evaluations=evaluations,
        evaluations_to_best=evaluations_to_best,
        generations=generations,
        crossover_count=crossover_count,
        mutation_count=mutation_count,
        feasible_offspring_count=feasible_offspring_count,
        infeasible_offspring_count=infeasible_offspring_count,
        global_best_updates=global_best_updates,
        runtime_ms=runtime_ms,
        stop_reason=stop_reason,
        convergence_rows=tuple(convergence_rows),
        decision_rows=tuple(decision_rows),
        population_rows=tuple(population_rows),
    )
