from __future__ import annotations

from dataclasses import dataclass
from random import Random

from core.evaluator import EvaluationResult, evaluate_itinerary
from core.models import Itinerary, TourismProblem
from experience.base_utility import UtilityRecord
from primitives import Delete, Relocate

from search.models import PopulationMember

_INITIAL_POPULATION_CACHE: dict[tuple, list[PopulationMember]] = {}


def evaluation_key(evaluation: EvaluationResult) -> tuple[float, float, float, float]:
    return (
        evaluation.experience_utility,
        evaluation.landmark_utility,
        -evaluation.travel_minutes,
        -evaluation.waiting_minutes,
    )


def better(a: EvaluationResult, b: EvaluationResult, tol: float = 1e-9) -> bool:
    if a.experience_utility > b.experience_utility + tol:
        return True
    if abs(a.experience_utility - b.experience_utility) <= tol:
        if a.landmark_utility > b.landmark_utility + tol:
            return True
        if abs(a.landmark_utility - b.landmark_utility) <= tol:
            if a.travel_minutes < b.travel_minutes - tol:
                return True
            if abs(a.travel_minutes - b.travel_minutes) <= tol:
                return a.waiting_minutes < b.waiting_minutes - tol
    return False


def jaccard_similarity(a: Itinerary, b: Itinerary) -> float:
    sa, sb = set(a.selected_poi_ids()), set(b.selected_poi_ids())
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


class Population:
    def __init__(self, members: list[PopulationMember], max_size: int) -> None:
        self.max_size = max_size
        self.members: list[PopulationMember] = []
        for member in members:
            self.add(member)
        if not self.members:
            raise ValueError("Population cannot be empty")

    def add(self, member: PopulationMember) -> bool:
        signature = member.itinerary.signature()
        for index, existing in enumerate(self.members):
            if existing.itinerary.signature() == signature:
                if better(member.evaluation, existing.evaluation):
                    self.members[index] = member
                    self._truncate()
                    return True
                return False
        self.members.append(member)
        self._truncate()
        return True

    def _truncate(self) -> None:
        self.members.sort(
            key=lambda member: evaluation_key(member.evaluation),
            reverse=True,
        )
        if len(self.members) > self.max_size:
            # Preserve quality while discouraging near-identical solutions.
            kept: list[PopulationMember] = []
            for member in self.members:
                if len(kept) >= self.max_size:
                    break
                if not kept or all(
                    jaccard_similarity(member.itinerary, other.itinerary) < 0.98
                    for other in kept
                ):
                    kept.append(member)
            if len(kept) < self.max_size:
                for member in self.members:
                    if member not in kept:
                        kept.append(member)
                        if len(kept) >= self.max_size:
                            break
            self.members = kept

    @property
    def best(self) -> PopulationMember:
        return max(
            self.members,
            key=lambda member: evaluation_key(member.evaluation),
        )

    def select_parent(self, rng: Random, elite_fraction: float) -> PopulationMember:
        ordered = sorted(
            self.members,
            key=lambda member: evaluation_key(member.evaluation),
            reverse=True,
        )
        elite_count = max(1, round(len(ordered) * elite_fraction))
        if rng.random() < 0.70:
            return rng.choice(ordered[:elite_count])
        return rng.choice(ordered)

    def diversity(self) -> float:
        if len(self.members) < 2:
            return 0.0
        distances = []
        for i in range(len(self.members)):
            for j in range(i + 1, len(self.members)):
                distances.append(
                    1.0
                    - jaccard_similarity(
                        self.members[i].itinerary,
                        self.members[j].itinerary,
                    )
                )
        return sum(distances) / len(distances)



def create_initial_population(
    problem: TourismProblem,
    base: Itinerary,
    utilities: dict[int, UtilityRecord],
    population_size: int,
    rng: Random,
) -> tuple[Population, int]:
    """Create or reuse a paired realistic initial population.

    The cache ensures controllers compared within the same Python process
    receive structurally identical initial populations. Every returned member
    is copied, so searches cannot mutate the cached source.
    """
    from constructors.realistic import (
        CONSTRUCTOR_IDS,
        RealisticConstructorConfig,
        construct_portfolio,
    )

    days = len(base.days)
    profile = base.profile
    utility_signature = tuple(
        sorted(
            (
                node_id,
                round(record.base_total, 10),
            )
            for node_id, record in utilities.items()
        )
    )
    cache_key = (
        str(problem.dataset_path),
        profile,
        days,
        population_size,
        utility_signature,
    )

    cached = _INITIAL_POPULATION_CACHE.get(cache_key)
    if cached is not None:
        copied = [
            PopulationMember(
                member.itinerary.copy(),
                member.evaluation,
                member.origin,
                member.age,
            )
            for member in cached
        ]
        return Population(copied, population_size), len(copied)

    seeds_per_constructor = max(
        1,
        (population_size + len(CONSTRUCTOR_IDS) - 1) // len(CONSTRUCTOR_IDS),
    )
    config = RealisticConstructorConfig(candidate_node_limit=12)
    records = construct_portfolio(
        problem,
        utilities,
        profile,
        days,
        seeds_per_constructor=seeds_per_constructor,
        config=config,
    )

    members: list[PopulationMember] = []
    for constructor_id, seed, itinerary, evaluation in records:
        if not evaluation.feasible:
            continue
        members.append(
            PopulationMember(
                itinerary.copy(),
                evaluation,
                f"{constructor_id}:seed={seed}",
            )
        )
        if len(members) >= population_size:
            break

    if not members:
        evaluated_base = base.copy()
        base_eval = evaluate_itinerary(problem, evaluated_base, utilities)
        members.append(
            PopulationMember(
                evaluated_base,
                base_eval,
                "fallback_greedy",
            )
        )

    _INITIAL_POPULATION_CACHE[cache_key] = [
        PopulationMember(
            member.itinerary.copy(),
            member.evaluation,
            member.origin,
            member.age,
        )
        for member in members
    ]
    returned = [
        PopulationMember(
            member.itinerary.copy(),
            member.evaluation,
            member.origin,
            member.age,
        )
        for member in members
    ]
    return Population(returned, population_size), len(returned)
