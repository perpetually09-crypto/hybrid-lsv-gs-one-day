"""Matched evaluator-call ablation for the locked one-day Hybrid LSV-GS."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter
from unittest.mock import patch

from effort_monitor import Measurement, instrument, PROFILES, utility_at

VARIANTS = ("FULL", "ADAPTIVE", "FIXED_INTENSITY", "UNIFORM_OPERATOR", "STRUCTURAL_OFF")
CHECKPOINTS = (100, 200, 300, 400, 420, 460, 500)


class WithoutOffspringRefinement:
    # Suppress only the offspring trigger. Keep one_day_local_refinement enabled
    # so the original final reserve and incumbent refinement remain available.
    local_refinement_trigger = "DISABLED_FOR_ABLATION"

    def __init__(self, config):
        self.config = config

    def __getattr__(self, name):
        return getattr(self.config, name)


@contextmanager
def variation(engine, variant, base, initial_population, initial_count, capture):
    original_policy = engine._horizon_policy
    original_apply = engine.apply_macro_operator
    from search.models import PopulationMember
    from search.population import Population

    def copy_population(problem, base_itinerary, utilities, size, rng):
        copied = [
            PopulationMember(member.itinerary.copy(), member.evaluation,
                             member.origin, member.age)
            for member in initial_population.members
        ]
        return Population(copied, size), initial_count

    def policy(days, stagnation, diversity, config):
        normal = original_policy(days, stagnation, diversity, config)
        if variant == "FIXED_INTENSITY":
            return replace(normal, macro_rate=0.25, max_strength=2, policy_name=variant)
        if variant == "STRUCTURAL_OFF":
            return replace(normal, macro_rate=0.0, policy_name=variant)
        return normal

    def uniform(allowed_operators, usage, reward, total_uses, exploration_rate, rng):
        return rng.choice(allowed_operators)

    def apply(operator, problem, receiver, donor, strength, rng):
        before = receiver.signature()
        result = original_apply(operator, problem, receiver, donor, strength, rng)
        capture[operator]["attempted"] += 1
        if result is None:
            capture[operator]["failed"] += 1
        elif result.itinerary.signature() == before:
            capture[operator]["identity"] += 1
        return result

    substitutions = {
        "construct_feasible": lambda *args, **kwargs: base.copy(),
        "create_initial_population": copy_population,
        "_horizon_policy": policy, "apply_macro_operator": apply,
    }
    if variant == "UNIFORM_OPERATOR":
        substitutions["_select_operator"] = uniform
    with patch.multiple(engine, **substitutions):
        yield


def initialize(engine, evaluator, problem, utilities, profile, seed, config):
    from search.population import _INITIAL_POPULATION_CACHE
    # Replay exactly the same initialized population within each matched block.
    # Count and charge every measured cold-construction call to every variant.
    _INITIAL_POPULATION_CACHE.clear()
    monitor = Measurement(evaluator.evaluate_itinerary)
    with instrument(monitor):
        monitor.start = perf_counter()
        base = engine.construct_feasible(problem, utilities, profile, 1, seed=seed)
        population, count = engine.create_initial_population(
            problem, base, utilities, config.population_size, Random(seed))
    return base, population, count, monitor


def measure(engine, evaluator, problem, utilities, profile, seed, config, variant, init):
    base, population, initial_count, construction = init
    applied = defaultdict(Counter)
    monitor = Measurement(evaluator.evaluate_itinerary)
    monitor.best = construction.best
    settings = config if variant == "FULL" else WithoutOffspringRefinement(config)
    with variation(engine, variant, base, population, initial_count, applied), instrument(monitor):
        monitor.start = perf_counter()
        result = engine.run_lsv_gs(problem, utilities, profile, 1, seed, settings)
    assert result.best_evaluation.feasible
    phases = monitor.phases
    assert phases.total() == len(monitor.times) == result.full_evaluations
    expected_main = config.evaluation_budget - config.one_day_final_refinement_budget
    assert phases["population_search"] + phases["offspring_refinement"] == expected_main
    assert variant == "FULL" or phases["offspring_refinement"] == 0
    assert variant != "STRUCTURAL_OFF" or not applied
    assert set(phases).issubset({"population_search", "offspring_refinement", "final_refinement"})

    for decision in result.decision_rows:
        operator = decision["operator"]
        if operator in applied:
            if decision["feasible"]:
                applied[operator]["feasible"] += 1
            if decision["accepted_to_generation"]:
                applied[operator]["accepted_to_generation"] += 1
    operators = []
    for operator in engine.MACRO_OPERATORS:
        counts = applied[operator]
        returned = result.operator_usage[operator]
        assert counts["attempted"] - counts["failed"] == returned
        assert returned >= counts["identity"]
        operators.append(dict(
            operator=operator, attempted=counts["attempted"], failed=counts["failed"],
            identity=counts["identity"], returned=returned, changed=returned - counts["identity"],
            feasible=counts["feasible"], accepted_to_generation=counts["accepted_to_generation"],
            accepted_parent_improvement=result.operator_success[operator],
        ))

    init_calls = len(construction.times)
    init_checkpoint = {"call": 0, "utility": construction.best}
    trace = [init_checkpoint, *monitor.improvements]
    assert monitor.best + 1e-9 >= result.best_evaluation.experience_utility
    checkpoints = [
        dict(search_calls=limit, total_call_limit=init_calls + limit,
             completed_total_calls=init_calls + min(limit, result.full_evaluations),
             ended_before_limit=result.full_evaluations < limit,
             utility=utility_at(trace, min(limit, result.full_evaluations)))
        for limit in CHECKPOINTS
    ]
    route = result.best_itinerary.days[0]
    return dict(
        profile=profile, seed=seed, variant=variant,
        initialization_calls=init_calls, initialization_phases=dict(construction.phases),
        initialization_best_evaluated=construction.best,
        initial_population_utility=result.initial_best_utility,
        search_calls=result.full_evaluations, search_phases=dict(phases),
        stop_reason=result.stop_reason, returned_utility=result.best_evaluation.experience_utility,
        returned_route=[(visit.node_id, visit.duration) for visit in route.visits],
        best_evaluated_utility=monitor.best, checkpoints=checkpoints,
        operators=operators, refinement_rounds={
            key: sum(r["local_refinement_applied"] and ((r["operator"] == "FINAL_LOCAL_REFINEMENT") == final)
                     for r in result.decision_rows)
            for key, final in (("offspring", False), ("final", True))
        }, decisions=result.decision_rows,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path(__file__).parent / "locked_source")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seeds",type=int,choices=range(1,31),default=30)
    args = parser.parse_args()
    source = args.source.resolve()
    sys.path.insert(0, str(source))
    from config.settings import DATASET_FILENAME
    import constructors.realistic
    from core import evaluator
    from data.loader import load_problem
    from experience.base_utility import build_profile_utilities
    from proposed.lsv_gs import engine
    from proposed.lsv_gs.models import LSVGSConfig

    config = LSVGSConfig()
    workbook = source / DATASET_FILENAME
    problem = load_problem(workbook)
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        profiles=PROFILES, seeds=list(range(args.seeds)), variants=VARIANTS,
        settings=asdict(config), checkpoints=CHECKPOINTS, primary_search_checkpoint=420,
        dataset_sha256=hashlib.sha256(workbook.read_bytes()).hexdigest(),
        initialization="Cold construction once per seed/profile, replayed identically and fully charged to each variant",
        observation="Best feasible candidate evaluated by cutoff, including feasible construction candidates",
        time_comparison=False,
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2),encoding="utf-8")
    with (args.out / "runs.jsonl").open("w",encoding="utf-8") as file:
        for profile_index, profile in enumerate(PROFILES):
            utilities = build_profile_utilities(problem, profile)
            for seed in range(args.seeds):
                init = initialize(engine, evaluator, problem, utilities, profile, seed, config)
                start = (profile_index + seed) % len(VARIANTS)
                order = VARIANTS[start:] + VARIANTS[:start]
                for variant in order:
                    row = measure(engine, evaluator, problem, utilities, profile, seed, config, variant, init)
                    file.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + "\n")
                    file.flush()
                print(f"{profile} seed {seed:02d}: {len(order)} variants", flush=True)


if __name__ == "__main__":
    main()
