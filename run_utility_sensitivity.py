"""Compare three itinerary solvers under prespecified utility scenarios."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from random import Random
import sys
from time import perf_counter
from unittest.mock import patch

from effort_monitor import Measurement, instrument, PROFILES
from scenarios import SCENARIOS, activate

METHODS = ("LSV_GS", "GA", "ITINERARY_ILS")
CALL_LIMITS = (16000, 16500)
SEARCH_CHECKPOINT = 400


def initialize_worker(source):
    global PROBLEM
    sys.path.insert(0, str(source))
    from config.settings import DATASET_FILENAME
    from data.loader import load_problem
    PROBLEM = load_problem(source / DATASET_FILENAME)


def read_snapshot(steps, limit):
    row = next((r for r in reversed(steps) if r["call"] <= limit), None)
    if row is None:
        return dict(utility=None, route=None)
    route = [(v["node_id"], v["duration"]) for v in row["route"]["visits"]]
    return dict(utility=row["utility"], route=route)


@contextmanager
def replay(paired_engines, base, population, n):
    from search.models import PopulationMember
    from search.population import Population

    def copy_population(problem, base_itinerary, utilities, size, rng):
        members = [PopulationMember(m.itinerary.copy(), m.evaluation, m.origin, m.age)
                   for m in population.members]
        return Population(members, size), n

    def copy_base(*args, **kwargs):
        return base.copy()

    with patch.multiple(paired_engines[0], construct_feasible=copy_base, create_initial_population=copy_population):
        with patch.multiple(paired_engines[1], construct_feasible=copy_base, create_initial_population=copy_population):
            yield


def checkpoint_block(profile, seeds):
    import constructors.realistic
    from core import evaluator
    from experience.base_utility import build_profile_utilities
    from baselines.genetic_algorithm import engine as genetic
    from proposed.lsv_gs import engine as hybrid
    from RUN_COMPLETE_VALIDATION import run_one
    from search.population import _INITIAL_POPULATION_CACHE
    from itinerary_ils import run_itinerary_ils, TOTAL_CAP

    utilities = build_profile_utilities(PROBLEM, profile)
    init_monitor = Measurement(evaluator.evaluate_itinerary)
    _INITIAL_POPULATION_CACHE.clear()
    with instrument(init_monitor):
        init_monitor.start = perf_counter()
        base = hybrid.construct_feasible(PROBLEM, utilities, profile, 1, seed=0)
        population, size = hybrid.create_initial_population(PROBLEM, base, utilities, 20, Random(0))
    _INITIAL_POPULATION_CACHE.clear()
    init_calls = len(init_monitor.times)
    results = []
    for seed in seeds:
        for method in METHODS:
            observer = Measurement(evaluator.evaluate_itinerary)
            if method == "ITINERARY_ILS":
                with instrument(observer):
                    observer.start = perf_counter()
                    result = run_itinerary_ils(PROBLEM, utilities, profile, seed)
                assert len(observer.times) == result.full_evaluations == TOTAL_CAP
                construction = 0  # ILS's own construction is included in observer calls.
                trace = observer.improvements
                after_search = None
            else:
                with replay((genetic, hybrid), base, population, size), instrument(observer):
                    observer.start = perf_counter()
                    result = run_one(PROBLEM, utilities, profile, 1, seed, method, 500, "FULL")
                assert len(observer.times) == result.full_evaluations
                assert not observer.phases["greedy_construction"] and not observer.phases["initial_population"]
                construction = init_calls
                trace = init_monitor.improvements + [dict(r,call=r["call"]+init_calls) for r in observer.improvements]
                # A replayed search improvement must beat every candidate from initialization.
                previous = -1.0
                merged = []
                for row in trace:
                    if row["utility"] > previous:
                        merged.append(row)
                        previous = row["utility"]
                trace = merged
                after_search = read_snapshot(trace, init_calls+SEARCH_CHECKPOINT)
            assert result.best_evaluation.feasible
            actual_total = construction + len(observer.times)
            snapshots = {str(limit): dict(read_snapshot(trace, limit), calls=min(limit, actual_total),
                                          ended_before_limit=actual_total < limit,
                                          still_initializing=(method != "ITINERARY_ILS" and limit <= init_calls))
                         for limit in CALL_LIMITS}
            assert all(r["route"] is not None for r in snapshots.values())
            results.append(dict(seed=seed, method=method, full_calls=actual_total,
                                paired_construction_calls=construction,
                                returned_utility=result.best_evaluation.experience_utility,
                                snapshots=snapshots, shared_initialization_400=after_search))
    return results


def job(spec):
    label, profile, seeds = spec
    with activate(SCENARIOS[label]):
        data = checkpoint_block(profile, seeds)
    return dict(scenario=label, profile=profile, runs=data)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path(__file__).parent/"locked_source")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seeds",type=int,choices=range(1,31),default=10)
    parser.add_argument("--workers",type=int,default=min(os.cpu_count() or 1,6))
    parser.add_argument("--reference-only",action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    source = args.source.resolve()
    initialize_worker(source)
    args.out.mkdir(parents=True,exist_ok=False)
    seeds = list(range(args.seeds))
    scenarios = {"REFERENCE":{}} if args.reference_only else SCENARIOS
    manifest = dict(
        scenarios=scenarios, profiles=PROFILES, methods=METHODS, seed_ids=seeds,
        dataset_sha256=hashlib.sha256(PROBLEM.dataset_path.read_bytes()).hexdigest(),
        primary_total_calls=CALL_LIMITS[0], total_call_limits=CALL_LIMITS,
        shared_initialization_search_calls=SEARCH_CHECKPOINT,
        initial_cache="cold rebuild once per profile/scenario, explicit replay charged in full to GA and Hybrid",
        objective="same scenario-specific evaluator and feasibility constraints for all methods",
        observation="best feasible candidate seen at each checkpoint, carry forward after stopping",
        elapsed_time_comparison=False,
    )
    (args.out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    jobs = [(name, p, seeds) for name in scenarios for p in PROFILES]
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize_worker,initargs=(source,)) as pool:
        with (args.out/"results.jsonl").open("w",encoding="utf-8") as file:
            for i, row in enumerate(pool.map(job,jobs),1):
                file.write(json.dumps(row,allow_nan=False)+"\n")
                file.flush()
                print(f"{i}/{len(jobs)} {row['scenario']} | {row['profile']}",flush=True)


if __name__ == "__main__":
    main()
