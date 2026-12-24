"""Nested stratified size check and exact six-POI quality benchmarks."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations, product
import hashlib
import json
import os
from pathlib import Path
from random import Random
import sys

PROFILES = ("Heritage", "Religious", "Food & Community", "Recreation")
SUBSET_SEED = 20261215
EXACT_SEED = 20261216
BUDGET = 500


def load_source(source):
    sys.path.insert(0, str(source))
    from config.settings import DATASET_FILENAME
    from data.loader import load_problem
    return load_problem(source / DATASET_FILENAME)


def partition(problem):
    groups = defaultdict(list)
    for node in sorted(problem.attraction_ids):
        groups[problem.nodes[node].category].append(node)
    return dict(sorted(groups.items()))


def quotas(groups, size):
    n = sum(map(len, groups.values()))
    target = {k: (size * len(v)) // n for k, v in groups.items()}
    priority = sorted(groups, key=lambda k: (-(size * len(groups[k]) % n), k))
    for k in priority[:size - sum(target.values())]:
        target[k] += 1
    return target


def stratified(groups, sizes, repeat, seed):
    rng = Random(seed)
    weights = {size: quotas(groups, size) for size in sizes}
    if len(sizes) > 1:
        for lower, upper in zip(sizes, sizes[1:]):
            assert all(weights[lower][k] <= weights[upper][k] for k in groups)
    result = []
    used = {size: set() for size in sizes}
    while len(result) < repeat:
        shuffled = {k: rng.sample(v, len(v)) for k, v in groups.items()}
        draw = tuple(tuple(sorted(i for k in groups for i in shuffled[k][:weights[size][k]]))
                     for size in sizes)
        if any(ids in used[size] for size, ids in zip(sizes, draw)):
            continue
        for size, ids in zip(sizes, draw):
            used[size].add(ids)
        result.append(draw)
    return result


def restrict(full, attraction_ids):
    from core.models import TourismProblem
    keep = set(attraction_ids) | set(full.depot_ids)
    distances = {(i, j): full.distance(i, j) for i in keep for j in keep}
    times = {(i, j): full.travel_time(i, j) for i in keep for j in keep}
    return TourismProblem(full.dataset_path, {i: full.nodes[i] for i in sorted(keep)}, distances, times)


def initialize_worker(source):
    global FULL
    FULL = load_source(source)


def trial(job):
    from experience.base_utility import build_profile_utilities
    from proposed.lsv_gs.models import LSVGSConfig
    from proposed.lsv_gs.engine import run_lsv_gs
    from search.population import _INITIAL_POPULATION_CACHE
    from exact_one_day import solve_exact, verify_route

    label, replicate, attraction_ids, profile, seeds = job
    problem = restrict(FULL, attraction_ids)
    reference_utilities = build_profile_utilities(FULL, profile)
    utilities = {i: reference_utilities[i] for i in attraction_ids}
    _INITIAL_POPULATION_CACHE.clear()
    scores = []
    for seed in seeds:
        result = run_lsv_gs(problem, utilities, profile, 1, seed, LSVGSConfig(evaluation_budget=BUDGET))
        route = [(v.node_id, v.duration) for v in result.best_itinerary.days[0].visits]
        evaluation = verify_route(problem, utilities, profile, route)
        assert evaluation.feasible
        assert abs(evaluation.experience_utility - result.best_evaluation.experience_utility) < 1e-10
        scores.append(dict(seed=seed, utility=evaluation.experience_utility,
                           visited=len(route), travel_minutes=evaluation.travel_minutes,
                           waiting_minutes=evaluation.waiting_minutes,
                           nominal_evaluations=result.full_evaluations, route=route))
    optimum = None
    if label == "exact":
        # Supply the empty itinerary as a feasible lower bound. Exact
        # calculations are independent of stochastic runs.
        optimum = solve_exact(problem, utilities, profile)
        assert all(r["utility"] <= optimum["optimum"] + 1e-9 for r in scores)
    return dict(experiment=label, replicate=replicate, size=len(attraction_ids),
                attraction_ids=attraction_ids, profile=profile, runs=scores, exact=optimum)


def exact_crosscheck(full, ids):
    from experience.base_utility import build_profile_utilities
    from exact_one_day import solve_exact, verify_route

    profile = PROFILES[0]
    utilities = build_profile_utilities(full, profile)
    grids = {i: full.nodes[i].allowed_durations() for i in ids}
    problem = restrict(full, ids)
    best = 0.0
    combinations = 0
    for k in range(1, len(ids)+1):
        for order in permutations(ids, k):
            for durations in product(*(grids[i] for i in order)):
                ev = verify_route(problem, utilities, profile, tuple(zip(order, durations)))
                combinations += 1
                if ev.feasible:
                    best = max(best, ev.experience_utility)
    estimate = solve_exact(problem, utilities, profile)
    assert abs(best - estimate["optimum"]) < 1e-10
    return dict(profile=profile, attraction_ids=ids, complete_routes_checked=combinations+1,
                exhaustive_optimum=best, branch_and_bound_optimum=estimate["optimum"])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).parent/"locked_source")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=12, choices=range(1, 31))
    parser.add_argument("--exact-instances", type=int, default=8, choices=range(1, 17))
    parser.add_argument("--seeds", type=int, default=10, choices=range(1, 31))
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least one")
    source = args.source.resolve()
    full = load_source(source)
    groups = partition(full)
    sizes = stratified(groups, (25, 45), args.repeat, SUBSET_SEED)
    exact = stratified(groups, (6,), args.exact_instances, EXACT_SEED)
    seeds = tuple(range(args.seeds))
    large = [("size", i, ids) for i, pair in enumerate(sizes, 1) for ids in pair]
    large.append(("size", 0, tuple(sorted(full.attraction_ids))))
    micro = [("exact", i, ids) for i, (ids,) in enumerate(exact, 1)]
    jobs = [(label, i, ids, profile, seeds) for label, i, ids in large+micro for profile in PROFILES]
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = dict(dataset_sha256=hashlib.sha256(full.dataset_path.read_bytes()).hexdigest(),
                    subsets_seed=SUBSET_SEED, exact_seed=EXACT_SEED, search_seeds=seeds,
                    full_normalization=True, nominal_budget=BUDGET, profiles=PROFILES,
                    size_groups={n: quotas(groups, n) for n in (6,25,45,65)},
                    subset_repeats=args.repeat, exact_instances=args.exact_instances,
                    exact_validation=exact_crosscheck(full, exact[0][0][:4]))
    (args.out/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker,
                             initargs=(source,)) as pool:
        with (args.out/"results.jsonl").open("w", encoding="utf-8") as file:
            for n, outcome in enumerate(pool.map(trial, jobs),1):
                file.write(json.dumps(outcome, allow_nan=False)+"\n")
                file.flush()
                print(f"{n}/{len(jobs)} | {outcome['experiment']} {outcome['replicate']:02d} | "
                      f"{outcome['size']} POIs | {outcome['profile']}", flush=True)


if __name__ == "__main__":
    main()
