"""Measure the locked one-day algorithms at common anytime checkpoints."""
import argparse
from bisect import bisect_right
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
import platform
import sys
from pathlib import Path
from time import perf_counter
from source_fingerprint import source_fingerprint

PROFILES = ("Heritage", "Religious", "Food & Community", "Recreation")
METHODS = ("ITINERARY_ILS", "LSV_GS")
CALLS = (1000, 4000, 8000, 12000, 14000, 15000, 15500, 16000, 16500)
SECONDS = (0.5, 1, 2, 3, 4, 5)
NOMINAL_BUDGET = 500


def utility_at(improvements, call):
    index = bisect_right([item["call"] for item in improvements], call) - 1
    return None if index < 0 else improvements[index]["utility"]


def identify_phase(caller):
    if caller.f_code.co_name == "score" and caller.f_globals.get("__name__") == "itinerary_ils":
        return caller.f_locals["phase"]
    if caller.f_code.co_name == "_short_local_refinement":
        parent = caller.f_back
        return ("final_refinement" if "no_improvement_rounds" in parent.f_locals
                else "offspring_refinement")
    if caller.f_code.co_name in {"run_lsv_gs", "run_genetic_algorithm"}:
        return "population_search"
    if caller.f_code.co_name == "construct_feasible":
        return "greedy_construction"
    return "initial_population"


class Measurement:
    def __init__(self, source_evaluator):
        self.source_evaluator = source_evaluator
        self.times = []
        self.phases = Counter()
        self.improvements = []
        self.best = float("-inf")
        self.start = 0.0

    def evaluate(self, problem, itinerary, utilities):
        phase = identify_phase(sys._getframe(1))
        result = self.source_evaluator(problem, itinerary, utilities)
        stamp = perf_counter() - self.start
        self.times.append(stamp)
        self.phases[phase] += 1
        if result.feasible and result.experience_utility > self.best:
            self.best = result.experience_utility
            day = itinerary.days[0]
            self.improvements.append({
                "call": len(self.times), "seconds": stamp, "phase": phase,
                "utility": self.best, "evaluation": asdict(result),
                "route": {
                    "depot_start": day.start_node, "depot_end": day.end_node,
                    "departure_minute": day.start_minute,
                    "return_minute": day.end_minute - day.unused_minutes,
                    "lunch_status": day.lunch_status,
                    "lunch_break_minutes": day.lunch_break_minutes,
                    "visits": [
                        dict(asdict(v), name=problem.nodes[v.node_id].location_code)
                        for v in day.visits
                    ],
                },
            })
        return result


@contextmanager
def instrument(measurement):
    # The locked module imports the common evaluator under several direct aliases.
    original = measurement.source_evaluator
    aliases = [
        (module, name)
        for module in tuple(sys.modules.values()) if module is not None
        and module.__name__ != "__main__"
        for name, value in vars(module).copy().items() if value is original
    ]
    for module, name in aliases:
        setattr(module, name, measurement.evaluate)
    try:
        yield
    finally:
        for module, name in aliases:
            setattr(module, name, original)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).parent / "locked_source")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, choices=range(1, 31), default=30)
    parser.add_argument("--verify-counter", action="store_true",
                        help="Independently audit call counts via Python profiling (smoke only).")
    args = parser.parse_args()
    source = args.source.resolve()
    sys.path.insert(0, str(source))
    from RUN_COMPLETE_VALIDATION import run_one
    from itinerary_ils import run_itinerary_ils, TOTAL_CAP
    from config.settings import DATASET_FILENAME
    import constructors.realistic  # Load its evaluator alias before measurement.
    from core import evaluator
    from data.loader import load_problem
    from experience.base_utility import build_profile_utilities
    from search.population import _INITIAL_POPULATION_CACHE

    workbook = source / DATASET_FILENAME
    problem = load_problem(workbook)
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "profiles": PROFILES, "seeds": list(range(args.seeds)), "methods": METHODS,
        "nominal_budget": NOMINAL_BUDGET, "call_checkpoints": CALLS, "time_checkpoints_s": SECONDS,
        "measurement": "Best feasible itinerary evaluated by each completed-call checkpoint",
        "timing_scope": "Solver call including each method’s own construction, search and the common observer; dataset and utility preprocessing excluded",
        "cache_policy": "Clear initial-population cache before each solve; alternate order by profile and seed",
        "total_call_cap": TOTAL_CAP,
        "adapted_solver_sha256": hashlib.sha256(Path(__file__).with_name("itinerary_ils.py").read_bytes()).hexdigest(),
        "after_native_stop": "Carry last evaluated best forward; flag these checkpoints",
        "platform": platform.platform(), "python": sys.version,
        "dataset_sha256": hashlib.sha256(workbook.read_bytes()).hexdigest(),
        "reviewer_source_sha256": source_fingerprint(source),
        "profile_audit_overhead_included": args.verify_counter,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with (args.out / "runs.jsonl").open("w", encoding="utf-8") as file:
        for profile_index, profile in enumerate(PROFILES):
            utilities = build_profile_utilities(problem, profile)
            for seed in range(args.seeds):
                order = METHODS if (profile_index + seed) % 2 == 0 else METHODS[::-1]
                for position, method in enumerate(order, start=1):
                    _INITIAL_POPULATION_CACHE.clear()
                    measurement = Measurement(evaluator.evaluate_itinerary)
                    audited = 0

                    def audit(frame, event, arg):
                        nonlocal audited
                        if event == "call" and frame.f_code is measurement.source_evaluator.__code__:
                            audited += 1

                    with instrument(measurement):
                        if args.verify_counter:
                            sys.setprofile(audit)
                        try:
                            measurement.start = perf_counter()
                            if method == "ITINERARY_ILS":
                                result = run_itinerary_ils(problem, utilities, profile, seed)
                            else:
                                result = run_one(problem, utilities, profile, 1, seed, method, NOMINAL_BUDGET, "FULL")
                            runtime = perf_counter() - measurement.start
                        finally:
                            if args.verify_counter:
                                sys.setprofile(None)
                    n_calls = len(measurement.times)
                    assert 0 < n_calls <= TOTAL_CAP and (not args.verify_counter or audited == n_calls)
                    assert sum(measurement.phases.values()) == n_calls
                    assert result.best_evaluation.feasible
                    assert measurement.best + 1e-9 >= result.best_evaluation.experience_utility
                    phases = measurement.phases
                    if method == "ITINERARY_ILS":
                        assert n_calls == result.full_evaluations == TOTAL_CAP
                        assert all(p.startswith("itinerary_") for p in phases)
                    else:
                        assert sum(phases[p] for p in ("population_search", "offspring_refinement",
                                                   "final_refinement")) == result.full_evaluations
                    decisions = result.decision_rows if method == "LSV_GS" else ()
                    for phase, is_final in (("offspring_refinement", False), ("final_refinement", True)):
                        assert phases[phase] == sum(
                            item["local_refinement_evaluations"] for item in decisions
                            if (item["operator"] == "FINAL_LOCAL_REFINEMENT") == is_final
                        )
                    matched_calls = [
                        {"limit": limit, "calls": min(limit, n_calls),
                         "ended_before_limit": n_calls < limit,
                         "utility": utility_at(measurement.improvements, min(limit, n_calls))}
                        for limit in CALLS
                    ]
                    matched_time = []
                    for limit in SECONDS:
                        calls = bisect_right(measurement.times, limit)
                        matched_time.append(
                            {"limit": limit, "calls": calls, "ended_before_limit": runtime < limit,
                             "utility": utility_at(measurement.improvements, calls)})
                    row = {
                        "profile": profile, "method": method, "seed": seed, "order": position,
                        "elapsed_seconds": runtime, "evaluator_calls": n_calls, "phase_calls": dict(phases),
                        "initial_population_utility": result.initial_best_utility,
                        "returned_utility": result.best_evaluation.experience_utility,
                        "best_evaluated_utility": measurement.best, "stop_reason": result.stop_reason,
                        "call_checkpoints": matched_calls, "time_checkpoints": matched_time,
                        "incumbent_improvements": measurement.improvements,
                    }
                    file.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + "\n")
                    file.flush()
                    print(f"{profile} {seed:02d} {method}: {n_calls} calls, {runtime:.2f} s", flush=True)


if __name__ == "__main__":
    main()
