"""Count the common evaluator calls and record best feasible candidates."""
from bisect import bisect_right
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
import sys
from time import perf_counter

PROFILES = ("Heritage", "Religious", "Food & Community", "Recreation")


def utility_at(improvements, call):
    index = bisect_right([item["call"] for item in improvements], call) - 1
    return None if index < 0 else improvements[index]["utility"]


def identify_phase(caller):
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
