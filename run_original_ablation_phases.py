"""Reproduce original ablation scoring and extract the actual phase counts."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

from effort_monitor import Measurement, PROFILES, instrument
from run_size_quality import load_source


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path(__file__).parent/"locked_source")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seeds",type=int,default=30,choices=range(1,31))
    args=parser.parse_args()
    problem=load_source(args.source.resolve())
    from RUN_COMPLETE_VALIDATION import run_one
    from core import evaluator
    from experience.base_utility import build_profile_utilities
    from search.population import _INITIAL_POPULATION_CACHE
    _INITIAL_POPULATION_CACHE.clear()
    fields=("profile","seed","variant","utility","observed_calls","greedy_construction",
            "initial_population","population_search","offspring_refinement","final_refinement",
            "nominal_search_calls","actual_main")
    with args.out.open("x",encoding="utf-8-sig",newline="") as file:
        out=csv.DictWriter(file,fieldnames=fields)
        out.writeheader()
        for profile in PROFILES:
            utilities=build_profile_utilities(problem,profile)
            for seed in range(args.seeds):
                for variant in ("NO_MACRO","NO_LOCAL","NO_FINAL"):
                    monitor=Measurement(evaluator.evaluate_itinerary)
                    with instrument(monitor):
                        monitor.start=perf_counter()
                        result=run_one(problem,utilities,profile,1,seed,"LSV_GS",500,variant)
                    p=monitor.phases
                    assert result.best_evaluation.feasible
                    assert p["population_search"]+p["offspring_refinement"]+p["final_refinement"]==result.full_evaluations
                    out.writerow(dict(profile=profile,seed=seed,variant=variant,
                                      utility=result.best_evaluation.experience_utility,observed_calls=len(monitor.times),
                                      **{k:p[k] for k in fields[5:10]},
                                      nominal_search_calls=result.full_evaluations,
                                      actual_main=p["population_search"]+p["offspring_refinement"]))
            print(profile,"archived variants reproduced",flush=True)


if __name__=="__main__":
    main()
