"""Common-call and elapsed-time audit for all ten original methods."""
from argparse import ArgumentParser
from bisect import bisect_right
import json
from pathlib import Path
from time import perf_counter

import effort_monitor
from effort_monitor import Measurement, PROFILES, instrument
from run_size_quality import load_source
from run_subset_comparison import snapshot

CALLS = (500, 1000, 5000, 10000, 16000)
TIMES = (0.25,0.5,1.0,2.0)


def phase(caller):
    name = caller.f_code.co_name
    owner = caller.f_globals.get("__name__", "")
    if name == "_short_local_refinement":
        return "final_refinement" if "no_improvement_rounds" in caller.f_back.f_locals else "offspring_refinement"
    if name in ("run_genetic_algorithm","run_lsv_gs"):
        return "search"
    if name in ("run_variable_neighborhood_search","run_simulated_annealing","run_extra","run_greedy_utility_search"):
        return "search" if "evaluations" in caller.f_locals else "initialization"
    if owner == "baselines.vns.engine" and "evaluations" in caller.f_locals:
        return "search"
    return "initialization"


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path(__file__).parent/"locked_source")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seeds",type=int,default=5,choices=range(1,31))
    parser.add_argument("--one-profile",action="store_true")
    args=parser.parse_args()
    problem=load_source(args.source.resolve())
    from RUN_COMPLETE_VALIDATION import METHODS, run_one
    from core import evaluator
    from experience.base_utility import build_profile_utilities
    from search.population import _INITIAL_POPULATION_CACHE
    effort_monitor.identify_phase=phase
    args.out.mkdir(parents=True,exist_ok=False)
    profiles=PROFILES[:1] if args.one_profile else PROFILES
    (args.out/"manifest.json").write_text(json.dumps(dict(
        comparison="All locked baseline implementations, cold initialization, serial timing",
        profiles=profiles,seeds=list(range(args.seeds)),methods=METHODS,nominal_budget=500,
        call_checkpoints=CALLS,time_checkpoints_s=TIMES),indent=2),encoding="utf-8")
    with (args.out/"results.jsonl").open("w",encoding="utf-8") as file:
        for j,profile in enumerate(profiles):
            u=build_profile_utilities(problem,profile)
            for seed in range(args.seeds):
                start=(j+seed)%len(METHODS)
                for method in METHODS[start:]+METHODS[:start]:
                    _INITIAL_POPULATION_CACHE.clear()
                    obs=Measurement(evaluator.evaluate_itinerary)
                    with instrument(obs):
                        obs.start=perf_counter()
                        r=run_one(problem,u,profile,1,seed,method,500,"FULL")
                        duration=perf_counter()-obs.start
                    assert r.best_evaluation.feasible
                    phases=obs.phases
                    expected=r.full_evaluations-(1 if method=="GREEDY" else 0)
                    assert sum(phases[k] for k in ("search","offspring_refinement","final_refinement"))==expected,(method,phases,expected)
                    n=len(obs.times)
                    output=dict(profile=profile,method=method,seed=seed,elapsed_s=duration,
                                calls=n,phases=dict(phases),returned_utility=r.best_evaluation.experience_utility,
                                call_checkpoints={str(k):dict(snapshot(obs.improvements,min(k,n)),actual=min(k,n),carried=n<k)
                                                  for k in CALLS},
                                time_checkpoints={str(k):dict(snapshot(obs.improvements,bisect_right(obs.times,k)),
                                                              actual=bisect_right(obs.times,k),carried=duration<k)
                                                  for k in TIMES})
                    file.write(json.dumps(output,allow_nan=False)+"\n")
                    file.flush()
                print(profile,seed,"complete",flush=True)


if __name__=="__main__":
    main()
