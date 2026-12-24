"""Effort-matched benchmark on the previously frozen, stratified subsets."""
from argparse import ArgumentParser
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
from random import Random
from time import perf_counter
from unittest.mock import patch

import effort_monitor
from effort_monitor import Measurement, instrument
from run_size_quality import load_source, restrict

METHODS = ("LSV_GS", "GA", "ITINERARY_ILS")
OFFSETS = (100, 250, 420, 500)
SECONDS = (0.10, 0.25, 0.50, 1.0)
TIMING_DRAWS = (1, 6, 12)
TIMING_SEEDS = (0, 1, 2)


def init_worker(source):
    global FULL
    FULL = load_source(source)


def identify(caller):
    if caller.f_code.co_name == "score" and caller.f_globals.get("__name__") == "itinerary_ils":
        return caller.f_locals["phase"]
    return BASE_PHASE(caller)


BASE_PHASE = effort_monitor.identify_phase
effort_monitor.identify_phase = identify


def snapshot(trace, count):
    candidate = next((p for p in reversed(trace) if p["call"] <= count), None)
    if candidate is None:
        return {"utility": None, "route": None}
    return dict(utility=candidate["utility"],
                route=[(v["node_id"],v["duration"]) for v in candidate["route"]["visits"]],
                visited=len(candidate["route"]["visits"]),
                travel_minutes=candidate["evaluation"]["travel_minutes"],
                waiting_minutes=candidate["evaluation"]["waiting_minutes"])


def cold_initialization(problem, utilities, profile):
    import constructors.realistic
    from core import evaluator
    from proposed.lsv_gs import engine
    from search.population import _INITIAL_POPULATION_CACHE
    _INITIAL_POPULATION_CACHE.clear()
    observer=Measurement(evaluator.evaluate_itinerary)
    with instrument(observer):
        observer.start = perf_counter()
        base=engine.construct_feasible(problem, utilities, profile, 1, seed=0)
        members,n=engine.create_initial_population(problem,base,utilities,20,Random(0))
    _INITIAL_POPULATION_CACHE.clear()
    return base,members,n,observer


def run(method, seed, problem, utilities, profile, init, timing):
    from baselines.genetic_algorithm import engine as ga
    from core import evaluator
    from proposed.lsv_gs import engine as hybrid
    from search.population import Population,_INITIAL_POPULATION_CACHE
    from search.models import PopulationMember
    from RUN_COMPLETE_VALIDATION import run_one
    import itinerary_ils

    base,members,n,construction=init
    init_calls=len(construction.times)
    full_limit=init_calls+500
    _INITIAL_POPULATION_CACHE.clear()
    obs=Measurement(evaluator.evaluate_itinerary)
    use_replay=(not timing and method!="ITINERARY_ILS")

    def copied_population(*args):
        copied=[PopulationMember(x.itinerary.copy(),x.evaluation,x.origin,x.age) for x in members.members]
        return Population(copied,20),n

    with ExitStack() as stack:
        if use_replay:
            engine=hybrid if method=="LSV_GS" else ga
            stack.enter_context(patch.multiple(engine,construct_feasible=lambda *args,**kwargs:base.copy(),
                                               create_initial_population=copied_population))
            obs.best=construction.best
        stack.enter_context(instrument(obs))
        stack.enter_context(patch.object(itinerary_ils,"TOTAL_CAP",full_limit))
        obs.start=perf_counter()
        if method=="ITINERARY_ILS":
            result=itinerary_ils.run_itinerary_ils(problem,utilities,profile,seed)
        else:
            result=run_one(problem,utilities,profile,1,seed,method,500,"FULL")
        duration=perf_counter()-obs.start
    assert result.best_evaluation.feasible
    trace=(construction.improvements+[dict(r,call=r["call"]+init_calls) for r in obs.improvements]
           if use_replay else obs.improvements)
    n_calls=len(obs.times)+(init_calls if use_replay else 0)
    phases=dict(construction.phases) if use_replay else {}
    for name,count in obs.phases.items():
        phases[name]=phases.get(name,0)+count
    assert sum(phases.values())==n_calls<=full_limit
    if method=="ITINERARY_ILS":
        assert n_calls==full_limit
    else:
        assert phases.get("greedy_construction",0)+phases.get("initial_population",0)==init_calls
    data = dict(method=method,seed=seed,total_calls=n_calls,phases=phases,
                returned_utility=result.best_evaluation.experience_utility,
                call_checkpoints={str(offset):dict(snapshot(trace,min(init_calls+offset,n_calls)),
                                                   limit=init_calls+offset, actual=min(init_calls+offset,n_calls),
                                                   carried=n_calls < init_calls+offset)
                                  for offset in OFFSETS})
    if timing:
        data["elapsed_s"]=duration
        data["wall_checkpoints"] = {
            str(seconds):dict(snapshot(trace,bisect_right(obs.times,seconds)),
                              evals=bisect_right(obs.times,seconds),carried=duration<seconds)
            for seconds in SECONDS}
    return data


def compare(job):
    from experience.base_utility import build_profile_utilities
    label,replicate,size,ids,profile,optimum,seeds,timing=job
    problem=restrict(FULL,ids)
    u=build_profile_utilities(FULL,profile)
    utilities={i:u[i] for i in ids}
    init=cold_initialization(problem,utilities,profile)
    results=[]
    for seed in seeds:
        start=(seed+replicate+size)%len(METHODS)
        for method in METHODS[start:]+METHODS[:start]:
            data=run(method,seed,problem,utilities,profile,init,timing)
            if optimum is not None:
                assert max(p["utility"] for p in data["call_checkpoints"].values())<=optimum+1e-9
            results.append(data)
    return dict(experiment=label,replicate=replicate,size=size,ids=ids,profile=profile,
                exact_optimum=optimum,hybrid_ga_cold_init_calls=len(init[-1].times),runs=results)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path(__file__).parent/"locked_source")
    parser.add_argument("--instances",type=Path,required=True, help="results.jsonl from run_size_quality.py")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=min(6,os.cpu_count() or 1))
    parser.add_argument("--seeds", type=int, default=10, choices=range(1,31))
    parser.add_argument("--timing",action="store_true")
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    source=args.source.resolve()
    init_worker(source)
    rows=[json.loads(l) for l in args.instances.read_text(encoding="utf-8").splitlines()]
    seeds=TIMING_SEEDS if args.timing else tuple(range(args.seeds))
    jobs=[]
    for r in rows:
        if r["size"]==65 or (args.timing and (r["size"] not in (25,45) or r["replicate"] not in TIMING_DRAWS)):
            continue
        if args.smoke and (r["profile"]!="Heritage" or r["replicate"]!=1):
            continue
        jobs.append((r["experiment"],r["replicate"],r["size"],r["attraction_ids"],r["profile"],
                     r["exact"]["optimum"] if r["exact"] else None,seeds,args.timing))
    args.out.mkdir(parents=True,exist_ok=False)
    manifest=dict(methods=METHODS,search_seeds=seeds,job_count=len(jobs),call_offsets=OFFSETS,
                  wall_seconds=SECONDS if args.timing else None,timing_draws=TIMING_DRAWS if args.timing else None,
                  timing_serial=args.timing,primary_call_offset=420,primary_wall_seconds=0.5 if args.timing else None,
                  cutoff_basis="cold GA/Hybrid initialization plus offset; actual ILS construction is charged",
                  normalization="frozen full network",
                  timing_scope="cold construction and search including observer; utility preprocessing excluded")
    (args.out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    with (args.out/"results.jsonl").open("w",encoding="utf-8") as file, ExitStack() as stack:
        if args.timing:
            output=map(compare,jobs)
        else:
            pool=stack.enter_context(ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker,initargs=(source,)))
            output=pool.map(compare,jobs)
        for i,row in enumerate(output,1):
            file.write(json.dumps(row,allow_nan=False)+"\n")
            file.flush()
            print(f"{i}/{len(jobs)} {row['size']} POIs draw {row['replicate']} {row['profile']}",flush=True)


if __name__=="__main__":
    main()
