"""Build the worked fixed-route check and representative actual solver schedules."""
from argparse import ArgumentParser
import csv
from itertools import product
import json
from pathlib import Path

from run_size_quality import load_source, restrict
from effort_monitor import Measurement, instrument


def rounded_time(minute):
    secs=round(60*minute)
    hour,rem=divmod(secs,3600)
    mm,ss=divmod(rem,60)
    return f"{hour:02d}:{mm:02d}:{ss:02d}"


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path(__file__).parent/"locked_source")
    parser.add_argument("--instances",type=Path,required=True, help="results.jsonl from run_size_quality.py")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    problem=load_source(args.source.resolve())
    from exact_one_day import verify_route
    from RUN_COMPLETE_VALIDATION import run_one
    from config.settings import LUNCH_WINDOW_END,LUNCH_WINDOW_START
    from core import evaluator
    from experience.base_utility import build_profile_utilities
    from search.population import _INITIAL_POPULATION_CACHE
    from time import perf_counter

    profile="Food & Community"
    utilities=build_profile_utilities(problem,profile)
    routes={}
    csv_rows=[]
    for method in ("LSV_GS","GA"):
        _INITIAL_POPULATION_CACHE.clear()
        monitor=Measurement(evaluator.evaluate_itinerary)
        with instrument(monitor):
            monitor.start=perf_counter()
            result=run_one(problem,utilities,profile,1,0,method,500,"FULL")
        it=result.best_itinerary.copy()
        e=evaluator.evaluate_itinerary(problem,it,utilities)
        day=it.days[0]
        assert e.feasible and abs(e.experience_utility-result.best_evaluation.experience_utility)<1e-10
        lunch_hits=[]
        for idx,v in enumerate(day.visits,1):
            n=problem.nodes[v.node_id]
            qualifies=(n.category=="Restaurants" or n.food) and v.start<LUNCH_WINDOW_END and v.finish>LUNCH_WINDOW_START
            if qualifies:lunch_hits.append(n.location_code)
            csv_rows.append(dict(method=method,order=idx,poi_id=v.node_id,poi=n.location_code,
                                 arrival=rounded_time(v.arrival),service_start=rounded_time(v.start),
                                 service_end=rounded_time(v.finish),waiting_minutes=v.waiting,
                                 visit_minutes=v.duration,lunch_overlap=qualifies,utility=v.realized_utility))
        arrival=day.end_minute-day.unused_minutes
        summary=dict(utility=e.experience_utility,travel_minutes=e.travel_minutes,waiting_minutes=e.waiting_minutes,
                     visits=len(day.visits),cold_evaluator_calls=len(monitor.times),
                     origin=problem.nodes[day.start_node].location_code,destination=problem.nodes[day.end_node].location_code,
                     start=rounded_time(day.start_minute),return_time=rounded_time(arrival),
                     lunch_status=day.lunch_status,qualifying_meal_visits=lunch_hits,
                     fallback_break_start=(rounded_time(day.visits[-1].finish) if day.lunch_break_minutes else None),
                     fallback_break_end=(rounded_time(day.visits[-1].finish+day.lunch_break_minutes) if day.lunch_break_minutes else None))
        routes[method]=summary
    with (args.out/"example_itinerary.csv").open("w",newline="",encoding="utf-8-sig") as file:
        writer=csv.DictWriter(file,fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    (args.out/"example_itinerary_summary.json").write_text(
        json.dumps(dict(seed=0,profile=profile,methods=routes),indent=2,ensure_ascii=False),encoding="utf-8")

    set8=next(r for r in map(json.loads,args.instances.read_text(encoding="utf-8").splitlines())
              if r["experiment"]=="exact" and r["replicate"]==8 and r["profile"]==profile)
    micro=restrict(problem,set8["attraction_ids"])
    planned=set8["runs"][0]
    nodes=[x[0] for x in planned["route"]]
    tried=0
    feasible=0
    best=None
    for durations in product(*(micro.nodes[i].allowed_durations() for i in nodes)):
        route=list(zip(nodes,durations))
        evaluation=verify_route(micro,utilities,profile,route)
        tried+=1
        if evaluation.feasible:
            feasible+=1
            if best is None or evaluation.experience_utility>best["utility"]:
                best=dict(utility=evaluation.experience_utility,route=route)
    assert best is not None and best["utility"]>=planned["utility"]-1e-10
    comparison=dict(profile=profile,instance=8,hybrid=planned,checked_duration_vectors=tried,
                    feasible_duration_vectors=feasible,fixed_order_optimum=best,
                    unconstrained_route_optimum=set8["exact"],
                    which_constraints="The second optimum uses the same original itinerary constraints, but visit order, duration and selection are free.")
    (args.out/"worked_fixed_route.json").write_text(json.dumps(comparison,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
