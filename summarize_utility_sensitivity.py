"""Summarize model-specific ranks, matched-call contrasts and route stability."""
from argparse import ArgumentParser
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np

EPS = 1e-9


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_difference(difference):
    rng = np.random.default_rng(20261215)
    draws = rng.choice(difference, (50000,len(difference))).mean(axis=1)
    lo, hi = np.quantile(draws, [0.025,0.975])
    return dict(mean_difference=difference.mean(), ci95_low=lo, ci95_high=hi,
                wins=int((difference>EPS).sum()), ties=int((abs(difference)<=EPS).sum()),
                losses=int((difference < -EPS).sum()))


def rank(rows):
    best = max(rows.values())
    return [method for method,value in rows.items() if best-value <= EPS]


def route_stats(old, new):
    old_ids = [visit[0] for visit in old]
    new_ids = [visit[0] for visit in new]
    selected, compare = set(old_ids), set(new_ids)
    common = selected & compare
    new_duration = dict(new)
    return dict(poi_jaccard=(len(common)/len(selected|compare) if selected|compare else 1.0),
                same_order=(old_ids==new_ids), same_route_and_durations=(old==new),
                added=len(compare-selected), removed=len(selected-compare),
                duration_mae=(np.mean([abs(v-new_duration[i]) for i,v in old if i in common]) if common else None))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    root = parser.parse_args().results
    manifest = json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    input_rows = [json.loads(line) for line in (root/"results.jsonl").read_text(encoding="utf-8").splitlines()]
    lookup = {(r["scenario"],r["profile"]): {(x["method"],x["seed"]):x for x in r["runs"]} for r in input_rows}
    scenarios, profiles, methods, seeds = (manifest[k] for k in ("scenarios","profiles","methods","seed_ids"))
    limits = [str(limit) for limit in manifest["total_call_limits"]]
    primary=str(manifest["primary_total_calls"])
    assert len(lookup)==len(input_rows) and set(lookup)==set(product(scenarios,profiles))
    for block in lookup.values():
        assert set(block)==set(product(methods,seeds))
        assert len({r["paired_construction_calls"] for (method,_),r in block.items() if method!="ITINERARY_ILS"})==1

    scores, ranks, comparisons, routes, paired_search = [],[],[],[],[]
    for scenario,profile in product(scenarios,profiles):
        block = lookup[scenario,profile]
        reference = lookup["REFERENCE",profile]
        for limit in limits:
            values = {}
            for method in methods:
                series = [block[method,seed]["snapshots"][limit] for seed in seeds]
                assert all(s["utility"] is not None and s["route"] is not None for s in series)
                values[method] = np.array([s["utility"] for s in series])
                scores.append(dict(scenario=scenario,profile=profile,total_call_limit=limit,method=method,
                                   n=len(seeds),mean_utility=values[method].mean(),
                                   ended_early=sum(s["ended_before_limit"] for s in series),
                                   still_initializing=sum(s["still_initializing"] for s in series)))
            means = {m:s.mean() for m,s in values.items()}
            ranks.append(dict(scenario=scenario,profile=profile,total_call_limit=limit,
                              top_mean_methods="|".join(rank(means)),**means))
            for method in methods[1:]:
                comparisons.append(dict(scenario=scenario,profile=profile,total_call_limit=limit,
                                        comparator=method, **summarize_difference(values["LSV_GS"]-values[method])))
        if scenario!="REFERENCE":
            for method in methods:
                for seed in seeds:
                    before = reference[method,seed]["snapshots"][primary]
                    after = block[method,seed]["snapshots"][primary]
                    routes.append(dict(scenario=scenario,profile=profile,method=method,seed=seed,
                                       total_call_limit=primary,**route_stats(before["route"],after["route"])))
        for seed in seeds:
            assert block["GA",seed]["paired_construction_calls"]==block["LSV_GS",seed]["paired_construction_calls"]
        after400=np.array([block["LSV_GS",seed]["shared_initialization_400"]["utility"]
                           -block["GA",seed]["shared_initialization_400"]["utility"] for seed in seeds])
        paired_search.append(dict(scenario=scenario,profile=profile,comparator="GA",
                                  search_calls=manifest["shared_initialization_search_calls"],
                                  **summarize_difference(after400)))

    for name,rows in (("scores.csv",scores),("ranking.csv",ranks),
                      ("paired_differences.csv",comparisons),("route_stability.csv",routes),
                      ("shared_initialization_comparison.csv",paired_search)):
        if rows:
            write(root/name,rows)


if __name__=="__main__":
    main()
