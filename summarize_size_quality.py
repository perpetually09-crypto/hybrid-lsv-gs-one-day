"""Validate and summarize nested size checks and small exact solution gaps."""
import argparse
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


def uncertainty(values):
    rng = np.random.default_rng(20261215)
    estimates = rng.choice(values, (50000, len(values)), replace=True).mean(axis=1)
    return np.quantile(estimates, [0.025, 0.975])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    root = parser.parse_args().results
    m = json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    rs = [json.loads(line) for line in (root/"results.jsonl").read_text(encoding="utf-8").splitlines()]
    lookup = {(r["experiment"],r["replicate"],r["size"],r["profile"]): r for r in rs}
    profiles = m["profiles"]
    draws = range(1, m["subset_repeats"]+1)
    micro_ids = range(1, m["exact_instances"]+1)
    expected = ({("size", draw, size, profile) for draw, size, profile in product(draws,(25,45),profiles)}
                | {("size",0,65,profile) for profile in profiles}
                | {("exact", draw,6,profile) for draw, profile in product(micro_ids,profiles)})
    assert len(lookup) == len(rs) and set(lookup) == expected
    assert m["full_normalization"]
    seeds = m["search_seeds"]
    subsets = {}
    raw, reference = [], []
    for r in rs:
        key = (r["experiment"],r["replicate"],r["size"])
        assert len(set(r["attraction_ids"])) == r["size"]
        assert subsets.setdefault(key, r["attraction_ids"]) == r["attraction_ids"]
        assert [x["seed"] for x in r["runs"]] == seeds
        optimum = r["exact"]["optimum"] if r["exact"] else None
        if r["exact"]:
            reference.append(dict(profile=r["profile"],replicate=r["replicate"],
                                 size=r["size"],attraction_ids=json.dumps(r["attraction_ids"]),
                                 **r["exact"],
                                 **{key: 0 for key in ("time_prunes", "bound_prunes") if key not in r["exact"]},))
        for trial in r["runs"]:
            gap = optimum - trial["utility"] if optimum is not None else None
            assert gap is None or gap >= -EPS
            gap = 0.0 if gap is not None and abs(gap)<=EPS else gap
            raw.append(dict(experiment=r["experiment"],replicate=r["replicate"],size=r["size"],
                            profile=r["profile"],optimum=optimum,absolute_gap=gap,
                            gap_percent=100*gap/optimum if optimum else None,**trial))
    for draw in draws:
        assert set(subsets["size",draw,25]) < set(subsets["size",draw,45]) < set(subsets["size",0,65])
    for size in (25,45):
        assert len({tuple(subsets["size",d,size]) for d in draws}) == len(draws)
    assert len({tuple(subsets["exact",d,6]) for d in micro_ids}) == len(micro_ids)

    size_summary, differences, exact_summary = [], [], []
    for profile in profiles:
        groups = {}
        for size in (25,45,65):
            entries = [np.array([t["utility"] for t in lookup["size",d,size,profile]["runs"]])
                       for d in (draws if size < 65 else (0,))]
            instance_means = np.array([e.mean() for e in entries])
            groups[size] = instance_means
            size_summary.append(dict(profile=profile,size=size,n_subsets=len(entries),search_seeds=len(seeds),
                                     mean_utility=instance_means.mean(),min_subset_mean=min(instance_means),
                                     max_subset_mean=max(instance_means),
                                     sd_between_subset_means=(instance_means.std(ddof=1) if len(entries)>1 else None)))
        for low, high in ((25,45),(45,65)):
            paired = groups[high]-groups[low]
            ci = uncertainty(paired)
            differences.append(dict(profile=profile,from_size=low,to_size=high,paired_subset_draws=len(paired),
                                    mean_difference=paired.mean(),ci95_low=ci[0],ci95_high=ci[1],
                                    min_difference=min(paired),max_difference=max(paired),
                                    positive_subsets=int(np.count_nonzero(paired > EPS)),
                                    ties=int(np.count_nonzero(abs(paired)<=EPS)),
                                    negative_subsets=int(np.count_nonzero(paired < -EPS))))
        exact = [r for r in raw if r["experiment"]=="exact" and r["profile"]==profile]
        gp = np.array([r["gap_percent"] for r in exact])
        exact_summary.append(dict(profile=profile,size=6,instances=len(micro_ids),n_runs=len(gp),
                                  optimal_runs=int(np.count_nonzero(gp==0)),
                                  optimal_instances_at_least_once=len({r["replicate"] for r in exact if r["gap_percent"]==0}),
                                  mean_gap_percent=gp.mean(),median_gap_percent=np.median(gp),
                                  worst_gap_percent=gp.max()))
    for name, table in (("seed_results.csv",raw),("exact_reference.csv",reference),
                        ("size_summary.csv",size_summary),("size_paired_differences.csv",differences),
                        ("gap_summary.csv",exact_summary)):
        write(root/name,table)


if __name__=="__main__":
    main()
