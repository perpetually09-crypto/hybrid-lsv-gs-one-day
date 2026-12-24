"""Summarize matched effort using the instance draw as the unit of aggregation."""
from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

EPS=1e-9


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def mean_interval(data):
    rng=np.random.default_rng(20261215)
    values=np.asarray(data)
    low,high=np.quantile(rng.choice(values,(50000,len(values))).mean(axis=1),[0.025,0.975])
    return low,high


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    args=p.parse_args()
    root=args.results
    manifest=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    original=read(root/"results.jsonl")
    assert len(original)==manifest["job_count"]
    assert len({(x["size"],x["replicate"],x["profile"]) for x in original})==len(original)
    seed_rows=[]
    for row in original:
        block={(r["method"],r["seed"]):r for r in row["runs"]}
        assert set(block)==set(product(manifest["methods"],manifest["search_seeds"]))
        for (method,seed), run in block.items():
            for kind,key in (("calls","call_checkpoints"),("seconds","wall_checkpoints")):
                for checkpoint,point in run.get(key,{}).items():
                    seed_rows.append(dict(
                        size=row["size"],draw=row["replicate"],profile=row["profile"],
                        kind=kind,checkpoint=float(checkpoint),method=method,seed=seed,
                        optimum=row["exact_optimum"],utility=point["utility"],route=point["route"],
                        visited=point.get("visited"),travel_minutes=point.get("travel_minutes"),
                        waiting_minutes=point.get("waiting_minutes"),
                        total_calls=point.get("actual",point.get("evals")),
                        total_call_limit=point.get("limit"),carried=point["carried"]))
    seeds=pd.DataFrame(seed_rows)
    seeds.to_csv(root/"checkpoints_by_seed.csv",index=False)
    t=seeds[seeds["size"].isin((25,45))]
    comparisons=[]
    for (size,profile,kind,checkpoint),g in t.groupby(["size","profile","kind","checkpoint"]):
        h=g[g.method.eq("LSV_GS")].set_index(["draw","seed"])
        for comparator in ("ITINERARY_ILS","GA"):
            b=g[g.method.eq(comparator)].set_index(["draw","seed"])
            assert set(h.index)==set(b.index)
            if kind=="calls":
                assert h.total_call_limit.sort_index().equals(b.total_call_limit.sort_index())
            fields=["utility","visited","travel_minutes","waiting_minutes"]
            delta=h[fields]-b[fields]
            means=delta.groupby(level="draw").mean()
            samples=means.utility.dropna()
            low,high=mean_interval(samples) if len(samples)>1 and kind=="calls" else (None,None)
            comparisons.append(dict(size=size,profile=profile,kind=kind,checkpoint=checkpoint,comparator=comparator,
                                    n_draws=len(samples),pairs=int(delta.utility.notna().sum()),
                                    hybrid_mean=h.utility.mean(),comparator_mean=b.utility.mean(),
                                    mean_difference=samples.mean(),ci95_low=low,ci95_high=high,
                                    winning_draws=int((samples>EPS).sum()),
                                    losing_draws=int((samples < -EPS).sum()),
                                    mean_visited_difference=means.visited.mean(),
                                    mean_travel_minutes_difference=means.travel_minutes.mean(),
                                    mean_waiting_minutes_difference=means.waiting_minutes.mean(),
                                    hybrid_carried=int(h.carried.sum()),baseline_carried=int(b.carried.sum())))
    pd.DataFrame(comparisons).to_csv(root/"paired_subset_summary.csv",index=False)
    exact=seeds[seeds["size"].eq(6)&seeds.kind.eq("calls")].copy()
    if len(exact):
        absolute=exact.optimum-exact.utility
        assert (absolute>=-EPS).all()
        exact["gap_percent"]=np.where(absolute.abs()<=EPS,0,100*absolute/exact.optimum)
        exact["optimal"]=exact.gap_percent.eq(0)
        exact.groupby(["profile","method","checkpoint"]).agg(
            n=("seed","size"), exact_hits=("optimal","sum"), mean_gap_percent=("gap_percent","mean"),
            median_gap_percent=("gap_percent","median"), max_gap_percent=("gap_percent","max"),
            carried=("carried","sum"),
        ).reset_index().to_csv(root/"matched_exact_gaps.csv",index=False)


if __name__=="__main__":
    main()
