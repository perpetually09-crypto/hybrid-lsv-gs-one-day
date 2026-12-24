"""Separate the gap to the recommended-duration domain from the full-model gap."""
import argparse
import csv
import json
from pathlib import Path
from run_size_quality import load_source, restrict


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path(__file__).parent/"locked_source")
    parser.add_argument("--instances",type=Path,required=True, help="results.jsonl from run_size_quality.py")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    full=load_source(args.source.resolve())
    from experience.base_utility import build_profile_utilities
    from experience.model_m4 import recommended_duration
    from exact_one_day import solve_exact

    rows=[]
    for x in map(json.loads,args.instances.read_text(encoding="utf-8").splitlines()):
        if x["experiment"]!="exact":
            continue
        ids=x["attraction_ids"]
        p=restrict(full,ids)
        profile=x["profile"]
        u=build_profile_utilities(full,profile)
        optimum=solve_exact(p,u,profile,recommended_only=True)
        fixed=optimum["optimum"]
        joint=x["exact"]["optimum"]
        assert fixed<=joint+1e-9
        for r in x["runs"]:
            assert all(duration==recommended_duration(p.nodes[node]) for node,duration in r["route"])
            assert r["utility"]<=fixed+1e-9
        rows.append(dict(profile=profile,instance=x["replicate"],full_model_optimum=joint,
                         recommended_duration_optimum=fixed,recommended_duration_route=optimum["optimum_route"],
                         mean_hybrid=sum(r["utility"] for r in x["runs"])/len(x["runs"]),
                         search_gap_percent=max(0,100*(fixed-max(r["utility"] for r in x["runs"]))/fixed),
                         duration_restriction_gap_percent=max(0,100*(joint-fixed)/joint)))
    with args.out.open("w",newline="",encoding="utf-8-sig") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
