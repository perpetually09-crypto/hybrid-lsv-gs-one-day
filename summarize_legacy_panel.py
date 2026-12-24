"""Describe the original ten methods' common-call and elapsed-time profiles."""
from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path
import pandas as pd


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    root=parser.parse_args().results
    m=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    records=[json.loads(line) for line in (root/"results.jsonl").read_text(encoding="utf-8").splitlines()]
    listed={(r["profile"],r["method"],r["seed"]) for r in records}
    assert len(records)==len(listed) and listed==set(product(m["profiles"],m["methods"],m["seeds"]))
    points=[]
    times=[]
    for row in records:
        key={k:row[k] for k in ("profile","method","seed")}
        assert sum(row["phases"].values())==row["calls"]
        times.append(dict(**key,seconds=row["elapsed_s"],total_calls=row["calls"],
                          **{phase:row["phases"].get(phase,0) for phase in
                             ("initialization","search","offspring_refinement","final_refinement")}))
        for axis in ("call","time"):
            for checkpoint,pt in row[axis+"_checkpoints"].items():
                points.append(dict(**key,axis=axis,checkpoint=float(checkpoint),utility=pt["utility"],
                                   actual_calls=pt["actual"],carried=pt["carried"]))
    points=pd.DataFrame(points)
    points.to_csv(root/"panel_checkpoints_by_seed.csv",index=False)
    points.groupby(["profile","method","axis","checkpoint"]).agg(
        n_available=("utility","count"),mean_utility=("utility","mean"),mean_actual_calls=("actual_calls","mean"),
        carried=("carried","sum")).reset_index().to_csv(root/"panel_checkpoint_summary.csv",index=False)
    pd.DataFrame(times).groupby(["profile","method"]).mean(numeric_only=True).drop(
        columns="seed").reset_index().to_csv(root/"panel_phase_summary.csv",index=False)


if __name__=="__main__":
    main()
