"""Validate a complete paired run and summarize checkpoint differences."""
import argparse
from bisect import bisect_right
import csv
import json
from collections import Counter
from itertools import product
from math import isclose
from pathlib import Path

import numpy as np


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(hybrid, ga, kind, limit, profile):
    diffs = np.array([h["utility"] - g["utility"] for h, g in zip(hybrid, ga)
                      if h["utility"] is not None and g["utility"] is not None])
    delta = dict(mean_difference=None, ci95_low=None, ci95_high=None, wins=None, ties=None, losses=None)
    if len(diffs):
        rng = np.random.default_rng(20261215)
        low, high = np.quantile(rng.choice(diffs, (50000, len(diffs))).mean(axis=1), [0.025, 0.975])
        delta.update(mean_difference=diffs.mean(), ci95_low=low, ci95_high=high,
                     wins=int((diffs > 1e-9).sum()), ties=int((abs(diffs) <= 1e-9).sum()),
                     losses=int((diffs < -1e-9).sum()))
    complete = [(h["utility"], g["utility"]) for h, g in zip(hybrid, ga)
                if h["utility"] is not None and g["utility"] is not None]
    return dict(profile=profile, checkpoint_type=kind, limit=limit,
                n_pairs=len(diffs), n_expected=len(hybrid),
                hybrid_mean=np.mean([h for h, _ in complete]) if complete else None,
                ga_mean=np.mean([g for _, g in complete]) if complete else None,
                **delta,
                hybrid_ended_early=sum(h["ended_before_limit"] for h in hybrid),
                ga_ended_early=sum(g["ended_before_limit"] for g in ga))


def after_initialization(row, budget):
    phases = row["phase_calls"]
    init_calls = phases.get("greedy_construction", 0) + phases.get("initial_population", 0)
    total_limit = init_calls + budget
    trace = row["incumbent_improvements"]
    idx = bisect_right([p["call"] for p in trace], total_limit) - 1
    return {"utility": trace[idx]["utility"] if idx >= 0 else None,
            "ended_before_limit": row["evaluator_calls"] < total_limit}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    root = args.results
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    source = [json.loads(line) for line in (root / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    runs = {(r["profile"], r["seed"], r["method"]): r for r in source}
    profiles, seeds, methods = (manifest[k] for k in ("profiles", "seeds", "methods"))
    expected = set(product(profiles, seeds, methods))
    if len(runs) != len(source) or set(runs) != expected:
        raise ValueError("Incomplete or duplicated run records")
    phase_names = ("greedy_construction", "initial_population", "population_search",
                   "offspring_refinement", "final_refinement")
    for row in source:
        assert sum(row["phase_calls"].values()) == row["evaluator_calls"]
        assert not set(row["phase_calls"]).difference(phase_names)
    checkpoints, phase_rows = [], []
    for profile in profiles:
        for kind, values in (("calls", manifest["call_checkpoints"]), ("time", manifest["time_checkpoints_s"])):
            key = "call_checkpoints" if kind == "calls" else "time_checkpoints"
            for idx, limit in enumerate(values):
                ga = [runs[profile, seed, "GA"][key][idx] for seed in seeds]
                hybrid = [runs[profile, seed, "LSV_GS"][key][idx] for seed in seeds]
                assert all(h["limit"] == g["limit"] == limit for h, g in zip(hybrid, ga))
                checkpoints.append(compare(hybrid, ga, kind, limit, profile))
        for seed in seeds:
            hy, ga = (runs[profile, seed, method] for method in ("LSV_GS", "GA"))
            assert {hy["order"], ga["order"]} == {1, 2}
            assert isclose(hy["initial_population_utility"], ga["initial_population_utility"], abs_tol=1e-9)
            for phase in ("greedy_construction", "initial_population"):
                assert hy["phase_calls"].get(phase, 0) == ga["phase_calls"].get(phase, 0)
        for limit in (100, 200, 300, 400):
            hybrid = [after_initialization(runs[profile, seed, "LSV_GS"], limit) for seed in seeds]
            ga = [after_initialization(runs[profile, seed, "GA"], limit) for seed in seeds]
            checkpoints.append(compare(hybrid, ga, "calls_after_initialization", limit, profile))
        for method in methods:
            rows = [runs[profile, seed, method] for seed in seeds]
            phase_rows.append(dict(
                profile=profile, method=method, n=len(rows),
                mean_runtime_s=np.mean([r["elapsed_seconds"] for r in rows]),
                mean_total_calls=np.mean([r["evaluator_calls"] for r in rows]),
                mean_returned_utility=np.mean([r["returned_utility"] for r in rows]),
                mean_best_evaluated_utility=np.mean([r["best_evaluated_utility"] for r in rows]),
                stop_reasons=json.dumps(Counter(r["stop_reason"] for r in rows)),
                **{p: np.mean([r["phase_calls"].get(p, 0) for r in rows]) for p in phase_names},
            ))
    write_csv(root / "matched_summary.csv", checkpoints)
    write_csv(root / "phase_summary.csv", phase_rows)
    for r in checkpoints:
        if r["limit"] in (16000, 400, 1, 2):
            print(r)


if __name__ == "__main__":
    main()
