"""Validate the paired ablation and rebuild the result tables."""
from argparse import ArgumentParser
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

CONTRASTS = (
    ("FULL", "ADAPTIVE"),
    ("ADAPTIVE", "FIXED_INTENSITY"),
    ("ADAPTIVE", "UNIFORM_OPERATOR"),
    ("ADAPTIVE", "STRUCTURAL_OFF"),
)
EPS = 1e-9


def write(path, items):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)


def compare(profile, checkpoint, a, b, pairs):
    difference = np.asarray([x["utility"] - y["utility"] for x, y in pairs])
    clean = np.where(abs(difference) <= EPS, 0.0, difference)
    rng = np.random.default_rng(20261215)
    boot = rng.choice(difference, (50000, len(difference)), replace=True).mean(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    p = float(wilcoxon(clean).pvalue) if np.any(clean) else 1.0
    return dict(
        profile=profile, search_calls=checkpoint, method=a, reference=b, n=len(difference),
        mean_method=np.mean([x["utility"] for x, _ in pairs]),
        mean_reference=np.mean([y["utility"] for _, y in pairs]),
        difference=np.mean(difference), ci_low=low, ci_high=high, p_raw=p, p_holm_primary=None,
        wins=int(np.count_nonzero(clean > 0)), ties=int(np.count_nonzero(clean == 0)),
        losses=int(np.count_nonzero(clean < 0)),
        ended_early_method=sum(x["ended_before_limit"] for x, _ in pairs),
        ended_early_reference=sum(y["ended_before_limit"] for _, y in pairs),
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    root = parser.parse_args().results
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    with (root / "runs.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            row.pop("decisions")
            rows.append(row)
    profiles, seeds, variants, checkpoints = [manifest[k] for k in ("profiles", "seeds", "variants", "checkpoints")]
    lookup = {(r["profile"], r["seed"], r["variant"]): r for r in rows}
    assert len(rows) == len(lookup) and set(lookup) == set(product(profiles, seeds, variants))
    effects, phases, operators = [], [], []
    for profile in profiles:
        for seed in seeds:
            block = [lookup[profile, seed, variant] for variant in variants]
            assert len({r["initialization_calls"] for r in block}) == 1
            assert len({r["initial_population_utility"] for r in block}) == 1
            assert all(r["search_calls"] == sum(r["search_phases"].values()) for r in block)
        for index, checkpoint in enumerate(checkpoints):
            for a, b in CONTRASTS:
                pairs = [(lookup[profile, seed, a]["checkpoints"][index],
                          lookup[profile, seed, b]["checkpoints"][index]) for seed in seeds]
                assert all(x["total_call_limit"] == y["total_call_limit"] for x, y in pairs)
                effects.append(compare(profile, checkpoint, a, b, pairs))
        for variant in variants:
            subset = [lookup[profile, seed, variant] for seed in seeds]
            phases.append(dict(profile=profile, variant=variant, n=len(subset),
                initialization_calls=np.mean([r["initialization_calls"] for r in subset]),
                **{p: np.mean([r["search_phases"].get(p, 0) for r in subset])
                   for p in ("population_search", "offspring_refinement", "final_refinement")},
                **{p+"_rounds": np.mean([r["refinement_rounds"][p] for r in subset])
                   for p in ("offspring", "final")},
                final_observed_utility=np.mean([r["best_evaluated_utility"] for r in subset]),
                final_returned_utility=np.mean([r["returned_utility"] for r in subset]),
            ))
            for index, operator in enumerate(subset[0]["operators"]):
                counters = {key: sum(r["operators"][index][key] for r in subset)
                            for key in operator if key != "operator"}
                operators.append(dict(profile=profile, variant=variant, operator=operator["operator"],
                                      n=len(subset), **counters))
    primary = sorted((r for r in effects if r["search_calls"] == manifest["primary_search_checkpoint"]),
                     key=lambda r: r["p_raw"])
    previous = 0.0
    for i, row in enumerate(primary):
        assert row["ended_early_method"] == row["ended_early_reference"] == 0
        previous = min(1.0, max(previous, row["p_raw"] * (len(primary) - i)))
        row["p_holm_primary"] = previous
    write(root / "matched_contrasts.csv", effects)
    write(root / "phase_summary.csv", phases)
    write(root / "operator_summary.csv", operators)


if __name__ == "__main__":
    main()
