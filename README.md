# Hybrid LSV-GS for one-day tourist itinerary optimization

Python implementation and experiment scripts for the Hybrid Large Structural Variation Guided Search study. The repository contains Hybrid LSV-GS, baseline solvers, the common itinerary evaluator, and scripts for the primary comparison, ablation, sensitivity, and exact benchmarks.

## Setup

Use Python 3.12. From the repository root, install the dependencies:

```sh
python -m pip install -r requirements.txt
```

The coded Excel workbook is distributed separately in the editorial and peer-review replication package. To reproduce the reported experiments, place `Itinerary_One_Day_Data.xlsx` from that package in `locked_source/`. Keep the original filename. The public repository contains the source code and run instructions.

## Run the experiments

Use the command below to check the setup on one profile and one seed. The smoke test uses a separate output folder.

```sh
python run_reviewer.py main --mode smoke --output SMOKE_ONE_DAY_RESULTS
```

Run the primary experiment and the original ablation and sensitivity analyses in this order:

```sh
python run_reviewer.py main --mode full
python run_reviewer.py original-supplement --mode full
```

These two commands use the default output directory `locked_source/FINAL_ONE_DAY_RESULTS/`. The full primary comparison uses four profiles and 30 seeds per method. Start with a fresh output directory to reproduce the full sequence of runs. Measured elapsed times depend on the machine, and the observed evaluator-call counts in the nominal-budget experiments depend on initialization cache state.

## Additional analyses

Pass a fresh output directory to each benchmark command. Run the corresponding summary script on that directory.

| Analysis | Run command | Summary command |
| --- | --- | --- |
| Matched effort vs. GA | `python run_reviewer.py matched-ga --out results/matched-ga` | `python summarize_effort.py results/matched-ga` |
| Matched effort vs. itinerary ILS | `python run_reviewer.py matched-itinerary-ils --out results/matched-ils` | `python summarize_comparison.py results/matched-ils` |
| Matched-effort ablation | `python run_reviewer.py matched-ablation --out results/ablation` | `python summarize_ablation.py results/ablation` |
| Stratified subsets and exact benchmarks | `python run_reviewer.py size-exact --out results/size-exact` | `python summarize_size_quality.py results/size-exact` |
| Matched effort on stratified subsets | `python run_reviewer.py matched-subsets --instances results/size-exact/results.jsonl --out results/subsets` | `python summarize_subset.py results/subsets` |
| Evaluator-call phase audit | `python run_reviewer.py legacy-panel --out results/legacy-panel` | `python summarize_legacy_panel.py results/legacy-panel` |
| Utility sensitivity | `python run_reviewer.py utility-sensitivity --out results/utility` | `python summarize_utility_sensitivity.py results/utility` |

After the full primary experiment, regenerate the statistical comparison and convergence figure:

```sh
python run_reviewer.py statistics --out results/statistics
python run_reviewer.py convergence --out results/convergence
```

Use `python run_reviewer.py --help` to see the available commands.
