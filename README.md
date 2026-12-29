# From Uncertainty to Intervention: Risk Prediction, Rollback Value, and Feedback Timing in LLM Code Generation

This repository contains the data and Python scripts used to check the main results of our study. The scripts work from recorded scores, decisions, and test outcomes. They do not generate new programs or rerun the benchmarks.

## Quick start

Run these commands from the repository root with Python 3.12. We tested the scripts with Python 3.12.4 and NumPy 2.2.6. Once the dependencies are installed, you can run the analysis offline without a GPU or API keys.

```sh
python -m pip install -r requirements.txt
python -B reproduce.py --verify --bootstrap --output replay.json
python -B check_report.py replay.json
```

The first script checks the files against `SHA256SUMS` and saves the results to `replay.json`. The second compares them with [expected/results.json](expected/results.json).

For a quick run, omit `--bootstrap` and skip the final comparison. This skips only the RQ1 replacement bootstrap. Keep LF line endings so the file checks pass.

## Results

| Research question | What the script checks | Expected result |
|---|---|---|
| RQ1 · failure detection and selection | Check failure rankings before and after public testing, then replay candidate replacement on 25% of tasks using fresh samples from the same tasks | All 390 AUROCs match the paper to three decimal places. After adjustment, ranking within public-test groups improves selection in 2 of 6 comparisons on normalized code and 0 of 6 on raw code |
| RQ2 · allocation of additional tests | Fit both ridge models on the development set and replay their test allocations on the same candidate pools | 191 of 765 tasks per model and policy. Of 3,825 pairs, 578 change allocation, 47 change submission, 10 improve and 6 regress. Net +0.105 pp, 95% interval [−0.078, +0.288] |
| RQ3 · response to a failed assertion | Pair the four modes by task, model and seed, then compare Observe with Immediate on normalized submissions | +14.66 pp [10.06, 19.68] across 116 MBPP tasks |
| RQ4 · restart location | Check 960 online runs and compare entropy-based and latest-point rollback at 388 recorded first failures | 484 vs 480 successful continuations out of 1,552 per rule. Difference +0.26 pp [−1.22, 1.44] |

All differences are in percentage points (pp). The 3.56 pp gain from probe-guided rollback comes from a separate experiment. We include its 30 group summaries and model comparisons, but the individual probe trials are unavailable. For the matched-state experiments, the scripts check the reported counts and differences. The summaries alone cannot recover individual branches or their confidence intervals.

## Files

- `data/` contains the recorded observations and counts. [DATA.md](DATA.md) explains the fields, sample sizes, and missing data.
- `reproduce.py` runs the analysis. `allocation.py` handles candidate replacement and bootstrapping. `diagnostics.py` runs additional checks.
- `reported/` contains 58 tables from the study for reference. [TABLES.md](TABLES.md) maps the 23 compact supplement tables to the detailed results.
- `supplements/` contains three LaTeX files. Each compiles separately with IEEEtran.
- `reference/` contains selected scoring and tracing functions for readers who want to inspect the implementation. The replay scripts run without them.
