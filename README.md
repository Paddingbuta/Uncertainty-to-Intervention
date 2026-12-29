# From Uncertainty to Intervention: Risk Prediction, Rollback Value, and Feedback Timing in LLM Code Generation

Offline analysis artifact · TSE manuscript · candidate release

This archive reproduces selected estimates from recorded scores, actions and outcomes. It also contains published aggregates. It does not regenerate programs or execute tests. The analysis needs no GPU, model credentials or network access after dependency installation.

## Quick start

Run in the unzipped directory with Python 3.12. The tested environment used CPython 3.12.4 and NumPy 2.2.6. A fresh virtual environment is recommended.

```sh
python -m pip install -r requirements.txt
python -B reproduce.py --verify --bootstrap --output replay.json
```

Omit `--bootstrap` for a faster check that skips the RQ1 replacement bootstrap. Other interval checks run in both modes. A nonzero exit indicates an error. Review `replay.json` for full-precision estimates. `--verify` checks the SHA-256 digest of every listed input and source file before analysis. Use the original archive or preserve LF endings when cloning.

## What can be checked

| Question | Computation from recorded observations | Expected result |
|---|---|---|
| RQ1 · failure detection and selection | Rank first-candidate failures, compare with the manuscript matrix, restrict to public passes, and replay a quarter-budget replacement policy on independent draws of the same tasks | 390 AUROCs agree at three decimals. With bootstrap, 2 of 6 adjusted intervals favor within-stratum ranking on normalized code and 0 of 6 on raw code |
| RQ2 · allocation of additional tests | Refit the two development-only ridge models, recover the original task allocations, then score the fixed candidate pools | 191 of 765 tasks per model and policy. Of 3,825 pairs, 578 change allocation, 47 change submission, 10 improve and 6 regress. Net +0.105 pp, 95% interval [−0.078, +0.288] |
| RQ3 · response to a failed assertion | Pair the four modes by task, model and seed, then compare Observe with Immediate on normalized submissions | +14.66 pp [10.06, 19.68] across 116 MBPP tasks |
| RQ4 · restart location | Recount 960 online runs and compare the entropy and latest-position rules at 388 saved first events | 484 vs 480 successful continuations out of 1,552 per rule. Difference +0.26 pp [−1.22, 1.44] |

The local probe-guided gain of +3.56 pp uses a different experiment from the RQ4 entropy replay. The local study includes 30 group summaries and archived model contrasts. The underlying trial-level probes are unavailable. The matched-state extensions provide aggregate counts and published intervals. The script checks arithmetic for the raw and normalized contrasts and sums the branch changes. It cannot reconstruct individual branches or their intervals.

## Results and coverage

The full replay checks 390 AUROC cells, the 20,160-program allocation study, the BigCodeBench ridge fits and routes, 2,784 MBPP timing observations, 8,960 delayed-rollback observations and 960 online restart runs. For every model omission on HumanEval it recomputes the means of family medians. It checks the three 60-task MBPP cohorts for overlap.

The expected report is in [expected/results.json](expected/results.json). Run `python -B check_report.py replay.json` after the full command above to compare all values with numeric tolerance. The [table map](TABLES.md) links the 23 compact supplement tables to the extended evidence. See [DATA.md](DATA.md) for denominators, endpoints and missing data.

## Contents

- `data/` contains the observations and aggregate counts described in [DATA.md](DATA.md).
- `reproduce.py` implements the offline analysis. `allocation.py` contains the replacement policy and its paired task bootstrap.
- `reported/` transcribes 58 supplementary tables in three groups. Each directory has an index with captions. Table numbering restarts within each group. Mathematical cells may contain LaTeX. These are reporting references, not independent validation data.
- `diagnostics.py` checks family rankings, recorded test times, random allocation, deferral, and cohort membership.
- `supplements/` contains three independent LaTeX files using IEEEtran. Each compiles on its own.
- `reference/` contains selected scoring functions and a public-return tracing hook. These excerpts require external inputs or callbacks and are outside the replay path. Never execute generated programs on a host machine.

## Scope and reuse

The released fields omit prompts, tests, generated source, weights, token distributions, raw execution traces and machine configuration. The replay starts at recorded observations. Benchmark task IDs link to [MBPP](https://github.com/google-research/google-research/tree/master/mbpp), [HumanEval](https://github.com/openai/human-eval), [EvalPlus](https://github.com/evalplus/evalplus) and [BigCodeBench](https://github.com/bigcode-project/bigcodebench). It cannot validate the original generator, sandbox, or benchmark labels. The sealed split refers to the original study. Its labels are now visible here and cannot serve as a fresh blind test.

This is a local release candidate. No redistribution license has been selected. Confirm the rights to release the code and derived records before publication.
