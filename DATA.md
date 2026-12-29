# Data and replay notes

All paths below are relative to `data/`. CSV files use UTF-8, headers and decimal points. A task may recur across runs. Task IDs are scoped to a benchmark. Analyze each experiment separately. Binary pass flags use 1 for pass and 0 for no recorded pass. NLL means negative log likelihood. Differences in pass rates are reported in percentage points (pp).

## RQ1

- `rq1/scores.csv` has one row per dataset, model, task and generation seed. Each represents six candidates. There are 5,640 rows covering MBPP (400 tasks) and HumanEval (164 tasks), five models and two seeds. `first_pass` and `selected_pass` refer to the first program and the public-test + NLL selection. `first_public` records the public result. Blank `selected_public` on HumanEval is unavailable. Candidate indices start at zero.
- `rq1/published_auc.csv` maps the 39 score columns to table labels and the printed AUROCs. Failure is positive and ties receive half credit. Seven length-adjusted variants use unlabeled calibration tasks retained in evaluation. Their rankings are descriptive. See `../reported/RQ1/score-definitions.csv` and `score-conventions.txt`.
- `rq1/eligible_humaneval.json` separates 160 tasks with usable public checks from the 69-task nonoverlap subset. The 164-task matrix uses all tasks. The conditional analysis restricts the usable subset to public passes.
- `rq1/replacement.csv` represents 3,360 new pools (20,160 programs) on 400 MBPP and 160 HumanEval tasks for three models. Each pool is scored twice, once raw and once normalized. `clean` denotes the nonoverlap subset (288 and 69 tasks), independently of code normalization. `y0` is the first result and `y1` is the result after selection. `risk_count` counts disagreements with the first program. The public-first policy uses `public_fail` as its first key.
- The replacement `seed` field encodes 100 times the generation seed plus the allocation group. The quota is the floor of 25% within each group and seed. Uniform averaging at the cutoff gives fractional expected counts. Resampling draws paired tasks 2,000 times (seed 20261217), recomputes quotas, and uses two-sided percentile bounds adjusted over six contrasts per endpoint.

## RQ2

- `rq2/development.csv` contains 1,613 model–task rows over 328 development tasks. `gain` is the change in the held-out binary result from buying suite B. Columns x0–5 are NLL, x6–11 are token counts divided by 1,024, x12–17 are suite A passes and x18–23 are suite A errors. Each block follows candidate order. x24–28 contain the population standard deviations of NLL and scaled length, binary entropy of A pass in nats, fraction matching the first A flag, and modal A fraction.
- `rq2/candidates.csv` contains six ordered candidates per model–task pair for five models and 765 sealed tasks. A and B are public test suites. `heldout` supplies the primary endpoint. B outcomes are used only in the branch that purchases B. `B_seconds` is recorded runtime. The quota fixes purchases, not elapsed seconds.
- `rq2/frozen_routes.csv` records the initial choice and the two original purchase decisions and predicted scores. E uses 24 features and EU adds the five summaries. Standardization uses development rows. Ridge regression has unit penalty, an unpenalized intercept and equal total weight per task. Each model buys B on its top 191 tasks. The replay verifies the exact task sets. It resamples 765 tasks with all five models together 10,000 times (seed 20261203) with routes fixed.
- `evaluation_failure` flags 90 of 22,950 records. `failure_reason` distinguishes 75 unresolved timeouts from 15 missing harness results. The original pipeline codes B and held-out non-results as zero. A is separately recorded. Among the 62 affected pools, the policies differ on eight purchase decisions and return the same candidate in all 62. Each policy selects ten flagged records. This accounting describes the frozen rules only. Outcomes of successful reruns are unknown.

## RQ3

`rq3/mbpp_timing.csv` covers 116 tasks, Qwen3B and CodeLlama7B, three seeds and four modes. `statement_call_only` executes a call. `statement_assert_observe` records failure and continues. `statement_assert` rolls back immediately. `function_complete` checks at completion. `passed` is the normalized submission outcome. Token counts and seconds are logged per run. The pooled Observe minus Immediate interval uses 10,000 paired task draws (seed 20261129).

## RQ4

- `rq4/online.csv` has two 60-task cohorts, two models, two seeds and two policies. Raw and normalized outcomes retain unavailable flags. Missing audit results count as nonpasses. `runner` records the original runner outcome.
- `rq4/first_event.csv` records 388 first events from 119 tasks. The three line fields encode restart choices. Success counts range from zero to four. The entropy vs latest replay resamples tasks 10,000 times (seed 20261227).
- `rq4/local_summary.csv` reports the separate controller-triggered recovery analysis with two or four probes per position. Its intervals are transcribed. The online comparison uses eight probes and different seeds.

## Matched-state extensions

`matched/contrasts.csv` (raw) and `matched/normalized.csv` each contain 24 timing and 16 restart comparisons. The sign is left minus right. Rescues are left-only passes and harms are right-only passes. `low` and `high` are archived family-adjusted bounds in pp. A missing bound or degenerate all-zero contrast does not establish equivalence. `statement_assert_ready` requires an observed explicit return before allowing rollback. `matched/changes.csv` aggregates changes in restart position, raw source and raw grade across 2,184 pairs. These are distinct from the earlier deterministic replay.

## Additional records and diagnostics

- `rq3/deferral.csv` contains 8,960 controller runs checked against their paired audit records using source hashes. Each model, dataset, seed and task has four modes. The two models are CodeLlama7B and Qwen7B Instruct. The 400 MBPP and 160 HumanEval tasks per model each have two seeds. The clean flag uses the timing subsets of 312 and 69 tasks. It is distinct from the RQ1 flag. `checks` counts public checks, `tokens` records generated tokens, `stop` records termination, `runner` is the controller grade and `raw` and `normalized` are audit grades. Modes statement_assert, statement_assert_observe, statement_assert_defer and function_complete denote immediate, observe, wait and at-end. The 1,215 raw-to-normalized gains are countable here. Attribution of individual failures to parse errors requires the original code.
- `rq4/local_groups.json` supplies 60 MBPP task IDs, five seeds, two probe budgets, group summary statistics and model-level selector contrasts. The contrast arrays use fractions followed by the number of task clusters. The display CSV uses percentage points. Group averages do not recover the individual event data or the original cluster bootstrap. This local study has no shared task IDs with either online cohort.
- `rq1.family_means` in the output averages within-model family medians, giving each included model equal weight. The null omission uses all five models. All other rows are descriptive leave-one-model-out checks. `mbpp_full_clean` compares full and retained functional-set AUROC using task membership only from the replacement study.
- `rq2.recorded_time` sums nonmissing B seconds for selected tasks. Missing timings are counted separately. The random policy uses the exact inclusion probability 191/765. The assigned policy and the held-out labels are fixed throughout this calculation.
- The Qwen7B Instruct 44/252 result is a check of paired aggregate counts. The 1.88 and 2.19 pp gains compare two policies from the prompt on 160 HumanEval tasks. The latter estimates cannot be reconstructed from the 252 matched branches.
