# Evidence map

Files in reported/ keep the original identifiers of the 58 extended tables. Each folder has an index.csv with captions and row counts. Numbers below follow the compressed supplements. A slash joins two source tables. The data in the extended tables are reference values. Recalculation uses data/ and the Python scripts.

| Compact supplement | Table numbers in order | Corresponding extended files or computed result |
| --- | --- | --- |
| RQ1 | 1, 2, 3, 4 | RQ1 tables 17, 02, 03, 04 |
| RQ1 | 5 | results.json → rq1.family_means, dataset HumanEval, scope All |
| RQ1 | 6, 7, 8 | RQ1 tables 16, 14, 15 |
| Timing and Cost | 1, 2, 3, 4, 5 | Timing-and-Cost tables 07, 02, 06, 01, 04 |
| Timing and Cost | 6 | results.json → sensitivity.deferral for rates. Timing-and-Cost tables 08–11 contain the policy contrasts |
| Timing and Cost | 7 | Timing-and-Cost table 05 |
| Decision Chain | 1, 2, 3, 4, 5, 6 | Decision-Chain tables 01, 04, 09, 10, 14, 15 |
| Decision Chain | 7, 8 | Decision-Chain tables 16/17, 20/21. Raw and normalized columns share the same task cohort |

The RQ1 primary HumanEval endpoint requires both Base and Plus. The historical Plus-only matrix in RQ1 table 18 uses a different endpoint. For allocation the primary interval uses 10,000 resamples with frozen routes. Timing-and-Cost table 14 is a separate 5,000-draw learner diagnostic. References to earlier table numbers in archived captions follow their original numbering.

The primary MBPP timing and local restart studies use different initial conditions. The MBPP timing advantage of 14.66 percentage points concerns the response to a partial assertion. The local restart estimate of 3.56 points concerns the next check. The online entropy comparison concerns another rule and different MBPP tasks.
