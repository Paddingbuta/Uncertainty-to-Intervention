"""Sensitivity analyses for the shortened TSE submission. All inputs are local."""
from collections import Counter
from statistics import mean, median
import json
import numpy as np

FAMILIES = {
    'Token': [*range(1, 10), 33],
    'Source code': [10, 11, 20],
    'Hidden state': [22, 23, 24, 30],
    'Execution': [*range(12, 20), 21, *range(25, 30), *range(34, 40)],
    'Multiview': [31, 32],
}


def robustness(read, group, auc, check, data):
    ids = sorted(i for indexes in FAMILIES.values() for i in indexes)
    check(ids == list(range(1, 40)), "Each measure must have one family")
    catalog = group(read("rq1/published_auc.csv"), "dataset")
    replacement = read("rq1/replacement.csv")
    clean = {r["task"] for r in replacement if r["dataset"] == "MBPP" and r["clean"] == "True"}
    usable = set(json.loads((data / "rq1/eligible_humaneval.json").read_text())["usable160"])
    check(len(clean) == 288 and len(usable) == 160, "Integrity subsets")
    cells, leave_out, integrity = [], [], {}
    for (dataset, model), block in sorted(group(read("rq1/scores.csv"), "dataset", "model").items()):
        scores = [r["metric"] for r in catalog[dataset,]]
        check(len(scores) == 39 and scores[25] == "first_functional_set_uncertainty", "Measure order")
        passed = np.array([int(r["first_pass"]) for r in block], dtype=bool)
        if dataset == "MBPP":
            mask = np.array([r["task"] in clean for r in block])
            check(mask.sum() == 576, "MBPP exclusion size")
            u = np.array([float(r[scores[25]]) for r in block])
            integrity[model] = [auc(u, ~passed), auc(u[mask], ~passed[mask])]
        public = np.array([r['first_public'] == '1' and
                           (dataset == "MBPP" or r["task"] in usable) for r in block])
        for scope, mask in (("All", np.ones(len(block), bool)), ("Pass", public)):
            row = dict(dataset=dataset, model=model, scope=scope, trials=int(mask.sum()),
                       successes=int(passed[mask].sum()))
            for family, indices in FAMILIES.items():
                values = []
                for i in indices:
                    x = np.array([float(r[scores[i-1]]) for r in block])
                    values.append(auc(x[mask], ~passed[mask]))
                row[family] = median(values)
            cells.append(row)
    for (dataset, scope), rows in group(cells, "dataset", "scope").items():
        check(len(rows) == 5, "Expected five models")
        for omit in [None] + [r["model"] for r in rows]:
            subset = [r for r in rows if r["model"] != omit]
            result = {f: mean(r[f] for r in subset) for f in FAMILIES}
            leave_out.append(dict(dataset=dataset, scope=scope, omitted=omit, **result))
    he = [r for r in leave_out if r["scope"] == "All" and r["dataset"] == "HumanEval"]
    for row in he:
        gap = row["Execution"] - row["Multiview"]
        check((gap < 0) == (row["omitted"] == "codellama7b"), "Leave-one-model-out ordering")
        if row["omitted"] in (None, "codellama7b"):
            ref = [.755, .760] if row["omitted"] else [.731, .659]
            check([round(row[f], 3) for f in ("Execution", "Multiview")] == ref, "Family averages")
    check(max(abs(round(a, 3)-round(b, 3)) for a, b in integrity.values()) < .01201, "MBPP AUROC")
    print("RQ1  Family medians and all five leave-one-model-out summaries checked")
    return dict(per_model=cells, family_means=leave_out, mbpp_full_clean=integrity)


def allocation_diagnostics(read, group, auc, check):
    dev = read("rq2/development.csv")
    informative = [r for r in dev if int(r["gain"]) != 0]
    check(len(informative) == 52 and len({r["task"] for r in informative}) == 45, "Development signal")
    routes = group(read("rq2/frozen_routes.csv"), "model")
    pools = group(read("rq2/candidates.csv"), "model", "task")
    elapsed, predictions, differences = [], [], []
    unmeasured = Counter()
    for (model,), block in sorted(routes.items()):
        risk, failure, rescue = [], [], []
        for r in block:
            pool = pools[model, r["task"]]
            eligible = [p for p in pool if int(p["A"])] or pool
            survivors = [p for p in eligible if int(p["B"])]
            order = lambda p: (float(p["nll"]), int(p["idx"]))
            first = min(eligible, key=order)
            second = min(survivors or [first], key=order)
            y, z = int(first["heldout"]), int(second["heldout"])
            risk.append(sum(1-int(p["A"]) for p in pool))
            failure.append(y == 0)
            rescue.append(z > y)
            differences.append((int(r["EU"])-191/765)*(z-y))
        predictions.append(dict(model=model, failure_auc=auc(risk, failure), rescue_auc=auc(risk, rescue)))
        for policy in ("E", "EU"):
            v = [p["B_seconds"] for r in block if int(r[policy]) for p in pools[model, r["task"]]]
            check(len(v) == 1146, "Test-call quota")
            unmeasured[policy] += v.count("")
            elapsed.append(dict(model=model, arm=policy, missing=v.count(""),
                                recorded_seconds=sum(float(x) for x in v if x)))
    check(unmeasured == {"E": 9, "EU": 7}, "Timing gaps")
    check(sum(r["rescue_auc"] < .5 for r in predictions) == 4, "Rescue ranking")
    check(round(100 * mean(differences), 3) == .040, "Expected random allocation")
    print("RQ2  Allocation time, rescue ranking and random-policy expectation checked")
    return dict(recorded_time=elapsed, ranking=predictions, EU_minus_random_pp=100*mean(differences))


def timing_and_branches(read, group, check, data):
    rows = read("rq3/deferral.csv")
    keys = group(rows, "dataset", "model", "seed", "task")
    check(len(rows) == 8960 and len(keys) == 2240 and
          all(len({r['mode'] for r in rs}) == 4 for rs in keys.values()), "Deferral pairs")
    flips = Counter(int(r["normalized"])-int(r["raw"]) for r in rows)
    check((flips[1], flips[-1]) == (1215, 0), "Cleanup effects")
    audit, timing = [], []
    for name, block in sorted(group(rows, "dataset", "model", "mode").items()):
        for scope, use in (("all", block), ("clean", [r for r in block if int(r["clean"])])):
            n = (800 if name[0] == "MBPP" else 320) if scope == "all" else (624 if name[0] == "MBPP" else 138)
            check(len(use) == n, "Deferral sample size")
            audit.append(dict(dataset=name[0], model=name[1], mode=name[2], scope=scope, n=n,
                              raw_pct=100*mean(int(r["raw"]) for r in use),
                              normalized_pct=100*mean(int(r["normalized"]) for r in use)))
    for (model, mode), block in sorted(group(read("rq3/mbpp_timing.csv"), "model", "mode").items()):
        timing.append(dict(model=model, mode=mode, tokens=mean(int(r["tokens"]) for r in block),
                           seconds=mean(float(r["seconds"]) for r in block)))
    local = json.loads((data / "rq4/local_groups.json").read_text())
    cohorts = {"local": set(local["task_ids"])}
    for row in read("rq4/online.csv"):
        cohorts.setdefault(row["cohort"], set()).add(int(row["task"]))
    check(len(set.union(*cohorts.values())) == 180 and len(cohorts) == 3
          and all(len(v) == 60 for v in cohorts.values()), "RQ4 MBPP cohort overlap")
    check(len(local["group_summaries"]) == 30, "Local group count")
    for r in read("rq4/local_summary.csv"):
        values = local["selector_contrasts"][r["model"]]["counterfactual_recovery"]["minus_latest"]
        check(all(abs(100*v - float(r[k])) < 1e-6 for v, k in zip(values, ("delta_pp","low","high")))
              and int(r["tasks"]) == values[3], "Local table transcription")
    cells = read("matched/changes.csv")
    he = next(r for r in cells if r["dataset"] == "humaneval" and r["model"] == "qwen7b_instruct")
    check([int(he[k]) for k in ("pairs", "different_line", "different_raw_code", "different_raw_grade")]
          == [252, 44, 0, 0], "RQ4 single-restart comparison")
    print("RQ3  8,960 audited trajectories, 1,215 cleanup gains. RQ4  44 of 252 positions changed, no code changes")
    return dict(deferral=audit, timing=timing, rq4_single_restart_aggregate=he,
                rq4_mbpp_task_ids={k:sorted(v) for k,v in cohorts.items()})
