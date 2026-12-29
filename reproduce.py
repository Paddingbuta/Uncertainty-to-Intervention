"""Recompute paper estimates from de-identified observations; no model or test execution."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from allocation import analyze
import diagnostics

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def group(rows, *keys):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[key] for key in keys)].append(row)
    return out


def auc(score, failed):
    """Mann-Whitney AUROC with exact ties receiving half credit."""
    score = np.asarray(score, dtype=float)
    failed = np.asarray(failed, dtype=bool)
    check(np.isfinite(score).all(), "Non-finite input")
    neg = np.sort(score[~failed])
    pos = score[failed]
    check(len(pos) * len(neg) > 0, "Only one class")
    ranks = np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")
    return float(ranks.sum() / (2 * len(pos) * len(neg)))


def rq1(full):
    observed = group(read("rq1/scores.csv"), "dataset", "model")
    target = read("rq1/published_auc.csv")
    eligible = json.loads((DATA / "rq1/eligible_humaneval.json").read_text())["usable160"]
    matrices, screen, diffs = [], [], []
    for (ds, model), rows in sorted(observed.items()):
        size = 400 if ds == "MBPP" else 164
        check(len(rows) == 2*size and set(Counter(r["task"] for r in rows).values()) == {2}, "RQ1 counts")
        check(len(group(rows, "task", "seed")) == len(rows), "Duplicate RQ1 row")
        y = np.array([int(r["first_pass"]) for r in rows], dtype=bool)
        pub = np.array([int(r["first_public"]) for r in rows], dtype=bool)
        u = np.array([float(r["first_functional_set_uncertainty"]) for r in rows])
        selected = np.array([int(r["selected_pass"]) for r in rows])
        for line in target:
            if line["dataset"] != ds:
                continue
            metric = line["metric"]
            val = auc([r[metric] for r in rows], ~y)
            matrices.append(dict(dataset=ds, model=model, metric=metric, auc=val))
            if abs(val-float(line[model])) > .0005000001:
                diffs.append((ds, model, metric, val, line[model]))
        # Use only tasks whose public check is informative for conditional estimates.
        mask = pub & np.array([ds == "MBPP" or r["task"] in eligible for r in rows])
        delta = u[~y, None] - u[y]
        credit = np.sign(delta)
        cross = pub[~y, None] != pub[y]
        screen.append(dict(dataset=ds, model=model, pass_observations=int(mask.sum()),
                           residual=int((~y & mask).sum()), public_failure_auc=auc(~pub, ~y) if ds=="MBPP" else None,
                           conditional_auc=auc(u[mask], ~y[mask]),
                           first_pass_pct=float(100*y.mean()), selected_pct=float(100*selected.mean()),
                           cross_public_share_pct=float(100*credit[cross].sum()/credit.sum()) if ds=="MBPP" else None))
    check(len(matrices) == 390 and not diffs, f"AUROC discrepancy: {diffs[:6]}")
    pools = read("rq1/replacement.csv")
    check(len(pools) == 6720, "Replacement observations")
    clean = [r for r in pools if r["clean"] == "True"]
    for r in clean:
        for col in ("seed", "risk_count", "public_fail", "y0", "y1"):
            r[col] = int(r[col])
    estimates = []
    for (ds, model, endpoint), rows in sorted(group(clean, "dataset", "model", "endpoint").items()):
        a = analyze(rows, .25, 2000 if full else 0)
        v = a["contrasts"]["public_then_uc_minus_public"]
        estimates.append(dict(dataset=ds, model=model, endpoint=endpoint, **v))
    check(len(estimates) == 12, "Missing replacement contrast")
    if full:
        for endpoint, expected in [("normalized", 2), ("raw", 0)]:
            check(sum(v["family6_ci_pp"][0] > 0 for v in estimates if v["endpoint"] == endpoint) == expected,
                  "Multiplicity-adjusted contrast count")
    print("RQ1  390 AUROCs match to printed precision; 12 fresh-pool contrasts")
    return dict(matrix=matrices, screening=screen, replacement=estimates)


def refit(dev, test, width):
    """Standardize using development rows. Ridge has an unpenalized intercept."""
    train = np.array([[float(a["x"+str(k)]) for k in range(width)] for a in dev])
    y = np.array([int(a["gain"]) for a in dev])
    counts = Counter(a["task"] for a in dev)
    w = np.array([1/counts[a["task"]] for a in dev])
    w /= w.mean()
    mu, sd = train.mean(0), train.std(0)
    sd[sd == 0] = 1
    X = np.column_stack([np.ones(len(y)), (train-mu)/sd])
    penalty = np.eye(width+1)
    penalty[0,0] = 0
    coef = np.linalg.solve(X.T @ (X*w[:,None]) + penalty, X.T @ (w*y))
    return coef[0] + ((test[:, :width]-mu)/sd) @ coef[1:]


def rq2():
    dev = read("rq2/development.csv")
    pools = group(read("rq2/candidates.csv"), "model", "task")
    frozen = read("rq2/frozen_routes.csv")
    check(len(pools) == len(frozen) == 3825 and len(dev) == 1613, "BigCodeBench counts")
    check(not {r["task"] for r in dev}.intersection(r["task"] for r in frozen), "Split overlap")
    features, outcomes, stages = [], [], Counter()
    unavailable = Counter()
    for row in frozen:
        candidates = sorted(pools[row["model"], row["task"]], key=lambda v: int(v["idx"]))
        check([int(v["idx"]) for v in candidates] == list(range(6)), "Pool size")
        def vector(field):
            return np.array([float(v[field]) for v in candidates])
        nll, length, a, error = (vector(k) for k in ("nll", "length", "A", "A_error"))
        p = a.mean()
        u = [nll.std(), length.std()/1024, -sum(x*np.log(x) for x in (p,1-p) if x),
             np.mean(a==a[0]), max(p,1-p)]
        features.append(np.r_[nll, length/1024, a, error, u])
        b, passed = vector("B"), vector("heldout")
        eligible = list(np.flatnonzero(a)) or list(range(6))
        survivors = [i for i in eligible if b[i]]
        first = min(eligible, key=lambda i:(nll[i], i))
        after = min(survivors or [first], key=lambda i:(nll[i], i))
        check(first == int(row["initial"]), "First choice")
        failed = vector("evaluation_failure").astype(bool)
        if failed.any():
            check(not any(b[failed]) and not any(passed[failed]), "Unavailable coding")
            unavailable["candidates"] += int(failed.sum())
            unavailable["pools"] += 1
            unavailable["allocation_changes"] += int(row["E"] != row["EU"])
            e = after if int(row["E"]) else first
            eu = after if int(row["EU"]) else first
            unavailable["candidate_changes"] += int(e != eu)
            unavailable["E_unavailable"] += int(failed[e])
            unavailable["EU_unavailable"] += int(failed[eu])
        if not passed[first]:
            if not any(passed):
                stages["no_correct_candidate"] += 1
            elif not any(passed[eligible]):
                stages["excluded_by_A"] += 1
            elif passed[after]:
                stages["rescuable"] += 1
            elif any(passed[survivors]):
                stages["lost_to_nll"] += 1
            else:
                stages["no_correct_B_survivor"] += 1
        joint = passed*a*b
        outcomes.append((first, after, passed[first], passed[after], joint[first], joint[after]))
    check(list(sorted(stages.values())) == [22,43,117,188,1814], "Rescue breakdown")
    test = np.asarray(features)
    for arm, width in [("E",24), ("EU",29)]:
        pred = refit(dev, test, width)
        for row, score in zip(frozen,pred):
            row[arm+"_refit"] = float(score)
        for group_rows in group(frozen, "model").values():
            top = sorted(group_rows, key=lambda r:(-r[arm+"_refit"],r["task"]))[:191]
            check({r["task"] for r in top} == {r["task"] for r in group_rows if int(r[arm])},
                  "Refitted routes differ from frozen routes for "+arm)
    changes = Counter()
    effects = defaultdict(list)
    for row, (a, b, y, z, j, k) in zip(frozen, outcomes):
        e, u = int(row["E"]), int(row["EU"])
        dy = int((u-e)*(z-y))
        effects[row["task"]].append(dy)
        changes["initial"] += int(y)
        changes["allocation"] += int(e != u)
        changes["candidate"] += int(e != u and a != b)
        changes["gains"] += int(dy > 0)
        changes["losses"] += int(dy < 0)
        changes["joint_net"] += int((u-e)*(k-j))
        for key, act in [("E",e),("EU",u)]:
            changes[key] += int(z if act else y)
            changes[key+"_rescues"] += int(act and z>y)
            changes[key+"_harms"] += int(act and z<y)
    check([changes[k] for k in ("initial","E","EU","allocation","candidate","gains","losses","joint_net")]
          == [1641,1665,1669,578,47,10,6,-3], str(changes))
    print("RQ2  Frozen allocations reproduced; 578 changes -> 47 submissions -> 10 gains / 6 losses")
    v = np.array([np.mean(effects[k]) for k in sorted(effects)])
    check(len(v)==765 and all(len(s)==5 for s in effects.values()), "Task clusters")
    rng = np.random.default_rng(20261203)
    # Use batches to limit peak memory without changing the RNG stream.
    samples = np.concatenate([v[rng.integers(0,len(v),(500,len(v)))].mean(1) for _ in range(20)])
    ci = 100*np.quantile(samples, [.025,.975])
    check(list(ci.round(3)) == [-.078,.288], "Sealed interval")
    check(unavailable == dict(candidates=90, pools=62, allocation_changes=8,
                              candidate_changes=0, E_unavailable=10, EU_unavailable=10),
          "Unavailable pools")
    return dict(counts=dict(changes), unavailable=dict(unavailable), initial_failures=dict(stages), ci95_pp=ci.tolist())


def rq3():
    observed = read("rq3/mbpp_timing.csv")
    groups = group(observed, "model", "task", "seed")
    check(len(groups) == 696 and len(observed) == 2784, "Timing rows")
    gains = defaultdict(list)
    clusters = defaultdict(list)
    for (model, task, seed), rows in groups.items():
        passed = {r["mode"]:int(r["passed"]) for r in rows}
        check(len(passed) == 4, "Unpaired modes")
        gains[model].append(passed["statement_assert_observe"] - passed["statement_assert"])
        clusters[str(int(task)-1)].append(gains[model][-1])
    rates = {k:float(100*np.mean(v)) for k,v in gains.items()}
    rates["pooled"] = float(100*np.mean(list(gains.values())))
    check(round(rates["pooled"], 2)==14.66 and len({k[1] for k in groups})==116, "Timing difference")
    print("RQ3  116 tasks x 2 models x 3 seeds x 4 modes; Observe - Rollback = +14.66 pp")
    import random
    rng = random.Random(20261129)
    # Original manifest used lexically ordered zero-based indices.
    blocks = [sum(clusters[k]) for k in sorted(clusters)]
    check(all(len(v)==6 for v in clusters.values()), "Missing timing runs")
    samples = [sum(rng.choice(blocks) for _ in blocks)*100/696 for _ in range(10000)]
    ci = np.percentile(samples, [2.5,97.5])
    check(list(ci.round(2))==[10.06,19.68], f"Timing CI: {ci}")
    return dict(delta_pp=rates, ci95_pp=ci.tolist())


def rq4():
    rows = read("rq4/online.csv")
    rates = []
    for (cohort, model, action), block in sorted(group(rows, "cohort", "model", "action").items()):
        check(len(block) == len(group(block,"task","seed")) == 120, "Online pairing")
        rates.append(dict(cohort=cohort, model=model, action=action,
                          raw=sum(int(r["raw"]) for r in block),
                          normalized=sum(int(r["normalized"]) for r in block)))
    check([(r["raw"],r["normalized"]) for r in rates]==[(4,30),(4,30),(2,4),(2,4),
          (12,46),(12,44),(8,10),(8,10)], "Online pass counts")
    events = read("rq4/first_event.csv")
    by_task = group(events, "task_id")
    check(len(events)==len(group(events,"model","task_id","seed"))==388 and len(by_task)==119, "Event counts")
    blocks = np.array([[4*len(rs),sum(int(r["latest_successes"]) for r in rs),
                        sum(int(r["uc_successes"]) for r in rs)] for _, rs in sorted(by_task.items())])
    check(list(blocks.sum(0)) == [1552,480,484], "Probe totals")
    boot = np.random.default_rng(20261227).integers(0,len(blocks),size=(10000,len(blocks)))
    totals = blocks[boot].sum(1)
    ci = np.percentile(100*(totals[:,2]-totals[:,1])/totals[:,0],[2.5,97.5])
    check(list(ci.round(2)) == [-1.22,1.44], "Replay interval")
    print("RQ4  960 online runs; first-event entropy replay 484 vs 480 / 1,552 probes")
    return dict(online_counts=rates, entropy_minus_latest_pp=400/1552, ci95_pp=ci.tolist())


def matched():
    raw = read("matched/contrasts.csv")
    normalized = read("matched/normalized.csv")
    for rows in (raw, normalized):
        check(Counter(row["rq"] for row in rows) == {"rq3":24, "rq4":16}, "Matched families")
    for row in raw + normalized:
        diff = 100*(int(row["rescues"])-int(row["harms"]))/int(row["pairs"])
        check(abs(diff-float(row["difference_pp"])) < 1e-5,"Aggregate mismatch")
    changes = read("matched/changes.csv")
    total = {k:sum(int(r[k]) for r in changes) for k in ("pairs","different_line","different_raw_code","different_raw_grade")}
    check(list(total.values())==[2184,196,12,7],"Branch counts")
    print("Matched-state aggregate checks: 2,184 pairs / 196 position / 12 code / 7 grade changes")
    return total


def verify():
    for entry in (ROOT/"SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, rel = entry.split("  ",1)
        check(hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==digest, "Checksum mismatch: "+rel)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bootstrap",action="store_true",help="Also recompute 2,000 task draws for each RQ1 clean contrast")
    ap.add_argument("--output",type=Path,help="Write a machine-readable report")
    ap.add_argument("--verify",action="store_true",help="Check release hashes before replay")
    args = ap.parse_args()
    if args.verify:
        verify()
    report = dict(rq1=rq1(args.bootstrap),rq2=rq2(),rq3=rq3(),rq4=rq4(),matched=matched())
    report["rq1"].update(diagnostics.robustness(read, group, auc, check, DATA))
    report["rq2"].update(diagnostics.allocation_diagnostics(read, group, auc, check))
    report["sensitivity"] = diagnostics.timing_and_branches(read, group, check, DATA)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
