from collections import Counter
import numpy as np

def rank_weights(scores, quota):
    """Expected allocation under uniform random resolution of a boundary tie."""
    scores = np.asarray(scores)
    if quota == 0:
        return np.zeros(len(scores))
    cutoff = np.sort(scores)[-quota]
    weights = (scores > cutoff).astype(float)
    tied = scores == cutoff
    weights[tied] = (quota - weights.sum()) / tied.sum()
    assert abs(weights.sum() - quota) < 1e-9
    return weights

def allocate(risk, public, seeds, fraction):
    policies = {k: np.zeros(len(risk)) for k in
                ["random", "uc", "public", "public_then_uc", "uc_matched_public_strata"]}
    for seed in np.unique(seeds):
        ix = np.flatnonzero(seeds == seed)
        quota = int(np.floor(fraction * len(ix)))
        policies["random"][ix] = quota / len(ix)
        policies["uc"][ix] = rank_weights(risk[ix], quota)
        policies["public"][ix] = rank_weights(public[ix], quota)
        policies["public_then_uc"][ix] = rank_weights(6*public[ix] + risk[ix], quota)
        for val in [0, 1]:
            sub = ix[public[ix] == val]
            if len(sub):
                policies["uc_matched_public_strata"][sub] = policies["uc"][sub].sum() / len(sub)
    counts = [w.sum() for w in policies.values()]
    assert np.ptp(counts) < 1e-8
    return policies

def analyze(rs, fraction, reps):
    ordered = sorted(rs, key=lambda r: (r["task"], r["seed"]))
    counts = Counter(r["task"] for r in ordered)
    assert set(counts.values()) == {2}
    risk = np.array([r["risk_count"] for r in ordered])
    public = np.array([r["public_fail"] for r in ordered])
    seeds = np.array([r["seed"] for r in ordered])
    y0 = np.array([r["y0"] for r in ordered])
    gain = np.array([r["y1"]-r["y0"] for r in ordered])
    weights = allocate(risk, public, seeds, fraction)
    out = dict(tasks=len(counts), observations=len(rs), allocated_observations=float(weights["uc"].sum()),
               baseline_pct=float(100*y0.mean()), policies={})
    for name, w in weights.items():
        out["policies"][name] = dict(
            gain_over_all_tasks_pp=float(100*np.mean(w*gain)),
            final_pass_pct=float(100*np.mean(y0+w*gain)),
            expected_rescues=float(w[gain == 1].sum()),
            expected_harms=float(w[gain == -1].sum()))
    contrasts = [("uc", "random"), ("uc", "public"), ("public_then_uc", "public"),
                 ("uc", "uc_matched_public_strata")]
    out["contrasts"] = {a+"_minus_"+b: dict(estimate_pp=float(100*np.mean((weights[a]-weights[b])*gain)))
                        for a,b in contrasts}
    if reps:
        rng = np.random.default_rng(20261217)
        draws = {a+"_minus_"+b: [] for a,b in contrasts}
        for _ in range(reps):
            tasks = rng.integers(0, len(counts), len(counts))
            ix = (tasks[:,None]*2+np.array([0,1])).ravel()
            w = allocate(risk[ix], public[ix], seeds[ix], fraction)
            for a,b in contrasts:
                draws[a+"_minus_"+b].append(float(100*np.mean((w[a]-w[b])*gain[ix])))
        for key, vals in draws.items():
            out["contrasts"][key]["ci95_pp"] = np.quantile(vals,[.025,.975]).tolist()
            out["contrasts"][key]["family6_ci_pp"] = np.quantile(vals,[.025/6,1-.025/6]).tolist()
    return out

