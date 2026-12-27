"""Preregistered verdicts (PREREGISTRATION.md). python -m gpcoin.experiments.verdicts SPLIT
Unit: seed. Interval: paired t on per-seed log cost ratios. Holm over the plants of one contrast. margin = min(5 %, 0.2 x headroom)."""
import json, os, sys
import numpy as np, pandas as pd
from scipy import stats
from gpcoin.experiments import harness as H
from gpcoin.experiments.analyse import table

P4 = ["msdstrong", "pend", "twomass", "cartpole"]
SIMPLE = dict(cartpole="reset_lin", msdstrong="reset_lin", pend="reset_cub", twomass="reset_lin")      # P2: lowest development cost among the non-GP non-contextual learners


def tci(d):
    d = np.asarray(d, float); n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n); q = stats.t.ppf(.975, n - 1)
    return m, m - q * se, m + q * se, (2 * stats.t.sf(abs(m) / se, n - 1) if se > 0 else float(m == 0))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty(len(p)); run = 0.0
    for r, i in enumerate(o): run = max(run, min(1.0, (len(p) - r) * p[i])); out[i] = run
    return out


def cost(df, plant, a, b, val="J", cell=None):
    """log(cost a / cost b) per seed; headroom from the same quantity."""
    g = df[df.plant == plant]
    for k, v in (cell or {}).items(): g = g[g[k] == v]
    lab = g.method + g.rule.map(lambda r: f"/{r}" if r else "") if "rule" in g else g.method
    w = g.assign(m=lab).pivot_table(index="seed", columns="m", values=val, aggfunc="mean"); assert w[[a, b, "nominal", "oracle"]].notna().all().all()
    return np.log(w[a] / w[b]), 1 - w.oracle.sum() / w.nominal.sum()


def contrast(name, df, plants, a, b, val="J", cells=None, metric="cost"):
    rows = []
    for i, p in enumerate(plants):
        bb = b[p] if isinstance(b, dict) else b; cell = cells[i] if cells else None; d, h = cost(df, p, a, bb, val, cell); m, lo, hi, pv = tci(d)
        rows.append(dict(contrast=name, plant=p, cell=json.dumps(cell) if cell else "", a=a, b=bb, metric=val, n=len(d), change=np.expm1(m), lo=np.expm1(lo), hi=np.expm1(hi), p=pv, headroom=h, margin=min(.05, .2 * h) if h > 0 else 0.0))
    T = pd.DataFrame(rows); ok = T.headroom >= .05; T["p_holm"] = np.nan
    if ok.any(): T.loc[ok, "p_holm"] = holm(T.p[ok])
    def v(r):
        if r.headroom < .05: return "not valid (headroom < 5 %)"
        if r.lo > -r.margin and r.hi < r.margin: return "equivalent"
        if r.p_holm < .05 and abs(r.change) > r.margin: return "better" if r.change < 0 else "worse"
        return "inconclusive"
    T["verdict"] = T.apply(v, axis=1); return T


def main(split):
    out, res = [], {}; t = {e: table(split, e) for e in ("e1", "e2", "e2t", "e3", "e5", "e6", "e7", "e4")}
    cnt = lambda T, v: int((T.verdict == v).sum())
    def st(yes, no): return "SUPPORTED" if yes else "NOT SUPPORTED" if no else "INCONCLUSIVE"
    # "no" is stated only when the contrast cannot reach its rule any more: too many plants are equivalent, worse or invalid
    def rule(T, need): b = cnt(T, "better"); open_ = cnt(T, "inconclusive"); return b >= need and cnt(T, "worse") == 0, b + open_ < need or cnt(T, "worse") > 0
    e2 = t["e2"]
    A = contrast("P1 memory vs reset GP", e2, P4, "coin", "reset"); res["P1"] = st(*rule(A, 3)); out.append(A)
    A = contrast("P2 vs best simple learner", e2, P4, "coin", SIMPLE); res["P2"] = st(*rule(A, 3)); out.append(A)
    A = contrast("P3 vs oracle gate", e2, P4, "coin", "oracle_gate"); ari = e2[e2.method == "coin"].groupby("plant").ari.mean(); out.append(A)
    res["P3"] = st(cnt(A, "equivalent") >= 3 and (ari >= .8).sum() >= 3, cnt(A, "equivalent") + cnt(A, "inconclusive") < 3 or (ari >= .8).sum() < 3)
    w = t["e2t"].pivot_table(index=["plant", "seed"], columns=["sched", "method"], values="trans", aggfunc="mean"); q = []
    for base in ("coin_sticky", "coin_none"):
        for p in ("msdstrong", "twomass"):
            x = w.loc[p]; d = (x["structured"]["coin"] - x["structured"][base]) - (x["unstructured"]["coin"] - x["unstructured"][base]); m, lo, hi, pv = tci(d)
            q.append(dict(contrast=f"P4 hdp - {base[5:]}, structured - unstructured", plant=p, a="coin", b=base, metric="trans (nats/trial)", n=len(d), change=m, lo=lo, hi=hi, p=pv, verdict="better" if lo > 0 else "worse" if hi < 0 else "inconclusive"))
    Q = pd.DataFrame(q); out.append(Q); Q1 = Q[Q.b == "coin_sticky"]; res["P4"] = st((Q1.lo > 0).all(), (Q1.hi < 0).any())
    Ts = {b: contrast(f"P5 return to A vs {b}", t["e3"], P4, "coin", b, "J_ret") for b in ("threshold", "xu_fix", "coin_hard")}; out += list(Ts.values())
    both = sum(all(T.verdict.iloc[i] == "better" for T in Ts.values()) for i in range(4)); may = sum(all(T.verdict.iloc[i] in ("better", "inconclusive") for T in Ts.values()) for i in range(4))
    res["P5"] = st(both >= 2, may < 2)
    A = contrast("S1 kernel: add vs lin memories", e2, P4, "coin", "coin_lin"); out.append(A); res["S1"] = st(*rule(A, 2))
    e1 = t["e1"]; q = []
    for p in P4:
        w1 = e1[(e1.plant == p) & (e1.n == 128)].pivot_table(index="seed", columns="model", values="rmse", aggfunc="mean"); m, lo, hi, pv = tci(np.log(w1["add"] / w1["lin"]))
        q.append(dict(contrast="S1b RMSE at 128 samples, add vs lin", plant=p, a="add", b="lin", metric="rmse", n=len(w1), change=np.expm1(m), lo=np.expm1(lo), hi=np.expm1(hi), p=pv))
    Q = pd.DataFrame(q); Q["p_holm"] = holm(Q.p); Q["verdict"] = np.where((Q.p_holm < .05) & (Q.change < -.05), "better", np.where((Q.p_holm < .05) & (Q.change > .05), "worse", "inconclusive")); out.append(Q); res["S1b"] = st(*rule(Q, 2))
    e5 = t["e5"]; e5 = e5[e5.n >= 0]; c = []; ref = e5[e5.model.isin(["nominal", "oracle"])]
    x = pd.concat([ref, e5[e5.n.isin([8, 16]) & e5.model.isin(["bh", "ind", "body"])]])
    A = contrast("S2 transfer: body-head vs independent, cost at 8-16 samples", x, P4, "bh", "ind"); out.append(A); res["S2"] = st(*rule(A, 2)); q = []
    for p in P4:
        w1 = x[(x.plant == p) & x.model.isin(["bh", "ind"])].pivot_table(index="seed", columns="model", values="rmse", aggfunc="mean"); m, lo, hi, pv = tci(np.log(w1.bh / w1.ind))
        q.append(dict(contrast="S2b transfer: RMSE at 8-16 samples", plant=p, a="bh", b="ind", metric="rmse", n=len(w1), change=np.expm1(m), lo=np.expm1(lo), hi=np.expm1(hi), p=pv))
    Q = pd.DataFrame(q); Q["p_holm"] = holm(Q.p); Q["verdict"] = np.where((Q.p_holm < .05) & (Q.change < -.05), "better", np.where((Q.p_holm < .05) & (Q.change > .05), "worse", "inconclusive")); out.append(Q)
    cell = dict(sched="single", drift="walk"); M2 = ["msdstrong", "twomass"]
    A = contrast("S3 drift model vs none, single drifting context", t["e6"], M2, "coin_drift:0.95", "coin", cells=[cell] * 2); out.append(A); res["S3"] = st(*rule(A, 2))
    A = contrast("S4 expected cost vs MAP", t["e7"], M2 + ["cartpole", "msdamb"], "coin/expected", "coin/map"); out.append(A); res["S4"] = st(*rule(A, 2))
    for T_ in (10, 40):                                                                                      # S5, descriptive
        pl = [p + z for p in ("msdstrong", "twomass", "cartpole") for z in ("", "_strong_noise")]
        for b in ("reset", "reset_lin", "oracle_gate", "nominal"): out.append(contrast(f"S5 dwell T={T_} vs {b}", t["e4"], pl, "coin", b, cells=[dict(T=T_)] * 6))
    T = pd.concat(out, ignore_index=True); T.to_csv(os.path.join(H.ROOT, "results", "metrics", f"{split}_verdicts.csv"), index=False)
    json.dump(dict(rules=res, ari={k: float(v) for k, v in ari.items()}), open(os.path.join(H.ROOT, "results", "metrics", f"{split}_verdicts.json"), "w"), indent=1)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 500, "display.max_colwidth", 60)
    print(T.drop(columns=["metric"]).round(4).to_string()); print(ari.round(3).to_string()); print(json.dumps(res, indent=1))


if __name__ == "__main__": main(sys.argv[1])
