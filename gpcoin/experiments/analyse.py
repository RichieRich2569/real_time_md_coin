"""Tables from results/raw. python -m gpcoin.experiments.analyse SPLIT EXP... Units of resampling are seeds; changes are pooled ratios of
summed cost with paired bootstrap CIs; gap closure = sum(J_N - J_M) / sum(J_N - J_O), only where headroom >= 5 %."""
import sys, os
import numpy as np, pandas as pd
from gpcoin.experiments import harness as H
from gpcoin.inference import metrics as M

KEYS = ["plant", "sched", "T", "cond", "drift", "rule"]


def row(r):
    j, o = r["job"], r["out"]; c = o.get("cost"); d = o["diags"][-1] if o["diags"] else {}
    out = {**{k: j.get(k, "") for k in KEYS}, "method": j["method"], "seed": j["seed"], "nll": -float(np.mean(o["logpred"]))}
    out["method"] += f"@{j['cap']}" if j.get("cap") else ""; T = j.get("T", 40); lp = np.asarray(o["logpred"]).reshape(-1, T); out["nll_start"] = -lp[:, :5].mean(); out["nll_end"] = -lp[:, -5:].mean()
    names = o["names"]; first = [n not in names[:i] for i, n in enumerate(names)]; ret = [not f and names[i - 1] != names[i] for i, f in enumerate(first)]
    out["nll_ret"] = -lp[ret].mean() if any(ret) else np.nan
    if c is not None:
        tc = c.reshape(-1, T)
        out.update(J=o["J"], J_half=tc[len(tc) // 2:].sum(), J_ret=tc[ret].sum() if any(ret) else np.nan, J_first=tc[first].sum(), failed=o["failed_at"] >= 0, diverged=not np.isfinite(o["J"]),
                   ms50=1e3 * np.median(o["t_ctrl"] + o["t_obs"]), ms95=1e3 * np.quantile(o["t_ctrl"] + o["t_obs"], .95), ms99=1e3 * np.quantile(o["t_ctrl"] + o["t_obs"], .99),
                   late=float(np.mean(o["t_ctrl"] + o["t_obs"] > 0.05)), fallback=o["fallback"], cov90=float(np.nanmean(np.abs(o["z"]) < 1.645)))
    if d.get("map_path") and len(d["map_path"]) == len(names):
        out.update(K=d["K_mean"], **{k: v for k, v in M.summary(d["map_path"], names).items()})
        if "novel_mass" in d: out["cap_hits"] = d.get("cap_hits", 0)
    if o.get("log"):
        out.update(trans=M.transition_log_score([{**l, "E": l["E"]} for l in o["log"]], names))
    return out


FAIL = 3.0      # predefined penalty (critic B3): a run that diverged costs max(what it had cost, 3 x nominal of the same seed and condition)


def table(split, exp):
    R = H.load(f"{split}_{exp}")
    if exp in ("e1", "e5"): return pd.DataFrame([{**{k: v for k, v in r["job"].items() if k in ("plant", "seed", "ctx")}, **q} for r in R for q in r["out"]])
    df = pd.DataFrame([row(r) for r in R])
    n = df.groupby([k for k in KEYS if k != "cap"] + ["method"]).seed.nunique()
    if n.nunique() > 1: raise SystemExit(f"{exp}: missing jobs, seeds per cell {n.min()}..{n.max()}\n{n[n < n.max()]}")
    if "J" in df:
        base = df[df.method == "nominal"].set_index([k for k in KEYS if k not in ("rule", "cond")] + ["seed"]).J; bad = ~np.isfinite(df.J)
        for i in df.index[bad]:
            q = df.loc[i]; pen = FAIL * base.get(tuple(q[k] for k in KEYS if k not in ("rule", "cond")) + (q.seed,), np.nan)
            for c in ("J", "J_ret", "J_half", "J_first"): df.loc[i, c] = np.nanmax([R[i]["out"]["cost"][np.isfinite(R[i]["out"]["cost"])].sum() if c == "J" else 0, pen if c == "J" else 0.5 * pen])
    return df


def compare(df, base="coin", val="J", by=("plant", "sched", "T", "cond", "drift", "rule")):
    """Per condition: mean, headroom, closure, and pooled ratio of every method to `base` with paired CI over seeds."""
    by = [b for b in by if df[b].astype(str).nunique() > 1 and b != "rule"] or ["plant"]; rows = []
    for k, g in df.groupby(by, sort=False):
        w = g.assign(m=g.method + g.rule.map(lambda r: f"/{r}" if r else "")).pivot_table(index="seed", columns="m", values=val, aggfunc="first")
        N, O = w.get("nominal"), w.get("oracle"); head = 1 - O.sum() / N.sum() if N is not None and O is not None else np.nan
        for m in w.columns:
            ok = w[[m, base]].dropna() if base in w and m != base else w[[m]].dropna(); r = dict(zip(by, k if isinstance(k, tuple) else (k,)), method=m, mean=w[m].mean(), n=len(ok), headroom=head)
            if base in w and m != base and len(ok): r["base_vs_m"], r["lo"], r["hi"] = H.boot_ratio(ok[base], ok[m]); assert len(ok) == len(w)
            if head >= 0.05: r["closure"] = (N - w[m]).sum() / (N - O).sum()
            rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 500)
    for e in sys.argv[2:]:
        df = table(sys.argv[1], e); os.makedirs(os.path.join(H.ROOT, "results", "metrics"), exist_ok=True)
        df.to_csv(os.path.join(H.ROOT, "results", "metrics", f"{sys.argv[1]}_{e}.csv"), index=False); print(f"== {sys.argv[1]} {e}: {len(df)} rows, seeds {sorted(df.seed.unique())}")
        if e in ("e1", "e5"):
            a = df[df.n >= 0].pivot_table(index=["plant", "model"], columns="n", values=["rmse", "nll", "J"], aggfunc="mean").round(3); print(a.to_string())
            if e == "e5": print(df[df.n < 0].groupby(["plant", "model"])[["rmse0", "rmse1", "nll0", "nll1"]].mean().round(3).to_string())
            else: print(df.groupby(["plant", "model", "n"])[["cov50", "cov90", "cov95", "msrmse"]].mean().round(3).to_string())
            continue
        by = [b for b in KEYS if df[b].astype(str).nunique() > 1] or ["plant"]
        num = [c for c in ("J", "J_ret", "nll", "nll_start", "nll_ret", "K", "accuracy", "ari", "fragmentation", "merging", "trans", "failed", "diverged", "ms50", "ms95") if c in df]
        print(df.groupby(by + ["method"], sort=False)[num].mean().round(2).to_string())
        if "J" in df:
            ms = set(df.method + df.rule.map(lambda r: f"/{r}" if r else "")); base = next(b for b in ("coin", "coin/map", "coin/expected", "coin:24@128") if b in ms)
            print(compare(df, base).round(3).to_string())
