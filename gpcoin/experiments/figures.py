"""Figures for the report and the slides, from held-out raw runs and results/metrics. python -m gpcoin.experiments.figures [names]"""
import glob, os, pickle, sys
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gpcoin.experiments import harness as H
from gpcoin.experiments.analyse import table
from gpcoin.experiments.verdicts import tci, SIMPLE
from gpcoin.envs.plants import PLANTS

OUT = os.path.join(H.ROOT, "results", "figures"); os.makedirs(OUT, exist_ok=True)
INK, MUT, GRID, SURF = "#17323B", "#5B6F78", "#D8E3E8", "#F7FAFB"
C = dict(coin="#007F82", reset="#f47230", bh="#6a4ce2", gate=INK, nominal="#8FA1A9"); MK = dict(coin="o", reset="s", bh="D")
NAME = dict(msdstrong="Strong spring", pend="Pendulum", twomass="Two masses", cartpole="Cart-pole", msdamb="Ambiguous spring"); P4 = ["cartpole", "twomass", "msdstrong", "pend"]
plt.rcParams.update({"font.family": "Calibri", "font.size": 13, "axes.edgecolor": MUT, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": .8, "xtick.major.size": 0, "ytick.major.size": 0, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "legend.frameon": False})


def runs(exp, plant, method, **kw):
    out = []
    for f in sorted(glob.glob(os.path.join(H.RAW, f"heldout_{exp}", f"{plant}_{method.replace(':', '-')}_s*.pkl"))):
        r = pickle.load(open(f, "rb"))
        if r["job"]["method"] == method and r["job"]["plant"] == plant and all(r["job"].get(k) == v for k, v in kw.items()): out.append(r)
    return out


def save(f, n): f.savefig(os.path.join(OUT, n + ".png"), dpi=220); plt.close(f); print(n)


def ratio(df, p, a, b, val="J"):
    w = df[df.plant == p].pivot_table(index="seed", columns="method", values=val, aggfunc="mean"); m, lo, hi, _ = tci(np.log(w[a] / w[b])); return [100 * np.expm1(v) for v in (m, lo, hi)]


def cold(plant="twomass", seed=100):
    o = [r for r in runs("e2", plant, "coin") if r["job"]["seed"] == seed][0]["out"]; names = o["names"]; N = len(names); u = list(dict.fromkeys(names)); L = {n: "ABCDE"[i] for i, n in enumerate(u)}
    B = {(n, t): b for n, t, b in o["beliefs"]}; tag = lambda g, n: f"b{n}" if g == "new" else g
    mp = o["diags"][-1]["map_path"]; order = [f"b{mp.index(k)}" for k in sorted(set(mp), key=mp.index)]
    M = np.zeros((len(order) + 1, N)); nov = np.zeros(N)
    for n in range(N):
        for w, g in B[(n, 39)]:
            g = tag(g, n); M[order.index(g) if g in order else -1, n] += w
        nov[n] = sum(w for w, g in B[(n, 4)] if g == "new")
    f, ax = plt.subplots(3, 1, figsize=(8.15, 4.4), sharex=True, gridspec_kw=dict(height_ratios=[.5, 2.6, .9], hspace=.34, left=.135, right=.985, top=.93, bottom=.115))
    shade = ["#CFE6E6", "#F9D3BE", "#D9D2F7", "#DDE5E9", "#FBE6B5"]
    for n, c in enumerate(names): ax[0].add_patch(plt.Rectangle((n - .46, 0), .92, 1, color=shade[u.index(c)])); ax[0].text(n, .46, L[c], ha="center", va="center", fontsize=11)
    ax[0].set(ylim=(0, 1), yticks=[]); ax[0].spines[:].set_visible(False); ax[0].set_title("True mechanism (never shown to the learner)", loc="left", fontsize=12.5, pad=3)
    cm = matplotlib.colors.LinearSegmentedColormap.from_list("t", [SURF, C["coin"]]); M = M[:-1] if M[-1].max() < .02 else M
    ax[1].pcolormesh(np.arange(N + 1) - .5, np.arange(len(M) + 1) - .5, M, cmap=cm, vmin=0, vmax=1, edgecolors=SURF, linewidth=1.2); ax[1].invert_yaxis()
    ax[1].set_yticks(range(len(M)), [f"memory {i + 1}" for i in range(len(order))] + (["other"] if len(M) > len(order) else []), fontsize=11); ax[1].set_title("Probability of each memory at the end of the trial (dark = 1)", loc="left", fontsize=12.5, pad=3)
    ax[1].spines[:].set_visible(False)
    ax[2].bar(range(N), nov, width=.7, color=C["coin"]); ax[2].set(ylim=(0, 1.02), yticks=[0, 1], xlim=(-.6, N - .4), xlabel="trial (2 s each)"); ax[2].set_title("Probability of a new memory after 5 samples (0.25 s)", loc="left", fontsize=12.5, pad=3)
    save(f, "fig3_cold_start"); return L


def novelty():
    f, ax = plt.subplots(figsize=(8.15, 4.4)); f.subplots_adjust(left=.29, right=.98, top=.8, bottom=.04)
    rows = [("Near variant A′ stored with A", lambda a: a[6] == a[0]), ("Added friction R stored apart", lambda a: a[12] != a[0]), ("Opposite dynamics D stored apart", lambda a: a[18] not in (a[0], a[6], a[12])),
            ("First return to A recalls A", lambda a: a[9] == a[0]), ("Last return to A recalls A", lambda a: a[21] == a[0])]
    cm = matplotlib.colors.LinearSegmentedColormap.from_list("t", ["#E9F1F2", C["coin"]]); out = []
    for j, p in enumerate(P4):
        # use the majority memory of each 3-trial block
        P = [r["out"]["diags"][-1]["map_path"] for r in runs("e3", p, "coin")]; maj = [[max(set(q[k // 3 * 3:k // 3 * 3 + 3]), key=q[k // 3 * 3:k // 3 * 3 + 3].count) for k in range(24)] for q in P]
        for i, (lab, g) in enumerate(rows):
            v = sum(bool(g(q)) for q in maj); out.append((p, lab, v, len(maj))); ax.add_patch(plt.Rectangle((j + .02, i + .04), .96, .92, color=cm(v / len(maj)))); ax.text(j + .5, i + .5, f"{v}/{len(maj)}", ha="center", va="center", fontsize=16, color="white" if v / len(maj) > .55 else INK)
    ax.set(xlim=(0, 4), ylim=(5, 0)); ax.set_yticks(np.arange(5) + .5, [r[0] for r in rows], fontsize=12); ax.set_xticks(np.arange(4) + .5, [NAME[p] for p in P4], fontsize=13); ax.xaxis.tick_top(); ax.spines[:].set_visible(False)
    f.text(.012, .935, "Sequence A A A′ A R A D A, three trials each: runs (out of 10) in which the memory did this", fontsize=12.5); save(f, "fig4_novelty")
    pd.DataFrame(out, columns=["plant", "event", "count", "n"]).to_csv(os.path.join(H.ROOT, "results", "metrics", "heldout_novelty_events.csv"), index=False)


def costs():
    d = table("heldout", "e2"); M = [("nominal", "Nominal model"), ("rls", "Linear RLS"), ("window", "Sliding-window GP"), ("simple", "Best simple learner"), ("reset", "GP reset at true switch"), ("coin", "GP–COIN"), ("oracle_gate", "GP bank, true labels")]
    f, ax = plt.subplots(1, 4, figsize=(7.1, 4.2), sharey=True); f.subplots_adjust(left=.255, right=.985, top=.86, bottom=.135, wspace=.12)
    for a, p in zip(ax, P4):
        w = d[d.plant == p].pivot_table(index="seed", columns="method", values="J"); w["simple"] = w[SIMPLE[p]]
        for i, (m, l) in enumerate(M):
            e, lo, hi, _ = tci(np.log(w[m] / w.oracle)); e, lo, hi = np.exp([e, lo, hi]); c = C["coin"] if m == "coin" else C["reset"] if m == "reset" else MUT; clip = min(e, 6.6)
            ax_hi = min(hi, 7); a.plot([lo, ax_hi], [i, i], color=c, lw=2, solid_capstyle="round"); a.plot(clip, i, "o" if m != "reset" else "s", color=c, ms=9, mec=SURF, mew=1.5)
            if m in ("coin", "reset"): a.text(max(ax_hi, clip) * 1.06, i, f"{e:.2f}", va="center", fontsize=12, color=INK)
        a.axvline(1, color=MUT, lw=1.2, dashes=(5, 3)); a.set_xscale("log"); a.set_xlim(.93, dict(twomass=11).get(p, 2.4 if p != "pend" else 1.35)); t = dict(twomass=[1, 2, 4, 8], pend=[1, 1.2]).get(p, [1, 1.5, 2])
        a.set_xticks(t, [f"{x:g}" for x in t]); a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); a.set_title(NAME[p], fontsize=13); a.grid(axis="x", color=GRID, lw=.8); a.set_axisbelow(True); a.spines["left"].set_visible(False)
    ax[0].set_yticks(range(len(M)), [l for _, l in M], fontsize=12.5); ax[0].invert_yaxis(); f.text(.6, .015, "tracking cost ÷ cost with the true dynamics (dashed = 1)", ha="center", fontsize=12.5); save(f, "fig5a_costs")


def returns():
    f, ax = plt.subplots(1, 2, figsize=(4.6, 4.2)); f.subplots_adjust(left=.13, right=.965, top=.8, bottom=.135, wspace=.26); out = []
    for a, p in zip(ax, ("twomass", "msdstrong")):
        for m, l in (("reset", "GP reset at switch"), ("coin", "GP–COIN"), ("oracle_gate", "GP bank, true labels")):
            S = []
            for r in runs("e2", p, m):
                o = r["out"]; n = o["names"]; ix = [i for i in range(1, len(n)) if n[i] != n[i - 1] and n[i] in n[:i]]; S.append(np.cumsum(o["cost"].reshape(-1, 40)[ix], 1).mean(0))
            S = np.array(S); c = dict(reset=C["reset"], coin=C["coin"], oracle_gate=MUT)[m]; a.plot(.05 * np.arange(1, 41), S.mean(0), color=c, lw=2.4, ls="-" if m != "oracle_gate" else (0, (4, 2)), label=l); out += [(p, m, k, v) for k, v in enumerate(S.mean(0))]
        a.set_title({"twomass": "Two masses", "msdstrong": "Strong spring"}[p], fontsize=12.5); a.set(xlabel="seconds after the return", ylim=(0, None), xlim=(0, 2)); a.grid(axis="y", color=GRID, lw=.8)
    ax[0].set_ylabel("cumulative cost"); f.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=11.5, bbox_to_anchor=(.53, 1.01), columnspacing=1.1, handlelength=1.6); save(f, "fig5b_returns")
    pd.DataFrame(out, columns=["plant", "method", "step", "cumcost"]).to_csv(os.path.join(H.ROOT, "results", "metrics", "heldout_return_curves.csv"), index=False)


def sharing():
    d = table("heldout", "e5"); d = d[d.n >= 0]; f, ax = plt.subplots(2, 2, figsize=(6.0, 4.35), sharex=True); f.subplots_adjust(left=.115, right=.985, top=.82, bottom=.125, wspace=.2, hspace=.38); X = [0, 8, 16, 32, 64, 128]
    for a, p in zip(ax.flat, P4):
        for m, l, c, k in (("ind", "separate GPs", C["reset"], "s"), ("lat", "shared latent GP", MUT, "^"), ("bh", "BODY–HEAD GP", C["bh"], "D")):
            q = d[(d.plant == p) & (d.model == m)].groupby("n").rmse.mean(); a.plot(range(6), q[X], color=c, lw=2, marker=k, ms=7, mec=SURF, mew=1.2, label=l)
        a.set_title(NAME[p], fontsize=12.5, pad=4); a.set_ylim(0, None); a.grid(axis="y", color=GRID, lw=.8); a.set_xticks(range(6), X)
    for a in ax[1]: a.set_xlabel("samples of the new mechanism", fontsize=12)
    f.text(.012, .47, "prediction error (RMSE)", rotation=90, va="center", fontsize=12.5); f.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=12, bbox_to_anchor=(.53, 1.005), handlelength=1.6, columnspacing=1.2); save(f, "fig6a_transfer")


def forest(a, rows, xlabel, xl, off=.04):
    """rows: (label, (mean, lo, hi) in %, colour)"""
    for i, (l, (m, lo, hi), c) in enumerate(rows):
        a.plot([np.clip(lo, *xl), np.clip(hi, *xl)], [i, i], color=c, lw=2.2, solid_capstyle="round"); a.plot(np.clip(m, *xl), i, "o", color=c, ms=9, mec=SURF, mew=1.5)
        if hi > xl[1]: a.plot(xl[1], i, ">", color=c, ms=7, clip_on=False)
        if lo < xl[0]: a.plot(xl[0], i, "<", color=c, ms=7, clip_on=False)
    a.axvline(0, color=MUT, lw=1.2, dashes=(5, 3)); a.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=12); a.invert_yaxis(); a.set_ylim(len(rows) - .4, -.6); a.set_xlim(*xl); a.grid(axis="x", color=GRID, lw=.8); a.set_axisbelow(True); a.spines["left"].set_visible(False); a.set_xlabel(xlabel, fontsize=12)


def schedule():
    d = table("heldout", "e5i"); f, ax = plt.subplots(1, 3, figsize=(5.8, 4.35), sharey=True); f.subplots_adjust(left=.235, right=.975, top=.84, bottom=.15, wspace=.16)
    for a, p in zip(ax, ("cartpole", "twomass", "msdstrong")):
        rows = [(l, ratio(d, p, m, "coin_h8"), C["bh"]) for m, l in (("coin_body:0", "body frozen"), ("coin_body:1", "every trial"), ("coin_body:5", "every 5 trials"), ("coin_body:20", "every 20 trials"))]
        forest(a, rows, "", (-60, 60) if p == "twomass" else (-15, 15)); a.set_title(NAME[p], fontsize=12.5)
    f.text(.6, .02, "cost change vs separate GPs, % (left = better)", ha="center", fontsize=12); f.text(.012, .945, "Inferred contexts: how often the body learns", fontsize=12.5); save(f, "fig6b_schedule")


def three():
    d = table("heldout", "e6"); f, a = plt.subplots(figsize=(3.85, 2.75)); f.subplots_adjust(left=.42, right=.96, top=.97, bottom=.2); rows = []
    for p in ("msdstrong", "twomass"):
        for s, dr, l in (("single", "walk", "drift only"), ("structured", "walk", "drift + switches"), ("structured", "none", "switches only")): rows.append((f"{NAME[p]}:\n{l}", ratio(d[(d.sched == s) & (d.drift == dr)], p, "coin_drift:0.95", "coin"), C["coin"]))
    forest(a, rows, "cost change, %", (-30, 30)); a.tick_params(axis="y", labelsize=10); save(f, "fig7a_drift")
    d = table("heldout", "e7"); d = d.assign(method=d.method + d.rule.map(lambda r: "/" + r if r else "")); f, a = plt.subplots(figsize=(3.85, 2.75)); f.subplots_adjust(left=.42, right=.96, top=.97, bottom=.2)
    rows = [(f"{NAME[p]}:\n{l}", ratio(d, p, "coin/" + m, "coin/map"), C["coin"]) for p in ("cartpole", "msdstrong", "twomass") for m, l in (("mean", "mean dynamics"), ("expected", "expected cost"))]
    forest(a, rows, "cost change, %", (-60, 60)); a.tick_params(axis="y", labelsize=10); save(f, "fig7b_rules")


def runtime():
    q = pd.read_csv(os.path.join(H.ROOT, "results", "metrics", "runtime_alone.csv")); f, a = plt.subplots(figsize=(3.85, 2.75)); f.subplots_adjust(left=.27, right=.93, top=.86, bottom=.2)
    for i, p in enumerate(P4):
        r = q[q.plant == p].iloc[0]; a.plot([r.p50, r.p99], [i, i], color=C["coin"], lw=2); [a.plot(r[k], i, m, color=C["coin"], ms=8, mec=SURF, mew=1.2) for k, m in (("p50", "o"), ("p95", "s"), ("p99", "D"))]
    [a.plot([], [], m, color=C["coin"], label=k, ms=7) for k, m in (("p50", "o"), ("p95", "s"), ("p99", "D"))]; a.legend(loc="lower center", bbox_to_anchor=(.4, .98), ncol=3, fontsize=11, handletextpad=.1, columnspacing=.9)
    a.axvline(50, color=MUT, lw=1.4, dashes=(5, 3)); a.text(48.5, 3.42, "50 ms limit", ha="right", fontsize=11, color=INK); a.set_yticks(range(4), [NAME[p] for p in P4], fontsize=11.5); a.set_ylim(3.6, -.5); a.set_xlim(0, 53); a.set_xlabel("ms per control step", fontsize=12); a.grid(axis="x", color=GRID, lw=.8); a.spines["left"].set_visible(False); save(f, "fig7c_runtime")


if __name__ == "__main__":
    for n in sys.argv[1:] or ["cold", "novelty", "costs", "returns", "sharing", "schedule", "three", "runtime"]: globals()[n]()
