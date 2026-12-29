"""Context metrics. True labels enter here only, after the run. `path`: inferred label per trial (diag()['map_path']); `truth`: true labels.
The probabilistic metrics read GPCOIN.log: histories, their priors over contexts and the evidence after every step.
Inside one history an inferred context stands for the true context that holds most of its earlier trials (ties: the latest);
'new' stands for any true context not seen before. No alignment of labels across histories is needed."""
import numpy as np
from collections import Counter
from scipy.optimize import linear_sum_assignment


def contingency(path, truth):
    """Count matrix (inferred labels x true contexts)."""
    a, b = np.unique(list(path), return_inverse=True)[1], np.unique([str(t) for t in truth], return_inverse=True)[1]
    M = np.zeros((a.max() + 1, b.max() + 1), int)
    np.add.at(M, (a, b), 1)
    return M


def matched_accuracy(path, truth):
    """Share of trials labelled correctly under the best one-to-one matching of labels."""
    M = contingency(path, truth)
    r, c = linear_sum_assignment(-M)
    return M[r, c].sum() / M.sum()


def adjusted_rand(path, truth):
    """Adjusted Rand index between inferred and true partition (1 = same, 0 = chance)."""
    M = contingency(path, truth)
    c2 = lambda x: (x * (x - 1) / 2).sum()
    s, a, b, n = c2(M), c2(M.sum(1)), c2(M.sum(0)), c2(np.array([M.sum()]))
    if n == 0: return 1.0
    e, m = a * b / n, (a + b) / 2
    return 1.0 if m == e else (s - e) / (m - e)


def partition_counts(path, truth):
    """fragmentation: mean number of memories per true context; merging: mean number of true contexts per memory (1 = ideal)."""
    M = contingency(path, truth) > 0
    return dict(fragmentation=M.sum(0).mean(), merging=M.sum(1).mean(), n_memories=M.shape[0], n_true=M.shape[1])


def birth_delay(path, truth):
    """Per true context: number of its trials before one is given a memory born for it (created on a trial of that context). None = never."""
    born = {}
    for j, c in zip(path, truth): born.setdefault(j, c)
    out = {}
    for c in dict.fromkeys(truth):
        own = [born[j] == c for j, t in zip(path, truth) if t == c]
        out[c] = own.index(True) if True in own else None
    return out


def _category(path, truth):
    """True context represented by each inferred label of a history, from completed trials only."""
    cat = {}
    for j in set(path):
        t = [truth[i] for i in range(len(path)) if path[i] == j]
        n = Counter(t); top = max(n.values())
        cat[j] = next(x for x in reversed(t) if n[x] == top)
    return cat


def truth_probability(rec, truth, n, step=None):
    """P(each category) at trial n: step=None -> context prior before any data of the trial; else after `step` observations."""
    seen = set(truth[:n])
    logp = rec["lp"] if step in (None, 0) else rec["lp"] + rec["E"][step][[c[2] for c in rec["child"]]]
    p = np.exp(logp - logp.max()); p /= p.sum()
    out = {}
    cats = [_category(h, truth) for h in rec["paths"]]
    for (h, j, _), v in zip(rec["child"], p):
        k = cats[h].get(j, "<new>")
        out[k] = out.get(k, 0.0) + v
    return out, (truth[n] if truth[n] in seen else "<new>")


def transition_log_score(log, truth, floor=1e-6):
    """Mean log p(true context of trial n | history) before the trial's data, n >= 1."""
    return float(np.mean([np.log(max(p.get(t, 0.0), floor)) for p, t in
                          (truth_probability(r, truth, n) for n, r in enumerate(log) if n > 0)]))


def context_calibration(log, truth, step=-1, bins=10):
    """Brier score (sum over categories), mean p(true), and reliability table (mean p, frequency, count) after `step` observations."""
    P, H, brier, ptrue = [], [], [], []
    for n, r in enumerate(log):
        if n == 0: continue
        p, t = truth_probability(r, truth, n, step)
        cats = set(p) | {t}
        brier.append(sum((p.get(c, 0.0) - (c == t))**2 for c in cats)); ptrue.append(p.get(t, 0.0))
        for c in cats: P.append(p.get(c, 0.0)); H.append(c == t)
    P, H = np.array(P), np.array(H, float)
    b = np.minimum((P * bins).astype(int), bins - 1)
    tab = [(P[b == i].mean(), H[b == i].mean(), int((b == i).sum())) for i in range(bins) if (b == i).any()]
    return dict(brier=float(np.mean(brier)), p_true=float(np.mean(ptrue)), reliability=tab,
                ece=float(sum(c * abs(m - f) for m, f, c in tab) / P.size))


def prequential_nll(logevs, n_steps):
    """Mean negative log predictive density per control step; logevs = trial log evidences (GPCOIN: [r['logev'] for r in L.log])."""
    return -float(np.sum(logevs)) / n_steps


def summary(path, truth):
    """All label metrics of one run as a dict."""
    d = birth_delay(path, truth); v = [x for x in d.values() if x is not None]
    return dict(accuracy=matched_accuracy(path, truth), ari=adjusted_rand(path, truth), birth_delay=float(np.mean(v)) if v else None,
                never_born=sum(x is None for x in d.values()), **partition_counts(path, truth))
