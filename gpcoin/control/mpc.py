"""One CEM-MPC for every model and decision rule: same objective, horizon, sampling budget, warm start, bounds and fallback.

At each step, CEM (cross-entropy method) samples `pop` input sequences of length H, scores them by rolling a model forward, refits a
Gaussian to the `elite` best and repeats `iters` times; the first input of the final mean is applied and the shifted mean warm-starts
the next step. Cost of a sequence: sum_t q_t stage(x_{t+1}, u_t, ref_{t+1}), q_t = 1 and q_{H-1} = Qf. Settings: see CFG and envs/FROZEN.md.

Rules (belief = [(weight, mem, tag)], sorted; context held fixed over the horizon):
  map       plan with the most probable memory only
  mean      plan with the weighted mean dynamics, sum_j w_j mu_j(x, u) at each predicted state
  moment    as mean, plus the expected quadratic cost of the moment-matched variance
            v = sum_j w_j (var_j + mu_j^2) - (sum_j w_j mu_j)^2 (latent variance; the constant process noise is dropped). The variance is
            propagated by the nominal model linearised at the current state and the GP Jacobian is ignored (as in the prior study).
            Needs mem.predict(var=True) at every node, so it is much slower than the others; time is logged.
  expected  one common input sequence, weighted sum of the costs under each memory (scenario MPC). With fsample=True each memory is
            replaced by one coherent posterior function draw per act(), the same at every step and candidate (see sample_fast; independent memories only)
  blend     weighted average of the first inputs of independently optimised plans (same random numbers for each)
  true      oracle dynamics (set_truth(theta));   nominal   zero residual
Multi-memory rules drop memories with weight < 0.02 and renormalise. Evaluation budget is per dynamics hypothesis: expected and blend
cost K rollouts per candidate (reported as n_memories_used).
Fallback (counted): candidates whose predicted state leaves the plant limits or is non-finite score inf. If no candidate is finite, or the
predicted mean is non-finite, replan with the nominal model at the same budget (fallback = 1); if that also fails apply u = 0 (fallback = 2).
"""
import time
import numpy as np
from numba import njit
from gpcoin.envs.plants import step_true_nb, step_nom_nb, add_residual_nb, xi_nb, stage_nb
try:
    from gpcoin.models.gp import fast_mean, fast_mean_var, pack_fast
except ImportError:            # models not built yet: oracle and nominal rules still work
    fast_mean = None

CFG = dict(pop=64, iters=3, elite=8, std0=0.4, std_min=0.02, rho=0.6, wmin=0.02)      # std in units of u_max; chosen by audit, see FROZEN.md


@njit(cache=True)
def _smooth(Z, rho):      # AR(1) correlation along the horizon, unit variance (smooth candidates need fewer samples)
    b = np.sqrt(1 - rho * rho)
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            for t in range(1, Z.shape[2]): Z[i, j, t] = rho * Z[i, j, t - 1] + b * Z[i, j, t]
    return Z


@njit(cache=True)
def _score(P, X, U, refs, t, H, J):
    # stage cost of the new states; kill candidates outside the limits (state reset to 0 so later arithmetic stays finite)
    n = X.shape[1]
    stage_nb(P, X, U, refs[t + 1, 0], refs[t + 1, 1], P.Q[3] if t == H - 1 else 1.0, J)
    for i in range(X.shape[0]):
        for j in range(n):
            if not abs(X[i, j]) <= P.xlim[j]:
                J[i] = np.inf
                for k in range(n): X[i, k] = 0.0
                break


@njit(cache=True)
def roll_true(P, x0, Us, refs, th):          # th = plant theta (oracle)
    """Cost of each input sequence in Us (m, H) from x0 under the true dynamics with parameters th."""
    m, H = Us.shape; X = np.empty((m, len(x0))); X[:] = x0; Xn = np.empty_like(X); J = np.zeros(m)
    for t in range(H):
        U = Us[:, t].copy(); step_true_nb(P, X, U, th, Xn); X, Xn = Xn, X; _score(P, X, U, refs, t, H, J)
    return J


@njit(cache=True)
def roll_nom(P, x0, Us, refs):
    """Cost of each input sequence in Us (m, H) from x0 under the nominal model."""
    m, H = Us.shape; X = np.empty((m, len(x0))); X[:] = x0; Xn = np.empty_like(X); J = np.zeros(m)
    for t in range(H):
        U = Us[:, t].copy(); step_nom_nb(P, X, U, Xn); X, Xn = Xn, X; _score(P, X, U, refs, t, H, J)
    return J


if fast_mean is not None:
    @njit(cache=True)
    def roll_gp(P, x0, Us, refs, fast):      # nominal + GP posterior mean, one memory
        """Cost of each input sequence in Us (m, H) from x0 under nominal model + posterior mean `fast` of one memory."""
        m, H = Us.shape; n = len(x0); X = np.empty((m, n)); X[:] = x0; Xn = np.empty_like(X); J = np.zeros(m); Xi = np.empty((m, n + 1))
        for t in range(H):
            U = Us[:, t].copy(); xi_nb(P, X, U, Xi); Y = fast_mean(Xi, *fast)
            step_nom_nb(P, X, U, Xn); add_residual_nb(P, Xn, Y); X, Xn = Xn, X; _score(P, X, U, refs, t, H, J)
        return J


def var_weights(plant, x0, H):
    """W (H, p): cost of one unit of normalised residual variance injected at step t, sum_{s>=t} q_s g_i' (A^{s-t})' Q A^{s-t} g_i."""
    P, n, p = plant.P, plant.nx, plant.p; e = 1e-4
    A = P.A if P.lin else ((plant.step_nom(x0 + e * np.eye(n), np.zeros(n)) - plant.step_nom(x0 - e * np.eye(n), np.zeros(n))) / (2 * e)).T
    Q = np.diag(P.qx).copy(); C2 = np.outer(P.C, P.C); Q[:p, :p] += P.Q[0] * C2; Q[p:, p:] += P.Q[1] * C2
    G = np.vstack([np.diag(P.ys) * P.dt / 2, np.diag(P.ys)])
    W, M = np.empty((H, p)), np.zeros((n, n))
    for t in range(H - 1, -1, -1):
        M = A.T @ M @ A + Q * (P.Q[3] if t == H - 1 else 1.0)
        W[t] = np.einsum("ji,jk,ki->i", G, M, G)
    return W


def sample_fast(mem, Z, rng):
    """One posterior function draw as a fast_mean tuple. With r = g - mu the posterior deviation, delta ~ N(0, S), S = cov(r(Z)):
        g(x) = mu(x) + k_post(x, Z) S^-1 delta,   k_post(x, Z) = k(x, Z) - k(x, X) (K + lam I)^-1 k(X, Z),
    i.e. exact joint draws at the anchor inputs Z (the predicted trajectory of the warm start), smoothly interpolated and reverting to the
    posterior mean away from Z. A COINMemory first draws its retention. Linear memories: an exact weight draw. Outputs are independent given the inputs."""
    if type(mem).__name__ == "COINMemory": return sample_fast(mem.members[rng.choice(len(mem.members), p=mem.weights)], Z, rng)   # draw a, then g | a
    if type(mem).__name__ not in ("ExactMemory", "LinearMemory"): raise NotImplementedError("fsample: independent memories only")
    P = mem.prior
    if hasattr(mem, "W"):
        F = list(mem.fast()); W = np.stack([mem.W[:, o] + np.sqrt(P.scale[o]) * np.linalg.cholesky(mem.P[P.q[o]] + 1e-10 * np.eye(len(mem.W)))
                                            @ rng.standard_normal(len(mem.W)) for o in range(P.p)], 1)
        F[6 if mem.linear else 7] = np.ascontiguousarray(W)
        return tuple(F)
    n, m = mem.n, len(Z); both = P.kH is not None; t, h = np.full(m, mem.clock), np.full(m, mem.head)
    Kzz = P.cov(Z, t, h); Kxz = np.ascontiguousarray(P.cov(mem.X, mem.t, mem.h, Z, t, h)); al = np.zeros((n + m, P.p)); al[:n] = mem.alpha[:n]
    for f in range(len(P.lam)):
        J = np.tril(mem.buf.J[f, :n, :n]); V = J @ Kxz; L = np.linalg.cholesky(Kzz - V.T @ V + 1e-6 * np.trace(Kzz) / m * np.eye(m))
        for o in np.flatnonzero(P.q == f):
            b = np.sqrt(P.scale[o]) * np.linalg.solve(L.T, rng.standard_normal(m))              # S^-1 delta with delta = L eps
            al[n:, o] = b; al[:n, o] -= J.T @ (V @ b)
    one = np.ones(m); X = np.vstack([mem.X, Z]); wS, wH = np.append(mem.wS[:n], one), np.append(mem.wH[:n], one)
    k = np.flatnonzero(wH) if both else np.zeros(0, np.int64)
    return pack_fast(X, al * wS[:, None], X[k], (al * wH[:, None])[k], P.hS, P.hH)


def merge_fast(fs, w):
    """fast_mean tuple of the weighted sum of means sum_j w_j mu_j; None if the memories do not share lengthscales and features."""
    a = fs[0]
    if any(not all(np.array_equal(a[k], f[k]) for k in (2, 5, 8)) for f in fs[1:]): return None
    cat = lambda k, s: np.ascontiguousarray(np.concatenate([f[k] * (wj if s else 1.0) for f, wj in zip(fs, w)]))
    return (cat(0, 0), cat(1, 1), a[2], cat(3, 0), cat(4, 1), a[5], sum(wj * f[6] for f, wj in zip(fs, w)), sum(wj * f[7] for f, wj in zip(fs, w)), a[8])


class Controller:
    """CEM-MPC for one plant. rule: how the belief over contexts is used (module docstring); fsample: plan with function draws instead of means;
    cfg overrides CFG. Call act() once per control step."""
    def __init__(s, plant, rule="map", rng_seed=0, fsample=False, **cfg):
        s.plant, s.rule, s.seed, s.fsample, s.cfg = plant, rule, rng_seed, fsample, {**CFG, **cfg}
        s.th = None; s.reset()

    def reset(s):
        """Restart the random streams and forget the warm start."""
        s.rng = np.random.default_rng(s.seed); s.frng = np.random.default_rng([s.seed, 1])      # frng: function draws only
        s.warm = np.zeros(s.plant.H); s.n_fallback = 0; s.n_act = 0

    def set_truth(s, theta):
        """Give the true context to the oracle rule 'true'."""
        s.th = s.plant.theta(theta)

    def _anchors(s, x):    # inputs along the warm-start plan under the nominal model, plus a perturbed copy
        U = s.warm; X = [x]
        for u in U[:-1]: X.append(s.plant.step_nom(X[-1], u))
        Z = s.plant.xi(np.clip(X, -s.plant.P.xlim, s.plant.P.xlim), U)
        return np.vstack([Z, Z + 0.2 * s.frng.standard_normal(Z.shape)])

    def _roll(s, mem, x=None):     # cost function of candidate sequences under one memory (None = nominal)
        P = s.plant.P
        if mem is None or (mem.n == 0 and not s.fsample): return lambda x, Us, R: roll_nom(P, x, Us, R)
        f = sample_fast(mem, s._anchors(x), s.frng) if s.fsample else mem.fast(); return lambda x, Us, R: roll_gp(P, x, Us, R, f)

    def _mix(s, mems, w, moment):
        P, pl = s.plant.P, s.plant
        act = [(wj, m, m.fast()) for wj, m in zip(w, mems) if m.n > 0]
        fv = []
        if moment:
            for wj, m in zip(w, mems):
                f = getattr(m, "fast_var", lambda: None)()
                fv.append((wj, (lambda Xi, f=f: fast_mean_var(Xi, *f)) if f is not None else (lambda Xi, m=m: m.predict(Xi, var=True))))

        f1 = merge_fast([a[2] for a in act], [a[0] for a in act]) if act and not moment else None
        if f1 is not None: return lambda x, Us, R: roll_gp(P, x, Us, R, f1)      # same function in one pass

        def J(x, Us, R):
            m, H = Us.shape; X = np.repeat(x[None], m, 0); Xi = np.empty((m, pl.d)); c = np.zeros(m)
            W = var_weights(pl, x, H) if moment else None
            for t in range(H):
                U = Us[:, t].copy(); xi_nb(P, X, U, Xi); Y = np.zeros((m, pl.p)); S = np.zeros((m, pl.p))
                if moment:
                    for wj, f in fv:
                        mu, v = f(Xi); Y += wj * mu; S += wj * (v + mu ** 2)
                    c += np.maximum(S - Y ** 2, 0.0) @ W[t]
                else:
                    for wj, _, f in act: Y += wj * fast_mean(Xi, *f)
                Xn = np.empty_like(X); step_nom_nb(P, X, U, Xn); add_residual_nb(P, Xn, Y); X = Xn
                _score(P, X, U, R, t, H, c)
            return c
        return J

    def _cem(s, x, R, cost, Z):
        c, um = s.cfg, s.plant.u_max; mean = s.warm.copy(); std = np.full(s.plant.H, c["std0"] * um)
        for it in range(c["iters"]):
            Us = np.clip(mean + std * Z[it], -um, um); Us[0] = mean
            J = cost(x, Us, R); ok = np.isfinite(J); k = min(c["elite"], int(ok.sum()))
            if k == 0: return None
            J = np.where(ok, J, np.inf); el = Us[np.argpartition(J, k - 1)[:k]]
            mean = el.mean(0); std = el.std(0) + c["std_min"] * um
        return mean if np.isfinite(cost(x, mean[None], R)[0]) else None

    def act(s, x, refs, belief=None):
        """refs: rows [z_ref, zdot_ref] for steps t .. t+H (H + 1 rows; row 0 is not used). Returns u (float), info."""
        t0 = time.perf_counter(); s.n_act += 1; H, c = s.plant.H, s.cfg
        x = np.array(x, float); R = np.ascontiguousarray(refs[:H + 1], dtype=float)
        Z = _smooth(s.rng.standard_normal((c["iters"], c["pop"], H)), c["rho"]); used = 1; P = s.plant.P
        if s.rule == "true": plan = s._cem(x, R, lambda x, Us, R: roll_true(P, x, Us, R, s.th), Z)
        elif s.rule == "nominal": plan = s._cem(x, R, s._roll(None), Z)
        elif s.rule == "map": plan = s._cem(x, R, s._roll(max(belief, key=lambda b: b[0])[1], x), Z)
        else:
            keep = [b for b in belief if b[0] >= c["wmin"]] or [max(belief, key=lambda b: b[0])]
            w = np.array([b[0] for b in keep], float); w /= w.sum(); mems = [b[1] for b in keep]; used = len(keep)
            if s.rule in ("mean", "moment"): plan = s._cem(x, R, s._mix(mems, w, s.rule == "moment"), Z)
            elif s.rule == "expected":
                fs = [s._roll(m, x) for m in mems]
                plan = s._cem(x, R, lambda x, Us, R: sum(wj * f(x, Us, R) for wj, f in zip(w, fs)), Z)
            elif s.rule == "blend":
                ps = [s._cem(x, R, s._roll(m, x), Z) for m in mems]
                plan = None if any(q is None for q in ps) else sum(wj * q for wj, q in zip(w, ps))
            else: raise KeyError(s.rule)
        fb = 0
        if plan is None: fb = 1; plan = s._cem(x, R, lambda x, Us, R: roll_nom(P, x, Us, R), Z)
        if plan is None: fb = 2; plan = np.zeros(H)
        s.n_fallback += fb > 0
        s.warm = np.append(plan[1:], plan[-1])
        return float(np.clip(plan[0], -s.plant.u_max, s.plant.u_max)), dict(plan_ms=1e3 * (time.perf_counter() - t0), n_memories_used=used, fallback=fb)

