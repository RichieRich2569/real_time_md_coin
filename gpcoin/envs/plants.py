"""Physical plants with a known nominal model and hidden context parameters theta (numba, batched RK4, zero-order-hold input).

State x = [positions, velocities], nx = 2 p. True model x' = f(x, u; theta); nominal model = the same RK4 map at theta_nom
(for the linear nominals it is the exactly equivalent matrix map). Residual (contract):
    y = (v' - v'_nom) / Y_SCALE on the p velocity channels;  step_model: v' = v'_nom + Ys y, q' = q'_nom + Ys y dt/2.
Plants (kind): msdstrong and pend follow the prior study gpcc/plant.py (anchors: strongly nonlinear / near-linear control);
twomass = two masses, nonlinear coupling, force on mass 1, position of mass 2 tracked; cartpole = cart with a HANGING pole and payload
(crane), payload position tracked; msdamb / msdnosep = ambiguity cases: the actuator boosts or stalls beyond
|u| = u0 and is identical below; msdnosep bounds the input at u0, so no admissible action separates the contexts.
Process noise acts on velocities only. Every number here is frozen; see FROZEN.md for how it was chosen (oracle and nominal only).
"""
import math
from collections import namedtuple
import numpy as np
from numba import njit

MSD, PEND, TWOMASS, CART = 0, 1, 2, 3
# everything the numba kernels need; Q = (Qz, Qzd, R, Qf), qx = extra diagonal state cost, C = tracked combination of positions
Par = namedtuple("Par", "kind sub dt lin A B thn xs us ys C qx Q u_max xlim")


@njit(cache=True)
def deriv(kind, x, u, th, dx):
    """State derivative dx of plant `kind` at state x, input u and parameters th (their meaning is given in the comments)."""
    if kind == MSD:      # th = [q^3, 1.5tanh3q, .5v|v|, 1.2tanh5v, sin2q, u] coefficients (gpcc), extra actuator slope beyond |u| > u0, u0
        q, v = x[0], x[1]
        F = th[0] * q ** 3 + th[2] * 0.5 * v * abs(v) + th[5] * u
        if th[1] != 0: F += th[1] * 1.5 * math.tanh(3 * q)
        if th[3] != 0: F += th[3] * 1.2 * math.tanh(5 * v)
        if th[4] != 0: F += th[4] * math.sin(2 * q)
        if abs(u) > th[7]: F -= th[6] * (u - th[7] if u > 0 else u + th[7])
        dx[0] = v; dx[1] = u - q - 0.3 * v - F
    elif kind == PEND:   # th = [m, friction mu, torsional spring, actuator gain, linearised?]
        q, v = x[0], x[1]
        s = q if th[4] > 0 else math.sin(q)
        dx[0] = v
        dx[1] = (th[3] * u - th[0] * 3.0 * s - 0.3 * v - th[1] * math.tanh(5 * v) - th[2] * q) / th[0]
    elif kind == TWOMASS:  # th = [a, s, b_vv, mu, gain, m2, g_s]; coupling force kc d + bc d' + a d^3 + s tanh(3d), d = q1 - q2
        q1, q2, v1, v2 = x[0], x[1], x[2], x[3]
        d = q1 - q2
        Fc = 2.0 * d + 0.3 * (v1 - v2) + th[0] * d ** 3
        if th[1] != 0: Fc += th[1] * math.tanh(3 * d)
        F1 = q1 + 0.3 * v1; F2 = 0.2 * v2 + th[2] * v2 * abs(v2)          # nominal springs/dampers and quadratic drag on mass 2
        if th[3] != 0: F2 += th[3] * math.tanh(5 * v2)                    # smooth dry friction on mass 2
        if th[6] != 0: F2 += th[6] * math.tanh(3 * q2)                    # saturating ground spring on mass 2
        dx[0] = v1; dx[1] = v2
        dx[2] = th[4] * u - F1 - Fc; dx[3] = (Fc - F2) / th[5]
    else:                # th = [payload m, length l, cart friction, gain, cart spring, cart cubic spring, pole friction]; pole hangs at 0
        p, a, v, w = x[0], x[1], x[2], x[3]
        m, l = th[0], th[1]
        s, c = math.sin(a), math.cos(a)
        F = th[3] * u - 0.5 * v - th[4] * p - th[5] * p ** 3
        if th[2] != 0: F -= th[2] * math.tanh(5 * v)
        tau = -(0.05 * w + th[6] * w * abs(w)) / (m * l)                  # pole damping, acceleration units
        # (1+m) v' + m l c w' = F + m l s w^2 ;  l w' + c v' = -g s + tau
        vd = (F + m * l * s * w * w + m * c * (9.81 * s - tau)) / (1.0 + m * s * s)
        dx[0] = v; dx[1] = w; dx[2] = vd; dx[3] = (-9.81 * s + tau - c * vd) / l


@njit(cache=True)
def step_true_nb(P, X, U, th, out):
    """One control step of the true dynamics for a batch, RK4 with P.sub substeps, written into out."""
    n = X.shape[1]; h = P.dt / P.sub
    x, y, k1, k2, k3, k4 = np.empty(n), np.empty(n), np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    for i in range(X.shape[0]):
        for j in range(n): x[j] = X[i, j]
        for _ in range(P.sub):
            deriv(P.kind, x, U[i], th, k1)
            for j in range(n): y[j] = x[j] + h / 2 * k1[j]
            deriv(P.kind, y, U[i], th, k2)
            for j in range(n): y[j] = x[j] + h / 2 * k2[j]
            deriv(P.kind, y, U[i], th, k3)
            for j in range(n): y[j] = x[j] + h * k3[j]
            deriv(P.kind, y, U[i], th, k4)
            for j in range(n): x[j] += h / 6 * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j])
        for j in range(n): out[i, j] = x[j]


@njit(cache=True)
def step_nom_nb(P, X, U, out):
    """One control step of the nominal model for a batch, written into out."""
    if not P.lin:
        step_true_nb(P, X, U, P.thn, out)
        return
    n = X.shape[1]
    for i in range(X.shape[0]):
        for j in range(n):
            s = P.B[j] * U[i]
            for k in range(n): s += P.A[j, k] * X[i, k]
            out[i, j] = s


@njit(cache=True)
def add_residual_nb(P, Xn, Y):
    """Add normalised residuals Y to nominal next states Xn in place (velocity, and position by dt/2)."""
    p = Y.shape[1]
    for i in range(Y.shape[0]):
        for j in range(p):
            e = Y[i, j] * P.ys[j]
            Xn[i, p + j] += e; Xn[i, j] += e * P.dt / 2


@njit(cache=True)
def xi_nb(P, X, U, out):
    """Normalised GP input [state, input] for a batch, written into out."""
    n = X.shape[1]
    for i in range(X.shape[0]):
        for j in range(n): out[i, j] = X[i, j] / P.xs[j]
        out[i, n] = U[i] / P.us


@njit(cache=True)
def stage_nb(P, X, U, r, rd, w, J):   # J += w * stage cost of state X reached with input U
    """Add w times the stage cost of states X to J."""
    p = len(P.C); Q = P.Q
    for i in range(X.shape[0]):
        z = 0.0; zd = 0.0; c = 0.0
        for j in range(p):
            z += P.C[j] * X[i, j]; zd += P.C[j] * X[i, p + j]
        for j in range(2 * p): c += P.qx[j] * X[i, j] ** 2
        J[i] += w * (c + Q[0] * (z - r) ** 2 + Q[1] * (zd - rd) ** 2 + Q[2] * U[i] ** 2)


class Plant:
    """One physical family. contexts: name -> theta; dev / heldout: disjoint splits; novelty[split] = {A, Anear, Arel, D}."""

    def __init__(s, name, kind, thn, contexts, dev, heldout, novelty, xs, ys, C, Q, qx, u_max, H, xlim, r_max, noise_sd,
                 pd, sub=2, lin=True, desc=None, u_scale=None):
        s.name, s.kind, s.contexts, s.dev, s.heldout, s.novelty = name, kind, contexts, dev, heldout, novelty
        s.dt, s.u_max, s.H, s.nu, s.r_max, s.pd, s.desc = 0.05, float(u_max), H, 1, r_max, np.array(pd, float), desc or {}
        s.nx = len(xs); s.p = s.nx // 2; s.d = s.nx + 1
        s.theta_nom = np.array(thn, float)
        s.noise_sd = np.array(noise_sd, float); s.noise = s.noise_sd ** 2       # normalised residual units
        f = lambda a: np.array(a, float)
        s.P = Par(kind, sub, s.dt, False, np.zeros((s.nx, s.nx)), np.zeros(s.nx), s.theta_nom, f(xs), float(u_scale or u_max), f(ys), f(C), f(qx), f(Q),
                  s.u_max, f(xlim))
        if lin:   # the RK4 map of a linear system is linear: read its matrices off unit vectors
            I = np.eye(s.nx)
            s.P = s.P._replace(lin=True, A=s._map(I, np.zeros(s.nx), s.theta_nom).T.copy(), B=s._map(np.zeros((1, s.nx)), np.ones(1), s.theta_nom)[0].copy())

    def _map(s, X, U, th):
        out = np.empty((len(X), s.nx)); step_true_nb(s.P, X, U, th, out); return out

    def _in(s, X, U):
        X = np.ascontiguousarray(np.atleast_2d(X), dtype=float)
        return X, np.ascontiguousarray(np.broadcast_to(np.ravel(U), (len(X),)), dtype=float)

    def theta(s, th):
        """Parameters of a context given by name (or passed through as an array)."""
        return s.contexts[th] if isinstance(th, str) else np.asarray(th, float)

    def step_true(s, X, U, theta):
        """Noise-free next states under context theta."""
        return s._map(*s._in(X, U), s.theta(theta)).reshape(np.shape(X))

    def step_nom(s, X, U):
        """Next states under the nominal model."""
        X2, U2 = s._in(X, U); out = np.empty_like(X2); step_nom_nb(s.P, X2, U2, out)
        return out.reshape(np.shape(X))

    def sample(s, x, u, theta, rng):
        """One noisy next state under context theta (process noise on the velocities)."""
        xn = s.step_true(x, u, theta); xn[..., s.p:] += s.P.ys * s.noise_sd * rng.standard_normal(xn[..., s.p:].shape)
        return xn

    def step_model(s, X, U, Y):
        """Next states of nominal model + normalised residual Y (m, p)."""
        Xn = np.atleast_2d(s.step_nom(X, U)); add_residual_nb(s.P, Xn, np.ascontiguousarray(np.atleast_2d(Y), dtype=float))
        return Xn.reshape(np.shape(X))

    def residual(s, X, U, Xn):
        """Normalised residual (m, p) that explains next states Xn: the observation y a learner receives."""
        return (np.atleast_2d(Xn) - np.atleast_2d(s.step_nom(X, U)))[:, s.p:] / s.P.ys

    def xi(s, X, U):
        """Normalised learner input (m, d) = [state, input]."""
        X, U = s._in(X, U); out = np.empty((len(X), s.d)); xi_nb(s.P, X, U, out)
        return out

    def stage(s, X, U, r, rd=None):
        """Cost of the states X reached with inputs U; r = [z_ref, zdot_ref] (a reference row), or the two scalars r, rd."""
        r, rd = (r[0], r[1]) if rd is None else (r, rd)
        X, U = s._in(X, U); J = np.zeros(len(X)); stage_nb(s.P, X, U, float(r), float(rd), 1.0, J)
        return J

    def output(s, X):
        """Tracked output of states X."""
        return np.asarray(X)[..., :s.p] @ s.P.C
    def failed(s, x):
        """True if the state is non-finite or outside the plant limits."""
        return bool(not np.all(np.isfinite(x)) or np.any(np.abs(x) > s.P.xlim))

    def reference(s, kind, T_total, rng):
        """(T_total + H + 1, 2) rows [z_ref, zdot_ref]. step: new level every 2 s; sine: 0.4 of the plant frequency scale; mix: sine + square."""
        n = T_total + s.H + 1; t = np.arange(n) * s.dt; a = s.r_max; f0 = s.desc.get("f_ref", 0.4)
        if kind == "step":
            r = np.repeat(rng.uniform(-a, a, n // 40 + 1), 40)[:n]
        elif kind == "sine":
            r = 0.85 * a * np.sin(2 * np.pi * f0 * t + rng.uniform(0, 2 * np.pi))
        else:
            r = 0.5 * a * np.sin(2 * np.pi * 0.85 * f0 * t + rng.uniform(0, 2 * np.pi)) + 0.42 * a * np.sign(np.sin(2 * np.pi * 0.15 * t + rng.uniform(0, 6)))
        r = np.clip(r, -a, a)
        return np.stack([r, np.zeros(n) if kind == "step" else np.clip(np.gradient(r, s.dt), -3, 3)], 1)


def _msd(act=0.0, u0=99.0, **kw):
    c = np.zeros(8); c[6], c[7] = act, u0
    for k, a in kw.items(): c[["cub", "tq", "vv", "tv", "sin", "gain"].index(k)] = a
    return c


def _pend(m=1.0, mu=0.0, ks=0.0, g=1.0, lin=0.0): return np.array([m, mu, ks, g, lin])
def _two(a=0.0, s=0.0, bvv=0.0, mu=0.0, g=1.0, m2=1.0, gs=0.0): return np.array([a, s, bvv, mu, g, m2, gs])
def _cart(m=0.3, l=0.6, fc=0.0, g=1.0, ks=0.0, kc=0.0, fp=0.0): return np.array([m, l, fc, g, ks, kc, fp])


SD = {"weak": 1.0, "strong": 4.0}     # process-noise sd multiplier


def make_plant(name, noise="weak"):
    """Build a plant by name with 'weak' or 'strong' process noise."""
    k = SD[noise]; full = name + ("" if noise == "weak" else "_strong_noise")
    if name in ("msdstrong", "msdamb", "msdnosep"):
        base = dict(kind=MSD, thn=_msd(), xs=[1.2, 2.5], ys=[0.1], C=[1.0], Q=[10.0, 0.1, 0.01, 3.0], qx=[0, 0], u_max=6.0, H=15, xlim=[3.0, 15.0],
                    r_max=1.2, noise_sd=[0.05 * k], pd=[4.0, 1.0], sub=5)
        if name == "msdstrong":
            ctx = {"2.5q3": _msd(cub=2.5), "3.75tanh3q": _msd(tq=2.5), "1.25v|v|": _msd(vv=2.5), "3tanh5v": _msd(tv=2.5),
                   "2.9q3": _msd(cub=2.9), "2.5q3+fric": _msd(cub=2.5, tv=1.0), "-0.6q3-1.5tanh3q": _msd(cub=-0.6, tq=-1.0),
                   "3sin2q": _msd(sin=3.0), "-3.75tanh3q": _msd(tq=-2.5), "q3+2.4tanh5v": _msd(cub=1.0, tv=2.0), "-1.5sin2q+v|v|": _msd(sin=-1.5, vv=2.0),
                   "1.5tanh3q+3q3": _msd(tq=1.0, cub=3.0), "3.4sin2q": _msd(sin=3.4), "3sin2q+v|v|": _msd(sin=3.0, vv=1.5)}
            return Plant(full, contexts=ctx, dev=["2.5q3", "3.75tanh3q", "1.25v|v|", "3tanh5v"],
                         heldout=["3sin2q", "-3.75tanh3q", "q3+2.4tanh5v", "-1.5sin2q+v|v|", "1.5tanh3q+3q3"],
                         novelty=dict(dev=dict(A="2.5q3", Anear="2.9q3", Arel="2.5q3+fric", D="-0.6q3-1.5tanh3q"),
                                      heldout=dict(A="3sin2q", Anear="3.4sin2q", Arel="3sin2q+v|v|", D="-3.75tanh3q")), **base)
        # ambiguity: identical for |u| <= u0 = 3; beyond it the actuator force has slope 1 + act (boost) or 1 - |act| (stall)
        W = {"boost": _msd(act=1.0, u0=3.0), "stall": _msd(act=-0.7, u0=3.0), "free": _msd(),
             "boost_h": _msd(act=0.8, u0=2.7, vv=1.0), "stall_h": _msd(act=-0.6, u0=2.7, vv=1.0)}
        if name == "msdnosep": base.update(u_max=2.7, u_scale=6.0)
        return Plant(full, contexts=W, dev=["boost", "stall"], heldout=["boost_h", "stall_h"], novelty={}, desc=dict(ambiguous=("boost", "stall"), u0=3.0), **base)
    if name == "pend":
        ctx = {"m0.6": _pend(0.6), "m1.0+fric": _pend(1.0, 0.5), "m1.4": _pend(1.4), "m1.8+fric": _pend(1.8, 0.5),
               "m1.55": _pend(1.55), "m1.4+fric": _pend(1.4, 0.4), "m0.7,g1.2": _pend(0.7, g=1.2),
               "m1.2+fric": _pend(1.2, 0.25), "m2.2": _pend(2.2), "m0.8,g0.6": _pend(0.8, g=0.6), "m1,ks2": _pend(1.0, ks=2.0), "m1.6,g1.5": _pend(1.6, g=1.5),
               "m2.0": _pend(2.0), "m2.2+fric": _pend(2.2, 0.4)}
        return Plant(full, PEND, _pend(lin=1.0), ctx, ["m0.6", "m1.0+fric", "m1.4", "m1.8+fric"], ["m1.2+fric", "m2.2", "m0.8,g0.6", "m1,ks2", "m1.6,g1.5"],
                     dict(dev=dict(A="m1.4", Anear="m1.55", Arel="m1.4+fric", D="m0.7,g1.2"),
                          heldout=dict(A="m2.2", Anear="m2.0", Arel="m2.2+fric", D="m0.8,g0.6")),
                     xs=[1.2, 2.5], ys=[0.1], C=[1.0], Q=[10.0, 0.1, 0.01, 3.0], qx=[0, 0], u_max=6.0, H=15, xlim=[3.0, 15.0], r_max=1.2,
                     noise_sd=[0.05 * k], pd=[4.0, 1.0], sub=5)
    if name == "twomass":
        ctx = {"hard": _two(a=4.0), "sat": _two(s=2.5, gs=1.5), "drag,g0.6": _two(bvv=1.0, g=0.6), "fric,g1.5": _two(mu=1.0, g=1.5),
               "hard+": _two(a=4.8), "hard+fric": _two(a=4.0, mu=0.6), "soft,m0.6,g1.5": _two(s=-0.4, g=1.5, m2=0.6),
               "hard,gs": _two(a=2.5, gs=2.0), "gs-": _two(gs=-1.5), "m2=2": _two(m2=2.0, bvv=0.5), "sat,g0.7": _two(s=1.5, mu=0.8, g=0.7),
               "drag,g1.6": _two(bvv=1.5, a=1.0, g=1.6), "hard,gs+": _two(a=2.9, gs=2.3), "hard,gs,fric": _two(a=2.5, gs=2.0, mu=0.6)}
        return Plant(full, TWOMASS, _two(), ctx, ["hard", "sat", "drag,g0.6", "fric,g1.5"], ["hard,gs", "gs-", "m2=2", "sat,g0.7", "drag,g1.6"],
                     dict(dev=dict(A="hard", Anear="hard+", Arel="hard+fric", D="soft,m0.6,g1.5"),
                          heldout=dict(A="hard,gs", Anear="hard,gs+", Arel="hard,gs,fric", D="gs-")),
                     xs=[1.5, 1.2, 3.0, 2.5], ys=[0.1, 0.1], C=[0.0, 1.0], Q=[10.0, 0.1, 0.005, 3.0], qx=[0, 0, 0.02, 0], u_max=8.0, H=20,
                     xlim=[5.0, 4.0, 25.0, 20.0], r_max=1.0, noise_sd=[0.05 * k, 0.05 * k], pd=[3.0, 0, 1.0, 0], sub=3, desc=dict(f_ref=0.25))
    if name == "cartpole":
        ctx = {"m1.5,l1.0": _cart(m=1.5, l=1.0), "fric4": _cart(fc=4.0), "m1.0,l0.3": _cart(m=1.0, l=0.3), "ks-4": _cart(ks=-4.0),
               "m1.7,l1.05": _cart(m=1.7, l=1.05), "m1.5,l1.0,fric": _cart(m=1.5, l=1.0, fc=1.5), "l0.3,ks-4,g1.3": _cart(l=0.3, ks=-4.0, g=1.3),
               "fric3,g0.7": _cart(fc=3.0, g=0.7), "m2,cub-3": _cart(m=2.0, kc=-3.0), "l0.35,ks-3": _cart(m=0.8, l=0.35, ks=-3.0),
               "m1.2,l1.2,polefric": _cart(m=1.2, l=1.2, fp=0.3), "cub-3,g1.3": _cart(kc=-3.0, g=1.3),
               "fric3.4,g0.7": _cart(fc=3.4, g=0.7), "fric3,g0.7,m1": _cart(m=1.0, fc=3.0, g=0.7)}
        return Plant(full, CART, _cart(), ctx, ["m1.5,l1.0", "fric4", "m1.0,l0.3", "ks-4"],
                     ["fric3,g0.7", "m2,cub-3", "l0.35,ks-3", "m1.2,l1.2,polefric", "cub-3,g1.3"],
                     dict(dev=dict(A="m1.5,l1.0", Anear="m1.7,l1.05", Arel="m1.5,l1.0,fric", D="l0.3,ks-4,g1.3"),
                          heldout=dict(A="fric3,g0.7", Anear="fric3.4,g0.7", Arel="fric3,g0.7,m1", D="cub-3,g1.3")),
                     xs=[1.2, 0.8, 2.5, 4.0], ys=[0.1, 0.2], C=[1.0, 0.6], Q=[10.0, 0.1, 0.005, 3.0], qx=[0, 1.0, 0, 0.05], u_max=8.0, H=20,
                     xlim=[4.0, 1.57, 20.0, 40.0], r_max=1.0, noise_sd=[0.05 * k, 0.05 * k], pd=[4.0, 0, 2.0, 0], sub=2, lin=False, desc=dict(f_ref=0.25))
    raise KeyError(name)


NAMES = ["msdstrong", "pend", "twomass", "cartpole", "msdamb", "msdnosep"]
PLANTS = {p.name: p for p in (make_plant(n, z) for z in SD for n in NAMES)}
