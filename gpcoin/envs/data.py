"""Logged excitation data: identical physical transitions for every model (bounded exploratory input, several initial conditions).

Input = PD on the first position toward a random piecewise-constant target + PRBS + three-tone multisine, clipped to +-u_max.
excitation 'high' (default) or 'low' (small targets, 0.15 of the probing amplitude, small initial states).
"""
import numpy as np


def excite(plant, theta, T, rng, excitation="high"):
    """One trajectory: X (T, nx), U (T,), Xn (T, nx). Stops being driven by the target when |z| nears the limits (PD is stabilising)."""
    a = 1.0 if excitation == "high" else 0.15; th = plant.theta(theta); p = plant.p
    r = plant.r_max * (1.0 if excitation == "high" else 0.3)
    x = np.concatenate([rng.uniform(-0.8, 0.8, p) * r, rng.uniform(-0.8, 0.8, p) * r])
    if plant.kind == 2: x[1] = x[0] + rng.uniform(-0.3, 0.3) * r        # coupled masses start close together
    if plant.kind == 3: x[1] *= 0.6
    tgt = rng.uniform(-r, r); fr, ph = rng.uniform(0.2, 2.0, 3), rng.uniform(0, 2 * np.pi, 3); prbs = rng.choice([-1.0, 1.0])
    X, U, Xn = np.empty((T, plant.nx)), np.empty(T), np.empty((T, plant.nx)); um = plant.u_max
    for t in range(T):
        if rng.random() < 0.05: tgt = rng.uniform(-r, r)
        if rng.random() < 0.15: prbs = -prbs
        ms = np.sum(np.sin(2 * np.pi * fr * t * plant.dt + ph))
        u = plant.pd[0] * tgt - plant.pd @ x + a * um * (0.33 * prbs + 0.13 * ms)
        X[t], U[t] = x, np.clip(u, -um, um)
        x = plant.sample(x, U[t], th, rng); Xn[t] = x
    return X, U, Xn


def dataset(plant, theta, n, rng, T=40, excitation="high"):
    """n transitions from whole trajectories of length T. dict(X, U, Xn, xi, y, traj); split by traj, never by adjacent steps.
    A trajectory that leaves the state limits is dropped and redrawn (counted in 'dropped')."""
    parts, dropped = [], 0
    while len(parts) * T < n:
        tr = excite(plant, theta, T, rng, excitation)
        if np.any(np.abs(tr[2]) > plant.P.xlim) or not np.all(np.isfinite(tr[2])): dropped += 1
        else: parts.append(tr)
        if dropped > 200: raise RuntimeError(f"{plant.name}: excitation unstable")
    X, U, Xn = (np.concatenate([q[i] for q in parts])[:n] for i in range(3))
    return dict(X=X, U=U, Xn=Xn, xi=plant.xi(X, U), y=plant.residual(X, U, Xn), traj=np.repeat(np.arange(len(parts)), T)[:n], dropped=dropped)
