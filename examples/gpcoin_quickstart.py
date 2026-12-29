"""GP-COIN in two minutes: learn two functions online, recall them by cue, watch one fade, and run the original COIN as a special case.

Run:  python examples/gpcoin_quickstart.py        (needs: pip install "realtimecoin[gp]")
"""
import numpy as np
import gpcoin

rng = np.random.default_rng(0)
functions = {"A": lambda x: np.sin(3 * x), "B": lambda x: -0.8 * np.cos(2 * x)}
grid = np.linspace(-1, 1, 41)[:, None]


def error(model, name):
    """Root-mean-square error of the current prediction against one of the true functions."""
    return float(np.sqrt(np.mean((model.predict(grid)[0] - functions[name](grid)) ** 2)))


# 1. A model whose contexts each hold one evolving function with learned retention and drift. noise = observation variance.
model = gpcoin.make_gpcoin(input_dim=1, noise=[0.01], kernel=gpcoin.Kernel("rbf", 1, sf2=0.5, ls=0.6), alpha_cue=0.5)
for name in "AAABBBAABB":
    X = rng.uniform(-1, 1, (15, 1))
    model.begin_trial(cue=name)
    before = error(model, name)                                      # prediction from the cue alone
    for x, y in zip(X, functions[name](X) + 0.1 * rng.normal(size=(15, 1))):
        model.observe(x, y)
    print(f"{name}: error before data {before:.2f}, after {error(model, name):.2f}, contexts {model.responsibilities()}")
    model.end_trial()

# 2. What a memory knows about itself: its time scale and the function it decays to.
memory = model.memories[0]
print("retention of context 0: mean %.3f, sd %.3f" % (memory.retention()["mean"], memory.retention()["sd"]))
print("uncertainty now %.3f" % memory.predict(grid)[1].mean(), end=", ")
for _ in range(30): model.learn_trial([], [])                       # trials without data: only time passes
print("after 30 empty trials %.3f" % model.memories[0].predict(grid)[1].mean())

# 3. The original COIN model: a constant kernel, one number per trial (parameters named as in RealTimeCOIN).
coin, output = gpcoin.coin_equivalent(), []
for y in np.r_[np.zeros(15), np.full(30, 0.3), np.zeros(15), np.full(15, 0.3)]:
    coin.begin_trial(); output.append(coin.predict([[0.0]])[0][0, 0])
    coin.observe([0.0], [y + 0.03 * rng.normal()]); coin.end_trial()
print("adaptation 5 trials into the first and second exposure: %.2f, %.2f (savings)" % (output[20], output[65]))
