"""Fuzz AutoP with optimizers, activations and normalizations of an MLP scaled in the width:
PYTHONPATH=. python scripts/fuzz_optim.py INDEX (0..539).
An MLP with a fixed input dimension, one or two hidden layers, a scalar output and a squared loss,
trained 4 steps by one of 15 optimizers (Adam, AdamW, SGD, SGD with a coupled decay, Muon, Lion,
Nesterov SGD, RMSprop, Adagrad, Adafactor, schedule-free AdamW, Adam-atan2, SGD with per-entry
gradient clipping, Adam with update clipping, Adam with a variance floor), with one of 6 activations
and an optional batch or layer normalization of each hidden pre-activation. Every program's answer is
known by hand: muP's initializations and learning rates for its optimizer's class, every other
hyperparameter at a unique point. A program must solve uniquely, on the grid of twelfths, to that
answer, or be refused by name; anything else (a crash, meets=False, a free interval, another answer)
is a finding."""
import itertools, sys, time, traceback
import jax
import jax.numpy as jnp
import numpy as np
from autop import autop
from autop.cases import mlp, optzoo

OPTS = optzoo.OPTS
ACTS = ("relu", "tanh", "gelu", "silu", "hardtanh", "leaky")
NORMS = ("none", "batch", "layer")
DEPTHS = (2, 3)
GRID = list(itertools.product(OPTS, ACTS, NORMS, DEPTHS))
ACT = {"relu": jax.nn.relu, "tanh": jnp.tanh, "gelu": jax.nn.gelu, "silu": jax.nn.silu,
       "hardtanh": lambda x: jnp.clip(x, -1.0, 1.0), "leaky": lambda x: jax.nn.leaky_relu(x, 0.01)}
ADAM_LIKE = optzoo.ADAM_LIKE
D_IN, BATCH = optzoo.D_IN, optzoo.BATCH


def make(combo):
    opt, act, norm, depth = combo
    f = ACT[act]

    def normalize(z):
        if norm == "batch":
            return (z - jnp.mean(z, 0, keepdims=True)) / jnp.sqrt(jnp.var(z, 0, keepdims=True) + 1e-5)
        if norm == "layer":
            return (z - jnp.mean(z, -1, keepdims=True)) / jnp.sqrt(jnp.var(z, -1, keepdims=True) + 1e-5)
        return z

    def program_at(sizes):
        n = sizes["width"]
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"W0": g(n, D_IN)}
        for l in range(1, depth - 1):
            params[f"W{l}"] = g(n, n)
        params["wout"] = g(n)
        drng = np.random.default_rng(1)
        data = {"x": drng.standard_normal((BATCH, D_IN)).astype(np.float32),
                "y": drng.standard_normal((BATCH,)).astype(np.float32)}
        hp = optzoo.zoo_hp(params, opt)

        def fn(params, data, hp):
            def loss(p):
                h = data["x"] @ p["W0"].T
                for l in range(1, depth - 1):
                    h = normalize(f(normalize(h)) @ p[f"W{l}"].T)
                return jnp.mean((f(normalize(h)) @ p["wout"] - data["y"]) ** 2)

            p = optzoo.zoo_train(loss, params, opt, hp)
            return loss(p)

        return fn, (params, data, hp)

    return program_at


def expected(opt, depth):
    """muP's initializations and learning rates for the optimizer's class."""
    if opt == "muon":
        e = mlp.expected_opt(depth, "muon")
    else:
        e = mlp.expected(depth, "adam" if opt in ADAM_LIKE else "sgd")
    return {k: v for k, v in e.items() if k.startswith("init:") or k.startswith("hp:lr/")}


if __name__ == "__main__":
    i = int(sys.argv[1])
    combo = GRID[i % len(GRID)]
    tag = "-".join(str(c) for c in combo)
    t0 = time.time()
    try:
        res = autop(make(combo), {"width": 16}, "width")
        wide = {k: (round(a, 3), round(b, 3)) for k, (a, b) in res.intervals.items() if b - a > 1e-6}
        grid = all(abs(v * 12 - round(v * 12)) < 1e-3 for v in res.exponents.values())
        want = expected(combo[0], combo[3])
        off = {k: (round(res.exponents.get(k, float("nan")), 3), v) for k, v in want.items()
               if abs(res.exponents.get(k, 99.0) - v) > 1e-6}
        ok = res.meets and not wide and grid and not off
        verdict = "OK" if ok else "FINDING"
        extra = {k: round(v, 3) for k, v in res.exponents.items() if k not in want}
        print(f"RESULT {i} {tag}: {verdict}{'' if grid else ' offgrid'} meets={res.meets} answers={len(res.answers)} "
              f"intervals={wide} off_muP={off} other={extra} "
              f"{res.violations[:2] if not res.meets else ''} ({time.time() - t0:.0f}s)", flush=True)
    except NotImplementedError as e:
        print(f"RESULT {i} {tag}: REFUSED {str(e)[:160]} ({time.time() - t0:.0f}s)", flush=True)
    except Exception as e:
        traceback.print_exc()
        print(f"RESULT {i} {tag}: CRASH {type(e).__name__}: {str(e)[:160]} ({time.time() - t0:.0f}s)", flush=True)
