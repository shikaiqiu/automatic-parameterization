"""Fuzz AutoP with small width-scaled programs: PYTHONPATH=. python scripts/fuzz.py INDEX (0..1439)
Each index picks an architecture (activation, normalization, residual, bias, output multiplier), an
optimizer and a loss. A program must either solve uniquely with every requirement met, or be refused
with a named milestone. Anything else (a crash, meets=False, a free interval) is a finding. A program
without a residual stream must also return muP for its optimizer (MUP below: the hidden layer's
initialization n^-1/2 and learning rate, the readout's n^-1 initialization, with the output
multiplier, when there is one, carrying a factor n^-1/2 of it at the gauge's unit reading, and Muon's
readout matrix at sqrt(fan_out / fan_in))."""
import itertools, sys, time, traceback
import jax
import jax.numpy as jnp
import numpy as np
from autop import autop
from autop.cases import mlp

ACTS = {"relu": jax.nn.relu, "tanh": jnp.tanh, "gelu": jax.nn.gelu, "silu": jax.nn.silu,
        "sigmoid": jax.nn.sigmoid, "softplus": jax.nn.softplus}
NORMS = ("none", "rms", "layer")
RESID = (False, True)
BIAS = (False, True)
MULT = (False, True)
OPTS = ("sgd", "adam", "signsgd", "adamw", "muon")
LOSSES = ("mse", "xent")
GRID = list(itertools.product(ACTS, NORMS, RESID, BIAS, MULT, OPTS, LOSSES))
# muP by (output multiplier, optimizer): (init W1, init wout, alpha, lr W1, lr wout)
_ADAMS = ("adam", "adamw", "signsgd")
MUP = {(False, o): {"init:W1": -0.5, "init:wout": -1.0, "hp:lr/W1": -1.0 if o in _ADAMS else 0.0,
                    "hp:lr/wout": -0.5 if o == "muon" else -1.0} for o in OPTS}
MUP.update({(True, o): {"init:W1": -0.5, "init:wout": -0.5, "hp:alpha": -0.5, "hp:lr/W1": -1.0 if o in _ADAMS else 0.0,
                        "hp:lr/wout": -0.5 if o in _ADAMS else 0.0} for o in OPTS})


def norm(kind, h, p, name):
    if kind == "rms":
        return h / jnp.sqrt(jnp.mean(h ** 2, -1, keepdims=True) + 1e-6)
    if kind == "layer":
        mu = jnp.mean(h, -1, keepdims=True)
        return (h - mu) / jnp.sqrt(jnp.var(h, -1, keepdims=True) + 1e-5) * p[name]
    return h


def make(combo):
    act, nk, resid, bias, mult, opt, lossk = combo
    f = ACTS[act]

    def program_at(sizes):
        n, d_in, B, V = sizes["width"], 8, 4, 8
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"Win": g(n, d_in), "W1": g(n, n), "W2": g(n, n), "wout": g(V if lossk == "xent" else 1, n)}
        if bias:
            params.update({"b1": np.zeros((n,), np.float32), "b2": np.zeros((n,), np.float32)})
        if nk == "layer":
            params.update({"g1": np.ones((n,), np.float32), "g2": np.ones((n,), np.float32)})
        drng = np.random.default_rng(1)
        data = {"x": drng.standard_normal((B, d_in)).astype(np.float32),
                "y": drng.standard_normal((B, 1)).astype(np.float32),
                "t": drng.integers(0, V, (B,)).astype(np.int32)}
        hp = mlp.opt_hp(params, opt)
        if mult:
            hp["alpha"] = np.float32(1.0)

        def fn(params, data, hp):
            def loss(p):
                h = data["x"] @ p["Win"].T
                for k, (w, b, gname) in enumerate((("W1", "b1", "g1"), ("W2", "b2", "g2"))):
                    u = norm(nk, h, p, gname)
                    z = u @ p[w].T + (p[b] if bias else 0.0)
                    h = h + f(z) if resid else f(z)
                out = h @ p["wout"].T * (hp["alpha"] if mult else 1.0)
                if lossk == "mse":
                    return jnp.mean((out - data["y"]) ** 2)
                logp = jax.nn.log_softmax(out, -1)
                return -jnp.mean(jnp.take_along_axis(logp, data["t"][:, None], -1))
            return loss(mlp.train(loss, params, opt, hp))

        return fn, (params, data, hp)

    return program_at


if __name__ == "__main__":
    i = int(sys.argv[1])
    combo = GRID[i % len(GRID)]
    tag = "-".join(str(c) for c in combo)
    t0 = time.time()
    try:
        res = autop(make(combo), {"width": 32}, "width")
        wide = {k: (round(a, 3), round(b, 3)) for k, (a, b) in res.intervals.items() if b - a > 1e-6}
        key = {k: round(v, 3) for k,
               v in res.exponents.items() if k in ("init:W1", "hp:lr/W1", "init:wout", "hp:lr/wout", "hp:alpha")}
        grid = all(abs(v * 12 - round(v * 12)) < 1e-3 for v in res.exponents.values())
        want = {} if combo[2] else MUP[(combo[4], combo[5])]
        off = {k: (round(res.exponents.get(k, 99.0), 3), v) for k,
               v in want.items() if abs(res.exponents.get(k, 99.0) - v) > 1e-6}
        verdict = "OK" if res.meets and not wide and grid and not off else "FINDING"
        print(f"RESULT {i} {tag}: {verdict}{'' if grid else ' offgrid'} meets={res.meets} answers={len(res.answers)} "
              f"intervals={wide} {key} "
              f"({time.time() - t0:.0f}s)", flush=True)
    except NotImplementedError as e:
        print(f"RESULT {i} {tag}: REFUSED {str(e)[:160]} ({time.time() - t0:.0f}s)", flush=True)
    except Exception as e:
        traceback.print_exc()
        print(f"RESULT {i} {tag}: CRASH {type(e).__name__}: {str(e)[:160]} ({time.time() - t0:.0f}s)", flush=True)
