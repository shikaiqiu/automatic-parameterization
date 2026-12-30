"""Fuzz AutoP with small depth-scaled residual stacks: PYTHONPATH=. python scripts/fuzz_depth.py INDEX (0..161).
Blocks: 'hidden' h + g W2 f(W1 u), 'inner' h + g f(W u) (a matrix feeding a nonlinearity, a hidden
layer too): CompleteP; 'outer' h + g W f(u) (one matrix after the nonlinearity): Depth-muP. With the
branch multiplier g, a program must also return that rule (g ~ L^-1 for CompleteP, L^-1/2 for
Depth-muP); without it the scaling moves into the initializations, by activation and norm."""
import itertools, sys, time, traceback
import jax
import jax.numpy as jnp
import numpy as np
from autop import autop
from autop.cases import mlp

ACTS = {"relu": jax.nn.relu, "tanh": jnp.tanh, "gelu": jax.nn.gelu}
BLOCKS = ("hidden", "inner", "outer")
NORMS = ("rms", "layer", "none")
MULT = (True, False)
OPTS = ("sgd", "adam", "signsgd")
GRID = list(itertools.product(BLOCKS, NORMS, ACTS, MULT, OPTS))


def norm(kind, h):
    if kind == "rms":
        return h / jnp.sqrt(jnp.mean(h ** 2, -1, keepdims=True) + 1e-6)
    if kind == "layer":
        mu = jnp.mean(h, -1, keepdims=True)
        return (h - mu) / jnp.sqrt(jnp.mean((h - mu) ** 2, -1, keepdims=True) + 1e-5)
    return h


def make(combo):
    block, nk, act, mult, opt = combo
    f = ACTS[act]

    def program_at(sizes):
        L, n, d_in, B = sizes["depth"], 32, 8, 4
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"Win": g(n, d_in), "W1": g(L, n, n), "wout": g(n)}
        if block == "hidden":
            params["W2"] = g(L, n, n)
        drng = np.random.default_rng(1)
        data = {"x": drng.standard_normal((B, d_in)).astype(np.float32),
                "y": drng.standard_normal((B,)).astype(np.float32)}
        hp = mlp.opt_hp(params, opt)
        if mult:
            hp["gamma"] = np.float32(1.0)

        def fn(params, data, hp):
            def loss(p):
                h = data["x"] @ p["Win"].T

                def body(h, w):
                    u = norm(nk, h)
                    if block == "hidden":
                        w1, w2 = w
                        z = f(u @ w1.T) @ w2.T
                    elif block == "inner":
                        z = f(u @ w[0].T)
                    else:
                        z = f(u) @ w[0].T
                    return h + (hp["gamma"] if mult else 1.0) * z, None

                ws = (p["W1"], p["W2"]) if block == "hidden" else (p["W1"],)
                h, _ = jax.lax.scan(body, h, ws)
                return jnp.mean((norm(nk, h) @ p["wout"] - data["y"]) ** 2)
            return loss(mlp.train(loss, params, opt, hp))

        return fn, (params, data, hp)

    return program_at


if __name__ == "__main__":
    i = int(sys.argv[1])
    combo = GRID[i % len(GRID)]
    tag = "-".join(str(c) for c in combo)
    t0 = time.time()
    try:
        res = autop(make(combo), {"depth": 4}, "depth")
        wide = {k: (round(a, 3), round(b, 3)) for k, (a, b) in res.intervals.items() if b - a > 1e-6}
        key = {k: round(v, 3) for k, v in res.exponents.items()
               if k in ("hp:gamma", "init:W1", "init:W2", "hp:lr/W1", "hp:lr/W2")}
        grid = all(abs(v * 12 - round(v * 12)) < 1e-3 for v in res.exponents.values())
        want = {} if not combo[3] else {"hp:gamma": -0.5 if combo[0] == "outer" else -1.0}
        off = {k: (round(res.exponents.get(k, 99.0), 3), v) for k,
               v in want.items() if abs(res.exponents.get(k, 99.0) - v) > 1e-6}
        verdict = "OK" if res.meets and not wide and grid and not off else "FINDING"
        print(f"RESULT {i} {tag}: {verdict}{'' if grid else ' offgrid'} meets={res.meets} answers={len(res.answers)} "
              f"intervals={wide} {key} "
              f"{'off=' + str(off) + ' ' if off else ''}"
              f"({time.time() - t0:.0f}s)", flush=True)
    except NotImplementedError as e:
        print(f"RESULT {i} {tag}: REFUSED {str(e)[:160]} ({time.time() - t0:.0f}s)", flush=True)
    except Exception as e:
        traceback.print_exc()
        print(f"RESULT {i} {tag}: CRASH {type(e).__name__}: {str(e)[:160]} ({time.time() - t0:.0f}s)", flush=True)
