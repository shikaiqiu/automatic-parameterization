"""Fuzz AutoP with optimizers over the depth: PYTHONPATH=. python scripts/fuzz_optim_depth.py INDEX (0..83).
A pre-norm residual MLP of a fixed width, h + m f(ln(h)), its blocks a hidden layer (W2 act(W1 u)) or
one matrix (W2 act(u)), with a branch multiplier m, trained 4 steps by one of 14 optimizers (the
zoo of scripts/fuzz_optim.py but Muon), with one of 3 activations. Every program's answer is known
by hand: CompleteP for blocks with a hidden layer and Depth-muP for one matrix per block, with the
learning rates of its optimizer's class. A program must solve uniquely, on the grid of twelfths, to
that answer, or be refused by name; anything else is a finding."""
import itertools, sys, time, traceback
import jax
import jax.numpy as jnp
import numpy as np
from autop import autop
from autop.cases import optzoo, resmlp

OPTS = tuple(o for o in optzoo.OPTS if o != "muon")
ACTS = ("relu", "gelu", "tanh")
BLOCKS = ("hidden", "single")
GRID = list(itertools.product(OPTS, ACTS, BLOCKS))
ACT = {"relu": jax.nn.relu, "gelu": jax.nn.gelu, "tanh": jnp.tanh}
WIDTH, D_IN, BATCH = 32, 8, 4


def ln(h):
    return h / jnp.sqrt(jnp.mean(h ** 2, -1, keepdims=True) + 1e-6)


def make(combo):
    opt, act, block = combo
    f = ACT[act]

    def program_at(sizes):
        L, n = sizes["depth"], WIDTH
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"Win": g(n, D_IN), **({"W1": g(L, n, n)} if block == "hidden" else {}),
                  "W2": g(L, n, n), "wout": g(n)}
        drng = np.random.default_rng(1)
        data = {"x": drng.standard_normal((BATCH, D_IN)).astype(np.float32),
                "y": drng.standard_normal((BATCH,)).astype(np.float32)}
        hp = {**optzoo.zoo_hp(params, opt), "mult": np.float32(1.0)}

        def fn(params, data, hp):
            def blk(h, w):
                if block == "single":
                    return h + hp["mult"] * (f(ln(h)) @ w.T), None
                return h + hp["mult"] * (f(ln(h) @ w[0].T) @ w[1].T), None

            def loss(p):
                h = data["x"] @ p["Win"].T
                h, _ = jax.lax.scan(blk, h, p["W2"] if block == "single" else (p["W1"], p["W2"]))
                return jnp.mean((ln(h) @ p["wout"] - data["y"]) ** 2)
            return loss(optzoo.zoo_train(loss, params, opt, hp))

        return fn, (params, data, hp)

    return program_at


def expected(opt, block):
    cls = "adam" if opt in optzoo.ADAM_LIKE else "sgd"
    e = resmlp.expected_depth_at("mult", cls, 0.5 if block == "single" else 1.0, single=block == "single")
    return {k: v for k, v in e.items() if k.startswith("init:") or k.startswith("hp:lr/") or k == "hp:mult"}


if __name__ == "__main__":
    i = int(sys.argv[1])
    combo = GRID[i % len(GRID)]
    tag = "-".join(str(c) for c in combo)
    t0 = time.time()
    try:
        res = autop(make(combo), {"depth": 4}, "depth")
        wide = {k: (round(a, 3), round(b, 3)) for k, (a, b) in res.intervals.items() if b - a > 1e-6}
        grid = all(abs(v * 12 - round(v * 12)) < 1e-3 for v in res.exponents.values())
        want = expected(combo[0], combo[2])
        off = {k: (round(res.exponents.get(k, float("nan")), 3), v) for k, v in want.items()
               if abs(res.exponents.get(k, 99.0) - v) > 1e-6}
        verdict = "OK" if res.meets and not wide and grid and not off else "FINDING"
        extra = {k: round(v, 3) for k, v in res.exponents.items() if k not in want}
        print(f"RESULT {i} {tag}: {verdict}{'' if grid else ' offgrid'} meets={res.meets} answers={len(res.answers)} "
              f"intervals={wide} off_expected={off} other={extra} "
              f"{res.violations[:2] if not res.meets else ''} ({time.time() - t0:.0f}s)", flush=True)
    except NotImplementedError as e:
        print(f"RESULT {i} {tag}: REFUSED {str(e)[:160]} ({time.time() - t0:.0f}s)", flush=True)
    except Exception as e:
        traceback.print_exc()
        print(f"RESULT {i} {tag}: CRASH {type(e).__name__}: {str(e)[:160]} ({time.time() - t0:.0f}s)", flush=True)
