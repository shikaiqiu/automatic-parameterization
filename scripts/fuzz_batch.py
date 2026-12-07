"""Fuzz AutoP over the batch size at a fixed number of samples: PYTHONPATH=. python scripts/fuzz_batch.py INDEX
(0..119). An MLP (activation, norm, loss varied) trained with SGD, momentum, Adam, Muon, each with or without
independent weight decay, written out in the program, and (indices 72 on) RMSprop with or without the decay, Nesterov
momentum and (108 on) Adagrad. Expected: the SDE rules, whatever the architecture (SGD lr ~ B; momentum and Nesterov
lr, 1 - beta ~ B; Adam lr ~ sqrt B, 1 - beta ~ B, eps ~ B^-1/2, and RMSprop the same without the momentum; Muon lr, 1
- beta ~ B; weight decay ~ B), and for Adagrad, whose accumulator grows with the number of steps (~ 1/B), lr ~ B^0
and eps ~ B^-1 (this calculus's prediction, which a sweep measured)."""
import itertools, sys, time, traceback
import jax
import jax.numpy as jnp
import numpy as np
from autop import autop
from autop.cases.batch import expected_noise
from autop.cases.mlp import newton_schulz, train_batches

ACTS = {"relu": jax.nn.relu, "tanh": jnp.tanh, "gelu": jax.nn.gelu}
NORMS = ("none", "rms")
LOSSES = ("mse", "xent")
OPTS = ("sgd", "momentum", "adam", "muon")
WD = (False, True)
GRID = [c for c in itertools.product(ACTS, NORMS, LOSSES, OPTS, WD) if not (c[3] in ("momentum", "muon") and c[4])]
# appended so that the first 72 keep their indices
GRID += [c for c in itertools.product(ACTS, NORMS, LOSSES, ("rmsprop", "nesterov"),
                                      WD) if not (c[3] == "nesterov" and c[4])]
GRID += [c for c in itertools.product(ACTS, NORMS, LOSSES, ("adagrad",), (False,))]


def make(combo):
    act, nk, lossk, opt, wd = combo
    f = ACTS[act]
    d_in, n, B_eval, V = 8, 16, 4, 4

    def program_at(sizes):
        B, T = sizes["B"], sizes["T"]
        rng = np.random.default_rng(0)
        params = {"W0": rng.standard_normal((n, d_in)).astype(np.float32),
                  "W1": rng.standard_normal((n, n)).astype(np.float32),
                  "wout": rng.standard_normal((V if lossk == "xent" else 1, n)).astype(np.float32)}
        drng = np.random.default_rng(1)
        data = {"x": drng.standard_normal((T, B, d_in)).astype(np.float32),
                "y": drng.standard_normal((T, B)).astype(np.float32),
                "t": drng.integers(0, V, (T, B)).astype(np.int32),
                "xe": np.random.default_rng(2).standard_normal((B_eval, d_in)).astype(np.float32),
                "ye": np.random.default_rng(3).standard_normal((B_eval,)).astype(np.float32),
                "te": np.random.default_rng(4).integers(0, V, (B_eval,)).astype(np.int32)}
        hp = {"lr": np.float32(1e-2)}
        if opt in ("momentum", "muon", "adam", "nesterov"):
            hp["rate1"] = np.float32(0.1)
        if opt in ("adam", "rmsprop"):
            hp["rate2"] = np.float32(0.05)
        if opt in ("adam", "rmsprop", "adagrad"):
            hp["eps"] = np.float32(1e-8)
        if wd:
            hp["wd"] = np.float32(0.1)

        def net(p, x):
            h = f(x @ p["W0"].T)
            if nk == "rms":
                h = h / jnp.sqrt(jnp.mean(h ** 2, -1, keepdims=True) + 1e-6)
            h = f(h @ p["W1"].T)
            return h @ p["wout"].T

        def fn(params, data, hp):
            def loss(p, x, y):
                out = net(p, x)
                if lossk == "mse":
                    return jnp.mean((out[..., 0] - y) ** 2)
                logp = jax.nn.log_softmax(out, -1)
                return -jnp.mean(jnp.take_along_axis(logp, y.astype(jnp.int32)[..., None], -1))

            def update(p, g, state, hp):
                m, v = state
                newp, newm, newv = {}, {}, {}
                for k in p:
                    if opt == "sgd":
                        u = g[k]
                    elif opt == "momentum":
                        newm[k] = m[k] + hp["rate1"] * (g[k] - m[k])
                        u = newm[k]
                    elif opt == "nesterov":
                        newm[k] = m[k] + hp["rate1"] * (g[k] - m[k])
                        u = g[k] + (1 - hp["rate1"]) * newm[k]
                    elif opt == "adagrad":
                        newv[k] = v[k] + g[k] ** 2
                        u = g[k] / (jnp.sqrt(newv[k]) + hp["eps"])
                    elif opt == "rmsprop":
                        newv[k] = v[k] + hp["rate2"] * (g[k] ** 2 - v[k])
                        u = g[k] / (jnp.sqrt(newv[k]) + hp["eps"])
                    elif opt == "muon":
                        newm[k] = m[k] + hp["rate1"] * (g[k] - m[k])
                        u = newton_schulz(newm[k]) if newm[k].ndim == 2 else newm[k] / jnp.sqrt(jnp.sum(newm[k] ** 2))
                    else:
                        newm[k] = m[k] + hp["rate1"] * (g[k] - m[k])
                        newv[k] = v[k] + hp["rate2"] * (g[k] ** 2 - v[k])
                        u = newm[k] / (jnp.sqrt(newv[k]) + hp["eps"])
                    newp[k] = p[k] - hp["lr"] * u - hp["wd"] * p[k] if wd else p[k] - hp["lr"] * u
                return newp, (newm or m, newv or v)

            z = {k: jnp.zeros_like(v) for k, v in params.items()}
            ys = data["y"] if lossk == "mse" else data["t"].astype(jnp.float32)
            p = train_batches(loss, params, update, (z, z), (data["x"], ys), hp)
            return loss(p, data["xe"], data["ye"] if lossk == "mse" else data["te"].astype(jnp.float32))

        return fn, (params, data, hp)

    return program_at


if __name__ == "__main__":
    i = int(sys.argv[1])
    combo = GRID[i % len(GRID)]
    tag = "-".join(str(c) for c in combo)
    want = {k: -v for k, v in expected_noise(combo[3], wd=combo[4]).items()}
    t0 = time.time()
    try:
        res = autop(make(combo), {"B": 8, "T": 4}, "b", scaled={"B": 4, "T": 8})
        wide = {k: (round(a, 3), round(b, 3)) for k, (a, b) in res.intervals.items() if b - a > 1e-6}
        got = {k: round(res.exponents[k], 3) for k in want if k in res.exponents}
        match = all(abs(got.get(k, 99) - v) < 1e-6 for k, v in want.items())
        grid = all(abs(v * 12 - round(v * 12)) < 1e-3 for v in res.exponents.values())
        verdict = "OK" if res.meets and not wide and match and grid else "FINDING"
        print(f"RESULT {i} {tag}: {verdict}{'' if grid else ' offgrid'} meets={res.meets} sde={match} intervals={wide} "
              f"{got} "
              f"({time.time() - t0:.0f}s)", flush=True)
    except NotImplementedError as e:
        print(f"RESULT {i} {tag}: REFUSED {str(e)[:160]} ({time.time() - t0:.0f}s)", flush=True)
    except Exception as e:
        traceback.print_exc()
        print(f"RESULT {i} {tag}: CRASH {type(e).__name__}: {str(e)[:160]} ({time.time() - t0:.0f}s)", flush=True)
