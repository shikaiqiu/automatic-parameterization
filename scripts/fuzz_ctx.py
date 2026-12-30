"""Fuzz AutoP over the context length S: PYTHONPATH=. python scripts/fuzz_ctx.py INDEX (0..53).
Models: recurrences written four ways (c + r (u - c), (1 - r) c + r u, exp(-r) c + r u, a Mamba-style
exp(-dt) h with dt = r softplus(.)), a GRU (1 - z) h + z n with z = r sigmoid(.), linear attention
(cumsum r k v), and causal softmax attention with RoPE (scale r), learned positions, or none. Each
program must solve uniquely with every requirement met, or be refused by name, and return its hand
answer: r ~ S^-1 for every recurrence and for linear attention's normalization (the memory a fixed
fraction of the context), and r ~ S for RoPE's scale (position interpolation)."""
import itertools, sys, time, traceback
import jax
import jax.numpy as jnp
import numpy as np
from autop import autop
from autop.cases import mlp

MODELS = ("ema-resid", "ema-factor", "ema-exp", "mamba", "gru", "linattn", "rope", "learnedpos", "nopos")
OPTS = ("sgd", "adam", "adamw")
ACTS = ("tanh", "relu")
GRID = list(itertools.product(MODELS, OPTS, ACTS))


def make(combo):
    model, opt, act = combo
    f = {"tanh": jnp.tanh, "relu": jax.nn.relu}[act]

    def program_at(sizes):
        S, D, V, B = sizes["ctx"], 16, 16, 2
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"emb": g(V, D), "Wa": g(D, D), "Wb": g(D, D), "Wout": g(V, D)}
        if model == "learnedpos":
            params["pos"] = g(S, D)
        drng = np.random.default_rng(1)
        data = {"tok": drng.integers(0, V, (B, S)).astype(np.int32),
                "tgt": drng.integers(0, V, (B, S)).astype(np.int32)}
        hp = {**mlp.opt_hp(params, opt), "r": np.float32(0.5)}

        def recur(x, p, hp):
            u = f(x @ p["Wa"].T)                                       # (B, S, D)
            r = hp["r"]
            if model == "mamba":
                dt = r * jax.nn.softplus(x @ p["Wb"].T)
                xs = (jnp.swapaxes(jnp.exp(-dt), 0, 1), jnp.swapaxes(dt * u, 0, 1))
                step = lambda c, i: (i[0] * c + i[1], c)
            elif model == "gru":
                z = r * jax.nn.sigmoid(x @ p["Wb"].T)
                xs = (jnp.swapaxes(z, 0, 1), jnp.swapaxes(u, 0, 1))
                step = lambda c, i: ((1.0 - i[0]) * c + i[0] * i[1], c)
            else:
                xs = (jnp.swapaxes(u, 0, 1),)
                if model == "ema-resid":
                    step = lambda c, i: (c + r * (i[0] - c), c)
                elif model == "ema-factor":
                    step = lambda c, i: ((1.0 - r) * c + r * i[0], c)
                else:
                    step = lambda c, i: (jnp.exp(-r) * c + r * i[0], c)
            _, hs = jax.lax.scan(step, jnp.zeros((B, D)), xs)
            return jnp.swapaxes(hs, 0, 1)                              # the state before each position

        def attend(x, p, hp):
            q, k = x @ p["Wa"].T, x @ p["Wb"].T
            if model == "rope":
                t = jnp.arange(S).astype(jnp.float32) / hp["r"]
                ang = t[:, None] * 10000.0 ** (-jnp.arange(0, D // 2).astype(jnp.float32) * 2 / D)[None, :]
                c, s = jnp.cos(ang), jnp.sin(ang)
                rot = lambda y: jnp.concatenate([y[..., :D // 2] * c - y[..., D // 2:] * s,
                                                 y[..., D // 2:] * c + y[..., :D // 2] * s], -1)
                q, k = rot(q), rot(k)
            if model == "linattn":
                H = jnp.cumsum(hp["r"] * jnp.einsum("bsd,bse->bsde", k, f(x)), axis=1)
                return jnp.einsum("bsd,bsde->bse", q, H)
            logits = jnp.einsum("bsd,btd->bst", q, k) / D
            mask = jnp.arange(S)[:, None] >= jnp.arange(S)[None, :]
            return jnp.einsum("bst,btd->bsd", jax.nn.softmax(jnp.where(mask, logits, -1e9), -1), f(x))

        def fn(params, data, hp):
            def loss(p):
                x = p["emb"][data["tok"]]
                if model == "learnedpos":
                    x = x + p["pos"][None]
                h = x + (recur(x, p, hp) if model in ("ema-resid", "ema-factor", "ema-exp", "mamba", "gru")
                         else attend(x, p, hp))
                logp = jax.nn.log_softmax(h @ p["Wout"].T, -1)
                return -jnp.mean(jnp.take_along_axis(logp, data["tgt"][..., None], -1))
            return loss(mlp.train(loss, params, opt, hp))

        return fn, (params, data, hp)

    return program_at


if __name__ == "__main__":
    i = int(sys.argv[1])
    combo = GRID[i % len(GRID)]
    tag = "-".join(str(c) for c in combo)
    t0 = time.time()
    try:
        res = autop(make(combo), {"ctx": 8}, "ctx")
        wide = {k: (round(a, 3), round(b, 3)) for k, (a, b) in res.intervals.items() if b - a > 1e-6}
        key = {k: round(v, 3) for k, v in res.exponents.items() if abs(v) > 1e-9}
        grid = all(abs(v * 12 - round(v * 12)) < 1e-3 for v in res.exponents.values())
        model = combo[0]
        want = {} if model in ("learnedpos", "nopos") else {"hp:r": 1.0 if model == "rope" else -1.0}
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
