"""Fuzz AutoP with the components of a practical training program, scaled in the width:
PYTHONPATH=. python scripts/fuzz_components.py INDEX (0..159).
A pre-RMS softmax transformer block (heads of a fixed number, so the head dimension grows with the
width) with a final norm, and five switches: inverted dropout after the attention (a fresh Bernoulli
mask every step), grouped-query attention (two key and value heads shared by four query heads), tied
input and output embeddings (with an output multiplier), global-norm gradient clipping (the threshold
a hyperparameter) and a moving average of the weights read for the loss (its rate a hyperparameter);
and the optimizer: Adam, AdamW, SGD, SGD with a coupled weight decay, or Muon. A program must solve
uniquely with every requirement met, or be refused by name; anything else (a crash, meets=False, a
free interval) is a finding. A program that solves must also return its hand answer: muP of its
optimizer's class (TP5's Table 3, the spectral condition's learning rates for Muon), Adam's epsilon at
each gradient's scale, an independent decay at n^0 and a coupled one at the inverse of the learning
rate (its rate per step n^0), the tied output multiplier n^-1 (the readout's initialization), the
clipping threshold at the gradient's global norm (n^1/2, the readout's, or n^0 with tied embeddings,
whose readout gradient is n^-1/2 and the hidden layers' n^0), and the moving average's rate at n^0
(its loop's length is fixed)."""
import itertools, sys, time, traceback
import jax
import jax.numpy as jnp
import numpy as np
from autop import autop
from autop.cases.mlp import opt_hp, opt_update

DROPOUT = (False, True)
GQA = (False, True)
TIED = (False, True)
CLIP = (False, True)
EMA = (False, True)
OPTS = ("adam", "adamw", "sgd", "sgd-l2", "muon")
GRID = list(itertools.product(DROPOUT, GQA, TIED, CLIP, EMA, OPTS))


def rms(h):
    return h / jnp.sqrt(jnp.mean(h ** 2, -1, keepdims=True) + 1e-6)


def make(combo):
    dropout, gqa, tied, clip, ema, opt = combo

    def program_at(sizes):
        n, S, B, V, H = sizes["width"], 4, 2, 8, 4
        Hkv = 2 if gqa else H
        dh = n // H
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"emb": g(V, n), "Wq": g(n, n), "Wk": g(Hkv * dh, n), "Wv": g(Hkv * dh, n), "Wo": g(n, n),
                  "W1": g(2 * n, n), "W2": g(n, 2 * n)}
        if not tied:
            params["Wout"] = g(V, n)
        drng = np.random.default_rng(1)
        data = {"tok": drng.integers(0, V, (B, S)).astype(np.int32),
                "tgt": drng.integers(0, V, (B, S)).astype(np.int32), "key": np.asarray(jax.random.PRNGKey(0))}
        hp = opt_hp(params, opt)
        if tied:
            hp["alpha"] = np.float32(1.0)
        if clip:
            hp["clip"] = np.float32(1.0)
        if ema:
            hp["ema_rate"] = np.float32(0.1)

        def fn(params, data, hp):
            def loss(p, key=None):
                h = p["emb"][data["tok"]]
                u = rms(h)
                q = (u @ p["Wq"].T).reshape(B, S, H, dh)
                k = jnp.repeat((u @ p["Wk"].T).reshape(B, S, Hkv, dh), H // Hkv, axis=2)
                v = jnp.repeat((u @ p["Wv"].T).reshape(B, S, Hkv, dh), H // Hkv, axis=2)
                logits = jnp.einsum("bshd,bthd->bhst", q, k) / dh
                mask = jnp.arange(S)[:, None] >= jnp.arange(S)[None, :]
                a = jax.nn.softmax(jnp.where(mask, logits, -1e9), -1)
                o = jnp.einsum("bhst,bthd->bshd", a, v).reshape(B, S, n) @ p["Wo"].T
                if key is not None:
                    o = o * jax.random.bernoulli(key, 0.9, o.shape) / 0.9
                h = h + o
                h = h + jax.nn.relu(rms(h) @ p["W1"].T) @ p["W2"].T
                out = hp["alpha"] * (rms(h) @ p["emb"].T) if tied else rms(h) @ p["Wout"].T
                logp = jax.nn.log_softmax(out, -1)
                return -jnp.mean(jnp.take_along_axis(logp, data["tgt"][..., None], -1))

            def autop_train_step(carry, t):
                p, st, avg = carry
                key = jax.random.fold_in(data["key"], t) if dropout else None
                gr = jax.grad(lambda q: loss(q, key))(p)
                if clip:
                    norm = jnp.sqrt(sum(jnp.sum(x ** 2) for x in gr.values()))
                    gr = {kk: x * jnp.minimum(1.0, hp["clip"] / norm) for kk, x in gr.items()}
                p2, s2 = opt_update(opt, p, gr, st, hp, t)
                if ema:
                    avg = {kk: avg[kk] + hp["ema_rate"] * (p2[kk] - avg[kk]) for kk in avg}
                return (p2, {kk: s2.get(kk, st[kk]) for kk in st}, avg), None
            st = {k: (jnp.zeros_like(x), jnp.zeros_like(x)) for k, x in params.items()}
            (p, _, avg), _ = jax.lax.scan(jax.jit(autop_train_step), (params, st, dict(params)), jnp.arange(4))
            return loss(avg if ema else p)

        return fn, (params, data, hp)

    return program_at


def expected(combo):
    """The hand answer for every exponent (in the width)."""
    dropout, gqa, tied, clip, ema, opt = combo
    cls = {"adam": "adam", "adamw": "adam", "sgd": "sgd", "sgd-l2": "sgd", "muon": "muon"}[opt]
    init = {"emb": 0.0, "hidden": -0.5, "Wout": -1.0}
    lr = {"adam": {"emb": 0.0, "hidden": -1.0, "Wout": -1.0}, "sgd": {"emb": 1.0, "hidden": 0.0, "Wout": -1.0},
          "muon": {"emb": 0.5, "hidden": 0.0, "Wout": -0.5}}[cls]
    sgd_lr = {"emb": 1.0, "hidden": 0.0, "Wout": -1.0}
    names = ["emb", "Wq", "Wk", "Wv", "Wo", "W1", "W2"] + ([] if tied else ["Wout"])
    e = {}
    for p in names:
        r = p if p in ("emb", "Wout") else "hidden"
        e[f"init:{p}"] = init[r]
        e[f"hp:lr/{p}"] = lr[r]
        if cls == "adam":
            e[f"hp:eps/{p}"] = lr[r] - sgd_lr[r]      # the gradient's scale: Adam's LR exponent minus SGD's
        if opt == "adamw":
            e[f"hp:wd/{p}"] = 0.0
        if opt == "sgd-l2":
            e[f"hp:l2/{p}"] = -lr[r]
    if tied:
        e["hp:alpha"] = -1.0
    if clip:
        e["hp:clip"] = 0.0 if tied else 0.5
    if ema:
        e["hp:ema_rate"] = 0.0
    return e


if __name__ == "__main__":
    i = int(sys.argv[1])
    combo = GRID[i % len(GRID)]
    tag = "-".join(str(c) for c in combo)
    t0 = time.time()
    try:
        res = autop(make(combo), {"width": 16}, "width")
        wide = {k: (round(a, 3), round(b, 3)) for k, (a, b) in res.intervals.items() if b - a > 1e-6}
        key = {k: round(v, 3) for k, v in res.exponents.items()
               if k in ("hp:alpha", "hp:clip", "hp:ema_rate", "init:Wq", "init:Wout", "hp:lr/Wq", "hp:lr/emb")}
        grid = all(abs(v * 12 - round(v * 12)) < 1e-3 for v in res.exponents.values())
        want = expected(combo)
        off = {k: (round(res.exponents.get(k, float("nan")), 3), v) for k, v in want.items()
               if abs(res.exponents.get(k, 99.0) - v) > 1e-6}
        off.update({k: (round(v, 3), None) for k, v in res.exponents.items() if k not in want})
        verdict = "OK" if res.meets and not wide and grid and not off else "FINDING"
        print(f"RESULT {i} {tag}: {verdict}{'' if grid else ' offgrid'} meets={res.meets} answers={len(res.answers)} "
              f"intervals={wide} {key} "
              f"{'off_expected=' + str(off) if res.meets and off else ''}"
              f"{res.violations[:2] if not res.meets else ''} ({time.time() - t0:.0f}s)", flush=True)
    except NotImplementedError as e:
        print(f"RESULT {i} {tag}: REFUSED {str(e)[:160]} ({time.time() - t0:.0f}s)", flush=True)
    except Exception as e:
        traceback.print_exc()
        print(f"RESULT {i} {tag}: CRASH {type(e).__name__}: {str(e)[:160]} ({time.time() - t0:.0f}s)", flush=True)
