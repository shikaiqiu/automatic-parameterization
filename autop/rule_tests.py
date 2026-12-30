"""Rule-level tests of the calculus (MATH.md §§3-4): tiny programs whose exponents are derived by
hand, so a broken rule fails here, where it lives, instead of as a divergence or a wrong solve in a
transformer.

    python -m autop.rule_tests [names...]

Each test traces a program at two sizes, interprets it at the exponents as written, and compares the
dominant exponent of its output with the derivation (or checks that no scan diverges). The numbers
are derivations, not measurements; the calculus is the thing under test. Seconds in total."""
import re
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from .program import Program, site_requirements
from .search import Item, value

N0 = 32     # base width; traced at N0 and 2 N0
L0 = 2      # base depth


def _g(rng, *shape, scale=1.0):
    return (scale * rng.standard_normal(shape)).astype(np.float32)


def _wrap(built):
    fn, params = built
    return (lambda p, d, h: fn(p)), (params, {}, {})


def width(build, exps):
    """build(n, rng) -> (fn(params), params): a program in the width n. exps: each parameter's init
    exponent as built (n^e), which the test sets exactly: the exponents measured from two random
    draws are noisy for small vectors."""
    def program_at(sizes):
        fn, params = build(sizes["n"], np.random.default_rng(0))
        return (lambda p, d, h: fn(p)), (params, {}, {})
    return program_at, {"n": N0}, "n", exps


def depth(build, exps):
    def program_at(sizes):
        fn, params = build(sizes["L"], np.random.default_rng(0))
        return (lambda p, d, h: fn(p)), (params, {}, {})
    return program_at, {"L": L0}, "L", exps


def sized(symbol, base, build, exps):
    """build(size, rng) -> (fn(params, data, hp), (params, data, hp)): a general program in one symbol."""
    def program_at(sizes):
        return build(sizes[symbol], np.random.default_rng(0))
    return program_at, {symbol: base}, symbol, exps


# --------------------------------------------- programs once read wrong or refused

def _select_dup(n, rng):
    return (lambda p: jnp.sum(jnp.where(p["x"] > 0, p["x"] + p["x"], p["x"]))), {"x": _g(rng, n)}


def _select_one_minus(n, rng):
    x = lambda p: p["x"]
    return (lambda p: jnp.sum(jnp.where(x(p) > 0, 1.0 + x(p), 1.0 - x(p)) - 1.0)), {"x": _g(rng, n)}


def _select_sub_one(n, rng):
    return (lambda p: jnp.sum(jnp.where(p["x"] > 0, p["y"] - 1.0, 1.0) * p["x"])), {"x": _g(rng, n), "y": _g(rng, n)}


def _ones_product(n, rng):
    def fn(p):
        return jnp.sum(((1.0 + p["x"]) * (1.0 + p["y"]) - 1.0) * p["z"])
    return fn, {"x": _g(rng, n, scale=n ** 0.5), "y": _g(rng, n, scale=n ** 0.5), "z": _g(rng, n)}


def _neg_sum_pairs(n, rng):
    def fn(p):
        ab = p["a"] * p["b"]
        return jnp.sum((p["x"] - (ab + p["c"])) * ab)
    return fn, {k: _g(rng, n) for k in "xabc"}


def _fused_rows(kind):
    """Programs: q and k the two blocks of one weight W (2n, n), read through an instruction
    between the projection and the split (a row picked by y[0], a reversal, prefix sums or a token shift along the
    sequence): q . k of independent rows, n^1/2."""
    def build(n, rng):
        def fn(p):
            y = jnp.stack([p[f"x{t}"] for t in range(4)]) @ p["W"].T          # (4, 2n)
            if kind == "row0":
                q, k = jnp.split(y[0], 2)
                return jnp.dot(q, k)
            y = {"rev": y[::-1], "cumsum": jnp.cumsum(y, axis=0), "pad": jnp.pad(y, ((1, 0), (0, 0)))}[kind]
            q, k = jnp.split(y, 2, axis=-1)
            return jnp.sum(q * k)
        return fn, {"W": _g(rng, 2 * n, n, scale=n ** -0.5), **{f"x{t}": _g(rng, n) for t in range(4)}}
    return build


R27 = {"W": -0.5, **{f"x{t}": 0.0 for t in range(4)}}


def _negated_bound(kind):
    """sum max(w / sqrt(n), b) for a bound b of order one written as the negation of a value that can be negative:
    -(-c) of a hyperparameter c, and -min v of a centered v (minus its smallest entry): b is positive, so the maximum
    is b in every entry, n."""
    def build(n, rng):
        def fn(p, d, h):
            b = {"negneg": -(-h["c"]), "negnegneg": -(-(-h["c"]))}.get(kind)
            b = -jnp.min(p["v"]) if b is None else b
            return jnp.sum(jnp.maximum(p["w"] / np.sqrt(n), b))
        return fn, ({"w": _g(rng, n), "v": _g(rng, n)}, {}, {"c": np.float32(1.0)})
    return build


def _decay_and_tanh(n, rng):
    """sum v (1 - w/n)^n + sum tanh(w) v: a compounding whose decay is w's scale times n, and tanh(w); w of rms
    exactly 1, so that its scale as written is n^0 and the decay's label reads init:w."""
    w = _g(rng, n)
    return (lambda p: jnp.sum(p["v"] * (1.0 - p["w"] / n) ** n) + jnp.sum(jnp.tanh(p["w"]) * p["v"])), \
        {"w": w / np.sqrt(np.mean(w ** 2)), "v": _g(rng, n)}


def _undiscounted(n, rng):
    """sum v cumprod(1, ..., 1): a discount of exactly one compounded over n positions, no decay."""
    return (lambda p: jnp.sum(p["v"] * jnp.cumprod(jnp.full((n,), 1.0)))), {"v": _g(rng, n)}


def _shrinking_loop(B, rng):
    """A loop of 64 / B steps, each over a batch of B (the training loop at a fixed number of samples as the batch
    grows): it shrinks as the size grows."""
    def fn(p, d, h):
        c, _ = jax.lax.scan(lambda c, x: (c + jnp.mean(p["w"] * x), None), 0.0, d["x"])
        return c
    return fn, ({"w": _g(rng, B)}, {"x": _g(rng, 64 // B, B)}, {})


def _momentum_fixed_steps(B, rng):
    """SGD with optax's momentum, t <- g + (1 - r) t, for 4 steps over batches of B samples of a parameter of a fixed
    size: at a fixed number of steps r T of order one holds r at B^0, as a bias-corrected moment's does."""
    def fn(p, d, h):
        def step(c, x):
            w, t = c
            g = jax.grad(lambda w: jnp.mean((x @ w) ** 2))(w)
            t = g + (1.0 - h["rate"]) * t
            return (w - h["lr"] * t, t), None
        (w, _), _ = jax.lax.scan(step, (p["w"], jnp.zeros_like(p["w"])), d["x"])
        return jnp.mean((d["x"][0] @ w) ** 2)
    return fn, ({"w": _g(rng, 8)}, {"x": _g(rng, 4, B, 8)}, {"lr": np.float32(0.1), "rate": np.float32(0.1)})


def _fused_side(kind):
    """Programs: q . k of a fused projection (its blocks) beside a small side term in which a
    block meets a value of size 1 along the cut axis (a row centered by its keepdims mean, a running mean's count per
    position, a row broadcast over two stacked vectors), q . k of independent rows, n^1/2."""
    def build(n, rng):
        def fn(p):
            X = jnp.stack([p[f"x{t}"] for t in range(4)])
            y = X @ p["W"].T
            q, k = jnp.split(y, 2, axis=-1)
            if kind == "center":
                r = y[0]
                side = jnp.sum((r - jnp.mean(r, keepdims=True))[:n] * p["x1"])
            elif kind == "cummean":
                a, b = jnp.split(jnp.cumsum(X @ p["U"].T, axis=0) / jnp.arange(1.0, 5.0)[:, None], 2, axis=-1)
                side = jnp.sum(a * b)
            else:
                side = jnp.sum(jnp.stack([p["x0"], p["x1"]]) * p["x2"][None, :])
            return jnp.sum(q * k) + side / n
        prm = {"W": _g(rng, 2 * n, n, scale=n ** -0.5), **{f"x{t}": _g(rng, n) for t in range(4)}}
        if kind == "cummean":
            prm["U"] = _g(rng, 2 * n, n, scale=n ** -0.5)
        return fn, prm
    return build


def _gain_rows(n, rng):
    """q . k of a fused projection times a gain that Flax's LayerNorm reshapes to (1, 2n), over eight stacked rows of
    which the program drops the last (Wav2Vec2's positional convolution drops its last frame): the gain's size-1 axis
    holds no part of it, so the dropped row does not cut it."""
    def fn(p):
        X = jnp.stack([p[f"x{t}"] for t in range(8)])
        h = ((X @ p["W"].T) * jnp.reshape(p["g"], (1, 2 * n)))[:7]
        q, k = jnp.split(h, 2, axis=-1)
        return jnp.sum(q * k)
    return fn, {"W": _g(rng, 2 * n, n, scale=n ** -0.5), "g": np.ones(2 * n, np.float32),
                **{f"x{t}": _g(rng, n) for t in range(8)}}


def _token_rows(n, rng):
    """q . k of a fused projection of the second row of a batch of three, scaled by a (1, n) gain broadcast over the
    batch: the gain's axis of size one holds no part of the batch, so taking a row of the batch does not cut it."""
    def fn(p):
        h = jnp.stack([p[f"x{t}"] for t in range(3)]) * jnp.broadcast_to(p["c"], (3, n))
        q, k = jnp.split((h @ p["W"].T)[1:2], 2, axis=-1)
        return jnp.sum(q * k)
    return fn, {"W": _g(rng, 2 * n, n, scale=n ** -0.5), "c": _g(rng, 1, n), **{f"x{t}": _g(rng, n) for t in range(3)}}


def _ln_unread_rows(jitted):
    """A position table read at its first row only, through Flax's LayerNorm (jitted: its apply under jax.jit), trained
    by SGD for three steps: the table is cut at that row, and the rows nothing reads keep their LayerNorm's product,
    which tells its statistics (Flax's max(0, mean(x^2) - mean(x)^2)) from instructions of their own."""
    def build(n, rng):
        import flax.linen as nn
        ln = nn.LayerNorm()
        apply = jax.jit(ln.apply) if jitted else ln.apply

        def fn(p, d, h):
            def loss(p):
                z = apply({"params": {"scale": p["g"], "bias": p["b"]}}, d["x"] @ p["W"].T + p["pos"])
                return jnp.mean((z[:, 0] @ p["w"] - d["y"]) ** 2)

            def step(p, _):
                gr = jax.grad(loss)(p)
                return {k: p[k] - h["lr"] * gr[k] for k in p}, None
            p, _ = jax.lax.scan(step, p, jnp.arange(3))
            return loss(p)
        p = {"W": _g(rng, n, 8, scale=8 ** -0.5), "pos": _g(rng, 4, n), "w": _g(rng, n, scale=1.0 / n),
             "g": np.ones(n, np.float32), "b": np.zeros(n, np.float32)}
        return fn, (p, {"x": _g(rng, 2, 4, 8), "y": _g(rng, 2)}, {"lr": np.float32(0.01)})
    return build


_JIT_SCALE = jax.jit(lambda a, r: (1.0 - r) * a)       # one jaxpr for every call with the same shapes


def _carry_decay(kind):
    """A loop of 4 steps over batches of B samples whose carry's decay at a fixed number of steps comes only from the
    expression that makes the new carry: Lion's moment m <- (1 - r2) m + r2 g beside (1 - r1) m inside its sign (lion),
    a running sum t <- g + t beside (1 - r) t used in the update (side), t <- g + (1 - r)((1 - s) t), whose decay is
    the larger of r and s (double), and the decay r written three more ways: t + g - r t (sub), t + r (g - t)
    (PyTorch's lerp_, lerp) and g + t / (1 + r) (quotient). The new carry g + (1 - r) t also passes through a select
    (where(isfinite(g), ., t), optax's apply_if_finite: select), a cond (cond), a transpose and reshape (layout) and a
    data mask (mask), and a jitted helper (1 - r) a scales the carry in the update and the gradient in a running sum
    (jit-twice: one jaxpr called twice, no decay)."""
    def build(B, rng):
        def fn(p, d, h):
            def step(c, x):
                w, t = c
                g = jax.grad(lambda w: jnp.mean((x @ w) ** 2))(w)
                if kind == "lion":
                    u = jnp.sign(h["r1"] * g + (1.0 - h["r1"]) * t)
                    t = (1.0 - h["r2"]) * t + h["r2"] * g
                elif kind == "side":
                    u = (1.0 - h["r"]) * t + g
                    t = g + t
                elif kind == "double":
                    t = g + (1.0 - h["r"]) * ((1.0 - h["s"]) * t)
                    u = t
                elif kind == "jit-twice":
                    u = _JIT_SCALE(t, h["r"]) + g
                    t = t + _JIT_SCALE(g, h["r"])
                else:
                    m = g + (1.0 - h["r"]) * t
                    t = {"sub": lambda: t + g - h["r"] * t, "lerp": lambda: t + h["r"] * (g - t),
                         "quotient": lambda: g + t / (1.0 + h["r"]),
                         "select": lambda: jnp.where(jnp.isfinite(g), m, t),
                         "cond": lambda: jax.lax.cond(jnp.all(jnp.isfinite(g)), lambda: m, lambda: t),
                         "layout": lambda: m[None, :].T.reshape(8),
                         "mask": lambda: g + (1.0 - h["r"]) * t * (x[0] > 0).astype(jnp.float32)}[kind]()
                    u = t
                return (w - h["lr"] * u, t), None
            (w, _), _ = jax.lax.scan(step, (p["w"], jnp.zeros_like(p["w"])), d["x"])
            return jnp.mean((d["x"][0] @ w) ** 2)
        hp = {"lion": {"r1": 0.1, "r2": 0.01}, "double": {"r": 0.1, "s": 0.01}}.get(kind, {"r": 0.1})
        return fn, ({"w": _g(rng, 8)}, {"x": _g(rng, 4, B, 8)},
                    {"lr": np.float32(0.1), **{k: np.float32(v) for k, v in hp.items()}})
    return build


def _decay_forms(kind):
    """Decays over 4 steps on batches of B samples: schedule-free SGD's base sequence
    z <- z - lr (g + wd w), which decays through the parameters w it starts at (sf: w <- (1 - r) z + r w), a weight
    decay divided by the batch size after the product, w <- w - lr (g + wd w) / B (after), the decayed parameter
    written through a scatter at two rows (scatter), two replicas each taking a step with weight decay and their mean
    kept (replicas), a momentum packed with a running sum, [m; v], and split back m first (packed), and a momentum
    whose rate is a hyperparameter times a statistic of the data, (1 - r mean(x^2)) t (statistic)."""
    def build(B, rng):
        def fn(p, d, h):
            def loss(w, x):
                return jnp.mean((x @ w) ** 2)

            def step(c, x):
                w, t = c
                g = jax.grad(loss)(w, x)
                lr, wd, r = h["lr"], h["wd"], h["r"]
                if kind == "sf":
                    t = t - lr * (g + wd * w)
                    return ((1.0 - r) * t + r * w, t), None
                if kind == "after":
                    return (w - lr * (g + wd * w) * (1.0 / B), t), None
                if kind == "scatter":
                    rows = jnp.array([1, 5])
                    return ((w * (1.0 - lr * wd)).at[rows].add(-lr * g[rows]), t), None
                if kind == "replicas":
                    reps, gs = jnp.stack([w, w]), jnp.stack([g, jax.grad(loss)(w, x[::-1])])
                    return (jnp.mean(reps - lr * (gs + wd * reps), axis=0), t), None
                if kind == "packed":
                    m, v = jnp.split(t, 2)
                    m = g + (1.0 - r) * m
                    return (w - lr * m, jnp.concatenate([m, g + v])), None
                t = g + (1.0 - r * jnp.mean(x ** 2)) * t
                return (w - lr * t, t), None
            t0 = {"sf": p["w"], "packed": jnp.zeros(16)}.get(kind, jnp.zeros(8))
            (w, _), _ = jax.lax.scan(step, (p["w"], t0), d["x"])
            return loss(w, d["x"][0])
        return fn, ({"w": _g(rng, 8)}, {"x": _g(rng, 4, B, 8)},
                    {"lr": np.float32(0.1), "wd": np.float32(0.1), "r": np.float32(0.1)})
    return build


def _decay_forms33(kind):
    """Decays over 4 steps on batches of B samples: a momentum whose kept part is multiplied by
    the batch size and divided back, t <- g + ((1 - r) t B) / B (cancel); an average of the weights started at zero,
    e <- (1 - r) e + r w, beside the weights' own weight decay, read by the output alone (ema0); and a weight decay
    written as a quotient, w <- (w - lr g) / (1 + lr wd) (prox), read through its new carry's factor."""
    def build(B, rng):
        def fn(p, d, h):
            def loss(w, x):
                return jnp.mean((x @ w) ** 2)

            def step(c, x):
                w, t = c
                g = jax.grad(loss)(w, x)
                lr, wd, r = h["lr"], h["wd"], h["r"]
                if kind == "cancel":
                    t = g + ((1.0 - r) * t * B) / B
                    return (w - lr * t, t), None
                if kind == "ema0":
                    w = w - lr * (g + wd * w)
                    return (w, (1.0 - r) * t + r * w), None
                return ((w - lr * g) / (1.0 + lr * wd), t), None
            (w, t), _ = jax.lax.scan(step, (p["w"], jnp.zeros(8)), d["x"])
            return loss(t if kind == "ema0" else w, d["x"][0])
        return fn, ({"w": _g(rng, 8)}, {"x": _g(rng, 4, B, 8)},
                    {"lr": np.float32(0.1), "wd": np.float32(0.1), "r": np.float32(0.1)})
    return build


def _penalty_mlp(kind="keyword"):
    """A tanh layer of width n read by a vector, trained by SGD for 3 steps on a squared loss plus a penalty
    l2 / 2 (|W|^2 + |u|^2) whose coefficient the loss takes as an argument: the penalty is no objective, its gradient
    l2 p the decay it couples into each update. The gradient taken as kind: 'keyword' (jax.grad(loss)), 'positional'
    (the parameters the loss's second argument, jax.grad(loss, 1)), 'npint' (argnums=np.int64(1)), 'negative' (the
    parameters the last argument, jax.grad(loss, -1)), 'jit' (jax.grad(jax.jit(loss))), 'checkpoint'
    (jax.grad(jax.checkpoint(loss)))."""
    def build(n, rng):
        params = {"W": _g(rng, 4, n, scale=0.5), "u": _g(rng, n, scale=1.0 / n)}
        data = {"x": _g(rng, 3, 8, 4), "y": _g(rng, 3, 8)}

        def fn(p, d, h):
            def loss(q, x, y, hp):
                out = jnp.tanh(x @ q["W"]) @ q["u"]
                return jnp.mean((out - y) ** 2) + 0.5 * hp["l2"] * (jnp.sum(q["W"] ** 2) + jnp.sum(q["u"] ** 2))

            def step(q, xy):
                if kind == "positional":
                    gr = jax.grad(lambda x, q_, y, hp: loss(q_, x, y, hp), 1)(xy[0], q, xy[1], h)
                elif kind == "npint":
                    gr = jax.grad(lambda x, q_, y, hp: loss(q_, x, y, hp), argnums=np.int64(1))(xy[0], q, xy[1], h)
                elif kind == "negative":
                    gr = jax.grad(lambda x, y, hp, q_: loss(q_, x, y, hp), -1)(xy[0], xy[1], h, q)
                elif kind == "jit":
                    gr = jax.grad(jax.jit(loss))(q, xy[0], xy[1], h)
                elif kind == "checkpoint":
                    gr = jax.grad(jax.checkpoint(loss))(q, xy[0], xy[1], h)
                else:
                    gr = jax.grad(loss)(q, xy[0], xy[1], h)
                return {k: q[k] - h["lr"][k] * gr[k] for k in q}, None
            q, _ = jax.lax.scan(step, p, (d["x"], d["y"]))
            return jnp.mean((jnp.tanh(d["x"][0] @ q["W"]) @ q["u"] - d["y"][0]) ** 2)
        return fn, (params, data, {"lr": {"W": np.float32(0.1), "u": np.float32(0.1)}, "l2": np.float32(0.01)})
    return build


def _aux_weight(n, rng):
    """SGD with one learning rate for two tanh layers and a readout, for 3 steps on a squared loss plus an auxiliary
    objective aux mean(b^2) on the second layer's features b, whose weight the loss takes as an argument, as a
    hyperparameter: the auxiliary gradient leads both layers' first change."""
    def fn(p, d, h):
        def feats(q, x):
            return jnp.tanh(jnp.tanh(x @ q["W"]) @ q["V"])

        def loss(q, x, y, hp):
            b = feats(q, x)
            return jnp.mean((b @ q["u"] - y) ** 2) + hp["aux"] * jnp.mean(b ** 2)

        def step(q, xy):
            gr = jax.grad(loss)(q, xy[0], xy[1], h)
            return {k: q[k] - h["lr"] * gr[k] for k in q}, None
        q, _ = jax.lax.scan(step, p, (d["x"], d["y"]))
        return jnp.mean((feats(q, d["x"][0]) @ q["u"] - d["y"][0]) ** 2)
    return fn, ({"W": _g(rng, 4, n, scale=0.5), "V": _g(rng, n, n, scale=n ** -0.5), "u": _g(rng, n, scale=1.0 / n)},
                {"x": _g(rng, 3, 8, 4), "y": _g(rng, 3, 8)}, {"lr": np.float32(0.1), "aux": np.float32(0.1)})


def _decay_rates(kind):
    """SGD with a learning rate per parameter on two tanh layers and a readout for 3 steps: the loss after training read
    at a moving average of the weights, a <- a + rate (p - a) with one rate for all ('ema'), or the weights decayed as
    AdamW does, p <- p - lr_p (g + rate p) with one rate for all ('wd')."""
    def build(n, rng):
        params = {"W": _g(rng, 4, n, scale=0.5), "V": _g(rng, n, n, scale=n ** -0.5), "u": _g(rng, n, scale=1.0 / n)}
        hp = {"lr": {"W": np.float32(0.1), "V": np.float32(0.1 / n), "u": np.float32(0.1 / n)}, "rate": np.float32(0.1)}

        def fn(p, d, h):
            def loss(q, x, y):
                return jnp.mean((jnp.tanh(jnp.tanh(x @ q["W"]) @ q["V"]) @ q["u"] - y) ** 2)

            def step(c, xy):
                q, a = c
                g = jax.grad(loss)(q, xy[0], xy[1])
                if kind == "ema":
                    q = {k: q[k] - h["lr"][k] * g[k] for k in q}
                    return (q, {k: a[k] + h["rate"] * (q[k] - a[k]) for k in q}), None
                return ({k: q[k] - h["lr"][k] * (g[k] + h["rate"] * q[k]) for k in q}, a), None
            q, a = jax.lax.scan(step, (p, p), (d["x"], d["y"]))[0]
            return loss(a if kind == "ema" else q, d["x"][0], d["y"][0])
        return fn, (params, {"x": _g(rng, 3, 8, 4), "y": _g(rng, 3, 8)}, hp)
    return build


def _sam_readout(n, rng):
    """SGD with sharpness-aware minimization of a tanh layer's readout for 3 steps: the readout's gradient taken at
    u + rho g / |g|, where the loss is differentiated and never evaluated, so that the square's input there is seen
    only through autodiff's derivative 2 r ** 1."""
    def fn(p, d, h):
        def loss(q, x, y):
            return jnp.mean((jnp.tanh(x @ q["W"]) @ q["u"] - y) ** 2)

        def step(q, xy):
            g = jax.grad(loss)(q, xy[0], xy[1])["u"]
            gr = jax.grad(loss)({"W": q["W"], "u": q["u"] + h["rho"] * g / jnp.sqrt(jnp.sum(g ** 2))}, xy[0], xy[1])
            return {k: q[k] - h["lr"][k] * gr[k] for k in q}, None
        q, _ = jax.lax.scan(step, p, (d["x"], d["y"]))
        return jnp.mean((jnp.tanh(d["x"][0] @ q["W"]) @ q["u"] - d["y"][0]) ** 2)
    return fn, ({"W": _g(rng, 4, n, scale=0.5), "u": _g(rng, n, scale=1.0 / n)},
                {"x": _g(rng, 3, 8, 4), "y": _g(rng, 3, 8)},
                {"lr": {"W": np.float32(0.1), "u": np.float32(0.1)}, "rho": np.float32(0.05)})


def _l2_decay(kind):
    """SGD on a loss with an L2 penalty lam / 2 |w|^2 for 4 steps over batches of B samples: w <- w - lr (g + lam w), a
    decay at the rate lr lam that the gradient's one term holds, the penalty written w ** 2 (autodiff's derivative
    2 w ** 1, pow) or as vdot(w, w) (a product by a scalar written as a dot_general, vdot)."""
    def build(B, rng):
        def fn(p, d, h):
            def loss(w, x):
                pen = jnp.sum(w ** 2) if kind == "pow" else jnp.vdot(w, w)
                return jnp.mean((x @ w) ** 2) + h["lam"] / 2 * pen

            def step(w, x):
                return w - h["lr"] * jax.grad(loss)(w, x), None
            w, _ = jax.lax.scan(step, p["w"], d["x"])
            return jnp.mean((d["x"][0] @ w) ** 2)
        return fn, ({"w": _g(rng, 8)}, {"x": _g(rng, 4, B, 8)}, {"lr": np.float32(0.1), "lam": np.float32(0.1)})
    return build


def _weightnorm_steps(B, rng):
    """SGD for 4 steps over batches of B samples on a weight-normalized layer w = g v / |v|: v's gradient holds v times
    scalars of the data and the parameters, which concentrate and so depend on nothing, though no hyperparameter sets
    them (no decay)."""
    def fn(p, d, h):
        def loss(q, x):
            return jnp.mean((x @ (q["g"] * q["v"] / jnp.sqrt(jnp.sum(q["v"] ** 2))) - 1.0) ** 2)

        def step(q, x):
            gr = jax.grad(loss)(q, x)
            return {k: q[k] - h["lr"] * gr[k] for k in q}, None
        q, _ = jax.lax.scan(step, p, d["x"])
        return loss(q, d["x"][0])
    return fn, ({"v": _g(rng, 8), "g": np.float32(1.0)}, {"x": _g(rng, 4, B, 8)}, {"lr": np.float32(0.1)})


def _dead_rows(n, rng):
    """Rows [c; x W^T] + pos through tanh, of which the loss reads row 0 alone, trained by SGD for 3 steps: the position
    table is cut at row 0, and W, which only the unread rows see, changes nothing."""
    def fn(p, d, h):
        def loss(p):
            z = jnp.tanh(jnp.concatenate([p["c"][None, :], d["x"] @ p["W"].T], axis=0) + p["pos"])
            return jnp.mean((z[0] @ p["w"] - d["y"]) ** 2)

        def step(p, _):
            gr = jax.grad(loss)(p)
            return {k: p[k] - h["lr"][k] * gr[k] for k in p}, None
        p, _ = jax.lax.scan(step, p, jnp.arange(3))
        return loss(p)
    p = {"c": _g(rng, n), "W": _g(rng, n, 8, scale=8 ** -0.5), "pos": _g(rng, 4, n), "w": _g(rng, n, scale=1.0 / n)}
    return fn, (p, {"x": _g(rng, 3, 8), "y": _g(rng)}, {"lr": {k: np.float32(0.01) for k in p}})


def _wick_aggregates(n, rng):
    """sum (W x)(V x)(W y)(V y) for y = x + z: two products whose factors pair across them, E[(W x)(W y)] E[(V x)(V y)]
    of order one in every entry."""
    def fn(p):
        y = p["x"] + p["z"]
        return jnp.sum((p["W"] @ p["x"]) * (p["V"] @ p["x"]) * (p["W"] @ y) * (p["V"] @ y))
    return fn, {"W": _g(rng, n, n, scale=n ** -0.5), "V": _g(rng, n, n, scale=n ** -0.5), "x": _g(rng, n),
                "z": _g(rng, n)}


def _ema_minus_sum(S, rng):
    """h <- h - r (h - x_t) over S positions, r = S^-1/2, x_t of mean 1."""
    n = 8

    def fn(p, d, h):
        def body(c, xt):
            return c - h["r"] * (c - xt), None
        out, _ = jax.lax.scan(body, jnp.zeros(n), d["x"])
        return jnp.sum(out * p["w"])
    return fn, ({"w": _g(rng, n)}, {"x": 1.0 + _g(rng, S, n)}, {"r": np.float32(S ** -0.5)})


def _flip_carry(written):
    """A carry over L layers whose sign flips where a comparison holds: by a select of c and -c (refused, a flip the
    calculus cannot tell from a decay), by lax.cond (the branches joined) or by a closed-over table of flags."""
    def build(L, rng):
        n = 16
        flags = jnp.asarray(np.arange(L) % 2 == 0)

        def fn(p, d, h):
            def body(c, t):
                w, f = t
                if written == "select":
                    return jnp.where(w @ d["x"] > 0, -c, c), None
                if written == "cond":
                    return jax.lax.cond(jnp.sum(w @ d["x"]) > 0, lambda: -c, lambda: c), None
                return jnp.where(f, -c, c) + w @ d["x"] / L, None
            c, _ = jax.lax.scan(body, d["x"], (p["W"], flags))
            return jnp.sum(c * p["w"])
        return fn, ({"W": _g(rng, L, n, n, scale=n ** -0.5), "w": _g(rng, n)}, {"x": _g(rng, n)}, {})
    return build


def _where_rev(n, rng):
    def fn(p):
        h = p["a"] + p["b"]
        return jnp.sum(jnp.where(h > 0, h[::-1], h))
    return fn, {"a": _g(rng, n), "b": _g(rng, n)}


def _guard_abs(n, rng):
    def fn(p, d, h):
        a, b = p["a"] * d["s"], p["b"] * d["s"]
        return jnp.sum(jnp.where(jnp.abs(a) + jnp.abs(b) > 0, p["x"] * d["s"], 0.0))
    return fn, ({"a": _g(rng, n), "b": _g(rng, n, scale=1.0 / n), "x": _g(rng, n)}, {"s": _g(rng, n)}, {})


def _switch_carry(written):
    """A carry over L layers switched at the layers below L/2 by the layer's index: replaced there (refused, how many
    layers each case holds deciding the carry) or added to there (the carry passing through every case)."""
    def build(L, rng):
        n = 16

        def fn(p, d, h):
            def body(c, t):
                w, l = t
                z = w @ d["x"]
                return (jnp.where(l < L // 2, z, c) if written == "replace" else
                        jnp.where(l < L // 2, c + z / L ** 0.5, c)), None
            c, _ = jax.lax.scan(body, jnp.zeros(n), (p["W"], jnp.arange(L)))
            return jnp.sum(c * p["w"])
        return fn, ({"W": _g(rng, L, n, n, scale=n ** -0.5), "w": _g(rng, n)}, {"x": _g(rng, n)}, {})
    return build


def _counter_sentinel(L, rng):
    """optax's safe step count, where(count < max_int32, count + 1, max_int32), over a loop of L steps: the counter
    reaches L, the sentinel's case a safeguard."""
    def fn(p, d, h):
        def body(count, w):
            return jnp.where(count < 2147483647, count + 1, 2147483647), None
        count, _ = jax.lax.scan(body, jnp.int32(0), p["W"])
        return jnp.sum(p["w"] * d["x"]) * count.astype(jnp.float32)
    return fn, ({"W": _g(rng, L, 16), "w": _g(rng, 16)}, {"x": _g(rng, 16)}, {})


def _adam_fixed_rates(L, rng):
    """A linear model trained by Adam, its moments written out at fixed rates (as optax's betas are), over L steps of
    fresh data: the moments remember O(1) steps of a loop whose length grows."""
    n = 16

    def fn(p, d, h):
        def loss(w, x, y):
            return jnp.mean((x @ w - y) ** 2)

        def body(c, t):
            w, m, v = c
            g = jax.grad(loss)(w, *t)
            m = m + h["r1"] * (g - m)
            v = v + h["r2"] * (g * g - v)
            return (w - h["lr"] * m / (jnp.sqrt(v) + h["eps"]), m, v), None
        (w, _, _), _ = jax.lax.scan(body, (p["w"], jnp.zeros(n), jnp.zeros(n)), (d["x"], d["y"]))
        return loss(w, d["xt"], d["yt"])
    data = {"x": _g(rng, L, 4, n), "y": _g(rng, L, 4), "xt": _g(rng, 4, n), "yt": _g(rng, 4)}
    hp = {"r1": np.float32(0.1), "r2": np.float32(0.05), "lr": np.float32(1e-2), "eps": np.float32(1e-8)}
    return fn, ({"w": _g(rng, n)}, data, hp)


def _cos_uncentered(n, rng):
    return (lambda p: jnp.sum(jnp.cos(1.0 + p["x"]) * p["x"])), {"x": _g(rng, n)}


def _where_abs_times(n, rng):
    x = lambda p: p["x"]
    return (lambda p: jnp.sum(jnp.where(x(p) > 0, x(p), -x(p)) * x(p))), {"x": _g(rng, n)}


def _vdot_zero(n, rng):
    """D-Adaptation's first step: the raveled gradient against an accumulator that is still exactly zero."""
    def fn(p):
        g = jnp.outer(jnp.tanh(p["W"] @ p["x"]), p["x"])
        return jnp.vdot(g, jnp.zeros((n, n))) + jnp.sum(p["W"] @ p["x"])
    return fn, {"W": _g(rng, n, n, scale=n ** -0.5), "x": _g(rng, n)}


def _cbrt_sum(n, rng):
    return (lambda p: jnp.sum(jnp.cbrt(p["x"]))), {"x": _g(rng, n)}


def _cse_iota(n, rng):
    """An arange of a fixed length and one of the size, equal at the base width: two instructions."""
    def fn(p):
        return jnp.sum(jnp.arange(32, dtype=jnp.float32) * p["c"]) + jnp.sum(jnp.arange(n, dtype=jnp.float32) * p["x"])
    return fn, {"x": _g(rng, n), "c": _g(rng, 32)}


def _cse_call_literal(n, rng):
    """Two jitted calls whose literals agree at the base width only (1 and n / 32)."""
    f1, f2 = jax.jit(lambda x: x * 1.0), jax.jit(lambda x: x * (n / 32.0))
    return (lambda p: jnp.sum(f1(p["x"]) * p["y"]) + jnp.sum(f2(p["x"]) ** 2)), {"x": _g(rng, n), "y": _g(rng, n)}


def _shared_body(first):
    """One jitted norm called on a vector of a fixed length 32 and on one of the width (first the one named): at the
    base width both are 32 long, and JAX traces the two calls as one body there."""
    def build(n, rng):
        norm = jax.jit(lambda v: jnp.sqrt(jnp.sum(v * v)))
        other = "x" if first == "c" else "c"
        return (lambda p: norm(p[first]) * norm(p[other])), {"x": _g(rng, n), "c": _g(rng, 32)}
    return build


def _stored_copy(kind):
    """x0 a stored copy of a weight w that SGD trains over 4 steps, kept by a select or by a branch on the step count
    (Mechanic's x0 = cond(count == 0, params, x0)): x0 holds w at some step, so x0 - w is a change of w."""
    def build(n, rng):
        def fn(p, d, h):
            def step(c, x):
                w, x0, t = c
                x0 = (jnp.where(jnp.sum(x) > 1e30, w, x0) if kind == "where" else
                      jax.lax.cond(t == 0, lambda: w, lambda: x0))
                g = jax.grad(lambda w: jnp.mean(jnp.tanh(x @ w)))(w)
                return (w - h["lr"] * g, x0, t + 1), None
            (w, x0, _), _ = jax.lax.scan(step, (p["W"], p["W"], 0), d["x"])
            return jnp.sum((x0 - w) ** 2)
        return fn, ({"W": _g(rng, n, n) / np.sqrt(n)}, {"x": _g(rng, 4, 8, n)}, {"lr": np.float32(0.1)})
    return build


def _mask_transposed(extra):
    """m = q < q.T over S x S positions, the loss through where(m & (x > 0), x, 0): with or without an unrelated term
    that reads m.T, which must not change how m & (x > 0) reads."""
    def build(S, rng):
        def fn(p, d, h):
            q = jnp.arange(S * S).reshape(S, S)
            m = q < q.T
            x = d["x"] * p["w"]
            before = 1e-3 * jnp.sum(jnp.where(m.T, x, 0.0)) if extra else 0.0      # m.T read first
            return jnp.sum(jnp.where(m & (x > 0), x, 0.0)) + before
        return fn, ({"w": np.float32(1.0)}, {"x": _g(rng, S, S)}, {})
    return build


def _carry_form(form):
    """A carry over S positions of x_t of mean 1: rolled (every entry sums S increments) or negated alone (c <- x - c,
    an alternating sum)."""
    def build(S, rng):
        def fn(p, d, h):
            def body(c, xt):
                return (jnp.roll(c, 1) + xt if form == "roll" else xt - c), None
            out, _ = jax.lax.scan(body, jnp.zeros(8), d["x"])
            return jnp.sum(out * out) + jnp.sum(p["w"]) * 0.0
        return fn, ({"w": _g(rng, 8)}, {"x": 1.0 + _g(rng, S, 8)}, {})
    return build


def _carry_flip(kind):
    """A carry over S positions whose sign flips at some of them (a closed-over table of flags, every other position),
    beside x_t of mean 1, whose mean the flips cancel, or z_t = W_t x0, centered, whose sum they leave as it is; and
    alternatives inside alternatives whose cases take the carry's entries differently."""
    def build(S, rng):
        flags = jnp.asarray(np.arange(S) % 2 == 0)

        def fn(p, d, h):
            def body(c, t):
                w, f, xt, l = t
                z = w @ d["x0"]
                if kind == "mean":
                    return jnp.where(f, -c, c) + xt, None
                if kind == "case-mean":
                    return jnp.where(f, -c, c + xt), None
                if kind == "negated-centered":
                    return z - c, None
                if kind == "case-centered":
                    return jnp.where(f, -c + z, c + z), None
                inner = lambda c: jax.lax.cond(l % 3 == 0, lambda c: c + xt, lambda c: c[::-1] + xt, c)
                return jax.lax.cond(l % 2 == 0, inner, lambda c: c, c) + z, None
            out, _ = jax.lax.scan(body, jnp.zeros(8), (p["W"], flags, d["x"], jnp.arange(S)))
            return jnp.sum(out * out) + jnp.sum(p["w"]) * 0.0
        return fn, ({"W": _g(rng, S, 8, 8, scale=8 ** -0.5), "w": _g(rng, 8)},
                    {"x": 1.0 + _g(rng, S, 8), "x0": _g(rng, 8)}, {})
    return build


def _review7_width(kind):
    """Programs over the width: a cond's lone live case -x plus x, a select by a decided-looking
    centered sum's sign, -x moved through two transposes plus x, a product's moment through a cond's alternatives, and
    a literal that is 1 at the base size only."""
    def build(n, rng):
        def fn(p):
            x, u, y = p["x"], p["u"], p["y"]
            if kind == "cond-neg":
                v = jax.lax.cond(u[0] > 0, lambda x: -x, lambda x: jnp.zeros_like(x), x)
                return jnp.sum((v + x) ** 2)
            if kind == "decided-neg":
                return jnp.sum((jnp.where(jnp.sum(u) > 0, -x, 0.0) + x) ** 2)
            if kind == "moment":
                return jnp.sum(jax.lax.cond(u[0] > 0, lambda: x * y, lambda: 2.0 * x * y) * x * y)
            if kind == "literal":
                return jnp.sum((x * (n / 32) ** 0.1 - x) ** 2)
            if kind == "transpose":
                t = jnp.transpose(jnp.transpose(-p["m"], (1, 0, 2)), (1, 2, 0))
                return jnp.sum((t + p["m"]) ** 2)
            raise ValueError(kind)
        return fn, {"x": _g(rng, n), "u": _g(rng, n), "y": _g(rng, n), "m": _g(rng, n, 4, 4)}
    return build


def _review7_loop(kind):
    """Loops over L positions (n = 16): a carry added to itself through a roll, a shift register,
    a gated decay under a position mask, resets written with cond, a sign flip by position, and a carry summed over a
    fixed axis."""
    def build(L, rng):
        n = 16

        def fn(p, d, h):
            def body(c, t):
                w, l, xt = t
                z = w @ d["x"]
                if kind == "twice":
                    return c + jnp.roll(c, 1) + xt, None
                if kind == "shift":
                    return jnp.concatenate([c[1:], xt[:1]]), None
                if kind == "gated":
                    g = jax.nn.sigmoid(z)
                    return jnp.where(l < L // 2, c - L ** -0.5 * (g * c) + L ** -0.5 * xt, c), None
                if kind == "reset-zero":
                    return jax.lax.cond(l < L // 2, lambda c: c + z, lambda c: jnp.zeros_like(c), c), None
                if kind == "reset-replace":
                    return jax.lax.cond(l < L // 2, lambda c: c + z, lambda c: z, c), None
                if kind == "flip":
                    return jnp.where(l < L // 2, -c, c) + z, None
                if kind == "rowsum":
                    m = c.reshape(4, 4)
                    return (jnp.broadcast_to(jnp.sum(m, axis=1, keepdims=True), (4, 4)) + xt.reshape(4,
                                                                                                     4)).ravel(), None
                raise ValueError(kind)
            c, _ = jax.lax.scan(body, jnp.zeros(n), (p["W"], jnp.arange(L), d["xs"]))
            return jnp.sum(c * c)
        return fn, ({"W": _g(rng, L, n, n, scale=n ** -0.5)}, {"x": _g(rng, n), "xs": 1.0 + _g(rng, L, n)}, {})
    return build


def _relu_cond_data(n, rng):
    """relu(cond(b_0 > 0, h, -h) + z a) b with h = 1.5 x a: a branch's two alternatives as the input of a ReLU, beside
    a term z a of the data."""
    def fn(p, d, h):
        v = 1.5 * (p["x"] * d["a"])
        v = jax.lax.cond(d["b"][0] > 0, lambda v: v, lambda v: -v, v)
        return jnp.sum(jax.nn.relu(v + p["z"] * d["a"]) * d["b"])
    return fn, ({"x": _g(rng, n), "z": _g(rng, n)}, {"a": _g(rng, n), "b": _g(rng, n)}, {})


def _review8_loop(kind):
    """Loops over S positions, a carry of 16 entries started at zero, x_t of mean 1 and z_l = W_l x
    centered of order one: a cache written by row, the carry less its reversal, a reversed gated product, a reversal or
    a rotation chosen by position, a permutation, halves updated in place, a reset chosen by a centered sign, and an
    additive coupling packed into one carry (RevNet's)."""
    def build(S, rng):
        n = 16

        def fn(p, d, h):
            def body(c, t):
                w, l, xt = t
                z = w @ d["x0"]
                if kind == "minus-rev":
                    return c - c[::-1] + xt, None
                if kind == "gated-rev":
                    return c - (jax.nn.sigmoid(z) * c)[::-1] + xt, None
                if kind == "pos-rev":
                    return jnp.where(l < S // 2, c[::-1], c) + z, None
                if kind == "perm":
                    return c[np.random.default_rng(7).permutation(n)] + xt, None
                if kind == "split-add":
                    return jnp.concatenate([c[:8] + xt[:8], c[8:] + 2.0 * xt[8:]]), None
                if kind == "set-half":
                    return c.at[:8].set(c[:8] + xt[:8]), None
                if kind == "roll-cond":
                    return jax.lax.cond(l < S // 2, lambda c: jnp.roll(c, 1), lambda c: c, c) + z, None
                if kind == "reset-sign":
                    return jax.lax.cond(z[0] > 0, lambda c: c + z, lambda c: jnp.zeros_like(c), c), None
                if kind == "revnet":
                    a, b = p["A"][l], p["B"][l]
                    y1 = c[:8] + jnp.tanh(a @ c[8:]) / jnp.sqrt(S)
                    y2 = c[8:] + jnp.tanh(b @ y1) / jnp.sqrt(S)
                    return jnp.concatenate([y1, y2]), None
                raise ValueError(kind)
            c, _ = jax.lax.scan(body, jnp.zeros(n) + (0.0 if kind != "revnet" else d["x0"]),
                                (p["W"], jnp.arange(S), d["xs"]))
            return jnp.sum(c * c)
        return fn, ({"W": _g(rng, S, n, n, scale=n ** -0.5), "A": _g(rng, S, 8, 8, scale=8 ** -0.5),
                     "B": _g(rng, S, 8, 8, scale=8 ** -0.5)}, {"x0": _g(rng, n), "xs": 1.0 + _g(rng, S, n)}, {})
    return build


def _cache_rows(S, rng):
    """A cache of S rows of 8, row t written at step t (dynamic_update_slice), x_t of mean 1: |cache|^2 ~ S."""
    def fn(p, d, h):
        def body(c, t):
            xt, i = t
            return jax.lax.dynamic_update_slice(c, xt[None], (i, 0)), None
        c, _ = jax.lax.scan(body, jnp.zeros((S, 8)), (d["xs"], jnp.arange(S)))
        return jnp.sum(c * c)
    return fn, ({"w": _g(rng, 8)}, {"xs": 1.0 + _g(rng, S, 8)}, {})


def _switched_grad_stack(kind):
    """The gradient of a depth stack whose blocks cond(l < L/2, h + b, h) switch by position (or the same written with
    where): b's gradient sums the readout's cotangent over the L/2 blocks that use it, |grad b|^2 ~ L^2 (autodiff's
    backward cond routes an exact zero to b in the blocks that skip it, and its backward where sums one select of the
    cotangent per case)."""
    def build(L, rng):
        def fn(p, d, h):
            def loss(q):
                def body(hh, l):
                    if kind == "where":
                        return jnp.where(l < L // 2, hh + q["b"], hh), None
                    return jax.lax.cond(l < L // 2, lambda hh: hh + q["b"], lambda hh: hh, hh), None
                hL, _ = jax.lax.scan(body, q["x"], jnp.arange(L))
                return jnp.sum(hL * q["y"])
            return jnp.sum(jax.grad(loss)(p)["b"] ** 2)
        return fn, ({"b": _g(rng, 16), "x": _g(rng, 16), "y": _g(rng, 16)}, {}, {})
    return build


def _guard_negation(n, rng):
    """where(|x|^2 == 0, 0, -x) + x: the guard holds everywhere but at x = 0, so the sum is exactly zero there and
    sum(y) remains, n^1/2."""
    def fn(p):
        x, y = p["x"], p["y"]
        v = jnp.where(jnp.sum(x * x) == 0, 0.0, -x) + x
        return jnp.sum(v * v) * n + jnp.sum(y)
    return fn, {"x": _g(rng, n), "y": _g(rng, n)}


def _guard_logic(form):
    """where(p, 0, -x) + x for a p that guards against exact zeros through logic, false for values that are none: not
    of a guard, or of two, not of the and of two nonzero guards, not of their or, and any of an entrywise one. The
    select takes -x, so the sum is exactly zero and sum(z) remains, n^1/2."""
    def build(n, rng):
        def fn(p):
            x, y, z = p["x"], p["y"], p["z"]
            nx, ny = jnp.sum(x * x) != 0, jnp.sum(y * y) != 0
            pred = {"not": ~nx, "or": (jnp.sum(x * x) == 0) | (jnp.sum(y * y) == 0), "not-and": ~(nx & ny),
                    "not-or": ~(nx | ny), "any": jnp.any(x == 0)}[form]
            v = jnp.where(pred, 0.0, -x) + x
            return jnp.sum(v * v) * n + jnp.sum(z)
        return fn, {"x": _g(rng, n), "y": _g(rng, n), "z": _g(rng, n)}
    return build


def _checker_loop(kind):
    """Loops over S positions from the loop checker (scripts/loop_check.py): a carry of 16 entries started at zero, x_t
    of mean 1 and z_t = W_t x0 centered of order one: the carry plus or minus a multiple of itself (a gate written as a
    product or as a quotient), and a select and a reset by a periodic schedule of the position, t % m."""
    def build(S, rng):
        n = 16

        def fn(p, d, h):
            def body(c, t):
                w, l, xt = t
                z = w @ d["x0"]
                if kind == "plus-half":
                    return c + 0.5 * c + xt, None
                if kind == "plus-gated":
                    return c + jax.nn.sigmoid(z) * c + xt, None
                if kind == "minus-half":
                    return c - 0.5 * c + xt, None
                if kind == "plus-gated-quotient":
                    return c + c / (1.0 + jnp.exp(-z)) + xt, None
                if kind == "minus-gated-quotient":
                    return c - c / (1.0 + jnp.exp(-z)) + xt, None
                if kind == "rem-select":
                    return jnp.where(l % 2 == 0, c + xt, c + 2.0 * xt), None
                if kind == "rem-reset":
                    return jnp.where(l % 4 == 0, jnp.zeros_like(c), c + xt), None
                raise ValueError(kind)
            c, _ = jax.lax.scan(body, jnp.zeros(n), (p["W"], jnp.arange(S), d["xs"]))
            return jnp.sum(c * c)
        return fn, ({"W": _g(rng, S, n, n, scale=n ** -0.5)}, {"x0": _g(rng, n), "xs": 1.0 + _g(rng, S, n)}, {})
    return build


def _review9_loop(kind):
    """Loops over L steps, a carry of 16 entries started at zero, x_t of mean 1 and z_l = W_l x0
    centered of order one: guards on the carry (a NaN test, nan_to_num, a finiteness test of every entry, a first step
    decided at a typical one), resets by a flag table, to zero or to a safeguard-sized literal, and by a schedule."""
    def build(L, rng):
        n = 16
        flags = jnp.asarray(np.arange(L) % 4 == 0)

        def fn(p, d, h):
            def body(c, t):
                w, l, xt = t
                z = w @ d["x0"]
                if kind == "isnan":
                    return jnp.where(jnp.isnan(c), 0.0, c) + z, None
                if kind == "nan-to-num":
                    return jnp.nan_to_num(c) + z, None
                if kind == "all-finite":
                    return jnp.where(jnp.all(jnp.isfinite(c)), c + z, 0.0), None
                if kind == "first-step":
                    return jnp.where(l == 0, d["x0"], c) + z, None
                if kind == "zero-flags":
                    return jnp.where(flags[l], 0.0, c + xt), None
                if kind == "zero-int-table":
                    return jax.lax.select_n(flags[l].astype(jnp.int32), c + xt, jnp.zeros_like(c)), None
                if kind == "eps-schedule":
                    return jnp.where(l % 4 == 0, 1e-8, c + xt), None
                raise ValueError(kind)
            c, _ = jax.lax.scan(body, jnp.zeros(n), (p["W"], jnp.arange(L), d["xs"]))
            return jnp.sum(c * c)
        return fn, ({"W": _g(rng, L, n, n, scale=n ** -0.5)}, {"x0": _g(rng, n), "xs": 1.0 + _g(rng, L, n)}, {})
    return build


def _guarded_stack_grad(L, rng):
    """The gradient of a residual stack of L blocks h <- nan_to_num(h) + W_l h / L^1/2 at its input: of order one per
    entry, the cotangent passing every block's guard, which the forward stack decides and its backward reads again from
    the stacked residuals."""
    n = 16

    def fn(p, d, h):
        def loss(x):
            def body(hh, w):
                return jnp.nan_to_num(hh) + w @ hh / jnp.sqrt(L), None
            out, _ = jax.lax.scan(body, x, p["W"])
            return jnp.sum(out * d["v"])
        g = jax.grad(loss)(d["x0"])
        return jnp.sum(g * g)
    return fn, ({"W": _g(rng, L, n, n, scale=n ** -0.5)}, {"x0": _g(rng, n), "v": _g(rng, n)}, {})


def _guards_by_size(kind):
    """where(h > 0, x / h, x) for a hyperparameter h ~ n, and where(m > 1, x / m, x) for m = n / 32 closed over (a width
    multiplier's guard): decided, the quotient taken, |x / n|^2 ~ n^-1; and where(|x|^2 == 0, 0, x) - x, exactly zero
    but at x = 0, beside sum(y)."""
    def build(n, rng):
        def fn(p, d, h):
            x, y = p["x"], p["y"]
            if kind == "hp":
                v = jnp.where(h["h"] > 0, x / h["h"], x)
                return jnp.sum(v * v)
            if kind == "const":
                m = jnp.asarray(np.float32(n / 32))
                v = jnp.where(m > 1.0, x / m, x)
                return jnp.sum(v * v)
            v = jnp.where(jnp.sum(x * x) == 0, 0.0, x) - x
            return jnp.sum(v * v) * n + jnp.sum(y)
        return fn, ({"x": _g(rng, n), "y": _g(rng, n)}, {}, {"h": np.float32(n)})
    return build


def _carry_entries(kind):
    """Loops over S steps whose new value takes the carry's entries in a way only their numbers tell (records.entries),
    a carry of 16 entries started at zero, x_t of mean 1, z_l = W_l x0 centered, g = sigmoid(z) a gate in (0, 1)."""
    def build(S, rng):
        n = 16

        def fn(p, d, h):
            def body(c, t):
                w, l, xt = t
                z = w @ d["x0"]
                g = jax.nn.sigmoid(z)
                if kind == "moved-over":          # c[:8] <- c[8:] + x, c[8:] stays zero: O(1)
                    return c.at[:8].set(c[8:] + xt[:8]), None
                if kind == "duplicated":          # c[8:] <- c[:8], the second half dropped
                    return jnp.concatenate([c[:8] + xt[:8], c[:8]]), None
                if kind == "gather-fill":         # a shift whose last entry a lookup fills with zero
                    return c.at[jnp.arange(n) + 1].get(mode="fill", fill_value=0.0) + xt, None
                if kind == "transposed-gated":    # C - (g C)^T, a rotation in each pair of entries: grows
                    m, gm = c.reshape(4, 4), g.reshape(4, 4)
                    return (m - (gm * m).T).ravel() + xt, None
                if kind == "half-reversal":       # c - rev(c) / 2, the odd part growing by 3/2 each step
                    return c - 0.5 * c[::-1] + xt, None
                if kind == "reversed-plus-half":  # rev(c) + c / 2: the map rev + I/2 grows by 3/2
                    return c[::-1] + 0.5 * c + xt, None
                if kind == "uneven-reversal":     # c + 1 + z before S/4, rev(c) - 1 + z after: the means add, S^2
                    return jnp.where(l < S // 4, c + 1.0 + z, c[::-1] - 1.0 + z), None
                if kind == "cond-summand":        # cond(l < S/2, c + z, c) + 1/S: z added in the first half
                    return jax.lax.cond(l < S // 2, lambda c: c + z, lambda c: c, c) + 1.0 / S, None
                r = h.get("r")                    # a decay rate, a hyperparameter of S^-1/2
                if kind == "placement-reversed":  # the halves updated, then reversed: c accumulates x, S^2
                    return jnp.concatenate([c[:8] + xt[:8], c[8:] + xt[8:]])[::-1], None
                if kind == "decay-reversed":      # ((1 - r) c) reversed, plus x: remembers 1/r = S^1/2 steps
                    return ((1.0 - r) * c)[::-1] + xt, None
                if kind == "decay-transposed":    # ((1 - r) C)^T + x, the same through a transpose
                    return ((1.0 - r) * c.reshape(4, 4)).T.ravel() + xt, None
                if kind == "gated-reversed":      # rev(c - g c) + x: a gated decay of order one, then a reversal
                    return (c - g * c)[::-1] + xt, None
                if kind == "scatter-whole":       # a permutation of c + x scattered over every entry of a fresh buffer
                    return jnp.zeros(16).at[jnp.asarray(_PERM16)].set(c + xt), None
                if kind == "pieces-decay-summand":  # halves halved, then x added to every entry: bounded
                    return jnp.concatenate([c[:8] - 0.5 * c[:8], c[8:] - 0.5 * c[8:]]) + xt, None
                if kind == "roll-decay-summand":  # roll((1 - r) c, 1) + x: remembers S^1/2 steps
                    return jnp.roll((1.0 - r) * c, 1) + xt, None
                if kind == "pieces-decay-uneven":  # one half accumulates x, the other halves: the first grows, S^2
                    return jnp.concatenate([c[:8] + xt[:8], c[8:] - 0.5 * c[8:]]), None
                if kind == "fill-one":            # a shift whose last entry a lookup fills with 1.0, plus x
                    return c.at[jnp.arange(16) + 1].get(mode="fill", fill_value=1.0) + xt, None
                if kind == "size-literal":        # the identity at the base size, a shift by one at twice it
                    return c.at[jnp.arange(16) + (S // 16 - 1)].get(mode="fill", fill_value=0.0) + xt, None
                if kind == "double-negation":     # c - (-(c / 2)) + x = (3/2) c + x: grows geometrically
                    return c - (-(0.5 * c)) + xt, None
                if kind == "select-chain":        # 64 selects by a flag table, each adding x / 64 where it holds
                    v, f2 = c, jnp.asarray(np.arange(64) % 2 == 0)
                    for k in range(64):
                        v = jnp.where(f2[k], v + xt / 64, v)
                    return v, None
                if kind == "nested-flags":        # three inner steps adding z / 3 where a flag table holds
                    f3 = jnp.asarray(np.array([True, False, True]))
                    inner = lambda hh, k: (jnp.where(f3[k], hh + z / 3, hh), None)
                    return jax.lax.scan(inner, c, jnp.arange(3))[0], None
                if kind == "coupling-contracted":  # an additive coupling whose second piece adds a map of the first
                    return jnp.concatenate([c[:4] + xt[:4], c[4:] + (w[:12, :4] @ c[:4]) / S]), None
                if kind == "set-second":          # the second half updated in place: c accumulates x, S^2
                    return c.at[8:].set(c[8:] + xt[8:]), None
                if kind == "rev-gated-decay":     # rev(c) - rev(g c) + x: a gated decay of order one, written reversed
                    return c[::-1] - (g * c)[::-1] + xt, None
                if kind == "alt-decay":           # s - s/2 + x, s a join of c and rev(c): halved every step, bounded
                    s_ = jnp.where(flags[l], c, c[::-1])
                    return s_ - 0.5 * s_ + xt, None
                if kind == "pieces-two-rates":    # c[:8] decays at r adding x/S, c[8:] halves adding x: order one
                    return jnp.concatenate([(1.0 - r) * c[:8] + xt[:8] / S, c[8:] - 0.5 * c[8:] + xt[8:]]), None
                if kind == "piece-keeps-decay":   # c[:8] kept, c[8:] decays at r adding x: S^1/2, so S
                    return jnp.concatenate([c[:8], (1.0 - r) * c[8:] + xt[8:]]), None
                if kind == "set-decay":           # c[8:] decayed in place at r, adding x: S
                    return c.at[8:].set((1.0 - r) * c[8:] + xt[8:]), None
                if kind == "decay-reversed-twice":  # ((1 - r) c) reversed, then permuted, plus x: S
                    return ((1.0 - r) * c)[::-1][jnp.asarray(_PERM16)] + xt, None
                if kind == "warmup-threshold":    # x added from step S // 32 on (none skipped at the base size of 16)
                    return c + jnp.where(l >= S // 32, xt, 0.0), None
                if kind == "piece-keeps-initial":  # c[:8] keeps its initial value, c[8:] decays at r adding x/S: O(1)
                    return jnp.concatenate([c[:8], (1.0 - r) * c[8:] + xt[8:] / S]), None
                raise ValueError(kind)
            c0 = d["x0"] if kind == "piece-keeps-initial" else jnp.zeros(n)
            c, _ = jax.lax.scan(body, c0, (p["W"], jnp.arange(S), d["xs"]))
            return jnp.sum(c * c)
        flags = jnp.asarray(np.arange(S) % 2 == 0)
        rate = {"r": np.float32(S ** -0.5)} if kind in ("decay-reversed", "decay-transposed", "roll-decay-summand",
                                                        "pieces-two-rates", "piece-keeps-decay", "set-decay",
                                                        "decay-reversed-twice", "piece-keeps-initial") else {}
        return fn, ({"W": _g(rng, S, n, n, scale=n ** -0.5)}, {"x0": _g(rng, n), "xs": 1.0 + _g(rng, S, n)}, rate)
    return build


_PERM16 = np.array([3, 0, 6, 1, 7, 2, 5, 4, 11, 8, 14, 9, 15, 10, 13, 12])


def _exchanged(S, rng):
    """Two carries of 16 entries passing each other on, (a, b) <- (b + x_t, a + x_t): each holds every x of every
    other step, |a|^2 ~ S^2, while each new value reads no entry of its own carry."""
    def fn(p, d, h):
        def body(ab, xt):
            a, b = ab
            return (b + xt, a + xt), None
        (a, b), _ = jax.lax.scan(body, (jnp.zeros(16), jnp.zeros(16)), d["xs"])
        return jnp.sum(a * a) + 0.0 * jnp.sum(p["w"])
    return fn, ({"w": _g(rng, 4)}, {"xs": 1.0 + _g(rng, S, 16)}, {})


def _carry_cycle(kind):
    """Carries of 16 entries that each step replaces and that read one another in a cycle: three passing x on, (a, b,
    c) <- (c + x_t, a + x_t, b + x_t), |a|^2 ~ S^2 (refused); two doubling each other, (a, b) <- (2 b, a), geometric
    (refused); two swapped, (a, b) <- (b, a), from order one: order one."""
    def build(S, rng):
        def fn(p, d, h):
            def body(cs, xt):
                if kind == "three":
                    a, b, c = cs
                    return (c + xt, a + xt, b + xt), None
                a, b = cs
                return ((2.0 * b, a) if kind == "doubling" else (b, a)), None
            start = (jnp.zeros(16),) * 3 if kind == "three" else (d["x0"], d["x0"][::-1])
            out, _ = jax.lax.scan(body, start, d["xs"])
            return jnp.sum(out[0] * out[0]) + 0.0 * jnp.sum(p["w"])
        return fn, ({"w": _g(rng, 4)}, {"xs": 1.0 + _g(rng, S, 16), "x0": _g(rng, 16)}, {})
    return build


def _cache_rmw(S, rng):
    """A cache of S rows, row l read and written back with x_l added at step l (by an index the program computes): each
    row written once, |cache|^2 ~ S."""
    def fn(p, d, h):
        def body(c, t):
            xt, l = t
            row = jax.lax.dynamic_slice(c, (l, 0), (1, 8))
            return jax.lax.dynamic_update_slice(c, row + xt[None], (l, 0)), None
        c, _ = jax.lax.scan(body, jnp.zeros((S, 8)), (d["xs"], jnp.arange(S)))
        return jnp.sum(c * c)
    return fn, ({"w": _g(rng, 8)}, {"xs": 1.0 + _g(rng, S, 8)}, {})


def _const_one_base(n, rng):
    """x c - x with c a 0-d constant (n/32)^0.1 closed over: 1 at the base size only, so x c - x is of x's scale."""
    c = jnp.asarray((n / 32) ** 0.1, dtype=jnp.float32)

    def fn(p):
        return jnp.sum((p["x"] * c - p["x"]) ** 2)
    return fn, {"x": _g(rng, n)}


def _deep_alternatives(n, rng):
    """1000 steps of a fixed-length scan whose carry a select by a flag table adds to, then broadcast: each step's
    alternatives hold the last step's, a chain a copy must not walk."""
    T = 1000
    flags = jnp.asarray(np.arange(T) % 3 == 0)

    def fn(p):
        def body(c, t):
            f, xt = t
            return jnp.where(f, c + xt, c), None
        c, _ = jax.lax.scan(body, p["x"], (flags, p["X"]))
        return jnp.sum(jnp.broadcast_to(c[:, None], (n, 4)) * p["x"][:, None])
    return fn, {"x": _g(rng, n), "X": _g(rng, T, n)}


def _switch_to(kind):
    """A carry over L layers replaced by an exact zero after L/2 (where(l < L/2, c + z_l, 0)) or by z_l where a
    closed-over flag table says (where(flags[l], z_l, c))."""
    def build(L, rng):
        n = 16
        flags = jnp.asarray(np.arange(L) < L // 2)

        def fn(p, d, h):
            def body(c, t):
                w, l, f = t
                z = w @ d["x"]
                return (jnp.where(l < L // 2, c + z, 0.0) if kind == "zero" else jnp.where(f, z, c)), None
            c, _ = jax.lax.scan(body, jnp.zeros(n), (p["W"], jnp.arange(L), flags))
            return jnp.sum(c * p["w"])
        return fn, ({"W": _g(rng, L, n, n, scale=n ** -0.5), "w": _g(rng, n)}, {"x": _g(rng, n)}, {})
    return build


def _rev_neg_select(n, rng):
    return (lambda p: jnp.sum(jnp.where(p["y"] > 0, p["y"], (-p["y"])[::-1]) * p["y"])), {"y": _g(rng, n)}


def _abs_of_sum(n, rng):
    def fn(p):
        h = p["a"] + p["b"]
        return jnp.sum(jnp.where(h > 0, h, -h) * h)
    return fn, {"a": _g(rng, n), "b": _g(rng, n)}


def _split_select(n, rng):
    def fn(p):
        a, b = jnp.split(jnp.tanh(p["X"]), 2, axis=0)
        return jnp.sum(jnp.where(a > 0, a, b))
    return fn, {"X": _g(rng, 2, n)}


def _cos_small_mean(n, rng):
    a = n ** -0.25
    return (lambda p: jnp.sum(jnp.cos(a * p["x"] + a) * p["x"])), {"x": _g(rng, n)}


def _dist_from_start(form):
    """A parameter's distance from where it started: a vector moved by d / n, a matrix trained three steps by outer
    products of order 1/n (with a decay of 0.1 per step, whose start does not cancel), or the gradient of |W - W0|^2
    at W0 + D / n (a regularizer toward the initial weights)."""
    def build(n, rng):
        if form == "vec":
            return (lambda p: jnp.sqrt(jnp.sum((p["x"] - (p["x"] + p["d"] / n)) ** 2))), {"x": _g(rng, n),
                                                                                          "d": _g(rng, n)}
        if form == "l2sp":
            def fn(p):
                gr = jax.grad(lambda w: jnp.sum((w - p["W"]) ** 2))(p["W"] + p["D"] / n)
                return jnp.sqrt(jnp.sum(gr ** 2))
            return fn, {"W": _g(rng, n, n, scale=n ** -0.5), "D": _g(rng, n, n)}
        keep = 0.9 if form == "mat-decay" else 1.0

        def fn(p):
            def step(W, _):
                return keep * W - 0.1 * jnp.outer(jnp.tanh(W @ p["x"]), p["x"]) / n, None
            WT, _ = jax.lax.scan(step, p["W"], jnp.arange(3))
            return jnp.sqrt(jnp.sum((p["W"] - WT) ** 2))
        return fn, {"W": _g(rng, n, n, scale=n ** -0.5), "x": _g(rng, n)}
    return build


def _cond_minus_branch(n, rng):
    """cond(s > 0, x, 0) - x is 0 or -x, a branch's alternatives being no sum to cancel against x."""
    def fn(p):
        y = jax.lax.cond(jnp.sum(p["s"]) > 0, lambda: p["x"], lambda: jnp.zeros_like(p["x"]))
        return jnp.sum((y - p["x"]) * p["z"])
    return fn, {"x": _g(rng, n), "s": _g(rng, n), "z": _g(rng, n)}


def _complement_sum(n, rng):
    """1(x > 0) + 1(not x > 0) is 1 everywhere: a comparison's complement is no negation to cancel."""
    def fn(p):
        q = p["x"] > 0
        return jnp.sum(q.astype(jnp.float32) + (~q).astype(jnp.float32))
    return fn, {"x": _g(rng, n)}


def _one_array(kind):
    """Differences of one value with another array made from it, each an array of its own: concatenating x and -x
    (CReLU), a transposed or row-swapped fixed matrix, pairwise differences through broadcasting, an exclusive prefix
    sum, a maximum over a fixed axis, a contraction with ones over a fixed axis. None of them is an exact zero."""
    B = 4

    def fn(p):
        a, b = p["a"], p["b"]
        h = a + b
        if kind == "concat":
            return jnp.sum(jnp.concatenate([a[0], -a[0]]) ** 2)
        if kind == "antisym":
            M = a @ b.T
            return jnp.sum((M - M.T) ** 2)
        if kind == "pairwise":
            return jnp.sum((h[:, None, :] - h[None, :, :]) ** 2)
        if kind == "cumsum":
            return jnp.sum((jnp.cumsum(h, axis=0) - h) ** 2)
        if kind == "max":
            x = jax.nn.relu(a) + 1.0
            return jnp.sum((x - jnp.max(x, axis=0, keepdims=True)) ** 2)
        if kind == "ones":
            s = h.T @ jnp.ones((B,), jnp.float32)
            return jnp.sum((s[:, None] - h.T) ** 2)
        raise ValueError(kind)

    def build(n, rng):
        return fn, {"a": _g(rng, B, n), "b": _g(rng, B, n)}
    return build


def _scan_slices(n, rng):
    """A fixed-length scan over the rows of x (4 x n), its carry holding the last row and the last difference: each
    step's row is another array, so x_T - x_{T-1} is no exact zero."""
    def fn(p):
        x = p["x"]

        def body(c, xt):
            prev, _ = c
            return (xt, xt - prev), None
        (_, d), _ = jax.lax.scan(body, (x[0], jnp.zeros_like(x[0])), x[1:])
        return jnp.sum(d ** 2)
    return fn, {"x": _g(rng, 4, n)}


def _select_repeated(written):
    """where(u > 0, f(a) + v, f(a)) u with f(a) written twice: a call of jax.nn.relu or tanh(a + 1)."""
    f = (lambda a: jax.nn.relu(a)) if written == "call" else (lambda a: jnp.tanh(a + 1.0))

    def build(n, rng):
        return (lambda p: jnp.sum(jnp.where(p["u"] > 0, f(p["a"]) + p["v"], f(p["a"])) * p["u"])), \
            {"a": _g(rng, n), "u": _g(rng, n), "v": _g(rng, n)}
    return build


# ----------------------------------------------------------------------------- the tests
# each: name -> (spec, expected exponent of the output, or "converges"; the derivation)

def _zhat_sum(n, rng):
    return (lambda p: jnp.sum(p["W"] @ p["x"])), {"W": _g(rng, n, n, scale=n ** -0.5), "x": _g(rng, n)}


def _table(n):
    """A 0/1 table the program closes over (an adjacency, a mask): deterministic, half its entries one."""
    return (np.random.default_rng(5).random((n, n)) < 0.5).astype(np.float32)


def _table_sum(n, rng):
    T = _table(n)
    return (lambda p: p["s"] * jnp.sum(T)), {"s": np.float32(1.0)}


def _table_contract(n, rng):
    T = _table(n)
    return (lambda p: jnp.mean(T @ jax.nn.relu(p["x"]))), {"x": _g(rng, n)}


def _ones_cancel(n, rng):
    def fn(p, d, h):
        b = 1.0 - h["r"]                      # a moment's decay written as optax takes it
        return p["s"] * (1.0 - b)
    return fn, ({"s": np.float32(1.0)}, {}, {"r": np.float32(1.0 / n)})


def _first_step(L, rng):
    def fn(p):
        def step(c, x):
            v, t = c
            g2 = (p["w"] * x) ** 2
            return (jnp.where(t == 0, g2, v + (g2 - v) / L), t + 1), None
        (v, _), _ = jax.lax.scan(step, (jnp.float32(0.0), jnp.int32(0)), jnp.ones(L, jnp.float32))
        return v
    return fn, {"w": np.float32(1.0)}


def _schedule_decided(L, rng):
    def fn(p):
        def step(c, x):
            v, tf = c
            g2 = (p["w"] * x) ** 2
            return (jnp.where(tf >= 4.0, v + (g2 - v) / L, g2), tf + 1.0), None
        (v, _), _ = jax.lax.scan(step, (jnp.float32(0.0), jnp.float32(0.0)), jnp.ones(L, jnp.float32))
        return v
    return fn, {"w": np.float32(1.0)}


def _onehot_contract(n, rng):
    tok = np.array([0, 3, 5, 1])
    return (lambda p: jnp.sum((jax.nn.one_hot(tok, 8) @ p["E"]) ** 2)), {"E": _g(rng, 8, n)}


def _first_step_cond(L, rng):
    def fn(p):
        def step(c, x):
            v, t = c
            g2 = (p["w"] * x) ** 2
            v = jax.lax.cond(t + 1 == 1, lambda: g2, lambda: v + (g2 - v) / L)
            return (v, t + 1), None
        (v, _), _ = jax.lax.scan(step, (jnp.float32(0.0), jnp.int32(0)), jnp.ones(L, jnp.float32))
        return v
    return fn, {"w": np.float32(1.0)}


def _clip_centered(n, rng):
    return (lambda p: jnp.sum(jnp.clip(p["x"], -1.0, 1.0))), {"x": _g(rng, n)}


def _pair(n, rng):
    return (lambda p: jnp.dot(p["W"] @ p["x"], p["W"] @ p["x"])), {"W": _g(rng, n, n, scale=n ** -0.5), "x": _g(rng, n)}


def _independent(n, rng):
    return ((lambda p: jnp.dot(p["W"] @ p["x"], p["V"] @ p["x"])),
            {"W": _g(rng, n, n, scale=n ** -0.5), "V": _g(rng, n, n, scale=n ** -0.5), "x": _g(rng, n)})


def _two_directions(n, rng):
    return ((lambda p: jnp.dot(p["W"] @ p["x"], p["W"] @ p["y"])),
            {"W": _g(rng, n, n, scale=n ** -0.5), "x": _g(rng, n), "y": _g(rng, n)})


def _relu_backward(n, rng):
    def fn(p):
        gx = jax.grad(lambda x: jnp.sum(jax.nn.relu(p["W"] @ x) * p["y"]))(p["x"])
        return jnp.sum(p["x"] * gx)
    return fn, {"W": _g(rng, n, n, scale=n ** -0.5), "x": _g(rng, n), "y": _g(rng, n)}


def _norm_small(n, rng):
    def fn(p):
        x = p["x"] * p["s"]
        return jnp.sum((x / jnp.sqrt(jnp.mean(x ** 2) + 1e-6)) ** 2)
    return fn, {"x": _g(rng, n), "s": np.float32(1.0 / n)}


def _zdot(n, rng):
    return (lambda p: jnp.dot(p["W"].T @ (p["W"] @ p["x"]), p["x"])), {"W": _g(rng, n, n, scale=n ** -0.5),
                                                                       "x": _g(rng, n)}


def _zdot_other_centered(n, rng):
    def fn(p):
        u = jnp.tanh(p["W"] @ p["x"]) * (p["V"] @ p["y"])
        return jnp.dot(p["W"].T @ u, p["x"])
    return fn, {"W": _g(rng, n, n, scale=n ** -0.5), "V": _g(rng, n, n, scale=n ** -0.5),
                "x": _g(rng, n), "y": _g(rng, n)}


def _batch_weak(n, rng):
    def fn(p):
        a = p["W"] @ p["x"]
        return jnp.sum(a * jnp.tanh(p["U"] @ p["y"] + p["s"] * a))
    return fn, {"W": _g(rng, n, n, scale=n ** -0.5), "U": _g(rng, n, n, scale=n ** -0.5),
                "x": _g(rng, n), "y": _g(rng, n), "s": np.float32(n ** -0.5)}


def _two_partners(n, rng):
    def fn(p):
        h, c = p["W"] @ p["x"], p["V"] @ p["y"]
        return jnp.sum(h * c * jnp.tanh(h + p["s"] * c + p["U"] @ p["z"]))
    return fn, {"W": _g(rng, n, n, scale=n ** -0.5), "V": _g(rng, n, n, scale=n ** -0.5),
                "U": _g(rng, n, n, scale=n ** -0.5), "x": _g(rng, n), "y": _g(rng, n), "z": _g(rng, n),
                "s": np.float32(n ** -0.5)}


def _norm_division(n, rng):
    def fn(p):
        x = p["E"]
        return jnp.sum(x / jnp.sqrt(jnp.mean(x ** 2, -1, keepdims=True)))
    return fn, {"E": _g(rng, 4, n)}


def _adam_like(n, rng):
    def fn(p):
        m = p["W"] @ p["x"]
        return jnp.sum(m / (jnp.sqrt(m ** 2) + p["eps"]))
    return fn, {"W": _g(rng, n, n, scale=n ** -0.5), "x": _g(rng, n), "eps": np.float32(1e-8)}


def _outer_map_matmat(n, rng):
    def fn(p):
        M = jnp.sign(jnp.outer(p["u"], p["v"])) @ p["W"]     # an outer map times an initial matrix, over one axis
        return jnp.sum((M @ p["x"]) ** 2)
    return fn, {"W": _g(rng, n, n, scale=n ** -0.5), "u": _g(rng, n), "v": _g(rng, n), "x": _g(rng, n)}


def _sparse_scatter(E, rng, k=2):
    v = rng.standard_normal(k).astype(np.float32)
    w = rng.standard_normal(E).astype(np.float32)
    idx = rng.choice(E, k, replace=False).astype(np.int32)

    def fn(p, d, h):
        s = jnp.zeros(E).at[d["idx"]].add(p["v"])           # k values into E slots, at positions the data picks
        return jnp.sum(s * p["w"])
    return fn, ({"v": v, "w": w}, {"idx": idx}, {})


def _two_matrices(n, rng):
    def fn(p):
        y = (p["B"] + p["A"]) @ p["x"]                    # two initial matrices at one scale, summed
        return jnp.sum((p["A"].T @ y) * p["x"])           # A^T A x pairs with x: n
    return fn, {"A": _g(rng, n, n, scale=n ** -0.5), "B": _g(rng, n, n, scale=n ** -0.5), "x": _g(rng, n)}


def _dslice_index(n, rng):
    i = np.int32(rng.integers(0, n))
    x = _g(rng, 2 * n)

    def fn(p, d, h):
        return jnp.sum(jax.lax.dynamic_slice(p["x"], (d["i"],), (n,)))
    return fn, ({"x": x}, {"i": i}, {})


def _fori_stacked(n, rng):
    def fn(p):
        h = jax.lax.fori_loop(0, 3, lambda l, h: jnp.tanh(p["W"][l] @ h), p["x"])
        return jnp.sum(h * h)
    return fn, {"W": _g(rng, 3, n, n, scale=n ** -0.5), "x": _g(rng, n)}


def _max_matrix(n, rng):
    return (lambda p: jnp.max(p["W"])), {"W": _g(rng, n, n, scale=n ** -0.5)}


def _max_fixed_axis(n, rng):
    return (lambda p: jnp.sum(jnp.max(p["X"], axis=1))), {"X": _g(rng, n, 4)}


def _pow_float(n, rng):
    return (lambda p: jnp.sum(p["x"] ** 3.0)), {"x": _g(rng, n)}


def _rows_of_leaf(n, rng):
    return (lambda p: jnp.dot(p["X"][0], p["X"][1])), {"X": _g(rng, 2, n)}


def _w_plus_wt(n, rng):
    return (lambda p: jnp.dot((p["W"] + p["W"].T) @ p["x"], p["W"].T @ p["x"])), \
        {"W": _g(rng, n, n, scale=n ** -0.5), "x": _g(rng, n)}


def _indicator_sum(n, rng):
    return (lambda p: jnp.sum((p["x"] > 0).astype(jnp.float32))), {"x": _g(rng, n)}


def _indicator_count(n, rng):
    return (lambda p: jnp.sum(p["x"] > 0).astype(jnp.float32)), {"x": _g(rng, n)}


def _masked_mean(n, rng):
    def fn(p):
        mask = (p["x"] > 0).astype(jnp.float32)
        return jnp.sum(mask * p["y"] ** 2) / jnp.sum(mask)
    return fn, {"x": _g(rng, n), "y": _g(rng, n)}


def _one_hot_pick(n, rng):
    t = rng.integers(0, n, (8,)).astype(np.int32)

    def fn(p, d, h):
        return jnp.sum(jax.nn.one_hot(d["t"], n) * p["x"][None, :])
    return fn, ({"x": _g(rng, n)}, {"t": t}, {})


def _log_sumsq(n, rng):
    return (lambda p: jnp.log(jnp.sum(p["x"] ** 2))), {"x": _g(rng, n)}


def _log_near_one(n, rng):
    return (lambda p: jnp.sum(jnp.log(1.0 + p["x"]))), {"x": _g(rng, n, scale=1.0 / n)}


def _exp_minus_linear(n, rng):
    return (lambda p: jnp.sum(jnp.exp(p["l"]) - 1.0 - p["l"])), {"l": _g(rng, n)}


def _maximum_both(n, rng):
    return (lambda p: jnp.sum(jnp.maximum(p["x"], p["y"]) * p["y"])), {"x": _g(rng, n), "y": _g(rng, n)}


def _compare_both(n, rng):
    return (lambda p: jnp.sum(jnp.where(p["x"] > p["y"], p["y"], 0.0))), {"x": _g(rng, n), "y": _g(rng, n)}


def _masked_lm(S, rng):
    V, d = 16, 8
    tok = rng.integers(0, V, (S,)).astype(np.int32)
    y = rng.standard_normal(S).astype(np.float32)

    def fn(p, dd, h):
        def loss(q):
            mask = (dd["tok"] != 0).astype(jnp.float32)
            return jnp.sum((q["emb"][dd["tok"]] @ q["w"] - dd["y"]) ** 2 * mask) / jnp.sum(mask)
        gr = jax.grad(loss)(p)
        return loss(jax.tree_util.tree_map(lambda a, b: a - 0.1 * b, p, gr))
    return fn, ({"emb": _g(rng, V, d), "w": _g(rng, d, scale=d ** -0.5)}, {"tok": tok, "y": y}, {})


def _and_where(n, rng):
    return (lambda p: jnp.sum(jnp.where((p["x"] > 0) & (p["y"] > 0), p["x"], 0.0))), {"x": _g(rng, n), "y": _g(rng, n)}


def _not_where(n, rng):
    return (lambda p: jnp.sum(jnp.where(~(p["x"] > 0), p["x"], 0.0))), {"x": _g(rng, n)}


def _band_attention(S, rng):
    d, w = 8, 4
    x = rng.standard_normal((S, d)).astype(np.float32)

    def fn(p, dd, h):
        s = (dd["x"] @ p["Wq"].T) @ (dd["x"] @ p["Wk"].T).T / d ** 0.5
        i, j = jnp.arange(S)[:, None], jnp.arange(S)[None, :]
        pr = jax.nn.softmax(jnp.where((j <= i) & (i - j < w), s, -jnp.inf), axis=-1)
        return jnp.sum(pr ** 2)
    return fn, ({"Wq": _g(rng, d, d, scale=d ** -0.5), "Wk": _g(rng, d, d, scale=d ** -0.5)}, {"x": x}, {})


def _knot_interval(G, rng):
    """sum over 16 data x and the knots t_g of a grid spaced 2/G of c_g 1[t_g <= x < t_(g+1)], a B-spline's order-0
    basis as efficient-kan writes it: each x in one interval, G^-1 for c of G^-1 (bug: read as holding at every knot,
    G^-3/4, a cubic basis built on it reading G^3 where it sums to one)."""
    grid = (np.arange(-3, G + 4) * (2.0 / G) - 1.0).astype(np.float32)

    def fn(p, d, h):
        b = ((d["x"] >= grid[:-1]) & (d["x"] < grid[1:])).astype(jnp.float32)
        return jnp.sum(b * p["c"])
    return fn, ({"c": _g(rng, G + 6, scale=1.0 / G)}, {"x": rng.uniform(-1, 1, (16, 1)).astype(np.float32)}, {})


def _einsum_row_norm(n, rng):
    return (lambda p: jnp.sum(jnp.einsum("ij,ij->i", p["W"], p["W"]))), {"W": _g(rng, n, n, scale=n ** -0.5)}


def _where_broadcast(n, rng):
    def fn(p):
        x = p["x"]
        return jnp.sum(jnp.where((x > 0)[:, None], x[:, None] * jnp.ones((1, 4)), 0.0))
    return fn, {"x": _g(rng, n)}


def _mask_concat_where(n, rng):
    def fn(p):
        x, y = p["x"], p["y"]
        return jnp.sum(jnp.where(jnp.concatenate([x > 0, y > 0]), jnp.concatenate([x, y]), 0.0))
    return fn, {"x": _g(rng, n), "y": _g(rng, n)}


def _int_sign(n, rng):
    return (lambda p: jnp.sum(jnp.where(p["x"] > 0, 1, -1).astype(jnp.float32))), {"x": _g(rng, n)}


def _sign_times_x(n, rng):
    return (lambda p: jnp.sum(jnp.where(p["x"] > 0, 1.0, -1.0) * p["x"])), {"x": _g(rng, n)}


def _draw_sum(sampler):
    def build(n, rng):
        return (lambda p: jnp.sum(sampler(jax.random.PRNGKey(0), n) * p["c"])), {"c": np.float32(1.0)}
    return build


def _draw_product(n, rng):
    """The sum of D x, D an n x n matrix of normal draws the program makes (a random projection drawn anew)."""
    return (lambda p: jnp.sum(jax.random.normal(jax.random.PRNGKey(0), (n, n)) @ p["x"])), {"x": _g(rng, n)}


def _uniform_scaled(n, rng):
    """The sum of u x, u drawn uniform over [-n^-1/2, n^-1/2] (a Kaiming uniform): n^0."""
    b = float(n ** -0.5)
    return (lambda p: jnp.sum(jax.random.uniform(jax.random.PRNGKey(0), (n,), minval=-b, maxval=b) * p["x"])), \
        {"x": _g(rng, n)}


def _nested_draws(T, rng):
    """An outer scan over T steps around an inner one over T steps whose draw is keyed by the inner step alone, the same
    at every outer step: T^3/2 (measured 1.54), which no record holds."""
    def fn(p, d, h):
        def outer(m, t):
            def inner(mi, u):
                return mi + jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(0), u), (16,)), None
            mi, _ = jax.lax.scan(inner, jnp.zeros(16), jnp.arange(T))
            return m + mi, None
        m, _ = jax.lax.scan(outer, jnp.zeros(16), jnp.arange(T))
        return jnp.sum(m * p["g"])
    return fn, ({"g": _g(rng, 16)}, {}, {})


def _noise_steps(kind):
    """An MLP whose first hidden layer gets Gaussian noise added at each of 3 sign-SGD steps under µP: 'fresh' sigma xi
    with xi from the step's own key, fold_in(key, t); 'same' from one key at every step; 'dropout' Gaussian dropout
    written as a sum, h + sigma h xi; 'scale' s xi with s a learned scalar; 'phases' fresh noise over two scans of
    training, 2 steps and then 1 from the first's parameters; 'sum' the noise added to the last hidden layer
    instead, read out by a sum, sum(w (h + sigma xi)); 'clip' the noise clipped to [-2, 2]; 'cliphp' to [-c, c] with
    c a hyperparameter; 'nnet' NoisyNet's noise function, sgn(xi) |xi|^1/2; 'vjp' the gradient taken with jax.vjp;
    'pre' with a jax.grad made before the trace, as a script makes it once; 'eval' the loss read at the end with
    noise from a key of its own (the others read it without noise); 'samef' tanh(xi) of one key's draw computed in
    every step; 'xssame' one draw broadcast along the steps and scanned over; 'carried' each step's noise drawn in the
    step before and carried; 'step0' fresh noise with the loss read at the end with the first step's draw; 'metric' a
    validation loss on a draw no gradient reads, summed in a carry over the steps and read at the end; 'plusr'
    tanh(xi + r), r a random array the program closes over; 'wsign' the noise as a random sign written with where;
    'sum-div', 'sum-where', 'sum-T' and 'sum-rev' the readout 'sum' with the product halved, masked by a datum,
    transposed or reversed before the sum; 'unif-s' a uniform on [-s, s] from one key, s a learned scalar the sampler
    reads. The second layer's learned change (the readout's, for 'sum') meets fresh noise incoherently, short of its
    instruction by n^-1/2, and the same noise at every step coherently."""
    readout = kind.startswith("sum")

    def loss_at(q, xi, d, h):
        z = jax.nn.relu(d["x"] @ q["W0"].T)
        noise = {"clip": lambda: jnp.clip(xi, -2.0, 2.0), "cliphp": lambda: jnp.clip(xi, -h["c"], h["c"]),
                 "nnet": lambda: jnp.sign(xi) * jnp.sqrt(jnp.abs(xi)), "samef": lambda: jnp.tanh(xi),
                 "wsign": lambda: jnp.where(xi > 0, 1.0, -1.0)}.get(kind, lambda: xi)()
        if not readout:
            z = z + (h["sigma"] * z * noise if kind == "dropout"
                     else (q["s"] if kind == "scale" else h["sigma"]) * noise)
        z = jax.nn.relu(z @ q["W1"].T)
        if not readout:
            return jnp.mean((z @ q["w"] - d["y"]) ** 2)
        v = (z + h["sigma"] * xi) * q["w"]
        out = {"sum": lambda: jnp.sum(v, -1), "sum-div": lambda: jnp.sum(v / 2.0, -1),
               "sum-where": lambda: jnp.sum(jnp.where(d["m"] > 0.5, v, 0.0), -1), "sum-T": lambda: jnp.sum(v.T, 0),
               "sum-rev": lambda: jnp.sum(v[:, ::-1], -1)}[kind]()
        return jnp.mean((out - d["y"]) ** 2)

    def build(n, rng):
        params = {"W0": _g(rng, n, 8), "W1": _g(rng, n, n, scale=n ** -0.5), "w": _g(rng, n, scale=1.0 / n)}
        data = {"x": _g(rng, 4, 8), "y": _g(rng, 4)}
        hp = {"lr": {"W0": np.float32(1e-2), "W1": np.float32(1e-2 / n), "w": np.float32(1e-2 / n)},
              "sigma": np.float32(0.1)}
        if kind in ("scale", "unif-s"):
            params["s"], hp["lr"]["s"] = np.float32(0.1), np.float32(1e-2)
        if kind == "sum-where":
            data["m"] = (np.random.default_rng(5).random(n) > 0.3).astype(np.float32)
        if kind == "cliphp":
            hp["c"] = np.float32(2.0)
        made = jax.grad(loss_at)                  # (made before the trace: 'pre')
        r = _g(np.random.default_rng(7), 4, n)    # a random array the program closes over ('plusr'), its own draw

        def fn(p, d, h):
            def loss(q, xi):
                return loss_at(q, jnp.tanh(xi + r) if kind == "plusr" else xi, d, h)

            def gradient(q, xi):
                if kind == "vjp":
                    return jax.vjp(lambda r: loss(r, xi), q)[1](jnp.float32(1.0))[0]
                return made(q, xi, d, h) if kind == "pre" else jax.grad(loss)(q, xi)

            def step_on(q, xi):
                g = gradient(q, xi)
                return {k: q[k] - h["lr"][k] * jnp.sign(g[k]) for k in q}

            def step(q, t):
                if kind == "unif-s":
                    u = jax.random.uniform(jax.random.PRNGKey(0), (4, n), minval=-q["s"], maxval=q["s"])
                    return step_on(q, u), None
                key = jax.random.PRNGKey(0) if kind in ("same", "samef") else jax.random.fold_in(jax.random.PRNGKey(0),
                                                                                                 t)
                return step_on(q, jax.random.normal(key, (4, n))), None

            def train(q, ts, xi):
                def body(q_, t):
                    g = gradient(q_, xi)
                    return {k: q_[k] - h["lr"][k] * jnp.sign(g[k]) for k in q_}, None
                return jax.lax.scan(body, q, ts)[0]
            if kind == "between":
                q = train(p, jnp.arange(2), jnp.zeros((4, n)))
                return loss(train(q, jnp.arange(2, 4), jax.random.normal(jax.random.PRNGKey(7), (4, n))),
                            jnp.zeros((4, n)))
            first = lambda: jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(0), 0), (4, n))
            if kind == "xssame":
                xs = jnp.broadcast_to(jax.random.normal(jax.random.PRNGKey(0), (4, n)), (3, 4, n))
                return loss(jax.lax.scan(lambda q_, xi: (step_on(q_, xi), None), p, xs)[0], jnp.zeros((4, n)))
            if kind == "carried":
                def carry_step(c, t):
                    q_, xi = c
                    return (step_on(q_, xi), jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(0), t + 1),
                                                               (4, n))), None
                return loss(jax.lax.scan(carry_step, (p, first()), jnp.arange(3))[0][0], jnp.zeros((4, n)))
            if kind == "step0":
                return loss(jax.lax.scan(step, p, jnp.arange(3))[0], first())
            if kind == "metric":
                xe = jax.random.normal(jax.random.PRNGKey(1), (4, n))

                def metric_step(c, t):
                    q_, acc = c
                    return (step_on(q_, jnp.zeros((4, n))), acc + loss(q_, xe)), None
                q, acc = jax.lax.scan(metric_step, (p, jnp.float32(0.0)), jnp.arange(3))[0]
                return acc + loss(q, xe)
            if kind == "evalpre":
                xi = jax.random.normal(jax.random.PRNGKey(1), (4, n))
                return loss(jax.lax.scan(step, p, jnp.arange(3))[0], xi)
            if kind == "phases":
                q, _ = jax.lax.scan(step, p, jnp.arange(2))
                q, _ = jax.lax.scan(step, q, jnp.arange(2, 3))
            else:
                q, _ = jax.lax.scan(step, p, jnp.arange(3))
            if kind == "eval":
                return loss(q, jax.random.normal(jax.random.PRNGKey(1), (4, n)))
            if kind == "evalloop":
                def ev(c, i):
                    return c + 0.5 * loss(q, jax.random.normal(jax.random.PRNGKey(1), (4, n))), None
                return jax.lax.scan(ev, jnp.float32(0.0), jnp.arange(2))[0]
            if kind == "evaltwice":
                ev = jax.jit(lambda q_, x, key: loss_at(q_, jax.random.normal(key, (4, n)), {**d, "x": x}, h))
                return 0.5 * (ev(q, d["x"], jax.random.PRNGKey(1)) + ev(q, 2.0 * d["x"], jax.random.PRNGKey(1)))
            return loss(q, jnp.zeros((4, n)))
        return fn, (params, data, hp)
    return build


def _uniform_reads(kind):
    """A centered uniform whose sampler partial evaluation splits ('split': sum(grad_W f), f(W) = 1 . c_2, c_0 = 0,
    c_{l+1} = W c_l / sqrt(n) + u_l, u_l uniform on [-1, 1) from fold_in(key, l) inside a scan of 2 steps that jax.grad
    differentiates: sqrt(n) sum(u_0), n), and one on [-b, b) with b a parameter ('param': w sum(u), n^1/2)."""
    def build(n, rng):
        key = jax.random.PRNGKey(3)

        def fn(p):
            if kind == "param":
                return p["w"][0] * jnp.sum(jax.random.uniform(key, (n,), minval=-p["b"][0], maxval=p["b"][0]))

            def f(W):
                def layer(c, l):
                    u = jax.random.uniform(jax.random.fold_in(key, l), (n,), minval=-1.0, maxval=1.0)
                    return W @ c / jnp.sqrt(jnp.float32(n)) + u, None
                return jnp.sum(jax.lax.scan(layer, jnp.zeros(n), jnp.arange(2))[0])
            return jnp.sum(jax.grad(f)(p["W"]))
        return fn, ({"W": _g(rng, n, n)} if kind == "split" else {"w": np.float32([1.0]), "b": np.float32([1.5])})
    return build


def _noise_quad(n, rng):
    """Two hidden layers of one input with the same fresh noise added to both, multiplied entrywise and read out,
    w . ((h + sigma xi) (g + sigma xi)), 3 sign-SGD steps: the product holds sigma^2 xi^2, whose mean the readout's
    learned change meets coherently."""
    params = {"W0": _g(rng, n, 8), "W2": _g(rng, n, 8), "w": _g(rng, n, scale=1.0 / n)}
    data = {"x": _g(rng, 4, 8), "y": _g(rng, 4)}
    hp = {"lr": {"W0": np.float32(1e-2), "W2": np.float32(1e-2), "w": np.float32(1e-2 / n)}, "sigma": np.float32(0.1)}

    def fn(p, d, h):
        def loss(q, xi):
            a = jax.nn.relu(d["x"] @ q["W0"].T) + h["sigma"] * xi
            b = jax.nn.relu(d["x"] @ q["W2"].T) + h["sigma"] * xi
            return jnp.mean(((a * b) @ q["w"] - d["y"]) ** 2)

        def step(q, t):
            g = jax.grad(loss)(q, jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(0), t), (4, n)))
            return {k: q[k] - h["lr"][k] * jnp.sign(g[k]) for k in q}, None
        q, _ = jax.lax.scan(step, p, jnp.arange(3))
        return loss(q, jnp.zeros((4, n)))
    return fn, (params, data, hp)


def _noise_scan(n, rng):
    """Fresh noise added inside a scan over two layers that jax.grad differentiates, at each of 3 sign-SGD steps under
    µP, the loss read at the end without it: partial evaluation splits the sampler into a call with no inputs (its
    constants) beside the one that reads the key."""
    params = {"W0": _g(rng, n, 8), "W1": _g(rng, n, n, scale=n ** -0.5), "w": _g(rng, n, scale=1.0 / n)}
    data = {"x": _g(rng, 4, 8), "y": _g(rng, 4)}
    hp = {"lr": {"W0": np.float32(1e-2), "W1": np.float32(1e-2 / n), "w": np.float32(1e-2 / n)},
          "sigma": np.float32(0.1)}

    def fn(p, d, h):
        def loss(q, key, s):
            def layer(c, l):
                xi = jax.random.normal(jax.random.fold_in(key, l), (4, n))
                return jax.nn.relu(c @ q["W1"].T + s * xi), None
            z, _ = jax.lax.scan(layer, jax.nn.relu(d["x"] @ q["W0"].T), jnp.arange(2))
            return jnp.mean((z @ q["w"] - d["y"]) ** 2)

        def step(q, t):
            g = jax.grad(loss)(q, jax.random.fold_in(jax.random.PRNGKey(0), t), h["sigma"])
            return {k: q[k] - h["lr"][k] * jnp.sign(g[k]) for k in q}, None
        q, _ = jax.lax.scan(step, p, jnp.arange(3))
        return loss(q, jax.random.PRNGKey(1), 0.0)
    return fn, (params, data, hp)


def _wn_nogain(n, rng):
    """h = relu(x (V / |V|_rows)^T) read out by w, 3 Adam steps: V's scale is the program's one exact symmetry, and no
    first-use output sees it."""
    params = {"V0": _g(rng, n, 8), "w": _g(rng, n, scale=1.0 / n)}
    data = {"x": _g(rng, 4, 8), "y": _g(rng, 4)}
    hp = {"lr": {"V0": np.float32(1e-2), "w": np.float32(1e-2 / n)}, "eps": {"V0": np.float32(1e-8 / n),
                                                                            "w": np.float32(1e-8)}}

    def fn(p, d, h):
        def loss(q):
            V = q["V0"]
            z = jax.nn.relu(d["x"] @ (V / jnp.linalg.norm(V, axis=1, keepdims=True)).T)
            return jnp.mean((z @ q["w"] - d["y"]) ** 2)

        def step(c, _):
            q, m, v = c
            g = jax.grad(loss)(q)
            m = {k: 0.9 * m[k] + 0.1 * g[k] for k in q}
            v = {k: 0.99 * v[k] + 0.01 * g[k] ** 2 for k in q}
            return ({k: q[k] - h["lr"][k] * m[k] / (jnp.sqrt(v[k]) + h["eps"][k]) for k in q}, m, v), None
        zeros = {k: jnp.zeros_like(x) for k, x in p.items()}
        (q, _, _), _ = jax.lax.scan(step, (p, zeros, zeros), None, length=3)
        return loss(q)
    return fn, (params, data, hp)


def _ema_ctx_param(S, rng):
    """Over the context S at initialization: c <- c + r (U x_t - c), r = 1/S, started at a learned vector c0 and read
    out by tanh(c) w. Nothing trains."""
    n = 16
    params = {"U": _g(rng, n, 4), "c0": _g(rng, n), "w": _g(rng, n, scale=1.0 / n)}
    data = {"x": _g(rng, S, 4), "y": np.float32(0.5)}

    def fn(p, d, h):
        c, _ = jax.lax.scan(lambda c, xt: (c + h["r"] * (p["U"] @ xt - c), None), p["c0"], d["x"])
        return (jnp.tanh(c) @ p["w"] - d["y"]) ** 2
    return fn, (params, data, {"r": np.float32(1.0 / S)})


def _complex_rope(n, rng):
    """A rotation written with complex numbers, exp(1j a) x: refused by name (bug: a TypeError)."""
    return (lambda p: jnp.sum(jnp.real(jnp.exp(1j * p["a"]) * p["x"]))), {"a": _g(rng, n), "x": _g(rng, n)}


def _complex_literal(n, rng):
    """A complex literal, sum Re(x * full(n, 1j)) ^ 2: refused by name where the literal is read (bug: a
    TypeError in Interp.lit, before the instruction that would refuse it)."""
    return (lambda p: jnp.sum(jnp.real(p["x"] * jnp.full(n, 1j))) ** 2), {"x": _g(rng, n)}


def _fft_power(n, rng):
    """sum |fft(x)|^2, n sum x^2 by Parseval: refused by name (bug: read as integer bookkeeping, n^1)."""
    return (lambda p: jnp.sum(jnp.abs(jnp.fft.fft(p["x"])) ** 2)), {"x": _g(rng, n)}


def _drawn_fixed(n, rng):
    """An MLP (W0: n x 8) trained by sign-SGD on inputs x (4, 8) drawn afresh at each of 3 steps, returning the mean
    of its training losses: a draw along fixed axes alone is data, which the first layer's learned change meets as it
    meets any input, its term pinning the first layer's rate."""
    params = {"W0": _g(rng, n, 8), "W1": _g(rng, n, n, scale=n ** -0.5), "w": _g(rng, n, scale=1.0 / n)}
    data = {"u": _g(rng, 8)}
    hp = {"lr": {"W0": np.float32(1e-2), "W1": np.float32(1e-2 / n), "w": np.float32(1e-2 / n)}}

    def fn(p, d, h):
        def loss(q, x):
            return jnp.mean((jax.nn.relu(jax.nn.relu(x @ q["W0"].T) @ q["W1"].T) @ q["w"] - jnp.sin(x @ d["u"])) ** 2)

        def step(q, t):
            x = jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(0), t), (4, 8))
            lt, g = jax.value_and_grad(loss)(q, x)
            return {k: q[k] - h["lr"][k] * jnp.sign(g[k]) for k in q}, lt
        _, losses = jax.lax.scan(step, p, jnp.arange(3))
        return jnp.mean(losses)
    return fn, (params, data, hp)


def _key_handed(kind):
    """m <- m + g z over T steps with z drawn from the loop's carried key: a jitted step that hands the key back
    ('jit', JAX keeps the call), or a step that replaces it by PRNGKey(0) ('const'), one key from the second step on:
    one draw at every step, T; or two scans of one body that splits its key and draws, the second from the first's
    key ('two'), each step's draw its own in both, T^1/2."""
    jstep = jax.jit(lambda m, k, g: (m + g * jax.random.normal(k, (16,)), k))

    def split_draw(k, _):
        k, sub = jax.random.split(k)
        return k, jax.random.normal(sub, (16,))

    def build(T, rng):
        def fn(p, d, h):
            if kind == "two":
                k1, ys1 = jax.lax.scan(split_draw, jax.random.PRNGKey(0), None, length=T)
                _, ys2 = jax.lax.scan(split_draw, k1, None, length=T)
                return jnp.sum(ys1 * ys2 * p["g"])

            def body(c, t):
                m, k = c
                if kind == "jit":
                    return jstep(m, k, p["g"]), None
                return (m + p["g"] * jax.random.normal(k, (16,)), jax.random.PRNGKey(0)), None
            (m, _), _ = jax.lax.scan(body, (jnp.zeros(16), jax.random.PRNGKey(0)), jnp.arange(T))
            return jnp.sum(m * p["g"])
        return fn, ({"g": _g(rng, 16)}, {}, {})
    return build


def _key_reused(kind):
    """One key drawn from twice: v <- v + z over 3 steps, then v . z after the loop ('after': 3 |z|^2, n); z from a
    jitted helper and directly ('helper': |z|^2, n); u = D x in a 3-step loop and D x after it, D an n x n matrix
    from one key ('matrix': |D x|^2, n^2). Or keys that differ: two 3-step training loops of one step function (x <-
    x + 0.1 z, z from the key split off the carried one), the second from the first's key ('train': sum_t z1_t .
    z2_t, n^1/2)."""
    helper = jax.jit(lambda k, n: jax.random.normal(k, (n,)) + 0.0, static_argnums=1)

    def build(n, rng):
        def fn(p):
            k = jax.random.PRNGKey(0)
            if kind == "after":
                (v, k2), _ = jax.lax.scan(lambda c, t: ((c[0] + jax.random.normal(c[1], (n,)), c[1]), None),
                                          (jnp.zeros(n), k), jnp.arange(3))
                return v @ jax.random.normal(k2, (n,)) * p["x"][0]
            if kind == "helper":
                return helper(k, n) @ jax.random.normal(k, (n,)) * p["x"][0]
            if kind == "train":
                def step(c, _):
                    x, key = c
                    key, sub = jax.random.split(key)
                    z = jax.random.normal(sub, (n,))
                    return (x + 0.1 * z, key), z
                (x1, k1), z1 = jax.lax.scan(step, (p["x"], k), None, length=3)
                (x2, _), z2 = jax.lax.scan(step, (x1, k1), None, length=3)
                return jnp.sum(z1 * z2) + 0.0 * jnp.sum(x2)
            u, _ = jax.lax.scan(lambda u, t: (jax.random.normal(k, (n, n)) @ p["x"], None), jnp.zeros(n), jnp.arange(3))
            return u @ (jax.random.normal(k, (n, n)) @ p["x"])
        return fn, {"x": _g(rng, n)}
    return build


def _random_features(kind):
    """Random features of the data with a trained readout, phi = sin(x W_r^T) over n features of 8 inputs and out =
    phi . w, 3 sign-SGD steps on w (lr 1e-2 / n): 'key' W_r drawn in the step from one key, the same at every step;
    'fresh' W_r drawn afresh at each step, fold_in(key, t). The loss is read at the end with the first step's W_r. The
    readout's change, learned on phi, meets the features of a draw a step read at their scale."""
    def build(n, rng):
        params = {"w": _g(rng, n, scale=1.0 / n)}
        data = {"x": _g(rng, 4, 8), "y": _g(rng, 4)}

        def fn(p, d, h):
            draw = lambda t: jax.random.normal(jax.random.PRNGKey(0) if kind == "key" else
                                               jax.random.fold_in(jax.random.PRNGKey(0), t), (n, 8))
            loss = lambda q, W: jnp.mean((jnp.sin(d["x"] @ W.T) @ q["w"] - d["y"]) ** 2)

            def step(q, t):
                g = jax.grad(loss)(q, draw(t))
                return {"w": q["w"] - h["lr"] * jnp.sign(g["w"])}, None
            return loss(jax.lax.scan(step, p, jnp.arange(3))[0], draw(0))
        return fn, (params, data, {"lr": np.float32(1e-2 / n)})
    return build


def _frozen_features(n, rng):
    """A frozen backbone with a trained readout: W0 (n x 8) and W1 (n x n) are parameters the steps do not update, h =
    tanh(relu(x W0^T) W1^T + sigma xi) with xi fresh at each of 3 sign-SGD steps on w (lr 1e-2 / n), and the loss read
    at the end with noise from a key of its own. The readout's change, learned on h at every step, meets the backbone's
    data part at its scale whatever the noise, through W1's Z-hats on one input, a new Gaussian at each step)."""
    params = {"W0": _g(rng, n, 8), "W1": _g(rng, n, n, scale=n ** -0.5), "w": _g(rng, n, scale=1.0 / n)}
    data = {"x": _g(rng, 4, 8), "y": _g(rng, 4)}

    def fn(p, d, h):
        def loss(q, xi):
            z = jax.nn.relu(d["x"] @ q["W0"].T)
            return jnp.mean((jnp.tanh(z @ q["W1"].T + h["sigma"] * xi) @ q["w"] - d["y"]) ** 2)

        def step(q, t):
            g = jax.grad(loss)(q, jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(0), t), (4, n)))
            return {**q, "w": q["w"] - h["lr"] * jnp.sign(g["w"])}, None
        q, _ = jax.lax.scan(step, p, jnp.arange(3))
        return loss(q, jax.random.normal(jax.random.PRNGKey(1), (4, n)))
    return fn, (params, data, {"lr": np.float32(1e-2 / n), "sigma": np.float32(0.1)})


def _noise_through_matrix(n, rng):
    """Noise on the first hidden layer that reaches the loss only through a matrix: z = relu(x W0^T) + sigma xi with xi
    fresh at each of 3 sign-SGD steps under µP, out = (z W1^T) . w with µP's zero readout, the loss after training
    without noise. The readout's change meets the noise through W1's initial matrix (a Z-hat of W1 on the noise), and
    fresh noise only incoherently: no term."""
    params = {"W0": _g(rng, n, 8), "W1": _g(rng, n, n, scale=n ** -0.5), "w": np.zeros(n, np.float32)}
    data = {"x": _g(rng, 4, 8), "y": _g(rng, 4)}
    hp = {"lr": {"W0": np.float32(1e-2), "W1": np.float32(1e-2 / n), "w": np.float32(1e-2 / n)},
          "sigma": np.float32(0.1)}

    def fn(p, d, h):
        def loss(q, xi):
            z = jax.nn.relu(d["x"] @ q["W0"].T) + h["sigma"] * xi
            return jnp.mean(((z @ q["W1"].T) @ q["w"] - d["y"]) ** 2)

        def step(q, t):
            g = jax.grad(loss)(q, jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(0), t), (4, n)))
            return {k: q[k] - h["lr"][k] * jnp.sign(g[k]) for k in q}, None
        q, _ = jax.lax.scan(step, p, jnp.arange(3))
        return loss(q, jnp.zeros((4, n)))
    return fn, (params, data, hp)


def _maclaurin(n, rng):
    """Random Maclaurin features of degree 2 (a polynomial kernel's random features) with a trained readout: phi =
    (x W1^T)(x W2^T) / 8 over n features, W1, W2 (n x 8) drawn from keys 0 and 1 and the features computed once before
    training, 3 SGD steps on w (lr 1e-2 / n) and the loss after training on the same features. The readout's change,
    learned on phi, meets phi at its scale through phi's own square, which no mean slope carries."""
    params = {"w": _g(rng, n, scale=1.0 / n)}
    data = {"x": _g(rng, 4, 8), "y": _g(rng, 4)}

    def fn(p, d, h):
        phi = (d["x"] @ jax.random.normal(jax.random.PRNGKey(0), (n, 8)).T) * (
            d["x"] @ jax.random.normal(jax.random.PRNGKey(1), (n, 8)).T) / 8.0
        loss = lambda q: jnp.mean((phi @ q["w"] - d["y"]) ** 2)
        q, _ = jax.lax.scan(lambda q, t: ({"w": q["w"] - h["lr"] * jax.grad(loss)(q)["w"]}, None), p, jnp.arange(3))
        return loss(q)
    return fn, (params, data, {"lr": np.float32(1e-2 / n)})


def _transposed_constant(n, rng):
    """A random matrix R (n x n / sqrt(n)) the program closes over as a numpy array and transposes at each use (R.T,
    a new array each time), features tanh(x R^T) of a datum along the width and a readout trained 3 sign-SGD steps on
    them; the output is the readout's change against the features, mean_b h[b] . (w_T - w_0): of order one, the change
    learned on those features (bug: n^-1/2, each R.T read as another random matrix)."""
    R = _g(rng, n, n, scale=n ** -0.5)
    params = {"w": _g(rng, n, scale=1.0 / n)}
    data = {"x": _g(rng, 4, n), "y": _g(rng, 4)}

    def fn(p, d, h):
        loss = lambda q: jnp.mean((jnp.tanh(d["x"] @ R.T) @ q["w"] - d["y"]) ** 2)

        def step(q, t):
            return {"w": q["w"] - h["lr"] * jnp.sign(jax.grad(loss)(q)["w"])}, None
        q, _ = jax.lax.scan(step, p, jnp.arange(3))
        return jnp.mean(jnp.tanh(d["x"] @ R.T) @ (q["w"] - p["w"]))
    return fn, (params, data, {"lr": np.float32(1e-2 / n)})


def _slot_noise(kind):
    """A learned positional table P (S x 8) and noise drawn per position in a scan over the S positions, from
    fold_in(fold_in(key, t), s) at each of 3 sign-SGD steps ('fresh') or from fold_in(key, s) at every step ('same').
    Each step adds to a carry the table's change against that step's noise, sum (P_t - P_0) xi_t, which the program
    returns: S^1/2 for fresh noise, the change learned without it, and S for the same noise (bug: fresh read as S, each
    slot's draw one Gaussian at every step of the steady state)."""
    def build(S, rng):
        key = jax.random.PRNGKey(3)
        params = {"P": _g(rng, S, 8, scale=S ** -0.5), "w": _g(rng, 8, scale=8 ** -0.5)}
        data = {"x": _g(rng, S, 8), "y": np.float32(0.5)}

        def fn(p, d, h):
            def noise(t):
                def body(c, s):
                    k = jax.random.fold_in(jax.random.fold_in(key, t) if kind == "fresh" else key, s)
                    return c, jax.random.normal(k, (8,))
                return jax.lax.scan(body, 0.0, jnp.arange(S))[1]

            def loss(q, xi):
                return (jnp.tanh(jnp.einsum("sd,sd->d", q["P"], d["x"] + xi)) @ q["w"] - d["y"]) ** 2

            def step(c, t):
                q, acc = c
                xi = noise(t)
                acc = acc + jnp.einsum("sd,sd->", q["P"] - p["P"], xi)
                g = jax.grad(loss)(q, xi)
                return ({k: q[k] - 1e-2 * jnp.sign(g[k]) for k in q}, acc), None
            return jax.lax.scan(step, (p, jnp.float32(0.0)), jnp.arange(3))[0][1]
        return fn, (params, data, {})
    return build


def _ctx_same_noise(summed):
    """Over the context S: a zero-started positional table P (S x 8, or S x 8 x 2 read as P.sum(-1), 'summed') and a
    fixed readout w (8), loss (tanh(sum_s P_s (1 + sigma xi_s)) . w - y)^2 with xi drawn per position in a scan over
    the positions from fold_in(key, s), the same at every one of 3 SGD steps (lr 0.1 / S), and the loss after training
    with the same noise. The table's change, learned on 1 + sigma xi, holds lr sigma xi_s and meets sigma xi at tanh's
    input coherently, a term at its scale (bug: dropped in a parity analysis). 'summed' is open: the
    sum over the fixed axis keeps no parity component of the change."""
    def build(S, rng):
        params = {"P": np.zeros((S, 8, 2) if summed else (S, 8), np.float32), "w": _g(rng, 8, scale=8 ** -0.5)}
        key = jax.random.PRNGKey(3)

        def fn(p, d, h):
            def noise():
                return jax.lax.scan(lambda c, s: (c, jax.random.normal(jax.random.fold_in(key, s), (8,))), 0.0,
                                    jnp.arange(S))[1]

            def loss(q, xi):
                P = q["P"].sum(-1) if summed else q["P"]
                return (jnp.tanh(jnp.einsum("sd,sd->d", P, 1.0 + h["sigma"] * xi)) @ q["w"] - d["y"]) ** 2

            def step(q, t):
                return {**q, "P": q["P"] - h["lr"] * jax.grad(loss)(q, noise())["P"]}, None
            return loss(jax.lax.scan(step, p, jnp.arange(3))[0], noise())
        return fn, (params, {"y": np.float32(0.5)}, {"lr": np.float32(0.1 / S), "sigma": np.float32(1.0)})
    return build


def _same_noise_low(n, rng):
    """A zero-started readout w of noisy features tanh(x W0^T) + sigma xi, xi from one key at every one of 3 SGD steps
    (lr 0.1 / n) and at the loss after training, sigma written n^-1. The readout's change, learned on the noise, holds
    lr sigma xi and meets sigma xi coherently at any level of sigma: a term n^-3/2 short here (bug: dropped wherever
    its coherent part n lr sigma^2 falls below its fluctuation, so that the requirements changed with sigma)."""
    params = {"W0": _g(rng, n, 8), "w": np.zeros(n, np.float32)}
    data = {"x": _g(rng, 4, 8), "y": _g(rng, 4)}
    xi = lambda: jax.random.normal(jax.random.PRNGKey(0), (4, n))

    def fn(p, d, h):
        def loss(q, x):
            return jnp.mean(((jnp.tanh(d["x"] @ q["W0"].T) + h["sigma"] * x) @ q["w"] - d["y"]) ** 2)

        def step(q, t):
            return {**q, "w": q["w"] - h["lr"] * jax.grad(loss)(q, xi())["w"]}, None
        return loss(jax.lax.scan(step, p, jnp.arange(3))[0], xi())
    return fn, (params, data, {"lr": np.float32(0.1 / n), "sigma": np.float32(1.0 / n)})


def _noise_into_matrix(kind):
    """The noisy MLP of noise-fresh-steps (relu, sign-SGD under µP, noise fresh at each of 3 steps added to the first
    hidden layer) with its hidden matrix reparameterized: 'wn' weight normalization along rows, g V / |V_i| with g a
    learned gain, 'mask' an entrywise product with a random matrix the program closes over, z @ (W1 * R). The next
    layer's learned change meets the step's fresh draw only incoherently: no term (bug: kept n^-1/2 short, a named
    matrix ('wn', V's initial matrix scaled along its rows by learned factors) and an entrywise product of matrices
    ('mask') taken to covary with everything)."""
    def build(n, rng):
        params = {"W0": _g(rng, n, 8), "w": _g(rng, n, scale=1.0 / n)}
        lr = {"W0": np.float32(1e-2), "w": np.float32(1e-2 / n)}
        if kind == "wn":
            params.update(V=_g(rng, n, n), g1=np.ones(n, np.float32))
            lr.update(V=np.float32(1e-2), g1=np.float32(1e-2))
        else:
            params["W1"], lr["W1"] = _g(rng, n, n, scale=n ** -0.5), np.float32(1e-2 / n)
        R = _g(np.random.default_rng(11), n, n)
        data = {"x": _g(rng, 4, 8), "y": _g(rng, 4)}

        def fn(p, d, h):
            def loss(q, xi):
                z = jax.nn.relu(d["x"] @ q["W0"].T) + h["sigma"] * xi
                if kind == "wn":
                    z = z @ (q["g1"][:, None] * q["V"] / jnp.sqrt(jnp.sum(q["V"] * q["V"], axis=1, keepdims=True))).T
                else:
                    z = z @ (q["W1"] * R)
                return jnp.mean((jax.nn.relu(z) @ q["w"] - d["y"]) ** 2)

            def step(q, t):
                g = jax.grad(loss)(q, jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(0), t), (4, n)))
                return {k: q[k] - h["lr"][k] * jnp.sign(g[k]) for k in q}, None
            return loss(jax.lax.scan(step, p, jnp.arange(3))[0], jnp.zeros((4, n)))
        return fn, (params, data, {"lr": lr, "sigma": np.float32(0.1)})
    return build


def _per_example_noise(spell):
    """A zero-started readout with the same multiplicative noise at each of 3 SGD steps, out = (w (1 + sigma xi)) .
    tanh(x W0^T), its gradient taken of the batch's mean loss ('grad') or per example under vmap and averaged over the
    batch ('vmap', jnp.mean(vmap(grad)(x), 0), as a script writes per-example gradients): one update either way, whose
    change of w, learned with the noise, meets it at its scale. 'vmap' is open: the mean over the fixed batch axis
    keeps no parity component of the change, so the term is dropped."""
    def build(n, rng):
        params, data = {"W0": _g(rng, n, 8), "w": np.zeros(n, np.float32)}, {"x": _g(rng, 4, 8), "y": _g(rng, 4)}

        def fn(p, d, h):
            xi = jax.random.normal(jax.random.PRNGKey(0), (n,))
            out = lambda q, x: (q["w"] * (1.0 + h["sigma"] * xi)) @ jnp.tanh(x @ q["W0"].T).T

            def step(q, t):
                if spell == "vmap":
                    per = jax.vmap(lambda x, y: jax.grad(lambda r: (out(r, x) - y) ** 2)(q)["w"])(d["x"], d["y"])
                    g = jnp.mean(per, 0)
                else:
                    g = jax.grad(lambda r: jnp.mean((out(r, d["x"]) - d["y"]) ** 2))(q)["w"]
                return {**q, "w": q["w"] - h["lr"] * g}, None
            return jnp.mean((out(jax.lax.scan(step, p, jnp.arange(3))[0], d["x"]) - d["y"]) ** 2)
        return fn, (params, data, {"lr": np.float32(1e-1 / n), "sigma": np.float32(1.0)})
    return build


def _const_reshaped(n, rng):
    """A random r (n x 8) the program closes over as a numpy array, beside its copy r.reshape(1, n, 8) (a new array of
    another shape), each scaled by a parameter s: sum (s r)(s r2)_0 = s^2 |r|^2, n (bug: n^1/2, the copy read as
    another random array)."""
    r = _g(rng, n, 8)
    r2 = r.reshape(1, n, 8).copy()
    return (lambda p, d, h: jnp.sum((p["s"] * r) * (p["s"] * r2)[0])), ({"s": np.float32(1.0)}, {}, {})


def _const_positive(kind):
    """A table of one sign the program closes over, made from a random r (n x 8) in numpy before JAX sees it: r ** 2
    ('square'), exp(r) ('exp') or relu(r) ('relu'), scaled by a parameter s and summed: n, its mean adding up (bug:
    n^1/2, a table whose mean is below its spread read as centered)."""
    def build(n, rng):
        r = _g(rng, n, 8)
        t = {"square": r ** 2, "exp": np.exp(r), "relu": np.maximum(r, 0.0)}[kind].astype(np.float32)
        return (lambda p, d, h: jnp.sum(p["s"] * t)), ({"s": np.float32(1.0)}, {}, {})
    return build


def _weight_noise(spell):
    """A zero-started readout with fresh multiplicative noise on its weights, out = (w (1 + sigma xi)) . h ('dot') or
    jnp.sum(w (1 + sigma xi) h, -1) ('sum'), h = tanh(tanh(x W0^T) W1^T), xi fresh at each of 3 sign-SGD steps under
    µP. The readout's change times the fresh xi, against h, is incoherent: no term in either spelling (bug: kept a
    term n^-1/2 short where the draw sat in the learned operand)."""
    def build(n, rng):
        params = {"W0": _g(rng, n, 8), "W1": _g(rng, n, n, scale=n ** -0.5), "w": np.zeros(n, np.float32)}
        data = {"x": _g(rng, 4, 8), "y": _g(rng, 4)}
        hp = {"lr": {"W0": np.float32(1e-2), "W1": np.float32(1e-2 / n), "w": np.float32(1e-2 / n)},
              "sigma": np.float32(0.1)}

        def fn(p, d, h):
            def loss(q, xi):
                z = jnp.tanh(jnp.tanh(d["x"] @ q["W0"].T) @ q["W1"].T)
                wn = q["w"] * (1.0 + h["sigma"] * xi)
                return jnp.mean(((wn @ z.T) if spell == "dot" else jnp.sum(wn * z, -1)) - d["y"]) ** 2

            def step(q, t):
                g = jax.grad(loss)(q, jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(0), t), (n,)))
                return {k: q[k] - h["lr"][k] * jnp.sign(g[k]) for k in q}, None
            return loss(jax.lax.scan(step, p, jnp.arange(3))[0], jax.random.normal(jax.random.PRNGKey(1), (n,)))
        return fn, (params, data, hp)
    return build


def _noise_cumsum(n, rng):
    """Fresh noise added to the last hidden layer as its prefix sums along the width, cumsum(xi) / sqrt(n), at each of
    3 sign-SGD steps under µP with µP's zero readout, the loss after training with noise of another key: the readout's
    change meets it only incoherently, no term (bug: kept twice n^-1/2 short, the draw seen through a slot view of the
    prefix sum)."""
    params = {"W0": _g(rng, n, 8), "W1": _g(rng, n, n, scale=n ** -0.5), "w": np.zeros(n, np.float32)}
    data = {"x": _g(rng, 4, 8), "y": _g(rng, 4)}
    hp = {"lr": {"W0": np.float32(1e-2), "W1": np.float32(1e-2 / n), "w": np.float32(1e-2 / n)},
          "sigma": np.float32(0.1)}

    def fn(p, d, h):
        def loss(q, xi):
            z = jnp.tanh(jnp.tanh(d["x"] @ q["W0"].T) @ q["W1"].T) + h["sigma"] * jnp.cumsum(xi, -1) / np.sqrt(n)
            return jnp.mean((z @ q["w"] - d["y"]) ** 2)

        def step(q, t):
            g = jax.grad(loss)(q, jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(0), t), (4, n)))
            return {k: q[k] - h["lr"][k] * jnp.sign(g[k]) for k in q}, None
        return loss(jax.lax.scan(step, p, jnp.arange(3))[0], jax.random.normal(jax.random.PRNGKey(1), (4, n)))
    return fn, (params, data, hp)


def _const_transposed_rows(n, rng):
    """A random R (n x 8) the program closes over as a numpy array, beside its numpy transpose R.T (8 x n, a new array):
    (R v) . (v R^T) = |R v|^2, n (bug: n^1/2, a transpose with one growing axis read as another random array)."""
    R = _g(rng, n, 8)
    RT = np.ascontiguousarray(R.T)
    return (lambda p, d, h: jnp.sum((R @ p["v"]) * (p["v"] @ RT))), ({"v": _g(rng, 8)}, {}, {})


def _draw_beside_scan(fixed):
    """Over the context S: a draw xi (S,) made in the program as one array ('fixed': xi (S x 4) summed over its fixed
    axis), summed against a datum u (S,), beside an unrelated prefix-sum scan over another datum (a loop whose length
    grows, so the analysis reads parity): S^1/2, xi centered and independent of u (bug: S, a draw with no parity
    component of its own read as even). 'fixed' is open, a fixed-axis sum keeping no parity."""
    def build(S, rng):
        data = {"u": (1.0 + _g(rng, S)).astype(np.float32), "v": _g(rng, S)}

        def fn(p, d, h):
            xi = jax.random.normal(jax.random.PRNGKey(11), (S, 4) if fixed else (S,))
            cs = jax.lax.scan(lambda c, x: (c + x, c), jnp.float32(0.0), d["v"])[1]
            return jnp.sum(d["u"] * (xi.sum(-1) if fixed else xi)) * p["s"] + 1e-3 * jnp.mean(cs) / S
        return fn, ({"s": np.float32(1.0)}, data, {})
    return build


def _draw_input(n, rng):
    """SGD for 3 steps on a readout w of n features fitting the constant 1, each step's input x drawn afresh in the loop
    (a batch the program draws for itself) and read by w, then the loss at a batch drawn once after training: each an
    origin of its own that w's learned change meets only incoherently, x . dw no term at the loss's square."""
    params, hp = {"w": _g(rng, n, scale=1.0 / n)}, {"lr": np.float32(1e-2 / n)}

    def fn(p, d, h):
        def loss(q, x):
            return (x @ q["w"] - 1.0) ** 2

        def step(q, t):
            x = jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(0), t), (n,))
            return {"w": q["w"] - h["lr"] * jax.grad(loss)(q, x)["w"]}, None
        q, _ = jax.lax.scan(step, p, jnp.arange(3))
        return loss(q, jax.random.normal(jax.random.PRNGKey(1), (n,)))
    return fn, (params, {}, hp)


def _draw_steps(fresh):
    """s <- s + u . v, u <- v with v = D x, over a scan of 3 steps: D drawn from one key at every step, the same matrix
    (u . v = |D x|^2 after the first, n^2), or from the step's own key, fold_in(key, t) (D_t x . D_t+1 x, n^1.5)."""
    def build(n, rng):
        def fn(p):
            def body(c, t):
                u, acc = c
                k = jax.random.fold_in(jax.random.PRNGKey(0), t) if fresh else jax.random.PRNGKey(0)
                v = jax.random.normal(k, (n, n)) @ p["x"]
                return (v, acc + u @ v), None
            (_, acc), _ = jax.lax.scan(body, (jnp.zeros(n), 0.0), jnp.arange(3))
            return acc
        return fn, {"x": _g(rng, n)}
    return build


def _static_arg(size):
    """The sum of grad_w sum(w.reshape(H, -1) ** 2) with H a constant size the loss takes as an argument (a Python int
    or a numpy integer): 2 w, a sum of n centered entries."""
    def build(n, rng):
        def f(p):
            # jax.grad taken while the program is traced, as a program takes it
            return jnp.sum(jax.grad(lambda w, H: jnp.sum(w.reshape(H, -1) ** 2))(p["w"], size))
        return f, {"w": _g(rng, n)}
    return build


def _draw_in_loss(sampler):
    """The sum of grad_w sum(w z), z drawn inside the differentiated loss: the sum of the n draws."""
    def build(n, rng):
        return (lambda p: jnp.sum(jax.grad(lambda w: jnp.sum(w * sampler(jax.random.PRNGKey(0), n)))(p["w"]))), \
            {"w": _g(rng, n)}
    return build


def _cos_times_x(n, rng):
    return (lambda p: jnp.sum(jnp.cos(p["x"]) * p["x"])), {"x": _g(rng, n)}


def _pow_float_grad(n, rng):
    return (lambda p: jnp.dot(jax.grad(lambda u: jnp.sum(u ** 3.0))(p["x"]), p["x"])), {"x": _g(rng, n)}


def _floor_large(n, rng):
    return (lambda p: jnp.sum(jnp.floor(p["x"]))), {"x": _g(rng, n, scale=n ** 0.5)}


def _floor_times_small(n, rng):
    return (lambda p: jnp.sum(jnp.floor(p["x"]) * p["x"])), {"x": _g(rng, n, scale=n ** -0.5)}


def _mask_times(scale):
    def build(n, rng):
        return (lambda p: jnp.sum((p["x"] > 0).astype(jnp.float32) * p["x"])), {"x": _g(rng, n, scale=n ** scale)}
    return build


def _prefix_mask(n, rng):
    return (lambda p: jnp.sum(jnp.where(jnp.arange(n) < 4, p["x"] ** 2, 0.0))), {"x": _g(rng, n)}


def _top_half(n, rng):
    return (lambda p: jnp.sum(jax.lax.top_k(p["x"], n // 2)[0])), {"x": _g(rng, n)}


def _top_half_positions(n, rng):
    return (lambda p: jnp.sum(p["x"][jax.lax.top_k(p["x"], n // 2)[1]])), {"x": _g(rng, n)}


def _cummax_fixed(n, rng):
    return (lambda p: jnp.sum(jax.lax.cummax(p["X"], axis=1)[:, -1])), {"X": _g(rng, n, 4)}


def _cumprod_fixed(n, rng):
    return (lambda p: jnp.sum(jnp.cumprod(p["X"], axis=1)[:, 1] * p["X"][:, 0] * p["X"][:, 1])), {"X": _g(rng, n, 4)}


# crashes, regressions and gaps in the comparison and reduction rules
def _exp_stack_slice(n, rng):
    def fn(p):
        def body(h, w):
            h = jnp.tanh(w @ h)
            return h, h
        _, ys = jax.lax.scan(body, p["x"], p["W"])
        return jnp.sum(jnp.exp(ys)[-1])
    return fn, {"W": _g(rng, 3, n, n, scale=n ** -0.5), "x": _g(rng, n)}


def _exp_square_minus_one(n, rng):
    return (lambda p: jnp.sum(jnp.exp(p["W"] * p["W"]) - 1.0)), {"W": _g(rng, n, n, scale=n ** -0.5)}


def _mask_of_masks(n, rng):
    def fn(p):
        m = jnp.where(p["z"] > 0, p["x"] > 0, p["y"] > 0)
        return jnp.sum(jnp.where(m & (p["x"] > 1.0), 1.0, 0.0))
    return fn, {"x": _g(rng, n), "y": _g(rng, n), "z": _g(rng, n)}


def _sort_top_half(n, rng):
    return (lambda p: jnp.sum(jnp.sort(p["x"])[n // 2:])), {"x": _g(rng, n)}


def _row_dot_transpose(n, rng):
    return (lambda p: jnp.sum(jnp.einsum("ij,ij->i", p["W"], p["W"].T))), {"W": _g(rng, n, n, scale=n ** -0.5)}


def _row_sum_outer(n, rng):
    # sum_i [sum_j W_ij (1 v^T)_ij] (W v)_i = sum_i (W v)_i^2: the row sum of W against an outer product is W v
    def f(p):
        rows = jnp.sum(p["W"] * (jnp.ones(n)[:, None] * p["v"][None, :]), axis=1)
        return jnp.sum(rows * (p["W"] @ p["v"]))
    return f, {"W": _g(rng, n, n, scale=n ** -0.5), "v": _g(rng, n)}


def _max_over_one(n, rng):
    return (lambda p: jnp.sum(jnp.max(p["x"][:, None], axis=1))), {"x": _g(rng, n)}


def _running_count(n, rng):
    return (lambda p: jnp.sum(jax.lax.slice(jnp.cumsum((p["x"] > 0).astype(jnp.float32)), (n - 1,), (n,)))), \
        {"x": _g(rng, n)}


def _one_minus_mask(n, rng):
    return (lambda p: jnp.sum(1.0 - jnp.where(p["x"] > 0, 1.0, 0.0))), {"x": _g(rng, n)}


def _sign_of(kind):
    def build(n, rng):
        x, y = (lambda p: p["x"]), (lambda p: p["y"])
        mask = {"not": lambda p: ~(x(p) > 0), "difference": lambda p: x(p) > y(p),
                "epsilon": lambda p: x(p) > 1e-6, "concatenated": lambda p: jnp.concatenate([x(p) > 0, y(p) > 0])}[kind]
        return (lambda p: jnp.sum(jnp.where(mask(p), 1.0, -1.0))), {"x": _g(rng, n), "y": _g(rng, n)}
    return build


def _onehot_where(n, rng):
    return (lambda p: jnp.sum(jnp.where(jnp.arange(n) == 0, 1.0, 0.0) * p["x"] ** 2)), {"x": _g(rng, n)}


def _constant_left(n, rng):
    return (lambda p: jnp.sum(jnp.where(jnp.less(1.0, p["x"]), p["x"], 0.0))), {"x": _g(rng, n)}


def _depth_increment(kind):
    def build(L, rng):
        n = 16

        def fn(p, d, h):
            def body(x, w):
                z = w @ d["x"]
                if kind == "mask":
                    return x + (z > 0).astype(jnp.float32) * z / L ** 0.5, None
                return x + jnp.max(z.reshape(4, 4), axis=1).repeat(4) / L ** 0.5, None
            x, _ = jax.lax.scan(body, jnp.zeros(n), p["W"])
            return jnp.sum(x)
        return fn, ({"W": _g(rng, L, n, n, scale=n ** -0.5)}, {"x": _g(rng, n)}, {})
    return build


def _depth_leaky(L, rng):
    n = 16

    def fn(p, d, h):
        def body(x, w):
            z = w @ d["x"]
            return x + jnp.where(z > 0, z, 0.1 * z) / L ** 0.5, None
        x, _ = jax.lax.scan(body, jnp.zeros(n), p["W"])
        return jnp.sum(x)
    return fn, ({"W": _g(rng, L, n, n, scale=n ** -0.5)}, {"x": _g(rng, n)}, {})


def _max_pool_centered(n, rng):
    return (lambda p: jnp.sum(jax.lax.reduce_window(p["X"], -jnp.inf, jax.lax.max, (1, 2), (1, 2), "VALID"))), \
        {"X": _g(rng, n, 4)}


def _decided_beside(n, rng):
    def fn(p, d, h):
        return jnp.sum(jnp.where((h["s"] > 1.0) & (p["x"] > 0), p["x"], 0.0))
    return fn, ({"x": _g(rng, n)}, {}, {"s": np.float32(n)})


def _rows_negative_index(n, rng):
    return (lambda p: jnp.dot(p["X"][0], p["X"][-1])), {"X": _g(rng, 2, n)}


def _abs_chain_grad(n, rng):
    return (lambda p: jnp.dot(jax.grad(lambda u: jnp.sum(jnp.sqrt(jnp.abs(u))))(p["x"]), p["x"])), {"x": _g(rng, n)}


def _softplus_grad(n, rng):
    return (lambda p: jnp.dot(jax.grad(lambda u: jnp.sum(jax.nn.softplus(u)))(p["x"]), p["x"])), \
        {"x": _g(rng, n, scale=n ** -0.5)}


_HALF = jnp.float32(0.5)


def _sign_negated_constant(n, rng):
    return (lambda p: jnp.sum(jnp.where(p["x"] > 0, _HALF, -_HALF))), {"x": _g(rng, n)}


def _neg_square_le_zero(n, rng):
    return (lambda p: jnp.sum(jnp.where(-(p["y"] ** 2) <= 0, p["x"], 0.0))), {"x": _g(rng, n), "y": _g(rng, n)}


def _select_shared_part(n, rng):
    def fn(p):
        h = jax.nn.relu(p["a"])
        return jnp.sum(jnp.where(p["u"] > 0, h + p["v"], h) * p["u"])
    return fn, {"u": _g(rng, n), "a": _g(rng, n), "v": _g(rng, n)}


def _even_uncentered(kind):
    def build(n, rng):
        f = {"relu2": lambda x: jax.nn.relu(x) ** 2, "abs": lambda x: jnp.abs(1.0 + x)}[kind]
        return (lambda p: jnp.sum(f(p["x"]) * p["x"])), {"x": _g(rng, n)}
    return build


def _select_signed_parts(n, rng):
    def fn(p):
        h = jax.nn.relu(p["a"])
        return jnp.sum(jnp.where(p["u"] > 0, h - p["v"], h + p["v"]) * p["u"])
    return fn, {"u": _g(rng, n), "a": _g(rng, n), "v": 1.0 + _g(rng, n)}


def _select_ones(n, rng):
    return (lambda p: jnp.sum(jnp.where(p["x"] > 0, jnp.exp(-p["x"]), 1.0) * p["x"])), {"x": _g(rng, n,
                                                                                                scale=n ** -0.5)}


def _select_ne_position(n, rng):
    return (lambda p: jnp.sum(jnp.where(jnp.arange(n) != 0, 0.0, p["y"]))), {"y": _g(rng, n)}


def _relu_site(written):
    """A ReLU of z = A x + B y with x and y data (a function of the parameters alone is no site)."""
    def build(n, rng):
        params = {"A": _g(rng, n, n, scale=n ** -0.5), "B": _g(rng, n, n, scale=n ** -1.0)}

        def fn(p, d, h):
            z = p["A"] @ d["x"] + p["B"] @ d["y"]
            return jnp.sum(jnp.where(z > 0, z, 0.0) if written == "where" else jnp.maximum(z, 0.0))
        return fn, (params, {"x": _g(rng, n), "y": _g(rng, n)}, {})
    return build


def _mlp_act(act):
    """The optimizer fuzzer's MLP, f(x W0^T) . wout trained 4 SGD steps on a squared loss at muP (W0's learning rate n,
    wout's n^-1, wout initialized at n^-1), with its activation written several ways: every requirement holds, the
    activation's output one term as a maximum's is, whose initial readout's product with the trained hidden layer is of
    order one through W0's learned change."""
    f = {"max": jax.nn.relu, "leaky": lambda z: jax.nn.leaky_relu(z, 0.01),
         "where": lambda z: jnp.where(z > 0, z, 0.0), "abs-where": lambda z: jnp.where(z > 0, z, -z),
         "leaky-div": lambda z: jnp.where(z >= 0, z, z / 100.0),
         "leaky-sum": lambda z: jnp.where(z > 0, z, z - 0.99 * z),
         "leaky-deep": lambda z: jnp.where(z >= 0, z, 0.5 * (0.5 * (0.2 * (0.1 * z)))),
         "identity": lambda z: z, "max-sentinel": lambda z: jnp.maximum(z, -1e9),
         "neg-sub": lambda z: jnp.where(z > 0, z, 0.0 - z),
         "eq-sentinel": lambda z: jnp.where(z == -1e9, 0.0, z),
         "relu-sum": lambda z: 0.5 * (z + jnp.abs(z)),
         "sigmoid": jax.nn.sigmoid, "sigmoid-tanh": lambda z: (1.0 + jnp.tanh(z / 2.0)) / 2.0,
         "elu": jax.nn.elu, "elu-where": lambda z: jnp.where(z > 0, z, jnp.exp(z) - 1.0),
         "ln": lambda z: (z - jnp.mean(z, -1, keepdims=True)) * jax.lax.rsqrt(jnp.var(z, -1, keepdims=True) + 1e-6),
         "ln-var2": lambda z: (z - jnp.mean(z, -1, keepdims=True)) * jax.lax.rsqrt(
             jnp.mean(z * z, -1, keepdims=True) - jnp.mean(z, -1, keepdims=True) ** 2 + 1e-6)
         }[act[0] if isinstance(act, tuple) else act]
    batch = 8 if not isinstance(act, tuple) else None     # ("leaky", "batch"): a batch of n samples, z an n x n matrix

    def build(n, rng):
        from .cases.mlp import opt_hp, train
        params = {"W0": _g(rng, n, 4), "wout": _g(rng, n, scale=1.0 / n)}
        hp = opt_hp(params, "sgd")
        hp["lr"]["W0"], hp["lr"]["wout"] = np.float32(1e-2 * n), np.float32(1e-2 / n)

        def fn(p, d, h):
            def loss(q):
                return jnp.mean((f(d["x"] @ q["W0"].T) @ q["wout"] - d["y"]) ** 2)
            return loss(train(loss, p, "sgd", h))
        b = batch or n
        return fn, (params, {"x": _g(rng, b, 4), "y": _g(rng, b)}, hp)
    return build


def _min_zero_guard(n, rng):
    """c = min(|x|, 0), zero everywhere, compared with zero: where(c > 0, x / n, x) . y is x . y."""
    def fn(p):
        c = jnp.minimum(jnp.abs(p["x"]), 0.0)
        return jnp.sum(jnp.where(c > 0, p["x"] / n, p["x"]) * p["y"])
    return fn, {"x": _g(rng, n), "y": _g(rng, n)}


def _barrier_grad_mask(n, rng):
    """x . grad_x of sum where(m, h, 0) y for (h, m) = optimization_barrier((tanh x, x > 0)): the barrier's derivative
    binds a float0 zero for the comparison."""
    def fn(p):
        def f(x):
            h, m = jax.lax.optimization_barrier((jnp.tanh(x), x > 0))
            return jnp.sum(jnp.where(m, h, 0.0) * p["y"])
        return jnp.sum(jax.grad(f)(p["x"]) * p["x"])
    return fn, {"x": _g(rng, n), "y": _g(rng, n)}


def _barrier_ones(n, rng):
    """(z, h) = optimization_barrier((1 + c v, W x)), the loss sum u tanh(h) z, Adam with W's learning rate n^-3/2,
    n^-1/2 below muP's: W's learned change falls short at the tanh by 1/2, as without the barrier."""
    from .cases.mlp import opt_hp, train
    params = {"W": _g(rng, n, n, scale=n ** -0.5), "u": _g(rng, n, scale=1.0 / n)}
    hp = opt_hp(params, "adam")
    hp["lr"]["W"], hp["lr"]["u"] = np.float32(1e-2 * n ** -1.5), np.float32(1e-2 / n)
    hp["eps"]["W"], hp["eps"]["u"] = np.float32(1e-8 / n), np.float32(1e-8)
    hp["c"] = np.float32(0.1)

    def fn(p, d, h):
        def loss(q):
            z, hh = jax.lax.optimization_barrier((1.0 + h["c"] * d["v"], q["W"] @ d["x"]))
            return jnp.sum(q["u"] * jnp.tanh(hh) * z)
        return loss(train(loss, p, "adam", h))
    return fn, (params, {"x": _g(rng, n), "v": _g(rng, n)}, hp)


def _clip_sentinel_guard(n, rng):
    """c = jnp.clip(|x|, 0, 1e9), a norm under a sentinel ceiling, compared with zero: where(c > 0, x / c, 0) . y is
    x . y / |x|, of order one."""
    def fn(p):
        c = jnp.clip(jnp.sqrt(jnp.sum(p["x"] ** 2)), 0.0, 1e9)
        return jnp.sum(jnp.where(c > 0, p["x"] / c, 0.0) * p["y"])
    return fn, {"x": _g(rng, n), "y": _g(rng, n)}


def _min_zeros_like_guard(n, rng):
    """c = min(|x|, zeros_like(x)), zero everywhere (the zero a broadcast array), compared with zero: where(c > 0,
    x / n, x) . y is x . y."""
    def fn(p):
        c = jnp.minimum(jnp.abs(p["x"]), jnp.zeros_like(p["x"]))
        return jnp.sum(jnp.where(c > 0, p["x"] / n, p["x"]) * p["y"])
    return fn, {"x": _g(rng, n), "y": _g(rng, n)}


def _sentinel_bound(kind):
    """A bound that is a sentinel, taken in its limit as an infinity of its sign: never reached in sum min(x, B) for a
    closed-over array of 1e9, sum max(x, -1e9) and sum max(x, B) for an array of -1e9, each sum x, n^1/2, and always
    reached in sum max(n x^2, 1e9), n (the bound in every entry)."""
    def build(n, rng):
        def fn(p):
            x = p["x"]
            if kind == "array-ceiling":
                return jnp.sum(jnp.minimum(x, np.full(n, 1e9, np.float32)))
            if kind == "neg-array-floor":
                return jnp.sum(jnp.maximum(x, np.full(n, -1e9, np.float32)))
            if kind == "pos-floor":
                return jnp.sum(jnp.maximum(n * x ** 2, 1e9))
            if kind == "mask-bias":
                return jnp.sum(jnp.maximum(x, jnp.where(jnp.arange(n) < n // 2, 0.0, -1e9)))
            if kind == "neg-ones":
                return jnp.sum(jnp.maximum(x, -1e9 * jnp.ones(n)))
            if kind == "eq":
                return jnp.sum(jnp.where(x == -1e9, 0.0, x))
            if kind == "zero-floor":
                return jnp.sum(jnp.maximum(x - x, -1e9) + x)
            return jnp.sum(jnp.maximum(x, -1e9))
        return fn, {"x": _g(rng, n)}
    return build


def _review19(kind):
    """Programs: a small safeguard written as an array (sum min(x, 1e-8 ones(n)): x where it is
    below, n), a column concatenated beside a matrix (sum [tanh(x y^T), z]: tanh's n beside z's n^1/2, n), a vector
    spread over a matrix and laid out again (where(tril, tanh(x y^T), z_i spread)[None]: n^3/2), and five matrices
    summed, a vector among the two smallest, the three largest subtracted again (the vector's n^1/2 and D/n's 1)."""
    def build(n, rng):
        def fn(p):
            x, y, z = p["x"], p["y"], p["z"]
            T = jnp.tanh(jnp.outer(x, y))
            if kind == "small":
                return jnp.sum(jnp.minimum(x, 1e-8 * jnp.ones(n)))
            if kind == "column":
                return jnp.sum(jnp.concatenate([T, z[:, None]], 1))
            if kind == "spread":
                return jnp.sum(jnp.where(jnp.tril(jnp.ones((1, n, n), bool)), T[None],
                                         jnp.broadcast_to(z[:, None], (n, n))[None]))
            Ts = [jnp.tanh(jnp.outer(x, jnp.roll(y, k))) for k in range(4)]
            S = Ts[0] + Ts[1] + Ts[2] + Ts[3] / n + z[:, None] / n
            return jnp.sum(S - Ts[0] - Ts[1] - Ts[2])
        return fn, {"x": _g(rng, n), "y": _g(rng, n), "z": _g(rng, n)}
    return build


def _log_exp(kind):
    """An exponential of a logarithm of a growing value: a softmax written exp(x - logsumexp(x)) times a centered w,
    summed (each entry 1/n: n^-1/2), and exp(log(n x^2)) summed (n x^2 in each entry: n^2)."""
    def build(n, rng):
        def fn(p):
            if kind == "softmax":
                return jnp.sum(jnp.exp(p["x"] - jax.nn.logsumexp(p["x"])) * p["w"])
            return jnp.sum(jnp.exp(jnp.log(n * p["x"] ** 2)))
        return fn, {"x": _g(rng, n), "w": _g(rng, n)}
    return build


def _review20(kind):
    """Programs found to read wrong: exp(log(1 + x^2) / n) summed (each entry about 1,
    n), the exponential of a select of two logarithms of n-sized values (n^2), the rows' mean over a fixed axis of 4 of
    log(n (1 + x^2)) (each row's geometric mean of order n, n rows: n^2), expm1, cosh and the logistic of a logarithm
    (n^2, n^2, and 1 / n each, n^0), a matrix compared with a safeguard times a constant that is no safeguard
    (1e-3 * 500 = 0.5: tanh(x y^T) > 0.5 on a fraction of the n^2 entries), and RG-LRU's 1 - a^2 of a gate a = exp(-x^2
    / n) near one, whose square root is n^-1/2 in each entry (n^1/2)."""
    def build(n, rng):
        def fn(p):
            x, y, z = p["x"], p["y"], p["z"]
            if kind == "small-log":
                return jnp.sum(jnp.exp(jnp.log(1.0 + x ** 2) / n))
            if kind == "select-logs":
                return jnp.sum(jnp.exp(jnp.where(x > 0, jnp.log(n * (1.0 + y ** 2)), jnp.log(n * (1.0 + z ** 2)))))
            if kind == "mean-logs":
                return jnp.sum(jnp.exp(jnp.mean(jnp.log(n * (1.0 + p["X"] ** 2)), 1)))
            if kind == "expm1-log":
                return jnp.sum(jnp.expm1(jnp.log(n * (1.0 + x ** 2))))
            if kind == "cosh-log":
                return jnp.sum(jnp.cosh(jnp.log(n * (1.0 + x ** 2))))
            if kind == "sigmoid-log":
                return jnp.sum(jax.nn.sigmoid(jnp.log((1.0 + x ** 2) / n)))
            if kind == "middle-product":
                c = jnp.asarray(500.0)
                return jnp.sum((jnp.tanh(jnp.outer(x, y)) > 1e-3 * c).astype(jnp.float32))
            a = jnp.exp(-x ** 2 / n)
            return jnp.sum(jnp.sqrt(1.0 - a ** 2))
        return fn, {"x": _g(rng, n), "y": _g(rng, n), "z": _g(rng, n), "X": _g(rng, n, 4)}
    return build


def _review21(kind):
    """Programs: log n through a prefix sum of logarithms whose coefficient is negative
    (exp(cumsum(log_softmax(X, 0), 1)), the first column leading: n^0) and a negated select (exp(-where(m > 0,
    log(n (1 + x^2)), 0)), half the entries 1: n), a softmax masked with -inf (half its entries 1/n, times w: n^-1/2),
    log n written as a number (exp(log_softmax(x) + np.log(n)): n) and through log2 (n^2), a near-one power whose
    deviation grows (sqrt(1 + n x^2) - 1: n^3/2), the reciprocal of a value near one (1 - 1/exp(-x^2/n): n^0), a decay
    written 0.01 ** (1 / T) over T steps (n^1/2), and one gradient step through an n x n matrix applied again to its
    input (n sum w^2 (2 z)^2, n^0)."""
    def build(n, rng):
        def fn(p):
            x, m, w = p["x"], p["m"], p["w"]
            if kind == "cumsum-negative":
                return jnp.sum(jnp.exp(jnp.cumsum(jax.nn.log_softmax(p["X"], axis=0), axis=1)))
            if kind == "negated-select":
                return jnp.sum(jnp.exp(-jnp.where(m > 0, jnp.log(n * (1.0 + x ** 2)), 0.0)))
            if kind == "masked-inf":
                return jnp.sum(jnp.exp(jnp.where(m > 0, jax.nn.log_softmax(x), -jnp.inf)) * w)
            if kind == "literal-log-n":
                return jnp.sum(jnp.exp(jax.nn.log_softmax(x) + np.log(n)))
            if kind == "log2":
                return jnp.sum(jnp.exp2(jnp.log2(n * (1.0 + x ** 2))))
            if kind == "pseudo-huber":
                return jnp.sum(jnp.sqrt(1.0 + n * x ** 2) - 1.0)
            if kind == "reciprocal-near-one":
                return jnp.sum(1.0 - 1.0 / jnp.exp(-x ** 2 / n))
            if kind == "power-decay":
                gamma = jnp.power(jnp.float32(0.01), 1.0 / n)
                h, _ = jax.lax.scan(lambda h, xt: (gamma * h + xt, None), jnp.float32(0.0), x)
                return h
            W, v = p["W"], p["v"]
            z0 = W @ x
            gz = jax.grad(lambda zz: jnp.sum(v * zz ** 2))(z0)
            return jnp.sum(v * ((W - jnp.outer(gz, x)) @ x) ** 2)
        return fn, {"x": _g(rng, n), "m": _g(rng, n), "w": _g(rng, n), "X": _g(rng, n, 4),
                    "W": _g(rng, n, n, scale=n ** -0.5), "v": _g(rng, n, scale=1.0 / n)}
    return build


# the exponents _review22's programs are built at
R22 = {"x": 0.0, "w": 0.0, "X": 0.0, "a": 0.0, "W0": 0.0, "v": -1.0, "gam": 0.0, "B": 0.0}


def _review22(kind):
    """Programs: a maximum against a floor of 1 and a minimum against a ceiling of -1 under an
    odd function (tanh(max((1 + w^2)/sqrt(n), 1)) and tanh(min(-(1 + w^2)/sqrt(n), -1)): the bound in every entry, n),
    lax.clamp with an infinite ceiling (relu(sqrt(n) x): n^3/2), an epsilon computed from literals (1/sqrt(v + exp(-20))
    of v = (1 + y^2)/n: n^3/2), a fold with no real value ((-8) ** (1/3) times x: read, as x times a constant is),
    a prefix sum of logarithms read after their exponential (exp(L) and cumsum(L) of L = log(n (1 + X^2)): n^2), one
    gradient step on a gain over a batch of 4 (its coherent term, order one), and (1 - a/n) ** n, exp(-a) (n^1/2)."""
    def build(n, rng):
        def fn(p):
            x, w, X = p["x"], p["w"], p["X"]
            if kind == "max-floor":
                return jnp.sum(jnp.tanh(jnp.maximum((1.0 + w ** 2) / np.sqrt(n), 1.0)))
            if kind == "min-ceiling":
                return jnp.sum(jnp.tanh(jnp.minimum(-(1.0 + w ** 2) / np.sqrt(n), -1.0)))
            if kind == "clamp-inf":
                return jnp.sum(jax.lax.clamp(0.0, np.sqrt(n) * x, jnp.inf))
            if kind == "folded-eps":
                return jnp.sum(1.0 / jnp.sqrt((1.0 + w ** 2) / n + jnp.exp(jnp.float32(-20.0))))
            if kind == "fold-complex":
                return jnp.sum(x * jnp.power(jnp.float32(-8.0), jnp.float32(1.0 / 3.0)))
            if kind == "cumsum-logs":
                L = jnp.log(n * (1.0 + X ** 2))
                c = jnp.cumsum(L, axis=1)                      # (before the exponential reads L)
                return jnp.sum(jnp.exp(L)) + jnp.sum(c)
            if kind == "max-negative-floor":
                return jnp.sum(jnp.maximum((1.0 + w ** 2) / np.sqrt(n), -1.0) ** 2)
            if kind == "bound-scalar":
                return jnp.sum(x * jnp.minimum(jnp.mean(x ** 2), 1.0))
            if kind == "power-size":
                return jnp.sum(x * (1.0 - (1.0 - p["a"] / n) ** n))
            W0, v, gam = p["W0"], p["v"], p["gam"]
            z = p["B"] @ W0.T                                  # (4, n): a batch of 4

            def f(gm):
                return jnp.sum(v[None, :] * (gm[None, :] * z) ** 3)
            return f(gam - n * jax.grad(f)(gam))
        return fn, {"x": _g(rng, n), "w": _g(rng, n), "X": _g(rng, n, 4), "a": np.float32(1.0),
                    "W0": _g(rng, n, 4), "v": _g(rng, n, scale=1.0 / n), "gam": np.ones(n, np.float32),
                    "B": _g(rng, 4, 4)}
    return build


def _review23(kind):
    """Programs: a coherent pair among tied components (sum_i w_i u_i^2 for u = y0 + z + n dz +
    1 + y1 + ... + y9, dz the backward copy 2 w z of an SGD step: order one), stacks along a fixed axis multiplied
    entrywise and summed ((a c + b d) a d: centered, n^1/2), a minimum of a positive value against a ceiling below zero
    (-1 in every entry: n), an epsilon written exp(-2 log n) (n^-2, no safeguard: 1/sqrt(v + n^-2) of v ~ n^-3 is n
    per entry, n^2), and a power whose exponent shrinks (x ((1 + a/n) ** (1/n) - 1) = x a / n^2: n^-3/2)."""
    def build(n, rng):
        def fn(p):
            w = p["w"]
            if kind == "tied":
                z = p["z"]
                dz = jax.grad(lambda zz: jnp.sum(w * zz ** 2))(z)
                u = p["y0"] + z + n * dz + 1.0
                for k in range(1, 10):
                    u = u + p[f"y{k}"]
                return jnp.sum(w * u ** 2)
            if kind == "stacked":
                a, b, c, d = p["y0"], p["y1"], p["y2"], p["y3"]
                return jnp.sum(jnp.sum(jnp.stack([a, b], 1) * jnp.stack([c, d], 1), 1) * a * d)
            if kind == "negceil":
                return jnp.sum(jnp.minimum(np.sqrt(n) * (1.0 + p["z"] ** 2), -1.0))
            if kind == "int-pow-sentinel":
                return jnp.sum(jnp.minimum(np.sqrt(n) * p["z"], jnp.float32(2.0) ** 100))
            if kind == "sentinel-sum":
                return jnp.sum(jnp.maximum(np.sqrt(n) * p["z"], jnp.float32(-jnp.inf) + 1.0))
            if kind == "log-eps":
                return jnp.sum(1.0 / jnp.sqrt((1.0 + p["z"] ** 2) / float(n) ** 3
                                              + jnp.exp(-2.0 * jnp.log(jnp.float32(n)))))
            return jnp.sum(p["z"] * ((1.0 + p["a"] / n) ** (1.0 / n) - 1.0))
        return fn, {"z": _g(rng, n), "w": _g(rng, n, scale=1.0 / n), "a": np.float32(1.0),
                    **{f"y{k}": _g(rng, n) for k in range(10)}}
    return build


R23 = {"z": 0.0, "w": -1.0, "a": 0.0, **{f"y{k}": 0.0 for k in range(10)}}


def _review24(kind):
    """Programs: bounds that lead by scale or by sign (a positive value under a ceiling below
    zero that no flag says is positive, a small safeguard floor over an unflagged positive value, a floor of order one
    over a small centered value, a cap over a large positive value), folds of a square, powers near one whose deviation
    grows or whose exponent is the size, and parity components tied at the cap (13 of one size)."""
    def build(n, rng):
        def fn(p):
            z, y = p["z"], [p[f"y{k}"] for k in range(13)]
            r = float(np.sqrt(n))
            if kind == "negceil-clip":
                return jnp.sum(jnp.clip(r * (1.0 + z ** 2), -2.0, -1.0))
            if kind == "negceil-relu":
                return jnp.sum(jnp.minimum(jax.nn.relu(r * (1.0 + z)), -1.0))
            if kind == "eps-floor":
                return jnp.sum(jnp.maximum((1.0 + z ** 2) / n * jnp.sign(1.0 + y[0] ** 2), 1e-8))
            if kind == "floor-centered":
                return jnp.sum(jnp.maximum(z / r, 1.0))
            if kind == "cap-large":
                return jnp.sum(z * jnp.minimum(r * (1.0 + z + z ** 2), 1.0))
            if kind == "eps-square":
                return jnp.sum(1.0 / jnp.sqrt((1.0 + z ** 2) / n + jnp.square(jnp.float32(1e-4))))
            if kind == "grow-dev":
                return jnp.sum(y[0] * ((1.0 + r * z ** 2) ** (1.0 / n) - 1.0))
            if kind == "pow-size":
                return jnp.sum(z * (1.0 - z / n) ** float(n))
            if kind == "int-pow-size":
                return jnp.sum(z * (1.0 - z / n) ** n)
            if kind == "tied-13":
                dz = jax.grad(lambda zz: jnp.sum(p["w"] * zz ** 2))(z)
                u = y[0] + z + n * dz + 1.0
                for k in range(1, 11):
                    u = u + y[k]
                return jnp.sum(p["w"] * u ** 2)
            u = 1.0 + z + sum(y[:11])                     # "crowded": 12 components and a mean, sum u^2 z y0
            return jnp.sum(u ** 2 * (z * y[0] if kind == "crowded" else y[9] * y[10]))
        return fn, {"z": _g(rng, n), "w": _g(rng, n, scale=1.0 / n), **{f"y{k}": _g(rng, n) for k in range(13)}}
    return build


R24 = {"z": 0.0, "w": -1.0, **{f"y{k}": 0.0 for k in range(13)}}


def _review26(kind):
    """Programs: a cap over a ReLU's output, which is the bound only where the ReLU passes it
    (sum (1 - clip(sqrt(n) z, 0, 1)) of entries that are 1 where z < 0: n, and sum z min(relu(sqrt(n) z), 1) = sum
    relu(z)-like: n, hard_swish(sqrt(n) z) = relu(sqrt(n) z) in the limit: n^3/2), and powers of a value near one by
    a count that grows, exp(t d) of order one with its mean ((1 - z/n^2)^n = 1 - z/n: y0 times it centered, n^1/2)."""
    def build(n, rng):
        def fn(p):
            z, y0 = p["z"], p["y0"]
            r = float(np.sqrt(n))
            if kind == "one-minus-clip":
                return jnp.sum(1.0 - jnp.clip(r * z, 0.0, 1.0))
            if kind == "relu-cap-pair":
                return jnp.sum(z * jnp.minimum(jax.nn.relu(r * z), 1.0))
            if kind == "hard-swish":
                return jnp.sum(jax.nn.hard_swish(r * z))
            return jnp.sum(y0 * (1.0 - z / n ** 2) ** n)  # "compound-varying"
        return fn, {"z": _g(rng, n), "y0": _g(rng, n)}
    return build


R26 = {"z": 0.0, "y0": 0.0}


def _compound_site(n, rng):
    """sum y (1 - z x / n)^n = sum y exp(-z x), x and y data: a compounding, a fresh term with no site of its own."""
    return (lambda p, d, h: jnp.sum(d["y"] * (1.0 - p["z"] * d["x"] / n) ** n)), (
        {"z": _g(rng, n)}, {"x": _g(rng, n), "y": _g(rng, n)}, {})


def _negfloor_hp(n, rng):
    """sum (c + max(x / sqrt(n), -c)), c a hyperparameter of 1: -c is below every entry, so the maximum is x / sqrt(n)
    and the sum n c, n (bug: an exact zero, -c taken positive, a floor the small value reaches, cancelled against c)."""
    return (lambda p, d, h: jnp.sum(h["c"] + jnp.maximum(p["x"] / np.sqrt(n), -h["c"]))), ({"x": _g(rng, n)}, {},
                                                                                           {"c": np.float32(1.0)})


def _clamp_hp(n, rng):
    """sum lax.clamp(-c, sqrt(n) x, c), c a hyperparameter of 1: the symmetric clip, +-c in almost every entry, odd in x
    and centered, n^1/2."""
    return (lambda p, d, h: jnp.sum(jax.lax.clamp(-h["c"], np.sqrt(n) * p["x"], h["c"]))), ({"x": _g(rng, n)}, {},
                                                                                           {"c": np.float32(1.0)})


def _literal_bound_first(n, rng):
    """sum x * min(-1, c / n), c a hyperparameter of 1, the literal written first as jnp.clip writes a bound: -1 times a
    sum of n centered entries, n^1/2."""
    return (lambda p, d, h: jnp.sum(p["x"]) * jnp.minimum(-1.0, h["c"] / n)), ({"x": _g(rng, n)}, {},
                                                                                 {"c": np.float32(1.0)})


def _traced_power(n, rng):
    """sum |x|^p with x of n^-1/2 and p a hyperparameter of value 1: n^1/2."""
    return (lambda p, d, h: jnp.sum(jnp.abs(p["x"]) ** h["p"])), ({"x": _g(rng, n, scale=n ** -0.5)}, {},
                                                                    {"p": np.float32(1.0)})


def _coherent(kind):
    """One gradient step's coherent term: sum_i w_i phi(z_i + n g_i), g = the gradient of sum_i w_i phi(z_i) at z = W0
    x, w of n^-1: the step holds n sum_i w_i^2 phi'(z_i)^2, a mean of order one, for an even phi whose slope has no
    mean (z^2, |z|, cos z, sqrt(z^2)) as for any other."""
    phi = {"square": lambda z: z ** 2, "abs": jnp.abs, "cos": jnp.cos, "sqrt-square": lambda z: jnp.sqrt(z * z)}

    def build(n, rng):
        x = _g(rng, 4)

        def fn(p):
            f = phi[kind]
            z = x @ p["W0"].T
            g = jax.grad(lambda zz: jnp.sum(p["w"] * f(zz)))(z)
            return jnp.sum(p["w"] * f(z + n * g))
        return fn, {"W0": _g(rng, n, 4), "w": _g(rng, n, scale=1.0 / n)}
    return build


def _parity_mean(kind):
    """A centered value that carries no parity components beside an even one, and a mean that a covariance finds
    through an odd function: a draw of jax.random or a sum over a fixed axis times |w| is centered (n^1/2 summed), and
    tanh of (W x)(W (x + y / 2)), two Z-hats of one matrix, or of w times its own sum over a fixed axis, has a mean
    (n summed)."""
    def build(n, rng):
        key = jax.random.PRNGKey(int(rng.integers(1 << 30)))

        def fn(p):
            if kind == "draw":
                return jnp.sum(jax.random.normal(key, (n,)) * jnp.abs(p["w"]))
            if kind == "fixed-sum":
                return jnp.sum(jnp.sum(p["V"], 1) * jnp.abs(p["w"]))
            if kind == "two-zhats":
                return jnp.sum(jnp.tanh((p["W"] @ p["x"]) * (p["W"] @ (p["x"] + 0.5 * p["y"]))))
            return jnp.sum(jnp.tanh(p["w"] * jnp.sum(jnp.outer(p["w"], jnp.ones(4)), 1)))
        return fn, {"w": _g(rng, n), "V": _g(rng, n, 4), "W": _g(rng, n, n, scale=n ** -0.5), "x": _g(rng, n),
                    "y": _g(rng, n)}
    return build


def _glu_mlp(n, rng):
    """The form checker's MLP with jax.nn.glu, one call, trained by SGD at muP: its gate's learned change, made of the
    readout and the other half, pairs with them in every unit (the coherent term), so every requirement meets, as for
    a sigmoid(b) written out."""
    from .cases.mlp import opt_hp, train
    params = {"W0": _g(rng, n, 4), "wout": _g(rng, n // 2, scale=2.0 / n)}
    hp = opt_hp(params, "sgd")
    hp["lr"]["W0"], hp["lr"]["wout"] = np.float32(1e-2 * n), np.float32(1e-2 / n)

    def fn(p, d, h):
        def loss(q):
            return jnp.mean((jax.nn.glu(d["x"] @ q["W0"].T, -1) @ q["wout"] - d["y"]) ** 2)
        return loss(train(loss, p, "sgd", h))
    return fn, (params, {"x": _g(rng, 8, 4), "y": _g(rng, 8)}, hp)


def _vector_plus_matrix(kind):
    """A vector added to a matrix along one of its axes: sum tanh(x y^T) + z_i / sqrt(n), n (the tanh's n^2 centered
    entries and n copies of z's centered sum), and (tanh(x y^T) + y_j) y summed, n^2 (every row holds |y|^2)."""
    def build(n, rng):
        def fn(p):
            m = jnp.tanh(jnp.outer(p["x"], p["y"]))
            if kind == "sum":
                return jnp.sum(m + p["z"][:, None] / n ** 0.5)
            if kind == "select":
                return jnp.sum(jnp.where(jnp.tril(jnp.ones((n, n), bool)), m,
                                         jnp.broadcast_to(p["z"][:, None], (n, n))))
            if kind == "concat":
                return jnp.sum(jnp.concatenate([m, jnp.broadcast_to(p["z"][:, None], (n, n))], 1))
            return jnp.sum((m + p["y"][None, :]) @ p["y"])
        return fn, {"x": _g(rng, n), "y": _g(rng, n), "z": _g(rng, n)}
    return build


def _barrier_stack(n, rng):
    """(u, hs) = optimization_barrier((u, hs)) with hs a fixed-length scan's per-step tanh(W x_t), the loss
    (sum tanh(hs) u - y)^2, SGD with u initialized n^-1/2 below muP: the readout's initial term falls short by 1, as
    without the barrier."""
    from .cases.mlp import opt_hp, train
    params = {"W": _g(rng, n, n, scale=n ** -0.5), "u": _g(rng, n, scale=n ** -1.5)}
    hp = opt_hp(params, "sgd")
    hp["lr"]["W"], hp["lr"]["u"] = np.float32(1e-2), np.float32(1e-2 / n)

    def fn(p, d, h):
        def loss(q):
            _, hs = jax.lax.scan(lambda c, x: (c, jnp.tanh(q["W"] @ x)), 0.0, d["xs"])
            u, hs = jax.lax.optimization_barrier((q["u"], hs))
            return (jnp.sum(jnp.tanh(hs) @ u) - d["y"]) ** 2
        return loss(train(loss, p, "sgd", h))
    return fn, (params, {"xs": _g(rng, 3, n), "y": np.float32(0.5)}, hp)


def _barrier_stack_one(n, rng):
    """_barrier_stack with the barrier on the stack alone, hs = optimization_barrier(hs): the readout's terms as without
    the barrier, its initial term short by 1/2 at the product with the stack."""
    fn0, args = _barrier_stack(n, rng)
    from .cases.mlp import train

    def fn(p, d, h):
        def loss(q):
            _, hs = jax.lax.scan(lambda c, x: (c, jnp.tanh(q["W"] @ x)), 0.0, d["xs"])
            hs = jax.lax.optimization_barrier(hs)
            return (jnp.sum(jnp.tanh(hs) @ q["u"]) - d["y"]) ** 2
        return loss(train(loss, p, "sgd", h))
    return fn, args


def _norm_of_params(f):
    """f(|A|^2 + |B|^2) times the data, A's entries of order one and B's n^-1/2 below, so that B's sum is n^-1 below
    A's: a function of the parameters alone is part of the reparametrized parameter and compares nothing, whether f
    is a power (sqrt) or the logarithm, which has no scale of its own."""
    def build(n, rng):
        params = {"A": _g(rng, n), "B": _g(rng, n, scale=n ** -0.5)}

        def fn(p, d, h):
            s = {"sqrt": jnp.sqrt, "log": jnp.log}[f](jnp.sum(p["A"] ** 2) + jnp.sum(p["B"] ** 2))
            return jnp.sum(s * d["x"])
        return fn, (params, {"x": _g(rng, n)}, {})
    return build


def _fn_of_outer(f):
    """f of an outer product of two vectors over n, x_i y_j / n: each entry small, so exp's is 1 + x_i y_j / n and the
    sum over the n^2 entries is n^2 (exp(0) = 1, as exp of a vector's small entries is 1 plus them), and tanh's is the
    entry itself, centered, n^-1 each, its square summed n^0."""
    def build(n, rng):
        def fn(p):
            v = {"exp": jnp.exp, "tanh": jnp.tanh}[f](jnp.outer(p["x"], p["y"]) / n)
            return jnp.sum(v) if f == "exp" else jnp.sum(v * v)
        return fn, {"x": _g(rng, n), "y": _g(rng, n)}
    return build


def _abs_outer_uncentered(n, rng):
    """sum |1 + M| M over the entries of M = x y^T / sqrt(n), each n^-1/2: |1 + M| has a mean slope, E[sign(1 + M)] = 1,
    so the sum keeps M^2's coherent part, n (as abs-uncentered for a vector)."""
    def fn(p):
        m = jnp.outer(p["x"], p["y"]) / n ** 0.5
        return jnp.sum(jnp.abs(1.0 + m) * m)
    return fn, {"x": _g(rng, n), "y": _g(rng, n)}


def _entrywise_through(op):
    """sum op(W * W) for an initial matrix W of n^-1/2 entries and op one that keeps the values (a negation, a
    stop_gradient): n^2 entries of mean 1/n, n."""
    def build(n, rng):
        return (lambda p: jnp.sum(op(p["W"] * p["W"]))), {"W": _g(rng, n, n, scale=n ** -0.5)}
    return build


def _step_through(op):
    """sum op(x > 0) x, the comparison through an op that keeps its values (device_put, an optimization barrier):
    sum relu(x), n."""
    def build(n, rng):
        return (lambda p: jnp.sum(op(p["x"] > 0) * p["x"])), {"x": _g(rng, n)}
    return build


def _outer_times(f):
    """f(M) times M, summed over the n^2 entries of M = x y^T / sqrt(n): f(0) M is centered, while f'(0) M^2 has a mean
    of n^-1 in every entry, so the sum is n (phi(0) beside the rest of f(M), each part with its own mean)."""
    def build(n, rng):
        def fn(p):
            m = jnp.outer(p["x"], p["y"]) / n ** 0.5
            return jnp.sum({"exp": jnp.exp, "logistic": jax.nn.sigmoid}[f](m) * m)
        return fn, {"x": _g(rng, n), "y": _g(rng, n)}
    return build


def _outer_grouped(kind):
    """A function of M = x y^T / sqrt(n) whose constant part a sum or a product with a vector would merge with its
    varying part: (exp(M) + 1) M summed, n (M^2's mean); softmax(M) over the columns times M, summed, of order one
    (sum M^2 / n); exp(M) times y_j and x_i, summed, n^3/2 (|x|^2 |y|^2 / sqrt(n))."""
    def build(n, rng):
        def fn(p):
            m = jnp.outer(p["x"], p["y"]) / n ** 0.5
            if kind == "plus-one":
                return jnp.sum((jnp.exp(m) + 1.0) * m)
            if kind == "softmax":
                return jnp.sum(jax.nn.softmax(m, axis=1) * m)
            return jnp.sum(jnp.exp(m) * p["y"][None, :] * p["x"][:, None])
        return fn, {"x": _g(rng, n), "y": _g(rng, n)}
    return build


def _outer_exp_grad(n, rng):
    """x . grad_x sum exp(x y^T / sqrt(n)), autodiff's backward through exp of a matrix: sum exp(M) M, n."""
    def fn(p):
        g = jax.grad(lambda x: jnp.sum(jnp.exp(jnp.outer(x, p["y"]) / n ** 0.5)))(p["x"])
        return jnp.sum(p["x"] * g)
    return fn, {"x": _g(rng, n), "y": _g(rng, n)}


def _guard_of(kind):
    """A select guarded by c > 0 for c a jitted clip or ReLU of a value that cannot be negative (jnp.clip and
    jax.nn.relu are calls of a maximum with zero): a guard against an exact zero, taken where c is none."""
    def build(n, rng):
        def fn(p):
            x, y = p["x"], p["y"]
            if kind == "clip":
                c = jnp.clip(jnp.sqrt(jnp.sum(x ** 2)), 0.0)
                return jnp.sum(jnp.where(c > 0, x / c, x) * y)
            r = jax.nn.relu(jnp.abs(x))
            return jnp.sum(jnp.where(r > 0, x / n, x) * y)
        return fn, {"x": _g(rng, n), "y": _g(rng, n)}
    return build


def _same_of_two(kind):
    """device_put or an optimization barrier of two values at once, each output its own operand's: two
    comparisons used as numbers, sum (x > 0) x + (y > 0) y, n, or two vectors contracted, x . y, n^1/2."""
    def build(n, rng):
        def fn(p):
            x, y = p["x"], p["y"]
            if kind == "barrier-steps":
                m1, m2 = jax.lax.optimization_barrier((x > 0, y > 0))
                return jnp.sum(m1 * x + m2 * y)
            a, b = jax.device_put((x, y))
            return a @ b
        return fn, {"x": _g(rng, n), "y": _g(rng, n)}
    return build


def _bf16_roundtrip(n, rng):
    """x through bfloat16 and back, times x, summed: n (bfloat16 is a float, which NumPy does not count as one)."""
    def fn(p):
        return jnp.sum(p["x"].astype(jnp.bfloat16).astype(jnp.float32) * p["x"])
    return fn, {"x": _g(rng, n)}


def _log_gain(n, rng):
    """A gain log |W|^2 of the parameters alone, tanh(log |W|^2 (V x)) read out by u, four SGD steps, W's learning
    rate n^-3 where muP's is order one: the gain's learned change, n^-3 below its initial value, falls short by 3
    and more at the tanh (the logarithm expands as log x_M + x_r / x_M, as a power of degree 0 does)."""
    from .cases.mlp import opt_hp, train
    params = {"W": _g(rng, n), "V": _g(rng, n, n, scale=n ** -0.5), "u": _g(rng, n, scale=1.0 / n)}
    hp = opt_hp(params, "sgd")
    for k, e in (("W", -3.0), ("V", 0.0), ("u", -1.0)):      # muP's learning rates but W's, n^3 below its
        hp["lr"][k] = np.float32(1e-2 * n ** e)

    def fn(p, d, h):
        def loss(q):
            return jnp.sum(q["u"] * jnp.tanh(jnp.log(jnp.sum(q["W"] ** 2)) * (q["V"] @ d["x"])))
        return loss(train(loss, p, "sgd", h))
    return fn, (params, {"x": _g(rng, n)}, hp)


def _select_carry_decay(S, rng):
    """h <- where(k_t > 0, (1 - r) h + r x_t, h) over S positions, r = S^-1/2 a hyperparameter."""
    n = 8

    def fn(p, d, h):
        def body(hc, t):
            xt, k = t
            return jnp.where(k > 0, (1.0 - h["r"]) * hc + h["r"] * xt, hc), None
        out, _ = jax.lax.scan(body, jnp.zeros(n), (d["x"], d["k"]))
        return jnp.sum(out * p["w"])
    return fn, ({"w": _g(rng, n)}, {"x": 1.0 + _g(rng, S, n), "k": _g(rng, S, n)}, {"r": np.float32(S ** -0.5)})


def _select_carry(L, rng):
    n = 16

    def fn(p, d, h):
        def body(x, w):
            return jnp.where(w @ d["x"] > 0, x + 1.0 / L, x), None
        x, _ = jax.lax.scan(body, jnp.zeros(n), p["W"])
        return jnp.sum(x)
    return fn, ({"W": _g(rng, L, n, n, scale=n ** -0.5)}, {"x": _g(rng, n)}, {})


def _block_beside(n, rng):
    return (lambda p: jnp.sum(jnp.concatenate([p["x"], jnp.ones(16)]) ** 2)), {"x": _g(rng, n)}


def _clamp_floor(n, rng):
    return (lambda p: jnp.sum(jax.lax.clamp(-1.0, p["x"], 1.0)) + jnp.sum(jnp.floor(3 * p["x"]))), {"x": _g(rng, n)}


def _relu_mean(n, rng):
    return (lambda p: jnp.sum(jax.nn.relu(p["W"] @ p["x"]))), {"W": _g(rng, n, n, scale=n ** -0.5), "x": _g(rng, n)}


def _scan_iid(L, rng):
    def fn(p):
        def body(acc, W):
            return acc + p["x"] @ W @ p["x"], None
        acc, _ = jax.lax.scan(body, jnp.float32(0.0), p["W"])
        return acc
    return fn, {"W": _g(rng, L, 16, 16, scale=0.25), "x": _g(rng, 16)}


def _scan_shared(L, rng):
    def fn(p):
        def body(acc, _):
            return acc + p["x"] @ p["W"] @ p["x"], None
        acc, _ = jax.lax.scan(body, jnp.float32(0.0), jnp.zeros((L,)))
        return acc
    return fn, {"W": _g(rng, 16, 16, scale=0.25), "x": _g(rng, 16)}


def _resid_backward(L, rng):
    """d loss / d W1 through a pre-norm residual GELU stack, branches at L^-1/2 (Depth-muP): the
    backward pass's per-layer terms are independent across layers, so nothing grows with L."""
    D = 16

    def ln(x):
        return x / jnp.sqrt(jnp.mean(x ** 2, -1, keepdims=True) + 1e-6)

    def loss(p):
        def block(x, w):
            W1, W2 = w
            return x + jax.nn.gelu(ln(x) @ W1.T) @ W2.T, None
        x, _ = jax.lax.scan(block, p["emb"], (p["W1"], p["W2"]))
        return jnp.mean(jnp.tanh(ln(x) @ p["w"]))

    def fn(p):
        return jnp.vdot(jax.grad(loss)(p)["W1"], p["W1"])
    return fn, {"emb": _g(rng, 4, D), "W1": _g(rng, L, 4 * D, D, scale=D ** -0.5),
                "W2": _g(rng, L, D, 4 * D, scale=(4 * D * L) ** -0.5), "w": _g(rng, D, scale=D ** -0.5)}


def _ema(a):
    """m <- m + r (g - m) for T steps, r = T^-a: memory min(T, 1/r), so m ~ min(1, r T) g."""
    def build(T, rng):
        def fn(p, d, h):
            def body(m, _):
                return m + h["r"] * (p["g"] - m), None
            m, _ = jax.lax.scan(body, jnp.zeros(16), jnp.zeros((T,)))
            return jnp.sum(m * p["g"])
        return fn, ({"g": _g(rng, 16)}, {}, {"r": np.float32(T ** -a)})
    return build


def _key_carry(kind):
    """m <- m + g for T steps while the loop carries a random key and splits it each step, its draw cancelled by a
    literal zero ('split'), the split inside a lax.cond ('cond') or inside an inner scan over two micro-batches, as
    gradient accumulation with dropout splits it ('inner'): T; or m <- m + g z with z a fresh centered draw from the
    step's own key, fold_in(key, t) ('draws'), or from the key split off the carried one ('split-draws'): a sum of T
    fresh centered draws, T^1/2, and the same with the step's data x_t in place of g ('data'): T^1/2; or with z drawn
    from the carried key itself, never split ('same'), or from fold_in(key, 7) ('fold7'): one draw at every step, T."""
    def micro(k, _):
        k, sub = jax.random.split(k)
        return k, 0.0 * jax.random.normal(sub, (16,))

    def build(T, rng):
        def fn(p, d, h):
            def body(carry, t):
                m, key = carry
                if kind == "split":
                    key, sub = jax.random.split(key)
                    return (m + p["g"] * (1.0 + 0.0 * jax.random.normal(sub, (16,))), key), None
                if kind == "cond":
                    key, sub = jax.lax.cond(t % 2 == 0, lambda k: tuple(jax.random.split(k)), lambda k: (k, k), key)
                    return (m + p["g"] * (1.0 + 0.0 * jax.random.normal(sub, (16,))), key), None
                if kind == "inner":
                    key, z = jax.lax.scan(micro, key, None, length=2)
                    return (m + p["g"] * (1.0 + z.sum(0)), key), None
                if kind == "split-draws":
                    key, sub = jax.random.split(key)
                    return (m + p["g"] * jax.random.normal(sub, (16,)), key), None
                if kind in ("same", "fold7"):
                    k = key if kind == "same" else jax.random.fold_in(key, 7)
                    return (m + p["g"] * jax.random.normal(k, (16,)), key), None
                x = d["x"][t] if kind == "data" else p["g"]
                return (m + x * jax.random.normal(jax.random.fold_in(key, t), (16,)), key), None
            (m, _), _ = jax.lax.scan(body, (jnp.zeros(16), jax.random.PRNGKey(0)), jnp.arange(T))
            return jnp.sum(m * p["g"])
        return fn, ({"g": _g(rng, 16)}, {"x": _g(rng, T, 16)} if kind == "data" else {}, {})
    return build


def _momentum_draws(a):
    """w <- w + m after m <- (1 - r) m + r z, z a fresh centered draw from the step's own key and r = T^-a, as SGD's
    momentum carries the noise DP-SGD adds to each step's gradient: w sums every step's draw at a coefficient of order
    one whatever the memory, T^1/2, while m alone holds T^-a/2 of them."""
    def build(T, rng):
        def fn(p, d, h):
            def body(carry, t):
                w, m = carry
                m = (1.0 - h["r"]) * m + h["r"] * jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(0), t), (16,))
                return (w + m, m), None
            (w, _), _ = jax.lax.scan(body, (jnp.zeros(16), jnp.zeros(16)), jnp.arange(T))
            return jnp.sum(w * p["g"])
        return fn, ({"g": _g(rng, 16)}, {}, {"r": np.float32(T ** -a)})
    return build


def _ema_one_minus(a):
    """m <- (1 - r) m + r g, the same moment written with its factor (1 - r): the same memory."""
    def build(T, rng):
        def fn(p, d, h):
            def body(m, _):
                return (1.0 - h["r"]) * m + h["r"] * p["g"], None
            m, _ = jax.lax.scan(body, jnp.zeros(16), jnp.zeros((T,)))
            return jnp.sum(m * p["g"])
        return fn, ({"g": _g(rng, 16)}, {}, {"r": np.float32(T ** -a)})
    return build


def _exp_small_mean(S, rng):
    """sum over S positions of exp(-x / S): exp(u) = 1 + u + ..., a mean of order 1 at each, so S."""
    x = np.random.default_rng(1).standard_normal((4, S, 16)).astype(np.float32)
    return (lambda p, d, h: jnp.sum(jnp.exp(-h["m"] * d["x"]) * p["w"])), \
        ({"w": np.ones((16,), np.float32)}, {"x": x}, {"m": np.float32(1.0 / S)})


def _decay_rate_grad(S, rng):
    """The gradient of an SSM's decay rate a, its factors exp(-dt a) computed for every position
    before the recurrence (dt ~ 1/S): each position adds dt h g, of order 1/S, coherently: Theta(1)."""
    n, d_in, B = 16, 4, 4
    x = np.random.default_rng(1).standard_normal((B, S, d_in)).astype(np.float32)

    def fn(p, d, h):
        def loss(a):
            dt = h["m"] * jax.nn.softplus(d["x"] @ p["W"].T)
            decay, drive = jnp.exp(-dt * a), dt * (d["x"] @ p["Bm"].T)
            hS, _ = jax.lax.scan(lambda c, i: (i[0] * c + i[1], None), jnp.zeros((B, n)),
                                 (jnp.swapaxes(decay, 0, 1), jnp.swapaxes(drive, 0, 1)))
            return jnp.sum(jnp.tanh(hS) * p["w"])
        return jnp.sum(jax.grad(loss)(p["a"]))
    return fn, ({"W": _g(rng, n, d_in), "Bm": _g(rng, n, d_in), "a": np.ones((n,), np.float32), "w": _g(rng, n)},
                {"x": x}, {"m": np.float32(1.0 / S)})


def _positions(folded):
    """sum over S positions of t w, t = 0..S-1 (jnp.arange, an iota, or np.arange, a constant folded
    at trace time): the positions are of order S and add coherently, so S^2."""
    def build(S, rng):
        def fn(p, d, h):
            t = np.arange(S, dtype=np.float32) if folded else jnp.arange(S).astype(jnp.float32)
            return jnp.sum(t * p["w"][0])
        return fn, ({"w": np.ones((1,), np.float32)}, {}, {})
    return build


def _int_max_size(S, rng):
    """sum of x^2 times sqrt(max(S, 8)) * 0.2, the maximum taken of integers the program reads off a shape (optax's
    Muon scales its update by sqrt(max(fan_in, fan_out)) * consistent_rms): S S^1/2 (bug: S, the integer maximum of
    two sizes read as integer bookkeeping of order one)."""
    def fn(p, d, h):
        return jnp.sum(p["x"] ** 2) * (jnp.sqrt(jnp.maximum(p["x"].shape[0], 8)) * 0.2)
    return fn, ({"x": _g(rng, S)}, {}, {})


def _hat_basis(n, rng):
    """A linear B-spline basis on a grid that grows with n, relu(1 - |x n - g|) at knots g = 0, ..., n - 1, summed over
    the knots and 16 points x in [0, 1): the hats at each x sum to one, 16 (open: the difference x n - g read at n at
    every knot, the basis as dense)."""
    def fn(p):
        g = jnp.arange(n, dtype=jnp.float32)
        return jnp.sum(jax.nn.relu(1.0 - jnp.abs(p["x"][:, None] * n - g[None, :])))
    return fn, {"x": rng.uniform(0.0, 1.0, 16).astype(np.float32)}


def _latch_track(S, rng):
    """Yogi on g = w/2 - (x + k) over S steps (its rate, 1 - b2 and a weight decay at S^-1, 1 - b1 at S^-1/2) beside two
    carries that track each other, d1 <- d1 + (d2 - d1)/S + v/S and d2 <- d2 + (d1 - d2)/S, fed by Yogi's second moment
    v: sum (d1 + d2) u is Theta(1), measured S^-0.01 (bug: S^1, v read at S^1 for a few passes before it settles at
    S^0 left the pair, which holds any level, at that peak)."""
    N = 8

    def fn(p, d, h):
        def body(c, xk):
            w, m, v, d1, d2 = c
            g = 0.5 * w - (xk[0] + xk[1])
            m = m + h["r1"] * (g - m)
            v = v - h["r2"] * jnp.sign(v - g * g) * g * g
            w = w - h["lr"] * m / (jnp.sqrt(v) + 1e-8) - h["wd"] * w
            return (w, m, v, d1 + h["a"] * (d2 - d1) + h["a"] * v, d2 + h["a"] * (d1 - d2)), None
        z = jnp.zeros(N)
        (_, _, _, d1, d2), _ = jax.lax.scan(body, (p["w"], z, z, p["d1"], p["d2"]), (d["x"], d["k"]))
        return jnp.sum((d1 + d2) * p["u"])
    params = {k: _g(rng, N) for k in ("w", "u", "d1", "d2")}
    data = {"x": 1.0 + _g(rng, S, N), "k": _g(rng, S, N)}
    hp = {"lr": 1.0 / S, "r1": S ** -0.5, "r2": 1.0 / S, "wd": 1.0 / S, "a": 1.0 / S}
    return fn, (params, data, {k: np.float32(x) for k, x in hp.items()})


def _every_step(tanh):
    """d/dx of sum_t w . h_t (or tanh(h_t)) for h_t = exp(-a/S) h_(t-1) + x (or x/S), every step's state read: S
    positions, each remembering S steps, so S^2 (S with the tanh readout's drive x/S), measured 1.99 and 0.99 over
    S = 32 to 512 (bug: refused, autodiff writing the cotangent carry as exp(-a/S) (c + dy), the carry plus the step's
    output cotangent times a factor near one, which the loop read only times the carry itself)."""
    def build(S, rng):
        D = 16

        def loss(p):
            f = jnp.exp(-p["a"] / S) * jnp.ones((S, D))
            u = (p["x"] / S if tanh else p["x"]) * jnp.ones((S, D))

            def step(h, fu):
                h = fu[0] * h + fu[1]
                return h, h
            _, hs = jax.lax.scan(step, jnp.zeros(D), (f, u))
            return jnp.sum((jnp.tanh(hs) if tanh else hs) @ p["w"])
        fn = lambda p: jnp.sum(jax.grad(loss)(p)["x"] * p["v"])
        return _wrap((fn, {"a": np.ones(D, np.float32), "x": _g(rng, D), "w": _g(rng, D), "v": _g(rng, D)}))
    return build


def _decay_twin(where):
    """h_t = a h_(t-1) + sqrt(1 - a^2) x_t with a = exp(-r softplus(lam)) at r = 1/S over S steps, read at every step
    (Griffin's RG-LRU with its input normalized), the scan taking its own exponential of log a while the normalization
    takes exp(2 log a) before the scan, after it on the states ('after'), or as sqrt(-expm1(2 log a)) ('expm1'): no
    site falls short, as where the scan's factor is the normalization's a (bug: the normalization's exponential kept
    its site, its input S^-1 below its own scale 1, where the decay's requirement holds r S at order one). 'other': the
    decay exp(-r lam) at r = 1 with lam at S^-1, and a temperature exp(lam) of the same parameter at another level,
    which keeps its site (short by 1)."""
    def build(S, rng):
        N = 8

        def fn(p, d, h):
            log_a = -h["r"] * (p["lam"] if where == "other" else jax.nn.softplus(p["lam"]))
            norm = (jnp.sqrt(1.0 - jnp.exp(2.0 * log_a)) if where == "before" else
                    jnp.sqrt(-jnp.expm1(2.0 * log_a)) if where == "expm1" else 1.0)

            def step(c, x):
                c = jnp.exp(log_a) * c + norm * x
                return c, c
            _, hs = jax.lax.scan(step, jnp.zeros(N), d["x"])
            if where == "after":
                hs = hs * jnp.sqrt(1.0 - jnp.exp(2.0 * log_a))
            out = jnp.sum(hs @ p["w"])
            return out + jnp.sum(jnp.exp(p["lam"]) * p["w"]) if where == "other" else out
        params = {"lam": _g(rng, N), "w": _g(rng, N)}
        return fn, (params, {"x": _g(rng, S, N)}, {"r": np.float32(1.0 if where == "other" else 1.0 / S)})
    return build


def _gain_on_input(S, rng):
    """d/db of sum_t w . c_t for c_t = c_(t-1) + exp(s) b x_t / S read at every step (x of mean 1), with s at S^-1: the
    gain's exponential takes an input below its own scale, short by 1 as the forward pass alone reads (bug: dropped,
    autodiff's input cotangent exp(s) (ct + dy) read as the loop's step decay, which only a product that makes the new
    carry is)."""
    N = 8

    def loss(p, d):
        def step(c, x):
            c = c + jnp.exp(p["s"]) * (p["b"] * x / S)
            return c, c
        _, hs = jax.lax.scan(step, jnp.zeros(N), d["x"])
        return jnp.sum(hs @ p["w"])
    fn = lambda p, d, h: jnp.sum(jax.grad(loss)(p, d)["b"] * p["v"])
    params = {k: _g(rng, N) for k in ("s", "b", "w", "v")}
    return fn, (params, {"x": 1.0 + _g(rng, S, N)}, {})


def _growing_sum(S, rng):
    """h <- exp(-1/S) (h + h / 2) + x / S over S steps: the carry grows as 1.5^S, refused (bug: read as S^-1, the
    product of a factor near one and a sum holding the carry read as a decay with h / 2 as an input)."""
    N = 8

    def fn(p, d, h):
        def step(c, x):
            c = jnp.exp(-h["r"]) * (c + 0.5 * c) + x / S
            return c, c
        _, hs = jax.lax.scan(step, jnp.zeros(N), d["x"])
        return jnp.sum(hs[-1] * p["w"])
    return fn, ({"w": _g(rng, N)}, {"x": 1.0 + _g(rng, S, N)}, {"r": np.float32(1.0 / S)})


def _start_forgotten(read, dead=False):
    """e <- (1 - r) e + S^-1/2 x at r = 1/2 over S steps (x of mean 1), started at a parameter e0 its decay forgets,
    read at every step, sum_t e_t . u (an RNN run from a learned initial state): S^1/2, measured 0.52, or summed into
    d <- d + e / S, read at the end: S^-1/2, measured -0.48 (bug: S^1 and S^0, e held at e0's level through the
    iteration, which joins each pass's iterate and moved only a carry above its initial value back down). dead: beside
    a third carry z <- z / 2 that stays zero, measured 0.53 (bug: S^1, the start held while a carry was zero)."""
    def build(S, rng):
        N = 8

        def fn(p, d, h):
            def body(c, x):
                e, acc, z = c
                e = (1.0 - h["r"]) * e + h["h"] * x
                return (e, acc + e / S, z * 0.5), e
            (e, acc, z), es = jax.lax.scan(body, (p["e0"], jnp.zeros(N), jnp.zeros(N)), d["x"])
            out = jnp.sum(es @ p["u"]) if read == "steps" else jnp.sum(acc * p["u"])
            return out + jnp.sum(z * p["u"]) if dead else out
        params = {"u": _g(rng, N), "e0": _g(rng, N)}
        return fn, (params, {"x": 1.0 + _g(rng, S, N)}, {"r": np.float32(0.5), "h": np.float32(S ** -0.5)})
    return build


def _where_relu_outer(n, rng):
    """sum_ij where(M > 0, M, 0) for M = x y^T / sqrt(n), a ReLU of a matrix written with where: n^2 entries of n^-1/2
    with a mean, n^1.5 (open: n^0.5, a select of matrices joins its cases, M's record, which has no mean)."""
    def fn(p):
        M = jnp.outer(p["x"], p["y"]) / np.sqrt(n)
        return jnp.sum(jnp.where(M > 0, M, 0.0))
    return fn, {"x": _g(rng, n), "y": _g(rng, n)}


def _step_broadcast(n, rng):
    """sum_ij where(W_ij > 0, v_i, 0), a comparison of a matrix selecting a vector broadcast along its other axis: each
    row sums n/2 copies of v_i, so n (open: n^1/2, the comparison read as a test of no axis, times v as v)."""
    def fn(p):
        return jnp.sum(jnp.where(p["W"] > 0, p["v"][:, None], 0.0))
    return fn, {"W": _g(rng, n, n), "v": _g(rng, n)}


def _finite_flag(S, rng):
    """sum of x where x S is finite (a nan guard on a value with a size): a flag, not a value, so the
    sum is x's, Theta(1) (bug: the flag of a sized value was refused as an instruction with no rule)."""
    def fn(p, d, h):
        return jnp.sum(jnp.where(jnp.isfinite(p["x"] * h["m"]), p["x"], 0.0))
    return fn, ({"x": _g(rng, 16)}, {}, {"m": np.float32(S)})


def _linear_resid_backward(L, rng):
    """w . x_L through x <- x + W_l x, W_l at (n L)^-1/2: the product stays Theta(1)."""
    n = 16

    def loss(x0, W, w):
        x, _ = jax.lax.scan(lambda x, Wl: (x + Wl @ x, None), x0, W)
        return jnp.dot(w, x)

    def fn(p):
        return jnp.vdot(jax.grad(loss)(p["x0"], p["W"], p["w"]), p["x0"])
    return fn, {"W": _g(rng, L, n, n, scale=(n * L) ** -0.5), "x0": _g(rng, n), "w": _g(rng, n)}


def _scatter_add(S, rng):
    """d/d emb of sum_s emb[tok_s] . w, summed against w: every position adds |w|^2, so S."""
    def fn(p, d, h):
        loss = lambda e: jnp.sum(e[d["tok"]] @ p["w"])
        return jnp.sum(jax.grad(loss)(p["emb"]) @ p["w"])
    tok = np.random.default_rng(1).integers(0, 8, (S,)).astype(np.int32)
    return fn, ({"emb": _g(rng, 8, 16), "w": _g(rng, 16)}, {"tok": tok}, {})


def _take_along(S, rng):
    """d/dX of the mean over S positions of X[s, tgt_s] (take_along_axis, a gather with batching axes),
    summed against X: each position's cotangent 1/S lands in its own row, so the sum is the mean of S
    selected entries, Theta(1)."""
    def fn(p, d, h):
        X = p["emb"][d["tok"]]
        L = lambda X: jnp.mean(jnp.take_along_axis(X, d["tgt"][:, None], axis=-1))
        return jnp.sum(jax.grad(L)(X) * X)
    r1 = np.random.default_rng(1)
    tok, tgt = (r1.integers(0, 8, (S,)).astype(np.int32) for _ in range(2))
    return fn, ({"emb": _g(rng, 8, 8)}, {"tok": tok, "tgt": tgt}, {})


def _sum_of_product(n, rng):
    """sum(W * outer(tanh(W x), x)) = sum_i tanh(z_i) z_i with z = W x: W pairs with tanh's dependence
    on z, so n coherent terms E[tanh(z) z] > 0 (the same as the vdot; a sum over the product's
    entries that left W unpaired would give the incoherent n^1/2)."""
    return ((lambda p: jnp.sum(p["W"] * jnp.outer(jnp.tanh(p["W"] @ p["x"]), p["x"]))),
            {"W": _g(rng, n, n, scale=n ** -0.5), "x": _g(rng, n)})


def _zdot_sum(n, rng):
    """sum_j (W^T W x)_j with x a centered Gaussian: the Z-dot term is x_j itself, which has no mean,
    so its sum is n^1/2 (and the Z-hat part pairs W x with W 1 only through x . 1 / n)."""
    return (lambda p: jnp.sum(p["W"].T @ (p["W"] @ p["x"]))), {"W": _g(rng, n, n, scale=n ** -0.5), "x": _g(rng, n)}


def _zdot_mean_partner(n, rng):
    """(W^T W x) . relu(y), y independent of x: relu(y) has a mean, but the Z-dot term x_j has none,
    so the sum is incoherent, n^1/2."""
    return ((lambda p: jnp.dot(p["W"].T @ (p["W"] @ p["x"]), jax.nn.relu(p["y"]))),
            {"W": _g(rng, n, n, scale=n ** -0.5), "x": _g(rng, n), "y": _g(rng, n)})


def _odd_mean(n, rng):
    """sum_i tanh(x_i), x a centered Gaussian: tanh is odd and x symmetric, so tanh(x) has no mean and
    the sum is n^1/2."""
    return (lambda p: jnp.sum(jnp.tanh(p["x"]))), {"x": _g(rng, n)}


def _slot_own_generic(L, rng):
    """sum_l <g_l, sign g_l>, g_l = a_l * b_l (one layer's fixed-size Gaussians): every term > 0, L."""
    def fn(p):
        def body(acc, ab):
            g = ab[0] * ab[1]
            return acc + jnp.sum(g * jnp.sign(g)), None
        return jax.lax.scan(body, jnp.float32(0.0), (p["a"], p["b"]))[0]
    return fn, {"a": _g(rng, L, 8), "b": _g(rng, L, 8)}


def _slot_own_independent(L, rng):
    """sum_l <a_l b_l, a_l c_l>: every term has mean zero (b and c independent), sqrt(L)."""
    def fn(p):
        def body(acc, abc):
            a, b, c = abc
            return acc + jnp.sum((a * b) * (a * c)), None
        return jax.lax.scan(body, jnp.float32(0.0), (p["a"], p["b"], p["c"]))[0]
    return fn, {"a": _g(rng, L, 8), "b": _g(rng, L, 8), "c": _g(rng, L, 8)}


def _slot_stream_square(L, rng):
    """|sum_l W_l x|^2: L."""
    def fn(p):
        h, _ = jax.lax.scan(lambda h, W: (h + W @ p["x"], None), jnp.zeros(8, jnp.float32), p["W"])
        return jnp.sum(h * h)
    return fn, {"W": _g(rng, L, 8, 8), "x": _g(rng, 8)}


def _slot_own_vs_carry(L, rng):
    """sum_l u_l c_l with u_l = sign(W_l x)_0 an own function of layer l and c_l = sum_{k>l} <V_k, h_k>
    a reverse carry, h_k = sum_{j<k} W_j x: c_l ~ L, and E[u_l c_l] = 0 (V_k mean zero and
    independent of layer l), so sqrt(L) L."""
    def fn(p):
        _, hs = jax.lax.scan(lambda h, W: (h + W @ p["x"], h), jnp.zeros(8, jnp.float32), p["W"])
        _, cs = jax.lax.scan(lambda c, vh: (c + jnp.dot(vh[0], vh[1]), c), jnp.float32(0.0), (p["V"], hs),
                             reverse=True)
        u = jnp.sign(jnp.einsum("lij,j->li", p["W"], p["x"]))[:, 0]
        return jnp.sum(u * cs)
    return fn, {"W": _g(rng, L, 8, 8), "V": _g(rng, L, 8), "x": _g(rng, 8)}


def _kron_backward(m, rng):
    """x -> vec(A X B^T) through reshapes, A and B at m^-1/2: grad(|y|^2) . x = 2 |y|^2, m^2 entries
    of Theta(1)."""
    def fn(p, d, h):
        def f(x):
            return (p["A"] @ x.reshape(m, m) @ p["B"].T).reshape(m * m)
        return jnp.vdot(jax.grad(lambda x: jnp.sum(f(x) ** 2))(p["x"]), p["x"])
    return fn, ({"A": _g(rng, m, m, scale=m ** -0.5), "B": _g(rng, m, m, scale=m ** -0.5),
                 "x": _g(rng, m * m)}, {}, {})


def _kron_grad_own(m, rng):
    def fn(p, d, h):
        def loss(A):
            Y = A @ (p["X"] @ p["B"].T).T
            return jnp.sum(h["s"] * jax.lax.stop_gradient(jnp.tanh(Y)) * jnp.tanh(Y))
        return jnp.sum(jax.grad(loss)(p["A"]) ** 2)
    return fn, ({"A": _g(rng, m, m, scale=m ** -0.5), "B": _g(rng, m, m, scale=m ** -0.5), "X": _g(rng, m, m)},
                {}, {"s": np.float32(m ** -2.0)})


def _pool(kind):
    """relu(x W) at eight positions of n channels, pooled over windows of two positions (a max pool, or an
    average pool's window sum over two): sum of squares of 4 n entries of order one."""
    def build(n, rng):
        def fn(p):
            h = jax.nn.relu(p["x"] @ p["W"])
            if kind == "max":
                y = jax.lax.reduce_window(h, -jnp.inf, jax.lax.max, (2, 1), (2, 1), "VALID")
            else:
                y = jax.lax.reduce_window(h, 0.0, jax.lax.add, (2, 1), (2, 1), "VALID") / 2.0
            return jnp.sum(y * y)
        return fn, {"W": _g(rng, n, n, scale=n ** -0.5), "x": _g(rng, 8, n)}
    return build


def _pool_backward(n, rng):
    """The gradient through a max pool: v (n^-1 entries) routed to the selected half of relu(x W)'s 8n
    entries, sum of squares 4n n^-2 = n^-1."""
    def fn(p):
        h = jax.nn.relu(p["x"] @ p["W"])
        pool = lambda h: jax.lax.reduce_window(h, -jnp.inf, jax.lax.max, (2, 1), (2, 1), "VALID")
        g = jax.grad(lambda h: jnp.sum(pool(h) * p["v"]))(h)
        return jnp.sum(g * g)
    return fn, {"W": _g(rng, n, n, scale=n ** -0.5), "x": _g(rng, 8, n), "v": _g(rng, n, scale=1.0 / n)}


def _grouped_conv(grad):
    """A convolution over 8 positions with two groups of n/2 channels each (RegNet's), its kernel at
    (3 n/2)^-1/2: outputs of order one, sum of squares 8n (n). Its kernel's gradient against v at n^-1:
    entries n^-1 over 8 positions, 3 n^2 / 2 of them, sum of squares order one."""
    def build(n, rng):
        def conv(x, k):
            return jax.lax.conv_general_dilated(x, k, (1,), "SAME", dimension_numbers=("NWC", "WIO", "NWC"),
                                                feature_group_count=2)

        def fn(p):
            if grad:
                g = jax.grad(lambda k: jnp.sum(conv(p["x"], k) * p["v"]))(p["k"])
                return jnp.sum(g * g)
            y = conv(p["x"], p["k"])
            return jnp.sum(y * y)
        return fn, {"k": _g(rng, 3, n // 2, n, scale=(1.5 * n) ** -0.5), "x": _g(rng, 1, 8, n),
                    "v": _g(rng, 1, 8, n, scale=1.0 / n)}
    return build


def _frozen_bn():
    from .cases.flaxnorm import make_frozen_bn
    return make_frozen_bn()


def _decayed(kind, rate=-1.0):
    """h <- a (a h + x) with a = exp(-r), r = S^rate (a decay taken in two half steps), h <- a (h + m / 2) + x or
    a (h + m) + x beside m <- a m + x (another carry inside the product), two micro-steps a h + x / 2 by an inner
    lax.scan of length 2, four a h + x / 4 by two nested ones, a (a (a h + x) + x) (three times), a (h - (a h) / 2) + x
    (a contraction by about 1/2), or h <- a (a h + (a h) / 2) + x, which grows as 1.5^S: every step's h read, x of mean
    one"""
    two = kind in ("other", "plain")

    def build(S, rng):
        def fn(p, d, h):
            a = jnp.exp(-h["r"])

            def step(c, x):
                if kind == "twice":
                    c = a * (a * c + x)
                elif kind == "grow":
                    c = a * (a * c + (a * c) / 2) + x
                elif kind == "thrice":
                    c = a * (a * (a * c + x) + x)
                elif kind == "contract":
                    c = a * (c - (a * c) / 2) + x
                elif kind == "other":
                    c = (a * (c[0] + 0.5 * c[1]) + x, a * c[1] + x)
                elif kind == "plain":
                    c = (a * (c[0] + c[1]) + x, a * c[1] + x)
                elif kind == "nested":
                    def mid(u, _):
                        return jax.lax.scan(lambda v, _: (a * v + 0.25 * x, None), u, None, length=2)[0], None
                    c, _ = jax.lax.scan(mid, c, None, length=2)
                else:
                    c, _ = jax.lax.scan(lambda u, _: (a * u + 0.5 * x, None), c, None, length=2)
                return c, c[0] if two else c
            start = (jnp.zeros(8), jnp.zeros(8)) if two else jnp.zeros(8)
            return jnp.sum(jax.lax.scan(step, start, d["x"])[1] @ p["w"])
        return fn, ({"w": _g(rng, 8)}, {"x": 1.0 + _g(rng, S, 8)}, {"r": np.float32(S ** rate)})
    return build


def _train_product(T, rng):
    """least squares trained over T steps by SGD with a decoupled weight decay written as one product,
    w <- (1 - lr wd)(w - lr g), lr = 0.05 and wd = 0.1 written as constants: its loss at the end"""
    xs, pt = _g(rng, T, 4, 8), _g(rng, 8)

    def fn(p, d, h):
        def loss(w, x):
            return jnp.mean((x @ w - x @ d["pt"]) ** 2)

        def step(w, x):
            return (1.0 - h["lr"] * h["wd"]) * (w - h["lr"] * jax.grad(loss)(w, x)), None
        w, _ = jax.lax.scan(step, p["w0"], d["x"])
        return loss(w, d["x"][-1])
    return fn, ({"w0": _g(rng, 8)}, {"x": xs, "pt": pt}, {"lr": np.float32(0.05), "wd": np.float32(0.1)})


def _knots_tight(G, rng):
    """an order-0 B-spline basis over the G + 1 knots linspace(-1, 1, G + 1), traced from G = 2, where each table of
    thresholds has two entries"""
    grid = np.linspace(-1.0, 1.0, G + 1).astype(np.float32)

    def fn(p, d, h):
        return jnp.sum(((d["x"] >= grid[:-1]) & (d["x"] < grid[1:])) * p["c"])
    return fn, ({"c": _g(rng, G, scale=1.0 / G)}, {"x": rng.uniform(-1, 1, (16, 1)).astype(np.float32)}, {})


def _data_gate(selective):
    """h <- exp(-r lam) h + x, or a selective decay exp(-r lam x) h + x, read at every step, and an output gate
    exp(-r lam z) of a datum z beside it"""
    def build(S, rng):
        def fn(p, d, h):
            rate = (lambda x: h["r"] * p["lam"] * x) if selective else (lambda x: h["r"] * p["lam"])
            hs = jax.lax.scan(lambda c, x: (jnp.exp(-rate(x)) * c + x,) * 2, jnp.zeros(8), d["x"])[1]
            return jnp.sum(hs @ p["w"]) + jnp.sum(jnp.exp(-h["r"] * p["lam"] * d["z"]) * p["v"])
        return fn, ({"lam": _g(rng, 8), "w": _g(rng, 8), "v": _g(rng, 8)},
                    {"x": 1.0 + _g(rng, S, 8), "z": _g(rng, 8)}, {"r": np.float32(1.0 / S)})
    return build


def _layers_by_scan(S, rng):
    """a carry of two layers, each step rebuilt by an inner lax.map over the layers: H_l <- exp(-1/S) H_l + x"""
    def fn(p, d, h):
        def step(H, x):
            H = jax.lax.map(lambda hl: jnp.exp(-h["r"]) * hl + x, H)
            return H, H[-1]
        return jnp.sum(jax.lax.scan(step, jnp.zeros((2, 8)), d["x"])[1] @ p["w"])
    return fn, ({"w": _g(rng, 8)}, {"x": 1.0 + _g(rng, S, 8)}, {"r": np.float32(1.0 / S)})


def _masked(kind):
    """a box (x > lo) & (x < hi) with bounds jnp.full writes, a one-hot over 8 fixed bins (x >= t_k) & (x < t_(k+1)), a
    causal mask with a padding mask j < len_i, or sliding-window attention's band written with j on both sides,
    (j <= i) & (j > i - 4), as it stands or with both sides broadcast to an attention mask's shape first"""
    def build(n, rng):
        if kind == "box":
            def fn(p, d, h):
                return jnp.sum(((p["x"] > jnp.full(n, -1.0)) & (p["x"] < jnp.full(n, 1.0))) * p["w"])
            return fn, ({"x": _g(rng, n), "w": _g(rng, n, scale=n ** -0.5)}, {}, {})
        if kind == "bins":
            t = np.linspace(-2.0, 2.0, 9).astype(np.float32)

            def fn(p, d, h):
                return jnp.sum(((p["x"][:, None] >= t[:-1]) & (p["x"][:, None] < t[1:])) * p["w"])
            return fn, ({"x": _g(rng, n), "w": _g(rng, n, 8, scale=n ** -0.5)}, {}, {})
        lens = (n // 2 + rng.integers(0, n // 2, n)).astype(np.float32)

        def fn(p, d, h):
            i = jnp.arange(n)
            j, i = i[None, :], i[:, None]
            if kind == "moved":
                return jnp.sum(((j <= i)[None, None] & (j > i - 4)[None, None])[0, 0] * p["V"])
            if kind == "transposed":              # (j >= i).T is j <= i: with j > i - 4 a band
                return jnp.sum(((j >= i).T & (j > i - 4)) * p["V"])
            m = (j <= i) & ((j < d["len"][:, None]) if kind == "padding" else (j > i - 4))
            return jnp.sum(m * p["V"])
        return fn, ({"V": _g(rng, n, n)}, {"len": lens}, {})
    return build


def _closed_eps(n, rng):
    """a normalized layer z / sqrt(mean z^2 + eps) trained by SGD with a learning rate of its own, eps an array the
    program closes over rather than a literal: W's scale with its rate is an exact symmetry"""
    eps = jnp.full((), 1e-5, jnp.float32)

    def fn(p, d, h):
        def loss(p):
            z = d["x"] @ p["W"]
            z = z / jnp.sqrt(jnp.mean(z * z, axis=-1, keepdims=True) + eps)
            return jnp.mean((z @ p["v"] - d["y"]) ** 2)
        g = jax.grad(loss)(p)
        return loss({"W": p["W"] - h["lrW"] * g["W"], "v": p["v"] - h["lrv"] * g["v"]})
    return fn, ({"W": _g(rng, n, n, scale=n ** -0.5), "v": _g(rng, n, scale=n ** -0.5)},
                {"x": _g(rng, 4, n), "y": _g(rng, 4)}, {"lrW": np.float32(0.1), "lrv": np.float32(0.1)})


def _scaled_sums(kind):
    """a matrix summed entrywise against a matrix over both axes, each side scaled by a scalar or along an axis (a
    raveled vdot): one initial matrix's squares sum along each axis against the two sides' scalings there"""
    def build(n, rng):
        names = {"raveled": "W", "rows": "Ws", "rows-raveled": "Ws", "scalar": "Wh", "scalar-swapped": "Wh",
                 "two-rows": "Wst", "other": "WsU"}[kind]

        def fn(p):
            W = p["W"]
            if kind == "raveled":                 # 0.5 W.ravel() is raveled still
                return jnp.vdot(0.5 * W.ravel(), W.ravel())
            if kind == "rows":
                return jnp.sum((W * p["s"][:, None]) ** 2)
            if kind == "rows-raveled":
                V = W * p["s"][:, None]
                return jnp.vdot(V.ravel(), V.ravel())
            if kind == "scalar":
                return jnp.sum((p["h"] * W) * W)
            if kind == "scalar-swapped":
                return jnp.sum(W * (p["h"] * W))
            if kind == "two-rows":
                return jnp.sum((W * p["s"][:, None]) * (W * p["t"][:, None]))
            return jnp.sum((W * p["s"][:, None]) * p["U"])
        params = {"W": _g(rng, n, n), "U": _g(rng, n, n), "h": np.float32(1.0), "s": _g(rng, n), "t": _g(rng, n)}
        return fn, {k: v for k, v in params.items() if k in names}
    return build


def _matrix_pairs(kind):
    """Matrix sums over both axes: a raveled matrix laid out again, a sum with a
    scaling, a crossed contraction of outer maps, a sum over the raveled axis, an F-order ravel, and a matrix against a
    function of itself"""
    def build(n, rng):
        g = {"W": _g(rng, n, n), "x": _g(rng, n), "y": _g(rng, n), "s": _g(rng, n)}
        if kind == "reshaped":
            return (lambda p: jnp.einsum("ij,ij->", (0.5 * p["W"].ravel()).reshape(n, n), p["W"])), {"W": g["W"]}
        if kind == "scaled-sum":
            return (lambda p: jnp.sum(p["W"] * p["s"][:, None])), {"W": g["W"], "s": g["s"]}
        if kind == "crossed":
            return (lambda p: jnp.einsum("ij,ji->", jnp.sign(jnp.outer(p["x"], p["y"])), jnp.outer(p["y"], p["x"]))), \
                {"x": g["x"], "y": g["y"]}
        if kind == "raveled-sum":
            return (lambda p: jnp.sum(jnp.outer(jnp.abs(p["x"]), p["y"]).ravel())), {"x": g["x"], "y": g["y"]}
        if kind == "f-order":
            return (lambda p: jnp.vdot(p["W"].ravel(), p["W"].ravel(order="F"))), {"W": g["W"]}
        return (lambda p: jnp.sum(p["W"] * jnp.tanh(p["W"]))), {"W": g["W"]}
    return build


def _zero_made(kind):
    """sum(a x + s) sum(b y + s), s an exact zero made by a sum of zeros or returned by a call"""
    def build(n, rng):
        def fn(p, d, h):
            z = jnp.zeros(n)
            s = z + z if kind == "sum" else jax.jit(lambda u: jnp.zeros(u.shape) * u)(p["x"])
            return jnp.sum(h["a"] * p["x"] + s) * jnp.sum(h["b"] * p["y"] + s)
        return fn, ({"x": _g(rng, n), "y": _g(rng, n)}, np.zeros(1, np.float32),
                    {"a": np.float32(1.0), "b": np.float32(1.0)})
    return build


def _two_loops(L, rng):
    """two loops at two lines compound one decay r L"""
    def fn(p, d, h):
        def first(c, x):
            return (1.0 - h["r"]) * c + x, None

        def second(c, x):
            return (1.0 - h["r"]) * c + x, None
        a, _ = jax.lax.scan(first, jnp.zeros(4), d["x"])
        b, _ = jax.lax.scan(second, jnp.zeros(4), d["x"])
        return jnp.sum(a * p["w"]) + jnp.sum(b * p["v"])
    return fn, ({"w": _g(rng, 4), "v": _g(rng, 4)}, {"x": _g(rng, L, 4, scale=1.0 / L)},
                {"r": np.float32(1.0 / L)})


def _merged(n, rng):
    """relu of a sum of 26 terms W_i x at sizes n^(-i/100) and one, V x, at n^-1: past the cap of 24
    parts the smallest are summed into larger ones."""
    K = 26
    params = {f"W{i}": _g(rng, n, n, scale=n ** (-0.5 - i / 100)) for i in range(K)}
    params["V"] = _g(rng, n, n, scale=n ** -1.5)
    params["x"] = _g(rng, n)

    def fn(p):
        h = p["V"] @ p["x"]
        for i in range(K):
            h = h + p[f"W{i}"] @ p["x"]
        return jnp.sum(jax.nn.relu(h))
    return fn, params


def _merged_data(n, rng):
    """_merged with x as data: a function of the parameters alone is no site (a reparametrized
    parameter), so the vector the matrices act on must come from the data."""
    fn, params = _merged(n, rng)
    x = params.pop("x")
    return (lambda p, d, h: fn({**p, "x": d["x"]})), (params, {"x": x}, {})


def _global_norm(n, rng):
    """The global norm of the gradient over two layers whose squared norms differ by n: sum(g_A^2) ~ 1,
    sum(g_B^2) ~ n."""
    params = {"A": _g(rng, n, n, scale=n ** -0.5), "b": _g(rng, n, scale=n ** -1.0), "x": _g(rng, n)}

    def fn(p):
        g = jax.grad(lambda q: jnp.sum(jnp.tanh(q["A"] @ p["x"]) * q["b"]))({"A": p["A"], "b": p["b"]})
        return jnp.sqrt(jnp.sum(g["A"] ** 2) + jnp.sum(g["b"] ** 2))
    return fn, params



def _muon_pair(n, rng):
    """out = wout (Win x), Win started at zero, three steps of Muon (Newton-Schulz, five iterations) at
    muP's learning rates (sqrt(fan_out / fan_in)): the readout's update lies along the trained h, which
    is Win's learned change applied to x, so wout's learned change meets it coherently."""
    from .cases.mlp import newton_schulz
    d, c = 8, 4
    params = {"Win": np.zeros((n, d), np.float32), "wout": _g(rng, c, n, scale=n ** -1.0)}
    data = {"x": _g(rng, 8, d), "y": _g(rng, 8, c)}

    def fn(p, dd, hp):
        def loss(q):
            return jnp.mean((dd["x"] @ q["Win"].T @ q["wout"].T - dd["y"]) ** 2)
        lr = {"Win": 0.02 * (n / d) ** 0.5, "wout": 0.02 * (c / n) ** 0.5}

        def step(carry, t):
            q, m = carry
            gr = jax.grad(loss)(q)
            m = {k: m[k] + 0.1 * (gr[k] - m[k]) for k in q}
            return ({k: q[k] - lr[k] * newton_schulz(m[k]) for k in q}, m), None
        (p, _), _ = jax.lax.scan(step, (p, {k: jnp.zeros_like(v) for k, v in p.items()}), jnp.arange(3))
        return loss(p)
    return fn, (params, data, {})


def _clamp(n, rng):
    """clip(z, -1, 1) traces as max(-1, z) then min(1, .), the bound first."""
    def fn(p):
        z = p["W"] @ p["x"]
        return jnp.sum(jnp.clip(z, -1.0, 1.0) * z)
    return fn, {"W": _g(rng, n, n, scale=n ** -0.5), "x": _g(rng, n)}

def _init_entrywise(n, rng):
    """sum_ij sqrt(W_ij^2) = sum_ij |W_ij|: an entrywise function of an initial matrix, its entries centered
    and independent at the matrix's scale n^-1/2, whose absolute values have a mean: n^2 n^-1/2."""
    def fn(p):
        return jnp.sum(jnp.sqrt(p["W"] * p["W"]))
    return fn, {"W": _g(rng, n, n, scale=n ** -0.5)}


def _init_entrywise_scaled(n, rng):
    """sum_ij sqrt(c W_ij^2) with a constant c (Adam's (1 - beta2) g^2): the constant keeps the entrywise
    product, n^2 n^-1/2 again."""
    def fn(p):
        return jnp.sum(jnp.sqrt(0.05 * (p["W"] * p["W"])))
    return fn, {"W": _g(rng, n, n, scale=n ** -0.5)}


def _split_qk(n, rng):
    def fn(p):
        q, k = jnp.split(p["W"] @ p["x"], 2)
        return jnp.dot(q, k)
    return fn, {"W": _g(rng, 2 * n, n, scale=n ** -0.5), "x": _g(rng, n)}


def _fused_call(kind):
    """q . k of a fused projection whose block runs under jax.checkpoint, or whose weight passes a sharding constraint
    first (one device): the two halves are independent blocks still, n^1/2."""
    def build(n, rng):
        def qk(W, x):
            if kind == "shard":
                mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("x",))
                W = jax.lax.with_sharding_constraint(W, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()))
            q, k = jnp.split(W @ x, 2)
            return jnp.dot(q, k)
        f = jax.checkpoint(qk) if kind == "remat" else qk
        return (lambda p: f(p["W"], p["x"])), {"W": _g(rng, 2 * n, n, scale=n ** -0.5), "x": _g(rng, n)}
    return build


def _pow_table(kind):
    """A scalar s of n^1 raised to a table of exponents from 0 to -3/4, as RoPE's base ** (-arange(0, d, 2) / d) is
    ('neg'), with an integer arange ('int'), or 1 / s ** (arange(0, d, 2) / d), the same table written as LLaMA writes
    it ('recip'), or with jnp.reciprocal ('reciprocal'): the entry of power 0 is 1 whatever s is, so the table's sum is
    n^0. 'interior': sum x ** [1, 2, 3] over a centered vector x, whose square's mean gives n."""
    def build(n, rng):
        if kind in WRITTEN:
            return (lambda q: jnp.sum(WRITTEN[kind](q["s"]))), {"s": np.float32(n)}
        if kind == "interior":
            return (lambda q: jnp.sum(jnp.broadcast_to(q["x"][:, None], (n, 3))
                                      ** jnp.broadcast_to(jnp.array([1.0, 2.0, 3.0]), (n, 3)))), {"x": _g(rng, n)}
        e = jnp.arange(0, 8, 2, dtype=jnp.float32) / 8.0
        f = {"neg": lambda q: q["s"] ** -e, "int": lambda q: q["s"] ** (-jnp.arange(0, 8, 2) / 8),
             "recip": lambda q: 1.0 / q["s"] ** e, "reciprocal": lambda q: jnp.reciprocal(q["s"] ** e)}[kind]
        return (lambda q: jnp.sum(f(q))), {"s": np.float32(n)}
    return build


_E = jnp.arange(0, 8, 2, dtype=jnp.float32) / 8.0
# a table of s's powers written otherwise, each with an entry of order one whatever s is (n^0): reshaped, negated and
# exponentiated, under a reciprocal of its exponential, against a floor, after a prefix sum, times a factor
WRITTEN = {"reshape": lambda s: s ** (-(jnp.arange(0, 8, 2, dtype=jnp.float32).reshape(2, 2)) / 8.0),
           "neg-exp": lambda s: jnp.exp(-(s ** -_E)), "exp-recip": lambda s: 1.0 / jnp.exp(s ** -_E),
           "floor": lambda s: 1.0 / jnp.maximum(s ** -_E, 0.5), "cumsum": lambda s: 1.0 / jnp.cumsum(s ** -_E),
           "scaled": lambda s: 1.0 / (2.0 * s ** _E)}


def _safe_div(n, rng):
    """JAX's double-where safe division under a data mask, where(m, x / where(m, |x|, 1), 0) . w: where m holds x / |x|,
    and the 1 that keeps the discarded entries finite is never in the output, so n^0."""
    def fn(p, d, h):
        y = jnp.where(d["m"], p["x"] / jnp.where(d["m"], jnp.sqrt(jnp.sum(p["x"] ** 2)), 1.0), 0.0)
        return jnp.dot(y, p["w"])
    return fn, ({"x": _g(rng, n), "w": _g(rng, n)}, {"m": np.random.default_rng(1).random(n) < 0.75}, {})


def _mask_count(b, rng):
    """w / sum(mask) for a mask of ones the program fixes, over the batch symbol b (B = 64 / b samples): the mask
    fluctuates in no sample, so its sum is B exactly and the quotient b^1."""
    mask = np.ones(64 // b, np.float32)
    return (lambda p, d, h: p["w"] / jnp.sum(mask)), ({"w": np.ones(4, np.float32)}, {}, {})


def _uint_counter(T, rng):
    """m <- m + g and c <- c + 1 in uint32 for T steps, then sum(m g) / c: a counter, no random key, so T^0."""
    def fn(p, d, h):
        def body(carry, _):
            m, c = carry
            return (m + p["g"], c + jnp.uint32(1)), None
        (m, c), _ = jax.lax.scan(body, (jnp.zeros(16), jnp.uint32(0)), jnp.arange(T))
        return jnp.sum(m * p["g"]) / c.astype(jnp.float32)
    return fn, ({"g": _g(rng, 16)}, {}, {})


def _table_more(kind):
    """Tables of powers. 'positions': Gemma's angles positions / base ** (2 arange(0, 8) / 16) over
    the context S, the base at S^(8/7), whose first column is the positions whatever the base: mean(angle^2) ~ S^2.
    'activation': sum_ij x_i / f_j, f = s ** -E, with x centered, n^(1/2) n^(3/4). 'poly-recip': w . sum_e 1 / chi^e,
    e = 0, 1, 2 (jnp's implicit broadcast), chi = sqrt(z^2 + 1) of n^(1/2): the power 0 is 1, n^(1/2). 'excl-cumsum':
    the exclusive prefix sum cumsum(f) - f = (0, 1, 1 + n^-1/4, ...), n^0. 'ravel-f': s ** ravel(T, order='F')[:2] =
    s ** (0, 1/2), n^(1/2)."""
    def build(n, rng):
        if kind == "positions":
            def fn(p, d, h):
                ang = jnp.arange(n, dtype=jnp.float32)[:, None] / (p["s"] ** (2 * jnp.arange(0, 8) / 16))[None, :]
                return jnp.mean(ang ** 2) * jnp.mean(p["x"] ** 2)
            return fn, ({"s": np.float32(n ** (8 / 7)), "x": _g(rng, 16)}, {}, {})
        if kind == "activation":
            return (lambda p: jnp.sum(p["x"][:, None] / (p["s"] ** -_E)[None, :])), {"x": _g(rng, n),
                                                                                     "s": np.float32(n)}
        if kind == "poly-recip":
            def fn(p):
                chi = jnp.sqrt(p["z"] ** 2 + 1.0)
                return jnp.dot(p["w"], jnp.sum(1.0 / chi[:, None] ** jnp.array([0.0, 1.0, 2.0])[None, :], axis=1))
            return fn, {"z": _g(rng, n, scale=n ** 0.5), "w": _g(rng, n)}
        if kind == "excl-cumsum":
            return (lambda p: jnp.sum(jnp.cumsum(p["s"] ** -_E) - p["s"] ** -_E) * jnp.mean(p["x"] ** 2)), \
                {"x": _g(rng, n), "s": np.float32(n)}
        tbl = np.array([[0.0, 1.0], [2.0, 3.0]], np.float32) / 4.0
        return (lambda p: jnp.sum(p["s"] ** jnp.ravel(jnp.asarray(tbl), order="F")[:2]) * jnp.mean(p["x"] ** 2)), \
            {"x": _g(rng, n), "s": np.float32(n)}
    return build


def _table_kept(kind):
    """Tables of exponents whose values reach the power only through a layout.
    'heads': per-head bases s (1, 2) raised to -arange(0, 8, 2) / 8 by jnp's implicit broadcast, summed with mean(x^2):
    the entries of power 0 are 1, n^0. 'odd': sum x ** [1, 3] over a centered x, both broadcast first, n^(1/2).
    'numpy': sum s ** (-arange(n) / n) with the table from numpy, s = n: n / log n, n^1. 'concat': 1 / cat(f, f), f = s
    ** E (LLaMA's emb = cat(t, t)), with mean(x^2): n^0."""
    def build(n, rng):
        if kind == "heads":
            def fn(p):
                b = p["s"] * jnp.array([1.0, 2.0])
                return jnp.sum(b[:, None] ** (-jnp.arange(0, 8, 2, dtype=jnp.float32) / 8.0)[None, :]) * \
                    jnp.mean(p["x"] ** 2)
            return fn, {"s": np.float32(n), "x": _g(rng, n)}
        if kind == "odd":
            e = jnp.broadcast_to(jnp.array([1.0, 3.0], jnp.float32), (n, 2))
            return (lambda p: jnp.sum(jnp.broadcast_to(p["x"][:, None], (n, 2)) ** e)), {"x": _g(rng, n)}
        if kind == "numpy":
            tbl = jnp.asarray(-np.arange(n, dtype=np.float32) / n)
            return (lambda p: jnp.sum(p["s"][0] ** tbl)), {"s": np.full((1,), float(n), np.float32)}
        return (lambda p: jnp.sum(1.0 / jnp.concatenate([p["s"] ** _E, p["s"] ** _E])) * jnp.mean(p["x"] ** 2)), \
            {"s": np.float32(n), "x": _g(rng, n)}
    return build


def _key_jit_counter(T, rng):
    """m <- m + g for T steps while a jitted helper returns (a split of the carried legacy key, a uint32 counter times
    1), the counter + 1 after it: sum(m g) / c, T^0 (the key a key, the counter a counter)."""
    kc = jax.jit(lambda k, c: (jax.random.split(k)[0], c * jnp.uint32(1)))

    def fn(p, d, h):
        def body(carry, t):
            m, key, c = carry
            key, c = kc(key, c)
            return (m + p["g"] * (1.0 + 0.0 * jax.random.normal(key, (16,))), key, c + jnp.uint32(1)), None
        (m, _, c), _ = jax.lax.scan(body, (jnp.zeros(16), jax.random.PRNGKey(0), jnp.uint32(0)), jnp.arange(T))
        return jnp.sum(m * p["g"]) / c.astype(jnp.float32)
    return fn, ({"g": _g(rng, 16)}, {}, {})


def _onehot_bool(kind):
    """w / sum of a one-hot numpy bool mask over the batch (B = 64 / b), summed by jnp.sum ('sum', an integer sum of the
    bool) or as floats through jnp.asarray ('castf'): 1, b^0."""
    def build(b, rng):
        m = np.zeros(64 // b, bool)
        m[0] = True
        count = (lambda: jnp.sum(m)) if kind == "sum" else (lambda: jnp.sum(jnp.asarray(m).astype(jnp.float32)))
        return (lambda p, d, h: jnp.sum(p["w"]) / count()), ({"w": np.ones(4, np.float32)}, {}, {})
    return build


def _topk_mask(spelling):
    """A top-k mask over n entries, x at least the k-th largest of its own (x >= top_k(x, 4)[..., -1:]): it holds at 4
    of them where the entries are distinct. spelling: 'count' sums it, 'flip' sums kth <= x, 'negated' sums x >= -kth
    (almost everywhere), 'summed' compares with a sum of the 4 largest, 'ties' takes a 0/1 mask's 4 largest, 'min' the
    least of the 4 largest, 'split' the last of the 4 largest split apart, 'select' takes relu(x) where it holds
    against w, and 'below' sums x < kth, where it fails."""
    def build(n, rng):
        def fn(p):
            top = jax.lax.top_k(p["x"], 4)[0]
            kth = top[..., -1:]
            if spelling == "count":
                return jnp.sum((p["x"] >= kth).astype(jnp.float32))
            if spelling == "split":
                return jnp.sum((p["x"] >= jnp.split(top, 4)[-1]).astype(jnp.float32))
            if spelling == "below":
                return jnp.sum((p["x"] < kth).astype(jnp.float32))
            if spelling == "flip":
                return jnp.sum((kth <= p["x"]).astype(jnp.float32))
            if spelling == "negated":
                return jnp.sum((p["x"] >= -kth).astype(jnp.float32))
            if spelling == "summed":
                y = p["x"] - 10.0                 # the sum of y's 4 largest, about -28, is below every entry
                return jnp.sum((y >= jnp.cumsum(jax.lax.top_k(y, 4)[0])[..., -1:]).astype(jnp.float32))
            if spelling == "ties":
                m = (p["x"] > 0).astype(jnp.float32)          # about n / 2 entries equal to the 4th largest, 1
                return jnp.sum((m >= jax.lax.top_k(m, 4)[0][..., -1:]).astype(jnp.float32))
            if spelling == "min":
                return jnp.sum((p["x"] >= jnp.min(jax.lax.top_k(p["x"], 4)[0])).astype(jnp.float32))
            return jnp.sum(jnp.where(p["x"] >= kth, jax.nn.relu(p["x"]), 0.0) * p["w"])
        return fn, {"x": _g(rng, n), "w": _g(rng, n)}
    return build


def _topk_cancel(n, rng):
    """sum(X >= T[:, -1:]) for T the 4 largest of each of X's n rows, after U = (T + Y) - Y: 4n entries."""
    def fn(p):
        T = jax.lax.top_k(p["X"], 4)[0]
        U = (T + p["Y"]) - p["Y"]
        return jnp.sum((p["X"] >= T[:, -1:]).astype(jnp.float32)) + 0.0 * jnp.sum(U)
    return fn, {"X": _g(rng, n, n), "Y": _g(rng, n, 4)}


def _const_base_one(n, rng):
    """sum(np.full(n, n / 32)) w: a constant of n entries that is 1 at the base width and 2 at twice it, n^2."""
    c = np.full(n, n / 32, np.float32)
    return (lambda p: jnp.sum(c) * p["w"][0]), {"w": _g(rng, 4)}


def _pow_matrix_fixed(n, rng):
    """sum W ** P with P an (n, n) array of 3s the program fixes: W's entries cubed, centered, n^2 n^-3/2 n^-1 ...
    n^-1/2."""
    P = np.full((n, n), 3.0, np.float32)
    return (lambda p: jnp.sum(p["W"] ** P)), {"W": _g(rng, n, n, scale=n ** -0.5)}


def _mask_fixed(kind):
    """w / sum(m) over the batch symbol b (B = 64 / b): a one-hot mask the program fixes ('onehot'), whose sum is 1,
    b^0, or a mask of ones as a numpy bool array ('bool'), whose sum (an integer sum in JAX) is B, b^1."""
    def build(b, rng):
        B = 64 // b
        m = np.zeros(B, np.float32) if kind == "onehot" else np.ones(B, bool)
        if kind == "onehot":
            m[0] = 1.0
        return (lambda p, d, h: p["w"] / jnp.sum(m)), ({"w": np.ones(4, np.float32)}, {}, {})
    return build


def _scatter_count(b, rng):
    """w (count / B - 1/4), the count of class 0 among the batch's B = 64 / b tokens taken by a scatter-add of ones at
    their positions: the class fraction's fluctuation, B^-1/2, b^1/2."""
    B = 64 // b
    tok = rng.integers(0, 4, B).astype(np.int32)
    return (lambda p, d, h: jnp.sum(p["w"]) * (jnp.zeros(4).at[d["tok"]].add(1.0)[0] / B - 0.25)), \
        ({"w": np.ones(4, np.float32)}, {"tok": tok}, {})


def _uint_counter_reset(T, rng):
    """A uint32 count of steps since the last NaN, reset by a lax.cond on the loss (never taken), then + 1: sum(m g) / c
    after T steps of m <- m + g, T^0, the count no random key."""
    def fn(p, d, h):
        def body(carry, t):
            m, c = carry
            c = jax.lax.cond(jnp.isnan(jnp.sum(m)), lambda k: jnp.zeros_like(k), lambda k: k, c)
            return (m + p["g"], c + jnp.uint32(1)), None
        (m, c), _ = jax.lax.scan(body, (jnp.zeros(16), jnp.uint32(0)), jnp.arange(T))
        return jnp.sum(m * p["g"]) / c.astype(jnp.float32)
    return fn, ({"g": _g(rng, 16)}, {}, {})


def _pair_of(form):
    """x against a re-indexing of itself: a reversal, a roll, the other half, a reversal undone."""
    def build(n, rng):
        f = {"rev": lambda x: jnp.dot(x, x[::-1]), "roll": lambda x: jnp.dot(x, jnp.roll(x, 1)),
             "halves": lambda x: jnp.dot(x[:n // 2], x[n // 2:]), "rev-rev": lambda x: jnp.dot(x[::-1][::-1], x)}[form]
        return (lambda p: f(p["x"])), {"x": _g(rng, n)}
    return build


def _stacked(form):
    """A (2, n, n) stack of matrices, or a (n, 3, n) fused kernel, read block by block: blocks are independent."""
    def build(n, rng):
        if form == "kernel":
            def fn(p):
                y = jnp.einsum("i,ijk->jk", p["x"], p["W"])
                return jnp.dot(y[0], y[1])
            return fn, {"W": _g(rng, n, 3, n, scale=n ** -0.5), "x": _g(rng, n)}
        def fn(p):
            W, x = p["W"], p["x"]
            hs = jax.vmap(lambda w: w @ x)(W) if form == "vmap" else (W[0] @ x, W[1] @ x)
            return jnp.dot(hs[0], hs[1])
        return fn, {"W": _g(rng, 2, n, n, scale=n ** -0.5), "x": _g(rng, n)}
    return build


def _mask_gather(n, rng):
    perm = jnp.asarray(np.random.default_rng(7).permutation(n))
    return (lambda p: jnp.sum(jnp.where((p["x"] > 0)[perm], p["x"][perm], 0.0))), {"x": _g(rng, n)}


def _split_qq(n, rng):
    def fn(p):
        q, k = jnp.split(p["W"] @ p["x"], 2)
        return jnp.dot(q, q)
    return fn, {"W": _g(rng, 2 * n, n, scale=n ** -0.5), "x": _g(rng, n)}


def _split_heads(n, rng):
    """GPT-2's layout: (B, S, 3n) split on the last axis, each piece reshaped into two heads."""
    def fn(p):
        y = (p["x"] @ p["W"].T)[None, None, :]
        q, k, v = jnp.split(y, 3, axis=2)
        q, k = q.reshape(1, 1, 2, n // 2), k.reshape(1, 1, 2, n // 2)
        return jnp.einsum("bqhd,bkhd->", q, k)
    return fn, {"W": _g(rng, 3 * n, n, scale=n ** -0.5), "x": _g(rng, n)}


def _split_grad(n, rng):
    def fn(p):
        def f(W):
            q, v = jnp.split(W @ p["x"], 2)
            return jnp.dot(q, v)
        return jnp.sum(jax.grad(f)(p["W"]) * p["W"])
    return fn, {"W": _g(rng, 2 * n, n, scale=n ** -0.5), "x": _g(rng, n)}


def _split_gqa(n, rng):
    """Grouped-query attention's fused projection: q of n entries, k and v of n/2 each, cut unequally."""
    def fn(p):
        q, k, v = jnp.split(p["W"] @ p["x"], [n, n + n // 2])
        return jnp.dot(k, v)
    return fn, {"W": _g(rng, 2 * n, n, scale=n ** -0.5), "x": _g(rng, n)}


def _split_interleaved(n, rng):
    """GPT-NeoX's layout: each head's q, k and v side by side, (3n) reshaped to (heads, 3 dh) and split."""
    def fn(p):
        y = (p["W"] @ p["x"]).reshape(2, 3 * (n // 2))
        q, k, v = jnp.split(y, 3, axis=1)
        return jnp.sum(q * k)
    return fn, {"W": _g(rng, 3 * n, n, scale=n ** -0.5), "x": _g(rng, n)}


def _index_bloom(n, rng):
    """BLOOM's layout: (3n) reshaped to (heads, 3, dh) and each of q, k and v taken at its index."""
    def fn(p):
        y = (p["W"] @ p["x"]).reshape(2, 3, n // 2)
        return jnp.sum(y[:, 0, :] * y[:, 1, :])
    return fn, {"W": _g(rng, 3 * n, n, scale=n ** -0.5), "x": _g(rng, n)}


def _flax_ln_program(n):
    """The suite's Flax LayerNorm program (cases/flaxnorm.py) at width n, one Adam step."""
    from .cases import flaxnorm
    return flaxnorm.make()({"width": n})


def _rope_table(n, rng):
    """sum_i (W x)_i^2 sin(theta_i), theta_i = 10000^(-i/n) as rotary embeddings space them: a table the program
    closes over, its sines all positive, so the sum is coherent."""
    table = np.sin(10000.0 ** (-np.arange(n) / n)).astype(np.float32)
    return (lambda p: jnp.sum((p["W"] @ p["x"]) ** 2 * table)), {"W": _g(rng, n, n, scale=n ** -0.5), "x": _g(rng, n)}


def _slice_qk(n, rng):
    def fn(p):
        y = p["W"] @ p["x"]
        return jnp.dot(y[:n], y[n:])
    return fn, {"W": _g(rng, 2 * n, n, scale=n ** -0.5), "x": _g(rng, n)}


TESTS = {
    "zhat-sum": (width(_zhat_sum, {"W": -0.5, "x": 0.0}), 0.5, "sum_i (Wx)_i: iid mean-zero entries, sqrt(n)"),
    "pair": (width(_pair, {"W": -0.5, "x": 0.0}), 1.0, "(Wx).(Wx): the same W on the summed axis pairs, n"),
    "ones-cancel": (sized("n", N0, _ones_cancel, {"s": 0.0}), -1.0,
                    "s (1 - b) with b = 1 - r, r = 1/n: the ones cancel exactly, n^-1 (bug: n^0, a difference of two "
                    "values near one read entrywise)"),
    "first-step": (depth(_first_step, {"w": 0.0}), 0.0,
                   "v <- g^2 at the step counter's first step, v + (g^2 - v)/L after, over L steps (ADOPT's second "
                   "moment): a typical step's average, L^0 (bug: L^1, the first step's branch taken at every step)"),
    "first-step-cond": (depth(_first_step_cond, {"w": 0.0}), 0.0,
                        "as first-step, through lax.cond on count + 1 == 1 (NovoGrad's first step): L^0 (bug: L^1, "
                        "the branches joined at every step)"),
    "schedule-decided": (depth(_schedule_decided, {"w": 0.0}), 0.0,
                         "v <- g^2 while a float schedule of the step count is below 4, v + (g^2 - v)/L after (RAdam's "
                         "rectification once rho_t passes 5): decided at a typical step, L^0 (bug: L^1, the branches "
                         "joined at every step)"),
    "onehot-contract": (width(_onehot_contract, {"E": 0.0}), 1.0,
                        "sum of (one_hot(tok, V) @ E)^2 over a fixed vocabulary V: each one-hot row picks a row of E, "
                        "n (bug: refused, no contraction rule took a comparison's output)"),
    "clip-centered": (width(_clip_centered, {"x": 0.0}), 0.5,
                      "sum_i clip(x_i, -1, 1), x centered: a symmetric clip is odd and adds no mean, sqrt(n) (bug: n, "
                      "each half of jnp.clip read as a one-sided maximum)"),
    "table-sum": (width(_table_sum, {"s": 0.0}), 2.0, "the sum of a closed-over n x n table of zeros and ones: n^2"),
    "table-contract": (width(_table_contract, {"x": 0.0}), 1.0,
                       "mean_i sum_j T_ij relu(x_j), T a closed-over 0/1 table: each row sums n terms with a "
                       "mean, n (bug: n^-1, the contraction read as a product)"),
    "independent": (width(_independent, {"W": -0.5, "V": -0.5, "x": 0.0}), 0.5, "(Wx).(Vx), V independent of W: "
                                                                                "sqrt(n)"),
    "zdot": (width(_zdot, {"W": -0.5, "x": 0.0}), 1.0, "(W^T W x).x: W^T W x = x + fresh, so x.x = n"),
    "norm-of-small": (width(_norm_small, {"x": 0.0, "s": -1.0}), 1.0,
                      "sum rms(x/n)^2: a normalization acts on an input of any size, its literal epsilon "
                      "taken in its limit: n (bug: n^-1, the 1e-6 counted as a size of order one)"),
    "relu-backward": (width(_relu_backward, {"W": -0.5, "x": 0.0, "y": 0.0}), 0.5,
                      "x . W^T (relu'(W x) * y), y independent of mean zero: sum_j relu(u_j) y_j, sqrt(n). "
                      "The backward selects y where u > 0, so neither its mean nor its slope in u is "
                      "coherent (bug: n, the selection given a mean at full size)"),
    "two-directions": (width(_two_directions, {"W": -0.5, "x": 0.0, "y": 0.0}), 0.5,
                       "(Wx).(Wy), x and y independent: one W along two directions overlaps by x.y, "
                       "an incoherent sum: sqrt(n) (bug: n)"),
    "zdot-other-centered": (width(_zdot_other_centered, {"W": -0.5, "V": -0.5, "x": 0.0, "y": 0.0}), 0.5,
                            "(W^T (tanh(Wx) * Vy)).x: the direct pairing leaves sum_i tanh'(h_i)(Vy)_i, "
                            "centered in V, so sqrt(n)/n per entry, and x.x n: sqrt(n) (bug: n)"),
    "batch-weak": (width(_batch_weak, {"W": -0.5, "U": -0.5, "x": 0.0, "y": 0.0, "s": -0.5}), 0.5,
                   "sum a tanh(Uy + s a), a = Wx, s = n^-1/2: the mean of a tanh(...) is s per entry "
                   "(n s = sqrt(n)), the rest is centered in W (sqrt(n)) (bug: n)"),
    "two-partners": (width(_two_partners, {"W": -0.5, "V": -0.5, "U": -0.5, "x": 0.0, "y": 0.0, "z": 0.0, "s": -0.5}),
                     0.5,
                     "sum h c tanh(h + s c + Uz): a mean needs both W and V, at most the weaker "
                     "dependence s = n^-1/2, so sqrt(n) (bug: n)"),
    "norm-division": (width(_norm_division, {"E": 0.0}), 0.5,
                      "sum of x / rms(x) over a [4, n] Gaussian: the norm depends on x's entries only "
                      "through the row's sum, the quotient stays centered: sqrt(n) (bug: n)"),
    "adam-like": (width(_adam_like, {"W": -0.5, "x": 0.0, "eps": 0.0}), 0.5,
                  "sum m / sqrt(m^2) = sum sign(m): the sign is odd, so n centered entries sum to sqrt(n)"),
    "outer-map-matmat": (width(_outer_map_matmat, {"W": -0.5, "u": 0.0, "v": 0.0, "x": 0.0}), "refused",
                         "sum (sign(u v^T) W x)^2: the outer map's centered part meets W as a random walk, entries of "
                         "order one, n^2 in truth; with no rule for an outer map against an initial matrix it is "
                         "refused (bug: read as exactly zero)"),
    "sparse-scatter": (sized("E", 16, _sparse_scatter, {}), "refused",
                       "sum_e s_e w_e with s the scatter of k values into E slots the data picks (top-k's are refused "
                       "at "
                       "top_k): k terms, order one, but a record of "
                       "entry scales reads s as dense (E^1/2), and a sparse record's division by another (Adam's "
                       "moments) is dense again, so it is refused (bug: top-k routing over E read as E^1)"),
    "two-matrices-tie": (width(_two_matrices, {"A": -0.5, "B": -0.5, "x": 0.0}), "refused",
                         "sum (A^T (B + A) x) x: A^T A x pairs with x, n, but a record with one initial matrix keeps B "
                         "(the first operand) and reads n^1/2, A's if the operands swap, so a tie is refused"),
    "dslice-index": (sized("n", N0, _dslice_index, {"x": 0.0}), 0.5,
                     "sum of n entries of a centered x from a data index: n^1/2 (bug: n, the index joined into the "
                     "value)"),
    "fori-stacked": (width(_fori_stacked, {"W": -0.5, "x": 0.0}), 1.0,
                     "|h|^2 after three tanh layers W[l] read in a fori loop: n (bug: n^6, the loop counter joined "
                     "into W[l])"),
    "max-matrix": (width(_max_matrix, {"W": -0.5}), -0.5,
                   "max of n^2 entries of n^-1/2: n^-1/2 up to a log (bug: an exact zero, a matrix's empty s field)"),
    "max-fixed-axis": (width(_max_fixed_axis, {"X": 0.0}), 1.0,
                       "sum over n of the max of 4 centered draws, mean 1.03: n (bug: n^1/2, the input's absent mean "
                       "kept)"),
    "pow-float-odd": (width(_pow_float, {"x": 0.0}), 0.5,
                      "sum x ** 3.0 is odd: n^1/2 (bug: n, a float literal read as an even power)"),
    "rows-of-leaf": (width(_rows_of_leaf, {"X": 0.0}), 0.5,
                     "X[0] . X[1], the rows of one (2, n) leaf independent: n^1/2 (bug: n, the leaf one Gaussian)"),
    "abs-chain-grad": (width(_abs_chain_grad, {"x": 0.0}), 1.0,
                       "x . grad sum sqrt|x| = sum sqrt|x| / 2, even in x: n, autodiff writing |x|'s derivative as a "
                       "select of g and -g by x >= 0, the cases times their steps (bug: n^1/2)"),
    "softplus-grad": (width(_softplus_grad, {"x": -0.5}), 0.0,
                      "x . grad sum softplus(x) = sum sigmoid(x) x for x of n^-1/2: order one, the NaN check x != x in "
                      "logaddexp decided (bug: n^1/2)"),
    "rows-negative-index": (width(_rows_negative_index, {"X": 0.0}), 0.5,
                            "X[0] . X[-1], the last row read at a start JAX computes from literals: n^1/2 (bug: n, the "
                            "leaf left whole)"),
    "matrix-plus-transpose": (width(_w_plus_wt, {"W": -0.5, "x": 0.0}), "refused",
                              "((W + W^T) x) . (W^T x): one record keeps one orientation, so it is refused (bug: "
                              "n^1/2, "
                              "truth n)"),
    "indicator-sum": (width(_indicator_sum, {"x": 0.0}), 1.0,
                      "sum of (x > 0) over n, an indicator with mean 1/2: n (bug: order one, the sum of a predicate)"),
    "indicator-count": (width(_indicator_count, {"x": 0.0}), 1.0,
                        "count of x > 0 over booleans: n (bug: order one, integer bookkeeping)"),
    "masked-mean": (width(_masked_mean, {"x": 0.0, "y": 0.0}), 0.0,
                    "sum(mask y^2) / sum(mask): order one (bug: n, the denominator read at order one)"),
    "one-hot-pick": (sized("n", N0, _one_hot_pick, {"x": 0.0}), "refused",
                     "one_hot(t, n) * x over n classes: the pick x[t] is of order one, but in a training program its "
                     "gradient puts spikes of order one over a background of 1/n (a cross-entropy's p - one_hot(y)), "
                     "which one scale per entry cannot tell apart, so a one-hot over a growing axis in a product is "
                     "refused"),
    "log-scale-free": (width(_log_sumsq, {"x": 0.0}), 0.0,
                       "log of |x|^2 ~ n: log n, order one up to a log (bug: n, the logarithm at its input's scale)"),
    "log-near-one": (width(_log_near_one, {"x": -1.0}), -0.5,
                     "sum log(1 + x), x ~ 1/n centered: the linear term, n^-1/2 (bug: n, log(1 + x) of order one)"),
    "exp-minus-linear": (width(_exp_minus_linear, {"l": 0.0}), 1.0,
                         "sum exp(l) - 1 - l, mean E[l^2]/2 + ... per entry: n (bug: n^1/2, expm1 without its mean)"),
    "maximum-both": (width(_maximum_both, {"x": 0.0, "y": 0.0}), 1.0,
                     "sum max(x, y) y, E[max(x, y) y] = 1/2: n (bug: n^1/2, the maximum following x alone)"),
    "compare-both": (width(_compare_both, {"x": 0.0, "y": 0.0}), 1.0,
                     "sum where(x > y, y, 0), E[1(x > y) y] = -0.28: n (bug: n^1/2, the step in x alone)"),
    "masked-loss-context": (sized("S", 16, _masked_lm, {}), 0.0,
                            "a masked mean loss over S tokens after one SGD step: order one (bug: S^4.5)"),
    "and-where": (width(_and_where, {"x": 0.0, "y": 0.0}), 1.0,
                  "sum where((x > 0) & (y > 0), x, 0), E = 0.2 per entry: n (bug: n^1/2, the and read as a constant)"),
    "not-where": (width(_not_where, {"x": 0.0}), 1.0,
                  "sum where(~(x > 0), x, 0), E = -0.4 per entry: n (bug: n^1/2, the not read as a constant)"),
    "band-refused": (sized("S", 16, _band_attention, {}), "refused",
                     "sliding-window attention over S, (j <= i) & (i - j < w): each query sees w keys, a band the "
                     "calculus does not size, so it is refused (bug: read as no mask, order one where the truth is S)"),
    "knot-interval-refused": (sized("G", 16, _knot_interval, {}), "refused",
                              "a B-spline's knot interval (x >= t_g) & (x < t_(g+1)) over a grid of G knots: a band "
                              "the calculus does not size, refused as sliding-window attention is (bug: read as "
                              "dense, G^-3/4 where it is G^-1)"),
    "einsum-row-norm": (width(_einsum_row_norm, {"W": -0.5}), 1.0,
                        "einsum('ij,ij->i', W, W) summed, n rows of norm 1: n, as sum(W * W, axis=1) (bug: refused)"),
    "where-broadcast": (width(_where_broadcast, {"x": 0.0}), 1.0,
                        "sum where((x > 0)[:, None], x, 0) over n x 4, E = 0.4 per entry: n (bug: n^1/2, the mask's "
                        "step lost when broadcast)"),
    "mask-concat-where": (width(_mask_concat_where, {"x": 0.0, "y": 0.0}), 1.0,
                          "where(concat(x > 0, y > 0), concat(x, y), 0), a relu over 2n entries: n (bug: n^1/2, the "
                          "concatenated mask's step lost)"),
    "int-sign": (width(_int_sign, {"x": 0.0}), 0.5,
                 "sum where(x > 0, 1, -1) over integers, sign(x): n^1/2 (bug: n, integer bookkeeping)"),
    "sign-times-x": (width(_sign_times_x, {"x": 0.0}), 1.0,
                     "sum where(x > 0, 1.0, -1.0) x = sum |x|: n (bug: n^1/2, a constant select)"),
    "mask-times-small": (width(_mask_times(-0.5), {"x": -0.5}), 0.5,
                         "sum (x > 0) x for x of n^-1/2, a ReLU written with a mask: n^1/2, the step's dependences "
                         "being x's over x's scale (bug: n^0, x's own)"),
    "mask-times-large": (width(_mask_times(0.5), {"x": 0.5}), 1.5,
                         "the same for x of n^1/2: n^1.5 (bug: n^2)"),
    "normal-draw-sum": (width(_draw_sum(lambda k, n: jax.random.normal(k, (n,))), {"c": 0.0}), 0.5,
                        "the sum of n draws of jax.random.normal: n^1/2 (bug: n, the bits' mean kept through 2u - 1)"),
    "uniform-symmetric-sum": (width(_draw_sum(lambda k, n: jax.random.uniform(k, (n,), minval=-1.0, maxval=1.0)),
                                    {"c": 0.0}), 0.5, "the sum of n draws of uniform(-1, 1): n^1/2 (bug: n)"),
    "normal-matrix-draw-sum": (width(_draw_sum(lambda k, n: jax.random.normal(k, (n, n))), {"c": 0.0}), 1.0,
                               "the sum of an n x n matrix the program draws: n, measured 0.94 (bug: n^2, a draw "
                               "along two scaled axes read as one number of order one)"),
    "normal-matrix-draw-product": (width(_draw_product, {"x": 0.0}), 1.0,
                                   "the sum of D x for an n x n matrix D the program draws: n, measured 0.94 (bug: "
                                   "n^1.5), the draw a matrix of its own as a random constant is"),
    "normal-cube-draw": (width(_draw_sum(lambda k, n: jax.random.normal(k, (n, n, n))), {"c": 0.0}), "refused",
                         "the sum of an n x n x n draw, n^1.5, which no record of two axes holds (bug: n^0.5, an axis "
                         "dropped)"),
    "uniform-scaled-sum": (width(_uniform_scaled, {"x": 0.0}), 0.0,
                           "the sum of u x with u uniform over [-n^-1/2, n^-1/2]: n^0, measured 0.04 (bug: n^1/2, the "
                           "draw read at order one whatever its interval)"),
    "loop-draws-nested-refused": (sized("T", 4, _nested_draws, {"g": 0.0}), "refused",
                                  "a draw made afresh at each step of an inner loop over a growing length and the "
                                  "same at each step of the outer one: T^3/2, measured 1.54 (bug: T, read afresh at "
                                  "every step of both)"),
    "noise-fresh-steps": (sized("n", N0, _noise_steps("fresh"), {"W0": 0.0, "W1": -0.5, "w": -1.0}),
                          ("origin", "draw#", 0.0),
                          "noise drawn afresh at each training step is an origin of its own, at its scale under µP "
                          "with sigma n^0, and its product with the next layer's learned change, which meets it only "
                          "incoherently, no term (bug: that product a term n^-1/2 short, so the answer grew the "
                          "noise as n^1/2; and before it, the draw read as one array at every training step)"),
    "noise-same-steps": (sized("n", N0, _noise_steps("same"), {"W0": 0.0, "W1": -0.5, "w": -1.0}),
                         ("term", "term:gt:dW:W1,draw#0", 0.0),
                         "the same noise at every training step, from one key, is read alike by every step: the next "
                         "layer's change, learned with it, meets it at its scale"),
    "draw-input-data": (sized("n", N0, _draw_input, {"w": -1.0}),
                        ("term", "term:integer_pow:dW:w,draw#0", float("nan")),
                        "an input drawn afresh along the width at each step meets the readout's learned change only "
                        "incoherently: their product, summed over the width, is no term (once kept as a requirement "
                        "n^-1/2 short, which training does not support: fresh inputs and a constant target leave the "
                        "readout nothing to learn); the evaluation's batch, drawn once after training, is an origin "
                        "of its own too, which no training step read"),
    "noise-dropout-sum": (sized("n", N0, _noise_steps("dropout"), {"W0": 0.0, "W1": -0.5, "w": -1.0}),
                          ("origin", "draw#", 0.0),
                          "Gaussian dropout written as a sum, h + sigma h xi, reads as h (1 + sigma xi) does: the next "
                          "layer's learned change meets h xi only incoherently, no term (bug: that product a term "
                          "n^-1/2 short, so the answer grew the noise as n^1/4 and moved four rates)"),
    "noise-learned-scale": (sized("n", N0, _noise_steps("scale"), {"W0": 0.0, "W1": -0.5, "w": -1.0, "s": 0.0}),
                            ("term", "term:gt:dW:W1,draw#0,init:s", float("nan")),
                            "a learned noise scale, s xi: the next layer's learned change meets s xi only "
                            "incoherently, no term (bug: a term n^-1/2 short, the draw taken for noise only where "
                            "coefficients alone multiply it, so the answer grew s as n^1/2)"),
    "noise-learned-scale-own": (sized("n", N0, _noise_steps("scale"), {"W0": 0.0, "W1": -0.5, "w": -1.0, "s": 0.0}),
                                ("term", "term:gt:dW:s,draw#0,init:W1", 0.0),
                                "s's own learned change times the noise, met by the next layer's initial weights, is a "
                                "term at its scale, as the noise's own is: it pins s's rate"),
    "noise-two-phases": (sized("n", N0, _noise_steps("phases"), {"W0": 0.0, "W1": -0.5, "w": -1.0}),
                         ("term", "term:gt:dW:W1", float("nan")),
                         "two scans of training, the second from the first's parameters: the second trains them on, so "
                         "its fresh noise is an origin of its own that the learned change meets only incoherently, no "
                         "term (bug: the second scan read as no training and its noise as data, whose product with the "
                         "second layer's learned change was a term n^-1/2 short)"),
    "noise-vjp": (sized("n", N0, _noise_steps("vjp"), {"W0": 0.0, "W1": -0.5, "w": -1.0}),
                  ("term", "term:gt:dW:W1", float("nan")),
                  "fresh noise in a training loop whose gradient jax.vjp takes, which leaves no mark: the loop carries "
                  "the parameters, so it trains and the noise is an origin of its own (bug: noise read as data, the "
                  "second layer's learned change times it a term n^-1/2 short, answered with sigma n^1/2)"),
    "noise-pre": (sized("n", N0, _noise_steps("pre"), {"W0": 0.0, "W1": -0.5, "w": -1.0}),
                  ("term", "term:gt:dW:W1", float("nan")),
                  "fresh noise with a jax.grad made before the trace, as a script makes it once: the loop carries the "
                  "parameters, so it trains (bug: as noise-vjp)"),
    "noise-clip": (sized("n", N0, _noise_steps("clip"), {"W0": 0.0, "W1": -0.5, "w": -1.0}),
                   ("deficit", 0.0),
                   "fresh noise clipped to [-2, 2], a centered function of the draw alone: fresh noise too, which the "
                   "next layer's learned change meets only incoherently (bug: clip's label taken for no noise, a "
                   "term n^-1/2 short, answered with sigma n^1/2)"),
    "noise-nnet": (sized("n", N0, _noise_steps("nnet"), {"W0": 0.0, "W1": -0.5, "w": -1.0}),
                   ("deficit", 0.0),
                   "NoisyNet's noise function sgn(xi) |xi|^1/2, centered: fresh noise too (bug: as noise-clip)"),
    "noise-quad": (sized("n", N0, _noise_quad, {"W0": 0.0, "W2": 0.0, "w": -1.0}),
                   ("term", "term:integer_pow:dW:w,draw#0^2.0", 0.0),
                   "(h + sigma xi)(g + sigma xi) read out: sigma^2 xi^2 has a mean, which the readout's learned change "
                   "meets coherently, a term at its scale (bug: dropped as noise, an even power taken for a centered "
                   "draw)"),
    "complex-refused": (width(_complex_rope, {"a": 0.0, "x": 0.0}), "refused",
                        "a rotation written with complex numbers is refused by name (bug: a TypeError)"),
    "complex-literal-refused": (width(_complex_literal, {"x": 0.0}), "refused",
                                "a complex literal is refused by name where it is read (bug: a TypeError)"),
    "fft-refused": (width(_fft_power, {"x": 0.0}), "refused",
                    "sum |fft(x)|^2 is refused by name (bug: a complex output read as integer bookkeeping, n^1 where "
                    "Parseval gives n^2)"),
    "noise-eval": (sized("n", N0, _noise_steps("eval"), {"W0": 0.0, "W1": -0.5, "w": -1.0}), ("deficit", 0.0),
                   "the loss read after training with noise from a key no training step reads: the trained change was "
                   "learned without that draw, which it meets only incoherently, as a fresh draw (bug: read as data, "
                   "the trained change times it kept as a term n^-1/2 short)"),
    "noise-eval-loop": (sized("n", N0, _noise_steps("evalloop"), {"W0": 0.0, "W1": -0.5, "w": -1.0}), ("deficit", 0.0),
                        "the loss read after training at each of 2 steps of an evaluation loop, each drawing from one "
                        "key no training step reads: one array, an origin of its own at both steps (bug: the second "
                        "evaluation read as data, the trained change times it kept as a term n^-1/2 short)"),
    "noise-eval-jit-twice": (sized("n", N0, _noise_steps("evaltwice"), {"W0": 0.0, "W1": -0.5, "w": -1.0}),
                             ("deficit", 0.0),
                             "two evaluation batches through one jitted helper, each drawing from one key no training "
                             "step reads: one array, an origin of its own at both calls (bug: as noise-eval-loop)"),
    "noise-eval-before": (sized("n", N0, _noise_steps("evalpre"), {"W0": 0.0, "W1": -0.5, "w": -1.0}),
                          ("deficit", 0.0),
                          "noise drawn before training from a key of its own and read only by the evaluation after it: "
                          "no training step reads it, so the trained change meets it only incoherently (bug: read as "
                          "data, a term n^-1/2 short)"),
    "noise-fn-same-steps": (sized("n", N0, _noise_steps("samef"), {"W0": 0.0, "W1": -0.5, "w": -1.0}),
                            ("term", "term:gt:dW:W1,tanh#2", 0.0),
                            "tanh of the same draw at every training step, computed in the step: the next layer's "
                            "change, learned with it, depends on it and meets it at its scale (bug: dropped, the "
                            "function of the draw an origin no loop read alike)"),
    "noise-xs-same": (sized("n", N0, _noise_steps("xssame"), {"W0": 0.0, "W1": -0.5, "w": -1.0}),
                      ("term", "term:gt:dW:W1,draw#0", 0.0),
                      "one draw broadcast along the steps and scanned over, the same array at every step: the next "
                      "layer's change meets it at its scale (bug: dropped, a draw reaching the loop as a stacked "
                      "input)"),
    "noise-carried": (sized("n", N0, _noise_steps("carried"), {"W0": 0.0, "W1": -0.5, "w": -1.0}),
                      ("ctx", "outcome", None, True),
                      "each step's noise drawn in the step before and carried: a new array at every step, and the "
                      "steady state's levels read a draw by its instruction, so training settles (bug: unsettled, "
                      "each repeat's draw another origin in the carry's levels)"),
    "noise-first-step": (sized("n", N0, _noise_steps("step0"), {"W0": 0.0, "W1": -0.5, "w": -1.0}),
                         ("term", "term:max:dW:W1,draw#0", 0.0),
                         "fresh noise at each step and the loss read at the end with the first step's draw: the change "
                         "that step learned depends on it and meets it at its scale (bug: dropped, a draw read at one "
                         "step only)"),
    "noise-metric": (sized("n", N0, _noise_steps("metric"), {"W0": 0.0, "W1": -0.5, "w": -1.0}), ("deficit", 0.0),
                     "a validation loss on a draw no gradient reads, summed in a carry over the steps and read at the "
                     "end: the change, learned without it, meets it only incoherently (bug: a term n^-1/2 short, the "
                     "draw read alike by the loop)"),
    "noise-where-sign": (sized("n", N0, _noise_steps("wsign"), {"W0": 0.0, "W1": -0.5, "w": -1.0}), ("deficit", 0.0),
                         "fresh noise written as a random sign, where(xi > 0, 1, -1): the next layer's change, learned "
                         "without it, meets it only incoherently, as sgn(xi) (bug: kept as a term n^-1/2 short, the "
                         "select's label no draw's)"),
    "noise-plus-random": (sized("n", N0, _noise_steps("plusr"), {"W0": 0.0, "W1": -0.5, "w": -1.0}),
                          ("term", "term:gt:dW:W1,tanh#1", 0.0),
                          "tanh(xi + r), fresh xi and r a random array the program closes over: the change, learned "
                          "with r, covaries with tanh's part that r fixes and meets it at its scale"),
    "rf-same-features": (sized("n", N0, _random_features("key"), {"w": -1.0}),
                         ("term", "term:integer_pow:dW:w,sin#1", 0.0),
                         "random features sin(x W_r^T) of one draw at every step: the readout's change, learned on "
                         "them, meets them at its scale (bug: dropped, the features read as a draw of their own)"),
    "rf-first-step": (sized("n", N0, _random_features("fresh"), {"w": -1.0}),
                      ("term", "term:integer_pow:dW:w,sin#6", 0.0),
                      "random features of a draw made afresh at each step, and the loss read at the end with the "
                      "first step's: the readout's change learned at that step meets them at its scale, the other "
                      "steps' features only incoherently (bug: dropped)"),
    "rf-frozen-matrix": (sized("n", N0, _frozen_features, {"W0": 0.0, "W1": -0.5, "w": -1.0}),
                         ("term", "term:integer_pow:dW:w,tanh#9", 0.0),
                         "a frozen backbone's features tanh(relu(x W0^T) W1^T + sigma xi), fresh noise at each "
                         "step: the readout's change, learned on them, meets their data part at its scale (bug: "
                         "dropped, W1's Z-hat on one input a new Gaussian at each step)"),
    "noise-through-matrix": (sized("n", N0, _noise_through_matrix, {"W0": 0.0, "W1": -0.5}), ("deficit", 0.0),
                             "fresh noise reaching the zero readout's change only through W1's initial matrix: met "
                             "only incoherently, no term (bug: kept a term n^-1/2 short, the noise's Z-hat holding "
                             "no draw's Gaussian)"),
    "rf-maclaurin": (sized("n", N0, _maclaurin, {"w": -1.0}), ("term", "term:integer_pow:dW:w,draw#0,draw#1", 0.0),
                     "random Maclaurin features (x W1^T)(x W2^T), computed once: the readout's change, learned on "
                     "them, meets them at its scale (bug: dropped, a product of centered draws with no mean slope)"),
    "const-transposed": (sized("n", N0, _transposed_constant, {"w": -1.0}), 0.0,
                         "a closed-over numpy matrix transposed at each use (R.T): one random matrix, so the "
                         "readout's change meets the features it was learned on at its scale (bug: n^-1/2)"),
    "slot-noise-fresh": (sized("S", N0, _slot_noise("fresh"), {"P": -0.5, "w": -0.5}), 0.5,
                         "per-position noise drawn afresh at each training step in a scan over the context: a "
                         "learned table's change against it sums as S^1/2 (bug: S, one Gaussian at every step)"),
    "slot-noise-same": (sized("S", N0, _slot_noise("same"), {"P": -0.5, "w": -0.5}), 1.0,
                        "per-position noise drawn from one key at every training step: the table's change, learned "
                        "with it, covaries with it, so their sum grows as S (ctx-noise-same checks the term itself)"),
    "ctx-noise-same": (sized("S", 16, _ctx_same_noise(False), {"w": 0.0}), ("term", "term:tanh:dW:P,draw#0", 0.0),
                       "per-position noise from one key at every step, drawn in a scan over the context: the table's "
                       "change, learned on it, meets it at tanh's input at its scale (bug: dropped in a parity "
                       "analysis)"),
    "noise-same-low": (sized("n", N0, _same_noise_low, {"W0": 0.0}),
                       ("term", "term:integer_pow:dW:w,draw#0", -1.5),
                       "the same noise at every step, sigma written n^-1: the readout's change, learned on it, meets "
                       "it at every level, n^-3/2 short here (bug: dropped below n^-1/2)"),
    "noise-weight-dot": (sized("n", N0, _weight_noise("dot"), {"W0": 0.0, "W1": -0.5}), ("deficit", 0.0),
                         "fresh multiplicative noise on a zero-started readout's weights, (w (1 + sigma xi)) . h: "
                         "the change times the fresh draw meets h only incoherently, no term (bug: kept n^-1/2 short, "
                         "the draw in the learned operand untested)"),
    "noise-weight-sum": (sized("n", N0, _weight_noise("sum"), {"W0": 0.0, "W1": -0.5}), ("deficit", 0.0),
                         "the same written as jnp.sum(w (1 + sigma xi) h, -1): no term, as the dot spelling"),
    "noise-cumsum": (sized("n", N0, _noise_cumsum, {"W0": 0.0, "W1": -0.5}), ("deficit", 0.0),
                     "fresh noise added as its prefix sums along the width: met only incoherently, no term (bug: "
                     "kept, the draw seen through a slot view)"),
    "noise-wn-fresh": (sized("n", N0, _noise_into_matrix("wn"), {"W0": 0.0, "V": 0.0, "g1": 0.0, "w": -1.0}),
                       ("term", "term:gt:dW:V,draw#0", float("nan")),
                       "fresh noise into a weight-normalized layer, relu(z (g V / |V_i|)^T): V's change, made of its "
                       "initial matrix scaled along its rows by learned factors, meets the step's draw only "
                       "incoherently, no term (bug: kept n^-1/2 short, a named matrix taken to covary with "
                       "everything)"),
    "noise-masked-matrix": (sized("n", N0, _noise_into_matrix("mask"), {"W0": 0.0, "W1": -0.5, "w": -1.0}),
                            ("term", "term:gt:dW:W1,draw#0", float("nan")),
                            "fresh noise into z @ (W1 * R), R a random matrix the program closes over: W1's change "
                            "times R meets the step's draw only incoherently, no term (bug: kept n^-1/2 short, an "
                            "entrywise product of matrices taken to covary with everything)"),
    "noise-readout-sum-div": (sized("n", N0, _noise_steps("sum-div"), {"W0": 0.0, "W1": -0.5, "w": -1.0}),
                              ("term", "term:integer_pow:dW:w,draw#0", float("nan")),
                              "noise-readout-sum with the product halved before the sum: no term (bug: kept n^-1/2 "
                              "short, a quotient by a literal passing no product's operands on)"),
    "noise-readout-sum-where": (sized("n", N0, _noise_steps("sum-where"), {"W0": 0.0, "W1": -0.5, "w": -1.0}),
                                ("term", "term:integer_pow:dW:w,draw#0", float("nan")),
                                "noise-readout-sum with the product masked by a datum, where(m > 1/2, product, 0): no "
                                "term (bug: kept, a select's case passing no operands on)"),
    "noise-readout-sum-T": (sized("n", N0, _noise_steps("sum-T"), {"W0": 0.0, "W1": -0.5, "w": -1.0}),
                            ("term", "term:integer_pow:dW:w,draw#0", float("nan")),
                            "noise-readout-sum with the product transposed and summed over its first axis: no term "
                            "(bug: kept, a moved copy dropping the operands)"),
    "noise-readout-sum-rev": (sized("n", N0, _noise_steps("sum-rev"), {"W0": 0.0, "W1": -0.5, "w": -1.0}),
                              ("term", "term:integer_pow:dW:w,draw#0", float("nan")),
                              "noise-readout-sum with the product reversed along the width: no term (bug: kept)"),
    "noise-uniform-param-same": (sized("n", N0, _noise_steps("unif-s"), {"W0": 0.0, "W1": -0.5, "w": -1.0}),
                                 ("term", "term:gt:dW:W1,draw#0", 0.0),
                                 "uniform noise on [-s, s] from one key at every step, s a learned scalar: one array "
                                 "at every step, as the key is, which the next layer's change meets at its scale (bug: "
                                 "dropped, a new array at each step where the sampler read a changing bound)"),
    "draw-fixed-sum-beside-scan": (sized("S", N0, _draw_beside_scan(True), {"s": 0.0}), 0.5,
                                   "draw-beside-scan with the draw (S x 4) summed over its fixed axis: S^1/2, "
                                   "measured 0.46 (reads S: the fixed-axis sum drops its input's parity)"),
    "ctx-noise-same-fixed-sum": (sized("S", 16, _ctx_same_noise(True), {"w": 0.0}),
                                 ("term", "term:tanh:dW:P,draw#0", 0.0),
                                 "ctx-noise-same with the table read as P.sum(-1) over a fixed axis: the term at its "
                                 "scale, as P[..., 0] + P[..., 1] reads, measured flat (dropped)"),
    "per-example-noise-same": (sized("n", N0, _per_example_noise("vmap"), {"W0": 0.0}), ("origin", "draw#", 0.0),
                               "the same noise on a zero-started readout, its gradient per example under vmap and "
                               "averaged: the change, learned with the noise, meets it at its scale, as the gradient "
                               "of the mean loss reads, measured flat (dropped)"),
    "per-example-noise-same-grad": (sized("n", N0, _per_example_noise("grad"), {"W0": 0.0}), ("origin", "draw#", 0.0),
                                    "per-example-noise-same's update written as the gradient of the batch's mean loss"),
    "const-reshaped": (sized("n", N0, _const_reshaped, {"s": 0.0}), 1.0,
                       "a closed-over numpy r (n x 8) beside its copy r.reshape(1, n, 8): one random array, sum (s "
                       "r)(s r2)_0 ~ n (bug: n^1/2, the copy read as another random array)"),
    "const-positive-square": (sized("n", N0, _const_positive("square"), {"s": 0.0}), 1.0,
                              "a closed-over table r ** 2 of a random r, made in numpy, summed: n (bug: n^1/2, its "
                              "mean 1 below its spread 2^1/2 read as centered)"),
    "const-positive-exp": (sized("n", N0, _const_positive("exp"), {"s": 0.0}), 1.0,
                           "the same with exp(r), mean e^1/2 below its spread: n (bug: n^1/2)"),
    "const-positive-relu": (sized("n", N0, _const_positive("relu"), {"s": 0.0}), 1.0,
                            "the same with relu(r), whose exact zeros mark it a table already: n"),
    "const-transposed-rows": (sized("n", N0, _const_transposed_rows, {"v": 0.0}), 1.0,
                              "a closed-over numpy R (n x 8) beside its transpose: one random array, |R v|^2 ~ n "
                              "(bug: n^1/2)"),
    "draw-beside-scan": (sized("S", N0, _draw_beside_scan(False), {"s": 0.0}), 0.5,
                         "a draw over the context summed against a datum beside an unrelated scan: S^1/2 (bug: S, "
                         "the draw read even in a parity analysis)"),
    "noise-between-phases": (sized("n", N0, _noise_steps("between"), {"W0": 0.0, "W1": -0.5, "w": -1.0}),
                             ("term", "term:gt:dW:W1,draw#0", 0.0),
                             "noise drawn between two phases of training and added at every step of the second: that "
                             "phase reads it alike at every step, so its change, learned with it, meets it at its "
                             "scale "
                             "(bug: dropped as noise no training read)"),
    "uniform-split-scan": (width(_uniform_reads("split"), {"W": 0.0}), 1.0,
                           "a centered uniform whose sampler partial evaluation splits under jax.grad through a scan, "
                           "the split call handed the interval's width: sqrt(n) sum(u_0), n, measured 0.94 (bug: "
                           "n^1.5, "
                           "the width taken for the upper bound)"),
    "uniform-param-bound": (width(_uniform_reads("param"), {"w": 0.0, "b": 0.0}), 0.5,
                            "a sum of n uniforms on [-b, b) with b a parameter: centered, n^1/2, measured 0.49 (bug: "
                            "n, the bounds' values unknown)"),
    "noise-cliphp": (sized("n", N0, _noise_steps("cliphp"), {"W0": 0.0, "W1": -0.5, "w": -1.0}),
                     ("deficit", 0.0),
                     "fresh noise clipped to [-c, c] with c a hyperparameter: a coefficient beside the draw, so the "
                     "clip is fresh noise as the literal clip is (bug: c's part taken for no draw, the next layer's "
                     "learned change times the clipped noise kept as a term n^-1/2 short)"),
    "noise-scan": (sized("n", N0, _noise_scan, {"W0": 0.0, "W1": -0.5, "w": -1.0}), ("deficit", 0.0),
                   "fresh noise in a scan over layers that jax.grad differentiates, whose sampler partial evaluation "
                   "splits into a call with no inputs (its constants) beside the one that reads the key: µP meets "
                   "(bug: an IndexError on the call with no inputs)"),
    "free-unseen-symmetry": (sized("n", N0, _wn_nogain, {"V0": 0.0, "w": -1.0}), ("free",),
                             "the ranges' free directions stand orthogonal to V's scale, the program's one exact "
                             "symmetry, which no first-use output sees (bug: the symmetry itself followed as ranges "
                             "[-inf, +inf] for init:V0, eps/V0 and lr/V0 where rounding made a reading look as if it "
                             "saw it)"),
    "loop-from-parameter": (sized("S", N0, _ema_ctx_param, {"U": 0.0, "c0": 0.0, "w": 0.0}),
                            ("ctx", "over_steps", False),
                            "a loop over the context that starts from a learned vector and computes no gradient is no "
                            "training: no notice that the size is the number of training steps (bug: the notice)"),
    "noise-readout-sum": (sized("n", N0, _noise_steps("sum"), {"W0": 0.0, "W1": -0.5, "w": -1.0}),
                          ("term", "term:integer_pow:dW:w,draw#0", float("nan")),
                          "noise added to the last hidden layer and read out by a sum, sum(w (h + sigma xi)): the "
                          "readout's learned change times the noise, summed over the width, is no term, as w @ (h + "
                          "sigma xi)'s is"),
    "draw-fixed-axis": (sized("n", N0, _drawn_fixed, {"W0": 0.0, "W1": -0.5, "w": -1.0}),
                        ("term", "term:max:dW:W0", 0.0),
                        "inputs drawn afresh along fixed axes (4 x 8) at each step are data: the first layer's learned "
                        "change meets them as any input, its term pinning the first layer's rate (bug: no term, the "
                        "draw taken for noise, the rate free below µP's)"),
    "loop-draws-jit-key": (sized("T", 4, _key_handed("jit"), {"g": 0.0}), 1.0,
                           "a jitted step that hands its key back, which JAX keeps as a call, draws one array at "
                           "every step: T, measured 1.00 (bug: T^1/2, the key read as changing)"),
    "loop-draws-const-key": (sized("T", 4, _key_handed("const"), {"g": 0.0}), 1.0,
                             "a step that replaces its key by PRNGKey(0) draws one array from the second step on: T, "
                             "measured 1.03 (bug: T^1/2)"),
    "loop-draws-two-scans": (sized("T", 4, _key_handed("two"), {"g": 0.0}), 0.5,
                             "two scans of one body that splits its key, the second from the first's key: each "
                             "step's draw its own, T^1/2, measured 0.44 (bug: T, the second loop's draws taken for "
                             "the first's)"),
    "draw-after-loop-same-key": (width(_key_reused("after"), {"x": 0.0}), 1.0,
                                 "a draw from one key in a loop and again after it is one array: 3 |z|^2, n, measured "
                                 "1.00 (bug: n^1/2, two arrays)"),
    "draw-helper-same-key": (width(_key_reused("helper"), {"x": 0.0}), 1.0,
                             "a draw from one key in a jitted helper and directly is one array: |z|^2, n, measured "
                             "1.00 (bug: n^1/2)"),
    "train-loops-draw-apart": (width(_key_reused("train"), {"x": 0.0}), 0.5,
                               "two training loops of one step function, the second from the first's key, draw apart: "
                               "sum_t z1_t . z2_t, n^1/2, measured 0.54 (bug: n, the steady state's step from the "
                               "first "
                               "key handing the second loop a key the first had split)"),
    "matrix-draw-after-loop": (width(_key_reused("matrix"), {"x": 0.0}), 2.0,
                               "a matrix drawn from one key in a loop and again after it is one matrix: |D x|^2, n^2, "
                               "measured 2.00 (bug: n^1.5)"),
    "matrix-draw-steps-same": (width(_draw_steps(False), {"x": 0.0}), 2.0,
                               "a matrix drawn from one key at each of a fixed-length loop's steps is one matrix: "
                               "|D x|^2, n^2, measured 2.00 (bug: n^1.5, a new matrix at each step)"),
    "matrix-draw-steps-fresh": (width(_draw_steps(True), {"x": 0.0}), 1.5,
                                "a matrix drawn from each step's own key is a new one at each step: D_t x . D_t+1 x, "
                                "n^1.5"),
    "normal-draw-in-loss": (width(_draw_in_loss(lambda k, n: jax.random.normal(k, (n,))), {"w": 0.0}), 0.5,
                            "normal-draw-sum with the draw taken inside a differentiated loss: n^1/2 (bug: n, the "
                            "sampler inlined with the loss's calls and its bits' mean kept)"),
    "uniform-symmetric-draw-in-loss": (width(_draw_in_loss(lambda k, n: jax.random.uniform(k, (n,), minval=-1.0,
                                                                                         maxval=1.0)), {"w": 0.0}),
                                       0.5, "uniform-symmetric-sum drawn inside a differentiated loss: n^1/2 (bug: n)"),
    "static-arg": (width(_static_arg(2), {"w": 0.0}), 0.5,
                   "a differentiated loss that takes a Python int (a static size used in a reshape): its sum of 2 w "
                   "reads n^1/2 (bug: a TypeError, every argument traced)"),
    "static-arg-numpy": (width(_static_arg(np.int32(2)), {"w": 0.0}), 0.5,
                         "a differentiated loss that takes a numpy integer as a size: a constant, as a Python int is "
                         "(bug: a TypeError, every argument with a shape traced)"),
    "uniform-sum": (width(_draw_sum(lambda k, n: jax.random.uniform(k, (n,))), {"c": 0.0}), 1.0,
                    "the sum of n draws of uniform(0, 1), of mean 1/2: n"),
    "cos-even": (width(_cos_times_x, {"x": 0.0}), 0.5,
                 "sum cos(x) x, odd in x since cos is even: n^1/2 (bug: n, cos's slope read with a mean)"),
    "pow-float-grad": (width(_pow_float_grad, {"x": 0.0}), 0.5,
                       "x . grad sum x ** 3.0 = 3 sum x^3, odd: n^1/2, autodiff writing pow(x, 3.0 - 1.0) whose "
                       "exponent "
                       "is arithmetic of literals (bug: n, a transcendental's mean)"),
    "floor-large-mean": (width(_floor_large, {"x": 0.5}), 1.0,
                         "sum floor(x) for centered x of n^1/2: floor(x) = x - 1/2 on average, so n^1 (bug: n^1.5, "
                         "a mean at x's scale)"),
    "floor-times-small": (width(_floor_times_small, {"x": -0.5}), 0.5,
                          "sum floor(x) x for x of n^-1/2, floor(x) = -1 where x < 0, a step at zero: n^1/2 (bug: "
                          "n^0)"),
    "prefix-mask-refused": (width(_prefix_mask, {"x": 0.0}), "refused",
                            "where(arange(n) < 4, x^2, 0): four positions of n hold, so the sum is of order one; a "
                            "select of a value that varies by an indicator of vanishing density is refused (bug: n)"),
    "top-half": (width(_top_half, {"x": 0.0}), 1.0,
                 "the n/2 largest of n centered entries, mean 0.80: n (bug: n^1/2, the input's absent mean kept)"),
    "top-half-positions": (width(_top_half_positions, {"x": 0.0}), "refused",
                           "x at the positions of its n/2 largest: the positions of a growing k carry the selection, "
                           "which an integer tag does not, so their use is refused (bug: n^1/2)"),
    "cummax-fixed": (width(_cummax_fixed, {"X": 0.0}), 1.0,
                     "the running max over 4 columns at its end, mean 1.03: n (bug: n^1/2)"),
    "cumprod-fixed-refused": (width(_cumprod_fixed, {"X": 0.0}), "refused",
                              "cumprod over a fixed axis of values not near one multiplies entries one record cannot "
                              "tell apart (cumprod[:, 1] x0 x1 = x0^2 x1^2, mean 1: n), so it is refused (bug: n^1/2)"),
    "block-beside": (width(_block_beside, {"x": 0.0}), 1.0,
                     "n entries beside a block of 16, squared and summed: n (bug: log2(80/48) = 0.74, the axis "
                     "exponent unsnapped)"),
    "clamp-floor": (width(_clamp_floor, {"x": 0.0}), 1.0,
                    "sum clamp(x, -1, 1) (odd, n^1/2) + sum floor(3x) (a mean of order one, n): n (bug: refused)"),
    "relu-mean": (width(_relu_mean, {"W": -0.5, "x": 0.0}), 1.0, "sum relu(Wx): relu has a mean, n"),
    "clamp-keeps-input": (width(_clamp, {"W": -0.5, "x": 0.0}), 1.0,
                          "sum clip(z, -1, 1) z, z = Wx: every entry >= 0, n (bug: sqrt(n), the clamp read as "
                          "its bound, jnp.clip's max(lower, z), so it lost z's dependence)"),
    "scan-iid": (depth(_scan_iid, {"W": 0.0, "x": 0.0}), 0.5, "sum_l x W_l x over independent W_l: sqrt(L)"),
    "scan-shared": (depth(_scan_shared, {"W": 0.0, "x": 0.0}), 1.0, "sum_l x W x with one W: L"),
    "scan-past-50": (depth(_scan_shared, {"W": 0.0, "x": 30.0}), 61.0,
                     "sum_l x W x with one W and x at L^30: L^61, a carry past L^50 at the first pass of the loop's "
                     "reading (bug: IndexError, the growth test before there were two passes to compare)"),
    "key-carry": (sized("T", 4, _key_carry("split"), {"g": 0.0}), 1.0,
                  "a sum of T steps of g in a loop that carries a random key and splits it each step: T (bug: refused, "
                  "the key read as a carry that each step replaces)"),
    "loop-draws": (sized("T", 4, _key_carry("draws"), {"g": 0.0}), 0.5,
                   "a sum of T fresh centered draws, each from its step's key (fold_in): T^1/2 (bug: T, one draw for "
                   "every step)"),
    "loop-draws-split": (sized("T", 4, _key_carry("split-draws"), {"g": 0.0}), 0.5,
                         "a sum of T centered draws, each from the key split off the loop's carried key: T^1/2"),
    "loop-draws-data": (sized("T", 4, _key_carry("data"), {"g": 0.0}), 0.5,
                        "the step's data times its fresh centered draw, summed over T steps: T^1/2 (bug: T, the draw "
                        "read as even in a loop's parity, so its product with the data kept a mean)"),
    "loop-draws-same": (sized("T", 4, _key_carry("same"), {"g": 0.0}), 1.0,
                        "a draw from the loop's carried key, which no step splits, is one draw at every step: T, "
                        "measured 1.00 (bug: T^1/2, read afresh at each step whatever its key)"),
    "loop-draws-fold-const": (sized("T", 4, _key_carry("fold7"), {"g": 0.0}), 1.0,
                              "a draw from fold_in(key, 7) at every step is one draw: T, measured 1.00"),
    "loop-draws-momentum": (sized("T", 4, _momentum_draws(1.0), {"g": 0.0}), 0.5,
                            "a sum over T steps of a momentum of fresh draws remembering a fixed fraction of them "
                            "(r = 1/T): T^1/2 (bug: T^0, the momentum's values summed as if each step's were new, "
                            "so DP-SGD's noise under SGD's momentum fell short by B^-1/2)"),
    "loop-draws-momentum-fast": (sized("T", 4, _momentum_draws(0.5), {"g": 0.0}), 0.5,
                                 "the same with r = T^-1/2, remembering T^1/2 steps: T^1/2 (bug: T^1/4)"),
    "ema-slow": (sized("T", 4, _ema(2.0), {"g": 0.0}), -1.0, "EMA at r = T^-2: m ~ r T g, so T^-1"),
    "ema-fast": (sized("T", 4, _ema(0.5), {"g": 0.0}), 0.0, "EMA at r = T^-1/2: memory 1/r < T, m ~ g"),
    "ema-slow-factor": (sized("T", 4, _ema_one_minus(2.0), {"g": 0.0}), -1.0,
                        "(1 - r) m + r g at r = T^-2: the factor 1 - r is the carry passed through plus its decay"),
    "ema-fast-factor": (sized("T", 4, _ema_one_minus(0.5), {"g": 0.0}), 0.0, "(1 - r) m + r g at r = T^-1/2"),
    "positions-iota": (sized("S", 8, _positions(False), {"w": 0.0}), 2.0,
                       "sum of t w over positions t = 0..S-1 (jnp.arange): positions of order S, S^2"),
    "positions-folded": (sized("S", 8, _positions(True), {"w": 0.0}), 2.0,
                         "the same with np.arange, a constant folded at trace time and sized at the two traces"),
    "int-max-size": (sized("S", 16, _int_max_size, {"x": 0.0}), 1.5,
                     "sum of x^2 times sqrt(max(S, 8)) 0.2, an integer maximum of sizes read off shapes (optax's Muon "
                     "with consistent_rms): S^1.5 (bug: S, the integer maximum read as bookkeeping)"),
    "latch-track": (sized("S", 32, _latch_track, {"w": 0.0, "u": 0.0, "d1": 0.0, "d2": 0.0}), 0.0,
                    "two carries that track each other, fed by Yogi's second moment, which overshoots on the way: "
                    "Theta(1), the least fixed point (bug: S^1, the level of the overshoot)"),
    "start-forgotten": (sized("S", 32, _start_forgotten("steps"), {"u": 0.0, "e0": 0.0}), 0.5,
                        "a carry started at a parameter its decay forgets, read at every step: S^1/2 (bug: S^1, the "
                        "carry held at its start's level)"),
    "start-forgotten-sum": (sized("S", 32, _start_forgotten("sum"), {"u": 0.0, "e0": 0.0}), -0.5,
                            "the same carry summed over the loop at 1/S: S^-1/2 (bug: S^0)"),
    "start-forgotten-dead": (sized("S", 32, _start_forgotten("steps", dead=True), {"u": 0.0, "e0": 0.0}), 0.5,
                             "start-forgotten beside a carry that stays zero: S^1/2 (bug: S^1)"),
    "decay-twin": (sized("S", 32, _decay_twin("before"), {"lam": 0.0, "w": 0.0}), ("deficit", 0.0),
                   "an RG-LRU's normalization sqrt(1 - exp(2 log a)) beside a scan that takes its own exp(log a): no "
                   "site short (bug: the normalization's exponential short by 1, its input r = 1/S)"),
    "decay-twin-after": (sized("S", 32, _decay_twin("after"), {"lam": 0.0, "w": 0.0}), ("deficit", 0.0),
                         "as decay-twin with the normalization after the scan, on the states (bug: short by 1)"),
    "decay-twin-expm1": (sized("S", 32, _decay_twin("expm1"), {"lam": 0.0, "w": 0.0}), ("deficit", 0.0),
                         "as decay-twin with the gain written sqrt(-expm1(2 log a)) (bug: the expm1 short by 1, a "
                         "limit "
                         "MATH.md listed)"),
    "decay-twin-other": (sized("S", 32, _decay_twin("other"), {"lam": -1.0, "w": 0.0}), ("deficit", -1.0),
                         "the decay exp(-r lam) at r = 1, lam at S^-1, and a temperature exp(lam) of the same "
                         "parameter "
                         "at another level, short by 1: not the decay taken again"),
    "gain-on-input": (sized("S", 32, _gain_on_input, {"s": -1.0, "b": 0.0, "w": 0.0, "v": 0.0}), ("deficit", -1.0),
                      "the gradient through c <- c + exp(s) b x / S read at every step, s at S^-1: the gain's "
                      "exponential "
                      "short by 1 (bug: dropped, its product with the input's cotangent read as the loop's decay)"),
    "growing-sum-refused": (sized("S", 32, _growing_sum, {"w": 0.0}), "refused",
                            "h <- exp(-1/S) (h + h / 2) + x / S, which grows as 1.5^S (bug: read as S^-1)"),
    "every-step": (sized("S", 32, _every_step(False), {"a": 0.0, "x": 0.0, "w": 0.0, "v": 0.0}), 2.0,
                   "the gradient through a decaying recurrence whose every step is read: S^2 (bug: refused, the "
                   "cotangent carry exp(-a/S) (c + dy) not read as the carry times a factor near one)"),
    "every-step-tanh": (sized("S", 32, _every_step(True), {"a": 0.0, "x": 0.0, "w": 0.0, "v": 0.0}), 1.0,
                        "as every-step through a tanh readout, whose cotangent is itself a sum: S (bug: refused)"),
    "hat-basis": (width(_hat_basis, {"x": 0.0}), 0.0,
                  "sum over n knots and 16 points of the hats relu(1 - |x n - g|), a linear B-spline basis on a grid "
                  "that grows with n: Theta(1), the hats at each point summing to one (open: n^2, the basis read as "
                  "dense)"),
    "where-relu-outer": (width(_where_relu_outer, {"x": 0.0, "y": 0.0}), 1.5,
                         "sum where(M > 0, M, 0) for M = x y^T / sqrt(n), a ReLU of a matrix written with where: n^1.5 "
                         "(open: n^0.5, a select of matrices joins its cases)"),
    "step-matrix-broadcast": (width(_step_broadcast, {"W": -0.5, "v": -0.5}), 1.0,
                              "sum where(W > 0, v[:, None], 0): each row sums n/2 copies of v_i, n (open: n^1/2, the "
                              "comparison of a matrix read as a test of no axis, measured 0.99)"),
    "finite-flag": (sized("S", 8, _finite_flag, {"x": 0.0}), 0.0,
                    "sum of x where x S is finite: the flag of a sized value is bookkeeping, Theta(1)"),
    "exp-small-mean": (sized("S", 8, _exp_small_mean, {"w": 0.0}), 1.0,
                       "sum of exp(-x/S) over S positions: exp(u) = 1 + u, a mean of order 1: S"),
    "decay-rate-grad": (sized("S", 8, _decay_rate_grad, {"W": 0.0, "Bm": 0.0, "a": 0.0, "w": 0.0}), 0.0,
                        "an SSM's decay-rate gradient through exp(-dt a) h, dt ~ 1/S: Theta(1)"),
    "linear-resid-backward": (depth(_linear_resid_backward, {"W": -0.5, "x0": 0.0, "w": 0.0}), 0.0,
                              "the gradient through x <- x + W_l x at (nL)^-1/2: Theta(1) in L"),
    "scatter-add": (sized("S", 8, _scatter_add, {"emb": 0.0, "w": 0.0}), 1.0,
                    "an embedding's gradient sums S positions into a fixed table: S"),
    "take-along-axis": (sized("S", 8, _take_along, {"emb": 0.0}), 0.0,
                        "a batched scatter (take_along_axis's transpose) puts each position in its own row: Theta(1)"),
    "sum-of-product": (width(_sum_of_product, {"W": -0.5, "x": 0.0}), 1.0,
                       "sum(W * outer(tanh(Wx), x)) is the contraction sum_i tanh(z_i) z_i: n"),
    "zdot-sum": (width(_zdot_sum, {"W": -0.5, "x": 0.0}), 0.5,
                 "sum(W^T W x): the Z-dot term x_j of a centered x has no mean: n^1/2"),
    "zdot-mean-partner": (width(_zdot_mean_partner, {"W": -0.5, "x": 0.0, "y": 0.0}), 0.5,
                          "(W^T W x) . relu(y): relu(y)'s mean meets x_j, which has none: n^1/2"),
    "odd-mean": (width(_odd_mean, {"x": 0.0}), 0.5,
                 "sum tanh(x), x centered: an odd function of a symmetric input has no mean: n^1/2"),
    "slot-own-generic": (sized("L", 4, lambda L, r: _wrap(_slot_own_generic(L, r)), {"a": 0.0, "b": 0.0}), 1.0,
                         "sum_l <g_l, sign g_l>, g_l = a_l b_l: one layer's weights are fixed-size, every term > 0: L"),
    "slot-own-independent": (sized("L", 4, lambda L, r: _wrap(_slot_own_independent(L, r)),
                                   {"a": 0.0, "b": 0.0, "c": 0.0}),
                             0.5, "sum_l <a_l b_l, a_l c_l>: mean zero per layer: sqrt(L)"),
    "slot-stream-square": (sized("L", 4, lambda L, r: _wrap(_slot_stream_square(L, r)), {"W": 0.0, "x": 0.0}), 1.0,
                           "|sum_l W_l x|^2: L"),
    "slot-own-vs-carry": (sized("L", 4, lambda L, r: _wrap(_slot_own_vs_carry(L, r)), {"W": 0.0, "V": 0.0, "x": 0.0}),
                          1.5,
                          "sum_l u_l c_l, u_l own to layer l, c_l a reverse carry with mean-zero coefficients from "
                          "the other layers: E[u_l c_l] = 0, so sqrt(L) L"),
    "kron-backward": (sized("m", 8, _kron_backward, {"A": -0.5, "B": -0.5, "x": 0.0}), 2.0,
                      "grad |A X B^T|^2 . x through reshapes: 2 |y|^2 = m^2"),
    "resid-backward": (depth(_resid_backward, {"emb": 0.0, "W1": 0.0, "W2": -0.5, "w": 0.0}), "converges",
                       "the gradient through a GELU residual stack at Depth-muP does not grow with L "
                       "(bug: the backward scan diverged)"),
    "global-norm-one-term": (width(_global_norm, {"A": -0.5, "b": -1.0, "x": 0.0}), ("deficit", 0.0),
                             "sqrt(|g_A|^2 + |g_b|^2) with |g_A|^2 ~ 1, |g_b|^2 ~ n: the gradient with respect "
                             "to all the parameters is one term, so the norm compares nothing (bug: -1, each "
                             "layer's gradient a term of its own)"),
    "merged-term": (sized("n", N0, _merged_data, {**{f"W{i}": -0.5 - i / 100 for i in range(26)}, "V": -1.5}),
                    ("deficit", -1.0), "relu of 27 terms, V x a power of n below the rest: summed into a larger "
                    "part past the cap, it still falls short by 1 (bug: hidden, worst -0.23)"),
    "init-entrywise": (width(_init_entrywise, {"W": -0.5}), 1.5,
                       "sum_ij |W_ij|: an initial matrix's entries centered and independent at n^-1/2, n^2 of them"),
    "init-entrywise-scaled": (width(_init_entrywise_scaled, {"W": -0.5}), 1.5,
                              "sum_ij sqrt(c W_ij^2): a constant times an entrywise product keeps it, n^1.5"),
    "muon-pairing": (sized("n", N0, _muon_pair, {"Win": 0.0, "wout": -1.0}),
                     ("term", "term:integer_pow:dW:Win,dW:wout", 0.0),
                     "Muon's update for the readout meets the input layer's learned change along a linear "
                     "path at the output's scale, measured flat in the width (bug: -1/2 when a sum past "
                     "MAX_SUMMANDS dropped its rest inside Newton-Schulz)"),
    "fused-remat": (width(_fused_call("remat"), {"W": -0.5, "x": 0.0}), 0.5,
                    "q . k of a fused projection under jax.checkpoint: its halves independent, n^1/2 (bug: refused, "
                    "the call's blocks joined into a sum of two initial matrices)"),
    "fused-sharding": (width(_fused_call("shard"), {"W": -0.5, "x": 0.0}), 0.5,
                       "q . k of a fused projection whose weight passes a sharding constraint: n^1/2 (bug: refused, "
                       "the "
                       "constraint's blocks joined)"),
    "pow-table": (width(_pow_table("neg"), {"s": 1.0}), 0.0,
                  "s ** (-arange(0, 8, 2) / 8) for s of n^1, RoPE's frequencies: the entry of power 0 is 1, n^0 (bug: "
                  "n, the table of exponents read as the power one)"),
    "pow-table-recip": (width(_pow_table("recip"), {"s": 1.0}), 0.0,
                        "1 / s ** (arange(0, 8, 2) / 8), the same frequencies as LLaMA writes them: n^0 (bug: n^-3/4, "
                        "the reciprocal of the table's largest entry)"),
    **{f"pow-table-{k}": (width(_pow_table(k), {"s": 1.0}), 0.0,
                          f"a table of s's powers, {k}: an entry of order one whatever s is, n^0 (bug: read by its "
                          "largest case, or a crash for the negation)") for k in WRITTEN},
    "key-cond": (sized("T", 4, _key_carry("cond"), {"g": 0.0}), 1.0,
                 "a sum of T steps of g while a legacy key is split inside a lax.cond each step: T (bug: refused)"),
    "key-inner": (sized("T", 4, _key_carry("inner"), {"g": 0.0}), 1.0,
                  "a sum of T steps of g while a legacy key is split inside an inner scan over micro-batches: T (bug: "
                  "refused)"),
    "pow-table-int": (width(_pow_table("int"), {"s": 1.0}), 0.0,
                      "s ** (-arange(0, 8, 2) / 8) with an integer arange: n^0 (bug: n, the float table's values "
                      "unknown through the conversion)"),
    "pow-table-reciprocal": (width(_pow_table("reciprocal"), {"s": 1.0}), 0.0,
                             "jnp.reciprocal(s ** (arange(0, 8, 2) / 8)): n^0 (bug: n^-3/4)"),
    "pow-table-interior": (width(_pow_table("interior"), {"x": 0.0}), 1.0,
                           "sum x ** [1, 2, 3] over a centered x: the square's mean, n (bug: n^1/2, the table read by "
                           "its two ends alone)"),
    "safe-div-mask": (sized("n", N0, _safe_div, {"x": 0.0, "w": 0.0}), 0.0,
                      "where(m, x / where(m, |x|, 1), 0) . w under a data mask: n^0 (bug: n^1/2, the quotient by the "
                      "guard's 1 read as a case of the output)"),
    "mask-count": (sized("b", 8, _mask_count, {"w": 0.0}), 1.0,
                   "w / sum(mask) over the batch symbol, a mask of ones the program fixes: B^-1, b^1 (bug: b^1/2, the "
                   "mask's sum read with a fluctuation in the samples, as a mean under it lost the gradient's noise)"),
    "uint-counter": (sized("T", 4, _uint_counter, {"g": 0.0}), 0.0,
                     "sum(m g) / c with c a uint32 step counter: T^0 (bug: T, the counter read as a random key that "
                     "each step replaces)"),
    "uint-counter-reset": (sized("T", 4, _uint_counter_reset, {"g": 0.0}), 0.0,
                           "a uint32 step counter reset through a lax.cond: T^0 (bug: T, the cond's branches read the "
                           "counter only as a key does, and the arithmetic after it went unread)"),
    "pow-table-positions": (sized("n", N0, _table_more("positions"), {"s": 8 / 7, "x": 0.0}), 2.0,
                            "Gemma's RoPE angles, positions / base ** (2 arange(0, 8) / 16), base at S^(8/7): the "
                            "first column is the positions, S^2 (bug: S^-0.19, the quotient by the table's largest "
                            "case)"),
    "pow-table-activation": (width(_table_more("activation"), {"x": 0.0, "s": 1.0}), 1.25,
                             "sum_ij x_i / f_j with f a table of s's powers: n^(5/4) (bug: n^(1/2), the quotient by "
                             "the "
                             "table's largest case)"),
    "pow-table-poly-recip": (width(_table_more("poly-recip"), {"z": 0.5, "w": 0.0}), 0.5,
                             "w . sum_e chi^-e for e = 0, 1, 2: the power 0 is 1, n^(1/2) (bug: n^(-1/2), the powers "
                             "of "
                             "an activation read as one of them, the largest)"),
    "pow-table-excl-cumsum": (width(_table_more("excl-cumsum"), {"x": 0.0, "s": 1.0}), 0.0,
                              "the exclusive prefix sum cumsum(f) - f of a table: n^0 (bug: an exact zero, the prefix "
                              "sum taken for the table itself)"),
    "pow-table-ravel-f": (width(_table_more("ravel-f"), {"x": 0.0, "s": 1.0}), 0.5,
                          "s ** ravel(T, order='F')[:2] = s ** (0, 1/2): n^(1/2) (bug: n^(1/4), the F-order values "
                          "read "
                          "in C order)"),
    "pow-table-heads": (width(_table_kept("heads"), {"s": 1.0, "x": 0.0}), 0.0,
                        "per-head bases raised to a table of exponents by jnp's implicit broadcast: the entries of "
                        "power 0, n^0 (bug: n, the table's values lost in the broadcast copy)"),
    "pow-table-odd": (width(_table_kept("odd"), {"x": 0.0}), 0.5,
                      "sum x ** [1, 3] over a centered x: n^(1/2) (bug: n, the odd table's values lost in its layout)"),
    "pow-table-numpy": (width(_table_kept("numpy"), {"s": 1.0}), 1.0,
                        "sum s ** (-arange(n) / n) with the table from numpy: n / log n (bug: n^2, the closed-over "
                        "table relaid along the width without its values)"),
    "pow-table-concat": (width(_table_kept("concat"), {"s": 1.0, "x": 0.0}), 0.0,
                         "1 / cat(f, f) for a table f of s's powers (LLaMA's emb): n^0 (bug: n^(-3/4), the two tables "
                         "joined read by their largest member)"),
    "key-jit-counter": (sized("T", 4, _key_jit_counter, {"g": 0.0}), 0.0,
                        "a jitted helper returning a split of the key and a uint32 counter: T^0 (bug: refused, the "
                        "counter it hands back taken for a use of the key)"),
    "mask-onehot-bool": (sized("b", 8, _onehot_bool("sum"), {"w": 0.0}), 0.0,
                         "w / jnp.sum(m) for a one-hot numpy bool mask over the batch: b^0 (bug: b^1, the bool's "
                         "conversion to count it read as integer bookkeeping)"),
    "mask-onehot-castf": (sized("b", 8, _onehot_bool("castf"), {"w": 0.0}), 0.0,
                          "w / sum(asarray(m).astype(f32)) for a one-hot bool mask: b^0 (bug: b^1, the placement "
                          "of a bool read as integer bookkeeping)"),
    "topk-mask-count": (width(_topk_mask("count"), {"x": 0.0, "w": 0.0}), "refused",
                        "sum(x >= top_k(x, 4)[..., -1:]): 4 of n entries reach the 4th largest where they are "
                        "distinct, which the records cannot tell, so a top-k mask is refused (bug: n, read as dense)"),
    "topk-mask-flip": (width(_topk_mask("flip"), {"x": 0.0, "w": 0.0}), "refused",
                       "sum(top_k(x, 4)[..., -1:] <= x): the same mask with its operands swapped, refused (bug: n)"),
    "topk-mask-min": (width(_topk_mask("min"), {"x": 0.0, "w": 0.0}), "refused",
                      "sum(x >= min(top_k(x, 4)[0])): the least of the 4 largest is the 4th, the same mask, refused "
                      "(bug: n, read as dense)"),
    "topk-mask-ties": (width(_topk_mask("ties"), {"x": 0.0, "w": 0.0}), "refused",
                       "sum(m >= top_k(m, 4)[..., -1:]) for m = (x > 0) as floats: about n / 2 entries tie with the "
                       "4th largest, refused (bug: order one, k of n entries)"),
    "topk-sum-threshold": (width(_topk_mask("summed"), {"x": 0.0, "w": 0.0}), "refused",
                           "sum(y >= cumsum(top_k(y, 4)[0])[..., -1:]) for y = x - 10: n, but the 4 largest of a "
                           "growing "
                           "number of entries are refused whatever reads them, since every way of comparing with them "
                           "is a top-k mask"),
    "topk-mask-negated": (width(_topk_mask("negated"), {"x": 0.0, "w": 0.0}), "refused",
                          "sum(x >= -top_k(x, 4)[..., -1:]): n, refused with every use of the 4 largest of a growing "
                          "number of entries"),
    "topk-mask-split": (width(_topk_mask("split"), {"x": 0.0, "w": 0.0}), "refused",
                        "sum(x >= split(top_k(x, 4)[0], 4)[-1]): the 4th largest split apart is still it, refused "
                        "(bug: n, the split's piece read as another value)"),
    "topk-mask-cancel": (width(_topk_cancel, {"X": 0.0, "Y": 0.0}), "refused",
                         "sum(X >= the 4th largest of each row) after U = (T + Y) - Y for T the rows' 4 largest: U is "
                         "T "
                         "itself, and the mask is refused still (bug: n^2, the sum's surviving summand, T's own "
                         "record, "
                         "cleared of what it is the largest of)"),
    "topk-below": (width(_topk_mask("below"), {"x": 0.0, "w": 0.0}), "refused",
                   "sum(x < 4th largest): where the top-k mask fails, refused with it, since its not, 1 - it, a select "
                   "with its cases swapped and a difference all write the mask again (the top-k autoencoder "
                   "so written got m^-1 for its decoder, which training contradicts)"),
    "topk-mask-select": (width(_topk_mask("select"), {"x": 0.0, "w": 0.0}), "refused",
                         "sum where(x >= 4th largest, relu(x), 0) w, a top-k activation: 4 terms, order one up to a "
                         "log, but its gradient puts spikes on 4 of n entries, which one scale per entry cannot tell "
                         "apart, so it is refused as a top-k scatter is (bug: n^1/2, a top-k sparse autoencoder's "
                         "decoder answered at n^-1 with meets=True)"),
    "const-base-one": (width(_const_base_one, {"w": 0.0}), 2.0,
                       "sum(np.full(n, n / 32)) w: n^2 (bug: n^3, a constant of 1s at the base width read as a mask)"),
    "pow-matrix-fixed": (width(_pow_matrix_fixed, {"W": -0.5}), -0.5,
                         "sum W ** P with P an array of 3s the program fixes: the entries cubed, n^(-1/2) (bug: "
                         "n^(3/2), "
                         "the exponent read as traced, of degree one)"),
    "mask-onehot": (sized("b", 8, _mask_fixed("onehot"), {"w": 0.0}), 0.0,
                    "w / sum(m) for a one-hot mask over the batch the program fixes: its sum is 1, b^0 (bug: b^(-1/2), "
                    "the mask's mean read at its rms)"),
    "mask-count-bool": (sized("b", 8, _mask_fixed("bool"), {"w": 0.0}), 1.0,
                        "w / sum(m) for a numpy bool mask of ones over the batch: B, b^1 (bug: b^0, the integer sum "
                        "read "
                        "as bookkeeping)"),
    "scatter-count": (sized("b", 8, _scatter_count, {"w": 0.0}), 0.5,
                      "a class's batch fraction by a scatter-add of ones at the tokens, centered: b^(1/2) (bug: b^0, "
                      "the count read without its fluctuation since the ones are fixed)"),
    "split-qk": (width(_split_qk, {"W": -0.5, "x": 0.0}), 0.5,
                 "q . k with q, k = split(W x): two row blocks of one initial matrix are independent, n^1/2 "
                 "(bug: n, a slice read as the vector it was cut from)"),
    "split-qq": (width(_split_qq, {"W": -0.5, "x": 0.0}), 1.0, "q . q with q a block of W x: n"),
    "rev-pair": (width(_pair_of("rev"), {"x": 0.0}), 0.5, "x . rev(x), no entry read twice at an even n: n^1/2"),
    "roll-pair": (width(_pair_of("roll"), {"x": 0.0}), 0.5, "x . roll(x, 1), a concatenation of two slices: n^1/2"),
    "halves-pair": (width(_pair_of("halves"), {"x": 0.0}), 0.5, "x[:n/2] . x[n/2:], two halves of one vector: n^1/2"),
    "rev-rev-pair": (width(_pair_of("rev-rev"), {"x": 0.0}), 1.0, "rev(rev(x)) . x, the reversal undone: n"),
    "stacked-blocks": (width(_stacked("slices"), {"W": -0.5, "x": 0.0}), 0.5,
                       "W[0] x . W[1] x for a (2, n, n) stack: independent matrices, n^1/2"),
    "stacked-vmap": (width(_stacked("vmap"), {"W": -0.5, "x": 0.0}), 0.5,
                     "the same with the stack applied at once (vmap): n^1/2"),
    "kernel-n3n": (width(_stacked("kernel"), {"W": -0.5, "x": 0.0}), 0.5,
                   "y[0] . y[1] for y = einsum('i,ijk->jk', x, W), a (n, 3, n) fused kernel: n^1/2"),
    "mask-gather": (width(_mask_gather, {"x": 0.0}), 1.0,
                    "sum where((x > 0)[perm], x[perm], 0), a comparison moved with what it compares: n"),
    "split-heads": (width(_split_heads, {"W": -0.5, "x": 0.0}), 0.5,
                    "GPT-2's fused Q, K, V split and reshaped into heads, q . k summed over the heads: n^1/2"),
    "split-grad": (width(_split_grad, {"W": -0.5, "x": 0.0}), 0.5,
                   "<grad_W (q . v), W> = 2 q . v for q, v = split(W x): the gradient's blocks stay blocks, n^1/2"),
    "split-gqa": (width(_split_gqa, {"W": -0.5, "x": 0.0}), 0.5,
                  "k . v cut unequally from one projection (q n, k and v n/2 each, grouped-query attention): n^1/2"),
    "split-interleaved": (width(_split_interleaved, {"W": -0.5, "x": 0.0}), 0.5,
                          "q . k with each head's q, k and v side by side in one projection (GPT-NeoX): n^1/2"),
    "index-bloom": (width(_index_bloom, {"W": -0.5, "x": 0.0}), 0.5,
                    "q . k with q, k and v at their index along an axis of three (BLOOM): n^1/2"),
    "rope-table": (width(_rope_table, {"W": -0.5, "x": 0.0}), 1.0,
                   "sum_i y_i^2 sin(theta_i) over rotary angles: a closed-over table is deterministic, its sines "
                   "positive, so n (bug: n^1/2, the table read as random signs, which cancelled GPT-J's rotary terms)"),
    "slice-qk": (width(_slice_qk, {"W": -0.5, "x": 0.0}), 0.5, "y[:n] . y[n:] for y = W x: n^1/2"),
    "gain-slope": (sized("width", 16, lambda n, r: _flax_ln_program(n), {}),
                   ("slope", "dW:g2", "hp:lr/g2", 1.0),
                   "Flax's LayerNorm, its scale multiplied into the normalizing factor and trained by Adam: every "
                   "term that carries the scale's learned change has slope 1 in its learning rate (bug: 0, the "
                   "level shift taken as a float, so the walk saw no move in a gain's learning rate)"),
    "grouped-conv": (width(_grouped_conv(False), {"k": -0.5, "x": 0.0, "v": -1.0}), 1.0,
                     "a convolution with two groups of n/2 channels, outputs of order one at 8n entries: n "
                     "(bug: a grouped convolution was refused, HuggingFace's RegNet)"),
    "grouped-conv-grad": (width(_grouped_conv(True), {"k": -0.5, "x": 0.0, "v": -1.0}), 0.0,
                          "its kernel's gradient, 3n^2/2 entries of n^-1 over two groups: order one"),
    "decay-twice": (sized("S", 16, _decayed("twice"), {"w": 0.0}), 2.0,
                    "h <- a (a h + x), a = exp(-1/S), read at every step: S^2, the carry's own decay term in the "
                    "product no other summand that reads it (bug: refused)"),
    "decay-other-carry": (sized("S", 16, _decayed("other"), {"w": 0.0}), 3.0,
                          "h <- a (h + m / 2) + x beside m <- a m + x: S^3, another carry in the product no reading "
                          "of h (bug: refused)"),
    "decay-inner-scan": (sized("S", 16, _decayed("inner"), {"w": 0.0}), 2.0,
                         "two micro-steps a h + x / 2 per step by an inner lax.scan of length 2: S^2 (bug: refused, "
                         "the decay inside the inner scan read as feeding no carry)"),
    "decay-data-gate": (sized("S", 16, _data_gate(False), {"lam": 0.0, "w": 0.0, "v": 0.0}), ("deficit", -1.0),
                        "a gate exp(-r lam z) of a datum z beside the decay exp(-r lam) keeps its site, short by S^-1 "
                        "as without the loop (bug: dropped as the decay taken again)"),
    "decay-data-gate-selective": (sized("S", 16, _data_gate(True), {"lam": 0.0, "w": 0.0, "v": 0.0}),
                                  ("deficit", -1.0),
                                  "the gate exp(-r lam z) beside a selective decay exp(-r lam x) h + x: its site short "
                                  "by S^-1 as without the loop"),
    "decay-other-plain": (sized("S", 16, _decayed("plain"), {"w": 0.0}), 3.0,
                          "h <- a (h + m) + x beside m <- a m + x: S^3, the other carry bare in the product (bug: "
                          "refused, every carry in the product taken for the one it decays)"),
    "decay-nested-scans": (sized("S", 16, _decayed("nested"), {"w": 0.0}), 2.0,
                           "four micro-steps a h + x / 4 per step by two nested inner scans: S^2, the inner steps' "
                           "decay terms, copied by a shrinking scale, no reading of the carry (bug: refused)"),
    "decay-growing-refused": (sized("S", 16, _decayed("grow"), {"w": 0.0}), "refused",
                              "h <- a (a h + (a h) / 2) + x grows as 1.5^S: refused (bug: read as a decay)"),
    "decay-thrice-order-one": (sized("S", 16, _decayed("thrice", 0.0), {"w": 0.0}), 1.0,
                               "a (a (a h + x) + x), a = exp(-1), every step's h read: S^1 (bug: refused, a decay "
                               "of order one taken three times)"),
    "decay-contraction": (sized("S", 16, _decayed("contract"), {"w": 0.0}), 1.0,
                          "a (h - (a h) / 2) + x, a contraction by about 1/2 each step, every step's h read: S^1 (bug: "
                          "refused)"),
    "decay-weight-decay-product": (sized("T", 16, _train_product, {"w0": 0.0}), 0.0,
                                   "least squares over T steps by SGD with w <- (1 - lr wd)(w - lr g), lr and wd "
                                   "written as constants: its loss at T^0 (bug: refused)"),
    "carry-by-inner-map-refused": (sized("S", 16, _layers_by_scan, {"w": 0.0}), "refused",
                                   "a carry rebuilt each step by an inner lax.map over its layers (bug: read as an "
                                   "exact zero; vmap and a Python loop are read)"),
    "box-array-bounds": (sized("n", 32, _masked("box"), {"x": 0.0, "w": -0.5}), 0.0,
                         "a box (x > lo) & (x < hi) with bounds jnp.full writes, which do not step: n^0 (bug: refused "
                         "as a band)"),
    "causal-padding": (sized("S", 16, _masked("padding"), {"V": 0.0}), 1.0,
                       "a causal mask and a padding mask j < len_i bound j from one side: S^1 (bug: refused as a "
                       "band)"),
    "band-same-value-refused": (sized("S", 16, _masked("band"), {"V": 0.0}), "refused",
                                "sliding-window attention's band written (j <= i) & (j > i - 4): j bounded from "
                                "either side, refused as a band"),
    "band-moved-refused": (sized("S", 16, _masked("moved"), {"V": 0.0}), "refused",
                           "the band with both sides broadcast to an attention mask's shape before the and: refused, "
                           "a comparison keeping its side through a layout"),
    "band-transposed-refused": (sized("S", 16, _masked("transposed"), {"V": 0.0}), "refused",
                                "(j >= i).T & (j > i - 4), a band: refused, a transposed comparison counted from "
                                "either side (bug: read S^1)"),
    "knots-tight-refused": (sized("G", 2, _knots_tight, {}), "refused",
                            "a knot interval over linspace(-1, 1, G + 1) traced from G = 2, two thresholds per table: "
                            "refused as a band (bug: read G^-1/2 where it is G^-1)"),
    "bins-fixed": (sized("n", 32, _masked("bins"), {"x": 0.0, "w": -0.5}), 0.0,
                   "a one-hot over 8 fixed bins (x >= t_k) & (x < t_(k+1)), its thresholds stepping along a fixed "
                   "axis: n^0, no band"),
    "closed-eps-symmetry": (sized("width", 16, _closed_eps, {}), ("symmetry", {"init:W": 1.0, "hp:lrW": 2.0}),
                            "an epsilon the program closes over pins no scale, as a literal one pins none: W's scale "
                            "with its rate twice over is an exact symmetry (bug: missed, the closed-over epsilon read "
                            "at exponent 0)"),
    "vdot-raveled-scaled": (width(_scaled_sums("raveled"), {"W": -0.5}), 1.0,
                            "vdot(0.5 W.ravel(), W.ravel()): a raveled matrix times a scalar is raveled still, n^1 "
                            "(bug: refused as a raveled matrix against an unraveled one)"),
    "rows-scaled-square-sum": (width(_scaled_sums("rows"), {"W": -0.5, "s": -0.5}),
                               ("grad", 0.0, {"init:W": 2.0, "init:s": 2.0}),
                               "sum((diag(s) W)^2), s at n^-1/2: sum_i s_i^2 |W_i|^2 is n^0, and it moves with s's "
                               "initialization twice over (bug: read n^1, the row scaling dropped)"),
    "rows-scaled-raveled-vdot": (width(_scaled_sums("rows-raveled"), {"W": -0.5, "s": -0.5}), 0.0,
                                 "vdot(V.ravel(), V.ravel()) for V = diag(s) W, s at n^-1/2: a raveled matrix keeps "
                                 "its row scaling, n^0 (bug: read n^1)"),
    "same-matrix-scalar": (width(_scaled_sums("scalar"), {"W": -0.5, "h": -1.0}), 0.0,
                           "sum((h W) * W), h at n^-1: the two sides' scales add, n^0 (bug: read n^-1, the first "
                           "side's scale taken twice)"),
    "same-matrix-scalar-swapped": (width(_scaled_sums("scalar-swapped"), {"W": -0.5, "h": -1.0}), 0.0,
                                   "sum(W * (h W)), h at n^-1: n^0 as the other order reads it (bug: read n^1)"),
    "same-matrix-two-scalings": (width(_scaled_sums("two-rows"), {"W": -0.5, "s": 0.0, "t": 0.0}), 0.5,
                                 "sum((diag(s) W) * (diag(t) W)), s and t independent and centered: sum_i s_i t_i "
                                 "|W_i|^2 is a dot product of s and t, n^1/2 (bug: read n^1)"),
    "scaled-matrix-other": (width(_scaled_sums("other"), {"W": -0.5, "U": -0.5, "s": -0.5}),
                            ("grad", -0.5, {"init:W": 1.0, "init:U": 1.0, "init:s": 1.0}),
                            "sum((diag(s) W) * U), U another matrix, s at n^-1/2: n^2 centered entries of scale "
                            "n^-3/2, n^-1/2 (bug: read n^0, the row scaling dropped)"),
    "raveled-reshaped": (width(_matrix_pairs("reshaped"), {"W": -0.5}), 1.0,
                         "(0.5 W.ravel()).reshape(n, n) against W, a raveled matrix laid out again (unravel of a "
                         "scaled "
                         "ravel_pytree): n (bug: refused as raveled against unraveled)"),
    "matrix-sum-scaled": (width(_matrix_pairs("scaled-sum"), {"W": -0.5, "s": 0.5}), 1.0,
                          "sum(W * s[:, None]), s at n^1/2: a fresh sum of the entries times their scaling, n (bug: "
                          "n^1/2, the scaling dropped)"),
    "crossed-outer-maps": (width(_matrix_pairs("crossed"), {"x": 0.0, "y": 0.0}), 2.0,
                           "einsum ij,ji of sign(x y^T) and y x^T, a crossed contraction: (sum |x|)(sum |y|), n^2 "
                           "(bug: n, the outer maps paired by array position)"),
    "raveled-sum": (width(_matrix_pairs("raveled-sum"), {"x": 0.0, "y": 0.0}), 1.5,
                    "sum of outer(|x|, y).ravel(): a sum over both axes, n^3/2 (bug: n^2, the merged axis read as "
                    "one axis of exponent 2)"),
    "raveled-F-order": (width(_matrix_pairs("f-order"), {"W": -0.5}), 0.0,
                        "vdot(W.ravel(), W.ravel(order='F')), the trace of W^2: n^0 (bug: n^1, the F-order ravel read "
                        "as a C-order one)"),
    "matrix-own-function": (width(_matrix_pairs("own"), {"W": -0.5}), 1.0,
                            "sum(W * tanh(W)): n^2 entries of W^2 of n^-1 with a mean, n (open: n^0, the function of "
                            "W read as a fresh sum against W)"),
    "zero-sum-symmetry": (sized("width", 16, _zero_made("sum"), {}), ("symmetry", {"hp:a": 1.0, "hp:b": -1.0}),
                          "a sum of zeros is an exact zero, which pins no scale: sum(a x + s) sum(b y + s) is the same "
                          "program with a times c and b over c (bug: read as a fresh unknown)"),
    "zero-call-symmetry": (sized("width", 16, _zero_made("call"), {}), ("symmetry", {"hp:a": 1.0, "hp:b": -1.0}),
                           "a call that returns an exact zero, jit(lambda u: zeros * u), returns a zero, which pins no "
                           "scale (bug: read as a fresh unknown)"),
    "decay-two-places": (sized("ctx", 16, _two_loops, {}), ("places", "term:decay:1 + hp:r", 2),
                         "two loops at two lines compound one decay r L: one requirement, noted at both lines (bug: "
                         "at the first only)"),
    "frozen-norm-symmetry": (sized("width", 16, lambda n, r: _frozen_bn()({"width": n}), {}),
                             ("symmetry", {"init:W": 1.0, "hp:lr/W": 1.0, "hp:eps/W": -1.0,
                                           "init:g": -1.0, "hp:lr/g": -1.0, "hp:eps/g": 1.0}),
                             "a normalization by statistics the program closes over (a running mean of zeros, a "
                             "variance of ones): the weight's scale against the gain's is an exact symmetry under "
                             "Adam (bug: the zero array pinned a scale, so HuggingFace's RegNet, whose main path "
                             "drops its training flag, returned two answers along it)"),
    "max-pool": (width(_pool("max"), {"W": -0.5, "x": 0.0}), 1.0,
                 "sum of squares of relu(x W) max-pooled over windows of two positions: 4n entries of order "
                 "one, n (bug: no rule for reduce_window_max, HuggingFace's ResNet refused)"),
    "max-pool-backward": (width(_pool_backward, {"W": -0.5, "x": 0.0, "v": -1.0}), -1.0,
                          "the gradient through a max pool, a cotangent of n^-1 entries routed to 4n of 8n "
                          "entries: n^-1 (bug: the backward joined the forward input, +1)"),
    "avg-pool": (width(_pool("avg"), {"W": -0.5, "x": 0.0}), 1.0,
                 "the same average-pooled, a window sum over a fixed number of positions: n"),
    "exp-stack-slice": (width(_exp_stack_slice, {"W": -0.5, "x": 0.0}), 1.0,
                        "exp of a scan's stacked tanh outputs, its last step summed: n (bug: a crash, exp's 1 + d read "
                        "on the stack record rather than its steps)"),
    "exp-square-minus-one": (width(_exp_square_minus_one, {"W": -0.5}), 1.0,
                             "sum exp(W * W) - 1 ~ sum W^2 with W of n^-1/2: n (bug: an exact zero, exp's 1 + d read "
                             "on "
                             "the entrywise product before it is a matrix)"),
    "mask-of-masks": (width(_mask_of_masks, {"x": 0.0, "y": 0.0, "z": 0.0}), 1.0,
                      "where(z > 0, x > 0, y > 0) & (x > 1) counted: n (bug: a crash, a select of comparisons with no "
                      "step)"),
    "sort-refused": (width(_sort_top_half, {"x": 0.0}), "refused",
                     "the upper half of sort(x) has a mean, n, which one record per value cannot hold (bug: n^1/2, "
                     "the unsorted record)"),
    "row-dot-transpose": (width(_row_dot_transpose, {"W": -0.5}), 0.0,
                          "sum_ij W_ij W_ji = tr(W W) for W of n^-1/2: order one (bug: n, W paired with its own "
                          "transpose as with itself)"),
    "row-sum-outer": (width(_row_sum_outer, {"W": -0.5, "v": 0.0}), 1.0,
                      "sum_i (sum_j W_ij v_j) (W v)_i with W of n^-1/2, the row sum of W against the outer product 1 "
                      "v^T: (W v)_i^2 summed, n (bug: n^1/2, the initial matrix's row sum read as a fresh sum with no "
                      "pairing to W v; measured slope 0.997)"),
    "max-over-one": (width(_max_over_one, {"x": 0.0}), 0.5,
                     "the maximum over an axis of one entry is the entry, centered: n^1/2 (bug: n)"),
    "running-count": (width(_running_count, {"x": 0.0}), 1.0,
                      "cumsum(x > 0) at its last entry counts n/2: n (bug: n^0, the indicator not read as a number)"),
    "one-minus-mask": (width(_one_minus_mask, {"x": 0.0}), 1.0,
                       "sum 1 - where(x > 0, 1, 0) counts the n/2 negatives: n (bug: an exact zero, the select read as "
                       "exactly 1 and the ones cancelled)"),
    "sign-not": (width(_sign_of("not"), {"x": 0.0, "y": 0.0}), 0.5,
                 "where(~(x > 0), 1, -1) = -sign(x), centered: n^1/2 (bug: n, the not dropping the threshold)"),
    "sign-difference": (width(_sign_of("difference"), {"x": 0.0, "y": 0.0}), 0.5,
                        "where(x > y, 1, -1) = sign(x - y), centered: n^1/2 (bug: n)"),
    "sign-epsilon": (width(_sign_of("epsilon"), {"x": 0.0, "y": 0.0}), 0.5,
                     "where(x > 1e-6, 1, -1), a safeguard threshold taken in its limit: n^1/2 (bug: n)"),
    "neg-square-le-zero": (width(_neg_square_le_zero, {"x": 0.0, "y": 0.0}), 0.5,
                           "where(-y^2 <= 0, x, 0), always true: sum x, n^1/2 (bug: an exact zero, the negation "
                           "sharing "
                           "y^2's record and so its fact that it cannot be negative, read as the guard y^2 == 0)"),
    "select-shared-part": (width(_select_shared_part, {"u": 0.0, "a": 0.0, "v": 0.0}), 0.5,
                           "sum where(u > 0, h + v, h) u = sum h u + sum v u 1(u > 0), h = relu(a): n^1/2, the part "
                           "both "
                           "cases add passing outside the select (bug: n, h 1(p) + h (1 - 1(p)) read as a jump)"),
    "square-uncentered": (width(_even_uncentered("relu2"), {"x": 0.0}), 1.0,
                          "sum relu(x)^2 x = 2 sum relu(x) 1(x > 0) Var(x) by Stein: the square of a value with a mean "
                          "has a slope with a mean, n (bug: n^1/2, an even function read with no mean slope)"),
    "abs-uncentered": (width(_even_uncentered("abs"), {"x": 0.0}), 1.0,
                       "sum |1 + x| x = E[sign(1 + x)] Var(x) n: n (bug: n^1/2, |u| read with no mean slope though u "
                       "has a mean)"),
    "select-signed-parts": (width(_select_signed_parts, {"u": 0.0, "a": 0.0, "v": 0.0}), 1.0,
                            "sum where(u > 0, h - v, h + v) u = sum h u - sum v |u| for v with a mean: n, the case "
                            "parts v and -v being different values (bug: n^1/2, a - b read as sharing b with a + b)"),
    "select-ones": (width(_select_ones, {"x": -0.5}), 0.0,
                    "sum where(x > 0, exp(-x), 1) x for x of n^-1/2: 1 + (exp(-x) - 1) 1(x > 0), order one (bug: "
                    "n^1/2, "
                    "the 1 of both cases read as a jump)"),
    "select-ne-position-refused": (width(_select_ne_position, {"y": 0.0}), "refused",
                                   "where(arange(n) != 0, 0, y) takes y at one position of n: the complement of the "
                                   "comparison is the sparse one, so a value that varies there is refused (bug: "
                                   "n^1/2)"),
    "exp-of-outer": (width(_fn_of_outer("exp"), {"x": 0.0, "y": 0.0}), 2.0,
                     "sum of exp(x_i y_j / n) over n^2 entries, each 1 plus a small part: n^2 (bug: the matrix's "
                     "entries "
                     "read without exp(0) = 1)"),
    "tanh-of-outer": (width(_fn_of_outer("tanh"), {"x": 0.0, "y": 0.0}), 0.0,
                      "sum of tanh(x_i y_j / n)^2 over n^2 entries of n^-1 each: n^0"),
    "abs-outer-uncentered": (width(_abs_outer_uncentered, {"x": 0.0, "y": 0.0}), 1.0,
                             "sum |1 + M| M for a matrix M of n^-1/2 entries: E[sign(1 + M)] keeps M^2's mean, n, "
                             "measured 1.01"),
    "sqrt-params-alone": (sized("n", N0, _norm_of_params("sqrt"), {"A": 0.0, "B": -0.5}), ("deficit", 0.0),
                          "sqrt(|A|^2 + |B|^2) of parameters alone, B's sum n^-1 below A's: no site, nothing short"),
    "log-params-alone": (sized("n", N0, _norm_of_params("log"), {"A": 0.0, "B": -0.5}), ("deficit", 0.0),
                         "log(|A|^2 + |B|^2) of parameters alone: the logarithm has no scale of its own, so as for a "
                         "power no site, nothing short (bug: a site, B's term short by 1)"),
    "entrywise-neg": (width(_entrywise_through(lambda v: -v), {"W": -0.5}), 1.0,
                      "sum -(W * W) for an initial W: n (bug: crashed, a negated entrywise product lost its factors)"),
    "entrywise-stop-gradient": (width(_entrywise_through(jax.lax.stop_gradient), {"W": -0.5}), 1.0,
                                "sum stop_gradient(W * W): n (bug: crashed, as for the negation)"),
    "step-device-put": (width(_step_through(jax.device_put), {"x": 0.0}), 1.0,
                        "sum device_put(x > 0) x: the step kept, n (bug: n^1/2, the comparison through device_put read "
                        "as a number)"),
    "step-barrier": (width(_step_through(jax.lax.optimization_barrier), {"x": 0.0}), 1.0,
                     "sum optimization_barrier(x > 0) x: n (bug: n^1/2)"),
    "exp-plus-one-outer": (width(_outer_grouped("plus-one"), {"x": 0.0, "y": 0.0}), 1.0,
                           "sum (exp(M) + 1) M: n, measured 1.01 (bug: n^1/2, the sum merging exp(M)'s constant part "
                           "with "
                           "its varying part)"),
    "softmax-outer-times": (width(_outer_grouped("softmax"), {"x": 0.0, "y": 0.0}), 0.0,
                            "sum softmax(M) M over the columns: of order one, measured 0.02 (bug: n^-1/2)"),
    "exp-outer-by-vectors": (width(_outer_grouped("by-vectors"), {"x": 0.0, "y": 0.0}), 1.5,
                             "sum exp(M) y_j x_i: n^3/2, measured 1.50 (bug: n, the constant part times y merged with "
                             "the varying part times y)"),
    "exp-outer-times": (width(_outer_times("exp"), {"x": 0.0, "y": 0.0}), 1.0,
                        "sum exp(M) M, M = x y^T / sqrt(n): exp(0) M centered, M^2 with a mean, n (bug: n^1/2, phi(0) "
                        "merged into one outer map with the rest)"),
    "sigmoid-outer-times": (width(_outer_times("logistic"), {"x": 0.0, "y": 0.0}), 1.0,
                            "sum sigmoid(M) M: n, measured 1.02 (bug: n^1/2)"),
    "exp-outer-grad": (width(_outer_exp_grad, {"x": 0.0, "y": 0.0}), 1.0,
                       "x . grad_x sum exp(x y^T / sqrt(n)): n, measured 1.00 (bug: n^1/2)"),
    "clip-norm-guard": (width(_guard_of("clip"), {"x": 0.0, "y": 0.0}), 0.0,
                        "where(c > 0, x / c, x) . y, c = jnp.clip(|x|, 0): a guard, x / |x| . y of order one, measured "
                        "0.01 (bug: n^1/2, the clip's maximum with zero not read as nonnegative)"),
    "relu-abs-guard": (width(_guard_of("relu"), {"x": 0.0, "y": 0.0}), -0.5,
                       "where(relu(|x|) > 0, x / n, x) . y: n^-1/2, measured -0.49 (bug: n^1/2)"),
    "barrier-two-steps": (width(_same_of_two("barrier-steps"), {"x": 0.0, "y": 0.0}), 1.0,
                          "(m1, m2) = optimization_barrier((x > 0, y > 0)); sum m1 x + m2 y: n (bug: crashed, both "
                          "comparisons read as one output)"),
    "device-put-two": (width(_same_of_two("device-put"), {"x": 0.0, "y": 0.0}), 0.5,
                       "(a, b) = device_put((x, y)); a . b: n^1/2 (bug: crashed, one output for two operands)"),
    "bf16-roundtrip": (width(_bf16_roundtrip, {"x": 0.0}), 1.0,
                       "sum bf16(x) x: n, measured 1.00 (bug: n^1/2, a bfloat16 value read as an integer)"),
    "log-gain-lr": (sized("width", 32, _log_gain, {"W": 0.0, "V": -0.5, "u": -1.0}), ("deficit", -4.5),
                    "a gain log |W|^2 with W's learning rate at n^-3: its learned change short at the tanh, as the "
                    "log's site read it before log of parameters alone was a parameter, measured (bug: met, the "
                    "log's terms one generic part, the initial value lost)"),
    "clip-sentinel-guard": (width(_clip_sentinel_guard, {"x": 0.0, "y": 0.0}), 0.0,
                            "jnp.clip(|x|, 0, 1e9) guarding x / |x| . y: of order one, measured 0.01 (bug: n^1/2, the "
                            "sentinel ceiling read as a bound of order one)"),
    "min-zeros-like-guard": (width(_min_zeros_like_guard, {"x": 0.0, "y": 0.0}), 0.5,
                             "c = min(|x|, zeros_like(x)), zero everywhere: no guard, x . y, n^1/2, measured 0.52 "
                             "(bug: "
                             "n^-1/2, the broadcast zero marked nonnegative)"),
    "min-array-sentinel": (width(_sentinel_bound("array-ceiling"), {"x": 0.0}), 0.5,
                           "sum min(x, B) for an array B of 1e9: sum x, n^1/2, measured 0.53 (bug: n, a ReLU with a "
                           "mean)"),
    "max-neg-sentinel": (width(_sentinel_bound("neg-floor"), {"x": 0.0}), 0.5,
                         "sum max(x, -1e9): sum x, n^1/2, measured 0.53 (bug: n, a ReLU with a mean)"),
    "barrier-stack-one": (sized("n", 32, _barrier_stack_one, {"W": -0.5, "u": -1.5}),
                          ("term", "term:integer_pow:init:u", -1.0),
                          "a scan's stacked outputs through an optimization barrier of their own: the readout's "
                          "initial "
                          "term short by 1 at the loss's square, as without the barrier (bug: not named, the stack "
                          "flattened into a new record that the barrier then handed on)"),
    "barrier-stack-one-lead": (sized("n", 32, _barrier_stack_one, {"W": -0.5, "u": -1.5}),
                               ("lead", "term:integer_pow:init:u", "dW:u"),
                               "the same: the readout's initial term falls short of its learned change, which "
                               "violations print beside it"),
    "max-neg-array-sentinel": (width(_sentinel_bound("neg-array-floor"), {"x": 0.0}), 0.5,
                               "sum max(x, B) for an array B of -1e9: sum x, n^1/2, measured 0.53 (bug: n, the array's "
                               "sign unread)"),
    "max-pos-sentinel": (width(_sentinel_bound("pos-floor"), {"x": 0.0}), 1.0,
                         "sum max(n x^2, 1e9): the floor always reached, n, measured 1.00 (bug: n^2, a floor under a "
                         "value that cannot be negative taken as never reached whatever its size)"),
    "vector-plus-matrix": (width(_vector_plus_matrix("sum"), {"x": 0.0, "y": 0.0, "z": 0.0}), 1.0,
                           "sum tanh(x y^T) + z_i / sqrt(n): n, measured 0.96 (bug: n^3/2, the centered vector read as "
                           "a constant matrix with a mean along both axes)"),
    "min-small-array": (width(_review19("small"), {"x": 0.0, "y": 0.0, "z": 0.0}), 1.0,
                        "sum min(x, 1e-8 ones(n)): an epsilon, x where it is below, n, measured 0.99 (bug: n^1/2, the "
                        "product of a literal and ones taken for a sentinel)"),
    "column-beside-matrix": (width(_review19("column"), {"x": 0.0, "y": 0.0, "z": 0.0}), 1.0,
                             "sum [tanh(x y^T), z]: n, measured 0.87 (bug: n^3/2, the column spread over every "
                             "column)"),
    "spread-vector-again": (width(_review19("spread"), {"x": 0.0, "y": 0.0, "z": 0.0}), 1.5,
                            "where(tril, tanh(x y^T), z_i spread)[None] summed: n^3/2, measured 1.60 (bug: n^2, the "
                            "spread vector laid out again a constant map)"),
    "capped-tail-vector": (width(_review19("tail"), {"x": 0.0, "y": 0.0, "z": 0.0}), 0.5,
                           "five matrices summed, z_i / n among the two smallest, the three largest subtracted: n^1/2, "
                           "measured 0.48 (bug: n, the vector in the capped tail a constant map)"),
    "exp-minus-logsumexp": (width(_log_exp("softmax"), {"x": 0.0, "w": 0.0}), -0.5,
                            "sum exp(x - logsumexp(x)) w: a softmax, each entry 1/n, n^-1/2, measured -0.50 (bug: "
                            "n^1/2, "
                            "the logarithm's log n read at order one inside the exponential)"),
    "exp-of-log": (width(_log_exp("log"), {"x": 0.0, "w": 0.0}), 2.0,
                   "sum exp(log(n x^2)): n x^2 in each entry, n^2 (bug: n, the logarithm read at order one)"),
    "coherent-square": (width(_coherent("square"), {"W0": 0.0, "w": -1.0}), 0.0,
                        "sum w phi(z + n g) after a gradient step, phi = z^2: n sum w^2 (2 z)^2, order one (bug: "
                        "n^-1/2, "
                        "the slope 2z with no mean read as centered against the backward pass's 2z)"),
    "coherent-abs": (width(_coherent("abs"), {"W0": 0.0, "w": -1.0}), 0.0,
                     "the same step for |z|: n sum w^2 sign(z)^2, order one (bug: n^-1/2)"),
    "coherent-cos": (width(_coherent("cos"), {"W0": 0.0, "w": -1.0}), 0.0,
                     "the same step for cos z: n sum w^2 sin(z)^2, order one (bug: n^-1/2)"),
    "coherent-sqrt-square": (width(_coherent("sqrt-square"), {"W0": 0.0, "w": -1.0}), 0.0,
                             "the same step for sqrt(z z): n sum w^2, order one (bug: n^-1/2)"),
    "exp-cumsum-negative": (width(_review21("cumsum-negative"),
                                  {"x": 0.0, "m": 0.0, "w": 0.0, "X": 0.0, "W": -0.5, "v": -1.0}), 0.0,
                            "sum exp(cumsum(log_softmax(X, 0), 1)): column j holds n^-j, the first leads, n^0 (bug: "
                            "n^-3, "
                            "every entry given the last entry's coefficient)"),
    "exp-negated-select": (width(_review21("negated-select"),
                                 {"x": 0.0, "m": 0.0, "w": 0.0, "X": 0.0, "W": -0.5, "v": -1.0}), 1.0,
                           "sum exp(-where(m > 0, log(n (1 + x^2)), 0)): half the entries 1, n (bug: n^0, the negation "
                           "of "
                           "the larger case's log n taken for the range's)"),
    "exp-masked-inf": (width(_review21("masked-inf"), {"x": 0.0, "m": 0.0, "w": 0.0, "X": 0.0, "W": -0.5, "v": -1.0}),
                       -0.5,
                       "sum exp(where(m > 0, log_softmax(x), -inf)) w: half the entries 1/n, n^-1/2 (bug: n^1/2, -inf "
                       "read as an exact zero whose exponential is 1)"),
    "literal-log-n": (width(_review21("literal-log-n"), {"x": 0.0, "m": 0.0, "w": 0.0, "X": 0.0, "W": -0.5, "v": -1.0}),
                      1.0,
                      "sum exp(log_softmax(x) + np.log(n)): n softmax, n (bug: n^1/4, the literal log n snapped to a "
                      "quarter power)"),
    "exp2-log2": (width(_review21("log2"), {"x": 0.0, "m": 0.0, "w": 0.0, "X": 0.0, "W": -0.5, "v": -1.0}), 2.0,
                  "sum exp2(log2(n (1 + x^2))): n^2 (bug: n, the log 2 that log2 divides by computed and not folded)"),
    "pseudo-huber": (width(_review21("pseudo-huber"), {"x": 0.0, "m": 0.0, "w": 0.0, "X": 0.0, "W": -0.5, "v": -1.0}),
                     1.5,
                     "sum sqrt(1 + n x^2) - 1: n^1/2 |x| in each entry, n^3/2 (bug: n^3, a growing deviation read as a "
                     "near-one power's)"),
    "reciprocal-near-one": (width(_review21("reciprocal-near-one"),
                                  {"x": 0.0, "m": 0.0, "w": 0.0, "X": 0.0, "W": -0.5, "v": -1.0}), 0.0,
                            "sum 1 - 1/exp(-x^2/n): x^2/n in each entry, n^0 (bug: n, the reciprocal of a value near "
                            "one "
                            "not near one)"),
    "power-decay": (width(_review21("power-decay"), {"x": 0.0, "m": 0.0, "w": 0.0, "X": 0.0, "W": -0.5, "v": -1.0}),
                    0.5,
                    "h <- 0.01 ** (1 / T) h + x_t over T steps: a decay forgetting over T steps, n^1/2 (bug: refused, "
                    "the factor near one read as of order one)"),
    "coherent-matrix-twice": (width(_review21("coherent-twice"),
                                    {"x": 0.0, "m": 0.0, "w": 0.0, "X": 0.0, "W": -0.5, "v": -1.0}), 0.0,
                              "sum v ((W - g x^T) x)^2 after a gradient step through W of n x n: n sum v^2 (2 z)^2, "
                              "order "
                              "one (bug: n^-1/2, W x and W applied again to x read as two Gaussians)"),
    "traced-power": (sized("n", N0, _traced_power, {"x": -0.5}), 0.5,
                     "sum |x|^p, p a hyperparameter of value 1, x of n^-1/2: n^1/2 (bug: n, a mean of order one from a "
                     "Taylor series at 0 that x ** p does not have)"),
    "glu-call-coherent": (sized("n", N0, _glu_mlp, {"W0": 0.0, "wout": -1.0}), ("deficit", 0.0),
                          "jax.nn.glu's MLP under SGD at muP meets every requirement, as a sigmoid(b) written out does "
                          "(bug: "
                          "-1/2, every random scalar read as odd in a Gaussian of its own, whose components crowded "
                          "the gate's "
                          "coherent pair out of its six largest)"),
    "tanh-max-floor": (width(_review22("max-floor"), R22), 1.0,
                       "sum tanh(max((1 + w^2)/sqrt(n), 1)): tanh(1) in every entry, n (bug: n^1/2, the bound's mean "
                       "set "
                       "beside the components, whose even part an odd function reads)"),
    "tanh-min-ceiling": (width(_review22("min-ceiling"), R22), 1.0,
                         "sum tanh(min(-(1 + w^2)/sqrt(n), -1)): tanh(-1) in every entry, n (bug: n^1/2, a ceiling "
                         "below "
                         "zero read as capping the value)"),
    "clamp-inf": (width(_review22("clamp-inf"), R22), 1.5,
                  "sum lax.clamp(0, sqrt(n) x, inf): relu(sqrt(n) x), n^3/2 (bug: n, the infinite ceiling read as a "
                  "bound "
                  "of order one)"),
    "folded-eps": (width(_review22("folded-eps"), R22), 1.5,
                   "sum 1/sqrt(v + exp(-20)), v = (1 + w^2)/n: n^3/2 (bug: n, an epsilon computed from literals read "
                   "as "
                   "of order one)"),
    "fold-complex": (width(_review22("fold-complex"), R22), 0.5,
                     "sum x (-8) ** (1/3): x times a constant, n^1/2 (bug: an error, the fold's complex value)"),
    "cumsum-logs": (width(_review22("cumsum-logs"), R22), 2.0,
                    "sum exp(L) + sum cumsum(L, 1), L = log(n (1 + X^2)) of X n x 4: n^2 (bug: n^5, the prefix sum's "
                    "log n "
                    "written onto L, which the exponential then read)"),
    "gain-batch-coherent": (width(_review22("gain-batch"), R22), 0.0,
                            "one SGD step on a gain over a batch of 4 through u^3: its coherent term n sum v^2 "
                            "(...)^2, order "
                            "one (bug: n^-1/2, the gain's gradient, a sum over the batch, keeping no parity "
                            "components)"),
    "tied-coherent-pair": (width(_review23("tied"), R23), 0.0,
                           "sum w u^2, u = y0 + z + n 2 w z + 1 + y1 + ... + y9: the coherent term 4 n sum w^2 z^2, "
                           "order "
                           "one (bug: n^-1/2, the tied products of u's components kept in the order they were formed, "
                           "dropping {w}, the 13th)"),
    "stacked-cross": (width(_review23("stacked"), R23), 0.5,
                      "sum (sum_k [a, b]_k [c, d]_k) a d = sum (a c + b d) a d: centered, n^1/2 (bug: n, a fixed-axis "
                      "sum keeping the pairing of a with d that no entry holds)"),
    "min-negceil-nonneg": (width(_review23("negceil"), R23), 1.0,
                           "sum min(sqrt(n) (1 + z^2), -1): -1 in every entry, n (bug: n^3/2, the ceiling read as "
                           "reached "
                           "only where the value is small)"),
    "fold-log-eps": (width(_review23("log-eps"), R23), 2.0,
                     "sum 1/sqrt((1 + z^2)/n^3 + exp(-2 log n)): n^-2 holds the denominator, n per entry, n^2 (bug: "
                     "n^5/2, the fold read as an epsilon)"),
    "power-shrinking": (width(_review23("shrinking"), R23), -1.5,
                        "sum z ((1 + a/n) ** (1/n) - 1) = sum z a / n^2: n^-3/2 (bug: n^-1/2, the shrinking exponent "
                        "read as a constant one)"),
    "clamp-hp-symmetric": (sized("n", N0, _clamp_hp, {"x": 0.0}), 0.5,
                           "sum lax.clamp(-c, sqrt(n) x, c), c a hyperparameter: the symmetric clip, centered, n^1/2 "
                           "(bug: n, a bound and its negation read as two one-sided bounds with a mean)"),
    "int-pow-sentinel": (width(_review23("int-pow-sentinel"), R23), 1.0,
                         "sum min(sqrt(n) z, 2.0 ** 100): the value itself, n (bug: n^3/2, 2 ** 100 read as a bound of "
                         "order one that the value reaches)"),
    "sentinel-sum": (width(_review23("sentinel-sum"), R23), 1.0,
                     "sum max(sqrt(n) z, -inf + 1): the value itself, n (bug: n^3/2, the sum's -inf dropped as a "
                     "safeguard, leaving a floor of 1)"),
    "negceil-clip": (width(_review24("negceil-clip"), R24), 1.0,
                     "sum clip(sqrt(n) (1 + z^2), -2, -1): -1 in every entry, n (bug: n^3/2, the minimum of the "
                     "floor's "
                     "output, a positive value no flag marks, read at the larger of the two scales)"),
    "negceil-relu": (width(_review24("negceil-relu"), R24), 1.0,
                     "sum min(relu(sqrt(n) (1 + z)), -1): -1 in every entry, n (bug: n^3/2, relu's output taken as "
                     "possibly negative)"),
    "eps-floor-unflagged": (width(_review24("eps-floor"), R24), 0.0,
                            "sum max((1 + z^2)/n sign(1 + y^2), 1e-8): the value, of n^-1 in each entry, n^0 (bug: n, "
                            "the epsilon read as a floor of order one over a value no flag marks positive)"),
    "floor-centered-small": (width(_review24("floor-centered"), R24), 1.0,
                             "sum max(z / sqrt(n), 1): 1 in every entry, n (bug: n^1/2, a centered value's bound read "
                             "only as the ReLU of the value)"),
    "cap-large": (width(_review24("cap-large"), R24), 0.5,
                  "sum z min(sqrt(n) (1 + z + z^2), 1): 1 in every entry times a centered z, n^1/2 (bug: n^3/2, the "
                  "cap "
                  "keeping the value's components above its own scale)"),
    "eps-square": (width(_review24("eps-square"), R24), 1.5,
                   "sum 1/sqrt((1 + z^2)/n + square(1e-4)): the folded epsilon taken in its limit, n^1/2 per entry, "
                   "n^3/2 (bug: n, square(1e-4) not folded, a term of order one)"),
    "grow-dev-shrink": (width(_review24("grow-dev"), R24), -0.5,
                        "sum y ((1 + sqrt(n) z^2) ** (1/n) - 1) = sum y log(sqrt(n) z^2) / n: centered, n^-1/2 (bug: "
                        "n^0, the growing deviation times the shrinking exponent read as y d)"),
    "pow-size-slope": (width(_review24("pow-size"), R24), 1.0,
                       "sum z (1 - z/n) ** n = sum z exp(-z), whose mean is -e^1/2: n (bug: n^1/2, the power read at "
                       "the base size's exponent, its slope that of 1 - z/n)"),
    "int-pow-size-slope": (width(_review24("int-pow-size"), R24), 1.0,
                           "sum z (1 - z/n) ** n with an integer n (integer_pow): n, as pow-size-slope"),
    "tied-coherent-pair-13": (width(_review24("tied-13"), R24), 0.0,
                              "sum w u^2 with u = y0 + z + n 2 w z + 1 + y1 + ... + y10: 13 components of one size, "
                              "the coherent term 4 n sum w^2 z^2 of order one (bug: n^-1/2, {w, z} dropped at the "
                              "cap)"),
    "crowded-late-pair": (width(_review24("crowded-late"), R24), 1.0,
                          "sum u^2 y9 y10 with u = 1 + z + y0 + ... + y10: E[u^2 y9 y10] = 2, n (bug: n^1/2, the pair "
                          "{y9, y10} formed after the 24 components the cap keeps)"),
    "crowded-pair": (width(_review24("crowded"), R24), 1.0,
                     "sum u^2 z y0 with u = 1 + z + y0 + ... + y10: E[u^2 z y0] = 2, n (bug: n^1/2, u^2's twelve "
                     "singletons, its mean times each component, filling the cap before the pair {z, y0})"),
    "one-minus-clip": (width(_review26("one-minus-clip"), R26), 1.0,
                       "sum (1 - clip(sqrt(n) z, 0, 1)): 1 where z < 0, n (bug: an exact zero, the cap's output read "
                       "as "
                       "exactly the literal 1 in every entry)"),
    "relu-cap-pair": (width(_review26("relu-cap-pair"), R26), 1.0,
                      "sum z min(relu(sqrt(n) z), 1): z 1(z > 0) in the limit, n (bug: n^1/2, the cap read as 1 in "
                      "every "
                      "entry, without the ReLU's step)"),
    "hard-swish": (width(_review26("hard-swish"), R26), 1.5,
                   "sum hard_swish(sqrt(n) z): relu(sqrt(n) z) in the limit, n^3/2 (bug: n, relu6's cap read as 6 in "
                   "every entry)"),
    "compound-varying": (width(_review26("compound-varying"), R26), 0.5,
                         "sum y0 (1 - z/n^2)^n: y0 times a value near one, n^1/2 (bug: n^-1/2, exp(t d) read at the "
                         "scale of t d)"),
    "compound-site": (sized("n", N0, _compound_site, {"z": 0.0}), ("deficit", 0.0),
                      "sum y (1 - z x/n)^n = sum y exp(-z x): a compounding, no site of its own (bug: -1, a power's "
                      "site on 1 - z x/n asking z x/n at the scale of 1)"),
    "hp-negfloor": (sized("n", N0, _negfloor_hp, {"x": 0.0}), 1.0,
                    "sum (c + max(x / sqrt(n), -c)), c a hyperparameter: n c, n (bug: an exact zero, -c taken "
                    "positive and cancelled against c)"),
    "fused-center-row": (width(_fused_side("center"), R27), 0.5,
                         "q . k of a fused projection beside its first row centered by a keepdims mean: n^1/2 (bug: n, "
                         "every cut dropped where the size-1 mean met a block)"),
    "fused-cummean": (width(_fused_side("cummean"), {**R27, "U": -0.5}), 0.5,
                      "the same beside a running mean over the sequence of a second fused projection, its count "
                      "(S, 1): n^1/2 (bug: n)"),
    "fused-stack-row": (width(_fused_side("stack-row"), R27), 0.5,
                        "the same beside two vectors stacked and scaled by a row broadcast over the stack: n^1/2 "
                        "(bug: n)"),
    "fused-gain-rows": (width(_gain_rows, {"W": -0.5, "g": 0.0, **{f"x{t}": 0.0 for t in range(8)}}), 0.5,
                        "q . k of a fused projection times a gain reshaped to (1, 2n), over stacked rows less the "
                        "last: "
                        "n^1/2 (bug: n, the size-1 axis read as part of the gain and the dropped row cutting it apart "
                        "from q and k)"),
    "fused-token-rows": (width(_token_rows, {"W": -0.5, "c": 0.0, **{f"x{t}": 0.0 for t in range(3)}}), 0.5,
                         "q . k of a fused projection of a batch's second row, scaled by a (1, n) gain broadcast over "
                         "the batch: n^1/2 (bug: n, the gain's axis of size one cut at the row, which raised and "
                         "dropped "
                         "every cut)"),
    "negneg-odd": (sized("n", N0, _negated_bound("negnegneg"), {"w": 0.0, "v": 0.0}), 0.0,
                   "sum max(w / sqrt(n), -(-(-c))), c a hyperparameter of 1: -1 below every entry, the centered "
                   "sum, n^0 (bug: n, -(-c) not known to be positive)"),
    "momentum-fixed-steps": (sized("B", 8, _momentum_fixed_steps, {"w": 0.0}),
                             ("order", {"hp:rate": -2.0}, (0, 1, 2.0)),
                             "t <- g + (1 - r) t over 4 steps, r at B^-2: its decay r T short by B^-2 (bug: no decay "
                             "requirement, the rate free below B^0, the gradient's one term hiding it)"),
    "lion-momentum-rate": (sized("B", 8, _carry_decay("lion"), {"w": 0.0}), ("order", {"hp:r1": 1.0}, (0, 0, 0.0)),
                           "Lion's m <- (1 - r2) m + r2 g, (1 - r1) m inside its sign: r1 at B^1 misses nothing, the "
                           "decay being r2's (bug: r1 read as the decay, the larger deviation of any carry product)"),
    "carry-factor-elsewhere": (sized("B", 8, _carry_decay("side"), {"w": 0.0}), ("order", {"hp:r": -1.0}, (0, 0, 0.0)),
                               "a running sum t <- g + t, (1 - r) t only in the update: no decay, r free (bug: r read "
                               "as the decay, pinned at B^0)"),
    "carry-factor-double": (sized("B", 8, _carry_decay("double"), {"w": 0.0}), ("order", {"hp:s": -1.0}, (0, 0, 0.0)),
                            "t <- g + (1 - r)((1 - s) t): the decay is the larger of r and s, so s at B^-1 misses "
                            "nothing while r holds it (bug: only the inner factor s read)"),
    "carry-decay-sub": (sized("B", 8, _carry_decay("sub"), {"w": 0.0}), ("order", {"hp:r": -2.0}, (0, 1, 2.0)),
                        "t <- t + g - r t over 4 steps, r at B^-2: its decay r T short by B^-2, as written "
                        "g + (1 - r) t (bug: no decay requirement, no product of the carry by a factor near one)"),
    "carry-decay-lerp": (sized("B", 8, _carry_decay("lerp"), {"w": 0.0}),
                         ("order", {"hp:r": -2.0, "hp:lr": 2.0}, (0, 1, 2.0)),
                         "t <- t + r (g - t) (PyTorch's lerp_) over 4 steps, r at B^-2 and lr at B^2 (the update "
                         "lr r g at its scale): its decay r T short by B^-2 (bug: no decay requirement, r free along "
                         "lr r)"),
    "carry-decay-quotient": (sized("B", 8, _carry_decay("quotient"), {"w": 0.0}),
                             ("order", {"hp:r": -2.0}, (0, 2, 4.0)),
                             "t <- g + t / (1 + r) over 4 steps, r at B^-2: short by B^-2 twice, its decay r T and r "
                             "beside 1 in the quotient's denominator (bug: the latter alone, a quotient by a factor "
                             "near one not read as a decay)"),
    "l2-decay-pow": (sized("B", 8, _l2_decay("pow"), {"w": 0.0}), ("order", {"hp:lam": -2.0}, (0, 1, 2.0)),
                     "SGD with lam / 2 sum(w ** 2) over 4 steps, lam at B^-2: the decay lr lam T short by B^-2 (bug: "
                     "no decay requirement, autodiff's w ** 1 not passed on)"),
    "l2-decay-vdot": (sized("B", 8, _l2_decay("vdot"), {"w": 0.0}), ("order", {"hp:lam": -2.0}, (0, 1, 2.0)),
                      "SGD with lam / 2 vdot(w, w) over 4 steps, lam at B^-2: the decay lr lam T short by B^-2, as "
                      "written sum(w ** 2) (bug: twice, the penalty an objective whose gradient the loss squares)"),
    "weightnorm-no-decay": (sized("B", 8, _weightnorm_steps, {"v": 0.0}), ("order", {"hp:lr": -1.0}, (0, 3, 4.0)),
                            "SGD on w = g v / |v| over 4 steps, lr at B^-1: the learned changes of g, v and g v short "
                            "by B^-1 each where the loss squares them, and no decay (bug: v times its gradient's "
                            "scalars read as a decay at lr g^2 / |v|^2, a coefficient made of the data and "
                            "parameters)"),
    "sam-readout": (sized("n", N0, _sam_readout, {"W": 0.0, "u": -1.0}),
                    ("order", {"hp:rho": -1.0, "hp:lr/W": 1.0, "hp:lr/u": -1.0}, (0, 1, 0.5)),
                    "SAM's radius for a readout at n^-1, the learning rates at muP: the perturbation reaches the "
                    "residual at the perturbed point n^-1/2 short (rho at n^-1/2 meets, as SAM's layerwise rule has "
                    "it), seen only through the derivative 2 r ** 1 of a square the program never evaluates (bug: met, "
                    "x ** 1 read as the identity and its input compared nowhere)"),
    "penalty-shared": (sized("n", N0, _penalty_mlp(), {"W": 0.0, "u": -0.5}),
                       ("order", {"hp:lr/W": -1.0, "hp:lr/u": -1.0, "hp:l2": 1.0}, (0, 1, 1.5)),
                       "SGD with a penalty l2 / 2 (|W|^2 + |u|^2) written in the loss, l2 at n^1 and both learning "
                       "rates at n^-1 (lr l2 of order one), the readout at n^-1/2: W's learned change short by n^-3/2 "
                       "at the tanh, its decay no learned change (bug: met, the penalty's gradient l2 W counted as W's "
                       "learned change)"),
    "penalty-positional": (sized("n", N0, _penalty_mlp("positional"), {"W": 0.0, "u": -0.5}),
                           ("order", {"hp:lr/W": -1.0, "hp:lr/u": -1.0, "hp:l2": 1.0}, (0, 1, 1.5)),
                           "penalty-shared with the parameters the loss's second argument, jax.grad(loss, 1) (bug: "
                           "met, "
                           "argnums given by position read as 0, the data's leaves differentiated and the penalty an "
                           "objective)"),
    "penalty-npint": (sized("n", N0, _penalty_mlp("npint"), {"W": 0.0, "u": -0.5}),
                      ("order", {"hp:lr/W": -1.0, "hp:lr/u": -1.0, "hp:l2": 1.0}, (0, 1, 1.5)),
                      "penalty-positional with argnums=np.int64(1) (bug: a TypeError, a numpy integer read as a "
                      "sequence)"),
    "penalty-jit": (sized("n", N0, _penalty_mlp("jit"), {"W": 0.0, "u": -0.5}),
                    ("order", {"hp:lr/W": -1.0, "hp:lr/u": -1.0, "hp:l2": 1.0}, (0, 1, 1.5)),
                    "penalty-shared with the loss jitted, jax.grad(jax.jit(loss)) (bug: met, the loss one call whose "
                    "summands were never read, the penalty an objective)"),
    "penalty-negative": (sized("n", N0, _penalty_mlp("negative"), {"W": 0.0, "u": -0.5}),
                         ("order", {"hp:lr/W": -1.0, "hp:lr/u": -1.0, "hp:l2": 1.0}, (0, 1, 1.5)),
                         "penalty-shared with the parameters the last argument, jax.grad(loss, -1) (bug: met, the "
                         "data read as differentiated and the penalty an objective)"),
    "penalty-checkpoint": (sized("n", N0, _penalty_mlp("checkpoint"), {"W": 0.0, "u": -0.5}),
                           ("order", {"hp:lr/W": -1.0, "hp:lr/u": -1.0, "hp:l2": 1.0}, (0, 1, 1.5)),
                           "penalty-shared with the loss under jax.checkpoint (bug: met, the loss one call)"),
    "ema-rate-alike": (sized("n", N0, _decay_rates("ema"), {"W": 0.0, "V": -0.5, "u": -1.0}), ("shared", []),
                       "one moving average's rate for every weight decays each alike, which one value meets for all "
                       "or for none: no shared-hyperparameter notice (bug: named)"),
    "wd-rates-differ": (sized("n", N0, _decay_rates("wd"), {"W": 0.0, "V": -0.5, "u": -1.0}), ("shared", ["hp:rate"]),
                        "one weight decay for weights with learning rates of their own decays each at its own rate: "
                        "the notice names it"),
    "aux-weight-argument": (sized("n", N0, _aux_weight, {"W": 0.0, "V": -0.5, "u": -1.0}), ("shared", ["hp:lr"]),
                            "an auxiliary objective weighed by a hyperparameter the loss takes as an argument is an "
                            "objective of its own, so the shared-hyperparameter notice names lr alone (bug: aux too, "
                            "the two objectives one)"),
    "decay-literal-cancel": (sized("B", 8, _decay_forms33("cancel"), {"w": 0.0}),
                             ("order", {"hp:r": -2.0}, (0, 1, 2.0)),
                             "t <- g + ((1 - r) t B) / B over 4 steps, r at B^-2: its decay r T short by B^-2, as "
                             "g + (1 - r) t (bug: no decay requirement, the literal B taking the carry's part)"),
    "decay-ema-from-zero": (sized("B", 8, _decay_forms33("ema0"), {"w": 0.0}), ("term", "term:decay:hp:r", 0.0),
                            "an average of the weights started at zero, e <- (1 - r) e + r w, the weights under their "
                            "own weight decay: e's decay r T at its scale as written (bug: no such requirement, e's "
                            "rate read as the weights' lr wd through the parts it shares with them)"),
    "decay-quotient-wd": (sized("B", 8, _decay_forms33("prox"), {"w": 0.0}), ("term", "term:decay:hp:lr + hp:wd", 0.0),
                          "a weight decay written as a quotient, w <- (w - lr g) / (1 + lr wd), lr wd of order one: "
                          "the decay lr wd T at its scale as written (bug: rate 0, every part of the quotient tagged "
                          "with lr and wd at w's own scale, read before the new carry's factor)"),
    "carry-decay-select": (sized("B", 8, _carry_decay("select"), {"w": 0.0}), ("order", {"hp:r": -2.0}, (0, 1, 2.0)),
                           "t <- where(isfinite(g), g + (1 - r) t, t) over 4 steps (optax's apply_if_finite), r at "
                           "B^-2: its decay r T short by B^-2 (bug: no decay requirement, the select dropping it)"),
    "carry-decay-cond": (sized("B", 8, _carry_decay("cond"), {"w": 0.0}), ("order", {"hp:r": -2.0}, (0, 1, 2.0)),
                         "t <- cond(all(isfinite(g)), g + (1 - r) t, t) over 4 steps (NovoGrad's first step), r at "
                         "B^-2: its decay r T short by B^-2 (bug: no decay requirement, the cond's branches unread)"),
    "carry-decay-layout": (sized("B", 8, _carry_decay("layout"), {"w": 0.0}), ("order", {"hp:r": -2.0}, (0, 1, 2.0)),
                           "t <- (g + (1 - r) t)[None, :].T.reshape(8) over 4 steps, r at B^-2: its decay r T short "
                           "by B^-2 (bug: no decay requirement, a transpose and a reshape dropping it)"),
    "carry-decay-mask": (sized("B", 8, _carry_decay("mask"), {"w": 0.0}), ("order", {"hp:r": -2.0}, (0, 1, 2.0)),
                         "t <- g + (1 - r) t 1(x > 0) over 4 steps, r at B^-2: where the mask keeps the carry its "
                         "decay r T is short by B^-2 (bug: no decay requirement, the mask taken for no coefficient)"),
    "carry-factor-jit-twice": (sized("B", 8, _carry_decay("jit-twice"), {"w": 0.0}),
                               ("order", {"hp:r": -1.0}, (0, 0, 0.0)),
                               "a jitted (1 - r) a scaling the carry in the update and the gradient in a running sum "
                               "t <- t + (1 - r) g: no decay, r free (bug: the first call's mark left on the second's "
                               "variables, r read as the decay)"),
    "fused-dead-rows": (sized("n", N0, _dead_rows, {}),
                        ("order", {"W": 2.0, "c": 0.0, "pos": 0.0, "w": -1.0, "hp:lr/c": 1.0, "hp:lr/pos": 1.0,
                                   "hp:lr/w": -1.0}, (0, 0, 0.0)),
                        "W read by rows of a cut position table that no output reads, at n^2: no requirement (bug: "
                        "the unread rows' tanh holding W at n^0, the rewritten program not pruned)"),
    "ln-unread-rows": (sized("n", N0, _ln_unread_rows(False), {}),
                       ("order", {"W": -0.5, "g": -0.5, "pos": -0.5, "w": -0.5}, (0, 0, 0.0)),
                       "a position table read at its first row through Flax's LayerNorm: the cut at that row leaves "
                       "the other rows' LayerNorm as it was, and the answer meets every requirement (bug: their "
                       "statistics' inner square a site of its own, n^-1 short at every exponent)"),
    "ln-unread-rows-jit": (sized("n", N0, _ln_unread_rows(True), {}),
                           ("order", {"W": -0.5, "g": -0.5, "pos": -0.5, "w": -0.5}, (0, 0, 0.0)),
                           "ln-unread-rows with the LayerNorm jitted: the unread rows' zero gradient passes into the "
                           "jitted function as a block of zeros (bug: their statistics' inner square a site of its "
                           "own, the zeros left behind at the call)"),
    "decay-through-carry": (sized("B", 8, _decay_forms("sf"), {"w": 0.0}), ("order", {"hp:wd": -2.0}, (0, 1, 2.0)),
                            "schedule-free's z <- z - lr (g + wd w), w <- (1 - r) z + r w over 4 steps, wd at B^-2: "
                            "z's decay lr wd T, through the parameters it starts at, short by B^-2 (bug: no decay "
                            "requirement on z, wd free)"),
    "decay-literal-after": (sized("B", 8, _decay_forms("after"), {"w": 0.0}), ("order", {"hp:lr": 1.0}, (0, 0, 0.0)),
                            "w <- w - lr (g + wd w) / B over 4 steps, lr at B^1: the decay lr wd T / B at its scale "
                            "with wd at B^0 (bug: the literal 1 / B's exponent dropped, the decay read as lr wd)"),
    "decay-scatter": (sized("B", 8, _decay_forms("scatter"), {"w": 0.0}), ("order", {"hp:wd": -2.0}, (0, 1, 2.0)),
                      "w <- (w (1 - lr wd)).at[rows].add(-lr g[rows]) over 4 steps, wd at B^-2: the decay lr wd T "
                      "short by B^-2 (bug: no decay requirement, the scatter dropping it)"),
    "decay-replicas": (sized("B", 8, _decay_forms("replicas"), {"w": 0.0}), ("order", {"hp:wd": -2.0}, (0, 1, 2.0)),
                       "two replicas each taking a step with weight decay, their mean kept, over 4 steps, wd at B^-2: "
                       "the decay lr wd T short by B^-2 (bug: no decay requirement, the mean dropping it)"),
    "decay-packed-first": (sized("B", 8, _decay_forms("packed"), {"w": 0.0}), ("order", {"hp:r": -2.0}, (0, 1, 2.0)),
                           "a state [m; v] split m first, m <- g + (1 - r) m beside a running sum v, over 4 steps, r "
                           "at "
                           "B^-2: m's decay r T short by B^-2 (bug: no decay requirement, the split's first piece "
                           "unmarked)"),
    "decay-rate-statistic": (sized("B", 8, _decay_forms("statistic"), {"w": 0.0}),
                             ("order", {"hp:r": -2.0}, (0, 1, 2.0)),
                             "t <- g + (1 - r mean(x^2)) t over 4 steps, r at B^-2: the decay r mean(x^2) T short by "
                             "B^-2 (bug: no decay requirement, a rate made of a hyperparameter times a statistic of "
                             "the data not read)"),
    "shrinking-loop": (sized("B", 8, _shrinking_loop, {"w": 0.0}), "refused",
                       "a loop of 64 / B steps as B grows: refused, a loop being read as it grows (bug: read as a "
                       "loop of fixed length, every exponent of a batch-size program at 0)"),
    "negneg-bound": (sized("n", N0, _negated_bound("negneg"), {"w": 0.0, "v": 0.0}), 1.0,
                     "sum max(w / sqrt(n), -(-c)), c a hyperparameter of 1: c in every entry, n (bug: n^0, every "
                     "negated bound read below zero)"),
    "negmin-bound": (sized("n", N0, _negated_bound("negmin"), {"w": 0.0, "v": 0.0}), 1.0,
                     "sum max(w / sqrt(n), -min v), v centered: -min v is positive, n (bug: n^0, read below zero)"),
    "fused-row-squeeze": (width(_fused_rows("row0"), R27), 0.5,
                          "q . k for q, k the blocks of (X W^T)[0], a slice and a squeeze: n^1/2 (bug: n, the blocks "
                          "joined at the squeeze)"),
    "fused-rev": (width(_fused_rows("rev"), R27), 0.5,
                  "the same with the rows reversed along the sequence: n^1/2 (bug: n, joined at the reversal)"),
    "fused-cumsum": (width(_fused_rows("cumsum"), R27), 0.5,
                     "the same after prefix sums along the sequence: n^1/2 (bug: n, joined at the prefix sum)"),
    "fused-pad": (width(_fused_rows("pad"), R27), 0.5,
                  "the same after a token shift, a pad along the sequence: n^1/2 (bug: n, joined at the pad)"),
    "decay-not-initial": (width(_decay_and_tanh, {"w": 0.0, "v": 0.0}), ("order", {"w": -0.5}, (0, 1, 1.0)),
                          "w at n^-1/2: its decay w n short and tanh(w)'s term of the initial w short, the decay "
                          "counted among the later terms (bug: (0, 0, 0.5), its label read as the origin init:w)"),
    "undiscounted": (width(_undiscounted, {"v": 0.0}), ("order", {}, (0, 0, 0.0)),
                     "sum v cumprod(1, ..., 1) meets every requirement: no decay for a product of ones (bug: a decay "
                     "of n^-1e9)"),
    "bound-literal-first": (sized("n", N0, _literal_bound_first, {"x": 0.0}), 0.5,
                            "sum x min(-1, c/n), c a hyperparameter: -1 times a centered sum, n^1/2 (bug: n^-1/2, the "
                            "literal -1 taken positive, so that c/n, below it in scale, read as the minimum)"),
    "max-negative-floor": (width(_review22("max-negative-floor"), R22), 0.0,
                           "sum max((1 + w^2)/sqrt(n), -1)^2: the value itself squared, (1 + w^2)^2/n in each entry, "
                           "n^0 "
                           "(bug: n, a floor below zero read as the output where the value is small)"),
    "bound-scalar": (width(_review22("bound-scalar"), R22), 0.5,
                     "sum x min(mean(x^2), 1): x times a scalar of order one, n^1/2 (bug: an error, the bound's mean "
                     "set "
                     "on a scalar that carries no parity components, as a warmup factor min(t / T, 1) is)"),
    "power-size": (width(_review22("power-size"), R22), 0.5,
                   "sum x (1 - (1 - a/n) ** n): (1 - exp(-a)) sum x, n^1/2 (bug: n^-1/2, a power near one read as near "
                   "one "
                   "whatever its exponent)"),
    "centered-draw": (width(_parity_mean("draw"), {"w": 0.0, "V": 0.0, "W": -0.5, "x": 0.0, "y": 0.0}), 0.5,
                      "sum eps |w|, eps drawn by jax.random: centered, n^1/2 (bug: n, the draw, which carries no "
                      "parity "
                      "components, read as even at its scale, so its product with |w| had a mean)"),
    "centered-fixed-sum": (width(_parity_mean("fixed-sum"), {"w": 0.0, "V": 0.0, "W": -0.5, "x": 0.0, "y": 0.0}), 0.5,
                           "sum (V 1_4) |w|: centered, n^1/2 (bug: n, the fixed-axis sum read as even)"),
    "mean-two-zhats": (width(_parity_mean("two-zhats"), {"w": 0.0, "V": 0.0, "W": -0.5, "x": 0.0, "y": 0.0}), 1.0,
                       "sum tanh((W x)(W (x + y/2))): the two Z-hats of one matrix correlate, a mean, n (bug: n^1/2, "
                       "the "
                       "covariance's mean missing from the product's parity components, so tanh dropped it)"),
    "mean-own-fixed-sum": (width(_parity_mean("own-fixed-sum"), {"w": 0.0, "V": 0.0, "W": -0.5, "x": 0.0, "y": 0.0}),
                           1.0,
                           "sum tanh(w (w 1_4^T) 1_4): 4 w^2 in each entry, a mean, n (bug: n^1/2)"),
    "exp-small-log": (width(_review20("small-log"), {"x": 0.0, "y": 0.0, "z": 0.0, "X": 0.0}), 1.0,
                      "sum exp(log(1 + x^2) / n): about 1 in each entry, n, measured 1.00 (bug: n^0, the exponential's "
                      "1 lost where its input holds a log n of zero)"),
    "exp-select-logs": (width(_review20("select-logs"), {"x": 0.0, "y": 0.0, "z": 0.0, "X": 0.0}), 2.0,
                        "sum exp(where(x > 0, log(n a), log(n b))): n in each entry, n^2, measured 2.00 (bug: n, the "
                        "select dropping its cases' log n)"),
    "exp-mean-logs": (width(_review20("mean-logs"), {"x": 0.0, "y": 0.0, "z": 0.0, "X": 0.0}), 2.0,
                      "sum over n rows of exp(mean of 4 logs of n-sized values): n per row, n^2, measured 2.00 (bug: "
                      "n, the sum over a fixed axis dropping its log n)"),
    "expm1-log": (width(_review20("expm1-log"), {"x": 0.0, "y": 0.0, "z": 0.0, "X": 0.0}), 2.0,
                  "sum expm1(log(n (1 + x^2))): n in each entry, n^2, measured 2.00 (bug: n)"),
    "cosh-log": (width(_review20("cosh-log"), {"x": 0.0, "y": 0.0, "z": 0.0, "X": 0.0}), 2.0,
                 "sum cosh(log(n (1 + x^2))): n / 2 in each entry, n^2, measured 2.00 (bug: refused)"),
    "sigmoid-log": (width(_review20("sigmoid-log"), {"x": 0.0, "y": 0.0, "z": 0.0, "X": 0.0}), 0.0,
                    "sum sigmoid(log((1 + x^2) / n)): about (1 + x^2) / n in each entry, n^0, measured 0.01 (bug: n, "
                    "the logistic read at order one)"),
    "safe-times-middle": (width(_review20("middle-product"), {"x": 0.0, "y": 0.0, "z": 0.0, "X": 0.0}), 2.0,
                          "count of tanh(x y^T) > 1e-3 * 500: a fraction of n^2 entries, n^2, measured 2.01 (bug: an "
                          "exact zero, the product of a safeguard and a constant taken for an infinity)"),
    "near-one-power": (width(_review20("near-one-power"), {"x": 0.0, "y": 0.0, "z": 0.0, "X": 0.0}), 0.5,
                       "sum sqrt(1 - a^2), a = exp(-x^2 / n): n^-1/2 in each entry, n^1/2 (bug: n, a ** 2 of a value "
                       "near one read at order one)"),
    "vector-select-matrix": (width(_vector_plus_matrix("select"), {"x": 0.0, "y": 0.0, "z": 0.0}), 1.5,
                             "sum where(tril, tanh(x y^T), z_i): the z_i above the diagonal, n z's centered sum, "
                             "n^3/2, "
                             "measured 1.52 (bug: n^2, the vector a constant map with a mean along both axes)"),
    "vector-concat-matrix": (width(_vector_plus_matrix("concat"), {"x": 0.0, "y": 0.0, "z": 0.0}), 1.5,
                             "sum concatenate([tanh(x y^T), z_i broadcast], 1): n^3/2, measured 1.48 (bug: n^2)"),
    "max-mask-bias": (width(_sentinel_bound("mask-bias"), {"x": 0.0}), 1.0,
                      "sum max(x, where(i < n/2, 0, -1e9)): relu(x) on half the entries, n, measured 1.01 (bug: n^1/2, "
                      "the mask's bias taken for a sentinel everywhere)"),
    "max-neg-ones": (width(_sentinel_bound("neg-ones"), {"x": 0.0}), 0.5,
                     "sum max(x, -1e9 ones(n)): sum x, n^1/2, measured 0.53 (bug: n, the product no safeguard)"),
    "eq-sentinel": (width(_sentinel_bound("eq"), {"x": 0.0}), 0.5,
                    "sum where(x == -1e9, 0, x): never equal, sum x, n^1/2, measured 0.53 (bug: an exact zero, x == "
                    "-1e9 "
                    "decided true)"),
    "zero-sentinel-floor": (width(_sentinel_bound("zero-floor"), {"x": 0.0}), 0.5,
                            "sum max(x - x, -1e9) + x: the exact zero kept, sum x, n^1/2, measured 0.53 (bug: n, the "
                            "zero "
                            "lifted to the sentinel's scale)"),
    "vector-plus-matrix-matvec": (width(_vector_plus_matrix("matvec"), {"x": 0.0, "y": 0.0, "z": 0.0}), 2.0,
                                  "(tanh(x y^T) + y_j) y summed: n^2, measured 2.00 (bug: n^3/2, the vector's "
                                  "dependences dropped, so y_j y_j did not pair)"),
    "barrier-stack-terms": (sized("n", 32, _barrier_stack, {"W": -0.5, "u": -1.5}), ("deficit", -1.0),
                            "a readout through an optimization barrier beside a scan's stacked outputs: its initial "
                            "term "
                            "short by 1, as without the barrier (bug: -1/2, the stack flattened into a new record "
                            "before "
                            "the barrier handed it back, so the readout's terms went to both outputs)"),
    "min-zero-not-guard": (width(_min_zero_guard, {"x": 0.0, "y": 0.0}), 0.5,
                           "c = min(|x|, 0), zero everywhere: c > 0 is no guard, and where(c > 0, x / n, x) . y is x . "
                           "y, n^1/2 (bug: n^-1/2, min(v, 0) read as a nonnegative value that only an exact zero "
                           "zeroes)"),
    "barrier-grad-mask": (width(_barrier_grad_mask, {"x": 0.0, "y": 0.0}), 0.5,
                          "x . grad_x sum where(m, h, 0) y through optimization_barrier((tanh x, x > 0)): n^1/2 (bug: "
                          "crashed on the float0 zero that autodiff binds for the comparison)"),
    "barrier-ones-terms": (sized("n", 32, _barrier_ones, {"W": -0.5, "u": -1.0}), ("deficit", -0.5),
                           "optimization_barrier((1 + c v, W x)) in an Adam step with W's learning rate n^-1/2 below "
                           "muP's: W's learned change short by 1/2 at the tanh (bug: met, the barrier's second output "
                           "given the first one's terms where the first is near one)"),
    "leaky-relu-one-term": (sized("width", 32, _mlp_act("leaky"), {"W0": 0.0, "wout": -1.0}), ("deficit", 0.0),
                            "jax.nn.leaky_relu, where(z >= 0, z, 0.01 z), in an MLP at muP: one instruction of z, its "
                            "output one term, so every requirement holds as with jax.nn.relu (bug: z's terms passed "
                            "through it, and the network's initial output fell short by 1/2 at the loss)"),
    "leaky-div-one-term": (sized("width", 32, _mlp_act("leaky-div"), {"W0": 0.0, "wout": -1.0}), ("deficit", 0.0),
                           "the same MLP with where(z >= 0, z, z / 100): one instruction of z, every requirement holds "
                           "(bug: short by 1/2, the quotient by a coefficient not seen as a multiple of z)"),
    "leaky-sum-one-term": (sized("width", 32, _mlp_act("leaky-sum"), {"W0": 0.0, "wout": -1.0}), ("deficit", 0.0),
                           "the same MLP with where(z > 0, z, z - 0.99 z): every requirement holds (bug: short by "
                           "1/2)"),
    "leaky-deep-one-term": (sized("width", 32, _mlp_act("leaky-deep"), {"W0": 0.0, "wout": -1.0}), ("deficit", 0.0),
                            "the same MLP with where(z >= 0, z, 0.5 (0.5 (0.2 (0.1 z)))): every requirement holds "
                            "(bug: "
                            "short by 1/2, four products past the walk's depth)"),
    "neg-sub-one-term": (sized("width", 32, _mlp_act("neg-sub"), {"W0": 0.0, "wout": -1.0}), ("deficit", 0.0),
                         "the same MLP with where(z > 0, z, 0 - z), |z| with its negation a subtraction: one "
                         "instruction "
                         "of z, every requirement holds (bug: short by 1/2, the subtraction's negation no polynomial "
                         "of z)"),
    "leaky-matrix-one-term": (sized("width", 32, _mlp_act(("leaky", "batch")), {"W0": 0.0, "wout": -1.0}),
                              ("deficit", 0.0),
                              "the same MLP with jax.nn.leaky_relu over a batch of n samples, z an n x n matrix: one "
                              "instruction of z (bug: short by 1/2, a matrix's polynomial not read)"),
    "sigmoid-tanh-one-term": (sized("width", 32, _mlp_act("sigmoid-tanh"), {"W0": 0.0, "wout": -1.0}),
                              ("deficit", 0.0),
                              "the same MLP with (1 + tanh(z / 2)) / 2, which is sigmoid(z): the literal belongs to "
                              "tanh's term as the logistic's own 1/2 does, every requirement holds (bug: the readout's "
                              "initial weights times the 1/2 a term of their own, short by 1/2)"),
    "elu-where-one-term": (sized("width", 32, _mlp_act("elu-where"), {"W0": 0.0, "wout": -1.0}), ("deficit", 0.0),
                           "the same MLP with where(z > 0, z, exp(z) - 1), an ELU: exp(z) - 1 is one term, expm1's, "
                           "every requirement holds (bug: it held z's own terms, short by 1/2)"),
    "ln-var-two-terms": (sized("width", 32, _mlp_act("ln-var2"), {"W0": 0.0, "wout": -1.0}), ("deficit", 0.0),
                         "the same MLP with a layer norm whose variance is mean(z^2) - mean(z)^2: autodiff's residual "
                         "rsqrt(v) / v is inside the normalization, as with jnp.var (bug: it compared the variance's "
                         "two terms, short by 1)"),
    "relu-as-sum-one-term": (sized("width", 32, _mlp_act("relu-sum"), {"W0": 0.0, "wout": -1.0}), ("deficit", 0.0),
                             "the same MLP with (z + |z|) / 2, which is relu(z): one instruction of z, every "
                             "requirement "
                             "holds as with max(z, 0) (bug: short by 1/2, z's own terms beside |z|'s)"),
    "eq-sentinel-matrix": (sized("width", 32, _mlp_act(("eq-sentinel", "batch")), {"W0": 0.0, "wout": -1.0}),
                           ("deficit", -0.5),
                           "the same MLP over a batch of n samples with where(z == -1e9, 0, z), the identity on a "
                           "matrix: "
                           "the network's initial output short by 1/2 as the identity's (bug: every requirement met, "
                           "the comparison of a matrix with a sentinel undecided and the select read as an "
                           "instruction)"),
    "sentinel-clip-no-site": (sized("width", 32, _mlp_act("max-sentinel"), {"W0": 0.0, "wout": -1.0}),
                              ("deficit", -0.5),
                              "the same MLP with max(z, -1e9), the identity: the network's initial output short by 1/2 "
                              "at the loss, as with no activation (bug: met, the bound a nonlinear instruction whose "
                              "output was one fresh term)"),
    "where-relu-one-term": (sized("width", 32, _mlp_act("where"), {"W0": 0.0, "wout": -1.0}), ("deficit", 0.0),
                            "the same MLP with where(z > 0, z, 0): every requirement holds"),
    "abs-where-one-term": (sized("width", 32, _mlp_act("abs-where"), {"W0": 0.0, "wout": -1.0}), ("deficit", 0.0),
                           "the same MLP with where(z > 0, z, -z), |z|: every requirement holds"),
    "max-relu-one-term": (sized("width", 32, _mlp_act("max"), {"W0": 0.0, "wout": -1.0}), ("deficit", 0.0),
                          "the same MLP with jax.nn.relu, a maximum: every requirement holds"),
    "where-relu-site": (sized("n", N0, _relu_site("where"), {"A": -0.5, "B": -1.0}), ("deficit", -0.5),
                        "where(z > 0, z, 0) for z = A x + B y with B y n^1/2 below A x: the comparison is a site, so "
                        "the smaller term falls short by 1/2 (bug: no site, no requirement, a ReLU written with where "
                        "leaving a solve over depth two answers where jnp.maximum pins one)"),
    "max-relu-site": (sized("n", N0, _relu_site("max"), {"A": -0.5, "B": -1.0}), ("deficit", -0.5),
                      "the same ReLU written as jnp.maximum(z, 0): short by 1/2 at the maximum"),
    "select-carry-decay": (sized("S", 8, _select_carry_decay, {}), 0.0,
                           "a moment of rate S^-1/2 kept where a mask fails, over S positions: its memory S^1/2 is "
                           "shorter than S, so it is of the input's order one, the step distributed over the decay "
                           "r h (bug: S^2, the decay hidden in one product with the step)"),
    "select-carry": (sized("L", L0, _select_carry, {}), 0.0,
                     "x <- where(W_l x0 > 0, x + 1/L, x) over L layers: a fraction of order one, the carry passing "
                     "through the select as a part of both cases (bug: refused, the carry hidden in a product)"),
    "sign-negated-constant": (width(_sign_negated_constant, {"x": 0.0}), 0.5,
                              "where(x > 0, c, -c) with c a jnp scalar the program closes over and negates: a sign, "
                              "n^1/2 (bug: n, the constant's value not carried through the negation)"),
    "sign-concatenated": (width(_sign_of("concatenated"), {"x": 0.0, "y": 0.0}), 0.5,
                          "where(concat(x > 0, y > 0), 1, -1), two signs: n^1/2 (bug: n)"),
    "select-dup-summand": (width(_select_dup, {"x": 0.0}), 1.0,
                           "sum where(x > 0, x + x, x) = sum x + x 1(x > 0): n, what both cases hold shared as often "
                           "as "
                           "the case holding it least (bug: n^1/2, every copy of x dropped from both cases)"),
    "select-one-minus-x": (width(_select_one_minus, {"x": 0.0}), 1.0,
                           "sum where(x > 0, 1 + x, 1 - x) - 1 = sum |x|: n, 1 - x being 1 + (-x) (bug: n^1/2, 1 - x "
                           "read as 1 + x and x shared by both cases)"),
    "select-sub-one": (width(_select_sub_one, {"x": 0.0, "y": 0.0}), 1.0,
                       "sum where(x > 0, y - 1, 1) x: the jump -2 1(x > 0) meets x, n (bug: n^1/2, y - 1 read as 1 + "
                       "y)"),
    "ones-product-cross": (width(_ones_product, {"x": 0.5, "y": 0.5, "z": 0.0}), 1.5,
                           "sum ((1 + x)(1 + y) - 1) z for x, y of n^1/2: x + y + x y, entries n, n^3/2 (bug: n, the "
                           "product's d1 d2 left out of its 1 + d)"),
    "neg-sum-pairs": (width(_neg_sum_pairs, {"x": 0.0, "a": 0.0, "b": 0.0, "c": 0.0}), 1.0,
                      "sum (x - (a b + c)) a b = -sum a^2 b^2 + ...: n, the negated sum keeping its summands (bug: "
                      "n^1/2, -(a b + c) a leaf that a b cannot pair with)"),
    "wick-aggregates": (width(_wick_aggregates, {"W": -0.5, "V": -0.5, "x": 0.0, "z": 0.0}), 1.0,
                        "sum (W x)(V x)(W y)(V y), y = x + z: the Wick pairing of the two products' factors, n "
                        "(measured 1.00; bug: n^1/2 with covariances read by mean slopes and parity alone, which "
                        "miss a pairing of two aggregates of matrices)"),
    "ema-minus-sum": (sized("S", 8, _ema_minus_sum, {"w": 0.0}), 0.0,
                      "h <- h - r (h - x_t) at r = S^-1/2: an EMA of order one (bug: S^2, the decay -r h inside a "
                      "negated product unseen, so the carry summed every increment)"),
    "flip-select-refused": (sized("L", L0, _flip_carry("select"), {"w": 0.0}), "refused",
                            "c <- where(W_l x > 0, -c, c) keeps |c| exactly, which the steps' products cannot tell "
                            "from a decay: refused (bug: an exact zero, both cases read as decays)"),
    "flip-cond-carry": (sized("L", L0, _flip_carry("cond"), {"w": 0.0}), 0.0,
                        "c <- lax.cond(s > 0, -c, c): the join of c and -c is the carry, of order one (bug: L^4, -c "
                        "an increment the size of the carry)"),
    "flip-flags-carry": (sized("L", L0, _flip_carry("flags"), {"w": 0.0}), 0.0,
                         "c <- where(flags[l], -c, c) + W_l x / L: the carry and L increments of 1/L, order one (bug: "
                         "L^4)"),
    "where-rev-shared": (width(_where_rev, {"a": 0.0, "b": 0.0}), 1.0,
                         "sum where(h > 0, h[::-1], h), h = a + b: h 1(h <= 0) has a mean, n (bug: n^1/2, the reversed "
                         "copy shared as h itself)"),
    "guard-not-site": (sized("n", N0, _guard_abs, {"a": 0.0, "b": -1.0, "x": 0.0}), ("deficit", 0.0),
                       "where(|a s| + |b s| > 0, x s, 0) guards against an exact zero, so it compares nothing (bug: "
                       "the guard a site, |b s| short by 1)"),
    "cos-uncentered": (width(_cos_uncentered, {"x": 0.0}), 1.0,
                       "sum cos(1 + x) x = E[-sin(1 + x)] Var(x) n: n (bug: n^1/2, cos read with no mean slope though "
                       "its input has a mean)"),
    "where-abs-times-x": (width(_where_abs_times, {"x": 0.0}), 0.5,
                          "sum where(x > 0, x, -x) x = sum |x| x, odd: n^1/2 (bug: n, the two parts' means cancelling "
                          "exactly unseen)"),
    "select-repeated-call": (width(_select_repeated("call"), {"a": 0.0, "u": 0.0, "v": 0.0}), 0.5,
                             "sum where(u > 0, relu(a) + v, relu(a)) u = sum relu(a) u + v u 1(u > 0), relu called "
                             "twice: centered, n^1/2 (bug: n, the two calls read as two values, each case's part with "
                             "a mean)"),
    "select-repeated-op": (width(_select_repeated("op"), {"a": 0.0, "u": 0.0, "v": 0.0}), 0.5,
                           "the same with tanh(a + 1) written twice, a literal among its inputs: n^1/2 (bug: n)"),
    "cse-iota-twin": (width(_cse_iota, {"x": 0.0, "c": 0.0}), 1.5,
                      "sum arange(32) c + sum arange(n) x at base n = 32: two instructions, the second n^3/2 (bug: "
                      "n^1/2, the aranges shared because they agree in the base trace)"),
    "cse-call-literal": (width(_cse_call_literal, {"x": 0.0, "y": 0.0}), 3.0,
                         "jit(x 1.0) and jit(x n/32), equal at the base: sum (x n/32)^2 is n^3 (bug: n, the calls "
                         "shared, their jaxprs compared in the base trace only)"),
    "shared-body": (width(_shared_body("c"), {"x": 0.0, "c": 0.0}), 0.5,
                    "|c| |x| for c of a fixed length 32 and x of the width, one jitted norm, at base n = 32: n^1/2 "
                    "(bug: "
                    "n, the body JAX shares between the two calls read with the second call's axes for both)"),
    "shared-body-width-first": (width(_shared_body("x"), {"x": 0.0, "c": 0.0}), 0.5,
                                "|x| |c| as shared-body, the width's call first: n^1/2 (bug: n^0, both calls read "
                                "with the fixed axis)"),
    "stored-copy-where": (sized("n", 32, _stored_copy("where"), {"W": -0.5, "lr": 0.0}), 0.0,
                          "x0 = where(p, w, x0) beside SGD on w: |x0 - w|^2 is a change's, n^0 (bug: n, the select "
                          "a record of its own that cancels nothing)"),
    "stored-copy-first-step": (sized("n", 32, _stored_copy("first"), {"W": -0.5, "lr": 0.0}), 0.0,
                               "x0 = cond(t == 0, w, x0) in a loop of 4 steps, Mechanic's x0: n^0 (bug: n, the "
                               "branches joined)"),
    "mask-transposed-elsewhere": (sized("S", 8, _mask_transposed(True), {"w": 0.0}), 2.0,
                                  "where(m & (x > 0), x, 0) summed over S x S positions, m = q < q.T, beside a term "
                                  "that reads m.T: S^2, as without it (bug: refused, the transpose marked m itself "
                                  "as counted from either side)"),
    "mask-transposed-alone": (sized("S", 8, _mask_transposed(False), {"w": 0.0}), 2.0,
                              "the same without the m.T term: S^2"),
    "carry-roll": (sized("S", 8, _carry_form("roll"), {"w": 0.0}), 2.0,
                   "c <- roll(c, 1) + x_t over S positions, x of mean 1: every entry sums S increments, |c|^2 ~ S^2 "
                   "(bug: refused, the rolled copy not known as the carry)"),
    "carry-negated-alone": (sized("S", 8, _carry_form("neg"), {"w": 0.0}), "refused",
                            "c <- x_t - c alternates, so the means cancel: refused, how much of the mean adds up set "
                            "by the flips (bug: S^2, the negated carry passed through as the carry)"),
    "carry-flip-mean": (sized("S", 8, _carry_flip("mean"), {"w": 0.0}), "refused",
                        "c <- where(flags[t], -c, c) + x_t, x of mean 1: the flips cancel the mean, c ~ S^1/2 "
                        "(bug: S^2, the flipped carry read as the carry)"),
    "carry-flip-case-mean": (sized("S", 8, _carry_flip("case-mean"), {"w": 0.0}), "refused",
                             "c <- where(flags[t], -c, c + x_t): S^1 measured (bug: S^2)"),
    "carry-negated-centered": (sized("S", 8, _carry_flip("negated-centered"), {"w": 0.0}), 1.0,
                               "c <- W_t x0 - c: centered increments add up whatever their signs, c ~ S^1/2 (bug: "
                               "refused as no carry plus an increment)"),
    "carry-flip-case-centered": (sized("S", 8, _carry_flip("case-centered"), {"w": 0.0}), 1.0,
                                 "c <- where(flags[t], -c + W_t x0, c + W_t x0), c ~ S^1/2 (bug: refused)"),
    "carry-nested-cases": (sized("S", 8, _carry_flip("nested"), {"w": 0.0}), 2.0,
                           "c <- cond(t even, cond(3 | t, c + x_t, rev(c) + x_t), c) + z_t: c ~ S (bug: refused, a "
                           "case taking entries that differ by case read as a replaced carry)"),
    "switch-zero-refused": (sized("L", L0, _switch_to("zero"), {"w": 0.0}), "refused",
                            "c <- where(l < L/2, c + z_l, 0) is zero after L/2: refused as a replacement by an exact "
                            "zero (bug: L^0, the zero case dropped before the check)"),
    "switch-flags-refused": (sized("L", L0, _switch_to("flags"), {"w": 0.0}), "refused",
                             "c <- where(flags[l], z_l, c) by a closed-over flag table keeps the last z_l: refused as "
                             "a comparison's switch is (bug: L^1/2, the cases joined)"),
    "rev-neg-select": (width(_rev_neg_select, {"y": 0.0}), 1.0,
                       "sum where(y > 0, y, rev(-y)) y has the mean of y^2 1(y > 0): n (bug: n^1/2, the reversed "
                       "negation read as -y, the select as |y|)"),
    "abs-of-sum": (width(_abs_of_sum, {"a": 0.0, "b": 0.0}), 0.5,
                   "sum where(h > 0, h, -h) h for h = a + b, |h| h odd: n^1/2 (bug: n, the negated sum's summands "
                   "split before the value and its negation were seen)"),
    "split-select": (width(_split_select, {"X": 0.0}), 1.0,
                     "a, b = split(tanh(X)): sum where(a > 0, a, b), two halves of their own, n (bug: n^1/2, both "
                     "halves one record)"),
    "cos-small-mean": (width(_cos_small_mean, {"x": 0.0}), 0.5,
                       "sum cos(a x + a) x, a = n^-1/4: E[-sin u] ~ a, so a n a is n^1/2, the fluctuation's n^1/2 "
                       "(bug: n^3/4, the mean slope's lean m - s)"),
    "dist-from-start": (width(_dist_from_start("vec"), {"x": 0.0, "d": 0.0}), -0.5,
                        "|x - (x + d/n)| = |d| / n: n^-1/2, a value minus itself exactly zero (bug: n^1/2, read at x's "
                        "scale)"),
    "dist-trained-matrix": (width(_dist_from_start("mat"), {"W": -0.5, "x": 0.0}), 0.0,
                            "|W_3 - W_0| for three steps of outer products of order 1/n: of order one (bug: refused, "
                            "the initial matrix left in the difference)"),
    "dist-decayed-matrix": (width(_dist_from_start("mat-decay"), {"W": -0.5, "x": 0.0}), 0.5,
                            "with a decay of 0.1 per step the start is 0.9^3 W_0, no copy of W_0: |W_3 - W_0| keeps "
                            "0.27 |W_0|, n^1/2 (a decayed start never cancels)"),
    "dist-l2sp-grad": (width(_dist_from_start("l2sp"), {"W": -0.5, "D": 0.0}), 0.0,
                       "the gradient of |W - W_0|^2 at W_0 + D/n is 2 D / n, of order one in norm (bug: n^1/2)"),
    "cond-minus-branch": (width(_cond_minus_branch, {"x": 0.0, "s": 0.0, "z": 0.0}), 0.5,
                          "cond(s > 0, x, 0) - x is 0 or -x: sum of it times z, n^1/2 (a join of alternatives is no "
                          "sum, so x does not cancel against it)"),
    "one-array-concat": (width(_one_array("concat"), {"a": 0.0, "b": 0.0}), 1.0,
                         "concatenate(x, -x), CReLU's input: each entry one part's, no sum, n (bug: the parts "
                         "cancelled, an exact zero)"),
    "one-array-antisym": (width(_one_array("antisym"), {"a": 0.0, "b": 0.0}), 1.0,
                          "M - M^T for a fixed 4 x 4 M = A B^T: a transpose is another array, n (bug: zero)"),
    "one-array-pairwise": (width(_one_array("pairwise"), {"a": 0.0, "b": 0.0}), 1.0,
                           "h[:, None] - h[None, :] for h = a + b, broadcast by the subtraction itself: n (bug: zero)"),
    "one-array-cumsum": (width(_one_array("cumsum"), {"a": 0.0, "b": 0.0}), 1.0,
                         "cumsum(h) - h over a fixed axis, an exclusive prefix sum: n (bug: zero)"),
    "one-array-max": (width(_one_array("max"), {"a": 0.0, "b": 0.0}), 1.0,
                      "x - max(x) over a fixed axis, x = relu(a) + 1 with a mean: n (bug: zero)"),
    "one-array-ones": (width(_one_array("ones"), {"a": 0.0, "b": 0.0}), 1.0,
                       "(h^T 1)[:, None] - h^T, a contraction with ones over a fixed axis: n (bug: zero)"),
    "one-array-scan-rows": (width(_scan_slices, {"x": 0.0}), 1.0,
                            "x_T - x_{T-1} carried through a scan over x's 4 rows, n (bug: every step read the one "
                            "record of x, so consecutive rows cancelled to an exact zero)"),
    "either-lone-negation": (width(_review7_width("cond-neg"), {"x": 0.0, "u": 0.0, "y": 0.0, "m": 0.0}), 1.0,
                             "cond(u_0 > 0, -x, 0) + x is x half the time: n (bug: the lone live case's alias still "
                             "negated x, an exact zero)"),
    "decided-select-negation": (width(_review7_width("decided-neg"), {"x": 0.0, "u": 0.0, "y": 0.0, "m": 0.0}), 1.0,
                                "where(sum(u) > 0, -x, 0) + x, a centered sum's sign no decided step: n (bug: the "
                                "decided case's alias negated x, an exact zero)"),
    "transpose-negation-axis": (width(_review7_width("transpose"), {"x": 0.0, "u": 0.0, "y": 0.0, "m": 0.0}), 1.0,
                                "-m through two transposes that move the growing axis, plus m: n (bug: the moved "
                                "record kept negating m, an exact zero)"),
    "alternatives-moment": (width(_review7_width("moment"), {"x": 0.0, "u": 0.0, "y": 0.0, "m": 0.0}), 1.0,
                            "sum cond(u_0 > 0, x y, 2 x y) x y: x^2 y^2 in every entry, n (bug: n^1/2, the moment of "
                            "a join of alternatives through first-order dependences only)"),
    "literal-one-at-base": (width(_review7_width("literal"), {"x": 0.0, "u": 0.0, "y": 0.0, "m": 0.0}), 1.0,
                            "x c - x with c = (n/32)^0.1, 1 at the base size only: read at x's scale, n (bug: c taken "
                            "for exactly 1, an exact zero)"),
    "carry-added-twice": (sized("L", 16, _review7_loop("twice"), {"W": 0.0}), "refused",
                          "c <- c + roll(c, 1) + x_t grows geometrically: refused (bug: read as one pass, L^2)"),
    "carry-shift-register": (sized("L", 16, _review7_loop("shift"), {"W": 0.0}), "refused",
                             "c <- concatenate(c[1:], x_t[:1]), a shift register holding the last 16 inputs: refused "
                             "(bug: read as a running sum, L^2)"),
    "carry-gated-mask": (sized("L", 16, _review7_loop("gated"), {"W": 0.0}), 0.0,
                         "c <- where(l < L/2, c - r g c + r x, c), a gated decay of rate L^-1/2 under a position mask: "
                         "of order one (bug: diverged, the case's copy losing the product's operands)"),
    "carry-reset-cond": (sized("L", 16, _review7_loop("reset-zero"), {"W": 0.0}), "refused",
                         "c <- cond(l < L/2, c + z, 0), a reset by a position: refused as where's is (bug: L)"),
    "carry-replace-cond": (sized("L", 16, _review7_loop("reset-replace"), {"W": 0.0}), "refused",
                           "c <- cond(l < L/2, c + z, z): replaced by z after L/2, refused (bug: L)"),
    "carry-flip-position": (sized("L", 16, _review7_loop("flip"), {"W": 0.0}), 1.0,
                            "c <- where(l < L/2, -c, c) + z: a random walk whose signs flip, L (bug: diverged, the "
                            "flip's copy no longer the carry's negation)"),
    "carry-fixed-axis-sum": (sized("L", 16, _review7_loop("rowsum"), {"W": 0.0}), "refused",
                             "c <- broadcast(sum(c, axis=1)) + x_t over a 4 x 4 carry grows as 4^L: refused (bug: the "
                             "row sum's copy taken for the carry, L^2)"),
    "alternatives-terms": (sized("n", N0, _relu_cond_data, {"x": -0.5, "z": 0.0}),
                           ("term", "term:max:init:x", -0.5),
                           "relu(cond(p, h, -h) + z a) with x at n^-1/2: x's term sits n^-1/2 below the ReLU's input, "
                           "short by 1/2 (bug: met, the alternatives' parts summed and cancelled by a later sum)"),
    "cache-rows-refused": (sized("S", 16, _cache_rows, {}), "refused",
                           "a cache of S rows, row t written at step t: refused, as a write that keeps the carry in "
                           "one alternative and replaces it in another (bug: S^3, the update read as an increment of "
                           "every row)"),
    "carry-minus-reversal": (sized("S", 16, _review8_loop("minus-rev"), {}), "refused",
                             "c <- c - rev(c) + x_t, the carry twice, grows geometrically: refused (bug: S^2, the "
                             "reversed negation skipped as a select's flip)"),
    "carry-gated-reversal": (sized("S", 16, _review8_loop("gated-rev"), {}), "refused",
                             "c <- c - rev(g c) + x_t grows: the gated carry out of its places, refused as the carry "
                             "taken twice (bug: S^0, the reversed product's copy keeping g c's operands)"),
    "carry-position-reversal": (sized("S", 16, _review8_loop("pos-rev"), {}), 1.0,
                                "c <- where(l < S/2, rev(c), c) + z, a random walk whose order flips: S (bug: refused, "
                                "the two cases counted as two passes of the carry)"),
    "carry-permuted": (sized("S", 16, _review8_loop("perm"), {}), 2.0,
                       "c <- c[perm] + x_t, x of mean 1: a permutation keeps every sum, S^2 (bug: refused, a lookup "
                       "not taken for the carry)"),
    "carry-halves-added": (sized("S", 16, _review8_loop("split-add"), {}), 2.0,
                           "c <- concat(c[:8] + x[:8], c[8:] + 2 x[8:]): each entry sums S inputs of mean 1, S^2 "
                           "(bug: refused as a shift register)"),
    "carry-half-set": (sized("S", 16, _review8_loop("set-half"), {}), 2.0,
                       "c <- c.at[:8].set(c[:8] + x[:8]): half the entries sum S inputs of mean 1, S^2 (bug: refused, "
                       "the placed update a plain copy)"),
    "carry-rotation-cond": (sized("S", 16, _review8_loop("roll-cond"), {}), 1.0,
                            "c <- cond(l < S/2, roll(c, 1), c) + z: S (bug: refused, a rotation not taken for the "
                            "carry where a branch chooses it)"),
    "carry-reset-sign": (sized("S", 16, _review8_loop("reset-sign"), {}), "refused",
                         "c <- cond(z_0 > 0, c + z, 0), reset half the time: refused (bug: S, the reset read as "
                         "adding nothing)"),
    "carry-revnet": (sized("S", 16, _review8_loop("revnet"), {}), 0.0,
                     "an additive coupling (RevNet's) packed in one carry, increments tanh(.)/sqrt(S): of order one "
                     "(bug: refused as a shift register)"),
    "cond-grad-stack": (sized("L", 16, _switched_grad_stack("cond"), {}), 2.0,
                        "|grad b|^2 for blocks cond(l < L/2, h + b, h): L^2 (bug: refused, the backward cond's exact "
                        "zero for b taken for a reset of the carry)"),
    "where-grad-stack": (sized("L", 16, _switched_grad_stack("where"), {}), 2.0,
                         "|grad b|^2 for blocks where(l < L/2, h + b, h): L^2, the backward's where(p, 0, g) + "
                         "where(p, g, 0) the select of the sums, g itself (bug: refused, a sum of two selects read as "
                         "a carry replaced in some cases)"),
    "guard-negation": (width(_guard_negation, {"x": 0.0, "y": 0.0}), 0.5,
                       "where(|x|^2 == 0, 0, -x) + x is exactly zero but at x = 0, sum(y) remains: n^1/2 (bug: n^2, "
                       "the guard's case a copy that negates nothing)"),
    "guard-not": (width(_guard_logic("not"), {"x": 0.0, "y": 0.0, "z": 0.0}), 0.5,
                  "where(~(|x|^2 != 0), 0, -x) + x is exactly zero, sum(z) remains: n^1/2"),
    "guard-or": (width(_guard_logic("or"), {"x": 0.0, "y": 0.0, "z": 0.0}), 0.5,
                 "where(|x|^2 == 0 | |y|^2 == 0, 0, -x) + x is exactly zero, sum(z) remains: n^1/2"),
    "guard-not-and": (width(_guard_logic("not-and"), {"x": 0.0, "y": 0.0, "z": 0.0}), 0.5,
                      "where(~(|x|^2 != 0 & |y|^2 != 0), 0, -x) + x is exactly zero, sum(z) remains: n^1/2"),
    "guard-not-or": (width(_guard_logic("not-or"), {"x": 0.0, "y": 0.0, "z": 0.0}), 0.5,
                     "where(~(|x|^2 != 0 | |y|^2 != 0), 0, -x) + x is exactly zero, sum(z) remains: n^1/2"),
    "guard-any": (width(_guard_logic("any"), {"x": 0.0, "y": 0.0, "z": 0.0}), 0.5,
                  "where(any(x == 0), 0, -x) + x is exactly zero, sum(z) remains: n^1/2"),
    "constant-one-at-base": (width(_const_one_base, {"x": 0.0}), 1.0,
                             "x c - x with c a 0-d constant equal to 1 at the base size only: n (bug: an exact zero)"),
    "carry-plus-half": (sized("S", 16, _checker_loop("plus-half"), {}), "refused",
                        "c <- c + c / 2 + x_t grows as 1.5^S: refused (bug: c / 2 read as a decay, S^0)"),
    "carry-plus-gated": (sized("S", 16, _checker_loop("plus-gated"), {}), "refused",
                         "c <- c + sigmoid(z_t) c + x_t grows geometrically: refused (bug: read as a decay, S^0)"),
    "carry-minus-half": (sized("S", 16, _checker_loop("minus-half"), {}), 0.0,
                         "c <- c - c / 2 + x_t decays at rate 1/2, |c|^2 of order one: the decay's sign kept"),
    "carry-plus-gated-quotient": (sized("S", 16, _checker_loop("plus-gated-quotient"), {}), "refused",
                                  "c <- c + c / (1 + exp(-z_t)) + x_t, the gate written as a quotient, grows: refused "
                                  "(bug: c / q read as an increment of the carry's own scale, S^8)"),
    "carry-minus-gated-quotient": (sized("S", 16, _checker_loop("minus-gated-quotient"), {}), 0.0,
                                   "c <- c - c / (1 + exp(-z_t)) + x_t decays at a rate of order one: |c|^2 of order "
                                   "one "
                                   "(bug: S^8, c / q read as an increment)"),
    "rem-schedule": (sized("S", 16, _checker_loop("rem-select"), {}), 2.0,
                     "c <- where(t % 2 == 0, c + x_t, c + 2 x_t): S increments of mean 1.5, |c|^2 ~ S^2 (refused "
                     "before: no rule for rem)"),
    "rem-reset": (sized("S", 16, _checker_loop("rem-reset"), {}), "refused",
                  "c <- where(t % 4 == 0, 0, c + x_t), a reset every 4 steps: refused, as a reset is"),
    "guard-isnan-carry": (sized("L", 16, _review9_loop("isnan"), {}), 1.0,
                          "c <- where(isnan(c), 0, c) + z_l, a NaN guard on the carry: a random walk, L (bug: refused, "
                          "the guard's case an alias no loop knew as its carry)"),
    "guard-nan-to-num-carry": (sized("L", 16, _review9_loop("nan-to-num"), {}), 1.0,
                               "c <- nan_to_num(c) + z_l: a random walk, L (bug: refused)"),
    "guard-all-finite-carry": (sized("L", 16, _review9_loop("all-finite"), {}), 1.0,
                               "c <- where(all(isfinite(c)), c + z_l, 0): the guard decided entry by entry and over "
                               "all "
                               "of them, a random walk, L (refused once a reset's exact zero is kept, until all of "
                               "decided comparisons stayed decided: optax's apply_if_finite)"),
    "guard-first-step-carry": (sized("L", 16, _review9_loop("first-step"), {}), 1.0,
                               "c <- where(l == 0, x0, c) + z_l, decided at a typical step: L (bug: refused)"),
    "reset-zero-flags": (sized("L", 16, _review9_loop("zero-flags"), {}), "refused",
                         "c <- where(flags[l], 0, c + x_l), a reset every 4th step by a flag table: refused as a reset "
                         "(bug: L^2, the zero case dropped, the reset unseen)"),
    "reset-zero-int-table": (sized("L", 16, _review9_loop("zero-int-table"), {}), "refused",
                             "c <- select_n(table[l], c + x_l, 0) by an integer table: refused as a reset (bug: L^2)"),
    "reset-eps-schedule": (sized("L", 16, _review9_loop("eps-schedule"), {}), "refused",
                           "c <- where(l % 4 == 0, 1e-8, c + x_l), a reset to a safeguard-sized literal: refused as a "
                           "reset (bug: L^2, the literal skipped as a safeguard)"),
    "guarded-stack-grad": (sized("L", 16, _guarded_stack_grad, {}), 0.0,
                           "the gradient of h <- nan_to_num(h) + W_l h / L^1/2 at its input: of order one (bug: "
                           "refused, the guard read as data in the backward stack)"),
    "guard-hp-decided": (sized("n", 32, _guards_by_size("hp"), {"x": 0.0, "y": 0.0}), -1.0,
                         "where(h > 0, x / h, x) for a hyperparameter h ~ n: decided, |x / h|^2 ~ n^-1 (bug: n, a "
                         "hyperparameter not known to be positive)"),
    "guard-const-decided": (sized("n", 32, _guards_by_size("const"), {"x": 0.0, "y": 0.0}), -1.0,
                            "where(m > 1, x / m, x) for m = n / 32 closed over: decided, n^-1 (bug: n)"),
    "guard-positive-case": (sized("n", 32, _guards_by_size("pos"), {"x": 0.0, "y": 0.0}), 0.5,
                            "where(|x|^2 == 0, 0, x) - x is exactly zero but at x = 0, sum(y) remains: n^1/2 (bug: "
                            "n^2, "
                            "the guard's case another record than x)"),
    "carry-piece-moved-over": (sized("S", 16, _carry_entries("moved-over"), {}), "refused",
                               "c <- c.at[:8].set(c[8:] + x_t), a piece moved over another and c[8:] never added to: "
                               "refused, its entries repeated and dropped (bug: S^2, any piece read as the carry)"),
    "carry-piece-duplicated": (sized("S", 16, _carry_entries("duplicated"), {}), "refused",
                               "c <- concat(c[:8] + x_t, c[:8]): refused, the carry's entries repeated and dropped, "
                               "though here each still sums S inputs"),
    "carry-gather-fill": (sized("S", 16, _carry_entries("gather-fill"), {}), "refused",
                          "c <- c[i + 1] with the last entry filled: refused, entries dropped (bug: S^2)"),
    "carry-cache-rmw": (sized("S", 16, _cache_rmw, {}), "refused",
                        "row l of an S-row cache read and written back at step l, an index the program computes: "
                        "refused (bug: S^3, the row read as the whole carry)"),
    "carry-transposed-gated": (sized("S", 16, _carry_entries("transposed-gated"), {}), "refused",
                               "C <- C - (g C)^T + x_t grows: no decay, the gated carry transposed, refused as the "
                               "carry "
                               "taken twice (bug: a decay, S^0)"),
    "carry-half-reversal": (sized("S", 16, _carry_entries("half-reversal"), {}), "refused",
                            "c <- c - rev(c) / 2 + x_t grows by 3/2: refused, the carry's entries taken twice (bug: a "
                            "decay, S^0)"),
    "carry-reversed-plus-half": (sized("S", 16, _carry_entries("reversed-plus-half"), {}), "refused",
                                 "c <- rev(c) + c / 2 + x_t grows by 3/2: refused, the carry taken twice"),
    "carry-uneven-reversal": (sized("S", 16, _carry_entries("uneven-reversal"), {}), 2.0,
                              "c <- c + 1 + z_l before S/4, rev(c) - 1 + z_l after: every case's increment, S^2"),
    "carry-cond-summand": (sized("S", 16, _carry_entries("cond-summand"), {}), 1.0,
                           "c <- cond(l < S/2, c + z_l, c) + 1/S: a random walk over the first half, S (bug: S^0, the "
                           "branches' join passing the carry's entries read as the carry, its z lost)"),
    "carry-placement-reversed": (sized("S", 16, _carry_entries("placement-reversed"), {}), 2.0,
                                 "c <- concat(c[:8] + x[:8], c[8:] + x[8:])[::-1]: a running sum, S^2 (bug: refused, "
                                 "the "
                                 "reversed placement's pieces read as alternatives)"),
    "carry-decay-reversed": (sized("S", 16, _carry_entries("decay-reversed"), {}), 1.0,
                             "c <- ((1 - r) c)[::-1] + x, r = S^-1/2: remembers S^1/2 steps, S (bug: refused as the "
                             "carry twice, the decay's factor in its unmoved places)"),
    "carry-decay-transposed": (sized("S", 16, _carry_entries("decay-transposed"), {}), 1.0,
                               "C <- ((1 - r) C)^T + x, r = S^-1/2: S (bug: refused)"),
    "carry-gated-reversed": (sized("S", 16, _carry_entries("gated-reversed"), {}), 0.0,
                             "c <- rev(c - g c) + x, g a gate of order one: bounded (bug: diverges, the reversed "
                             "product's operands dropped)"),
    "carry-scatter-whole": (sized("S", 16, _carry_entries("scatter-whole"), {}), 2.0,
                            "c <- zeros.at[perm].set(c + x): every entry overwritten by a permutation of c + x, S^2 "
                            "(bug: refused, the overwritten buffer read as a piece)"),
    "carry-pieces-decay-summand": (sized("S", 16, _carry_entries("pieces-decay-summand"), {}), 0.0,
                                   "c <- concat(c[:8] - c[:8]/2, c[8:] - c[8:]/2) + x: bounded (bug: S^2, the "
                                   "placement passed as a summand without its decays)"),
    "carry-roll-decay-summand": (sized("S", 16, _carry_entries("roll-decay-summand"), {}), 1.0,
                                 "c <- roll((1 - r) c, 1) + x, r = S^-1/2: S (bug: S^2, no decay found)"),
    "carry-pieces-decay-uneven": (sized("S", 16, _carry_entries("pieces-decay-uneven"), {}), 2.0,
                                  "c <- concat(c[:8] + x[:8], c[8:] - c[8:]/2): the undecayed half accumulates, S^2 "
                                  "(bug: S^0, the other half's decay given to both)"),
    "carry-coupling-contracted": (sized("S", 16, _carry_entries("coupling-contracted"), {}), 2.0,
                                  "c <- concat(c[:4] + x[:4], c[4:] + A_l c[:4] / S): S^2 (bug: a crash, a contracted "
                                  "piece of the carry indexed at the value's positions)"),
    "carry-set-second": (sized("S", 16, _carry_entries("set-second"), {}), 2.0,
                         "c <- c.at[8:].set(c[8:] + x[8:]): S^2 (bug: refused, the scatter's integer index bound as a "
                         "float)"),
    "carry-rev-gated-decay": (sized("S", 16, _carry_entries("rev-gated-decay"), {}), 0.0,
                              "c <- rev(c) - rev(g c) + x: a gated decay, bounded (bug: diverged, the decay read one "
                              "copy deep and not through its negation)"),
    "carry-alt-decay": (sized("S", 16, _carry_entries("alt-decay"), {}), 0.0,
                        "c <- s - s/2 + x, s = where(flags, c, rev(c)): bounded (bug: diverged, s/2 no decay of s)"),
    "carry-decay-reversed-twice": (sized("S", 16, _carry_entries("decay-reversed-twice"), {}), 1.0,
                                   "c <- ((1 - r) c)[::-1][perm] + x, r = S^-1/2: S (bug: refused, the decay found "
                                   "one copy deep)"),
    "carry-pieces-two-rates": (sized("S", 16, _carry_entries("pieces-two-rates"), {}), 0.0,
                               "c <- concat((1 - r) c[:8] + x[:8]/S, c[8:]/2 + x[8:]): order one (bug: S, every "
                               "piece's increments given the slowest memory)"),
    "carry-piece-keeps-decay": (sized("S", 16, _carry_entries("piece-keeps-decay"), {}), 1.0,
                                "c <- concat(c[:8], (1 - r) c[8:] + x[8:]): S (bug: S^2, the kept piece vetoing the "
                                "other's decay)"),
    "carry-set-decay": (sized("S", 16, _carry_entries("set-decay"), {}), 1.0,
                        "c <- c.at[8:].set((1 - r) c[8:] + x[8:]): S (bug: refused, then S^2)"),
    "carry-piece-keeps-initial": (sized("S", 16, _carry_entries("piece-keeps-initial"), {}), 0.0,
                                  "c0 of order one, c <- concat(c[:8], (1 - r) c[8:] + x[8:]/S): the kept piece keeps "
                                  "c0, order one (bug: S^-1, c0 forgotten with the decaying piece's memory)"),
    "carries-cycle3": (sized("S", 16, _carry_cycle("three"), {}), "refused",
                       "(a, b, c) <- (c + x, a + x, b + x): S^2, values circulating (bug: order one, each carry read "
                       "as replaced by a fresh value)"),
    "carries-cycle-product": (sized("S", 16, _carry_cycle("doubling"), {}), "refused",
                              "(a, b) <- (2 b, a): geometric (bug: order one, read as replaced)"),
    "carry-warmup-threshold": (sized("S", 16, _carry_entries("warmup-threshold"), {}), 2.0,
                               "c <- c + where(l >= S // 32, x, 0): a threshold zero at the base size only, S^2 (bug: "
                               "refused, the literal's exponent read nowhere)"),
    "carries-swap": (sized("S", 16, _carry_cycle("swap"), {}), 0.0,
                     "(a, b) <- (b, a) from order one: order one (bug: refused as an exchange)"),
    "carry-fill-one": (sized("S", 16, _carry_entries("fill-one"), {}), "refused",
                       "c <- c[i + 1] filled with 1.0, plus x: the fill read as the carry's entry 0, a rotation (bug: "
                       "S^2 where it holds at order one)"),
    "carry-size-literal": (sized("S", 16, _carry_entries("size-literal"), {}), "refused",
                           "a lookup shifted by S // 16 - 1, the identity at the base size only: refused (bug: S^2 "
                           "from "
                           "the base trace's identity, measured S^-1.8)"),
    "carry-double-negation": (sized("S", 16, _carry_entries("double-negation"), {}), "refused",
                              "c <- c - (-(c/2)) + x = (3/2) c + x grows geometrically: refused (bug: a decay)"),
    "carry-select-chain": (sized("S", 16, _carry_entries("select-chain"), {}), 2.0,
                           "64 selects by a flag table in one step, each adding x/64: S^2 (read once per value: 2 s "
                           "and "
                           "a recursion error at 512 before)"),
    "carries-exchanged": (sized("S", 16, _exchanged, {}), "refused",
                          "(a, b) <- (b + x, a + x): values circulate between two carries and accumulate, refused "
                          "(bug: S^0, each read as replaced every step)"),
    "carry-nested-flags": (sized("S", 16, _carry_entries("nested-flags"), {}), 1.0,
                           "three inner steps adding z_l / 3 where a flag table holds, in each of S steps: a random "
                           "walk, S (bug: refused)"),
    "deep-alternatives": (width(_deep_alternatives, {"x": 0.0, "X": 0.0}), 1.0,
                          "c over 1000 steps of where(flags[t], c + x_t, c), broadcast: n (bug: a recursion error, a "
                          "copy walking every step's alternatives)"),
    "complement-sum": (width(_complement_sum, {"x": 0.0}), 1.0,
                       "1(x > 0) + 1(not x > 0) = 1: n (a comparison's complement is no negation)"),
    "vdot-zero-flat": (width(_vdot_zero, {"W": -0.5, "x": 0.0}), 0.5,
                       "vdot(g, 0) + sum(W x): a contraction with an exact zero is zero, so the sum's n centered "
                       "entries remain, n^1/2 (bug: refused, a raveled matrix against a vector)"),
    "cbrt-odd": (width(_cbrt_sum, {"x": 0.0}), 0.5,
                 "sum cbrt(x), MADGRAD's cube root: odd and homogeneous of degree 1/3, centered, n^1/2 (bug: no rule "
                 "for cbrt)"),
    "switch-carry-refused": (sized("L", L0, _switch_carry("replace"), {"w": 0.0}), "refused",
                             "c <- where(l < L/2, z_l, c) keeps the last z below L/2, of order one, which the calculus "
                             "cannot size from a step with no Gaussian: refused (bug: L^1/2, read as a residual "
                             "stack)"),
    "switch-carry-sentinel": (sized("L", L0, _counter_sentinel, {"w": 0.0}), 1.0,
                              "a step count incremented by optax's where(count < max_int32, count + 1, max_int32) "
                              "reaches L, the sentinel's case a safeguard and no replacement: L (not refused)"),
    "switch-carry-add": (sized("L", L0, _switch_carry("add"), {"w": 0.0}), 0.0,
                         "c <- where(l < L/2, c + z_l / L^1/2, c): the carry passes every case, the first L/2 "
                         "increments of L^-1/2 adding to order one"),
    "adam-fixed-rates": (sized("L", 8, _adam_fixed_rates, {"w": 0.0}), "converges",
                         "Adam at fixed rates over L steps of fresh data: the moments remember their last steps, so "
                         "the "
                         "training loop's fixed point settles (bug: no fixed point, moments read as holding every step "
                         "while a weight's step taken from them fed back)"),
    "onehot-where-refused": (width(_onehot_where, {"x": 0.0}), "refused",
                             "where(arange(n) == 0, 1, 0) x^2 is x_0^2, a one-hot written with where, refused as "
                             "one_hot's is (bug: n, a dense constant)"),
    "constant-left": (width(_constant_left, {"x": 0.0}), 1.0,
                      "where(jnp.less(1, x), x, 0) is where(x > 1, x, 0), mean phi(1): n (bug: n^1/2, the step "
                      "taken in the constant)"),
    "depth-mask-times": (sized("L", L0, _depth_increment("mask"), {}), 0.5,
                         "L increments (z > 0) z / sqrt(L) inside a scan over depth, each with a mean: L^1/2 (bug: "
                         "L^0, the comparison without parity)"),
    "depth-max-fixed": (sized("L", L0, _depth_increment("max"), {}), 0.5,
                        "L increments max over 4 / sqrt(L), each with a mean: L^1/2 (bug: L^0)"),
    "depth-leaky-where": (sized("L", L0, _depth_leaky, {}), 0.5,
                          "L increments where(z > 0, z, 0.1 z) / sqrt(L) inside a scan over depth, each with a mean: "
                          "L^1/2, measured 0.52 (bug: L^0, the select's step without the parity of its cases' "
                          "products)"),
    "max-pool-centered": (width(_max_pool_centered, {"X": 0.0}), 1.0,
                          "max pools of two centered entries have a mean: n (bug: n^1/2)"),
    "decided-beside": (sized("n", N0, _decided_beside, {"x": 0.0}), 1.0,
                       "(s > 1) & (x > 0) with s = n is x > 0 at a typical size: sum relu(x), n (bug: n^1/2, the "
                       "and read as bookkeeping)"),
    "projection-pairing": (sized("m", 8, _kron_grad_own, {"A": -0.5, "B": -0.5, "X": 0.0}), -1.0,
                           "sum_ij (sum_l G_il Z_jl)^2, Y = A Z^T, Z = X B^T, G = s tanh(Y) tanh'(Y) (a readout "
                           "built from the layer's output), X Gaussian: G depends on X_j through A_i B and Z_jl "
                           "through B_l, which overlap by A_il ~ m^-1/2, so entries m^-1.5, m^2 of them: m^-1 "
                           "(open: projections of one weight paired at full strength)"),
}


# where the calculus is held to the truth rather than an earlier convention, and what it refuses (a
# refusal is never a silent answer)
OPEN = {"decay-growing-refused": "a product a sum distributes over its summands keeps no operands, so the half of a c "
                                  "beside a c is no reading of the carry, and a geometric growth written as two "
                                  "products of the decay reads as a decay (MATH.md §10)",
        "decay-data-gate-selective": "the data share one sample source, so a gate of other data beside a decay that "
                                      "depends on the data reads as that decay taken again, and its site is dropped "
                                      "(MATH.md §10)",
        "projection-pairing": "a product of two initial matrices is refused, and the test needs "
                               "dependences bound to value axes (MATH.md §10)",
        "rev-pair": "a re-indexing keeps the record of what it moves, so it pairs with its source as the same entries "
                    "would (MATH.md §10)",
        "roll-pair": "a re-indexing keeps the record of what it moves, so it pairs with its source as the same "
                     "entries would (MATH.md §10)",
        "abs-outer-uncentered": "an outer map keeps a row's mean and a column's, and no mean over both indices, so the "
                                "mean that every entry of M^2 has sums incoherently (MATH.md §10)",
        "relu-cap-pair": "a cap that a value taken positive passes is read as the cap in every entry, and no field of "
                         "a "
                         "record tells a ReLU's output, zero in half of its entries, from a value positive in every "
                         "entry (MATH.md §10)",
        "hard-swish": "relu6's cap over a large x + 3 is read as 6 in every entry, as relu-cap-pair (MATH.md §10)",
        "crowded-late-pair": "a record keeps its 24 largest odd parity components, the fewest Gaussians first and then "
                             "the first formed, and an even function of a value with 12 components forms 12 singletons "
                             "and 66 pairs of one size (MATH.md §10)",
        "gain-batch-coherent": "a sum over a fixed axis keeps no parity components, since a stack of different values "
                               "along that axis (a concatenation, unfuse's column blocks) would pair blocks that no "
                               "entry holds together (MATH.md §10)",
        "draw-fixed-sum-beside-scan": "gain-batch-coherent's limit: the draw's sum over its fixed axis keeps no parity "
                                      "component, which an analysis where a loop's length grows reads as even",
        "ctx-noise-same-fixed-sum": "gain-batch-coherent's limit: P.sum(-1) keeps no parity component of the change, "
                                    "so its coherent pairing with the noise is not found where a loop's length grows",
        "per-example-noise-same": "gain-batch-coherent's limit: the mean over the fixed batch of per-example gradients "
                                  "keeps no parity component of the change, so its pairing with the noise is lost",
        "column-beside-matrix": "a vector concatenated beside a matrix is spread over every column, where its entries "
                                "keep their scale for the instructions that read them, and a sum over that axis counts "
                                "it once per column (MATH.md §10)",
        "hat-basis": "a basis localized on a grid that grows with the size reads as dense: the comparisons with the "
                     "grid "
                     "and the local coordinates are read at every knot (MATH.md §10)",
        "where-relu-outer": "a select of matrices joins its cases, so a ReLU of a matrix written with where takes the "
                            "matrix's record, which keeps no mean over both indices (MATH.md §10)",
        "step-matrix-broadcast": "a comparison of a matrix is a test of no axis, so its product with a vector "
                                 "broadcast "
                                 "along the other axis is the vector, the step's mean and that axis lost (MATH.md §10)",
        "stored-copy-where": "a select is a record of its own (records.either), so a stored copy of a carry that a "
                             "select keeps meets the carry as a fresh value, and no instruction distributes over "
                             "its cases (MATH.md §10)",
        "stored-copy-first-step": "a branch on a fixed-length loop's step count is joined, its cases a record of their "
                                  "own, as stored-copy-where (MATH.md §10)",
        "matrix-own-function": "an initial matrix's entries are an outer map with no dependences (Products.as_om), so "
                               "a "
                               "function of them meets them as a fresh sum (MATH.md §10)"}


def run(name):
    """The output record's top exponent at the exponents as written, against the derivation."""
    (program_at, base, symbol, exps), want, why = TESTS[name]
    if isinstance(want, tuple) and want[0] == "symmetry":
        # a direction of the exponents along which the program is exactly the same program
        from .symmetry import exact_symmetries
        an = Program(program_at, base, symbol)
        B, H = exact_symmetries(an), list(an.hypers)
        d = np.array([want[1].get(k, 0.0) for k in H])
        off = float(np.linalg.norm(d - B @ (B.T @ d) if B.size else d))
        return off < 1e-6, f"off the exact symmetries by {off:.2g}"
    an = Program(program_at, base, symbol)
    th = {k: exps[k[5:]] - an.written[k] if k.startswith("init:") and k[5:] in exps else 0.0 for k in an.hypers}
    try:
        it, outs = an.interpret_at(th)          # as a solve reads it, with terms
    except NotImplementedError as err:
        return want == "refused", f"refused: {str(err)[:60]}"
    if want == "refused":
        return False, f"read as {float(outs[0].top()):+.3f} instead of refused"
    if want == "converges":
        return not it.diverged, f"diverged {it.diverged}"
    if want == "diverges":
        return bool(it.diverged), f"diverged {it.diverged}"
    if isinstance(want, tuple) and want[0] == "slope":
        # training traced as autop() traces it (a loop of steps), where each parameter's learned change is a term
        _, direction, hyper, slope = want
        got = sorted({round(getattr(p.top(), "g", {}).get(hyper, 0.0), 6) for _, r in it.sites.values()
                      for dv, p in (r.terms or []) if direction in dv and not any(k.startswith("grad:") for k in dv)})
        return got == [slope], f"slopes {got} (derived [{slope}])"
    if isinstance(want, tuple) and want[0] == "grad":
        # ("grad", exponent, {hyperparameter: slope}): the output's exponent and how it moves with those exponents,
        # which the search's local model reads (program.py)
        top = outs[0].top()
        got = {k: round(getattr(top, "g", {}).get(k, 0.0), 6) for k in want[2]}
        return abs(float(top) - want[1]) < 1e-6 and got == want[2], f"exponent {float(top):+.3f} slopes {got}"
    if isinstance(want, tuple) and want[0] == "free":
        # ("free",): every direction the ranges follow from the exponents as written stands orthogonal to every exact
        # symmetry (api._free_directions), whose moves the result lists as symmetries
        from .api import _free_directions
        from .symmetry import exact_symmetries
        B, H = exact_symmetries(an), list(an.hypers)
        dirs = _free_directions(an, {k: an.written[k] + th[k] for k in H}, B)
        off = max((float(np.abs(B.T @ np.array([d[k] for k in H])).max()) for d in dirs if B.size), default=0.0)
        return off < 1e-6, f"{len(dirs)} free directions, the furthest along a symmetry by {off:.2g}"
    if isinstance(want, tuple) and want[0] == "ctx":
        # ("ctx", field, value[, steady]): a field of the run's context (Program.run), a notice's flag, at training's
        # steady state where steady
        got = getattr(an.run(th, steady=want[3:] == (True,)), want[1])
        return got == want[2], f"{want[1]} {got} (derived {want[2]})"
    if isinstance(want, tuple) and want[0] == "order":
        # ("order", {name: exponent}, order): the principle's order on what the program misses with those parameters'
        # initializations moved (api.shortfall), the decays' requirements among them
        from .api import _violations, shortfall
        total = {k: an.written[k] + th[k] for k in an.hypers}
        total.update({(k if ":" in k else f"init:{k}"): e for k, e in want[1].items()})
        got = tuple(round(float(x), 6) for x in shortfall(_violations(an, total)))
        return got == tuple(want[2]), f"order {got} (derived {tuple(want[2])})"
    if isinstance(want, tuple) and want[0] == "shared":
        # ("shared", names): the hyperparameters the shared-hyperparameter notice names (Program.run)
        got = sorted(an.run(th).shared)
        return got == sorted(want[1]), f"shared {got} (derived {sorted(want[1])})"
    if isinstance(want, tuple) and want[0] == "places":
        # ("places", label, k): the places a requirement is noted at (Program.run), which Result.sources lists
        got = len(an.run(th).at.get(want[1], {}))
        return got == want[2], f"{want[1]} at {got} places (derived {want[2]})"
    if isinstance(want, tuple) and want[0] == "lead":
        # ("lead", label, term): the term a short term falls short of where it falls shortest (Ctx.leading), which
        # check() prints beside it
        got = an.run(th).leading(want[1])
        return got == want[2], f"{want[1]} next to {got or 'no term'} (derived {want[2]})"
    if isinstance(want, tuple) and want[0] == "origin":
        # ("origin", o, d): the worst deficit of the requirements whose term has an origin named o... (draw#), nan for
        # none
        got = min((value(Item(1.0, req.pieces, req.label), th) for req in an.run(th).requirements
                   if req.label.startswith("term:") and any(o.startswith(want[1])
                                                            for o in req.label.split(":", 2)[-1].split(","))),
                  default=float("nan"))
        return _same(got, want[2]), f"{want[1]} terms' worst deficit {got:+.3f} (derived {want[2]:+.3f})"
    if isinstance(want, tuple) and want[0] == "term":
        # ("term", label, d): one requirement's deficit, a site's or a decay's, as the search reads them (Program.run),
        # its draws by name whatever their number (one per array, numbered as the steps draw them)
        drawless = lambda label: re.sub(r"draw#\d+", "draw#", label)
        got = min((value(Item(1.0, req.pieces, req.label), th) for req in an.run(th).requirements
                   if drawless(req.label) == drawless(want[1])), default=float("nan"))
        return _same(got, want[2]), f"{want[1]} deficit {got:+.3f} (derived {want[2]:+.3f})"
    if isinstance(want, tuple):                   # ("deficit", d): the worst requirement at the sites
        worst = min((value(Item(1.0, req.pieces, req.label), th) for req in site_requirements(it, th)), default=0.0)
        return abs(worst - want[1]) < 1e-6, f"worst deficit {worst:+.3f} (derived {want[1]:+.3f})"
    got = float(outs[0].top()) if outs else float("-inf")
    return abs(got - want) < 1e-6 and not it.diverged, f"exponent {got:+.3f} (derived {want:+.3f})"


def _same(got, want):
    """A deficit as derived, nan (no such requirement) matching nan."""
    return got == want or abs(got - want) < 1e-6 or (got != got and want != want)


def main(argv):
    names = [a for a in argv if a in TESTS] or list(TESTS)
    bad, open_ = 0, 0
    for name in names:
        t0 = time.time()
        try:
            ok, msg = run(name)
        except Exception as err:                  # a crash fails its own test and the run goes on
            ok, msg = False, f"crashed: {type(err).__name__}"
        if name in OPEN and not ok:
            tag, open_ = "OPEN", open_ + 1
        else:
            tag = "PASS" if ok else "FAIL"
            bad += not ok
        print(f"{tag} {name:22s} {msg:34s} {time.time() - t0:5.1f}s   {TESTS[name][2]}", flush=True)
        if tag == "OPEN":
            print(f"     open: {OPEN[name]}")
    print(f"{len(names) - bad - open_}/{len(names)} pass, {open_} open")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
