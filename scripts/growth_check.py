"""Readings against measured growth: small programs whose output's growth the calculus reads, each measured over a
wide range of sizes with many seeds.

    python scripts/growth_check.py [names...] [--no-measure]

Each line gives the calculus's exponent of the output (the init exponents set exactly, terms on, as a solve reads them),
the least-squares slope of log2 rms(output over seeds) on log2 n, and the hand derivation. A reading within 0.15 of the
slope agrees (a log factor reads as a slope near 0.1 to 0.2 over these sizes), and a refusal names the instruction. The
programs are the smallest forms of what two independent probes found in about four hundred programs (RESULTS.md,
"Readings against measured growth"), of seven found since, of 25 from a review of the calculus's comparisons,
selects and maxima (group H), and of 10 from a review of the select (group I): most read their measurement now,
some are refused, and re-indexings along a growing axis, prefix sums summed again along their own axis, centering over
a growing axis, the derivatives of tanh and abs as autodiff writes them, an xor of signs, a where by a mask broadcast
over two growing axes, a clamp written with nested selects and a stable sigmoid written with where remain
approximations (MATH.md section 10)."""
import sys

import jax
import jax.numpy as jnp
import numpy as np

from autop.program import Program

VEC = (64, 256, 1024, 4096, 16384, 65536)
MAT = (64, 128, 256, 512, 1024, 2048)
MAT4 = (64, 128, 256, 512, 1024, 2048, 4096)
N0 = 32
P = {}


def g(rng, *shape, scale=1.0):
    return (scale * rng.standard_normal(shape)).astype(np.float32)


def W_(rng, n):
    return g(rng, n, n, scale=n ** -0.5)


def add(name, hand, exps, ns, seeds, kind="width", symbol="n"):
    def deco(build):
        P[name] = (build, exps, hand, ns, seeds, kind, symbol)
        return build
    return deco


def _program_at(build, kind):
    def program_at(sizes):
        out = build(next(iter(sizes.values())), np.random.default_rng(0))
        if kind == "width":
            fn, params = out
            return (lambda p, d, h: fn(p)), (params, {}, {})
        return out
    return program_at


def reading(build, exps, kind="width", symbol="n"):
    """The output record's top exponent with the init exponents as written, or the refusal."""
    an = Program(_program_at(build, kind), {symbol: N0}, symbol)
    th = {k: exps[k[5:]] - an.written[k] if k.startswith("init:") and k[5:] in exps else 0.0 for k in an.hypers}
    try:
        _, outs = an.interpret_at(th)
    except NotImplementedError as err:
        return f"refused: {err}"
    return float(outs[0].top())


def slope(build, ns, seeds, kind="width"):
    """The least-squares slope of log2 rms(output over seeds) on log2 n, each seed's program jitted apart, so that a
    key or a vector it closes over is that seed's own."""
    rms = []
    for n in ns:
        vals = []
        for s in range(seeds):
            out = build(n, np.random.default_rng(1000 + s))
            fn, args = (out[0], (out[1],)) if kind == "width" else out
            vals.append(float(jax.jit(fn)(*args)))
        rms.append(float(np.sqrt(np.mean(np.square(vals)))))
    return float(np.polyfit(np.log2(ns), np.log2(rms), 1)[0])


# 1. a comparison used as a number, summed over a growing axis
@add("1a pred-sum", "1: n/2 indicators", {"x": 0.0}, VEC, 64)
def _(n, rng):
    return (lambda p: jnp.sum((p["x"] > 0).astype(jnp.float32))), {"x": g(rng, n)}


@add("1b masked-mean", "0: sum(mask l)/sum(mask)", {"x": 0.0, "y": 0.0}, VEC, 64)
def _(n, rng):
    def fn(p):
        mask = (p["x"] > 0).astype(jnp.float32)
        return jnp.sum(mask * p["y"] ** 2) / jnp.sum(mask)
    return fn, {"x": g(rng, n), "y": g(rng, n)}


@add("1c count-int", "1", {"x": 0.0}, VEC, 64)
def _(n, rng):
    return (lambda p: jnp.sum(p["x"] > 0).astype(jnp.float32)), {"x": g(rng, n)}


# 2. dynamic_slice / dynamic_update_slice join their start indices into the value
@add("2a dslice-data-index", "0.5: n centered entries", {"x": 0.0}, VEC, 256, kind="general")
def _(n, rng):
    i = np.int32(rng.integers(0, n))
    return (lambda p, d, h: jnp.sum(jax.lax.dynamic_slice(p["x"], (d["i"],), (n,)))), ({"x": g(rng, 2 * n)}, {"i": i},
                                                                                       {})


@add("2b schedule-at-data-index", "0: (1/n) |x|^2", {"x": 0.0}, VEC, 16, kind="general")
def _(n, rng):
    sched = jnp.asarray(np.full((8,), 1.0 / n, np.float32))
    i = np.int32(rng.integers(0, 8))
    return (lambda p, d, h: sched[d["i"]] * jnp.sum(p["x"] ** 2)), ({"x": g(rng, n)}, {"i": i}, {})


@add("2c fori-stacked-layers", "1: |h|^2 after 3 tanh layers", {"W": -0.5, "x": 0.0}, MAT, 16)
def _(n, rng):
    def fn(p):
        h = jax.lax.fori_loop(0, 3, lambda l, h: jnp.tanh(p["W"][l] @ h), p["x"])
        return jnp.sum(h * h)
    return fn, {"W": g(rng, 3, n, n, scale=n ** -0.5), "x": g(rng, n)}


# 3. the maximum of a matrix reads as an exact zero
@add("3a max-W", "-0.5 (sqrt log): max of n^2 entries of n^-1/2", {"W": -0.5}, MAT, 16)
def _(n, rng):
    return (lambda p: jnp.max(p["W"])), {"W": W_(rng, n)}


@add("3b absmax-quantize", "2 (/log): (W/max|W|) x has entries n^1/2", {"W": -0.5, "x": 0.0}, MAT, 16)
def _(n, rng):
    return (lambda p: jnp.sum(((p["W"] / jnp.max(jnp.abs(p["W"]))) @ p["x"]) ** 2)), {"W": W_(rng, n), "x": g(rng, n)}


# 4. a reduction to the maximum over a fixed axis keeps its input's (absent) mean
@add("4a max-fixed-axis", "1: E max of 4 N(0,1) = 1.03", {"X": 0.0}, VEC, 64)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.max(p["X"], axis=1))), {"X": g(rng, n, 4)}


@add("4b maxout", "1: E max of 2 = 0.56", {"W1": -0.5, "W2": -0.5, "x": 0.0}, MAT, 16)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.max(jnp.stack([p["W1"] @ p["x"], p["W2"] @ p["x"]]), axis=0))), \
        {"W1": W_(rng, n), "W2": W_(rng, n), "x": g(rng, n)}


# 5. a maximum, or a comparison, of two live values follows the first operand only
@add("5a maximum-xy-dot-y", "1: E[max(x,y) y] = 1/2", {"x": 0.0, "y": 0.0}, VEC, 128)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.maximum(p["x"], p["y"]) * p["y"])), {"x": g(rng, n), "y": g(rng, n)}


@add("5b where-x-gt-y-y", "1: E[1(x>y) y] = -0.28", {"x": 0.0, "y": 0.0}, VEC, 128)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.where(p["x"] > p["y"], p["y"], 0.0))), {"x": g(rng, n), "y": g(rng, n)}


# 6. the logarithm read at its input's scale
@add("6a log-sumsq", "0 (log n)", {"x": 0.0}, VEC, 16)
def _(n, rng):
    return (lambda p: jnp.log(jnp.sum(p["x"] ** 2))), {"x": g(rng, n)}


@add("6b ce-over-n-classes", "0 (log n)", {"W": -0.5, "x": 0.0}, MAT, 16)
def _(n, rng):
    def fn(p):
        z = p["W"] @ p["x"]
        return jax.nn.logsumexp(z) - z[3]
    return fn, {"W": W_(rng, n), "x": g(rng, n)}


@add("6c log-one-plus-small", "-0.5: log(1 + x) ~ x, x ~ 1/n", {"x": -1.0}, VEC, 64)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.log(1.0 + p["x"]))), {"x": g(rng, n, scale=1.0 / n)}


# 7. prefix scans along a growing axis
@add("7a cumsum-sum", "1.5: sum_i (n - i) x_i", {"x": 0.0}, VEC, 256)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.cumsum(p["x"]))), {"x": g(rng, n)}


@add("7b cummax-sum", "1 (sqrt log)", {"x": 0.0}, VEC, 64)
def _(n, rng):
    return (lambda p: jnp.sum(jax.lax.cummax(p["x"]))), {"x": g(rng, n)}


# 8. a re-indexing of a centered vector reads as the vector itself
@add("8a roll", "0.5: sum x_i x_i-1", {"x": 0.0}, VEC, 256)
def _(n, rng):
    return (lambda p: jnp.dot(p["x"], jnp.roll(p["x"], 1))), {"x": g(rng, n)}


@add("8b reverse", "0.5", {"x": 0.0}, VEC, 256)
def _(n, rng):
    return (lambda p: jnp.dot(p["x"], p["x"][::-1])), {"x": g(rng, n)}


@add("8c permutation", "0.5", {"x": 0.0}, VEC, 256)
def _(n, rng):
    perm = jnp.asarray(np.random.default_rng(7).permutation(n))
    return (lambda p: jnp.dot(p["x"], p["x"][perm])), {"x": g(rng, n)}


@add("8d tril-triu", "0.5: only the diagonal pairs", {"W": -0.5, "x": 0.0}, MAT, 64)
def _(n, rng):
    return (lambda p: jnp.dot(jnp.tril(p["W"]) @ p["x"], jnp.triu(p["W"]) @ p["x"])), {"W": W_(rng, n), "x": g(rng, n)}


# 9. a leaf with a fixed axis is one Gaussian (one initial matrix)
@add("9a rows-of-one-leaf", "0.5", {"X": 0.0}, VEC, 256)
def _(n, rng):
    return (lambda p: jnp.dot(p["X"][0], p["X"][1])), {"X": g(rng, 2, n)}


@add("9b fused-kernel-n3n-qk", "0.5: q . k from W[:, 0, :] and W[:, 1, :]", {"W": -0.5, "x": 0.0}, MAT, 64)
def _(n, rng):
    def fn(p):
        qkv = jnp.einsum("i,ikj->kj", p["x"], p["W"])
        return jnp.dot(qkv[0], qkv[1])
    return fn, {"W": g(rng, n, 3, n, scale=n ** -0.5), "x": g(rng, n)}


# 10. the identity matrix, a diagonal selection and a band read as dense
@add("10a eye-plus-W", "1: |x + W x|^2", {"W": -0.5, "x": 0.0}, MAT, 16)
def _(n, rng):
    return (lambda p: jnp.sum(((jnp.eye(n) + p["W"]) @ p["x"]) ** 2)), {"W": W_(rng, n), "x": g(rng, n)}


@add("10b trace-W", "0: n entries of n^-1/2", {"W": -0.5}, MAT, 64)
def _(n, rng):
    return (lambda p: jnp.trace(p["W"])), {"W": W_(rng, n)}


def _swa(S, rng):
    d, w = 8, 4
    x = rng.standard_normal((S, d)).astype(np.float32)

    def fn(p, dd, h):
        s = (dd["x"] @ p["Wq"].T) @ (dd["x"] @ p["Wk"].T).T / d ** 0.5
        i, j = jnp.arange(S)[:, None], jnp.arange(S)[None, :]
        pr = jax.nn.softmax(jnp.where((j <= i) & (i - j < w), s, -jnp.inf), axis=-1)
        return jnp.sum(pr ** 2)
    return fn, ({"Wq": g(rng, d, d, scale=d ** -0.5), "Wk": g(rng, d, d, scale=d ** -0.5)}, {"x": x}, {})


add("10c sliding-window-attn", "1: S queries, sum_j p^2 ~ 1/w each", {}, MAT, 16, kind="general", symbol="S")(_swa)


# 11. a power with a float literal exponent
@add("11 pow-3.0", "0.5: x^3 is odd", {"x": 0.0}, VEC, 256)
def _(n, rng):
    return (lambda p: jnp.sum(p["x"] ** 3.0)), {"x": g(rng, n)}


# 12. a matrix plus its own transpose
@add("12 W-plus-WT", "1: (Wx).(W^T x) + |W^T x|^2", {"W": -0.5, "x": 0.0}, MAT, 16)
def _(n, rng):
    return (lambda p: jnp.dot((p["W"] + p["W"].T) @ p["x"], p["W"].T @ p["x"])), {"W": W_(rng, n), "x": g(rng, n)}


# 13. exp(x) - 1 written as a difference: the ones cancel to first order only
@add("13 vae-kl", "1: E[e^l - 1 - l] = 0.65 per unit", {"l": 0.0}, VEC, 64)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.exp(p["l"]) - 1.0 - p["l"])), {"l": g(rng, n)}


# training: a masked mean loss over the context, one SGD step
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
    return fn, ({"emb": g(rng, V, d), "w": g(rng, d, scale=d ** -0.5)}, {"tok": tok, "y": y}, {})


add("T masked-lm-sgd", "0: a mean over S tokens", {}, VEC, 16, kind="general", symbol="S")(_masked_lm)


# 14. one-hot indicators, combined comparisons and a row norm written as an einsum
@add("14a one-hot-pick", "0: x[t] (refused: its gradient's spikes over a 1/n background)", {"x": 0.0}, VEC, 16,
     kind="general")
def _(n, rng):
    t = rng.integers(0, n, (8,)).astype(np.int32)
    return (lambda p, d, h: jnp.sum(jax.nn.one_hot(d["t"], n) * p["x"][None, :])), ({"x": g(rng, n)}, {"t": t}, {})


@add("14b and-where", "1: E[x 1(x>0) 1(y>0)] = 0.2", {"x": 0.0, "y": 0.0}, VEC, 16)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.where((p["x"] > 0) & (p["y"] > 0), p["x"], 0.0))), {"x": g(rng, n), "y": g(rng, n)}


@add("14c einsum-row-norm", "1: n rows of norm 1", {"W": -0.5}, MAT, 16)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.einsum("ij,ij->i", p["W"], p["W"]))), {"W": W_(rng, n)}


@add("14d where-broadcast", "1: E[x 1(x>0)] = 0.4, 4 copies", {"x": 0.0}, VEC, 16)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.where((p["x"] > 0)[:, None], p["x"][:, None] * jnp.ones((1, 4)), 0.0))), \
        {"x": g(rng, n)}



# The second probe (training steps, normalizations, masks and indices, reductions, reuse): F1 to F8
# F1. a boolean mask moved by a layout op other than the listed ones (Interp.bookkeeping) loses its comparison
@add("F1a mask-concat-where", "1: where(m, v, 0) with m = (v > 0) is relu(v): E[v 1(v>0)] = 0.40 on 2n entries",
     {"x": 0.0, "y": 0.0}, VEC, 32)
def _(n, rng):
    def fn(p):
        m = jnp.concatenate([p["x"] > 0, p["y"] > 0])
        return jnp.sum(jnp.where(m, jnp.concatenate([p["x"], p["y"]]), 0.0))
    return fn, {"x": g(rng, n), "y": g(rng, n)}


@add("F1b mask-gather-where", "1: relu(x) re-indexed by one permutation, 0.40 n", {"x": 0.0}, VEC, 32)
def _(n, rng):
    perm = jnp.asarray(np.random.default_rng(7).permutation(n))
    return (lambda p: jnp.sum(jnp.where((p["x"] > 0)[perm], p["x"][perm], 0.0))), {"x": g(rng, n)}


@add("F1c mask-dus-where", "1: a mask written into a False buffer by dynamic_update_slice, 0.40 n", {"x": 0.0}, VEC, 32)
def _(n, rng):
    def fn(p):
        m = jax.lax.dynamic_update_slice(jnp.zeros((2 * n,), bool), p["x"] > 0, (0,))
        return jnp.sum(jnp.where(m, jnp.concatenate([p["x"], p["x"]]), 0.0))
    return fn, {"x": g(rng, n)}


# F2. where with integer branches: integer bookkeeping, of order one with a mean and no dependence on x
@add("F2a int-where-sign", "0.5: where(x > 0, 1, -1) is sign(x), centered: sqrt(n)", {"x": 0.0}, VEC, 64)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.where(p["x"] > 0, 1, -1).astype(jnp.float32))), {"x": g(rng, n)}


@add("F2b int-where-sign-times-x", "1: sign(x) x = |x|, mean 0.80 per entry", {"x": 0.0}, VEC, 64)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.where(p["x"] > 0, 1, -1).astype(jnp.float32) * p["x"])), {"x": g(rng, n)}


# F3. positions against a fixed literal, or one position, in a where: read as dense
@add("F3a prefix-mask", "0: x_0^2 + .. + x_3^2, four positions out of n", {"x": 0.0}, VEC, 32)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.where(jnp.arange(n) < 4, p["x"] ** 2, 0.0))), {"x": g(rng, n)}


@add("F3b position-eq-where", "0: x_0^2, one position (as a number one_hot is sized; in a where it is not)",
     {"x": 0.0}, VEC, 32)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.where(jnp.arange(n) == 0, p["x"] ** 2, 0.0))), {"x": g(rng, n)}


def _prefix_keys(S, rng):
    d = 8
    x = rng.standard_normal((S, d)).astype(np.float32)

    def fn(p, dd, h):
        s = (dd["x"] @ p["Wq"].T) @ (dd["x"] @ p["Wk"].T).T / d ** 0.5
        pr = jax.nn.softmax(jnp.where(jnp.arange(S)[None, :] < 4, s, -jnp.inf), axis=-1)
        return jnp.sum(pr ** 2)
    return fn, ({"Wq": g(rng, d, d, scale=d ** -0.5), "Wk": g(rng, d, d, scale=d ** -0.5)}, {"x": x}, {})


add("F3c prefix-keys-attn", "1: S queries each attending to the same 4 keys: sum_j p^2 >= 1/4 per query",
    {"Wq": 0.0, "Wk": 0.0}, MAT, 16, kind="general", symbol="S")(_prefix_keys)


# F4. top_k with k growing: the k largest keep the input's (absent) mean (Interp._rule_top_k)
@add("F4a topk-half-sum", "1: the n/2 largest of n centered entries, mean 0.80", {"x": 0.0}, VEC, 32)
def _(n, rng):
    return (lambda p: jnp.sum(jax.lax.top_k(p["x"], n // 2)[0])), {"x": g(rng, n)}


@add("F4b topk-idx-gather", "1: x at the indices of its n/2 largest: the same sum", {"x": 0.0}, VEC, 32)
def _(n, rng):
    return (lambda p: jnp.sum(p["x"][jax.lax.top_k(p["x"], n // 2)[1]])), {"x": g(rng, n)}


# F5. cumulative ops over a fixed axis keep the input's record (Interp._rule_cumulative)
@add("F5a cummax-fixed-axis", "1: the running max of 4 N(0,1) at its end is their max, mean 1.03", {"X": 0.0}, VEC, 32)
def _(n, rng):
    return (lambda p: jnp.sum(jax.lax.cummax(p["X"], axis=1)[:, -1])), {"X": g(rng, n, 4)}


@add("F5b cumprod-fixed-axis", "1: cumprod[:, 1] x0 x1 = x0^2 x1^2, mean 1", {"X": 0.0}, VEC, 32)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.cumprod(p["X"], axis=1)[:, 1] * p["X"][:, 0] * p["X"][:, 1])), {"X": g(rng, n, 4)}


@add("F5c cumlogsumexp-fixed-axis", "1: logsumexp of 4 N(0,1), mean 1.9", {"X": 0.0}, VEC, 32)
def _(n, rng):
    return (lambda p: jnp.sum(jax.lax.cumlogsumexp(p["X"], axis=1)[:, -1])), {"X": g(rng, n, 4)}


# F6. centering over a growing axis keeps the mean (a difference read as a sum, records.joined)
@add("F6a centered-relu-dot-relu", "0.5: sum (r_i - mean r) s_i = sum (r_i - rbar)(s_i - sbar), r, s independent",
     {"X": 0.0}, VEC, 64)
def _(n, rng):
    def fn(p):
        r, s = jax.nn.relu(p["X"][0]), jax.nn.relu(p["X"][1])
        return jnp.dot(r - jnp.mean(r), s)
    return fn, {"X": g(rng, 2, n)}


def _ln_dot(n, rng):
    d = 8

    def ln(x):
        return (x - jnp.mean(x)) / jnp.sqrt(jnp.var(x) + 1e-5)

    def fn(p, dd, h):
        return jnp.dot(ln(jax.nn.relu(p["A"] @ dd["x"])), jax.nn.relu(p["B"] @ dd["x"]))
    return fn, ({"A": g(rng, n, d, scale=d ** -0.5), "B": g(rng, n, d, scale=d ** -0.5)}, {"x": g(rng, d)}, {})


add("F6b layernorm-relu-dot-relu", "0.5: LN(relu(A x)) is centered over the width; against relu(B x), independent",
    {"A": 0.0, "B": 0.0}, VEC, 64, kind="general")(_ln_dot)


# F7. tanh' and sigmoid' as autodiff writes them ((1 - t) + (1 - t) t, s (1 - s)): a mean slope that cancels exactly
@add("F7a tanh-grad-dot-x", "0.5: x . grad sum tanh(x) = sum tanh'(x) x, odd in x", {"x": 0.0}, VEC, 64)
def _(n, rng):
    return (lambda p: jnp.dot(jax.grad(lambda u: jnp.sum(jnp.tanh(u)))(p["x"]), p["x"])), {"x": g(rng, n)}


@add("F7b sigmoid-grad-dot-x", "0.5: sum sigma'(x) x, odd in x", {"x": 0.0}, VEC, 64)
def _(n, rng):
    return (lambda p: jnp.dot(jax.grad(lambda u: jnp.sum(jax.nn.sigmoid(u)))(p["x"]), p["x"])), {"x": g(rng, n)}


@add("F7c tanh-grad-through-W", "0.5: x . W^T tanh'(W x) = sum_i tanh'(z_i) z_i, z = W x: odd, no Z-dot term",
     {"W": -0.5, "x": 0.0}, MAT4, 64)
def _(n, rng):
    def fn(p):
        return jnp.dot(jax.grad(lambda u: jnp.sum(jnp.tanh(p["W"] @ u)))(p["x"]), p["x"])
    return fn, {"W": W_(rng, n), "x": g(rng, n)}


# F8. an axis of n + c entries: its exponent is log2((2 N0 + c)/(N0 + c)), not snapped (trace.Pair._var)
@add("F8 concat-16-fixed", "1: n + 16 entries of order one squared (reads log2(80/48) = 0.74 at N0 = 32)",
     {"x": 0.0, "c": 0.0}, VEC, 32)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.concatenate([p["x"], p["c"]]) ** 2)), {"x": g(rng, n), "c": g(rng, 16)}


# G. found after the probes: a comparison used as a number keeps its step's dependences, the value's over its scale
@add("G1 mask-small-times-x", "0.5: n entries of n^-1/2, half kept", {"x": -0.5}, VEC, 64)
def _(n, rng):
    return (lambda p: jnp.sum((p["x"] > 0).astype(jnp.float32) * p["x"])), {"x": g(rng, n, scale=n ** -0.5)}


@add("G2 mask-large-times-x", "1.5: n entries of n^1/2, half kept", {"x": 0.5}, VEC, 64)
def _(n, rng):
    return (lambda p: jnp.sum((p["x"] > 0).astype(jnp.float32) * p["x"])), {"x": g(rng, n, scale=n ** 0.5)}


@add("G4 pow-3.0-grad-dot-x", "0.5: x . grad sum x ** 3.0 = 3 sum x^3, odd", {"x": 0.0}, VEC, 64)
def _(n, rng):
    return (lambda p: jnp.dot(jax.grad(lambda u: jnp.sum(u ** 3.0))(p["x"]), p["x"])), {"x": g(rng, n)}


@add("G5 abs-grad-sum", "0.5: sum sign(x), as autodiff writes it 1(x >= 0) - 1(x < 0) (an approximation: reads n)",
     {"x": 0.0}, VEC, 64)
def _(n, rng):
    return (lambda p: jnp.sum(jax.grad(lambda u: jnp.sum(jnp.abs(u)))(p["x"]))), {"x": g(rng, n)}


@add("G6 where-abs-times-x", "0.5: sum |x| x written where(x > 0, x, -x), odd (read as |x|)", {"x": 0.0},
     VEC, 64)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.where(p["x"] > 0, p["x"], -p["x"]) * p["x"])), {"x": g(rng, n)}


@add("G7 cos-times-x", "0.5: sum cos(x) x, odd since cos is even", {"x": 0.0}, VEC, 64)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.cos(p["x"]) * p["x"])), {"x": g(rng, n)}


@add("G3 floor-small-times-x", "0.5: floor(x) = -1 where x < 0, so n entries of n^-1/2, half kept", {"x": -0.5}, VEC,
     64)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.floor(p["x"]) * p["x"])), {"x": g(rng, n, scale=n ** -0.5)}


# H. comparisons and selects, reductions to a maximum, and values near one
H = (256, 1024, 4096, 16384)
HM = (64, 128, 256, 512, 1024)
HL = (16, 32, 64, 128, 256)


@add("H1 less-1-x", "1: where(jnp.less(1, x), x, 0) is where(x > 1, x, 0), mean phi(1)", {"x": 0.0}, H, 32)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.where(jnp.less(1.0, p["x"]), p["x"], 0.0))), {"x": g(rng, n)}


@add("H2 one-minus-mask", "1: sum 1 - where(x > 0, 1, 0) counts n/2", {"x": 0.0}, H, 32)
def _(n, rng):
    return (lambda p: jnp.sum(1.0 - jnp.where(p["x"] > 0, 1.0, 0.0))), {"x": g(rng, n)}


@add("H3 one-minus-masked-exp", "1: sum 1 - 1(x > 0) exp(y), y of n^-1, about 1(x <= 0)", {"x": 0.0, "y": -1.0}, H, 32)
def _(n, rng):
    return (lambda p: jnp.sum(1.0 - jnp.where(p["x"] > 0, jnp.exp(p["y"]), 0.0))), \
        {"x": g(rng, n), "y": g(rng, n, scale=n ** -1.0)}


@add("H4 not-sign", "0.5: where(~(x > 0), 1, -1) = -sign(x), centered", {"x": 0.0}, H, 32)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.where(~(p["x"] > 0), 1.0, -1.0))), {"x": g(rng, n)}


@add("H5 sign-x-minus-y", "0.5: where(x > y, 1, -1) = sign(x - y), centered", {"x": 0.0, "y": 0.0}, H, 32)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.where(p["x"] > p["y"], 1.0, -1.0))), {"x": g(rng, n), "y": g(rng, n)}


@add("H6 sign-about-eps", "0.5: where(x > 1e-6, 1, -1), centered", {"x": 0.0}, H, 32)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.where(p["x"] > 1e-6, 1.0, -1.0))), {"x": g(rng, n)}


@add("H7 concat-sign", "0.5: where(concat(x > 0, y > 0), 1, -1), centered", {"x": 0.0, "y": 0.0}, H, 32)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.where(jnp.concatenate([p["x"] > 0, p["y"] > 0]), 1.0, -1.0))), \
        {"x": g(rng, n), "y": g(rng, n)}


@add("H8 onehot-where-times", "0: where(arange(n) == 0, 1, 0) x^2 = x_0^2 (refused, as one_hot's)", {"x": 0.0}, H, 32)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.where(jnp.arange(n) == 0, 1.0, 0.0) * p["x"] ** 2)), {"x": g(rng, n)}


@add("H9 running-count-last", "1: cumsum(x > 0) at its last entry counts n/2", {"x": 0.0}, H, 32)
def _(n, rng):
    return (lambda p: jnp.sum(jax.lax.slice(jnp.cumsum((p["x"] > 0).astype(jnp.float32)), (n - 1,), (n,)))), \
        {"x": g(rng, n)}


@add("H10 sort-top-half", "1: the n/2 largest via sort, mean 0.80 (refused)", {"x": 0.0}, H, 32)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.sort(p["x"])[n // 2:])), {"x": g(rng, n)}


@add("H11 sort-fixed-axis-last", "1: row maxima over 4 columns via sort, mean 1.03 (refused)", {"X": 0.0}, H, 32)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.sort(p["X"], axis=1)[:, -1])), {"X": g(rng, n, 4)}


@add("H12 einsum-W-WT", "0: sum_ij W_ij W_ji = tr(W W), order one", {"W": -0.5}, HM, 32)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.einsum("ij,ij->i", p["W"], p["W"].T))), {"W": W_(rng, n)}


@add("H13 exp-square-minus-one", "1: sum exp(W * W) - 1 ~ sum W^2 = n", {"W": -0.5}, HM, 16)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.exp(p["W"] * p["W"]) - 1.0)), {"W": W_(rng, n)}


@add("H14 exp-stack-slice", "1: exp of a scan's stacked tanh outputs, the last step summed: n", {"W": -0.5, "x": 0.0},
     HM, 16)
def _(n, rng):
    def fn(p):
        def body(h, w):
            h = jnp.tanh(w @ h)
            return h, h
        _, ys = jax.lax.scan(body, p["x"], p["W"])
        return jnp.sum(jnp.exp(ys)[-1])
    return fn, {"W": g(rng, 3, n, n, scale=n ** -0.5), "x": g(rng, n)}


@add("H15 mask-of-masks", "1: where((z > 0 ? x > 0 : y > 0) & (x > 1), 1, 0) counted", {"x": 0.0, "y": 0.0, "z": 0.0},
     H, 32)
def _(n, rng):
    def fn(p):
        m = jnp.where(p["z"] > 0, p["x"] > 0, p["y"] > 0)
        return jnp.sum(jnp.where(m & (p["x"] > 1.0), 1.0, 0.0))
    return fn, {"x": g(rng, n), "y": g(rng, n), "z": g(rng, n)}


@add("H16 maxpool-centered", "1: max pools of two over a fixed axis, mean 0.56", {"X": 0.0}, H, 32)
def _(n, rng):
    return (lambda p: jnp.sum(jax.lax.reduce_window(p["X"], -jnp.inf, jax.lax.max, (1, 2), (1, 2), "VALID"))), \
        {"X": g(rng, n, 4)}


@add("H17 max-over-one", "0.5: the maximum of one entry is the entry, centered", {"x": 0.0}, H, 32)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.max(p["x"][:, None], axis=1))), {"x": g(rng, n)}


@add("H18 rows-negative-index", "0.5: X[0] . X[-1] of a (2, n) leaf, independent rows", {"X": 0.0}, H, 32)
def _(n, rng):
    return (lambda p: jnp.dot(p["X"][0], p["X"][-1])), {"X": g(rng, 2, n)}


def _decided_and(n, rng):
    def fn(p, d, h):
        return jnp.sum(jnp.where((h["s"] > 1.0) & (p["x"] > 0), p["x"], 0.0))
    return fn, ({"x": g(rng, n)}, {}, {"s": np.float32(n)})


add("H19 decided-and-compare", "1: s = n > 1 always, so where(x > 0, x, 0)", {"x": 0.0}, H, 32, kind="general")(
    _decided_and)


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
        return fn, ({"W": g(rng, L, n, n, scale=n ** -0.5)}, {"x": g(rng, n)}, {})
    return build


add("H20 depth-mask-times", "0.5: L increments (z > 0) z / sqrt(L), each with a mean", {}, HL, 32, kind="general",
    symbol="L")(_depth_increment("mask"))
add("H21 depth-max-fixed-axis", "0.5: L increments max of 4 / sqrt(L), each with a mean", {}, HL, 32, kind="general",
    symbol="L")(_depth_increment("max"))


@add("H22 xor-sign", "0.5: where(xor(x > 0, y > 0), 1, -1), centered (an approximation: reads n)", {"x": 0.0, "y": 0.0},
     H, 32)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.where(jnp.logical_xor(p["x"] > 0, p["y"] > 0), 1.0, -1.0))), \
        {"x": g(rng, n), "y": g(rng, n)}


@add("H23 cummax-first-column", "0.5: a running max's first column is its input (an approximation: reads n)",
     {"X": 0.0}, H, 32)
def _(n, rng):
    return (lambda p: jnp.sum(jax.lax.cummax(p["X"], axis=1)[:, 0])), {"X": g(rng, n, 4)}


@add("H24 mask-outer-where", "1.5: sum_ij where(x_i > 0, y_j, 0) (an approximation: reads n)", {"x": 0.0, "y": 0.0},
     HM, 32)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.where((p["x"] > 0)[:, None], p["y"][None, :], 0.0))), \
        {"x": g(rng, n), "y": g(rng, n)}


@add("H25 mask-minus-mask", "0.5: sum 1(x > 0) - 1(y > 0), the means cancelling (an approximation: reads n)",
     {"x": 0.0, "y": 0.0}, H, 32)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.where(p["x"] > 0, 1.0, 0.0) - jnp.where(p["y"] > 0, 1.0, 0.0))), \
        {"x": g(rng, n), "y": g(rng, n)}


# I: the select read as its cases times their steps
@add("I1 select-shared-part", "0.5: sum where(u > 0, h + v, h) u = sum h u + sum v u 1(u > 0), h = relu(a)",
     {"u": 0.0, "a": 0.0, "v": 0.0}, H, 32)
def _(n, rng):
    def fn(p):
        h = jax.nn.relu(p["a"])
        return jnp.sum(jnp.where(p["u"] > 0, h + p["v"], h) * p["u"])
    return fn, {"u": g(rng, n), "a": g(rng, n), "v": g(rng, n)}


@add("I2 select-signed-parts", "1: sum where(u > 0, h - v, h + v) u = sum h u - sum v |u|, v of mean 1",
     {"u": 0.0, "a": 0.0, "v": 0.0}, H, 32)
def _(n, rng):
    def fn(p):
        h = jax.nn.relu(p["a"])
        return jnp.sum(jnp.where(p["u"] > 0, h - p["v"], h + p["v"]) * p["u"])
    return fn, {"u": g(rng, n), "a": g(rng, n), "v": 1.0 + g(rng, n)}


@add("I3 select-ones", "0: sum where(x > 0, exp(-x), 1) x for x of n^-1/2: 1 + (exp(-x) - 1) 1(x > 0)", {"x": -0.5}, H,
     32)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.where(p["x"] > 0, jnp.exp(-p["x"]), 1.0) * p["x"])), {"x": g(rng, n, scale=n ** -0.5)}


@add("I4 select-ne-position", "0: where(arange(n) != 0, 0, y) takes y at one position (refused)", {"y": 0.0}, H, 32)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.where(jnp.arange(n) != 0, 0.0, p["y"]))), {"y": g(rng, n)}


def _select_carry(L, rng):
    n = 16

    def fn(p, d, h):
        def body(x, w):
            return jnp.where(w @ d["x"] > 0, x + 1.0 / L, x), None
        x, _ = jax.lax.scan(body, jnp.zeros(n), p["W"])
        return jnp.sum(x)
    return fn, ({"W": g(rng, L, n, n, scale=n ** -0.5)}, {"x": g(rng, n)}, {})


add("I5 depth-select-carry", "0: x + 1(z > 0)/L over L layers, the carry passing through the select", {}, HL, 32,
    kind="general", symbol="L")(_select_carry)


def _gated_ema(S, rng):
    n = 8

    def fn(p, d, h):
        def body(hc, t):
            xt, k = t
            return jnp.where(k > 0, (1.0 - h["r"]) * hc + h["r"] * xt, hc), None
        out, _ = jax.lax.scan(body, jnp.zeros(n), (d["x"], d["k"]))
        return jnp.sum(out * p["w"])
    return fn, ({"w": g(rng, n)}, {"x": 1.0 + g(rng, S, n), "k": g(rng, S, n)}, {"r": np.float32(S ** -0.5)})


add("I6 context-gated-ema",
    "0: a moment of rate S^-1/2 kept where a mask fails: memory S^1/2 < S, of the input's order", {}, HL, 32,
    kind="general", symbol="S")(_gated_ema)


@add("I7 relu-squared-dot", "1: sum relu(x)^2 x = 2 sum relu(x) 1(x > 0) Var(x)", {"x": 0.0}, H, 32)
def _(n, rng):
    return (lambda p: jnp.sum(jax.nn.relu(p["x"]) ** 2 * p["x"])), {"x": g(rng, n)}


@add("I8 abs-shifted-dot", "1: sum |1 + x| x = E[sign(1 + x)] Var(x) n", {"x": 0.0}, H, 32)
def _(n, rng):
    return (lambda p: jnp.sum(jnp.abs(1.0 + p["x"]) * p["x"])), {"x": g(rng, n)}


@add("I9 hard-tanh-nested-where", "0.5: sum hard_tanh(x), odd (an approximation: reads n, two one-sided means)",
     {"x": 0.0}, H, 32)
def _(n, rng):
    return (lambda p: jnp.sum(jax.nn.hard_tanh(p["x"]))), {"x": g(rng, n)}


@add("I10 stable-sigmoid-where", "0: sum sigmoid(x) x for x of n^-1/2, written stably with where (an approximation: "
     "reads n^1/2, a jump where the cases agree)", {"x": -0.5}, H, 32)
def _(n, rng):
    def sig(x):
        return jnp.where(x >= 0, 1 / (1 + jnp.exp(-x)), jnp.exp(x) / (1 + jnp.exp(x)))
    return (lambda p: jnp.sum(sig(p["x"]) * p["x"])), {"x": g(rng, n, scale=n ** -0.5)}

if __name__ == "__main__":
    names = [k for k in P if any(k.startswith(a) for a in sys.argv[1:] if not a.startswith("--"))] or list(P)
    agree = 0
    for name in names:
        build, exps, hand, ns, seeds, kind, symbol = P[name]
        c = reading(build, exps, kind, symbol)
        m = float("nan") if "--no-measure" in sys.argv else slope(build, ns, seeds, kind)
        ok = isinstance(c, float) and abs(c - m) <= 0.15
        agree += ok
        cs = f"{c:+.2f}" if isinstance(c, float) else c[:60]
        print(f"{name:26s} reads {cs:>8s}  measured {m:+.3f}  {'agrees' if ok else '':6s}  hand {hand}", flush=True)
    print(f"{agree} of {len(names)} agree with the measurement")
