"""Each elementwise instruction f against its input at three scales: the calculus's reading of five sums against their
measured growth, over n entries x_i = n^a xi_i (xi standard normal) and an independent y of order one:

    mean    sum f(x)                        f's mean
    pair    sum f(x) x                      E[f(x) x] = E[f'(x)] Var(x) (Stein's lemma): f's mean slope
    indep   sum f(x) y                      no pairing: n^1/2 |f|
    dpair   sum f'(x) x, f' by autodiff     the derivative as autodiff writes it, paired with x
    dmean   sum f'(x), f' by autodiff       its mean

    python scripts/stein_check.py [op prefixes...] [--a=-0.5,0,0.5] [--no-measure]

A reading agrees with the slope of log2 rms or of log2 median |sum| over seeds (the median for heavy tails, as of
|x|^-1/2 or 1/x) within 0.15. Functions with a scale of their own (tanh, exp, ...) are read by their linear term,
balance keeping their input of order one, so they run at a <= 0 only. The disagreements left are documented in
MATH.md section 10: the derivatives of abs (and of every function of |x|), of a symmetric clamp, of tanh and the
logistic as autodiff writes them, and bounds of another scale than the value they bound (off balance)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import growth_check as gc  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

F = jnp.float32
# name -> (f, a scale of its own: run at a <= 0 only)
OPS = {
    "relu": (jax.nn.relu, False),
    "abs": (jnp.abs, False),
    "sign": (jnp.sign, False),
    "step": (lambda x: (x > 0).astype(F), False),
    "step-where": (lambda x: jnp.where(x > 0, 1.0, 0.0), False),
    "where-x": (lambda x: jnp.where(x > 0, x, 0.0), False),
    "where-neg": (lambda x: jnp.where(x > 0, x, -x), False),
    "leaky": (lambda x: jnp.maximum(x, 0.1 * x), False),
    "square": (jnp.square, False),
    "cube": (lambda x: x ** 3, False),
    "pow3.0": (lambda x: x ** 3.0, False),
    "sqrt-abs": (lambda x: jnp.sqrt(jnp.abs(x)), False),
    "rsqrt-abs": (lambda x: jax.lax.rsqrt(jnp.abs(x) + 1e-30), False),
    "pow1.5-abs": (lambda x: jnp.abs(x) ** 1.5, False),
    "log-abs": (lambda x: jnp.log(jnp.abs(x)), False),
    "floor": (jnp.floor, False),
    "ceil": (jnp.ceil, False),
    "round": (jnp.round, False),
    "clip1": (lambda x: jnp.clip(x, -1.0, 1.0), False),
    "min1": (lambda x: jnp.minimum(x, 1.0), False),
    "max1": (lambda x: jnp.maximum(x, 1.0), False),
    "gt1": (lambda x: (x > 1.0).astype(F), False),
    "x-gt1": (lambda x: jnp.where(x > 1.0, x, 0.0), False),
    "tanh": (jnp.tanh, True),
    "sigmoid": (jax.nn.sigmoid, True),
    "exp": (jnp.exp, True),
    "expm1": (jnp.expm1, True),
    "log1p-abs": (lambda x: jnp.log1p(jnp.abs(x)), True),
    "erf": (jax.scipy.special.erf, True),
    "sin": (jnp.sin, True),
    "cos": (jnp.cos, True),
    "atan": (jnp.arctan, True),
    "gelu": (jax.nn.gelu, True),
    "silu": (jax.nn.silu, True),
    "softplus": (jax.nn.softplus, True),
}
SUMS = {
    "mean": lambda f: (lambda p: jnp.sum(f(p["x"]))),
    "pair": lambda f: (lambda p: jnp.sum(f(p["x"]) * p["x"])),
    "indep": lambda f: (lambda p: jnp.sum(f(p["x"]) * p["y"])),
    "dpair": lambda f: (lambda p: jnp.dot(jax.grad(lambda u: jnp.sum(f(u)))(p["x"]), p["x"])),
    "dmean": lambda f: (lambda p: jnp.sum(jax.grad(lambda u: jnp.sum(f(u)))(p["x"]))),
}


def build(f, kind, a):
    def b(n, rng):
        return SUMS[kind](f), {"x": gc.g(rng, n, scale=n ** a), "y": gc.g(rng, n)}
    return b


def slopes(b, ns=gc.VEC, seeds=64):
    """The slopes of log2 rms and of log2 median |value| over seeds on log2 n (nan for an exact zero)."""
    rms, med = [], []
    for n in ns:
        f, vals = None, []
        for s in range(seeds):
            fn, params = b(n, np.random.default_rng(1000 + s))
            f = f or jax.jit(fn)
            vals.append(float(f(params)))
        vals = np.abs(np.asarray(vals))
        rms.append(np.sqrt(np.mean(vals ** 2)))
        med.append(np.median(vals))
    fit = lambda y: float(np.polyfit(np.log2(ns), np.log2(y), 1)[0]) if np.all(np.asarray(y) > 0) else float("nan")
    return fit(rms), fit(med)


if __name__ == "__main__":
    scales = [-0.5, 0.0, 0.5]
    for arg in sys.argv[1:]:
        if arg.startswith("--a="):
            scales = [float(v) for v in arg[4:].split(",")]
    names = [k for k in OPS if any(k.startswith(x) for x in sys.argv[1:] if not x.startswith("--"))] or list(OPS)
    bad = 0
    for name in names:
        f, own = OPS[name]
        for a in scales:
            if own and a > 0:
                continue
            for kind in SUMS:
                b = build(f, kind, a)
                c = gc.reading(b, {"x": a, "y": 0.0})
                if not isinstance(c, float):
                    print(f"{name:11s} a={a:+.1f} {kind:6s} {c[:60]}", flush=True)
                    continue
                m, md = (float("nan"),) * 2 if "--no-measure" in sys.argv else slopes(b)
                ok = abs(c - m) <= 0.15 or abs(c - md) <= 0.15 or (c < -100 and not m > -3)
                bad += not ok
                print(f"{name:11s} a={a:+.1f} {kind:6s} reads {c:+8.2f}  rms {m:+.3f}  median {md:+.3f}  "
                      f"{'' if ok else 'differs'}", flush=True)
    print(f"{bad} readings differ from the measurement")
