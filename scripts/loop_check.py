"""Random loops over a growing length, the calculus's readings against their measured growth.

    python scripts/loop_check.py [N] [--procs P] [--show all]

Program i (of N, 400 by default) carries a vector c of 8 entries, started at zero, through S steps of data x_t (of mean
1, as the calculus reads data) and k_t (centered) and the step index t. Its new value comes from a small grammar: the
carry, decayed at a rate r of S^-1, S^-1/2 or 1/2, halved, gated by sigmoid(k_t), reversed, rotated, permuted, its
halves swapped, negated or passed through tanh, plus increments a x_t, a relu(x_t), a sigmoid(k_t) x_t, r x_t or a (a of
S^-1/2, S^-1 or 1), combined as a sum, a sum with a second carry term, a select by k_t > 0 or by t % m == 0, a reset
every m steps, a running maximum, a ring-buffer write, a lax.cond by t % m, a moving average c + r (x - c), or a second
carry added in. The output is sum(c w), sum(c^2) or sum(c) of the final carry.

For each program the calculus reads the output's exponent in S (or refuses), and the least-squares slope of
log2 rms(output over 64 seeds) on log2 S for S of 64, 128 and 256 measures it (the sizes from 16 on tell an
accelerating, geometric growth). A reading within 0.25 of the slope agrees, as does a running maximum's reading up to
0.45 below it (the maximum of many slots grows by a log factor, about 0.25 to 0.35 on these sizes), and a reading that
the loop diverges (a carry whose fixed point keeps growing, which a solve takes for a diverged run) or a refusal
agrees where the program grows geometrically. A refusal of a program that does not diverge is conservative, and a
reading off the slope, of a diverging program, or of divergence where the program holds is a misread, printed with
the program. An output exactly zero at a measured size (a schedule that cancels the carry at those lengths) has no
slope and counts apart ('exact zero')."""
import concurrent.futures as cf
import multiprocessing
import random
import sys

import numpy as np

N = 8
SIZES = (16, 32, 64, 128, 256)
SEEDS = 64
S0 = 32
TOL = 0.25
LOG = 0.45             # a running maximum's log factor


def _carry(rng):
    """A transform of the carry: (description, fn(c, x, k, t, h))."""
    import jax.numpy as jnp
    perm = np.array([3, 0, 6, 1, 7, 2, 5, 4])
    forms = {
        "c": lambda c, x, k, t, h: c,
        "(1-r)c": lambda c, x, k, t, h: (1.0 - h["r"]) * c,
        "c/2": lambda c, x, k, t, h: 0.5 * c,
        "sig(k)c": lambda c, x, k, t, h: c / (1.0 + jnp.exp(-k)),
        "rev(c)": lambda c, x, k, t, h: c[::-1],
        "roll(c)": lambda c, x, k, t, h: jnp.roll(c, 1),
        "-c": lambda c, x, k, t, h: -c,
        "tanh(c)": lambda c, x, k, t, h: jnp.tanh(c),
        "perm(c)": lambda c, x, k, t, h: c[perm],
        "flip(c)": lambda c, x, k, t, h: jnp.concatenate([c[N // 2:], c[:N // 2]]),
    }
    name = rng.choice(["c", "c", "(1-r)c", "c/2", "sig(k)c", "rev(c)", "roll(c)", "-c", "tanh(c)", "perm(c)",
                       "flip(c)"])
    return name, forms[name]


def _increment(rng):
    """An increment: (description, fn(c, x, k, t, h))."""
    import jax.numpy as jnp
    forms = {
        "a x": lambda c, x, k, t, h: h["a"] * x,
        "a relu(x)": lambda c, x, k, t, h: h["a"] * jnp.maximum(x, 0.0),
        "a sig(k) x": lambda c, x, k, t, h: h["a"] * x / (1.0 + jnp.exp(-k)),
        "r x": lambda c, x, k, t, h: h["r"] * x,
        "x": lambda c, x, k, t, h: x,
        "a": lambda c, x, k, t, h: h["a"] * jnp.ones_like(x),
    }
    name = rng.choice(["a x", "a x", "a relu(x)", "a sig(k) x", "r x", "x", "a"])
    return name, forms[name]


def program(i):
    """(description, build) for program i, where build(S, rng) returns (fn, (params, data, hypers))."""
    import jax.numpy as jnp
    from jax import lax
    rng = random.Random(i)
    form = rng.choice(["T+A", "T+A", "T+U+A", "where_k", "where_t", "reset", "max", "ring", "cond_t", "ema", "T+A+B",
                       "where_k2", "two_carry"])
    rate, amp, m = rng.choice(["S^-1", "S^-1/2", "1/2"]), rng.choice(["S^-1/2", "S^-1", "1"]), rng.choice([2, 3, 4])
    (t1, T1), (t2, T2), (a1, A1), (a2, A2) = _carry(rng), _carry(rng), _increment(rng), _increment(rng)
    out = rng.choice(["sum c w", "sum c^2", "sum c"])
    zero_reset = rng.random() < 0.5
    two = lambda F, G: (lambda c, x, k, t, h: F(c, x, k, t, h) + G(c, x, k, t, h))
    upd, desc = {
        "T+A": (two(T1, A1), f"{t1} + {a1}"),
        "T+A+B": (lambda c, x, k, t, h: T1(c, x, k, t, h) + A1(c, x, k, t, h) + A2(c, x, k, t, h), f"{t1} + {a1} + "
                                                                                                   f"{a2}"),
        "T+U+A": (lambda c, x, k, t, h: T1(c, x, k, t, h) + T2(c, x, k, t, h) + A1(c, x, k, t, h), f"{t1} + {t2} + "
                                                                                                   f"{a1}"),
        "where_k": (lambda c, x, k, t, h: jnp.where(k > 0, two(T1, A1)(c, x, k, t, h), T2(c, x, k, t, h)),
                    f"where(k > 0, {t1} + {a1}, {t2})"),
        "where_k2": (lambda c, x, k, t, h: jnp.where(k > 0, two(T1, A1)(c, x, k, t, h), two(T2, A2)(c, x, k, t, h)),
                     f"where(k > 0, {t1} + {a1}, {t2} + {a2})"),
        "where_t": (lambda c, x, k, t, h: jnp.where(t % m == 0, two(T1, A1)(c, x, k, t, h), two(T2, A2)(c, x, k, t, h)),
                    f"where(t % {m} == 0, {t1} + {a1}, {t2} + {a2})"),
        "reset": (lambda c, x, k, t, h: jnp.where(t % m == 0, 0.0 * c if zero_reset else A2(c, x, k, t, h),
                                                  two(T1, A1)(c, x, k, t, h)),
                  f"where(t % {m} == 0, {'0' if zero_reset else a2}, {t1} + {a1})"),
        "max": (lambda c, x, k, t, h: jnp.maximum(T1(c, x, k, t, h), jnp.abs(A1(c, x, k, t, h))), f"max({t1}, |{a1}|)"),
        "ring": (lambda c, x, k, t, h: lax.dynamic_update_slice(T1(c, x, k, t, h), A1(c, x, k, t, h)[:1], (t % N,)),
                 f"dus({t1}, ({a1})[:1], t % {N})"),
        "cond_t": (lambda c, x, k, t, h: lax.cond(t % m == 0, lambda c: two(T1, A1)(c, x, k, t, h),
                                                  lambda c: two(T2, A2)(c, x, k, t, h), c),
                   f"cond(t % {m} == 0, {t1} + {a1}, {t2} + {a2})"),
        "ema": (lambda c, x, k, t, h: c + h["r"] * (A1(c, x, k, t, h) - c), f"c + r ({a1} - c)"),
        "two_carry": (None, f"(c, e) <- ({t1} + e, (1-r) e + {a1})"),
    }[form]
    desc = f"[{form}] c <- {desc}   r={rate} a={amp} out={out}"

    def build(S, nprng):
        r = {"S^-1": 1.0 / S, "S^-1/2": S ** -0.5, "1/2": 0.5}[rate]
        a = {"S^-1/2": S ** -0.5, "S^-1": 1.0 / S, "1": 1.0}[amp]
        params = {"w": nprng.standard_normal(N).astype(np.float32)}     # first: the same at both traced sizes
        data = {"x": 1.0 + nprng.standard_normal((S, N)).astype(np.float32),
                "k": nprng.standard_normal((S, N)).astype(np.float32)}

        def fn(p, d, h):
            steps = (d["x"], d["k"], jnp.arange(S))
            if upd is None:
                def body(ce, inp):
                    (c, e), (x, k, t) = ce, inp
                    e = (1.0 - h["r"]) * e + A1(c, x, k, t, h)
                    return (T1(c, x, k, t, h) + e, e), None
                (c, _), _ = lax.scan(body, (jnp.zeros(N), jnp.zeros(N)), steps)
            else:
                c, _ = lax.scan(lambda c, inp: (upd(c, *inp, h), None), jnp.zeros(N), steps)
            zero = 0.0 * jnp.sum(p["w"])          # every program reads its parameter
            return {"sum c w": jnp.sum(c * p["w"]), "sum c^2": jnp.sum(c * c) + zero, "sum c": jnp.sum(c) + zero}[out]
        return fn, (params, data, {"r": np.float32(r), "a": np.float32(a)})
    return desc, build


def measure(build):
    """The slope of log2 rms(output) on log2 S, None where the program grows geometrically, or 'zero' where the output
    is exactly zero at a measured size (a schedule that cancels the carry at those lengths), which no slope measures."""
    import jax
    rms = []
    for S in SIZES:
        f, vals = None, []
        for s in range(SEEDS):
            fn, args = build(S, np.random.default_rng(1000 + s))
            f = f or jax.jit(fn)
            vals.append(float(f(*args)))
        v = np.asarray(vals, np.float64)
        rms.append(float(np.sqrt(np.mean(v * v))) if np.all(np.isfinite(v)) else np.inf)
    rms = np.asarray(rms)
    if not np.all(np.isfinite(rms)) or np.any(rms > 1e30):
        return None
    if np.any(rms == 0):
        return "zero"
    late, early = np.log2(rms[-1] / rms[-2]), np.log2(rms[1] / rms[0])
    if late > 4 and late > 2 * max(early, 0.5):
        return None                              # accelerating: geometric
    return float(np.polyfit(np.log2(SIZES[-3:]), np.log2(rms[-3:]), 1)[0])


def reading(build):
    """The calculus's exponent of the output in S, the parameter's init at exponent 0 (its 8 entries do not grow), a
    refusal, or 'diverges' where the interpreter finds a carry that does not settle."""
    from autop.calculus import D
    from autop.program import Program, interpret
    an = Program(lambda sizes: build(sizes["S"], np.random.default_rng(0)), {"S": S0}, "S")
    absx = {k: D(0.0 if k.startswith("init:") else an.written[k], {k: 1.0}) for k in an.hypers}
    try:
        it, outs = interpret(an, absx)
    except NotImplementedError as err:
        return f"refused: {err}"
    if it.outcome is not None:
        return f"diverges ({it.outcome}): {it.why}"
    return float(outs[0].top())


def check(i):
    desc, build = program(i)
    slope, read = measure(build), reading(build)
    if slope == "zero":
        verdict = "exact zero"
    elif isinstance(read, str) and read.startswith("diverges"):
        verdict = "agrees (diverges)" if slope is None else "misread (holds)"
    elif isinstance(read, str):
        verdict = "refused (diverges)" if slope is None else "refused"
    elif slope is None:
        verdict = "misread (diverges)"
    elif abs(read - slope) <= TOL or (desc.startswith("[max]") and 0.0 <= slope - read <= LOG):
        verdict = "agrees"
    else:
        verdict = "misread"
    return i, desc, slope, read, verdict


def main(argv):
    n = int(argv[0]) if argv and argv[0].isdigit() else 400
    procs = int(argv[argv.index("--procs") + 1]) if "--procs" in argv else 1
    show = "--show" in argv
    if procs > 1:
        with cf.ProcessPoolExecutor(procs, mp_context=multiprocessing.get_context("spawn")) as ex:
            rows = list(ex.map(check, range(n)))
    else:
        rows = [check(i) for i in range(n)]
    counts = {}
    for i, desc, slope, read, verdict in rows:
        counts[verdict] = counts.get(verdict, 0) + 1
        if verdict.startswith("misread") or show:
            ms = "diverges" if slope is None else (slope if isinstance(slope, str) else f"{slope:+.2f}")
            rs = read if isinstance(read, str) else f"{read:+.2f}"
            print(f"{i:4d} {verdict:20s} measured {ms:>9s}  reads {rs[:60]:>9s}  {desc}")
    print(", ".join(f"{v} {k}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])))
    return 1 if any(k.startswith("misread") for k in counts) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
