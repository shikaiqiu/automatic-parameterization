"""One function written many ways must read one way: each activation below is written in several forms that compute the
same values (up to a set of measure zero), and each form must read as the family's first form does.

    python scripts/form_check.py [family...] [--procs P] [--show]

Every form runs inside one MLP, f(x W0^T) wout trained for 4 steps, at muP (W0 of order one, wout of n^-1, SGD's rates
n and n^-1, Adam's 1 and n^-1 with W0's epsilon at n^-1), in four settings: SGD or Adam, and a batch of 8 samples (z = x
W0^T a vector per sample) or of n samples (z an n x n matrix). A form reads its requirements' worst deficit, how many
requirements fall short and the output's exponent, and a form whose worst deficit or output exponent differs from its
family's first form, or that the calculus refuses where the first does not, is printed (the count of short requirements
may differ where the backward pass has other instructions, as jax.nn.relu's own derivative against max's). The first
forms are the library's own, pinned by the rule tests, and the identity's initial output falls short by 1/2. A loss
family (LOSSES: cross-entropy written five ways) is read in a classifier of four classes, relu(x W0^T) W^T, instead.

The forms that read otherwise, all listed in docs/MATH.md section 10: an even function written through a product or a
root (z sign(z), sqrt(z^2), and z^2 itself against |z|^2), a constant of its own beside a transcendental (where(z > 0,
z, exp(z) - 1), (1 + tanh(z / 2)) / 2, 2 sigmoid(2z) - 1, and a GLU's a / (1 + exp(-b)), whose quotient by two terms is
one instruction), a squared ReLU of a matrix written with where, and a variance written mean(z^2) - mean(z)^2, whose two
terms the backward pass of its rsqrt compares."""
import concurrent.futures as cf
import multiprocessing
import sys

import numpy as np

N0 = 32


def families():
    """{family: [(form, f)]}, the first form of each family the reference."""
    import jax
    import jax.numpy as jnp
    import optax
    w = jnp.where
    relu = jax.nn.relu
    return {
        "relu": [("jax.nn.relu", relu), ("max(z, 0)", lambda z: jnp.maximum(z, 0.0)),
                 ("max(0, z)", lambda z: jnp.maximum(0.0, z)), ("where(z > 0, z, 0)", lambda z: w(z > 0, z, 0.0)),
                 ("where(z <= 0, 0, "
                  "z)", lambda z: w(z <= 0, 0.0, z)), ("where(z >= 0, z, 0)", lambda z: w(z >= 0, z, 0.0)),
                 ("z * (z > 0)", lambda z: z * (z > 0)), ("(z + |z|) / 2", lambda z: 0.5 * (z + jnp.abs(z))),
                 ("where(z > 0, z, zeros_like)", lambda z: w(z > 0, z, jnp.zeros_like(z))),
                 ("clip(z, 0, "
                  "None)", lambda z: jnp.clip(z, 0.0, None)), ("where(z > 0, z, 0 z)", lambda z: w(z > 0, z, 0.0 * z))],
        "leaky": [("jax.nn.leaky_relu", lambda z: jax.nn.leaky_relu(z, 0.01)),
                  ("where(z >= 0, z, 0.01 z)", lambda z: w(z >= 0, z, 0.01 * z)),
                  ("max(z, 0.01 "
                   "z)", lambda z: jnp.maximum(z, 0.01 * z)), ("where(z > 0, z, z / "
                                                               "100)", lambda z: w(z > 0, z, z / 100.0)),
                  ("where(z > 0, z, z - 0.99 z)", lambda z: w(z > 0, z, z - 0.99 * z)),
                  ("where(z < 0, 0.01 z, z)", lambda z: w(z < 0, 0.01 * z, z)),
                  ("0.01 z + 0.99 relu(z)", lambda z: 0.01 * z + 0.99 * relu(z)),
                  ("where(z >= 0, z, 0 - (-0.01) z)", lambda z: w(z >= 0, z, 0.0 - (-0.01) * z)),
                  ("relu(z) - 0.01 relu(-z)", lambda z: relu(z) - 0.01 * relu(-z))],
        "abs": [("abs(z)", jnp.abs), ("where(z > 0, z, -z)", lambda z: w(z > 0, z, -z)),
                ("where(z > 0, z, 0 - "
                 "z)", lambda z: w(z > 0, z, 0.0 - z)), ("max(z, -z)", lambda z: jnp.maximum(z, -z)),
                ("where(z < 0, -z, "
                 "z)", lambda z: w(z < 0, -z, z)), ("relu(z) + relu(-z)", lambda z: relu(z) + relu(-z)),
                ("z sign(z)", lambda z: z * jnp.sign(z)), ("sqrt(z^2)", lambda z: jnp.sqrt(z * z))],
        "hard_tanh": [("jax.nn.hard_tanh", jax.nn.hard_tanh), ("clip(z, -1, 1)", lambda z: jnp.clip(z, -1.0, 1.0)),
                      ("max(-1, min(z, 1))", lambda z: jnp.maximum(-1.0, jnp.minimum(z, 1.0))),
                      ("where(z > 1, 1, where(z < -1, -1, z))", lambda z: w(z > 1, 1.0, w(z < -1, -1.0, z)))],
        "relu6": [("jax.nn.relu6", jax.nn.relu6), ("clip(z, 0, 6)", lambda z: jnp.clip(z, 0.0, 6.0)),
                  ("min(max(z, 0), 6)", lambda z: jnp.minimum(jnp.maximum(z, 0.0), 6.0))],
        "relu^2": [("relu(z)^2", lambda z: relu(z) ** 2), ("where(z > 0, z z, 0)", lambda z: w(z > 0, z * z, 0.0)),
                   ("max(z, 0) max(z, 0)", lambda z: jnp.maximum(z, 0.0) * jnp.maximum(z, 0.0)),
                   ("where(z > 0, z^2, 0)", lambda z: w(z > 0, z ** 2, 0.0))],
        "square": [("z ** 2", lambda z: z ** 2), ("z * z", lambda z: z * z), ("jnp.square(z)", jnp.square),
                   ("abs(z) ** 2", lambda z: jnp.abs(z) ** 2), ("z * z * 1.0", lambda z: (z * z) * 1.0)],
        "elu": [("jax.nn.elu", jax.nn.elu), ("where(z > 0, z, expm1(z))", lambda z: w(z > 0, z, jnp.expm1(z))),
                ("where(z > 0, z, exp(z) - 1)", lambda z: w(z > 0, z, jnp.exp(z) - 1.0))],
        "silu": [("jax.nn.silu", jax.nn.silu), ("z sigmoid(z)", lambda z: z * jax.nn.sigmoid(z)),
                 ("z / (1 + exp(-z))", lambda z: z / (1.0 + jnp.exp(-z)))],
        "softplus": [("jax.nn.softplus", jax.nn.softplus), ("logaddexp(z, 0)", lambda z: jnp.logaddexp(z, 0.0)),
                     ("relu(z) + log1p(exp(-|z|))", lambda z: relu(z) + jnp.log1p(jnp.exp(-jnp.abs(z))))],
        "sigmoid": [("jax.nn.sigmoid", jax.nn.sigmoid), ("1 / (1 + exp(-z))", lambda z: 1.0 / (1.0 + jnp.exp(-z))),
                    ("(1 + tanh(z / 2)) / 2", lambda z: 0.5 * (1.0 + jnp.tanh(0.5 * z))),
                    ("exp(z) / (1 + exp(z))", lambda z: jnp.exp(z) / (1.0 + jnp.exp(z)))],
        "tanh": [("jnp.tanh", jnp.tanh), ("2 sigmoid(2z) - 1", lambda z: 2.0 * jax.nn.sigmoid(2.0 * z) - 1.0),
                 ("(e^z - e^-z) / (e^z + e^-z)", lambda z: (jnp.exp(z) - jnp.exp(-z)) / (jnp.exp(z) + jnp.exp(-z)))],
        "gelu": [("jax.nn.gelu", jax.nn.gelu),
                 ("0.5 z (1 + tanh(c (z + 0.044715 z^3)))",
                  lambda z: 0.5 * z * (1.0 + jnp.tanh(0.7978845608 * (z + 0.044715 * z ** 3)))),
                 ("jax.nn.gelu(approximate=False)", lambda z: jax.nn.gelu(z, approximate=False)),
                 ("0.5 z (1 + erf(z / sqrt 2))", lambda z: 0.5 * z * (1.0 + jax.scipy.special.erf(z / 1.4142135)))],
        "softmax": [("jax.nn.softmax", lambda z: jax.nn.softmax(z, -1)),
                    ("exp(z) / sum exp(z)", lambda z: jnp.exp(z) / jnp.sum(jnp.exp(z), -1, keepdims=True)),
                    ("exp(z - max) / sum", lambda z: (lambda e: e / jnp.sum(e, -1, keepdims=True))(
                        jnp.exp(z - jnp.max(z, -1, keepdims=True)))),
                    ("exp(z - logsumexp(z))", lambda z: jnp.exp(z - jax.nn.logsumexp(z, -1, keepdims=True)))],
        "glu": [("jax.nn.glu", lambda z: jax.nn.glu(z, -1)),
                ("a sigmoid(b), split", lambda z: (lambda a, b: a * jax.nn.sigmoid(b))(*jnp.split(z, 2, -1))),
                ("a / (1 + exp(-b)), sliced", lambda z: z[..., :z.shape[-1] // 2]
                 / (1.0 + jnp.exp(-z[..., z.shape[-1] // 2:]))),
                ("a sigmoid(b), "
                 "sliced", lambda z: z[..., :z.shape[-1] // 2] * jax.nn.sigmoid(z[..., z.shape[-1] // 2:]))],
        "rmsnorm": [("z rsqrt(mean z^2 + eps)", lambda z: z * jax.lax.rsqrt(jnp.mean(z * z, -1, keepdims=True) + 1e-6)),
                    ("z / sqrt(mean z^2 + eps)", lambda z: z / jnp.sqrt(jnp.mean(z ** 2, -1, keepdims=True) + 1e-6)),
                    ("z / norm(z) "
                     "sqrt(n)", lambda z: z / jnp.linalg.norm(z, axis=-1, keepdims=True) * z.shape[-1] ** 0.5),
                    ("z / rms(z), rms by "
                     "sum", lambda z: z / jnp.sqrt(jnp.sum(z * z, -1, keepdims=True) / z.shape[-1] + 1e-6))],
        "layernorm": [("(z - mean) rsqrt(var + eps)", lambda z: (z - jnp.mean(z, -1, keepdims=True))
                       * jax.lax.rsqrt(jnp.var(z, -1, keepdims=True) + 1e-6)),
                      ("(z - mean) / sqrt(mean (z - mean)^2 + eps)",
                       lambda z: (z - jnp.mean(z, -1, keepdims=True))
                       / jnp.sqrt(jnp.mean((z - jnp.mean(z, -1, keepdims=True)) ** 2, -1, keepdims=True) + 1e-6)),
                      ("(z - mean) rsqrt(mean z^2 - mean^2 + eps)",
                       lambda z: (z - jnp.mean(z, -1, keepdims=True)) * jax.lax.rsqrt(
                           jnp.mean(z * z, -1, keepdims=True) - jnp.mean(z, -1, keepdims=True) ** 2 + 1e-6))],
        "identity": [("z", lambda z: z), ("max(z, -1e9)", lambda z: jnp.maximum(z, -1e9)),
                     ("min(z, 1e9)", lambda z: jnp.minimum(z, 1e9)), ("clip(z, -1e9, "
                                                                      "1e9)", lambda z: jnp.clip(z, -1e9, 1e9)),
                     ("where(z == -1e9, 0, z)", lambda z: w(z == -1e9, 0.0, z)),
                     ("where(z > -1e9, z, 0)", lambda z: w(z > -1e9, z, 0.0)),
                     ("max(z, -1e9 ones)", lambda z: jnp.maximum(z, -1e9 * jnp.ones_like(z))),
                     ("0 - (0 - z)", lambda z: 0.0 - (0.0 - z)), ("z - 0", lambda z: z - 0.0)],
        # a loss of the logits and the labels, read in a classifier (LOSSES)
        "xent": [("optax's cross-entropy", lambda l, y: optax.softmax_cross_entropy_with_integer_labels(l, y).mean()),
                 ("-log_softmax(l)[y]",
                  lambda l, y: -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(l), y[:, None], 1))),
                 ("logsumexp(l) - l[y]", lambda l, y: jnp.mean(jax.nn.logsumexp(l, -1)
                                                              - jnp.take_along_axis(l, y[:, None], 1)[:, 0])),
                 ("-sum one_hot(y) log_softmax(l)", lambda l, y: -jnp.mean(jnp.sum(
                     jax.nn.one_hot(y, l.shape[-1]) * jax.nn.log_softmax(l), -1))),
                 ("-log(softmax(l)[y])", lambda l, y: -jnp.mean(jnp.log(
                     jnp.take_along_axis(jax.nn.softmax(l), y[:, None], 1))))],
    }


LOSSES = ("xent",)   # families of losses f(logits, labels), read in a classifier of 4 classes
HALVES = ("glu",)    # families whose output is half as wide as their input


SETTINGS = [(opt, batch) for opt in ("sgd", "adam") for batch in (8, None)]


def reading(fam, k, opt, batch):
    """(worst deficit, number of requirements short, output exponent), or the refusal, of form k of a family."""
    import jax
    import jax.numpy as jnp
    from autop.cases.mlp import opt_hp, train
    from autop.program import Program, site_requirements
    from autop.rule_tests import _g
    from autop.search import Item, value
    f = families()[fam][k][1]

    classes = fam in LOSSES

    def program_at(sizes):
        n, rng = sizes["width"], np.random.default_rng(0)
        m = n // 2 if fam in HALVES else n
        params = {"W0": _g(rng, n, 4), "wout": _g(rng, *((4, m) if classes else (m,)), scale=1.0 / m)}
        hp = opt_hp(params, opt)
        hp["lr"]["W0"] = np.float32(1e-2 * (n if opt == "sgd" else 1))
        hp["lr"]["wout"] = np.float32(1e-2 / n)
        if opt == "adam":
            hp["eps"]["W0"] = np.float32(1e-8 / n)        # below the hidden gradient's n^-1
        b = batch or n
        data = {"x": _g(rng, b, 4), "y": rng.integers(0, 4, b).astype(np.int32) if classes else _g(rng, b)}

        def fn(p, d, h):
            def loss(q):
                if classes:
                    return f(jax.nn.relu(d["x"] @ q["W0"].T) @ q["wout"].T, d["y"])
                return jnp.mean((f(d["x"] @ q["W0"].T) @ q["wout"] - d["y"]) ** 2)
            return loss(train(loss, p, opt, h))
        return fn, (params, data, hp)
    try:
        an = Program(program_at, {"width": N0}, "width")
        exps = {"W0": 0.0, "wout": -1.0}
        th = {h: exps[h[5:]] - an.written[h] if h.startswith("init:") else 0.0 for h in an.hypers}
        it, outs = an.interpret_at(th)
        vals = [value(Item(1.0, req.pieces, req.label), th) for req in site_requirements(it, th)]
    except NotImplementedError as err:
        return f"refused: {str(err)[:80]}"
    short = [v for v in vals if v < -1e-4]
    return round(min(vals, default=0.0), 3), len(short), round(float(outs[0].top()), 3)


def check(item):
    fam, k, opt, batch = item
    return item, reading(fam, k, opt, batch)


def main(argv):
    procs = int(argv[argv.index("--procs") + 1]) if "--procs" in argv else 1
    show = "--show" in argv
    fams = families()
    names = [a for a in argv if a in fams] or list(fams)
    items = [(fam, k, opt, batch) for fam in names for opt, batch in SETTINGS for k in range(len(fams[fam]))]
    if procs > 1:
        with cf.ProcessPoolExecutor(procs, mp_context=multiprocessing.get_context("spawn")) as ex:
            got = dict(ex.map(check, items))
    else:
        got = dict(map(check, items))
    # a form differs where its worst deficit or output exponent does, or where one of the two is refused, and only
    # its count of short requirements may differ where its backward pass has other instructions (jax.nn.relu's
    # custom derivative against max's)
    key = lambda r: r if isinstance(r, str) else (r[0], r[2])
    counts = {"DIFFERS": 0, "count": 0}
    for fam in names:
        for opt, batch in SETTINGS:
            ref = got[(fam, 0, opt, batch)]
            where = f"{fam:9s} {opt:4s} {'batch n' if batch is None else 'batch 8'}"
            for k, (form, _) in enumerate(fams[fam]):
                r = got[(fam, k, opt, batch)]
                tag = "first" if k == 0 else "same" if r == ref or (isinstance(r, str) and isinstance(ref, str)) else \
                    "count" if key(r) == key(ref) else "DIFFERS"
                counts[tag] = counts.get(tag, 0) + 1
                if tag == "DIFFERS" or show:
                    fmt = lambda x: x if isinstance(x, str) else f"worst {x[0]:+.3f}, {x[1]} short, out {x[2]:+.3f}"
                    print(f"{where}  {tag:7s}  {form:38s} {fmt(r)}" + (f"   (first: {fmt(ref)})" if k else ""))
    print(f"{len(items)} readings: {counts['DIFFERS']} forms read otherwise than their family's first form, "
          f"{counts['count']} only with another count of short requirements")
    return 1 if counts["DIFFERS"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
