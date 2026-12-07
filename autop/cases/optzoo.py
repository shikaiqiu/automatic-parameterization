"""Optimizers whose width scaling is known by hand, written out in plain JAX for the suite and the
fuzzers (scripts/fuzz_optim.py, fuzz_optim_depth.py): Adam, AdamW, SGD, SGD with a coupled decay and
Muon through mlp.opt_update, and Lion, Nesterov SGD, RMSprop, Adagrad, Adafactor, schedule-free AdamW,
Adam-atan2, SGD with per-entry gradient clipping, Adam with update clipping, Adam with a variance
floor and cautious Adam. zoo_train runs T steps of one on a loss; make(kind) is a 3-layer ReLU MLP for the suite."""
import jax
import jax.numpy as jnp
import numpy as np

from . import mlp

OPTS = ("adam", "adamw", "sgd", "sgd-l2", "muon", "lion", "nesterov", "rmsprop", "adagrad", "adafactor",
        "schedulefree", "atan2", "clip_elem", "uclip", "floor", "cautious", "cautious_where")
ADAM_LIKE = ("adam", "adamw", "lion", "rmsprop", "adagrad", "adafactor", "schedulefree", "atan2", "uclip", "floor",
             "cautious", "cautious_where")
MLP_OPTS = ("adam", "adamw", "sgd", "sgd-l2", "muon")
D_IN, BATCH, T = 8, 4, 4


def zoo_hp(params, opt):
    """The optimizer's hyperparameters, per parameter."""
    if opt in MLP_OPTS:
        return mlp.opt_hp(params, opt)
    hp = {"lr": {k: np.float32(1e-2) for k in params}}
    if opt in ("rmsprop", "adagrad", "schedulefree", "uclip", "floor", "cautious", "cautious_where"):
        hp["eps"] = {k: np.float32(1e-8) for k in params}
    if opt in ("clip_elem", "uclip"):
        hp["c"] = {k: np.float32(0.1) for k in params}
    if opt == "schedulefree":
        hp["beta"] = np.float32(0.9)
    return hp


def zoo_train(loss, params, opt, hp, steps=T):
    """The parameters after `steps` steps of `opt` on `loss`, as a scan."""
    def step(carry, t):
        p, st = carry
        tf = (t + 1).astype(jnp.float32)
        if opt in MLP_OPTS:
            gr = jax.grad(loss)(p)
            p2, s2 = mlp.opt_update(opt, p, gr, st["ms"], hp, t)
            return (p2, {**st, "ms": {k: s2.get(k, st["ms"][k]) for k in st["ms"]}}), None
        if opt == "schedulefree":
            z = st["z"]
            y = {k: (1 - hp["beta"]) * z[k] + hp["beta"] * p[k] for k in p}
            gr = jax.grad(loss)(y)
            v = {k: 0.95 * st["v"][k] + 0.05 * gr[k] ** 2 for k in p}
            z2 = {k: z[k] - hp["lr"][k] * gr[k] / (jnp.sqrt(v[k] / (1 - 0.95 ** tf)) + hp["eps"][k]) for k in p}
            c = 1.0 / (tf + 1.0)
            return ({k: (1 - c) * p[k] + c * z2[k] for k in p}, {**st, "z": z2, "v": v}), None
        gr = jax.grad(loss)(p)
        new, nst = {}, {kk: dict(vv) for kk, vv in st.items() if isinstance(vv, dict)}
        for k in p:
            gk = gr[k]
            m = 0.9 * st["m"][k] + 0.1 * gk
            v = 0.95 * st["v"][k] + 0.05 * gk ** 2
            mh, vh = m / (1 - 0.9 ** tf), v / (1 - 0.95 ** tf)
            if opt == "lion":
                u = jnp.sign(0.9 * st["m"][k] + 0.1 * gk)
                m = 0.99 * st["m"][k] + 0.01 * gk
            elif opt == "nesterov":
                m = 0.9 * st["m"][k] + gk
                u = gk + 0.9 * m
            elif opt == "rmsprop":
                v = 0.99 * st["v"][k] + 0.01 * gk ** 2
                u = gk / (jnp.sqrt(v) + hp["eps"][k])
            elif opt == "adagrad":
                v = st["v"][k] + gk ** 2
                u = gk / (jnp.sqrt(v) + hp["eps"][k])
            elif opt == "adafactor":
                g2 = gk ** 2 + 1e-30
                if gk.ndim == 2:
                    r = 0.95 * st["r"][k] + 0.05 * jnp.mean(g2, 1)
                    cc = 0.95 * st["c"][k] + 0.05 * jnp.mean(g2, 0)
                    nst["r"][k], nst["c"][k] = r, cc
                    vf = (r[:, None] * cc[None, :]) / jnp.mean(r)
                else:
                    vf = 0.95 * st["v"][k] + 0.05 * g2
                v = vf if gk.ndim != 2 else st["v"][k]
                u = gk / jnp.sqrt(vf / (1 - 0.95 ** tf))
            elif opt == "atan2":
                u = jnp.arctan2(mh, jnp.sqrt(vh))
            elif opt == "clip_elem":
                u = jnp.clip(gk, -hp["c"][k], hp["c"][k])
            elif opt == "uclip":
                u = jnp.clip(mh / (jnp.sqrt(vh) + hp["eps"][k]), -hp["c"][k], hp["c"][k])
            elif opt == "floor":
                u = mh / jnp.sqrt(jnp.maximum(vh, hp["eps"][k] ** 2))
            elif opt == "cautious":
                # Adam's update kept where it agrees in sign with the gradient, rescaled by the share kept
                u = mh / (jnp.sqrt(vh) + hp["eps"][k])
                mask = (u * gk > 0).astype(u.dtype)
                u = u * mask * (mask.size / (jnp.sum(mask) + 1))
            elif opt == "cautious_where":
                u = mh / (jnp.sqrt(vh) + hp["eps"][k])
            nst["m"][k], nst["v"][k] = m, v
            new[k] = p[k] - hp["lr"][k] * u
            if opt == "cautious_where":
                # the parameter kept where Adam's update disagrees in sign with the gradient, a select of the new value
                # and the old
                new[k] = jnp.where(u * gk > 0, new[k], p[k])
        return (new, nst), None

    z = {k: jnp.zeros_like(v) for k, v in params.items()}
    if opt in MLP_OPTS:
        st = {"ms": {k: (jnp.zeros_like(v), jnp.zeros_like(v)) for k, v in params.items()}}
    elif opt == "schedulefree":
        st = {"z": dict(params), "v": dict(z)}
    else:
        st = {"m": dict(z), "v": dict(z)}
        if opt == "adafactor":
            st.update({"r": {k: jnp.zeros(v.shape[0]) for k, v in params.items() if v.ndim == 2},
                       "c": {k: jnp.zeros(v.shape[1]) for k, v in params.items() if v.ndim == 2}})
    (p, _), _ = jax.lax.scan(jax.jit(step), (params, st), jnp.arange(steps))
    return p


def make(kind):
    """A 3-layer ReLU MLP under one optimizer of the zoo; 'batchnorm': Adam with a batch normalization
    of the hidden layer."""
    opt = "adam" if kind == "batchnorm" else kind

    def program_at(sizes):
        n = sizes["width"]
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"W0": g(n, D_IN), "W1": g(n, n), "wout": g(n)}
        drng = np.random.default_rng(1)
        data = {"x": drng.standard_normal((BATCH, D_IN)).astype(np.float32),
                "y": drng.standard_normal((BATCH,)).astype(np.float32)}
        hp = zoo_hp(params, opt)

        def fn(params, data, hp):
            def loss(p):
                h = jax.nn.relu(data["x"] @ p["W0"].T)
                z = h @ p["W1"].T
                if kind == "batchnorm":
                    z = (z - jnp.mean(z, 0, keepdims=True)) / jnp.sqrt(jnp.var(z, 0, keepdims=True) + 1e-5)
                return jnp.mean((jax.nn.relu(z) @ p["wout"] - data["y"]) ** 2)
            return loss(zoo_train(loss, params, opt, hp))
        return fn, (params, data, hp)
    return program_at


def expected(kind, depth=3):
    """muP for the optimizer's class, and each added hyperparameter at its hand answer."""
    if kind == "clip_elem":
        return {**mlp.expected(depth, "sgd"), "hp:c/W0": -1.0, "hp:c/W1": -1.0, "hp:c/wout": 0.0}
    e = mlp.expected(depth, "adam")
    if kind == "adafactor":
        e = {k: v for k, v in e.items() if not k.startswith("hp:eps/")}
    if kind == "schedulefree":
        e["hp:beta"] = 0.0
    return e

def global_eps():
    """Adam with one epsilon shared by every layer (the common default), per-layer learning rates."""
    def program_at(sizes):
        n = sizes["width"]
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"W0": g(n, 8), "W1": g(n, n), "wout": g(n)}
        drng = np.random.default_rng(1)
        data = {"x": drng.standard_normal((4, 8)).astype(np.float32),
                "y": drng.standard_normal((4,)).astype(np.float32)}
        hp = {"lr": {k: np.float32(1e-2) for k in params}, "eps": np.float32(1e-8)}

        def fn(params, data, hp):
            def loss(p):
                h = jax.nn.relu(data["x"] @ p["W0"].T)
                h = jax.nn.relu(h @ p["W1"].T)
                return jnp.mean((h @ p["wout"] - data["y"]) ** 2)

            def step(carry, t):
                p, m, v = carry
                gr = jax.grad(loss)(p)
                nm = {k: 0.9 * m[k] + 0.1 * gr[k] for k in p}
                nv = {k: 0.99 * v[k] + 0.01 * gr[k] ** 2 for k in p}
                return ({k: p[k] - hp["lr"][k] * nm[k] / (jnp.sqrt(nv[k]) + hp["eps"]) for k in p}, nm, nv), None
            z = {k: jnp.zeros_like(w) for k, w in params.items()}
            (p, _, _), _ = jax.lax.scan(step, (params, z, dict(z)), jnp.arange(4))
            return loss(p)

        return fn, (params, data, hp)

    return program_at


# one epsilon for every layer: muP moved along the ReLU network's two rescaling symmetries (t1 = -1/3 between
# the input and hidden layers, t2 = -2/3 between the hidden layer and the readout) to the point where every
# layer's gradient has the same scale n^-2/3, so the shared epsilon meets every division
EXPECTED_GLOBAL_EPS = {"init:W0": -1 / 3, "init:W1": -5 / 6, "init:wout": -1 / 3,
                       "hp:lr/W0": -1 / 3, "hp:lr/W1": -4 / 3, "hp:lr/wout": -1 / 3, "hp:eps": -2 / 3}


def _mlp3(n, V=None):
    rng = np.random.default_rng(0)
    g = lambda *s: rng.standard_normal(s).astype(np.float32)
    params = {"W0": g(n, 8), "W1": g(n, n), "wout": g(V, n) if V else g(n)}
    drng = np.random.default_rng(1)
    data = {"x": drng.standard_normal((4, 8)).astype(np.float32),
            "y": drng.integers(0, V, (4,)).astype(np.int32) if V else drng.standard_normal((4,)).astype(np.float32)}
    return params, data


def _adam_steps(loss, params, hp, transform=lambda k, g: g, steps=4):
    def step(carry, t):
        p, m, v = carry
        gr = jax.grad(loss)(p)
        gr = {k: transform(k, x) for k, x in gr.items()}
        tf = (t + 1).astype(jnp.float32)
        nm = {k: 0.9 * m[k] + 0.1 * gr[k] for k in p}
        nv = {k: 0.95 * v[k] + 0.05 * gr[k] ** 2 for k in p}
        return ({k: p[k] - hp["lr"][k] * (nm[k] / (1 - 0.9 ** tf)) / (jnp.sqrt(nv[k] / (1 - 0.95 ** tf)) + hp["eps"][k])
                 for k in p}, nm, nv), None
    z = {k: jnp.zeros_like(w) for k, w in params.items()}
    (p, _, _), _ = jax.lax.scan(step, (params, z, dict(z)), jnp.arange(steps))
    return p


def centralized():
    """Adam on gradients centralized over each matrix's fan-in (gradient centralization, Yong et al. 2020)."""
    def program_at(sizes):
        params, data = _mlp3(sizes["width"])
        hp = {"lr": {k: np.float32(1e-2) for k in params}, "eps": {k: np.float32(1e-8) for k in params}}

        def fn(params, data, hp):
            def loss(p):
                h = jax.nn.relu(data["x"] @ p["W0"].T)
                h = jax.nn.relu(h @ p["W1"].T)
                return jnp.mean((h @ p["wout"] - data["y"]) ** 2)
            cen = lambda k, g: g - jnp.mean(g, axis=1, keepdims=True) if g.ndim == 2 else g
            return loss(_adam_steps(loss, params, hp, cen))
        return fn, (params, data, hp)
    return program_at


def softcap(V=8):
    """Adam on a classifier whose logits are soft-capped, c tanh(z / c) (Gemma 2)."""
    def program_at(sizes):
        params, data = _mlp3(sizes["width"], V)
        hp = {"lr": {k: np.float32(1e-2) for k in params}, "eps": {k: np.float32(1e-8) for k in params},
              "cap": np.float32(30.0)}

        def fn(params, data, hp):
            def loss(p):
                h = jax.nn.relu(data["x"] @ p["W0"].T)
                h = jax.nn.relu(h @ p["W1"].T)
                z = h @ p["wout"].T
                z = hp["cap"] * jnp.tanh(z / hp["cap"])
                return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(z), data["y"][:, None], 1))
            return loss(_adam_steps(loss, params, hp))
        return fn, (params, data, hp)
    return program_at


def eps_mult():
    """Adam whose epsilon is a literal 1e-8 times a hyperparameter, as the paper's picodo programs write it: the
    literal is a safeguard, the product is not, and the epsilon is pinned at each layer's gradient."""
    def program_at(sizes):
        params, data = _mlp3(sizes["width"])
        hp = {"lr": {k: np.float32(1e-2) for k in params}, "eps": {k: np.float32(1.0) for k in params}}

        def fn(params, data, hp):
            def loss(p):
                h = jax.nn.relu(data["x"] @ p["W0"].T)
                h = jax.nn.relu(h @ p["W1"].T)
                return jnp.mean((h @ p["wout"] - data["y"]) ** 2)
            return loss(_adam_steps(loss, params, {"lr": hp["lr"], "eps": {k: 1e-8 * v for k, v in hp["eps"].items()}}))
        return fn, (params, data, hp)
    return program_at
