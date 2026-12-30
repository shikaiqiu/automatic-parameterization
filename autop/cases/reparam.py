"""Parameters computed from parameters alone: weight normalization (Salimans & Kingma 2016) and LAMB's
trust ratio (You et al. 2020), each on a 3-layer ReLU MLP over the width under Adam. The hand answers
treat the weight the network uses as the parameter (FORMULATION, item 3), and both were measured to
transfer from width 64 or 128 upward."""
import jax
import jax.numpy as jnp
import numpy as np

from . import mlp


def _data(d=8):
    drng = np.random.default_rng(1)
    return {"x": drng.standard_normal((4, d)).astype(np.float32), "y": drng.standard_normal((4,)).astype(np.float32)}


def renamed(program_at, names):
    """The same program with its hyperparameters called otherwise (names: {old prefix: new prefix}, lr -> eta): an
    answer may not depend on what a hyperparameter is called."""
    def rn(k):
        for a, b in names.items():
            if k == a or k.startswith(a + "/"):
                return b + k[len(a):]
        return k

    def pa(sizes):
        fn, (p, d, hp) = program_at(sizes)
        back = {rn(k): k for k in hp}
        return (lambda p, d, h: fn(p, d, {back[k]: v for k, v in h.items()})), (p, d, {rn(k): v for k, v in hp.items()})
    return pa


def renamed_expected(expected, names):
    """expected with its hyperparameters renamed as renamed() renames them."""
    out = {}
    for k, v in expected.items():
        for a, b in names.items():
            if k == f"hp:{a}" or k.startswith(f"hp:{a}/"):
                k = f"hp:{b}" + k[len(a) + 3:]
                break
        out[k] = v
    return out


def weightnorm(axis=1, opt="adam"):
    """W = g V / |V_i| for each matrix, g a gain per output row (axis 1: each row's norm; axis 0: each
    column's norm, as normalized-weight models do along the input), trained with opt."""
    def program_at(sizes):
        n, d = sizes["width"], 8
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"V0": g(n, d), "g0": np.ones(n, np.float32), "V1": g(n, n), "g1": np.ones(n, np.float32),
                  "wout": g(n)}
        hp = mlp.opt_hp(params, opt)

        def fn(params, data, hp):
            def wn(V, gg):
                return gg[:, None] * V / jnp.sqrt(jnp.sum(V * V, axis=axis, keepdims=True))

            def loss(p):
                h = jax.nn.relu(data["x"] @ wn(p["V0"], p["g0"]).T)
                h = jax.nn.relu(h @ wn(p["V1"], p["g1"]).T)
                return jnp.mean((h @ p["wout"] - data["y"]) ** 2)
            return loss(mlp.train(loss, params, opt, hp))
        return fn, (params, _data(d), hp)
    return program_at


def weightstd(opt="adam"):
    """Weight standardization (Qiao et al. 2019): each row of V centered and divided by its standard
    deviation, times a gain per row, trained with opt."""
    def program_at(sizes):
        n, d = sizes["width"], 8
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"V0": g(n, d), "g0": np.ones(n, np.float32), "V1": g(n, n), "g1": np.ones(n, np.float32),
                  "wout": g(n)}
        hp = mlp.opt_hp(params, opt)

        def fn(params, data, hp):
            def ws(V, gg):
                c = V - jnp.mean(V, axis=1, keepdims=True)
                return gg[:, None] * c / jnp.sqrt(jnp.mean(c * c, axis=1, keepdims=True))

            def loss(p):
                h = jax.nn.relu(data["x"] @ ws(p["V0"], p["g0"]).T)
                h = jax.nn.relu(h @ ws(p["V1"], p["g1"]).T)
                return jnp.mean((h @ p["wout"] - data["y"]) ** 2)
            return loss(mlp.train(loss, params, opt, hp))
        return fn, (params, _data(d), hp)
    return program_at


def spectralnorm(opt="adam", iters=2, jit=False):
    """Spectral normalization (Miyato et al. 2018): each matrix divided by its top singular value, which
    power iteration estimates from a fixed start (the iterates held constant under the gradient), times a
    learned scalar gain, trained with opt. jit: each layer's normalization a jitted function that closes over its
    start, which the trace then holds inside a call."""
    def program_at(sizes):
        n, d = sizes["width"], 8
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"V0": g(n, d), "g0": np.float32(1.0), "V1": g(n, n), "g1": np.float32(1.0), "wout": g(n)}
        hp = mlp.opt_hp(params, opt)
        # the power iteration's start, a random unit vector held by the layer (PyTorch's spectral_norm), which
        # never meets the data
        drng = np.random.default_rng(4)
        u0, u1 = ((u / np.linalg.norm(u)).astype(np.float32) for u in (drng.standard_normal(n) for _ in range(2)))

        def fn(params, data, hp):
            def sn(V, gg, u):
                for _ in range(iters):
                    v = V.T @ u
                    v = jax.lax.stop_gradient(v / jnp.sqrt(jnp.sum(v * v)))
                    u = V @ v
                    u = jax.lax.stop_gradient(u / jnp.sqrt(jnp.sum(u * u)))
                return gg * V / (u @ (V @ v))

            sn0, sn1 = (lambda V, gg: sn(V, gg, u0)), (lambda V, gg: sn(V, gg, u1))
            if jit:
                sn0, sn1 = jax.jit(sn0), jax.jit(sn1)

            def loss(p):
                h = jax.nn.relu(data["x"] @ sn0(p["V0"], p["g0"]).T)
                h = jax.nn.relu(h @ sn1(p["V1"], p["g1"]).T)
                return jnp.mean((h @ p["wout"] - data["y"]) ** 2)
            return loss(mlp.train(loss, params, opt, hp))
        return fn, (params, _data(d), hp)
    return program_at


def lamb():
    """Adam's update scaled per matrix by the trust ratio |W|_F / |u|_F."""
    def program_at(sizes):
        n = sizes["width"]
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"W0": g(n, 8), "W1": g(n, n), "wout": g(n)}
        hp = {"lr": {k: np.float32(1e-2) for k in params}, "eps": {k: np.float32(1e-8) for k in params}}

        def fn(params, data, hp):
            def loss(p):
                h = jax.nn.relu(data["x"] @ p["W0"].T)
                h = jax.nn.relu(h @ p["W1"].T)
                return jnp.mean((h @ p["wout"] - data["y"]) ** 2)

            def step(carry, t):
                p, m, v = carry
                tf = (t + 1).astype(jnp.float32)
                gr = jax.grad(loss)(p)
                new, nm, nv = {}, {}, {}
                for k in p:
                    nm[k] = 0.9 * m[k] + 0.1 * gr[k]
                    nv[k] = 0.95 * v[k] + 0.05 * gr[k] ** 2
                    u = (nm[k] / (1 - 0.9 ** tf)) / (jnp.sqrt(nv[k] / (1 - 0.95 ** tf)) + hp["eps"][k])
                    trust = jnp.sqrt(jnp.sum(p[k] * p[k])) / jnp.sqrt(jnp.sum(u * u))
                    new[k] = p[k] - hp["lr"][k] * trust * u
                return (new, nm, nv), None
            z = {k: jnp.zeros_like(x) for k, x in params.items()}
            (p, _, _), _ = jax.lax.scan(jax.jit(step), (params, z, dict(z)), jnp.arange(4))
            return loss(p)
        return fn, (params, _data(), hp)
    return program_at


def lars():
    """SGD with momentum, each layer's step scaled by the trust ratio |W|_F / |g|_F (You et al. 2017)."""
    def program_at(sizes):
        n = sizes["width"]
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"W0": g(n, 8), "W1": g(n, n), "wout": g(n)}
        hp = {"lr": {k: np.float32(1e-2) for k in params}}

        def fn(params, data, hp):
            def loss(p):
                h = jax.nn.relu(data["x"] @ p["W0"].T)
                h = jax.nn.relu(h @ p["W1"].T)
                return jnp.mean((h @ p["wout"] - data["y"]) ** 2)

            def step(carry, t):
                p, m = carry
                gr = jax.grad(loss)(p)
                new, nm = {}, {}
                for k in p:
                    trust = jnp.sqrt(jnp.sum(p[k] * p[k])) / jnp.sqrt(jnp.sum(gr[k] * gr[k]))
                    nm[k] = 0.9 * m[k] + trust * gr[k]
                    new[k] = p[k] - hp["lr"][k] * nm[k]
                return (new, nm), None
            z = {k: jnp.zeros_like(x) for k, x in params.items()}
            (p, _), _ = jax.lax.scan(jax.jit(step), (params, z), jnp.arange(4))
            return loss(p)
        return fn, (params, _data(), hp)
    return program_at


# weight normalization: V's scale is an exact symmetry no first use sees, so the initializations stay as
# written; the direction's learning rate is muP's for its effective weight (V1's change over its row norm
# n^1/2), and each epsilon sits at its gradient's scale
EXPECTED_WN = {"init:V0": 0.0, "init:V1": 0.0, "init:g0": 0.0, "init:g1": 0.0, "init:wout": -1.0,
               "hp:lr/V0": 0.0, "hp:lr/V1": -0.5, "hp:lr/g0": 0.0, "hp:lr/g1": 0.0, "hp:lr/wout": -1.0,
               "hp:eps/V0": -1.0, "hp:eps/V1": -1.5, "hp:eps/g0": -1.0, "hp:eps/g1": -1.0, "hp:eps/wout": 0.0}
# LAMB: muP's initializations, and the trust ratio is each weight's entry scale, so the learning rates
# are muP's Adam rates over it (n^0, n^-1/2, n^0)
EXPECTED_LAMB = {"init:W0": 0.0, "init:W1": -0.5, "init:wout": -1.0,
                 "hp:lr/W0": 0.0, "hp:lr/W1": -0.5, "hp:lr/wout": 0.0,
                 "hp:eps/W0": -1.0, "hp:eps/W1": -1.0, "hp:eps/wout": 0.0}
# column norms: W0's columns have n entries, so its gain starts at n^1/2 (the gauge) and learns at n^1/2, its
# epsilon n^-3/2; the rest as for rows
EXPECTED_WN_COL = {**EXPECTED_WN, "init:g0": 0.5, "hp:lr/g0": 0.5, "hp:eps/g0": -1.5}
# LARS: the same learning rates as LAMB, with no epsilon
EXPECTED_LARS = {"init:W0": 0.0, "init:W1": -0.5, "init:wout": -1.0,
                 "hp:lr/W0": 0.0, "hp:lr/W1": -0.5, "hp:lr/wout": 0.0}
# weight normalization under SGD: the step on W carries (g / |V_i|)^2, n^-1 for a hidden row, so V's learning
# rate is n^1 where a plain hidden matrix's is n^0, and the input layer's and the gains' n^1 as muP's input layer
EXPECTED_WN_SGD = {"init:V0": 0.0, "init:V1": 0.0, "init:g0": 0.0, "init:g1": 0.0, "init:wout": -1.0,
                   "hp:lr/V0": 1.0, "hp:lr/V1": 1.0, "hp:lr/g0": 1.0, "hp:lr/g1": 1.0, "hp:lr/wout": -1.0}
# weight standardization: weight normalization whose hidden gain carries the row norm n^1/2 of a standardized
# row, so that gain starts and learns at n^-1/2 and its epsilon is n^1/2 higher; the input layer's rows have a
# fixed number of entries, and V as for weight normalization
EXPECTED_WS = {**EXPECTED_WN, "init:g1": -0.5, "hp:lr/g1": -0.5, "hp:eps/g1": -0.5}
# spectral normalization: the spectral condition (Yang, Simon & Bernstein 2023), |W| ~ (fan_out/fan_in)^1/2, set by
# the gains at first use (the input layer's n^1/2, the hidden layer's n^0), and V's learning rates as for weight
# normalization's (its scale a symmetry the gauge does not see)
EXPECTED_SN = {"init:V0": 0.0, "init:V1": 0.0, "init:g0": 0.5, "init:g1": 0.0, "init:wout": -1.0,
               "hp:lr/V0": 0.0, "hp:lr/V1": -0.5, "hp:lr/g0": 0.5, "hp:lr/g1": 0.0, "hp:lr/wout": -1.0,
               "hp:eps/V0": -1.0, "hp:eps/V1": -1.5, "hp:eps/g0": -0.5, "hp:eps/g1": 0.0, "hp:eps/wout": 0.0}
