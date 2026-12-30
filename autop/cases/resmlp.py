"""Pre-LN residual MLP with a scan over stacked layers (depth scaling)."""
import jax
import jax.numpy as jnp
import numpy as np

from .mlp import eps_like_gradients, opt_hp, train


def ln(h):
    return h / jnp.sqrt(jnp.mean(h ** 2, -1, keepdims=True) + 1e-6)


def make(gauge="absorbed", opt="adam", d_in=8, B=4, shared=False, loops=1, single=False):
    """gauge='absorbed': no branch multiplier (W2's init/LR carry the depth scaling).
    gauge='mult': hp['mult'] multiplies every residual branch.
    shared=True: one block's weights reused at every layer (weight tying), applied
    `loops` times over the stack (a looped transformer analogue).
    single=True: one matrix per block, h + m W2 relu(ln(h)) (TP6's setting: no hidden layer
    inside a block)."""

    def program_at(sizes):
        n, L = sizes["width"], sizes["depth"]
        rng = np.random.default_rng(0)
        nl = 1 if shared else L
        params = {"Win": rng.standard_normal((n, d_in)).astype(np.float32),
                  **({} if single else {"W1": rng.standard_normal((nl, n, n)).astype(np.float32)}),
                  "W2": rng.standard_normal((nl, n, n)).astype(np.float32),
                  "wout": rng.standard_normal((n,)).astype(np.float32)}
        drng = np.random.default_rng(1)
        data = {"x": drng.standard_normal((B, d_in)).astype(np.float32),
                "y": drng.standard_normal((B,)).astype(np.float32)}
        hp = opt_hp(params, opt)
        if gauge == "mult":
            hp["mult"] = np.float32(1.0)

        def fn(params, data, hp):
            m = hp["mult"] if gauge == "mult" else 1.0

            def block(h, w):
                if single:
                    return h + m * (jax.nn.relu(ln(h)) @ w.T), None
                u = ln(h) @ w[0].T
                return h + m * (jax.nn.relu(u) @ w[1].T), None

            def loss(p):
                h = data["x"] @ p["Win"].T
                if single:
                    h, _ = jax.lax.scan(block, h, p["W2"])
                elif shared:
                    w = (p["W1"][0], p["W2"][0])
                    def body(h, _):
                        return block(h, w)[0], None
                    h, _ = jax.lax.scan(body, h, None, length=L * loops)
                else:
                    h, _ = jax.lax.scan(block, h, (p["W1"], p["W2"]))
                return jnp.mean((ln(h) @ p["wout"] - data["y"]) ** 2)

            return loss(train(loss, params, opt, hp))

        return fn, (params, data, hp)

    return program_at


def llrd(d_in=8, B=4):
    """Layer-wise learning-rate decay: the residual MLP with a branch multiplier under Adam, block l's
    learning rate times exp(-r (L - 1 - l))."""
    def program_at(sizes):
        n, L = sizes["width"], sizes["depth"]
        rng = np.random.default_rng(0)
        params = {"Win": rng.standard_normal((n, d_in)).astype(np.float32),
                  "W1": rng.standard_normal((L, n, n)).astype(np.float32),
                  "W2": rng.standard_normal((L, n, n)).astype(np.float32),
                  "wout": rng.standard_normal((n,)).astype(np.float32)}
        drng = np.random.default_rng(1)
        data = {"x": drng.standard_normal((B, d_in)).astype(np.float32),
                "y": drng.standard_normal((B,)).astype(np.float32)}
        hp = {"lr": {k: np.float32(1e-2) for k in params}, "eps": {k: np.float32(1e-8) for k in params},
              "mult": np.float32(1.0), "r": np.float32(0.2)}

        def fn(params, data, hp):
            def block(h, w):
                return h + hp["mult"] * (jax.nn.relu(ln(h) @ w[0].T) @ w[1].T), None

            def loss(p):
                h = data["x"] @ p["Win"].T
                h, _ = jax.lax.scan(block, h, (p["W1"], p["W2"]))
                return jnp.mean((ln(h) @ p["wout"] - data["y"]) ** 2)
            decay = jnp.exp(-hp["r"] * (L - 1 - jnp.arange(L).astype(jnp.float32)))

            def step(carry, t):
                p, m, v = carry
                g = jax.grad(loss)(p)
                nm = {k: 0.9 * m[k] + 0.1 * g[k] for k in p}
                nv = {k: 0.99 * v[k] + 0.01 * g[k] ** 2 for k in p}
                newp = {k: p[k] - hp["lr"][k] * (decay[:, None, None] if k in ("W1", "W2") else 1.0)
                        * nm[k] / (jnp.sqrt(nv[k]) + hp["eps"][k]) for k in p}
                return (newp, nm, nv), None
            z = {k: jnp.zeros_like(w) for k, w in params.items()}
            (p, _, _), _ = jax.lax.scan(step, (params, z, dict(z)), jnp.arange(4))
            return loss(p)

        return fn, (params, data, hp)

    return program_at


def layerscale(d_in=8, B=4):
    """LayerScale (Touvron et al. 2021): h + g_l * relu(ln(h) W1^T) W2^T, g_l a learned gain per block and
    channel, under Adam."""
    def program_at(sizes):
        n, L = sizes["width"], sizes["depth"]
        rng = np.random.default_rng(0)
        params = {"Win": rng.standard_normal((n, d_in)).astype(np.float32),
                  "W1": rng.standard_normal((L, n, n)).astype(np.float32),
                  "W2": rng.standard_normal((L, n, n)).astype(np.float32),
                  "g": np.full((L, n), 0.1, np.float32),
                  "wout": rng.standard_normal((n,)).astype(np.float32)}
        drng = np.random.default_rng(1)
        data = {"x": drng.standard_normal((B, d_in)).astype(np.float32),
                "y": drng.standard_normal((B,)).astype(np.float32)}
        hp = opt_hp(params, "adam")

        def fn(params, data, hp):
            def block(h, w):
                W1, W2, g = w
                return h + g * (jax.nn.relu(ln(h) @ W1.T) @ W2.T), None

            def loss(p):
                h = data["x"] @ p["Win"].T
                h, _ = jax.lax.scan(block, h, (p["W1"], p["W2"], p["g"]))
                return jnp.mean((ln(h) @ p["wout"] - data["y"]) ** 2)
            return loss(train(loss, params, "adam", hp))

        return fn, (params, data, hp)

    return program_at


# LayerScale: CompleteP with the learned gain in the multiplier's place, its initialization and learning rate
# L^-1, its epsilon L^0 (its gradient of order one)
EXPECTED_LAYERSCALE = {"init:Win": 0.0, "init:W1": 0.0, "init:W2": 0.0, "init:g": -1.0, "init:wout": 0.0,
                       "hp:lr/Win": 0.0, "hp:lr/W1": 0.0, "hp:lr/W2": 0.0, "hp:lr/g": -1.0, "hp:lr/wout": 0.0,
                       "hp:eps/Win": 0.0, "hp:eps/W1": -1.0, "hp:eps/W2": -1.0, "hp:eps/g": 0.0, "hp:eps/wout": 0.0}


def expected_depth(gauge, opt, single=False):
    """Exponents in L: CompleteP (alpha = 1) for blocks with a hidden layer, Depth-muP (alpha = 1/2) for one matrix
    per block (TP6), the one branch exponent that meets every requirement in each (FORMULATION.md, Each known rule is
    one comparison)."""
    return expected_depth_at(gauge, opt, 0.5 if single else 1.0, single)


def expected_depth_at(gauge, opt, a, single=False):
    """Exponents in L for the branch multiplier L^-a (CompleteP a = 1, Depth-muP a = 1/2). The
    absorbed gauge puts the multiplier into W2."""
    adam = opt in ("adam", "signsgd")
    e = {"init:Win": 0.0, "init:W1": 0.0, "init:wout": 0.0, "hp:lr/Win": 0.0, "hp:lr/wout": 0.0}
    # LR of a hidden matrix in the multiplier gauge: Adam L^(alpha-1), SGD L^(2 alpha - 1)
    lr_hidden = (a - 1.0) if adam else (2 * a - 1.0)
    if gauge == "mult":
        e.update({"hp:mult": -a, "init:W2": 0.0, "hp:lr/W1": lr_hidden, "hp:lr/W2": lr_hidden})
    else:
        # W2_eff = m W2: init x m, Adam LR x m, SGD LR x m^2
        e.update({"init:W2": -a, "hp:lr/W1": lr_hidden,
                  "hp:lr/W2": lr_hidden - a * (1.0 if adam else 2.0)})
    if opt == "adam":
        e.update(eps_like_gradients(e, expected_depth_at(gauge, "sgd", a)))
    if single:
        e = {k: v for k, v in e.items() if not k.endswith("W1")}
    return e
