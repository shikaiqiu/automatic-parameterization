"""AutoP on sharpness-aware minimization (SAM): a 3-layer MLP trained with Adam, where each step takes
the gradient at the parameters moved by rho_k g_k / |g_k| along their own gradient. How should each
layer's radius rho_k scale with the width? (Expected: muP, and each radius sqrt(fan_out / fan_in), so
that every layer's perturbation is at the scale of its weights, the condition of muP^2.)

    python -m autop.examples.sam
"""
import jax
import jax.numpy as jnp
import numpy as np

from autop import autop
from autop.cases.mlp import opt_hp, opt_update


def program_at(sizes):
    """The training program at one width, written out in plain JAX: SAM's perturbation, then Adam."""
    n, d_in, batch, steps = sizes["width"], 8, 4, 4
    draw = lambda i, *shape: np.random.default_rng([0, i]).standard_normal(shape).astype(np.float32)  # a seed per leaf
    params = {"W0": draw(0, n, d_in), "W1": draw(1, n, n), "wout": draw(2, n)}
    data_rng = np.random.default_rng(1)
    data = {"x": data_rng.standard_normal((batch, d_in)).astype(np.float32),
            "y": data_rng.standard_normal((batch,)).astype(np.float32)}
    hp = {**opt_hp(params, "adam"), "rho": {k: np.float32(0.05) for k in params}}

    def fn(params, data, hp):
        def loss(p):
            h = jax.nn.relu(data["x"] @ p["W0"].T)
            h = jax.nn.relu(h @ p["W1"].T)
            return jnp.mean((h @ p["wout"] - data["y"]) ** 2)

        def step(carry, t):
            p, state = carry
            g = jax.grad(loss)(p)
            moved = {k: p[k] + hp["rho"][k] * g[k] / jnp.sqrt(jnp.sum(g[k] ** 2)) for k in p}
            p2, s2 = opt_update("adam", p, jax.grad(loss)(moved), state, hp, t)
            return (p2, {k: s2.get(k, state[k]) for k in state}), None

        state = {k: (jnp.zeros_like(v), jnp.zeros_like(v)) for k, v in params.items()}
        (p, _), _ = jax.lax.scan(jax.jit(step), (params, state), jnp.arange(steps))
        return loss(p)

    return fn, (params, data, hp)


if __name__ == "__main__":
    res = autop(program_at, base={"width": 16}, symbol="width")
    print(res)                  # the table of each exponent of the width, with its range where it is not unique
