"""AutoP on a 3-layer MLP trained with Adam, the whole training program written out in plain JAX: how should
each initialization scale, learning rate and epsilon scale with the width? (Expected: muP, with Adam's epsilon
at the scale of the gradient's entries.) About a second on a laptop CPU.

    python -m autop.examples.mlp_width
"""
import jax
import jax.numpy as jnp
import numpy as np

from autop import autop


def program_at(sizes):
    """The training program at one width: its initial parameters, data and hyperparameters, and fn, which
    trains from them and returns the trained loss. Nothing in it is specific to AutoP."""
    n, seed = sizes["width"], np.random.default_rng      # each leaf from a seed of its own (docs/GUIDE.md, Writing the program)
    params = {"W0": seed(0).standard_normal((n, 8)),      # input layer
              "W1": seed(1).standard_normal((n, n)),      # hidden layer
              "w": seed(2).standard_normal(n)}            # readout
    data = {"x": seed(3).standard_normal((4, 8)), "y": seed(4).standard_normal(4)}
    params, data = jax.tree_util.tree_map(np.float32, (params, data))
    hp = {"lr": {k: np.float32(1e-2) for k in params}, "eps": {k: np.float32(1e-8) for k in params}}

    def fn(params, data, hp):
        def loss(p):
            h = jax.nn.relu(data["x"] @ p["W0"].T)
            h = jax.nn.relu(h @ p["W1"].T)
            return jnp.mean((h @ p["w"] - data["y"]) ** 2)

        def adam(state, t):
            p, m, v = state
            g = jax.grad(loss)(p)
            m = {k: 0.9 * m[k] + 0.1 * g[k] for k in p}
            v = {k: 0.999 * v[k] + 0.001 * g[k] ** 2 for k in p}
            p = {k: p[k] - hp["lr"][k] * m[k] / (jnp.sqrt(v[k]) + hp["eps"][k]) for k in p}
            return (p, m, v), None

        zeros = {k: jnp.zeros_like(x) for k, x in params.items()}
        (trained, _, _), _ = jax.lax.scan(adam, (params, zeros, zeros), jnp.arange(4))
        return loss(trained)

    return fn, (params, data, hp)


if __name__ == "__main__":
    res = autop(program_at, base={"width": 64}, symbol="width")
    print(res)                  # each exponent of the width, with its range where it is not unique
    print("exact symmetries (fixed by the gauge):", res.symmetries or "none")
