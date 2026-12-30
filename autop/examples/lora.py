"""AutoP on LoRA finetuning: a 3-layer MLP whose input and hidden layers are frozen, the hidden layer
adapted by alpha B A with a fixed rank (A at random, B at zero), and the readout trained, all with
Adam. How should the adapter's learning rates scale with the width? (Expected: LoRA+, Hayou et al.
2024: A's learning rate ~ 1/n, as a hidden layer's, and B's ~ 1, a factor n apart.)

    python -m autop.examples.lora
"""
import jax
import jax.numpy as jnp
import numpy as np

from autop import autop
from autop.cases.mlp import opt_hp, opt_update

TRAINED = ("A", "B", "wout")


def program_at(sizes):
    """The finetuning program at one width, written out in plain JAX."""
    n, d_in, rank, batch, steps = sizes["width"], 8, 2, 4, 4
    draw = lambda i, *shape: np.random.default_rng([0, i]).standard_normal(shape).astype(np.float32)  # a seed per leaf
    params = {"W0": draw(0, n, d_in),           # frozen
              "W1": draw(1, n, n),              # frozen
              "A": draw(2, rank, n),
              "B": np.zeros((n, rank), np.float32),
              "wout": draw(3, n)}
    data_rng = np.random.default_rng(1)
    data = {"x": data_rng.standard_normal((batch, d_in)).astype(np.float32),
            "y": data_rng.standard_normal((batch,)).astype(np.float32)}
    hp = {**opt_hp({k: params[k] for k in TRAINED}, "adam"), "alpha": np.float32(1.0)}

    def fn(params, data, hp):
        frozen = {k: v for k, v in params.items() if k not in TRAINED}

        def loss(q):
            p = {**frozen, **q}
            h = jax.nn.relu(data["x"] @ p["W0"].T)
            h = jax.nn.relu(h @ p["W1"].T + hp["alpha"] * (h @ p["A"].T) @ p["B"].T)
            return jnp.mean((h @ p["wout"] - data["y"]) ** 2)

        def step(carry, t):
            q, state = carry
            q2, s2 = opt_update("adam", q, jax.grad(loss)(q), state, hp, t)
            return (q2, {k: s2.get(k, state[k]) for k in state}), None

        q0 = {k: params[k] for k in TRAINED}
        state = {k: (jnp.zeros_like(v), jnp.zeros_like(v)) for k, v in q0.items()}
        (q, _), _ = jax.lax.scan(jax.jit(step), (q0, state), jnp.arange(steps))
        return loss(q)

    return fn, (params, data, hp)


if __name__ == "__main__":
    res = autop(program_at, base={"width": 16}, symbol="width")
    print(res)                  # the table of each exponent of the width, with its range where it is not unique
