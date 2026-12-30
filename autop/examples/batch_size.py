"""AutoP on the batch size: a 3-layer MLP trained with Adam on fresh minibatches at a fixed budget of
samples (B samples per step, T = budget / B steps). How should the learning rate, Adam's moment rates
1 - beta and its epsilon scale with B? (Expected, in the regime where minibatch noise dominates the
gradient: eta ~ B^1/2, 1 - beta ~ B, epsilon ~ B^-1/2, the rules of the SDE analysis.)

    python -m autop.examples.batch_size
"""
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np

from autop import autop
from autop.cases import mlp


def program_at(sizes):
    """The training program at one batch size B and number of steps T. Adam is written out, with its
    moment rates r = 1 - beta as hyperparameters; nothing in it is specific to AutoP."""
    B, T, n, d_in = sizes["B"], sizes["T"], 16, 8
    rng = np.random.default_rng(0)
    params = {"W0": rng.standard_normal((n, d_in)).astype(np.float32),
              "W1": rng.standard_normal((n, n)).astype(np.float32),
              "wout": rng.standard_normal((n,)).astype(np.float32)}
    drng = np.random.default_rng(1)
    data = {"x": drng.standard_normal((T, B, d_in)).astype(np.float32),     # a fresh batch per step
            "y": drng.standard_normal((T, B)).astype(np.float32),
            "x_test": drng.standard_normal((4, d_in)).astype(np.float32),
            "y_test": drng.standard_normal((4,)).astype(np.float32)}
    hp = {"lr": np.float32(1e-2), "r1": np.float32(0.1), "r2": np.float32(0.05), "eps": np.float32(1e-8)}

    def fn(params, data, hp):
        def loss(p, x, y):
            h = jax.nn.relu(x @ p["W0"].T)
            h = jax.nn.relu(h @ p["W1"].T)
            return jnp.mean((h @ p["wout"] - y) ** 2)

        def adam(p, g, state, hp):
            m, v = state
            m = {k: m[k] + hp["r1"] * (g[k] - m[k]) for k in p}
            v = {k: v[k] + hp["r2"] * (g[k] ** 2 - v[k]) for k in p}
            p = {k: p[k] - hp["lr"] * m[k] / (jnp.sqrt(v[k]) + hp["eps"]) for k in p}
            return p, (m, v)

        zeros = {k: jnp.zeros_like(w) for k, w in params.items()}
        trained = mlp.train_batches(loss, params, adam, (zeros, zeros), (data["x"], data["y"]), hp)
        return loss(trained, data["x_test"], data["y_test"])

    return fn, (params, data, hp)


if __name__ == "__main__":
    # trace the batch halving while the number of steps doubles (a fixed budget): the exponents are in
    # b = 1/B, the noise-dominated limit b -> inf (the data are independent samples, as always)
    res = autop(program_at, base={"B": 8, "T": 4}, symbol="b", scaled={"B": 4, "T": 8})
    def power(e):                # an exponent of b = 1/B as a power of the batch size B
        f = Fraction(-e).limit_denominator(48)
        return "1" if f == 0 else "B" if f == 1 else f"B^{f}"
    print("AutoP rule in the batch size B at a fixed number of examples: "
          + ("meets every requirement" if res.meets else "no exponents meet every requirement"))
    for k, name in (("hp:lr", "learning rate"), ("hp:r1", "1 - beta1"), ("hp:r2", "1 - beta2"), ("hp:eps", "epsilon")):
        print(f"  {name:<15} {power(res.exponents[k])}")
    print(f"  {'initialization':<15} " + ", ".join(sorted({power(v) for k, v in res.exponents.items()
                                                           if k.startswith("init:")})))
