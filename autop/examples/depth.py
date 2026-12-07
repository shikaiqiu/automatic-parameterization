"""AutoP on the depth: a pre-norm residual MLP whose L blocks each have a hidden layer and a branch
multiplier gamma, trained with SGD. Of the depth scalings gamma ~ L^-alpha, alpha in [1/2, 1] (from
Depth-muP to CompleteP, with the blocks' learning rates ~ L^(2 alpha - 1)), only CompleteP meets the
principle: below alpha = 1 each block's hidden layer is lazy, its learned change L^(alpha - 1) below
its initial value at its own activation (the argument for CompleteP). check() verifies the three
points in seconds; autop() solves from scratch (under a minute) and finds CompleteP.

    python -m autop.examples.depth [solve]
"""
import sys

import jax
import jax.numpy as jnp
import numpy as np

from autop import autop, check
from autop.cases import mlp


def rms_norm(h):
    return h / jnp.sqrt(jnp.mean(h ** 2, -1, keepdims=True) + 1e-6)


def program_at(sizes):
    """The training program at one depth L (width 32): the blocks' weights are stacked along a leading
    axis and applied by a scan, as deep models usually are."""
    L, n, d_in, batch = sizes["depth"], 32, 8, 4
    rng = np.random.default_rng(0)
    params = {"Win": rng.standard_normal((n, d_in)).astype(np.float32),
              "W1": rng.standard_normal((L, n, n)).astype(np.float32),
              "W2": rng.standard_normal((L, n, n)).astype(np.float32),
              "wout": rng.standard_normal((n,)).astype(np.float32)}
    data_rng = np.random.default_rng(1)
    data = {"x": data_rng.standard_normal((batch, d_in)).astype(np.float32),
            "y": data_rng.standard_normal((batch,)).astype(np.float32)}
    hp = {"lr": {k: np.float32(1e-2) for k in params}, "gamma": np.float32(1.0)}

    def fn(params, data, hp):
        def loss(p):
            def block(h, w):
                return h + hp["gamma"] * (jax.nn.relu(rms_norm(h) @ w[0].T) @ w[1].T), None
            h, _ = jax.lax.scan(block, data["x"] @ p["Win"].T, (p["W1"], p["W2"]))
            return jnp.mean((rms_norm(h) @ p["wout"] - data["y"]) ** 2)
        return loss(mlp.train(loss, params, "sgd", hp))

    return fn, (params, data, hp)


def family(alpha):
    """gamma ~ L^-alpha with SGD's learning rates for the blocks, L^(2 alpha - 1); every initialization
    and the input's and readout's learning rates at L^0."""
    e = {f"init:{k}": 0.0 for k in ("Win", "W1", "W2", "wout")}
    e.update({"hp:lr/Win": 0.0, "hp:lr/wout": 0.0, "hp:gamma": -alpha,
              "hp:lr/W1": 2 * alpha - 1, "hp:lr/W2": 2 * alpha - 1})
    return e


if __name__ == "__main__":
    base = {"depth": 4}
    for alpha in (0.5, 0.75, 1.0):
        c = check(program_at, base, "depth", family(alpha))
        print(f"gamma ~ L^-{alpha:<4}: {'meets every requirement' if c.meets else c.violations}")
    off = {**family(1.0), "hp:lr/W1": 0.5}              # one learning rate off CompleteP
    c = check(program_at, base, "depth", off)
    print(f"gamma ~ L^-1, W1's learning rate at L^1/2: {'meets every requirement' if c.meets else c.violations}")
    if sys.argv[1:] == ["solve"]:
        print(autop(program_at, base, "depth"))   # each exponent of L, with its range where it is not unique
