"""Looped residual MLP: an L-block stack (stacked params, inner scan) iterated R times
with the same weights (outer scan). Scaling the recurrence count R."""
import jax
import jax.numpy as jnp
import numpy as np

from .mlp import eps_like_gradients, opt_hp, train
from .resmlp import ln


def make(gauge="absorbed", opt="adam", d_in=8, B=4):
    def program_at(sizes):
        n, L, R = sizes["width"], sizes["depth"], sizes["loops"]
        rng = np.random.default_rng(0)
        params = {"Win": rng.standard_normal((n, d_in)).astype(np.float32),
                  "W1": rng.standard_normal((L, n, n)).astype(np.float32),
                  "W2": rng.standard_normal((L, n, n)).astype(np.float32),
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
                return h + m * (jax.nn.relu(ln(h) @ w[0].T) @ w[1].T), None

            def loss(p):
                h = data["x"] @ p["Win"].T

                def loop(h, _):
                    return jax.lax.scan(block, h, (p["W1"], p["W2"]))[0], None

                h, _ = jax.lax.scan(loop, h, None, length=R)
                return jnp.mean((ln(h) @ p["wout"] - data["y"]) ** 2)

            return loss(train(loss, params, opt, hp))

        return fn, (params, data, hp)

    return program_at


def expected_loops(gauge, opt):
    """Exponents in R. Weight tying makes both the init and the update sums over R coherent,
    so gamma ~ 1/R for either tier order."""
    adam = opt in ("adam", "signsgd")
    e = {"init:Win": 0.0, "init:W1": 0.0, "init:wout": 0.0, "hp:lr/Win": 0.0, "hp:lr/wout": 0.0,
         "hp:lr/W1": 0.0}
    if gauge == "mult":
        e.update({"hp:mult": -1.0, "init:W2": 0.0, "hp:lr/W2": 0.0})
    else:
        e.update({"init:W2": -1.0, "hp:lr/W2": -1.0 if adam else -2.0})
    if opt == "adam":
        e.update(eps_like_gradients(e, expected_loops(gauge, "sgd")))
    return e
