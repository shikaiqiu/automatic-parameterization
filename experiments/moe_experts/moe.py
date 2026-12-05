"""A mixture-of-experts layer over its number of experts E: the hidden layer of a small regression network is a residual
mixture of E expert MLPs at a fixed width n, routed by a learned router, softly (every expert, softmax gates) or to the
top k experts of each input (k fixed, the gates a softmax over the k selected logits), optionally with the Switch
transformer's load-balancing loss alpha * E * sum_e f_e P_e (f_e the fraction of inputs routed to expert e, P_e the
mean router probability). program_at_for(...) is the training program AutoP reads, with E as the size that grows."""
import jax
import jax.numpy as jnp
import numpy as np

D_IN, N = 8, 16          # input features, hidden width (fixed: only the number of experts grows)


def init(E, rng, n=N):
    g = lambda *s, std=1.0: (rng.standard_normal(s) * std).astype(np.float32)
    return {"W0": g(n, D_IN, std=D_IN ** -0.5), "R": g(E, n, std=n ** -0.5), "W1e": g(E, 2 * n, n, std=n ** -0.5),
            "W2e": g(E, n, 2 * n, std=(2 * n) ** -0.5), "wout": g(n, std=n ** -0.5)}


def forward(p, x, routing="soft", k=2):
    """The network's output and the load-balancing loss's E * sum_e f_e P_e."""
    E = p["R"].shape[0]
    h = jax.nn.relu(x @ p["W0"].T)
    logits = h @ p["R"].T                                                    # (B, E)
    probs = jax.nn.softmax(logits, axis=-1)
    u = jax.nn.relu(jnp.einsum("bd,efd->bef", h, p["W1e"]))
    y = jnp.einsum("bef,edf->bed", u, p["W2e"])                              # (B, E, n): every expert's output
    if routing == "soft":
        mix, frac = jnp.einsum("be,bed->bd", probs, y), probs
    else:
        top, idx = jax.lax.top_k(logits, k)                                  # (B, k)
        gate = jax.nn.softmax(top, axis=-1)
        sel = jnp.take_along_axis(y, idx[..., None], axis=1)                # (B, k, n)
        mix = jnp.einsum("bk,bkd->bd", gate, sel)
        frac = jax.nn.one_hot(idx, E).sum(1) / k                            # (B, E): the fraction routed to each
    balance = E * jnp.sum(frac.mean(0) * probs.mean(0))
    return (h + mix) @ p["wout"], balance


def program_at_for(routing="soft", opt="adam", aux=False, k=2, B=8, steps=3):
    """Train the network with Adam (or SGD with momentum) for a few steps, each parameter with its own learning rate (and
    epsilon) in hp; aux adds alpha times the load-balancing loss."""

    def program_at(sizes):
        E = sizes["E"]
        params = init(E, np.random.default_rng(0))
        drng = np.random.default_rng(1)
        data = {"x": drng.standard_normal((steps, B, D_IN)).astype(np.float32),
                "y": drng.standard_normal((steps, B)).astype(np.float32)}
        hp = {"lr": {k_: np.float32(1e-2) for k_ in params}}
        if opt == "adam":
            hp["eps"] = {k_: np.float32(1e-8) for k_ in params}
        if aux:
            hp["alpha"] = np.float32(1e-2)

        def fn(params, data, hp):
            def loss(p, x, y):
                out, balance = forward(p, x, routing, k)
                main = jnp.mean((out - y) ** 2)
                return main + hp["alpha"] * balance if aux else main

            def step(c, xy):
                p, m, v = c
                g = jax.grad(loss)(p, *xy)
                m = {k_: m[k_] + 0.1 * (g[k_] - m[k_]) for k_ in p}
                if opt == "adam":
                    v = {k_: v[k_] + 0.001 * (g[k_] ** 2 - v[k_]) for k_ in p}
                    p = {k_: p[k_] - hp["lr"][k_] * m[k_] / (jnp.sqrt(v[k_]) + hp["eps"][k_]) for k_ in p}
                else:
                    p = {k_: p[k_] - hp["lr"][k_] * m[k_] for k_ in p}
                return (p, m, v), None

            z = {k_: jnp.zeros_like(x) for k_, x in params.items()}
            (p, _, _), _ = jax.lax.scan(step, (params, z, z), (data["x"], data["y"]))
            return loss(p, data["x"][0], data["y"][0])

        return fn, (params, data, hp)

    return program_at
