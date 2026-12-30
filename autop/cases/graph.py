"""A graph network over its number of nodes N: node classification on a dense stochastic block model.

Each layer sums the neighbours' states and passes the sum through a nonlinearity, h_i <- relu(W_s h_i + gamma
W_m sum_j A_ij h_j), the sum aggregation of GIN-style message passing. The graph is dense (two nodes of one block
are joined with probability 1/2, of different blocks with 1/10), so a node's degree grows as N. The program writes
the neighbours' sum three ways: through the adjacency matrix it closes over ('adj'), through the same matrix passed
as data ('data'), or as the complete graph's sum over every node ('all')."""
import jax
import jax.numpy as jnp
import numpy as np
import optax

K, D_IN = 4, 8         # blocks (classes), input features


def graph(N, rng, p_in=0.5, p_out=0.1, noise=2.0):
    """Labels, noisy features (the label's direction plus noise) and the symmetric 0/1 adjacency."""
    y = rng.integers(0, K, N)
    centers = rng.standard_normal((K, D_IN)).astype(np.float32)
    X = (centers[y] + noise * rng.standard_normal((N, D_IN))).astype(np.float32)
    A = np.triu((rng.random((N, N)) < np.where(y[:, None] == y[None, :], p_in, p_out)).astype(np.float32), 1)
    return X, y.astype(np.int32), A + A.T


def make(agg="adj", n=16, steps=4):
    def program_at(sizes):
        N = sizes["nodes"]
        rng = np.random.default_rng(0)
        g = lambda *s: (rng.standard_normal(s) / np.sqrt(s[-1])).astype(np.float32)
        params = {"w_in": g(n, D_IN), "w_s1": g(n, n), "w_m1": g(n, n), "w_s2": g(n, n), "w_m2": g(n, n),
                  "w_out": g(K, n)}
        X, y, A = graph(N, np.random.default_rng(1))
        data = {"X": X, "y": y, **({"A": A} if agg == "data" else {})}
        hp = {"lr": {k: np.float32(1e-3) for k in params}, "eps": {k: np.float32(1e-8) for k in params},
              "gamma": np.float32(1.0)}

        def fn(params, data, hp):
            adj = data["A"] if agg == "data" else A

            def aggregate(H):
                return jnp.broadcast_to(jnp.sum(H, 0, keepdims=True), H.shape) if agg == "all" else adj @ H

            def loss(p):
                H = jax.nn.relu(data["X"] @ p["w_in"].T)
                H = jax.nn.relu(H @ p["w_s1"].T + hp["gamma"] * aggregate(H) @ p["w_m1"].T)
                H = jax.nn.relu(H @ p["w_s2"].T + hp["gamma"] * aggregate(H) @ p["w_m2"].T)
                logits = H @ p["w_out"].T
                return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(logits, -1), data["y"][:, None], -1))

            tx = optax.multi_transform({k: optax.adam(hp["lr"][k], eps=hp["eps"][k]) for k in params},
                                       {k: k for k in params})

            def step(carry, _):
                p, st = carry
                u, st = tx.update(jax.grad(loss)(p), st, p)
                return (optax.apply_updates(p, u), st), None
            (p, _), _ = jax.lax.scan(step, (params, tx.init(params)), jnp.arange(steps))
            return loss(p)
        return fn, (params, data, hp)
    return program_at


# exponents in N: a node's degree grows as N, so the message weights carry the 1/N of mean aggregation (their
# initialization and Adam's step), and their epsilon follows their gradient (N). gamma is gauge-fixed at 1.
EXPECTED = {**{f"init:{k}": 0.0 for k in ("w_in", "w_s1", "w_s2", "w_out")}, "init:w_m1": -1.0, "init:w_m2": -1.0,
            **{f"hp:lr/{k}": 0.0 for k in ("w_in", "w_s1", "w_s2", "w_out")}, "hp:lr/w_m1": -1.0, "hp:lr/w_m2": -1.0,
            **{f"hp:eps/{k}": 0.0 for k in ("w_in", "w_s1", "w_s2", "w_out")}, "hp:eps/w_m1": 1.0, "hp:eps/w_m2": 1.0,
            "hp:gamma": 0.0}
