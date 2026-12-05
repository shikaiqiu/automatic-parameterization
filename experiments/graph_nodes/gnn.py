"""A graph network over the number of nodes N: node classification on a dense stochastic block model.

Each layer sums the neighbours' states and passes the sum through a nonlinearity, h_i <- relu(W_s h_i + gamma
W_m sum_j A_ij h_j), the sum aggregation of GIN-style message passing, with the aggregation's multiplier gamma a
hyperparameter. The graph is dense: two nodes of one block are joined with probability p_in, of different blocks with
p_out, both fixed, so a node's degree grows with N. AutoP's program scales N at a fixed width; `agg` chooses how the
program writes the neighbours' sum: 'adj' through the adjacency matrix (A @ H), 'all' as the sum over every node
(the complete graph, jnp.sum over the node axis), the case the calculus reads as a sum over a growing axis.
"""
import jax
import jax.numpy as jnp
import numpy as np
import optax

K, D_IN = 4, 8         # blocks (classes), input features


def graph(N, rng, p_in=0.5, p_out=0.1, noise=2.0):
    """A dense stochastic block model: labels, noisy features (the label's one-hot direction plus noise), adjacency."""
    y = rng.integers(0, K, N)
    centers = np.random.default_rng(12345).standard_normal((K, D_IN)).astype(np.float32)   # one task for every graph
    X = (centers[y] + noise * rng.standard_normal((N, D_IN))).astype(np.float32)
    P = np.where(y[:, None] == y[None, :], p_in, p_out)
    A = (rng.random((N, N)) < P).astype(np.float32)
    A = np.triu(A, 1)
    A = A + A.T
    return X, y.astype(np.int32), A


def init(n, rng):
    g = lambda *s: (rng.standard_normal(s) / np.sqrt(s[-1])).astype(np.float32)
    return {"w_in": g(n, D_IN), "w_s1": g(n, n), "w_m1": g(n, n), "w_s2": g(n, n), "w_m2": g(n, n), "w_out": g(K, n)}


def forward(p, X, A, gamma, agg):
    def aggregate(H):
        if agg in ("adj", "adjdata"):
            return A @ H
        return jnp.broadcast_to(jnp.sum(H, 0, keepdims=True), H.shape)
    H = jax.nn.relu(X @ p["w_in"].T)
    H = jax.nn.relu(H @ p["w_s1"].T + gamma * aggregate(H) @ p["w_m1"].T)
    H = jax.nn.relu(H @ p["w_s2"].T + gamma * aggregate(H) @ p["w_m2"].T)
    return H @ p["w_out"].T


def ce(logits, y):
    return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(logits, -1), y[:, None], -1))


def program_at_for(agg="adj", n=16, steps=4):
    def program_at(sizes):
        N = sizes["nodes"]
        rng = np.random.default_rng(0)
        params = init(n, rng)
        X, y, A = graph(N, np.random.default_rng(1))
        data = {"X": X, "y": y}
        if agg == "adjdata":
            data["A"] = A                     # the graph as an input of the program instead of a constant
        hp = {"lr": {k: np.float32(1e-3) for k in params}, "eps": {k: np.float32(1e-8) for k in params},
              "gamma": np.float32(1.0)}

        def fn(params, data, hp):
            tx = optax.multi_transform({k: optax.adam(hp["lr"][k], eps=hp["eps"][k]) for k in params},
                                       {k: k for k in params})

            def loss(p):
                return ce(forward(p, data["X"], data["A"] if agg == "adjdata" else A, hp["gamma"], agg), data["y"])

            def step(carry, _):
                p, st = carry
                g = jax.grad(loss)(p)
                u, st = tx.update(g, st, p)
                return (optax.apply_updates(p, u), st), None
            (p, st), _ = jax.lax.scan(step, (params, tx.init(params)), jnp.arange(steps))
            return loss(p)
        return fn, (params, data, hp)
    return program_at
