"""A residual block read out without a final normalization (fuzz_attn's blocks without attention or a norm,
indices 336 to 359): the embedding reaches the readout along the skip path, so the logits hold the network's
output at initialization, w_out,0 emb_0, which no exponents keep beside the learned terms (FORMULATION Q8).
The hand answer is muP of the optimizer's class, with the network at initialization the only terms short."""
import jax
import jax.numpy as jnp
import numpy as np

from . import mlp

# muP of each class (embedding, hidden matrices, readout), as fuzz_attn's MUP
MUP = {"adam": {"init": (0.0, -0.5, -1.0), "lr": (0.0, -1.0, -1.0), "eps": (-1.0, -1.0, 0.0)},
       "sgd": {"init": (0.0, -0.5, -1.0), "lr": (1.0, 0.0, -1.0)}}


def make(mlpk="swiglu", opt="adam", bias=False):
    """bias: a readout bias added under stop_gradient (stopgrad-bias-adam's), whose hyperparameters change nothing."""
    def program_at(sizes):
        n, S, B, V = sizes["width"], 4, 2, 8
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"emb": g(V, n), "W1": g(2 * n, n), "W2": g(n, 2 * n), "Wout": g(V, n)}
        if mlpk == "swiglu":
            params["W3"] = g(2 * n, n)
        if bias:
            params["fb"] = np.zeros(V, np.float32)
        drng = np.random.default_rng(1)
        data = {"tok": drng.integers(0, V, (B, S)).astype(np.int32),
                "tgt": drng.integers(0, V, (B, S)).astype(np.int32)}
        hp = mlp.opt_hp(params, opt)

        def fn(params, data, hp):
            def ffn(p, u):
                if mlpk == "swiglu":
                    return (jax.nn.silu(u @ p["W1"].T) * (u @ p["W3"].T)) @ p["W2"].T
                return jax.nn.relu(u @ p["W1"].T) @ p["W2"].T

            def loss(p):
                h = p["emb"][data["tok"]]
                h = h + ffn(p, h)
                logits = h @ p["Wout"].T
                if bias:
                    logits = logits + jax.lax.stop_gradient(p["fb"])
                logp = jax.nn.log_softmax(logits, -1)
                return -jnp.mean(jnp.take_along_axis(logp, data["tgt"][..., None], -1))
            return loss(mlp.train(loss, params, opt, hp))

        return fn, (params, data, hp)

    return program_at


def expected(mlpk="swiglu", opt="adam"):
    names = ["emb", "W1", "W2", "Wout"] + (["W3"] if mlpk == "swiglu" else [])
    want = {}
    for what, e in MUP[opt].items():
        for p in names:
            want[f"init:{p}" if what == "init" else f"hp:{what}/{p}"] = e[0 if p == "emb" else 2 if p == "Wout" else 1]
    return want


def make_ln(opt="sgd"):
    """A pre-LayerNorm residual GELU MLP read out without a final norm, trained by SGD on a squared loss (width
    fuzz program 680). Its answer is muP with the network at initialization short at the loss."""
    def program_at(sizes):
        n, d_in, B = sizes["width"], 8, 4
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"Win": g(n, d_in), "W1": g(n, n), "W2": g(n, n), "wout": g(1, n),
                  "g1": np.ones((n,), np.float32), "g2": np.ones((n,), np.float32)}
        drng = np.random.default_rng(1)
        data = {"x": drng.standard_normal((B, d_in)).astype(np.float32),
                "y": drng.standard_normal((B, 1)).astype(np.float32)}
        hp = mlp.opt_hp(params, opt)

        def fn(params, data, hp):
            def ln(h, p, gname):
                mu = jnp.mean(h, -1, keepdims=True)
                return (h - mu) / jnp.sqrt(jnp.var(h, -1, keepdims=True) + 1e-5) * p[gname]

            def loss(p):
                h = data["x"] @ p["Win"].T
                for w, gname in (("W1", "g1"), ("W2", "g2")):
                    h = h + jax.nn.gelu(ln(h, p, gname) @ p[w].T)
                return jnp.mean((h @ p["wout"].T - data["y"]) ** 2)
            return loss(mlp.train(loss, params, opt, hp))

        return fn, (params, data, hp)

    return program_at


# muP under SGD for make_ln: the input layer and the gains learning at n^1, the hidden matrices at n^0
EXPECTED_LN_SGD = {"init:Win": 0.0, "init:W1": -0.5, "init:W2": -0.5, "init:wout": -1.0, "init:g1": 0.0, "init:g2": 0.0,
                   "hp:lr/Win": 1.0, "hp:lr/W1": 0.0, "hp:lr/W2": 0.0, "hp:lr/wout": -1.0, "hp:lr/g1": 1.0,
                   "hp:lr/g2": 1.0}
