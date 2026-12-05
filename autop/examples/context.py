"""AutoP on the context length S, for two models written in plain JAX, as S grows with the data seen
at a finer resolution (the same sequences, more positions).

A selective recurrence over the positions (a diagonal state space model, as in Mamba) updates its
state by h <- exp(-dt a) h + dt (B x) with an input-dependent step dt = m softplus(W_dt x). Only
m ~ S^-1 meets the principle: the state then remembers a fixed fraction of the sequence, the
exponential exp(-sum of dt a) that the recurrence compounds receiving its input at its own scale.

Causal attention with rotary position embeddings (RoPE) rotates queries and keys by the angles
t / (scale * timescale) of the positions t = 0..S-1. Only scale ~ S meets the principle, the angles'
input to cos and sin at its own scale: position interpolation (Chen et al., 2023).

Every other hyperparameter keeps its value in both.

    python -m autop.examples.context
"""
import jax
import jax.numpy as jnp
import numpy as np

from autop import autop
from autop.cases import mlp


def program_at(sizes):
    """The training program at one context length S (state width 16), trained with Adam."""
    S, n, d_in, batch = sizes["ctx"], 16, 4, 4
    rng = np.random.default_rng(0)
    params = {"B": rng.standard_normal((n, d_in)).astype(np.float32),
              "W_dt": rng.standard_normal((n, d_in)).astype(np.float32),
              "a": np.ones((n,), np.float32),
              "w_out": rng.standard_normal((n,)).astype(np.float32)}
    drng = np.random.default_rng(1)
    data = {"x": drng.standard_normal((batch, S, d_in)).astype(np.float32),
            "y": drng.standard_normal((batch,)).astype(np.float32)}
    hp = {"lr": {k: np.float32(1e-2) for k in params}, "eps": {k: np.float32(1e-8) for k in params},
          "m": np.float32(0.1)}

    def fn(params, data, hp):
        def loss(p):
            dt = hp["m"] * jax.nn.softplus(data["x"] @ p["W_dt"].T)     # (batch, S, n)
            decay = jnp.exp(-dt * p["a"])
            drive = dt * (data["x"] @ p["B"].T)

            def step(h, inputs):
                d, u = inputs
                return d * h + u, None

            h, _ = jax.lax.scan(step, jnp.zeros((batch, n)),
                                (jnp.swapaxes(decay, 0, 1), jnp.swapaxes(drive, 0, 1)))
            return jnp.mean((jnp.tanh(h) @ p["w_out"] - data["y"]) ** 2)
        return loss(mlp.train(loss, params, "adam", hp))

    return fn, (params, data, hp)


def rope(x, scale):
    """Rotary position embedding of x (..., S, H): positions over the scale, at H/2 timescales."""
    S, H = x.shape[-2], x.shape[-1]
    t = jnp.arange(S).astype(jnp.float32) / scale
    ang = t[:, None] * 10000.0 ** (-jnp.arange(0, H // 2).astype(jnp.float32) * 2 / H)[None, :]
    c, s = jnp.cos(ang), jnp.sin(ang)
    a, b = x[..., : H // 2], x[..., H // 2:]
    return jnp.concatenate([a * c - b * s, b * c + a * s], -1)


def attention_program_at(sizes):
    """One causal attention layer with RoPE over tokens, trained with Adam."""
    S, D, V, batch = sizes["ctx"], 16, 16, 2
    rng = np.random.default_rng(0)
    g = lambda *s: rng.standard_normal(s).astype(np.float32)
    params = {"emb": g(V, D), "Wq": g(D, D), "Wk": g(D, D), "Wv": g(D, D), "Wout": g(V, D)}
    drng = np.random.default_rng(1)
    data = {"tok": drng.integers(0, V, (batch, S)).astype(np.int32),
            "tgt": drng.integers(0, V, (batch, S)).astype(np.int32)}
    hp = {"lr": {k: np.float32(1e-2) for k in params}, "eps": {k: np.float32(1e-8) for k in params},
          "rope_scale": np.float32(1.0)}

    def fn(params, data, hp):
        def loss(p):
            x = p["emb"][data["tok"]]
            q, k = rope(x @ p["Wq"].T, hp["rope_scale"]), rope(x @ p["Wk"].T, hp["rope_scale"])
            logits = jnp.einsum("bsd,btd->bst", q, k) / D
            mask = jnp.arange(S)[:, None] >= jnp.arange(S)[None, :]
            h = x + jnp.einsum("bst,btd->bsd", jax.nn.softmax(jnp.where(mask, logits, -1e9), -1), x @ p["Wv"].T)
            logp = jax.nn.log_softmax(h @ p["Wout"].T, -1)
            return -jnp.mean(jnp.take_along_axis(logp, data["tgt"][..., None], -1))
        return loss(mlp.train(loss, params, "adam", hp))

    return fn, (params, data, hp)


def alibi_program_at(sizes):
    """One causal attention layer with ALiBi's linear bias -m (i - j) over tokens (Press et al. 2022), Adam."""
    S, D, V, batch = sizes["ctx"], 16, 16, 2
    rng = np.random.default_rng(0)
    g = lambda *s: rng.standard_normal(s).astype(np.float32)
    params = {"emb": g(V, D), "Wq": g(D, D), "Wk": g(D, D), "Wv": g(D, D), "Wout": g(V, D)}
    drng = np.random.default_rng(1)
    data = {"tok": drng.integers(0, V, (batch, S)).astype(np.int32),
            "tgt": drng.integers(0, V, (batch, S)).astype(np.int32)}
    hp = {"lr": {k: np.float32(1e-2) for k in params}, "eps": {k: np.float32(1e-8) for k in params},
          "alibi": np.float32(0.5)}

    def fn(params, data, hp):
        def loss(p):
            x = p["emb"][data["tok"]]
            q, k = x @ p["Wq"].T, x @ p["Wk"].T
            pos = jnp.arange(S).astype(jnp.float32)
            dist = pos[:, None] - pos[None, :]
            logits = jnp.einsum("bsd,btd->bst", q, k) / D - hp["alibi"] * dist
            h = x + jnp.einsum("bst,btd->bsd", jax.nn.softmax(jnp.where(dist >= 0, logits, -1e9), -1), x @ p["Wv"].T)
            logp = jax.nn.log_softmax(h @ p["Wout"].T, -1)
            return -jnp.mean(jnp.take_along_axis(logp, data["tgt"][..., None], -1))
        return loss(mlp.train(loss, params, "adam", hp))

    return fn, (params, data, hp)


if __name__ == "__main__":
    for title, prog in (("selective state space model", program_at), ("attention with RoPE", attention_program_at)):
        res = autop(prog, base={"ctx": 8}, symbol="ctx")
        print(f"{title}: {res}")   # each exponent of the context length, with its range where it is not unique
        print("  exact symmetries:", res.symmetries or "none")
