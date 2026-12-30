"""Flax's LayerNorm on a residual stream (nn.LayerNorm as it is, with its scale and bias: its variance
mean(x^2) - mean(x)^2 floored at zero, and (x - mean) * (rsqrt(var + eps) * scale) + bias): tokens, an
embedding, a block whose ReLU branch reads the normalized stream, and a readout through a second LayerNorm,
under Adam over the width. muP: the normalization is one instruction whose input is the stream, so the square
of the stream's mean, whose terms average to different sizes (a centered embedding row to n^-1/2, a ReLU branch
to order one), is not compared on its own, and the scale multiplied into its factor is a gain after it."""
import math

import jax
import jax.numpy as jnp
import numpy as np

from . import mlp


def make():
    import flax.linen as nn
    ln = nn.LayerNorm()

    def program_at(sizes):
        n, V, B = sizes["width"], 8, 4
        rng = np.random.default_rng(0)
        params = {"emb": rng.standard_normal((V, n)).astype(np.float32),
                  "W1": rng.standard_normal((n, n)).astype(np.float32),
                  "wout": rng.standard_normal((V, n)).astype(np.float32),
                  "g1": np.ones(n, np.float32), "b1": np.zeros(n, np.float32),
                  "g2": np.ones(n, np.float32), "b2": np.zeros(n, np.float32)}
        data = {"tok": np.random.default_rng(1).integers(0, V, (B,)).astype(np.int32),
                "tgt": np.random.default_rng(2).integers(0, V, (B,)).astype(np.int32)}
        hp = mlp.opt_hp(params, "adam")

        def fn(params, data, hp):
            def loss(p):
                h = p["emb"][data["tok"]]
                h = h + jax.nn.relu(ln.apply({"params": {"scale": p["g1"], "bias": p["b1"]}}, h) @ p["W1"].T)
                logp = jax.nn.log_softmax(ln.apply({"params": {"scale": p["g2"], "bias": p["b2"]}}, h) @ p["wout"].T,
                                          -1)
                return -jnp.mean(jnp.take_along_axis(logp, data["tgt"][:, None], -1))
            return loss(mlp.train(loss, params, "adam", hp))
        return fn, (params, data, hp)

    return program_at


EXPECTED = {"init:emb": 0.0, "init:W1": -0.5, "init:wout": -1.0, "hp:lr/emb": 0.0, "hp:lr/W1": -1.0, "hp:lr/wout": -1.0,
            "hp:eps/emb": -1.0, "hp:eps/W1": -1.0, "hp:eps/wout": 0.0,
            **{f"hp:lr/{k}": 0.0 for k in ("g1", "b1", "g2", "b2")},
            **{f"hp:eps/{k}": -1.0 for k in ("g1", "b1", "g2", "b2")}, "init:g1": 0.0, "init:g2": 0.0}


def make_table():
    """HuggingFace's XGLM, the stream it starts with: the embedding times sqrt(d) (a Python float that grows with
    the width) plus sinusoidal positions the program closes over, through Flax's LayerNorm and a readout, under
    Adam. The table averages to order one where a centered embedding row averages to n^-1/2, and the square of
    the stream's mean inside the normalization is no instruction of its own: the embedding at n^-1/2 (its initial
    value, learning rate and epsilon), so that sqrt(d) times it meets the table, every requirement met."""
    import flax.linen as nn
    ln = nn.LayerNorm()

    def program_at(sizes):
        n, V, S, B = sizes["width"], 16, 4, 2
        rng = np.random.default_rng(0)
        params = {"E": (0.02 * rng.standard_normal((V, n))).astype(np.float32),
                  "g": np.ones(n, np.float32), "b": np.zeros(n, np.float32),
                  "W": (rng.standard_normal((n, V)) / math.sqrt(n)).astype(np.float32)}
        tok = np.random.default_rng(1).integers(0, V, (B, S + 1)).astype(np.int32)
        half = n // 2
        freq = np.exp(np.arange(half) * -(math.log(10000) / (half - 1)))
        ang = np.arange(2, S + 2)[:, None] * freq[None, :]
        table = np.concatenate([np.sin(ang), np.cos(ang)], 1).astype(np.float32)
        scale = math.sqrt(n)
        hp = mlp.opt_hp(params, "adam")

        def fn(params, data, hp):
            def loss(p):
                x = p["E"][data["tok"][:, :-1]] * scale + table[None]
                h = ln.apply({"params": {"scale": p["g"], "bias": p["b"]}}, x)
                logp = jax.nn.log_softmax(h @ p["W"])
                return -jnp.mean(jnp.take_along_axis(logp, data["tok"][:, 1:, None], -1))
            return loss(mlp.train(loss, params, "adam", hp))
        return fn, (params, {"tok": tok}, hp)

    return program_at


EXPECTED_TABLE = {"init:E": -0.5, "hp:lr/E": -0.5, "hp:eps/E": -0.5, "init:W": -1.0, "hp:lr/W": -1.0, "hp:eps/W": 0.0,
                  "init:g": 0.0, "hp:lr/g": 0.0, "hp:eps/g": -1.0, "hp:lr/b": 0.0, "hp:eps/b": -1.0}


def make_frozen_bn():
    """A hidden layer normalized by statistics the program closes over and never updates (HuggingFace's Flax
    RegNet, whose main path drops its training flag, so each BatchNorm uses its running mean, zeros, and its
    running variance, ones): (x W - 0) / sqrt(1 + eps) * g + b, a ReLU and a readout, under Adam. A zero array
    pins no scale, so W's scale against g's is an exact symmetry, and the answer is unique up to it: muP."""

    def program_at(sizes):
        n, V, B = sizes["width"], 8, 4
        rng = np.random.default_rng(0)
        params = {"W": (rng.standard_normal((V, n)) / math.sqrt(V)).astype(np.float32),
                  "g": np.ones(n, np.float32), "b": np.zeros(n, np.float32),
                  "out": (rng.standard_normal((n, V)) / math.sqrt(n)).astype(np.float32)}
        x = np.random.default_rng(1).standard_normal((B, V)).astype(np.float32)
        y = np.random.default_rng(2).integers(0, V, (B,)).astype(np.int32)
        mean, var = np.zeros(n, np.float32), np.ones(n, np.float32)
        hp = mlp.opt_hp(params, "adam")

        def fn(params, data, hp):
            def loss(p):
                h = jax.nn.relu((data["x"] @ p["W"] - mean) / jnp.sqrt(var + 1e-5) * p["g"] + p["b"])
                logp = jax.nn.log_softmax(h @ p["out"])
                return -jnp.mean(jnp.take_along_axis(logp, data["y"][:, None], -1))
            return loss(mlp.train(loss, params, "adam", hp))
        return fn, (params, {"x": x, "y": y}, hp)

    return program_at


def make_positions(after):
    """Learned positions and one causal attention block with logits over sqrt(d), a post-LN residual and a
    readout, under Adam. after: the positions are added after the token embedding's LayerNorm, so the
    attention reads the table raw (HuggingFace's BlenderbotSmall decoder); else they are normalized with
    the tokens (BART). A normalization's output is one term, so in BART the stream's products with the
    initial query and key weights are one term, at the logits' scale once the stream has learned. A table
    added after it keeps its initial value as a term of its own, and that value meets the initial query and
    key weights only in a sum of independent products, n^-1/2 below the logits: no exponents lift it
    without leaving another term off its scale, so the network at initialization gives way at that one term. The answer
    is the same for both, muP with the key projection n^-1/2 below it."""

    def program_at(sizes):
        n, V, S, B, H = sizes["width"], 16, 4, 2, 2
        dh = n // H
        rng = np.random.default_rng(0)
        g = lambda *s: (0.02 * rng.standard_normal(s)).astype(np.float32)
        params = {"E": g(V, n), "P": g(S, n), "g": np.ones(n, np.float32), "b": np.zeros(n, np.float32),
                  "Wq": g(n, n), "Wk": g(n, n), "Wv": g(n, n), "Wo": g(n, n),
                  "g2": np.ones(n, np.float32), "b2": np.zeros(n, np.float32), "W": g(n, V)}
        tok = np.random.default_rng(1).integers(0, V, (B, S + 1)).astype(np.int32)
        causal = np.tril(np.ones((S, S), bool))[None, None]
        hp = mlp.opt_hp(params, "adam")

        def ln(x, gg, bb):
            m = x.mean(-1, keepdims=True)
            v = ((x - m) ** 2).mean(-1, keepdims=True)
            return (x - m) / jnp.sqrt(v + 1e-5) * gg + bb

        def fn(params, data, hp):
            def loss(p):
                e = p["E"][data["tok"][:, :-1]]
                h = ln(e, p["g"], p["b"]) + p["P"][None] if after else ln(e + p["P"][None], p["g"], p["b"])
                q = (h @ p["Wq"]).reshape(B, S, H, dh) / math.sqrt(dh)
                k = (h @ p["Wk"]).reshape(B, S, H, dh)
                v = (h @ p["Wv"]).reshape(B, S, H, dh)
                bias = jax.lax.select(jnp.broadcast_to(causal, (B, H, S, S)), jnp.zeros((B, H, S, S), jnp.float32),
                                      jnp.full((B, H, S, S), jnp.finfo(jnp.float32).min))
                a = jax.nn.softmax(jnp.einsum("bshd,bthd->bhst", q, k) + bias, -1)
                o = jnp.einsum("bhst,bthd->bshd", a, v).reshape(B, S, n) @ p["Wo"]
                h = ln(h + o, p["g2"], p["b2"])
                logp = jax.nn.log_softmax(h @ p["W"])
                return -jnp.mean(jnp.take_along_axis(logp, data["tok"][:, 1:, None], -1))
            return loss(mlp.train(loss, params, "adam", hp))
        return fn, (params, {"tok": tok}, hp)

    return program_at


EXPECTED_POSITIONS = {"init:E": 0.0, "hp:lr/E": 0.0, "hp:eps/E": -1.0, "init:P": 0.0, "hp:lr/P": 0.0, "hp:eps/P": -1.0,
                      "init:Wq": -0.5, "hp:lr/Wq": -1.0, "hp:eps/Wq": -1.0, "init:Wk": -1.0, "hp:lr/Wk": -1.5,
                      "hp:eps/Wk": -0.5, "init:Wv": -0.5, "hp:lr/Wv": -1.0, "hp:eps/Wv": -1.0, "init:Wo": -0.5,
                      "hp:lr/Wo": -1.0, "hp:eps/Wo": -1.0, "init:W": -1.0, "hp:lr/W": -1.0, "hp:eps/W": 0.0,
                      "init:g": 0.0, "hp:lr/g": 0.0, "hp:eps/g": -1.0, "hp:lr/b": 0.0, "hp:eps/b": -1.0,
                      "init:g2": 0.0, "hp:lr/g2": 0.0, "hp:eps/g2": -1.0, "hp:lr/b2": 0.0, "hp:eps/b2": -1.0}


def make_stopgrad_bias():
    """A ReLU network whose readout adds a bias under stop_gradient (HuggingFace BART's final logits bias),
    under Adam: the bias never learns, so its learning rate and epsilon change nothing. Each alone is an
    exact symmetry, and AutoP gives them no exponent (Result.unused), as for an input no instruction reads;
    the rest is muP."""

    def program_at(sizes):
        n, V, B = sizes["width"], 8, 4
        rng = np.random.default_rng(0)
        params = {"W1": rng.standard_normal((V, n)).astype(np.float32),
                  "W2": rng.standard_normal((n, V)).astype(np.float32), "fb": np.zeros(V, np.float32)}
        data = {"x": np.random.default_rng(1).standard_normal((B, V)).astype(np.float32),
                "y": np.random.default_rng(2).integers(0, V, (B,)).astype(np.int32)}
        hp = mlp.opt_hp(params, "adam")

        def fn(params, data, hp):
            def loss(p):
                logits = jax.nn.relu(data["x"] @ p["W1"]) @ p["W2"] + jax.lax.stop_gradient(p["fb"])
                logp = jax.nn.log_softmax(logits)
                return -jnp.mean(jnp.take_along_axis(logp, data["y"][:, None], -1))
            return loss(mlp.train(loss, params, "adam", hp))
        return fn, (params, data, hp)

    return program_at


EXPECTED_STOPGRAD = {"init:W1": 0.0, "hp:lr/W1": 0.0, "hp:eps/W1": -1.0, "init:W2": -1.0, "hp:lr/W2": -1.0,
                     "hp:eps/W2": 0.0, "hp:lr/fb": None, "hp:eps/fb": None}
