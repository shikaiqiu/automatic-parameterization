"""Fused projections, as GPT-2, nanoGPT and LLaMA-style code write them: one matrix computes several
projections and the program splits its output into equal blocks (unfuse.py).

make_attn: a pre-LN block whose attention computes Q, K and V with one matrix (and one bias) and splits
them, GPT-2's layout and its 1/sqrt(head dim) on the logits, then a GELU MLP, a final LN and a readout,
trained with Adam over the width at a fixed number of heads. With Q and K in one matrix the n^-1/2 that
muP's 1/d puts on the logits cannot come from the key projection alone: the fused projection sits
n^-1/4 below muP (initialization n^-3/4, rate n^-5/4, its bias's rate n^-1/4) and, since V shrinks with
it, the attention's output projection n^1/4 above (initialization n^-1/4, rate n^-3/4).

make_glu: a residual SwiGLU block whose gate and value are one matrix split in two (LLaMA's fused
gate/up), with Adam over the width: muP, the fused matrix as a hidden layer. Read as one vector, the
gate and the value multiply into silu(z) z, which has a mean, and the down projection came out n^-1/2
too small."""
import jax
import jax.numpy as jnp
import numpy as np

from .mlp import opt_hp, train


def _ln(x, g, b):
    mu = jnp.mean(x, -1, keepdims=True)
    var = jnp.mean((x - mu) ** 2, -1, keepdims=True)
    return (x - mu) * jax.lax.rsqrt(var + 1e-5) * g + b


def make_attn(opt="adam", V=16, S=4, B=2, H=2, scale="sqrt", G=None, layout="blocks"):
    """scale: 'sqrt' (GPT-2's q . k / sqrt(head dim)) or 'inv' (muP's q . k / head dim). G: the number of
    key and value heads (grouped-query attention: K and V are G/H as wide as Q, cut unequally from the one
    matrix, and each is shared by H/G query heads); None for H. layout: 'blocks' (Q, K and V each contiguous,
    as GPT-2), 'interleaved' (each head's q, k and v side by side, as GPT-NeoX: reshaped to (heads, 3 head
    dim) and split) or 'bloom' (the same order, reshaped to (heads, 3, head dim) and indexed)."""
    G = G or H

    def program_at(sizes):
        n = sizes["width"]
        dh = n // H
        nk = G * dh
        rng = np.random.default_rng(0)
        g = lambda *s: (0.02 * rng.standard_normal(s)).astype(np.float32)
        z = lambda *s: np.zeros(s, np.float32)
        o = lambda *s: np.ones(s, np.float32)
        params = {"wte": g(V, n), "wpe": g(S, n), "ln1_g": o(n), "ln1_b": z(n), "c_attn": g(n + 2 * nk, n),
                  "c_attn_b": z(n + 2 * nk), "c_proj": g(n, n), "c_proj_b": z(n), "ln2_g": o(n), "ln2_b": z(n),
                  "c_fc": g(4 * n, n), "c_fc_b": z(4 * n), "c_proj2": g(n, 4 * n), "c_proj2_b": z(n),
                  "lnf_g": o(n), "lnf_b": z(n), "lm_head": g(V, n)}
        drng = np.random.default_rng(1)
        tok = drng.integers(0, V, (B, S + 1)).astype(np.int32)
        hp = opt_hp(params, opt)
        mask = np.tril(np.ones((S, S), bool))

        def fn(params, data, hp):
            def loss(p):
                x = p["wte"][data["tok"][:, :-1]] + p["wpe"][None]
                h = _ln(x, p["ln1_g"], p["ln1_b"])
                qkv = h @ p["c_attn"].T + p["c_attn_b"]
                if layout == "interleaved":
                    q, k, v = jnp.split(qkv.reshape(B, S, H, 3 * dh), 3, axis=-1)
                elif layout == "bloom":
                    y = qkv.reshape(B, S, H, 3, dh)
                    q, k, v = y[..., 0, :], y[..., 1, :], y[..., 2, :]
                else:
                    q, k, v = jnp.split(qkv, [n, n + nk], axis=-1)
                    q = q.reshape(B, S, H, dh)
                    k, v = (jnp.repeat(t.reshape(B, S, G, dh), H // G, axis=2) for t in (k, v))
                s = jnp.einsum("bqhd,bkhd->bhqk", q / np.float32(np.sqrt(dh) if scale == "sqrt" else dh), k)
                s = jnp.where(mask, s, jnp.finfo(s.dtype).min)
                a = jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(s, -1), v).reshape(B, S, n)
                x = x + a @ p["c_proj"].T + p["c_proj_b"]
                h = _ln(x, p["ln2_g"], p["ln2_b"])
                x = x + jax.nn.gelu(h @ p["c_fc"].T + p["c_fc_b"], approximate=True) @ p["c_proj2"].T + p["c_proj2_b"]
                logits = _ln(x, p["lnf_g"], p["lnf_b"]) @ p["lm_head"].T
                logp = jax.nn.log_softmax(logits)
                return -jnp.mean(jnp.take_along_axis(logp, data["tok"][:, 1:, None], -1))
            return loss(train(loss, params, opt, hp))
        return fn, (params, {"tok": tok}, hp)
    return program_at


_EPS_MUP = {**{f"hp:eps/{k}": -1.0 for k in ("wte", "wpe", "ln1_g", "ln1_b", "c_attn", "c_attn_b", "c_proj", "c_proj_b",
                                             "ln2_g", "ln2_b", "c_fc", "c_fc_b", "c_proj2", "c_proj2_b", "lnf_g",
                                             "lnf_b")}, "hp:eps/lm_head": 0.0}

EXPECTED_ATTN_INV = {**_EPS_MUP, "init:wte": 0.0, "init:wpe": 0.0, "init:ln1_g": 0.0, "init:c_attn": -0.5,
                     "init:c_proj": -0.5, "init:ln2_g": 0.0, "init:c_fc": -0.5, "init:c_proj2": -0.5, "init:lnf_g": 0.0,
                     "init:lm_head": -1.0, "hp:lr/wte": 0.0, "hp:lr/wpe": 0.0, "hp:lr/ln1_g": 0.0, "hp:lr/ln1_b": 0.0,
                     "hp:lr/c_attn": -1.0, "hp:lr/c_attn_b": 0.0, "hp:lr/c_proj": -1.0, "hp:lr/c_proj_b": 0.0,
                     "hp:lr/ln2_g": 0.0, "hp:lr/ln2_b": 0.0, "hp:lr/c_fc": -1.0, "hp:lr/c_fc_b": 0.0,
                     "hp:lr/c_proj2": -1.0, "hp:lr/c_proj2_b": 0.0, "hp:lr/lnf_g": 0.0, "hp:lr/lnf_b": 0.0,
                     "hp:lr/lm_head": -1.0}


EXPECTED_ATTN = {**_EPS_MUP, "hp:eps/c_attn": -0.75, "hp:eps/c_attn_b": -0.75, "hp:eps/c_proj": -1.25, "init:wte": 0.0,
                 "init:wpe": 0.0, "init:ln1_g": 0.0, "init:c_attn": -0.75, "init:c_proj": -0.25, "init:ln2_g": 0.0,
                 "init:c_fc": -0.5, "init:c_proj2": -0.5, "init:lnf_g": 0.0, "init:lm_head": -1.0, "hp:lr/wte": 0.0,
                 "hp:lr/wpe": 0.0, "hp:lr/ln1_g": 0.0, "hp:lr/ln1_b": 0.0, "hp:lr/c_attn": -1.25,
                 "hp:lr/c_attn_b": -0.25, "hp:lr/c_proj": -0.75, "hp:lr/c_proj_b": 0.0, "hp:lr/ln2_g": 0.0,
                 "hp:lr/ln2_b": 0.0, "hp:lr/c_fc": -1.0, "hp:lr/c_fc_b": 0.0, "hp:lr/c_proj2": -1.0,
                 "hp:lr/c_proj2_b": 0.0, "hp:lr/lnf_g": 0.0, "hp:lr/lnf_b": 0.0, "hp:lr/lm_head": -1.0}


def make_glu(opt="adam", V=8, B=4):
    def program_at(sizes):
        n = sizes["width"]
        F = 2 * n
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"emb": g(V, n), "W_gu": g(2 * F, n), "W_down": g(n, F), "wout": g(V, n)}
        drng = np.random.default_rng(1)
        data = {"tok": drng.integers(0, V, (B,)).astype(np.int32), "tgt": drng.integers(0, V, (B,)).astype(np.int32)}
        hp = opt_hp(params, opt)

        def fn(params, data, hp):
            def loss(p):
                x = p["emb"][data["tok"]]
                h = x / jnp.sqrt(jnp.mean(x ** 2, -1, keepdims=True) + 1e-6)
                gate, up = jnp.split(h @ p["W_gu"].T, 2, axis=-1)
                x = x + (jax.nn.silu(gate) * up) @ p["W_down"].T
                h = x / jnp.sqrt(jnp.mean(x ** 2, -1, keepdims=True) + 1e-6)
                logp = jax.nn.log_softmax(h @ p["wout"].T, -1)
                return -jnp.mean(jnp.take_along_axis(logp, data["tgt"][:, None], -1))
            return loss(train(loss, params, opt, hp))
        return fn, (params, data, hp)
    return program_at


EXPECTED_GLU = {"hp:eps/emb": -1.0, "hp:eps/W_gu": -1.0, "hp:eps/W_down": -1.0, "hp:eps/wout": 0.0, "init:emb": 0.0,
                "init:W_gu": -0.5, "init:W_down": -0.5, "init:wout": -1.0, "hp:lr/emb": 0.0, "hp:lr/W_gu": -1.0,
                "hp:lr/W_down": -1.0, "hp:lr/wout": -1.0}
