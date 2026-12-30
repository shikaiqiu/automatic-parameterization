"""Small pre-LN transformer: multi-head causal attention + MLP, scan over stacked layers,
embedding lookup, untied readout, cross-entropy. Plain JAX, no AutoP annotations."""
import jax
import jax.numpy as jnp
import numpy as np

from .mlp import eps_like_gradients, opt_hp, train


def ln(x):
    return x / jnp.sqrt(jnp.mean(x ** 2, -1, keepdims=True) + 1e-6)


def make(opt="adam", B=2, S=4, V=16, attn_scale="knob", gauge="absorbed", act="gelu",
         parallel=False):
    """Sizes: width D (= H * dh), heads H, depth L. sizes may give 'dh' (head dim) instead of D.
    attn_scale: 'knob' (hp['attn'] multiplies the logits), 'sqrt' (literal 1/sqrt(dh)).
    parallel: attention and the MLP read one normalization of the stream and add together (GPT-J, PaLM)."""
    f = jax.nn.gelu if act == "gelu" else jax.nn.relu

    def program_at(sizes):
        H = sizes.get("heads", 2)
        dh = sizes["dh"] if "dh" in sizes else sizes["width"] // H
        D = H * dh
        Fd = 4 * D
        L = sizes.get("depth", 2)
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"emb": g(V, D), "Wq": g(L, H, dh, D), "Wk": g(L, H, dh, D), "Wv": g(L, H, dh, D),
                  "Wo": g(L, D, H, dh), "W1": g(L, Fd, D), "W2": g(L, D, Fd), "Wout": g(V, D)}
        drng = np.random.default_rng(1)
        data = {"tok": drng.integers(0, V, (B, S)).astype(np.int32),
                "tgt": drng.integers(0, V, (B, S)).astype(np.int32)}
        hp = opt_hp(params, opt)
        if attn_scale == "knob":
            hp["attn"] = np.float32(1.0)
        if gauge == "mult":
            hp["mult"] = np.float32(1.0)
        mask = np.tril(np.ones((S, S), bool))

        def fn(params, data, hp):
            m = hp["mult"] if gauge == "mult" else 1.0
            a_s = hp["attn"] if attn_scale == "knob" else 1.0 / np.sqrt(dh)

            def block(x, w):
                wq, wk, wv, wo, w1, w2 = w
                hN = ln(x)
                q = jnp.einsum("bsd,hkd->bshk", hN, wq)
                k = jnp.einsum("bsd,hkd->bshk", hN, wk)
                v = jnp.einsum("bsd,hkd->bshk", hN, wv)
                s = jnp.einsum("bshk,bthk->bhst", q, k) * a_s
                s = jnp.where(mask, s, -1e9)
                a = jax.nn.softmax(s, axis=-1)
                o = jnp.einsum("bhst,bthk->bshk", a, v)
                if parallel:
                    return x + m * (jnp.einsum("bshk,dhk->bsd", o, wo) + f(hN @ w1.T) @ w2.T), None
                x = x + m * jnp.einsum("bshk,dhk->bsd", o, wo)
                x = x + m * (f(ln(x) @ w1.T) @ w2.T)
                return x, None

            def loss(p):
                x = p["emb"][data["tok"]]
                x, _ = jax.lax.scan(block, x, (p["Wq"], p["Wk"], p["Wv"], p["Wo"], p["W1"], p["W2"]))
                logits = ln(x) @ p["Wout"].T
                logp = jax.nn.log_softmax(logits, axis=-1)
                return -jnp.mean(jnp.take_along_axis(logp, data["tgt"][..., None], axis=-1))

            return loss(train(loss, params, opt, hp))

        return fn, (params, data, hp)

    return program_at


def expected_width(opt, attn_scale="knob"):
    """muP (TP5) with fixed H (head dim grows with D), no multipliers except the attention
    knob: hidden init D^-1/2, Adam LR D^-1, embedding init/LR D^0, readout init D^-1,
    attention logits 1/dh."""
    adam = opt in ("adam", "signsgd")
    e = {"init:emb": 0.0, "hp:lr/emb": 0.0 if adam else 1.0, "init:Wout": -1.0, "hp:lr/Wout": -1.0}
    for k in ("Wq", "Wk", "Wv", "Wo", "W1", "W2"):
        e[f"init:{k}"] = -0.5
        e[f"hp:lr/{k}"] = -1.0 if adam else 0.0
    if attn_scale == "knob":
        e["hp:attn"] = -1.0
    if opt == "adam":
        e.update(eps_like_gradients(e, expected_width("sgd", attn_scale)))
    return e


def expected_heads(opt):
    """H -> infinity at fixed head dim: D = H dh grows, so the matrices follow muP in D;
    the attention logits contract over the fixed head dim, so their scale is H^0."""
    e = expected_width(opt, attn_scale="knob")
    e["hp:attn"] = 0.0
    return e


def expected_depth(opt):
    """CompleteP (absorbed gauge): the residual-branch output matrices (Wo, W2) carry
    L^-1 in init and Adam LR; everything else is depth independent (SGD: branch-input
    matrices L^+1, outputs L^-1)."""
    return expected_depth_at(opt, 1.0)


def expected_depth_at(opt, a):
    """The branch multiplier L^-a absorbed into the branch outputs (Wo, W2): their init L^-a;
    branch inputs' LR L^(a-1) (Adam) or L^(2a-1) (SGD); branch outputs' LR L^-1 either way.
    a = 1 is CompleteP, a = 1/2 Depth-muP."""
    adam = opt in ("adam", "signsgd")
    e = {k: 0.0 for k in ("init:emb", "hp:lr/emb", "init:Wout", "hp:lr/Wout", "hp:attn")}
    for k in ("Wq", "Wk", "Wv", "W1"):
        e[f"init:{k}"] = 0.0
        e[f"hp:lr/{k}"] = (a - 1.0) if adam else (2 * a - 1.0)
    for k in ("Wo", "W2"):
        e[f"init:{k}"] = -a
        e[f"hp:lr/{k}"] = -1.0
    if opt == "adam":
        e.update(eps_like_gradients(e, expected_depth_at("sgd", a)))
    return e
