"""LoRA finetuning of tfm's transformer over the adapter's rank r.

Every hidden matrix W of a frozen base model is adapted as W + (alpha / r) B A, A (r x fan_in) at random, B
(fan_out x r) at zero, the adapters trained with Adam, as LoRA writes it (Hu et al. 2021). AutoP's program
(program_at_for) scales the rank at a fixed width; its hyperparameters are alpha, each adapter's learning rate and
epsilon, and A's initialization. The experiment (run) finetunes a base model pretrained on character-level
OpenWebText on Python source code, the same characters in another domain.
"""
import glob
import os

import jax
import jax.numpy as jnp
import numpy as np
import optax

import tfm

TARGET = ("wq", "wk", "wv", "wo", "w1", "w2")


def adapters(base, r, rng, a_std=None):
    """A at random (std 1/sqrt(fan_in) unless given), B at zero, for every hidden matrix of the base."""
    out = {}
    for k, W in base.items():
        if k.split(".")[-1] in TARGET:
            fo, fi = W.shape
            out[f"{k}.A"] = (rng.standard_normal((r, fi)) * (fi ** -0.5 if a_std is None else a_std)).astype(np.float32)
            out[f"{k}.B"] = np.zeros((fo, r), np.float32)
    return out


def merged(base, ad, alpha, r):
    p = dict(base)
    for k in base:
        if f"{k}.A" in ad:
            p[k] = base[k] + (alpha / r) * (ad[f"{k}.B"] @ ad[f"{k}.A"])
    return p


def forward_lora(base, ad, alpha, r, tok):
    """The adapted model, applying each adapter to its input as LoRA does (x A^T B^T), never forming B A."""
    Bn, S = tok.shape
    n = base["emb"].shape[1]
    dh = n // tfm.H

    def lin(x, k):
        y = x @ base[k].T
        if f"{k}.A" in ad:
            y = y + (alpha / r) * ((x @ ad[f"{k}.A"].T) @ ad[f"{k}.B"].T)
        return y
    x = base["emb"][tok] + base["pos"][:S]
    mask = jnp.tril(jnp.ones((S, S), bool))
    for l in range(tfm.L):
        h = tfm.rms(x, base[f"b{l}.ln1"])
        q = lin(h, f"b{l}.wq").reshape(Bn, S, tfm.H, dh)
        k = lin(h, f"b{l}.wk").reshape(Bn, S, tfm.H, dh)
        v = lin(h, f"b{l}.wv").reshape(Bn, S, tfm.H, dh)
        s = jnp.einsum("bshd,bthd->bhst", q, k) / np.sqrt(dh)
        s = jnp.where(mask, s, -1e9)
        a = jax.nn.softmax(s, axis=-1)
        o = jnp.einsum("bhst,bthd->bshd", a, v).reshape(Bn, S, n)
        x = x + lin(o, f"b{l}.wo")
        h = tfm.rms(x, base[f"b{l}.ln2"])
        x = x + lin(jax.nn.gelu(lin(h, f"b{l}.w1")), f"b{l}.w2")
    return tfm.rms(x, base["lnf"]) @ base["out"].T


def make_tx(hp, ad, opt="adam"):
    if opt == "sgd":
        return optax.multi_transform({k: optax.sgd(hp["lr"][k], momentum=0.9) for k in ad}, {k: k for k in ad})
    return optax.multi_transform({k: optax.adam(hp["lr"][k], eps=hp["eps"][k]) for k in ad}, {k: k for k in ad})


def program_at_for(n=16, B=2, S=4, steps=4, opt="adam"):
    def program_at(sizes):
        r = sizes["rank"]
        rng = np.random.default_rng(0)
        base = tfm.init(sizes.get("width", n), rng, S)
        ad = adapters(base, r, rng)
        params = {**base, **ad}                  # the base enters as parameters that are never trained
        data = {"tok": np.random.default_rng(1).integers(0, tfm.V, (B, S + 1)).astype(np.int32)}
        hp = {"lr": {k: np.float32(1e-3) for k in ad}, "alpha": np.float32(1.0)}
        if opt == "adam":
            hp["eps"] = {k: np.float32(1e-8) for k in ad}

        def fn(params, data, hp):
            base_ = {k: v for k, v in params.items() if k not in ad}
            ad0 = {k: params[k] for k in ad}
            tx = make_tx(hp, ad0, opt)

            def loss(a):
                return tfm.ce(forward_lora(base_, a, hp["alpha"], r, data["tok"][:, :-1]), data["tok"][:, 1:])

            def step(carry, _):
                a, st = carry
                g = jax.grad(loss)(a)
                u, st = tx.update(g, st, a)
                return (optax.apply_updates(a, u), st), None
            (a, st), _ = jax.lax.scan(step, (ad0, tx.init(ad0)), jnp.arange(steps))
            return loss(a)
        return fn, (params, data, hp)
    return program_at


# ------------------------------------------------------------------------------------------- finetuning on code
def code_corpus(path="/usr/lib/python3.10"):
    """Python's standard library source, encoded as the open dataset encodes text (printable ASCII c as ord(c) - 31,
    a newline as 0), split into a training and a validation part by file."""
    files = sorted(glob.glob(os.path.join(path, "**", "*.py"), recursive=True))
    enc = np.full(256, 255, np.int32)
    for c in range(32, 127):
        enc[c] = c - 31
    enc[10] = 0
    parts = []
    for f in files:
        b = np.frombuffer(open(f, "rb").read().replace(b"\t", b"    "), np.uint8)
        e = enc[b]
        parts.append(e[e != 255].astype(np.uint8))
    k = int(len(parts) * 0.9)
    return np.concatenate(parts[:k]), np.concatenate(parts[k:])


def run(base, rule, r, log2lr, seed, answer, r0=8, alpha0=8.0, steps=500, B=16, S=64, corpus=None):
    """Finetune the adapters at rank r: 'lora' (alpha fixed, scale alpha / r), 'rslora' (scale alpha / sqrt(r),
    Kalajdzievski 2023), 'autop' (AutoP's exponents from rank r0 for alpha, each adapter's learning rate and epsilon
    and A's initialization). The base learning rate 2^log2lr is the rate at rank r0."""
    s = r / r0
    ex = (lambda key: answer.get(key, 0.0)) if rule == "autop" else (lambda key: 0.0)
    rng = np.random.default_rng(seed)
    fi = {k: base[k].shape[1] for k in base if k.split(".")[-1] in TARGET}
    ad = adapters(base, r, rng)
    for k in list(ad):
        if k.endswith(".A"):
            ad[k] = (ad[k] * s ** ex(f"init:{k}")).astype(np.float32)
    alpha = alpha0 * s ** ex("hp:alpha")
    if rule == "rslora":
        alpha = alpha0 * s ** 0.5                 # alpha / r = alpha0 / (r0^0.5 r^0.5) up to the base's constant
    hp = {"lr": {k: np.float32(2.0 ** log2lr * s ** ex(f"hp:lr/{k}")) for k in ad},
          "eps": {k: np.float32(1e-8 * s ** ex(f"hp:eps/{k}")) for k in ad}}
    tx = make_tx(hp, ad)
    a = {k: jnp.asarray(v) for k, v in ad.items()}
    st = tx.init(a)
    base_j = {k: jnp.asarray(v) for k, v in base.items()}

    def loss(a, x):
        return tfm.ce(forward_lora(base_j, a, alpha, r, x[:, :-1]), x[:, 1:])

    @jax.jit
    def step(a, st, x):
        l, g = jax.value_and_grad(loss)(a, x)
        u, st = tx.update(g, st, a)
        return optax.apply_updates(a, u), st, l

    evaluate = jax.jit(loss)
    train, val = corpus
    drng = np.random.default_rng(1000 + seed)
    vstart = np.random.default_rng(5).integers(0, len(val) - S - 2, 64)
    vx = jnp.asarray(np.stack([val[i:i + S + 1] for i in vstart]).astype(np.int32))
    l0 = float(evaluate(a, vx))
    for t in range(steps):
        idx = drng.integers(0, len(train) - S - 2, B)
        x = np.stack([train[i:i + S + 1] for i in idx]).astype(np.int32)
        a, st, l = step(a, st, jnp.asarray(x))
        if not np.isfinite(float(l)):
            return {"val": float("nan"), "val0": l0}
    return {"val": float(evaluate(a, vx)), "val0": l0}
