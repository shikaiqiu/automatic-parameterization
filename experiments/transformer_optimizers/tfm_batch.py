"""The batch size at a fixed budget of sequences for tfm's transformer, across optimizers as optax ships them.

program_at_for(opt) is AutoP's program over the batch size: sizes {"B", "T"}, T steps on fresh batches of B sequences,
each parameter's learning rate (and epsilon where the optimizer has one) and the optimizer's moment rates
r = 1 - beta (shared by every parameter, as one sets them in practice) as hyperparameters, and the loss on a held-out
batch. Solved with b = 1/B (base B = 8, T = 4, scaled B = 4, T = 8): an exponent e means b^e = B^-e.

run(...) sweeps the base learning rate at batch size B with budget // B steps: 'sp' holds every hyperparameter at its
value at the base batch size B0, 'autop' scales each by (B/B0)^-e.
"""
import jax
import jax.numpy as jnp
import numpy as np
import optax

import tfm

BATCH = {"B": 8}         # the batch size of the program being built (ADOPT's sample-count clipping reads it)

# per optimizer: its per-parameter extras with defaults, its shared rates with defaults, and the transformation
OPTS = {
    "adam": ({"eps": 1e-8}, {"r1": 0.1, "r2": 0.001},
             lambda lr, h, r: optax.adam(lr, b1=1.0 - r["r1"], b2=1.0 - r["r2"], eps=h["eps"])),
    # decoupled weight decay per parameter: optax adds wd * p to the update before the learning rate scales it
    "adamw": ({"eps": 1e-8, "wd": 0.1}, {"r1": 0.1, "r2": 0.001},
              lambda lr, h, r: optax.adamw(lr, b1=1.0 - r["r1"], b2=1.0 - r["r2"], eps=h["eps"],
                                           weight_decay=h["wd"])),
    "lion": ({}, {"r1": 0.1, "r2": 0.01},
             lambda lr, h, r: optax.lion(lr, b1=1.0 - r["r1"], b2=1.0 - r["r2"], weight_decay=0.0)),
    "lamb": ({"eps": 1e-6}, {"r1": 0.1, "r2": 0.001},
             lambda lr, h, r: optax.lamb(lr, b1=1.0 - r["r1"], b2=1.0 - r["r2"], eps=h["eps"])),
    "adopt": ({"eps": 1e-6}, {"r1": 0.1, "r2": 0.0001},
              lambda lr, h, r: optax.contrib.adopt(lr, b1=1.0 - r["r1"], b2=1.0 - r["r2"], eps=h["eps"])),
    "ademamix": ({"eps": 1e-8}, {"r1": 0.1, "r2": 0.001, "r3": 0.0001},
                 lambda lr, h, r: optax.contrib.ademamix(lr, b1=1.0 - r["r1"], b2=1.0 - r["r2"], b3=1.0 - r["r3"],
                                                        eps=h["eps"])),
    "sfadamw": ({"eps": 1e-8}, {"r1": 0.1, "r2": 0.001},
                lambda lr, h, r: optax.contrib.schedule_free_adamw(lr, b1=1.0 - r["r1"], b2=1.0 - r["r2"],
                                                                   eps=h["eps"])),
    # ADOPT whose clipping bound counts samples instead of steps, (t B)^(1/4): the same bound at every batch size
    # for the same number of samples seen (optax's default bound t^(1/4) counts steps)
    "adopt_sc": ({"eps": 1e-6}, {"r1": 0.1, "r2": 0.0001},
                 lambda lr, h, r: optax.contrib.adopt(lr, b1=1.0 - r["r1"], b2=1.0 - r["r2"], eps=h["eps"],
                                                      clip_value_fn=lambda s, B=BATCH["B"]: (s * B) ** 0.25)),
    "sgdm": ({}, {"r1": 0.1}, lambda lr, h, r: optax.sgd(lr, momentum=1.0 - r["r1"])),
    "adafactor": ({}, {}, lambda lr, h, r: optax.adafactor(lr, min_dim_size_to_factor=1)),
    "rmsprop": ({"eps": 1e-8}, {"r2": 0.1},
                lambda lr, h, r: optax.rmsprop(lr, decay=1.0 - r["r2"], eps=h["eps"])),
    # optimizers without an accepted batch-size rule: Adagrad with its initial accumulator as a hyperparameter,
    # NovoGrad (a second moment per layer, undamped momentum), and the running maxima of AMSGrad and Adamax
    "adagrad": ({"eps": 1e-7, "acc0": 0.1}, {},
                lambda lr, h, r: optax.adagrad(lr, initial_accumulator_value=h["acc0"], eps=h["eps"])),
    "novograd": ({"eps": 1e-8}, {"r1": 0.1, "r2": 0.75},
                 lambda lr, h, r: optax.novograd(lr, b1=1.0 - r["r1"], b2=1.0 - r["r2"], eps=h["eps"])),
    "amsgrad": ({"eps": 1e-8}, {"r1": 0.1, "r2": 0.001},
                lambda lr, h, r: optax.amsgrad(lr, b1=1.0 - r["r1"], b2=1.0 - r["r2"], eps=h["eps"])),
    "adamax": ({"eps": 1e-8}, {"r1": 0.1, "r2": 0.001},
               lambda lr, h, r: optax.adamax(lr, b1=1.0 - r["r1"], b2=1.0 - r["r2"], eps=h["eps"])),
    # Muon on the hidden matrices (momentum rate rm) and AdamW on the other parameters, decoupled weight decay on both
    "muon": ({"eps": 1e-8, "wd": 0.01}, {"rm": 0.05, "r1": 0.1, "r2": 0.001},
             lambda lr, h, r, k: optax.contrib.muon(lr, beta=1.0 - r["rm"], weight_decay=h["wd"]) if tfm.hidden(k)
             else optax.adamw(lr, b1=1.0 - r["r1"], b2=1.0 - r["r2"], eps=h["eps"], weight_decay=h["wd"])),
}
PER_PARAMETER = ("muon",)     # optimizers whose transformation depends on the parameter


def make_tx(opt, hp, params):
    extra, rates, build = OPTS[opt]
    key = (lambda k: (k,)) if opt in PER_PARAMETER else (lambda k: ())
    return optax.multi_transform({k: build(hp["lr"][k], {e: hp[e][k] for e in extra}, {q: hp[q] for q in rates},
                                           *key(k))
                                  for k in params}, {k: k for k in params})


def eval_params(opt, p, st):
    return tfm.eval_params("sfadamw" if opt == "sfadamw" else "", p, st)


def forward_onehot(p, tok):
    """tfm.forward with the tokens entering as one-hot rows times the embedding (the same function)."""
    x = jax.nn.one_hot(tok, tfm.V) @ p["emb"]
    return _forward_from(p, x, tok.shape)


def _forward_from(p, x, shape):
    Bn, S = shape
    n = p["emb"].shape[1]
    dh = n // tfm.H
    x = x + p["pos"][:S]
    mask = jnp.tril(jnp.ones((S, S), bool))
    for l in range(tfm.L):
        h = tfm.rms(x, p[f"b{l}.ln1"])
        q = (h @ p[f"b{l}.wq"].T).reshape(Bn, S, tfm.H, dh)
        k = (h @ p[f"b{l}.wk"].T).reshape(Bn, S, tfm.H, dh)
        v = (h @ p[f"b{l}.wv"].T).reshape(Bn, S, tfm.H, dh)
        s = jnp.einsum("bshd,bthd->bhst", q, k) / np.sqrt(dh)
        s = jnp.where(mask, s, -1e9)
        a = jax.nn.softmax(s, axis=-1)
        o = jnp.einsum("bhst,bthd->bshd", a, v).reshape(Bn, S, n)
        x = x + o @ p[f"b{l}.wo"].T
        h = tfm.rms(x, p[f"b{l}.ln2"])
        x = x + jax.nn.gelu(h @ p[f"b{l}.w1"].T) @ p[f"b{l}.w2"].T
    return tfm.rms(x, p["lnf"]) @ p["out"].T


def ce_onehot(logits, tgt):
    return -jnp.mean(jnp.sum(jax.nn.one_hot(tgt, tfm.V) * jax.nn.log_softmax(logits, -1), -1))


def program_at_for(opt, n=16, S=4, B_eval=2, onehot=False):
    extra, rates, _ = OPTS[opt]

    def program_at(sizes):
        B, T = sizes["B"], sizes["T"]
        BATCH["B"] = B
        params = tfm.init(n, np.random.default_rng(0), S)
        data = {"tok": np.random.default_rng(1).integers(0, tfm.V, (T, B, S + 1)).astype(np.int32),
                "eval": np.random.default_rng(2).integers(0, tfm.V, (B_eval, S + 1)).astype(np.int32)}
        hp = {"lr": {k: np.float32(1e-3) for k in params}}
        for e, v in extra.items():
            hp[e] = {k: np.float32(v) for k in params}
        for q in rates:
            hp[q] = np.float32(0.05)

        def fn(params, data, hp):
            BATCH["B"] = B                 # programs are built for both sizes before either is traced
            tx = make_tx(opt, hp, params)

            def loss(p, x):
                if onehot:
                    return ce_onehot(forward_onehot(p, x[:, :-1]), x[:, 1:])
                return tfm.ce(tfm.forward(p, x[:, :-1]), x[:, 1:])

            def step(carry, x):
                p, st = carry
                g = jax.grad(loss)(p, x)
                u, st = tx.update(g, st, p)
                return (optax.apply_updates(p, u), st), None
            (p, st), _ = jax.lax.scan(step, (params, tx.init(params)), data["tok"])
            return loss(eval_params(opt, p, st), data["eval"])
        return fn, (params, data, hp)
    return program_at


def run(opt, n, B, budget, rule, log2lr, seed, answer, B0=8, S=64):
    extra, rates, _ = OPTS[opt]
    BATCH["B"] = B
    T = budget // B
    s = B / B0
    sc = lambda key: s ** -answer.get(key, 0.0) if rule == "autop" else 1.0
    params = tfm.init(n, np.random.default_rng(seed), S)
    hp = {"lr": {k: np.float32(2.0 ** log2lr * sc(f"hp:lr/{k}")) for k in params}}
    for e, v in extra.items():
        hp[e] = {k: np.float32(v * sc(f"hp:{e}/{k}")) for k in params}
    for q, v in rates.items():
        hp[q] = np.float32(min(1.0, v * sc(f"hp:{q}")))
    tx = make_tx(opt, hp, params)
    p = {k: jnp.asarray(v) for k, v in params.items()}
    st = tx.init(p)

    def loss(p, x):
        return tfm.ce(tfm.forward(p, x[:, :-1]), x[:, 1:])

    @jax.jit
    def step(p, st, x):
        l, g = jax.value_and_grad(loss)(p, x)
        u, st = tx.update(g, st, p)
        return optax.apply_updates(p, u), st, l

    @jax.jit
    def evaluate(p, st, x):
        return loss(eval_params(opt, p, st), x)

    data = tfm.batches(1000 + seed, B, S)
    vx = jnp.asarray(tfm.val_set(S=S))
    for t in range(T):
        p, st, l = step(p, st, jnp.asarray(next(data)))
        if not np.isfinite(float(l)) or float(l) > 20:
            return {"val": float("nan"), "T": T, "rates": {q: float(hp[q]) for q in rates}}
    return {"val": float(evaluate(p, st, vx)), "T": T, "rates": {q: float(hp[q]) for q in rates}}
