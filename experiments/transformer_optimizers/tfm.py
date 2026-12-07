"""A small pre-LN transformer in plain JAX, trained on character-level OpenWebText with optax's optimizers as they
ship, for learning-rate transfer across the width.

program_at_for(opt) is the training program AutoP reads: the model at a width, a few steps of the optimizer (its own
optax code, one instance per parameter so that each parameter has its own learning rate and other hyperparameters as
inputs), and the loss after them. run(...) trains the same model on real text under either rule:

  'sp'    : standard practice: every matrix N(0, 1/fan_in), the token and position embeddings N(0, 1), gains at one,
            and one learning rate for every parameter, the optimizer's other hyperparameters at their defaults;
  'autop' : AutoP's answer from the base width n0: each parameter drawn at the base width's scale times (n/n0)^e,
            each learning rate (and epsilon, weight decay, ...) at its base value times (n/n0)^e.

The two rules coincide at the base width.
"""
import os

import jax
import jax.numpy as jnp
import numpy as np
import optax

import matrix_opts

V = 128          # characters of the open dataset (values below 128)
H = 4            # heads, a fixed count: the head dimension grows with the width
L = 2            # blocks
HIDDEN = ("wq", "wk", "wv", "wo", "w1", "w2")


def init(n, rng, S):
    """Standard practice at width n."""
    g = lambda *shape, std=1.0: (rng.standard_normal(shape) * std).astype(np.float32)
    p = {"emb": g(V, n), "pos": g(S, n)}
    for l in range(L):
        p[f"b{l}.ln1"] = np.ones(n, np.float32)
        for w in ("wq", "wk", "wv", "wo"):
            p[f"b{l}.{w}"] = g(n, n, std=n ** -0.5)
        p[f"b{l}.ln2"] = np.ones(n, np.float32)
        p[f"b{l}.w1"] = g(4 * n, n, std=n ** -0.5)
        p[f"b{l}.w2"] = g(n, 4 * n, std=(4 * n) ** -0.5)
    p["lnf"] = np.ones(n, np.float32)
    p["out"] = g(V, n, std=n ** -0.5)
    return p


def sp_std(k, n):
    """The standard-practice scale of parameter k at width n (None for a gain, which starts at one)."""
    w = k.split(".")[-1]
    if w in ("emb", "pos"):
        return 1.0
    if w in ("ln1", "ln2", "lnf"):
        return None
    if w == "w2":
        return (4 * n) ** -0.5
    return n ** -0.5


def rms(x, g):
    return x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6) * g


def forward(p, tok):
    Bn, S = tok.shape
    n = p["emb"].shape[1]
    dh = n // H
    x = p["emb"][tok] + p["pos"][:S]
    mask = jnp.tril(jnp.ones((S, S), bool))
    for l in range(L):
        h = rms(x, p[f"b{l}.ln1"])
        q = (h @ p[f"b{l}.wq"].T).reshape(Bn, S, H, dh)
        k = (h @ p[f"b{l}.wk"].T).reshape(Bn, S, H, dh)
        v = (h @ p[f"b{l}.wv"].T).reshape(Bn, S, H, dh)
        s = jnp.einsum("bshd,bthd->bhst", q, k) / np.sqrt(dh)
        s = jnp.where(mask, s, -1e9)
        a = jax.nn.softmax(s, axis=-1)
        o = jnp.einsum("bhst,bthd->bshd", a, v).reshape(Bn, S, n)
        x = x + o @ p[f"b{l}.wo"].T
        h = rms(x, p[f"b{l}.ln2"])
        x = x + jax.nn.gelu(h @ p[f"b{l}.w1"].T) @ p[f"b{l}.w2"].T
    return rms(x, p["lnf"]) @ p["out"].T


def ce(logits, tgt):
    return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(logits, -1), tgt[..., None], -1))


def hidden(k):
    return k.split(".")[-1] in HIDDEN


# each optimizer: its hyperparameters per parameter (name -> default value) besides the learning rate, and its
# optax transformation for one parameter given that parameter's hyperparameters
OPTS = {
    "adam": ({"eps": 1e-8}, lambda k, lr, h: optax.adam(lr, eps=h["eps"])),
    # decoupled weight decay (optax's: the update adds wd * p before the learning rate scales it), every parameter
    "adamw": ({"eps": 1e-8, "wd": 0.1}, lambda k, lr, h: optax.adamw(lr, eps=h["eps"], weight_decay=h["wd"])),
    "sgdm": ({}, lambda k, lr, h: optax.sgd(lr, momentum=0.9)),
    "lion": ({"wd": 1e-3}, lambda k, lr, h: optax.lion(lr, weight_decay=h["wd"])),
    # factored second moments for every matrix: the default threshold (128) would switch factoring on midway
    # through the width sweep (and never in AutoP's traces)
    "adafactor": ({}, lambda k, lr, h: optax.adafactor(lr, min_dim_size_to_factor=1)),
    "lamb": ({"eps": 1e-6}, lambda k, lr, h: optax.lamb(lr, eps=h["eps"])),
    "rmsprop": ({"eps": 1e-8}, lambda k, lr, h: optax.rmsprop(lr, eps=h["eps"])),
    "adagrad": ({"acc": 0.1}, lambda k, lr, h: optax.adagrad(lr, initial_accumulator_value=h["acc"])),
    "ademamix": ({"eps": 1e-8}, lambda k, lr, h: optax.contrib.ademamix(lr, eps=h["eps"])),
    "adopt": ({"eps": 1e-6}, lambda k, lr, h: optax.contrib.adopt(lr, eps=h["eps"])),
    "sfadamw": ({"eps": 1e-8}, lambda k, lr, h: optax.contrib.schedule_free_adamw(lr, eps=h["eps"])),
    "prodigy": ({"d0": 1e-6}, lambda k, lr, h: optax.contrib.prodigy(lr, estim_lr0=h["d0"])),
    # Prodigy with its epsilon per parameter too, as Adam's (the term d eps it adds beside sqrt(v) is balanced per
    # layer)
    "prodigy_e": ({"d0": 1e-6, "eps": 1e-8},
                  lambda k, lr, h: optax.contrib.prodigy(lr, estim_lr0=h["d0"], eps=h["eps"])),
    # parameter-free: the learning rate a multiplier (1 by default), DoWG's initial squared distance and DoG's
    # relative initial step per parameter
    "dowg": ({"d2": 1e-6}, lambda k, lr, h: optax.contrib.dowg(lr, init_estim_sq_dist=h["d2"])),
    "dog": ({"r": 1e-4}, lambda k, lr, h: optax.contrib.dog(lr, init_step=("heuristic", h["r"]))),
    # Muon on the hidden matrices, Adam on the embeddings, the gains and the readout (the usual recipe)
    "muon": ({"eps": 1e-8}, lambda k, lr, h: optax.contrib.muon(lr) if hidden(k) else optax.adam(lr, eps=h["eps"])),
    # matrix optimizers (matrix_opts.py) on the hidden matrices, Adam on the rest
    # (Shampoo's epsilon is added to the eigenvalues of its preconditioners, of the size of a squared gradient)
    "shampoo": ({"eps": lambda k, p: SHAMPOO_EPS if hidden(k) else 1e-8},
                lambda k, lr, h: matrix_opts.shampoo(lr, h["eps"]) if hidden(k) else optax.adam(lr, eps=h["eps"])),
    # (SOAP's epsilon is added to the root of the second moment of the rotated gradient)
    "soap": ({"eps": lambda k, p: SOAP_EPS if hidden(k) else 1e-8},
             lambda k, lr, h: matrix_opts.soap(lr, h["eps"]) if hidden(k) else optax.adam(lr, eps=h["eps"])),
    "normuon": ({"eps": 1e-8},
                lambda k, lr, h: matrix_opts.normuon(lr, h["eps"]) if hidden(k) else optax.adam(lr, eps=h["eps"])),
    # Hyperball around Adam and around Muon: the radius R of each hidden matrix is a hyperparameter, by default the
    # matrix's Frobenius norm at initialization
    "adamh": ({"eps": 1e-8, "R": lambda k, p: float(np.linalg.norm(p))},
              lambda k, lr, h: matrix_opts.hyperball(lr, h["R"], optax.scale_by_adam(eps=h["eps"])) if hidden(k)
              else optax.adam(lr, eps=h["eps"])),
    "muonh": ({"eps": 1e-8, "R": lambda k, p: float(np.linalg.norm(p))},
              lambda k, lr, h: matrix_opts.hyperball(lr, h["R"], optax.contrib.scale_by_muon()) if hidden(k)
              else optax.adam(lr, eps=h["eps"])),
}
REFRESHED = ("shampoo", "soap")     # optimizers whose update takes `refresh` (matrix_opts.py)
SHAMPOO_EPS = float(os.environ.get("SHAMPOO_EPS", 1e-6))
SOAP_EPS = float(os.environ.get("SOAP_EPS", 1e-8))


def hp_names(opt, k):
    """The hyperparameters parameter k has under opt, besides its learning rate: Adam's epsilon wherever Adam or an
    optimizer with an epsilon of its own runs (Muon's hidden matrices have none), a radius on Hyperball's matrices."""
    extra, _ = OPTS[opt]
    if hidden(k):
        return [name for name in extra if not (name == "eps" and opt in ("muon", "muonh"))]
    return [name for name in extra if name != "R"]


def default(opt, name, k, p):
    """The default of hyperparameter `name` for parameter k with initial value p (a constant, or a function of both)."""
    val = OPTS[opt][0][name]
    return val(k, p) if callable(val) else val


def make_hp(opt, params, lr=1e-3):
    extra, _ = OPTS[opt]
    hp = {"lr": {k: np.float32(lr) for k in params}}
    for name in extra:
        ks = [k for k in params if name in hp_names(opt, k)]
        if ks:
            hp[name] = {k: np.float32(default(opt, name, k, params[k])) for k in ks}
    return hp


def make_tx(opt, hp, params, decay_steps=None):
    """decay_steps: the learning rate decays linearly to zero over that many steps (a constant rate without it)."""
    _, build = OPTS[opt]
    lr = (lambda k: hp["lr"][k]) if decay_steps is None else \
        (lambda k: optax.linear_schedule(hp["lr"][k], 0.0, decay_steps))
    tx = {k: build(k, lr(k), {name: hp[name][k] for name in hp if name != "lr" and k in hp[name]})
          for k in params}
    return optax.multi_transform(tx, {k: k for k in params})


def eval_params(opt, p, st):
    """The parameters to evaluate: schedule-free AdamW evaluates at its averaged sequence x, not at y."""
    if opt != "sfadamw":
        return p
    out = {}
    for k in p:
        inner = st.inner_states[k].inner_state
        b1, z = inner.b1, inner.z[k]
        out[k] = (p[k] - (1.0 - b1) * z) / b1
    return out


def program_at_for(opt, B=2, S=4, steps=4):
    """AutoP's program over the width: the model, `steps` steps of the optimizer on one batch, the loss after them."""
    def program_at(sizes):
        n = sizes["width"]
        params = init(n, np.random.default_rng(0), S)
        data = {"tok": np.random.default_rng(1).integers(0, V, (B, S + 1)).astype(np.int32)}
        hp = make_hp(opt, params)

        def fn(params, data, hp):
            tx = make_tx(opt, hp, params)

            def loss(p):
                return ce(forward(p, data["tok"][:, :-1]), data["tok"][:, 1:])

            def step(carry, _):
                p, st = carry
                g = jax.grad(loss)(p)
                u, st = tx.update(g, st, p)
                return (optax.apply_updates(p, u), st), None
            (p, st), _ = jax.lax.scan(step, (params, tx.init(params)), jnp.arange(steps))
            return loss(eval_params(opt, p, st))
        return fn, (params, data, hp)
    return program_at


# ----------------------------------------------------------------------------------------------- training on text
DATA = os.environ.get("OPEN_DATA", os.path.expanduser("~/data/open"))   # train.bin, val.bin: uint8 character codes


def batches(seed, B, S, split="train"):
    data = np.memmap(os.path.join(DATA, f"{split}.bin"), dtype=np.uint8, mode="r")
    rng = np.random.default_rng(seed)
    hi = len(data) - S - 2
    while True:
        start = rng.integers(0, hi, B)
        yield np.stack([np.asarray(data[s:s + S + 1]) for s in start]).astype(np.int32)


def val_set(B=64, S=64):
    data = np.memmap(os.path.join(DATA, "val.bin"), dtype=np.uint8, mode="r")
    rng = np.random.default_rng(12345)
    start = rng.integers(0, len(data) - S - 2, B)
    return np.stack([np.asarray(data[s:s + S + 1]) for s in start]).astype(np.int32)


def run(opt, n, rule, log2lr, seed, answer=None, n0=64, steps=1000, B=16, S=64, log_every=100, base_hp=None,
        fixed=(), data_seed=None, decay=False):
    """Train at width n under rule 'sp' or 'autop' (answer: AutoP's exponents) with base learning rate 2^log2lr.
    base_hp: base values of other hyperparameters (the optimizer's defaults otherwise); fixed: hyperparameters held
    at their base value at every width under 'autop' (the usual practice for that one hyperparameter).
    Returns a dict with the final validation loss, the mean training loss over the last 50 steps and the curve."""
    r = n / n0
    rng = np.random.default_rng(seed)
    params = init(n, rng, S)
    # a default that depends on the parameter (Hyperball's radius) is read from the standard initialization, at this
    # width under 'sp' and at the base width under 'autop'
    at = init(n0, np.random.default_rng(seed), S) if rule == "autop" else dict(params)
    if rule == "autop":
        for k, v in params.items():
            e = answer.get(f"init:{k}")
            if e is None:
                continue
            std = sp_std(k, n0)
            params[k] = (v * r ** e if std is None else
                         (v / sp_std(k, n)) * std * r ** e).astype(np.float32)
    hp = make_hp(opt, params, lr=2.0 ** log2lr)
    for name in hp:
        for k in hp[name]:
            base = 2.0 ** log2lr if name == "lr" else (base_hp or {}).get(name, default(opt, name, k, at[k]))
            e = answer.get(f"hp:{name}/{k}", 0.0) if rule == "autop" and name not in fixed else 0.0
            hp[name][k] = np.float32(base * r ** e)
    tx = make_tx(opt, hp, params, decay_steps=steps if decay else None)
    p = {k: jnp.asarray(v) for k, v in params.items()}
    st = tx.init(p)

    def loss(p, x):
        return ce(forward(p, x[:, :-1]), x[:, 1:])

    @jax.jit
    def step(p, st, x):
        l, g = jax.value_and_grad(loss)(p, x)
        u, st = tx.update(g, st, p)                 # (Shampoo and SOAP refresh their eigendecompositions every step)
        return optax.apply_updates(p, u), st, l

    @jax.jit
    def evaluate(p, st, x):
        return loss(eval_params(opt, p, st), x)

    data = batches(1000 + (seed if data_seed is None else data_seed), B, S)
    vx = jnp.asarray(val_set(S=S))
    losses, curve = [], []
    for t in range(steps):
        p, st, l = step(p, st, jnp.asarray(next(data)))
        l = float(l)
        losses.append(l)
        if not np.isfinite(l) or l > 20:
            return {"val": float("nan"), "train": float("nan"), "curve": curve, "diverged_at": t}
        if (t + 1) % log_every == 0:
            curve.append((t + 1, float(evaluate(p, st, vx))))
    return {"val": float(evaluate(p, st, vx)), "train": float(np.mean(losses[-50:])), "curve": curve}
