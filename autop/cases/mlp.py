"""MLP width scaling. Plain JAX training loop, nothing AutoP-specific in the program."""
import jax
import jax.numpy as jnp
import numpy as np

ACTS = {"relu": jax.nn.relu, "tanh": jnp.tanh, "linear": lambda x: x, "hardtanh": lambda x: jnp.clip(x, -1.0, 1.0)}


def newton_schulz(G, steps=5):
    """Muon's orthogonalization (quintic Newton-Schulz), no epsilon in the normalization."""
    a, b, c = 3.4445, -4.7750, 2.0315
    tr = G.shape[0] > G.shape[1]
    X = G.T if tr else G
    X = X / jnp.sqrt(jnp.sum(X ** 2))
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if tr else X


STEPS = 4       # training steps a test program traces: AutoP judges training at its steady state, which the
                # calculus reaches by repeating the traced loop's step


def train(loss, params, opt, hp, steps=STEPS, aux=False):
    """The training loop: a scan of `steps` updates of `opt` on `loss` from `params`. aux: the gradient taken as
    jax.value_and_grad(..., has_aux=True) with an auxiliary output, as Flax and optax code often takes it."""
    p = params
    if opt in ("shampoo", "soap"):
        # matrix preconditioners: L, R (moving averages of G G^T, G^T G) and Adam's moments; a
        # vector is a 1 x n matrix
        def _st(v):
            a, b = (v.shape if v.ndim == 2 else (1, v.shape[0]))
            z = jnp.zeros((a, b), v.dtype)
            return (jnp.zeros((a, a), v.dtype), jnp.zeros((b, b), v.dtype), z, z)
        state = {k: _st(v) for k, v in p.items()}
    else:
        state = {k: (jnp.zeros_like(v), jnp.zeros_like(v)) for k, v in p.items()}
    def autop_train_step(carry, t):
        p, state = carry
        g = jax.value_and_grad(lambda q: (loss(q), 0.0), has_aux=True)(p)[1] if aux else jax.grad(loss)(p)
        p2, s2 = opt_update(opt, p, g, state, hp, t)
        return (p2, {k: s2.get(k, state[k]) for k in state}), None
    # the step jitted, as a program's training step usually is (a call inside the scan)
    (p, state), _ = jax.lax.scan(jax.jit(autop_train_step), (p, state), jnp.arange(steps))
    return p


def train_batches(loss, params, update, state, batches, hp, final_state=False):
    """A training loop over minibatches: a scan over the leading axis of `batches`, each step
    (p, state) <- update(p, grad loss(p, *batch), state, hp). With final_state, (p, state) after the last
    step (schedule-free's averaged iterate is read from its state)."""

    def autop_train_step(carry, batch):
        p, st = carry
        g = jax.grad(loss)(p, *batch)
        return update(p, g, st, hp), None

    (p, st), _ = jax.lax.scan(jax.jit(autop_train_step), (params, state), batches)
    return (p, st) if final_state else p


def opt_hp(params, opt, lr=1e-2, eps=1e-8, wd=0.1):
    """The optimizer's hyperparameters, per parameter: the learning rate; for Adam, its epsilon (a
    hyperparameter like the learning rate, unlike a normalization's literal epsilon, which is a
    constant of the architecture); for AdamW, its independent weight decay."""
    hp = {"lr": {k: np.float32(lr) for k in params}}
    # Muon and AdaMuon fall back to Adam on vectors: only the parameters that use it get an epsilon
    adam_like = [k for k in params if opt in ("adam",
                                              "adamw") or (opt in ("muon", "adamuon") and np.ndim(params[k]) != 2)]
    if adam_like:
        hp["eps"] = {k: np.float32(eps) for k in adam_like}
    if opt == "adamw":
        hp["wd"] = {k: np.float32(wd) for k in params}
    if opt == "sgd-l2":
        hp["l2"] = {k: np.float32(1e-3) for k in params}
    return hp


def opt_update(opt, p, g, state, hp, t):
    """Per-parameter learning rates hp['lr'][name]; optional per-parameter Adam eps
    hp['eps'][name] and independent weight decay hp['wd'][name] (p <- p - lr u - wd p: the decay
    rate is not multiplied by the learning rate, so the learning rate only sets what is learned)."""
    if opt in ("shampoo", "soap"):
        from .precond import precond_update
        return precond_update(opt, p, g, state, hp, t)
    new_p, new_s = {}, {}
    b1, b2 = 0.9, 0.95
    for k in p:
        lr = hp["lr"][k]
        if opt == "sgd":
            d = lr * g[k]
        elif opt == "sgd-l2":
            # SGD with a coupled weight decay (PyTorch's weight_decay, an L2 penalty's gradient):
            # the decay's rate is lr * l2, whatever it is called
            d = lr * (g[k] + hp["l2"][k] * p[k])
        elif opt == "signsgd":
            d = lr * jnp.sign(g[k])
        elif opt == "muon" and p[k].ndim == 2:
            d = lr * newton_schulz(g[k])
        elif opt == "adamuon" and p[k].ndim == 2:
            # AdaMuon (Si et al. 2025): Muon's orthogonalized momentum, then an elementwise
            # second-moment normalization of it (Adam on top of Newton-Schulz)
            m, v = state[k]
            m = b1 * m + (1 - b1) * g[k]
            o = newton_schulz(m / (1 - b1 ** (t + 1)))
            v = b2 * v + (1 - b2) * o ** 2
            d = lr * o / jnp.sqrt(v / (1 - b2 ** (t + 1)))
            new_s[k] = (m, v)
        else:
            m, v = state[k]
            m = b1 * m + (1 - b1) * g[k]
            v = b2 * v + (1 - b2) * g[k] ** 2
            mh = m / (1 - b1 ** (t + 1))
            vh = v / (1 - b2 ** (t + 1))
            eps = hp["eps"][k]
            u = mh / (jnp.sqrt(vh) + eps)
            new_s[k] = (m, v)
            if opt == "adamw":
                new_p[k] = p[k] - lr * u - hp["wd"][k] * p[k]
                continue
            d = lr * u
        new_p[k] = p[k] - d
    return new_p, new_s


def make(depth=3, act="relu", opt="sgd", d_in=8, B=4):
    f = ACTS[act]

    def program_at(sizes):
        n = sizes["width"]
        rng = np.random.default_rng(0)
        params = {"W0": rng.standard_normal((n, d_in)).astype(np.float32)}
        for l in range(1, depth - 1):
            params[f"W{l}"] = rng.standard_normal((n, n)).astype(np.float32)
        params["wout"] = rng.standard_normal((n,)).astype(np.float32)
        drng = np.random.default_rng(1)
        data = {"x": drng.standard_normal((B, d_in)).astype(np.float32),
                "y": drng.standard_normal((B,)).astype(np.float32)}
        hp = opt_hp(params, opt)

        def fn(params, data, hp):
            def loss(p):
                h = data["x"] @ p["W0"].T
                for l in range(1, depth - 1):
                    h = f(h) @ p[f"W{l}"].T
                return jnp.mean((f(h) @ p["wout"] - data["y"]) ** 2)

            return loss(train(loss, params, opt, hp))

        return fn, (params, data, hp)

    return program_at


def expected(depth, opt):
    """muP (TP5 Table 3) without multipliers: absolute exponents of init std and LR; for Adam also
    its epsilon, which scales like the parameter's gradient entries (TP IVb): Adam's LR over
    SGD's, so 1/fan-out (1/n for the input and hidden layers, Theta(1) for the readout)."""
    exp = {"init:W0": 0.0, "init:wout": -1.0, "hp:lr/wout": -1.0}
    for l in range(1, depth - 1):
        exp[f"init:W{l}"] = -0.5
    if opt == "sgd":
        exp["hp:lr/W0"] = 1.0
        for l in range(1, depth - 1):
            exp[f"hp:lr/W{l}"] = 0.0
    else:
        exp["hp:lr/W0"] = 0.0
        for l in range(1, depth - 1):
            exp[f"hp:lr/W{l}"] = -1.0
    if opt in ("adam", "adamw"):
        exp.update(eps_like_gradients(exp, expected(depth, "sgd")))
    return exp


def eps_like_gradients(adam, sgd):
    """Adam's epsilon at the scale of each parameter's gradient entries: the same learned change
    takes an Adam LR (unit-size steps) or an SGD LR times the gradient, so the gradient's
    exponent is Adam's LR exponent minus SGD's."""
    return {"hp:eps/" + k[len("hp:lr/"):]: adam[k] - sgd[k] for k in adam if k.startswith("hp:lr/") and k in sgd}


def expected_opt(depth, opt):
    """muP for Adam / SignSGD / SGD (expected), plus:
    eps (TP IVb): proportional to the parameter's gradient size: hidden and input layers see
    backward vectors of size 1/n, the readout sees an O(1) one;
    AdamW with independent decay: lambda = Theta(1) per step at every width (its memory spans the
    fixed number of steps, whatever the learning rate);
    Muon (matrices only, Adam on vectors): eta ~ sqrt(fan_out / fan_in);
    SGD with a coupled decay g + l2 p: its rate eta l2 = Theta(1) per step, so l2 ~ 1/eta."""
    if opt == "sgd-l2":
        e = expected(depth, "sgd")
        e.update({"hp:l2/" + k[len("hp:lr/"):]: -v for k, v in list(e.items()) if k.startswith("hp:lr/")})
        return e
    if opt in ("adam", "adamw"):
        e = expected(depth, "adam")
        if opt == "adamw":
            for k in ["W0", "wout"] + [f"W{l}" for l in range(1, depth - 1)]:
                e[f"hp:wd/{k}"] = 0.0
        return e
    # Muon and AdaMuon use Adam (with its epsilon) only on the readout vector
    no_matrix_eps = lambda e: {k: v for k, v in e.items() if not (k.startswith("hp:eps/") and k != "hp:eps/wout")}
    if opt == "muon":
        e = no_matrix_eps(expected(depth, "adam"))
        e["hp:lr/W0"] = 0.5
        for l in range(1, depth - 1):
            e[f"hp:lr/W{l}"] = 0.0
        return e
    if opt == "adamuon":
        # the elementwise normalization makes the step's entries Theta(1) again: Adam's table
        return no_matrix_eps(expected(depth, "adam"))
    return expected(depth, opt)
