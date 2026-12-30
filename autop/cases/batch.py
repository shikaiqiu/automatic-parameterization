"""Batch-size scaling at a fixed sample budget D = B T: a training loop that is a scan over
T steps, each on a fresh batch of B samples. Analysed with the symbol b = 1/B (B -> 0 is the
noise-dominated regime) or B (B -> infinity, deterministic)."""
import jax
import jax.numpy as jnp
import numpy as np

from .mlp import newton_schulz, train_batches


def problem(sizes, n, d_in, B_eval):
    """A 3-layer ReLU network's initial weights and its regression data: T batches of B fresh samples and a
    held-out batch to evaluate the trained network on."""
    B, T = sizes["B"], sizes["T"]
    rng = np.random.default_rng(0)
    params = {"W0": rng.standard_normal((n, d_in)).astype(np.float32),
              "W1": rng.standard_normal((n, n)).astype(np.float32),
              "wout": rng.standard_normal((n,)).astype(np.float32)}
    drng = np.random.default_rng(1)
    data = {"x": drng.standard_normal((T, B, d_in)).astype(np.float32),
            "y": drng.standard_normal((T, B)).astype(np.float32),
            "xe": np.random.default_rng(2).standard_normal((B_eval, d_in)).astype(np.float32),
            "ye": np.random.default_rng(3).standard_normal((B_eval,)).astype(np.float32)}
    return params, data


def loss(p, x, y):
    h = jax.nn.relu(x @ p["W0"].T)
    h = jax.nn.relu(h @ p["W1"].T)
    return jnp.mean((h @ p["wout"] - y) ** 2)


def make(opt="adam", d_in=8, n=16, B_eval=4, wd=False):
    def program_at(sizes):
        params, data = problem(sizes, n, d_in, B_eval)
        hp = {"lr": np.float32(1e-2)}
        if opt == "muon":
            hp["rate1"] = np.float32(0.1)
        if opt == "adam":
            hp["rate1"] = np.float32(0.1)
            hp["rate2"] = np.float32(0.05)
            hp["eps"] = np.float32(1e-8)              # a hyperparameter, like the learning rate
        if opt == "momentum":
            hp["rate1"] = np.float32(0.1)
        if wd:
            hp["wd"] = np.float32(0.1)

        def fn(params, data, hp):
            def update(p, g, state, hp):
                m, v = state
                newp, newm, newv = {}, {}, {}
                for k in p:
                    if opt == "sgd":
                        u = g[k]
                    elif opt == "momentum":
                        newm[k] = m[k] + hp["rate1"] * (g[k] - m[k])
                        u = newm[k]
                    elif opt == "muon":
                        # orthogonalized momentum (Newton-Schulz); a vector is just normalized
                        newm[k] = m[k] + hp["rate1"] * (g[k] - m[k])
                        u = newton_schulz(newm[k]) if newm[k].ndim == 2 else newm[k] / jnp.sqrt(jnp.sum(newm[k] ** 2))
                    else:
                        newm[k] = m[k] + hp["rate1"] * (g[k] - m[k])
                        newv[k] = v[k] + hp["rate2"] * (g[k] ** 2 - v[k])
                        u = newm[k] / (jnp.sqrt(newv[k]) + hp["eps"])
                    # independent weight decay: its rate is not multiplied by the learning rate
                    newp[k] = p[k] - hp["lr"] * u - hp["wd"] * p[k] if wd else p[k] - hp["lr"] * u
                return newp, (newm or m, newv or v)

            z = {k: jnp.zeros_like(v) for k, v in params.items()}
            p = train_batches(loss, params, update, (z, z), (data["x"], data["y"]), hp)
            return loss(p, data["xe"], data["ye"])

        return fn, (params, data, hp)

    return program_at


def warmup(n=16, d_in=8, B_eval=4):
    """Adam with a linear warmup min(1, (t + 1) / W) on the learning rate."""
    def program_at(sizes):
        params, data = problem(sizes, n, d_in, B_eval)
        hp = {"lr": np.float32(1e-2), "rate1": np.float32(0.1), "rate2": np.float32(0.05),
              "eps": np.float32(1e-8), "warmup": np.float32(2.0)}

        def fn(params, data, hp):
            def step(carry, xy):
                p, m, v, t = carry
                g = jax.grad(loss)(p, *xy)
                sched = jnp.minimum(1.0, (t + 1.0) / hp["warmup"])
                nm = {k: m[k] + hp["rate1"] * (g[k] - m[k]) for k in p}
                nv = {k: v[k] + hp["rate2"] * (g[k] ** 2 - v[k]) for k in p}
                newp = {k: p[k] - hp["lr"] * sched * nm[k] / (jnp.sqrt(nv[k]) + hp["eps"]) for k in p}
                return (newp, nm, nv, t + 1.0), None
            z = {k: jnp.zeros_like(w) for k, w in params.items()}
            (p, _, _, _), _ = jax.lax.scan(step, (params, z, dict(z), jnp.float32(0.0)), (data["x"], data["y"]))
            return loss(p, data["xe"], data["ye"])

        return fn, (params, data, hp)

    return program_at


def adam_variant(kind, n=16, d_in=8, B_eval=4):
    """Adam with global-norm gradient clipping at a threshold (kind 'clip'), or evaluated at a moving
    average of its weights (kind 'ema')."""
    def program_at(sizes):
        params, data = problem(sizes, n, d_in, B_eval)
        hp = {"lr": np.float32(1e-2), "rate1": np.float32(0.1), "rate2": np.float32(0.05), "eps": np.float32(1e-8),
              kind: np.float32(1.0 if kind == "clip" else 0.1)}

        def fn(params, data, hp):
            def step(carry, xy):
                p, m, v, a = carry
                g = jax.grad(loss)(p, *xy)
                if kind == "clip":
                    f = jnp.minimum(1.0, hp["clip"] / jnp.sqrt(sum(jnp.sum(g[k] ** 2) for k in g)))
                    g = {k: f * g[k] for k in g}
                nm = {k: m[k] + hp["rate1"] * (g[k] - m[k]) for k in p}
                nv = {k: v[k] + hp["rate2"] * (g[k] ** 2 - v[k]) for k in p}
                newp = {k: p[k] - hp["lr"] * nm[k] / (jnp.sqrt(nv[k]) + hp["eps"]) for k in p}
                na = {k: a[k] + hp["ema"] * (newp[k] - a[k]) for k in p} if kind == "ema" else a
                return (newp, nm, nv, na), None
            z = {k: jnp.zeros_like(w) for k, w in params.items()}
            (p, _, _, a), _ = jax.lax.scan(step, (params, z, dict(z), dict(params)), (data["x"], data["y"]))
            return loss(a if kind == "ema" else p, data["xe"], data["ye"])

        return fn, (params, data, hp)

    return program_at


def replaced(kind, n=16, d_in=8, B_eval=4):
    """Optimizers whose state each step replaces instead of adding to: AMSGrad (Adam normalized by the running
    maximum of its second moment), Adamax (the update over a running maximum of |g| that decays at rate2) and
    schedule-free AdamW (the gradient taken at (1 - b1) z + b1 x, z the iterate and x its running average with
    weight 1/(t + 1), and no first moment)."""
    def program_at(sizes):
        params, data = problem(sizes, n, d_in, B_eval)
        hp = {"lr": np.float32(1e-2), "rate2": np.float32(0.05), "eps": np.float32(1e-8),
              **({"b1": np.float32(0.9)} if kind == "schedule-free" else {"rate1": np.float32(0.1)})}

        def fn(params, data, hp):
            def step(carry, xy):
                p, m, v, r, t = carry              # r: AMSGrad's and Adamax's running maximum, schedule-free's average
                at = {k: (1 - hp["b1"]) * p[k] + hp["b1"] * r[k] for k in p} if kind == "schedule-free" else p
                g = jax.grad(loss)(at, *xy)
                m, v, r, new = dict(m), dict(v), dict(r), {}
                for k in p:
                    if kind == "amsgrad":
                        m[k] = m[k] + hp["rate1"] * (g[k] - m[k])
                        v[k] = v[k] + hp["rate2"] * (g[k] ** 2 - v[k])
                        r[k] = jnp.maximum(r[k], v[k])
                        new[k] = p[k] - hp["lr"] * m[k] / (jnp.sqrt(r[k]) + hp["eps"])
                    elif kind == "adamax":
                        m[k] = m[k] + hp["rate1"] * (g[k] - m[k])
                        r[k] = jnp.maximum((1 - hp["rate2"]) * r[k], jnp.abs(g[k]))
                        new[k] = p[k] - hp["lr"] * m[k] / (r[k] + hp["eps"])
                    else:
                        v[k] = v[k] + hp["rate2"] * (g[k] ** 2 - v[k])
                        new[k] = p[k] - hp["lr"] * g[k] / (jnp.sqrt(v[k]) + hp["eps"])
                        r[k] = r[k] + (new[k] - r[k]) / (t + 1.0)
                return (new, m, v, r, t + 1.0), None
            z = {k: jnp.zeros_like(w) for k, w in params.items()}
            r0 = dict(params) if kind == "schedule-free" else dict(z)
            (p, _, _, r, _), _ = jax.lax.scan(step, (params, z, dict(z), r0, jnp.float32(0.0)), (data["x"], data["y"]))
            return loss(r if kind == "schedule-free" else p, data["xe"], data["ye"])

        return fn, (params, data, hp)

    return program_at


def optax_opt(name, n=16, d_in=8, B_eval=4):
    """One of optax's optimizers as it ships, each decay passed as 1 - rate with the rate a hyperparameter: 'adam',
    'adopt' (without its clipping at count^(1/4)), 'novograd', 'sgd', 'sgdm' (SGD with momentum), 'lion', 'rmsprop',
    'amsgrad', 'adamax', 'adagrad' or 'sfadamw' (schedule-free AdamW)."""
    import optax

    def program_at(sizes):
        params, data = problem(sizes, n, d_in, B_eval)
        hp = {"lr": np.float32(1e-2), "rate1": np.float32(0.1), "rate2": np.float32(0.05), "eps": np.float32(1e-6)}
        for unused in {"sgd": ("rate1", "rate2", "eps"), "sgdm": ("rate2", "eps"), "lion": ("eps",),
                       "rmsprop": ("rate1",), "adagrad": ("rate1", "rate2")}.get(name, ()):
            hp.pop(unused)

        def fn(params, data, hp):
            b1, b2 = 1 - hp.get("rate1", 0.0), 1 - hp.get("rate2", 0.0)
            tx = {"adam": lambda: optax.adam(hp["lr"], b1=b1, b2=b2, eps=hp["eps"]),
                  "adopt": lambda: optax.contrib.adopt(hp["lr"], b1=b1, b2=b2, eps=hp["eps"], use_clipping=False),
                  "novograd": lambda: optax.novograd(hp["lr"], b1=b1, b2=b2, eps=hp["eps"]),
                  "sgd": lambda: optax.sgd(hp["lr"]),
                  "sgdm": lambda: optax.sgd(hp["lr"], momentum=b1),
                  "lion": lambda: optax.lion(hp["lr"], b1=b1, b2=b2),
                  "rmsprop": lambda: optax.rmsprop(hp["lr"], decay=b2, eps=hp["eps"]),
                  "amsgrad": lambda: optax.amsgrad(hp["lr"], b1=b1, b2=b2, eps=hp["eps"]),
                  "adamax": lambda: optax.adamax(hp["lr"], b1=b1, b2=b2, eps=hp["eps"]),
                  "adagrad": lambda: optax.adagrad(hp["lr"], eps=hp["eps"]),
                  "sfadamw": lambda: optax.contrib.schedule_free_adamw(hp["lr"], b1=b1, b2=b2, eps=hp["eps"],
                                                                      weight_decay=0.0)}[name]()

            def update(p, g, st, hp_):
                u, st = tx.update(g, st, p)
                return optax.apply_updates(p, u), st
            p, st = train_batches(loss, params, update, tx.init(params), (data["x"], data["y"]), hp, final_state=True)
            if name == "sfadamw":
                p = optax.contrib.schedule_free_eval_params(st, p)   # evaluated at its averaged iterate
            return loss(p, data["xe"], data["ye"])

        return fn, (params, data, hp)

    return program_at


def trust(kind, n=16, d_in=8, B_eval=4):
    """LAMB (kind 'lamb': Adam's update times |W| / |u|) or LARS (kind 'lars': momentum on the gradient times
    |W| / |g|), per weight."""
    def program_at(sizes):
        params, data = problem(sizes, n, d_in, B_eval)
        hp = {"lr": np.float32(1e-2), "rate1": np.float32(0.1)}
        if kind == "lamb":
            hp.update({"rate2": np.float32(0.05), "eps": np.float32(1e-8)})

        def fn(params, data, hp):
            def step(carry, xy):
                p, m, v = carry
                g = jax.grad(loss)(p, *xy)
                nm, nv, newp = {}, {}, {}
                for k in p:
                    if kind == "lamb":
                        nm[k] = m[k] + hp["rate1"] * (g[k] - m[k])
                        nv[k] = v[k] + hp["rate2"] * (g[k] ** 2 - v[k])
                        u = nm[k] / (jnp.sqrt(nv[k]) + hp["eps"])
                        newp[k] = p[k] - hp["lr"] * jnp.sqrt(jnp.sum(p[k] * p[k])) / jnp.sqrt(jnp.sum(u * u)) * u
                    else:
                        tr = jnp.sqrt(jnp.sum(p[k] * p[k])) / jnp.sqrt(jnp.sum(g[k] * g[k]))
                        nm[k] = m[k] + hp["rate1"] * (tr * g[k] - m[k])
                        nv[k] = v[k]
                        newp[k] = p[k] - hp["lr"] * nm[k]
                return (newp, nm, nv), None
            z = {k: jnp.zeros_like(w) for k, w in params.items()}
            (p, _, _), _ = jax.lax.scan(step, (params, z, dict(z)), (data["x"], data["y"]))
            return loss(p, data["xe"], data["ye"])

        return fn, (params, data, hp)

    return program_at


def expected_noise(opt, wd=False):
    """Noise-dominated regime (B -> 0), exponents in B: the SDE rules (Malladi et al. 2022):
    SGD eta ~ B; momentum SGD rate ~ B, eta ~ B; Adam eta ~ sqrt(B), 1 - beta ~ B,
    eps ~ 1/sqrt(B). Independent weight decay: lambda T = Theta(1), lambda ~ B."""
    if opt == "sgd":
        e = {"hp:lr": 1.0}
    elif opt in ("momentum", "nesterov"):
        # Nesterov's look-ahead g + (1 - rate) m shares heavy ball's SDE (the look-ahead's g a
        # fraction rate of the update): the same rule
        e = {"hp:lr": 1.0, "hp:rate1": 1.0}
    elif opt == "rmsprop":
        e = {"hp:lr": 0.5, "hp:rate2": 1.0, "hp:eps": -0.5}
    elif opt == "adagrad":
        # no published rule; this calculus: the accumulator sums every step's g^2, so over the T ~ 1/B
        # steps it grows as T E[g^2] ~ B^-2 and the step needs no learning rate change (measured)
        e = {"hp:lr": 0.0, "hp:eps": -1.0}
    elif opt == "muon":
        # no published rule; this calculus: with 1 - beta ~ B the momentum averages over the
        # whole run, so Newton-Schulz sees a matrix that is not noise-dominated and, unlike
        # Adam's sqrt(v), nothing per step carries the sqrt(B) noise: eta ~ B, which the paper's Fig 5
        # shows to transfer on a transformer from batch 16 to 512. Rechecked small (a 3-layer
        # MLP at a fixed budget of 4096 samples, batch 64 to 2, 3 seeds): the trained loss and the
        # change of the hidden matrix are flat (slopes -0.01 in B), while Adam's eta ~ sqrt(B) with
        # the same 1 - beta ~ B overshoots (the change grows as B^-0.47). Practice's sqrt(B) with
        # beta fixed also transfers there, a second rule that the principle rejects: each step's
        # momentum then carries the mean gradient B^1/2 below its noise at Newton-Schulz's input,
        # although the loop sums the mean coherently and the noise incoherently.
        e = {"hp:lr": 1.0, "hp:rate1": 1.0}
    else:
        e = {"hp:lr": 0.5, "hp:rate1": 1.0, "hp:rate2": 1.0, "hp:eps": -0.5}
    if wd:
        e["hp:wd"] = 1.0
    return e


def embedding(n=16, V=8, B_eval=4):
    """Adam over the batch size on a network that reads its input through an embedding lookup: each row's
    gradient sums the positions of the batch that read it (a scatter-add over the shrinking batch axis), so the
    embedding takes Adam's SDE rule like every other weight."""
    def program_at(sizes):
        B, T = sizes["B"], sizes["T"]
        rng = np.random.default_rng(0)
        params = {"emb": rng.standard_normal((V, n)).astype(np.float32),
                  "W1": rng.standard_normal((n, n)).astype(np.float32),
                  "wout": rng.standard_normal((n,)).astype(np.float32)}
        drng = np.random.default_rng(1)
        data = {"tok": drng.integers(0, V, (T, B)).astype(np.int32),
                "y": drng.standard_normal((T, B)).astype(np.float32),
                "toke": np.random.default_rng(2).integers(0, V, (B_eval,)).astype(np.int32),
                "ye": np.random.default_rng(3).standard_normal((B_eval,)).astype(np.float32)}
        hp = {"lr": {k: np.float32(1e-2) for k in params}, "eps": {k: np.float32(1e-8) for k in params},
              "rate1": np.float32(0.1), "rate2": np.float32(0.05)}

        def fn(params, data, hp):
            def loss(p, tok, y):
                h = jax.nn.relu(p["emb"][tok] @ p["W1"].T)
                return jnp.mean((h @ p["wout"] - y) ** 2)

            def step(carry, xy):
                p, m, v = carry
                g = jax.grad(loss)(p, *xy)
                nm = {k: m[k] + hp["rate1"] * (g[k] - m[k]) for k in p}
                nv = {k: v[k] + hp["rate2"] * (g[k] ** 2 - v[k]) for k in p}
                newp = {k: p[k] - hp["lr"][k] * nm[k] / (jnp.sqrt(nv[k]) + hp["eps"][k]) for k in p}
                return (newp, nm, nv), None
            z = {k: jnp.zeros_like(w) for k, w in params.items()}
            (p, _, _), _ = jax.lax.scan(step, (params, z, dict(z)), (data["tok"], data["y"]))
            return loss(p, data["toke"], data["ye"])

        return fn, (params, data, hp)

    return program_at


def cross_entropy(n=16, d_in=8, C=4, B_eval=4, masked=False):
    """Adam over the batch size on a classifier trained with optax's cross-entropy, logsumexp(x) - x[y]: its two
    summands carry no weight that tells them apart, so they are one objective, and the SDE rules hold as under a
    squared loss (split, the softmax summand fell short of the noisy target summand at Adam's second moment). masked:
    the cross-entropy averaged under a sample mask of ones that the step passes to the loss as a numpy array, beside a
    z-loss of literal weight, one objective too, since the mask is a constant of the loss's, not a weight; 'only': the
    masked mean alone, whose mask sums to B exactly, as jnp.mean divides by."""
    import optax

    def program_at(sizes):
        B, T = sizes["B"], sizes["T"]
        rng = np.random.default_rng(0)
        params = {"W0": rng.standard_normal((n, d_in)).astype(np.float32),
                  "W1": rng.standard_normal((n, n)).astype(np.float32),
                  "wout": rng.standard_normal((C, n)).astype(np.float32)}
        drng = np.random.default_rng(1)
        data = {"x": drng.standard_normal((T, B, d_in)).astype(np.float32),
                "y": drng.integers(0, C, (T, B)).astype(np.int32),
                "xe": np.random.default_rng(2).standard_normal((B_eval, d_in)).astype(np.float32),
                "ye": np.random.default_rng(3).integers(0, C, (B_eval,)).astype(np.int32)}
        hp = {"lr": np.float32(1e-2), "rate1": np.float32(0.1), "rate2": np.float32(0.05), "eps": np.float32(1e-8)}

        mask = [np.ones(B, np.float32)] if masked else []

        def fn(params, data, hp):
            def loss(p, x, y, m=None):
                h = jax.nn.relu(x @ p["W0"].T)
                h = jax.nn.relu(h @ p["W1"].T)
                logits = h @ p["wout"].T
                nll = optax.softmax_cross_entropy_with_integer_labels(logits, y)
                if m is None:
                    return nll.mean()
                mean = jnp.sum(m * nll) / jnp.sum(m)
                return mean if masked == "only" else mean + 1e-3 * jnp.mean(jax.nn.logsumexp(logits, -1) ** 2)

            def step(carry, xy):
                p, m, v = carry
                g = jax.grad(loss)(p, *xy, *mask)
                nm = {k: m[k] + hp["rate1"] * (g[k] - m[k]) for k in p}
                nv = {k: v[k] + hp["rate2"] * (g[k] * g[k] - v[k]) for k in p}
                return ({k: p[k] - hp["lr"] * nm[k] / (jnp.sqrt(nv[k]) + hp["eps"]) for k in p}, nm, nv), None
            z = {k: jnp.zeros_like(w) for k, w in params.items()}
            (p, _, _), _ = jax.lax.scan(step, (params, z, dict(z)), (data["x"], data["y"]))
            return loss(p, data["xe"], data["ye"])

        return fn, (params, data, hp)

    return program_at
