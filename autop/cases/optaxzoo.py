"""optax's own optimizers on a 3-layer ReLU MLP over the width, a learning rate (and an epsilon or a weight decay
where the optimizer takes one) per parameter as hyperparameters, everything else at optax's defaults. They run
the library's code paths: optax.lamb's trust ratio guards its norms with where(norm == 0, 1, ratio) and a
safe norm that compares the norm with zero, which the calculus reads as guards against an exact zero, and
optax.yogi starts both moments at 1e-6, a safeguard, and optax.adafactor scales each update by the parameter's
root mean square, floored at 1e-3. optax.clip_by_global_norm clips through select(|g| < c, g, g c / |g|), a
comparison of the norm with the threshold that decides a branch, and optax.novograd starts its moments under a
lax.cond."""
import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import mlp, optzoo, reparam


def make(name):
    def program_at(sizes):
        params, data = optzoo._mlp3(sizes["width"])
        hp = {"lr": {k: np.float32(1e-2) for k in params}}
        if name in ("lamb", "yogi", "adamw", "clip_adam", "multisteps", "if_finite"):
            hp["eps"] = {k: np.float32(1e-6) for k in params}
        if name == "adamw":
            hp["wd"] = {k: np.float32(1e-4) for k in params}
        if name == "clip_adam":
            hp["c"] = np.float32(1.0)
        if name == "adagrad":
            hp["acc"] = {k: np.float32(0.1) for k in params}
        if name == "lion":
            hp["wd"] = {k: np.float32(1e-3) for k in params}

        def fn(params, data, hp):
            def loss(p):
                h = jax.nn.relu(data["x"] @ p["W0"].T)
                h = jax.nn.relu(h @ p["W1"].T)
                return jnp.mean((h @ p["wout"] - data["y"]) ** 2)

            def opt(k):
                lr = hp["lr"][k]
                if name == "lamb":
                    return optax.lamb(lr, eps=hp["eps"][k])
                if name == "lion":
                    return optax.lion(lr, weight_decay=hp["wd"][k])
                if name == "adabelief":
                    return optax.adabelief(lr)
                if name == "yogi":
                    return optax.yogi(lr, eps=hp["eps"][k])
                if name == "adafactor":
                    return optax.adafactor(lr)
                if name == "adamw":
                    return optax.adamw(lr, eps=hp["eps"][k], weight_decay=hp["wd"][k])
                if name in ("clip_adam", "multisteps", "if_finite"):
                    return optax.adam(lr, eps=hp["eps"][k])
                if name == "muon":
                    return optax.contrib.muon(lr)
                if name == "sgd_nesterov":
                    return optax.sgd(lr, momentum=0.9, nesterov=True)
                if name == "rmsprop":
                    return optax.rmsprop(lr)
                if name == "lars":
                    return optax.lars(lr)
                if name == "adagrad":
                    return optax.adagrad(lr, initial_accumulator_value=hp["acc"][k])
                if name == "novograd":
                    return optax.novograd(lr)
                if name == "sm3":
                    return optax.sm3(lr)
                raise ValueError(name)
            tx = optax.multi_transform({k: opt(k) for k in params}, {k: k for k in params})
            if name == "clip_adam":
                tx = optax.chain(optax.clip_by_global_norm(hp["c"]), tx)
            if name == "multisteps":
                tx = optax.MultiSteps(tx, every_k_schedule=2)      # gradient accumulation over two steps
            if name == "if_finite":
                tx = optax.apply_if_finite(tx, max_consecutive_errors=5)

            def step(carry, _):
                p, st = carry
                g = jax.grad(loss)(p)
                u, st = tx.update(g, st, p)
                return (optax.apply_updates(p, u), st), None
            (p, _), _ = jax.lax.scan(step, (params, tx.init(params)), jnp.arange(4))
            return loss(p)
        return fn, (params, data, hp)
    return program_at


def expected(name):
    """LAMB's rates for optax.lamb (the trust ratio is the weight's entry scale); muP of Adam's class for Lion,
    whose weight decay is coupled to the learning rate (eta lambda at n^0), and for AdaBelief, whose epsilons are
    safeguards."""
    if name == "lamb":
        return dict(reparam.EXPECTED_LAMB)
    if name in ("yogi", "multisteps", "if_finite"):
        return mlp.expected(3, "adam")
    if name == "adamw":
        return {**mlp.expected(3, "adam"), "hp:wd/W0": 0.0, "hp:wd/W1": 1.0, "hp:wd/wout": 1.0}
    if name == "clip_adam":
        # the threshold at the gradient's global norm, which the readout's n^1/2 sets
        return {**mlp.expected(3, "adam"), "hp:c": 0.5}
    if name == "muon":
        # the spectral rates (fan_out / fan_in)^1/2 for the matrices, Adam's for the readout vector
        e = {k: v for k, v in mlp.expected(3, "adam").items() if not k.startswith("hp:eps/")}
        e.update({"hp:lr/W0": 0.5, "hp:lr/W1": 0.0})
        return e
    if name == "sgd_nesterov":
        return mlp.expected(3, "sgd")
    if name == "lars":
        return dict(reparam.EXPECTED_LARS)
    if name == "adagrad":
        # the initial accumulator at the squared gradient's entries (n^-2 for the input and hidden layers)
        e = {k: v for k, v in mlp.expected(3, "adam").items() if not k.startswith("hp:eps/")}
        e.update({"hp:acc/W0": -2.0, "hp:acc/W1": -2.0, "hp:acc/wout": 0.0})
        return e
    if name == "novograd":
        # each layer's gradient over its Frobenius norm: the spectral rates (fan_out / fan_in)^1/2, as Muon's
        e = {k: v for k, v in mlp.expected(3, "adam").items() if not k.startswith("hp:eps/")}
        e.update({"hp:lr/W0": 0.5, "hp:lr/W1": 0.0, "hp:lr/wout": -0.5})
        return e
    if name == "adafactor":
        # its defaults scale each update by the parameter's root mean square, so its rates are LAMB's
        return {k: v for k, v in reparam.EXPECTED_LAMB.items() if not k.startswith("hp:eps/")}
    e = {k: v for k, v in mlp.expected(3, "adam").items() if not k.startswith("hp:eps/")}
    if name == "lion":
        e.update({"hp:wd/W0": 0.0, "hp:wd/W1": 1.0, "hp:wd/wout": 1.0})
    return e


def muon_batch(d_in=8, n=16, B_eval=4):
    """optax.contrib.muon over the batch size at a fixed sample budget (symbol b = 1/B), its learning rate, the
    learning rate of the Adam it uses for vectors and both moment rates hyperparameters: Muon's eta ~ B (the
    paper's Fig 5) and Adam's ~ sqrt(B), with 1 - beta ~ B. Its bias corrections raise 1 - r to the step count,
    the loop's own compounding."""
    from .mlp import train_batches

    def program_at(sizes):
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
        hp = {"lr": np.float32(1e-2), "adam_lr": np.float32(1e-2), "rate1": np.float32(0.05), "rate2": np.float32(0.05)}

        def fn(params, data, hp):
            def loss(p, x, y):
                h = jax.nn.relu(x @ p["W0"].T)
                h = jax.nn.relu(h @ p["W1"].T)
                return jnp.mean((h @ p["wout"] - y) ** 2)
            tx = optax.contrib.muon(hp["lr"], beta=1.0 - hp["rate1"], nesterov=False, adam_b1=1.0 - hp["rate1"],
                                    adam_b2=1.0 - hp["rate2"], adam_learning_rate=hp["adam_lr"])

            def update(p, g, st, hp_):
                u, st = tx.update(g, st, p)
                return optax.apply_updates(p, u), st
            p = train_batches(loss, params, update, tx.init(params), (data["x"], data["y"]), hp)
            return loss(p, data["xe"], data["ye"])
        return fn, (params, data, hp)
    return program_at


# exponents in b = 1/B: B^x appears as -x
EXPECTED_MUON_BATCH = {"hp:lr": -1.0, "hp:adam_lr": -0.5, "hp:rate1": -1.0, "hp:rate2": -1.0, "init:W0": 0.0,
                       "init:W1": 0.0, "init:wout": 0.0}
