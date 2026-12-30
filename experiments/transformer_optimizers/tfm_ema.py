"""The batch size at a fixed budget of sequences, for tfm's transformer trained with Adam and evaluated at an
exponential moving average of its weights (Polyak averaging, as in "How to Scale Your EMA", Busbridge et al. 2023).

program_at(sizes) is AutoP's program over the batch size: sizes {"B", "T"}, T steps of Adam on fresh batches of B
sequences, its moment rates r1 = 1 - beta1 and r2 = 1 - beta2 and the average's rate r = 1 - beta_ema as
hyperparameters next to each parameter's learning rate and epsilon, and the loss of the averaged weights on a held-out
batch. Solved with the symbol b = 1/B (base B = 8, T = 4, scaled B = 4, T = 8): an exponent e means b^e = B^-e.
"""
import jax
import jax.numpy as jnp
import numpy as np
import optax

import tfm

RATES = ("r1", "r2", "ema")


def make_tx(hp, params):
    return optax.multi_transform({k: optax.adam(hp["lr"][k], b1=1.0 - hp["r1"], b2=1.0 - hp["r2"], eps=hp["eps"][k])
                                  for k in params}, {k: k for k in params})


def program_at_for(n=16, S=4, B_eval=2):
    def program_at(sizes):
        B, T = sizes["B"], sizes["T"]
        params = tfm.init(n, np.random.default_rng(0), S)
        rng = np.random.default_rng(1)
        data = {"tok": rng.integers(0, tfm.V, (T, B, S + 1)).astype(np.int32),
                "eval": np.random.default_rng(2).integers(0, tfm.V, (B_eval, S + 1)).astype(np.int32)}
        hp = {"lr": {k: np.float32(1e-3) for k in params}, "eps": {k: np.float32(1e-8) for k in params},
              "r1": np.float32(0.1), "r2": np.float32(0.05), "ema": np.float32(0.01)}

        def fn(params, data, hp):
            tx = make_tx(hp, params)

            def loss(p, x):
                return tfm.ce(tfm.forward(p, x[:, :-1]), x[:, 1:])

            def step(carry, x):
                p, st, avg = carry
                g = jax.grad(loss)(p, x)
                u, st = tx.update(g, st, p)
                p = optax.apply_updates(p, u)
                avg = {k: avg[k] + hp["ema"] * (p[k] - avg[k]) for k in p}
                return (p, st, avg), None
            (p, st, avg), _ = jax.lax.scan(step, (params, tx.init(params), params), data["tok"])
            return loss(avg, data["eval"])
        return fn, (params, data, hp)
    return program_at


def run(n, B, budget, arm, log2ema, seed, answer, base, B0=16, S=64, log_every=None):
    """Train at batch size B for budget // B steps. base: hyperparameters at B0 ({'lr', 'eps', 'r1', 'r2'}), each
    scaled by AutoP's exponents in b = 1/B; the average's rate 2^log2ema at B0, scaled by AutoP's exponent ('autop')
    or held fixed ('fixed'). Returns the validation loss of the averaged and of the raw weights."""
    T = budget // B
    s = B / B0                           # b0 / b
    ex = lambda key: answer.get(key, 0.0)
    params = tfm.init(n, np.random.default_rng(seed), S)
    hp = {"lr": {k: np.float32(base["lr"] * s ** -ex(f"hp:lr/{k}")) for k in params},
          "eps": {k: np.float32(base["eps"] * s ** -ex(f"hp:eps/{k}")) for k in params},
          "r1": np.float32(min(1.0, base["r1"] * s ** -ex("hp:r1"))),
          "r2": np.float32(min(1.0, base["r2"] * s ** -ex("hp:r2"))),
          "ema": np.float32(min(1.0, 2.0 ** log2ema * (s ** -ex("hp:ema") if arm == "autop" else 1.0)))}
    tx = make_tx(hp, params)
    p = {k: jnp.asarray(v) for k, v in params.items()}
    st, avg = tx.init(p), dict(p)

    def loss(p, x):
        return tfm.ce(tfm.forward(p, x[:, :-1]), x[:, 1:])

    @jax.jit
    def step(p, st, avg, x):
        l, g = jax.value_and_grad(loss)(p, x)
        u, st = tx.update(g, st, p)
        p = optax.apply_updates(p, u)
        avg = {k: avg[k] + hp["ema"] * (p[k] - avg[k]) for k in p}
        return p, st, avg, l

    evaluate = jax.jit(loss)
    data = tfm.batches(1000 + seed, B, S)
    vx = jnp.asarray(tfm.val_set(S=S))
    for t in range(T):
        p, st, avg, l = step(p, st, avg, jnp.asarray(next(data)))
        if not np.isfinite(float(l)):
            return {"val_ema": float("nan"), "val": float("nan"), "T": T, "hp": {k: float(v) for k, v in hp.items()
                                                                                  if k in RATES}}
    return {"val_ema": float(evaluate(avg, vx)), "val": float(evaluate(p, vx)), "T": T,
            "hp": {k: float(v) for k, v in hp.items() if k in RATES}}
