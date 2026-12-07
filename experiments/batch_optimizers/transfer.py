"""Learning-rate transfer over the batch size on the MLP of sweep.py, for one of optax's optimizers as it ships: the
loss against the base learning rate at one batch size B and a fixed budget of examples, under two rules.

  sp     every hyperparameter keeps its value at B = 1
  autop  the learning rate is the base one times B^e, with e AutoP's exponent (EXPONENT below, from predict.py), and
         each decay's rate is B times its value at B = 1 (Lion's 1 - b1 is B^(1/2) times, the end of its interval, and
         schedule-free AdamW's b1 = 0.9 is an interpolation weight that AutoP keeps of order one)

The rates at B = 1 are those of sweep.py there (1 - b1 = 0.01 / 8, 1 - b2 = 0.001 / 8, Lion's 1 - b1 = 0.1 / sqrt(8)).
All (learning rate, seed) runs of a rule train at once under vmap.

python experiments/batch_optimizers/transfer.py OPT B OUT.json [LOG2_EXAMPLES=17] [LO:HI=-26:0] [SEEDS=4]
The output has the rows of experiments/lr_transfer: {"autop", "D": B, "log2lr", "loss": [one per seed]}.
"""
import json, sys, time

import jax, jax.numpy as jnp, numpy as np, optax

from sweep import D_IN, init, loss

EXPONENT = {"adam": 0.5, "amsgrad": 0.5, "rmsprop": 0.5, "sfadamw": 0.5, "adamax": 0.5, "adagrad": 0.0, "lion": 1.0,
            "novograd": 1.5, "sgd": 1.0, "sgdm": 2.0}


def optimizer(name, lr, k):
    """The optimizer at k times the rates of B = 1."""
    r1, r2 = 0.01 / 8 * k, 0.001 / 8 * k
    b1, b2 = 1 - (0.1 * (k / 8) ** 0.5 if name == "lion" else r1), 1 - r2
    if name == "sfadamw":
        b1 = 0.9
    return {"adam": lambda: optax.adam(lr, b1=b1, b2=b2, eps=1e-12),
            "amsgrad": lambda: optax.amsgrad(lr, b1=b1, b2=b2, eps=1e-12),
            "rmsprop": lambda: optax.rmsprop(lr, decay=b2, eps=1e-12),
            "sfadamw": lambda: optax.contrib.schedule_free_adamw(lr, b1=b1, b2=b2, eps=1e-12, weight_decay=0.0),
            "adamax": lambda: optax.adamax(lr, b1=b1, b2=b2, eps=1e-12),
            "adagrad": lambda: optax.adagrad(lr, eps=1e-12),
            "lion": lambda: optax.lion(lr, b1=b1, b2=b2),
            "novograd": lambda: optax.novograd(lr, b1=b1, b2=b2, eps=1e-12),
            "sgd": lambda: optax.sgd(lr), "sgdm": lambda: optax.sgd(lr, momentum=b1)}[name]()


def final_loss(name, B, D, lr, k, seed):
    kp, kd = jax.random.split(jax.random.PRNGKey(seed))
    tx = optimizer(name, lr, k)

    def step(carry, key):
        p, st = carry
        u, st = tx.update(jax.grad(loss)(p, jax.random.normal(key, (B, D_IN))), st, p)
        return (optax.apply_updates(p, u), st), None

    p = init(kp)
    (p, st), _ = jax.lax.scan(step, (p, tx.init(p)), jax.random.split(kd, D // B))
    if name == "sfadamw":
        p = optax.contrib.schedule_free_eval_params(st, p)
    return loss(p, jax.random.normal(jax.random.PRNGKey(999), (4096, D_IN)))


def main(name, B, out, log2_examples=17, rng="-26:0", seeds=4):
    lo, hi = (int(x) for x in rng.split(":"))
    exps = np.arange(lo, hi + 1)
    lrs, sds = np.meshgrid(2.0 ** exps, np.arange(seeds), indexing="ij")
    rows, t0 = [], time.time()
    for autop in (False, True):
        k, mult = (B, float(B) ** EXPONENT[name]) if autop else (1, 1.0)
        run = jax.jit(jax.vmap(lambda lr, seed: final_loss(name, B, 2 ** log2_examples, lr * mult, k, seed)))
        vals = np.asarray(run(jnp.asarray(lrs.ravel(), jnp.float32), jnp.asarray(sds.ravel()))).reshape(lrs.shape)
        for e, v in zip(exps, vals):
            rows.append({"autop": autop, "D": B, "log2lr": int(e),
                         "loss": [float(x) if np.isfinite(x) else None for x in v]})
        best = int(np.nanargmin(np.where(np.isfinite(vals).all(1), vals.mean(1), np.nan)))
        print(name, "B", B, "autop" if autop else "sp", "best log2 lr", int(exps[best]), f"{vals[best].mean():.5f}",
              f"({time.time() - t0:.0f} s)", flush=True)
    json.dump({"opt": name, "D": B, "log2_examples": log2_examples, "seeds": seeds, "exponent": EXPONENT[name],
               "rows": rows}, open(out, "w"))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], int(a[1]), a[2], *(int(a[3]),) * (len(a) > 3), *(a[4],) * (len(a) > 4), *(int(a[5]),) * (len(a) > 5))
