"""The best learning rate at one batch size and a fixed budget of examples, for one of optax's optimizers as it ships:
a 3-layer ReLU network of width 128 fits a fixed random teacher on fresh Gaussian inputs, each decay passed as 1 - rate
with the rate scaled as AutoP returns it (B / 8 times a base rate, Lion's 1 - b1 as sqrt(B / 8), the end of its
interval), and schedule-free AdamW's b1, an interpolation weight of order one in AutoP's answer, at optax's 0.9, with
epsilon negligible. The learning rate runs over a half-octave grid, three seeds each, and the loss is
measured on 4096 held-out inputs (schedule-free AdamW at its averaged iterate).
python experiments/batch_optimizers/sweep.py OPT B LOG2_EXAMPLES OUT.json
OPT: adam, amsgrad, rmsprop, sfadamw, adamax, adagrad, lion, novograd, sgdm"""
import json, sys

import jax, jax.numpy as jnp, numpy as np, optax

N, D_IN, SEEDS = 128, 16, 3
LRS = [2.0 ** (k / 2) for k in range(-48, -3)]


def teacher(key):
    k1, k2 = jax.random.split(key)
    W = jax.random.normal(k1, (64, D_IN)) / jnp.sqrt(D_IN)
    w = jax.random.normal(k2, (64,)) / 8.0
    return lambda x: jnp.tanh(x @ W.T) @ w


f = teacher(jax.random.PRNGKey(123))


def loss(p, x):
    h = jax.nn.relu(x @ p["W0"].T)
    h = jax.nn.relu(h @ p["W1"].T)
    return jnp.mean((h @ p["w"] - f(x)) ** 2)


def init(key):
    k0, k1, k2 = jax.random.split(key, 3)
    return {"W0": jax.random.normal(k0, (N, D_IN)) / jnp.sqrt(D_IN), "W1": jax.random.normal(k1, (N, N)) / jnp.sqrt(N),
            "w": jax.random.normal(k2, (N,)) / N}


def optimizer(name, lr, B):
    r1, r2 = 0.01 * B / 8, 0.001 * B / 8
    b1, b2 = 1 - (0.1 * (B / 8) ** 0.5 if name == "lion" else r1), 1 - r2
    if name == "sfadamw":
        b1 = 0.9                  # an interpolation weight, not a decay: AutoP keeps it of order one
    return {"adam": lambda: optax.adam(lr, b1=b1, b2=b2, eps=1e-12),
            "amsgrad": lambda: optax.amsgrad(lr, b1=b1, b2=b2, eps=1e-12),
            "rmsprop": lambda: optax.rmsprop(lr, decay=b2, eps=1e-12),
            "sfadamw": lambda: optax.contrib.schedule_free_adamw(lr, b1=b1, b2=b2, eps=1e-12, weight_decay=0.0),
            "adamax": lambda: optax.adamax(lr, b1=b1, b2=b2, eps=1e-12),
            "adagrad": lambda: optax.adagrad(lr, eps=1e-12),
            "lion": lambda: optax.lion(lr, b1=b1, b2=b2),
            "novograd": lambda: optax.novograd(lr, b1=b1, b2=b2, eps=1e-12),
            "sgdm": lambda: optax.sgd(lr, momentum=b1)}[name]()


def final_loss(name, B, D, lr, seed):
    """Train on D examples in batches of B and return the held-out loss."""
    k, kd = jax.random.split(jax.random.PRNGKey(seed))
    tx = optimizer(name, lr, B)

    def step(carry, key):
        p, st = carry
        u, st = tx.update(jax.grad(loss)(p, jax.random.normal(key, (B, D_IN))), st, p)
        return (optax.apply_updates(p, u), st), None

    p = init(k)
    (p, st), _ = jax.lax.scan(step, (p, tx.init(p)), jax.random.split(kd, D // B))
    if name == "sfadamw":
        p = optax.contrib.schedule_free_eval_params(st, p)
    return loss(p, jax.random.normal(jax.random.PRNGKey(999), (4096, D_IN)))


def main(name, B, log2_examples, out):
    run = jax.jit(lambda lr, seed: final_loss(name, B, 2 ** log2_examples, lr, seed))
    losses = []
    for lr in LRS:
        ls = [float(run(lr, s)) for s in range(SEEDS)]
        losses.append(float(np.mean([l if np.isfinite(l) else 1e9 for l in ls])))
    json.dump({"opt": name, "B": B, "log2_examples": log2_examples, "log2_lrs": [float(np.log2(l)) for l in LRS],
               "losses": losses}, open(out, "w"))
    print(name, "B", B, "best log2 lr", float(np.log2(LRS[int(np.argmin(losses))])), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
